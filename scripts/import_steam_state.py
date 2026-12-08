#!/usr/bin/env python3
"""Direct Steam Board-State Importer for Mid-Game Takeover / Crash-Recovery.

Reads a live Steam Twilight Struggle board frame from `scripts/steam_passplay.py` (:8770):
  - Top HUD: Turn, AR, Phase (Headline vs Action Round), Active Side, VP, DEFCON, China Card
  - All 84 countries: detects populated US (left) and USSR (right) influence tiles and OCRs digits
  - Player Hand tray: detects exact visible US hand cards
and imports the full state into `scripts/shadow_engine_server.py` (:8771) via `/import_board_state`,
persisting `cache/shadow_checkpoint.json` so `play_vs_steam_ai.py` can immediately resume playing!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.perception import ScreenPerceptor
from alpha_struggle.steam_bridge.playdek_ui import (
    detect_camera_dy,
    has_center_card_preview,
    is_player_hand_tab_active,
    ocr_roi,
    read_top_hud,
)
from alpha_struggle.steam_bridge.shadow_sync import COUNTRIES_BY_ID
from scripts.auto_play_steam import _dedup_cards


def _req(url: str, body: dict[str, Any] | None = None, method: str = "POST") -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _capture_raw(hud_url: str) -> np.ndarray:
    _req(f"{hud_url}/api/capture")
    with urllib.request.urlopen(f"{hud_url}/api/raw_frame.jpg", timeout=15) as resp:
        raw = resp.read()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode raw frame from HUD")
    return img


def _has_influence_tile(patch_bgr: np.ndarray, side: str) -> bool:
    """Detect whether a country half-box contains a Playdek US/USSR influence tile (white, solid blue, or solid red)."""
    if patch_bgr.size == 0:
        return False
    b, g, r = patch_bgr[:, :, 0].astype(np.float32), patch_bgr[:, :, 1].astype(np.float32), patch_bgr[:, :, 2].astype(np.float32)
    # Uncontrolled influence tile: crisp bright white square (>215) WITH colored US blue / USSR red digit ink
    white_frac = float(((b > 215) & (g > 215) & (r > 215)).mean())
    if white_frac >= 0.22:
        if side == "US":
            if float(((b > 110) & (b - r > 32)).mean()) >= 0.025:
                return True
        else:
            if float(((r > 110) & (r - b > 32)).mean()) >= 0.025:
                return True
    if side == "US":
        # Controlled US tile: saturated royal blue (B >> R)
        blue_frac = float(((b > 135) & (b - r > 55)).mean())
        return blue_frac >= 0.28
    else:
        # Controlled USSR tile: saturated crimson red (R >> B)
        red_frac = float(((r > 135) & (r - b > 55)).mean())
        return red_frac >= 0.28


def _ocr_tile_digit(perceptor: ScreenPerceptor, patch_bgr: np.ndarray, side: str) -> int:
    """Read influence integer (1..15) from a single Playdek country half-box tile."""
    if patch_bgr.size == 0:
        return 1
    # Upscale 3x with white border so RapidOCR reliably reads single bold digits
    up = cv2.resize(patch_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    # If dark/colored background (controlled tile with white text), invert so text is dark on white
    if float(gray.mean()) < 165.0:
        proc = cv2.bitwise_not(gray)
    else:
        proc = gray
    _, bw = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    padded = cv2.copyMakeBorder(bw, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    bgr_pad = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    ocr = perceptor._get_ocr()
    res, _ = ocr(bgr_pad)
    if res:
        for item in res:
            txt = str(item[1]).strip()
            # Common single-digit OCR confusions on bold condensed fonts
            txt = txt.replace("I", "1").replace("l", "1").replace("|", "1").replace("O", "0").replace("o", "0").replace("S", "5").replace("B", "8")
            m = re.search(r"(\d{1,2})", txt)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 15:
                    return val
    return 1


def read_board_countries_from_frame(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    countries: dict[str, list[float]],
) -> dict[int, tuple[int, int]]:
    """Read (us_influence, ussr_influence) for all visible calibrated countries on Playdek's map."""
    h, w = frame.shape[:2]
    cam_dy = detect_camera_dy(frame)
    out: dict[int, tuple[int, int]] = {}
    for cid_str, (nx, ny) in countries.items():
        cid = int(cid_str)
        ny_adj = ny + cam_dy
        if not (0.01 <= nx <= 0.99 and 0.11 <= ny_adj <= 0.77):
            continue
        px, py = int(nx * w), int(ny_adj * h)
        # Left half = US influence tile; right half = USSR influence tile
        us_patch = frame[max(0, py - 5) : min(h, py + 15), max(0, px - 21) : max(1, px - 1)]
        ussr_patch = frame[max(0, py - 5) : min(h, py + 15), min(w - 1, px + 1) : min(w, px + 21)]
        us_val = _ocr_tile_digit(perceptor, us_patch, "US") if _has_influence_tile(us_patch, "US") else 0
        ussr_val = _ocr_tile_digit(perceptor, ussr_patch, "USSR") if _has_influence_tile(ussr_patch, "USSR") else 0
        out[cid] = (us_val, ussr_val)
    return out


def read_china_card_and_hand_counts(perceptor: ScreenPerceptor, frame: np.ndarray) -> dict[str, Any]:
    """Read China Card holder/playable status and US/USSR hand counts from Playdek's top bar."""
    h, w = frame.shape[:2]
    # US China Card icon sits on US's blue top-left bar [0.134..0.167, 0.028..0.068] — unambiguous red-on-blue!
    us_cc = frame[int(0.028 * h) : int(0.068 * h), int(0.134 * w) : int(0.167 * w)]
    hsv = cv2.cvtColor(us_cc, cv2.COLOR_BGR2HSV) if us_cc.size > 0 else np.zeros((1, 1, 3), dtype=np.uint8)
    # Red hue in OpenCV HSV is H < 15 or H > 165
    is_red = ((hsv[:, :, 0] < 15) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 75)
    us_red_frac = float(is_red.mean())
    bright_red_frac = float((is_red & (hsv[:, :, 1] > 130) & (hsv[:, :, 2] > 140)).mean())
    if us_red_frac > 0.15:
        holder = "US"
        playable = bright_red_frac > 0.15
    else:
        holder = "USSR"
        playable = True

    # USSR hand count box [0.868..0.903, 0.024..0.070]
    u_boxes = ocr_roi(perceptor, frame, [0.865, 0.022, 0.905, 0.072])
    ussr_cnt = None
    for t, _, _ in u_boxes:
        m = re.search(r"(\d)", t)
        if m:
            ussr_cnt = int(m.group(1))
            break

    return {"china_card_holder": holder, "china_card_playable": playable, "ussr_hand_count": ussr_cnt}


def import_live_steam_state(
    hud_url: str,
    engine_url: str,
    flags: list[str] | None = None,
    override_phase: str | None = None,
    override_player: str | None = None,
    override_ar: int | None = None,
) -> dict[str, Any]:
    perceptor = ScreenPerceptor()
    frame = _capture_raw(hud_url)
    # Clear any zoomed card preview and ensure PLAYER HAND tab is selected before scanning board & hand!
    changed = False
    if has_center_card_preview(frame):
        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Clear Preview Before Import"})
        time.sleep(0.45)
        frame = _capture_raw(hud_url)
        changed = True
    if not is_player_hand_tab_active(frame):
        _req(f"{hud_url}/api/click_norm", {"nx": 0.115, "ny": 0.798, "label": "Select Player Hand Before Import"})
        time.sleep(0.45)
        frame = _capture_raw(hud_url)
        changed = True
    if changed and has_center_card_preview(frame):
        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Clear Second Preview"})
        time.sleep(0.4)
        frame = _capture_raw(hud_url)
    countries_xy: dict[str, list[float]] | None = None
    try:
        st = _req(f"{hud_url}/api/state", method="GET")
        prof_p = st.get("profile_path")
        if prof_p and Path(prof_p).exists():
            with Path(prof_p).open("r", encoding="utf-8") as f:
                countries_xy = json.load(f)["countries"]
    except Exception:
        pass
    if countries_xy is None:
        tag = "mac" if sys.platform == "darwin" else "win"
        for cand in (ROOT / "configs" / f"steam_layout_{tag}.json", ROOT / "configs" / "steam_layout_win.json"):
            if cand.exists():
                with cand.open("r", encoding="utf-8") as f:
                    countries_xy = json.load(f)["countries"]
                break
    assert countries_xy is not None, "No calibrated steam_layout_*.json profile found"

    hud = read_top_hud(perceptor, frame)
    cc = read_china_card_and_hand_counts(perceptor, frame)
    board = read_board_countries_from_frame(perceptor, frame, countries_xy)
    raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
    clean_cards = _dedup_cards(raw_cards)
    us_hand = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]

    turn = int(hud["turn"]) if hud.get("turn") else 1
    is_hl = bool(hud.get("is_headline", False))
    ar = int(override_ar) if override_ar is not None else (0 if is_hl else int(hud.get("ar") or 1))
    phase = override_phase or ("HEADLINE" if is_hl else "ACTION_ROUND")
    player = override_player or (hud.get("active_side") or "US")

    # Summarize non-zero countries
    populated = [(cid, COUNTRIES_BY_ID[cid]["name"], uv, rv) for cid, (uv, rv) in sorted(board.items()) if uv > 0 or rv > 0]
    print(
        f"[import_steam] Read T{turn} AR{ar} {phase} ({player}) | VP={hud.get('vp')} DEFCON={hud.get('defcon')} "
        f"| China={cc['china_card_holder']}({'UP' if cc['china_card_playable'] else 'DOWN'}) "
        f"| US hand ({len(us_hand)}): {[c['name'] for c in clean_cards if c['card_id'] != 6]}",
        flush=True,
    )
    print(f"[import_steam] Populated countries ({len(populated)}): {[(nm, f'{u}/{r}') for _, nm, u, r in populated]}", flush=True)

    payload: dict[str, Any] = {
        "turn": turn,
        "ar": ar,
        "phase": phase,
        "decision_player": player,
        "vp": int(hud["vp"]) if hud.get("vp") is not None else 0,
        "defcon": int(hud["defcon"]) if hud.get("defcon") is not None else 5,
        "china_card_holder": cc["china_card_holder"],
        "china_card_playable": cc["china_card_playable"],
        "countries": {str(cid): [uv, rv] for cid, (uv, rv) in board.items()},
        "us_hand": us_hand,
        "ussr_hand_count": cc.get("ussr_hand_count"),
        "flags": list(flags or []),
    }
    res = _req(f"{engine_url}/import_board_state", payload)
    print(f"[import_steam] Imported into shadow engine! legal_count={res.get('legal_count')}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Import live Steam Twilight Struggle board state into shadow engine")
    p.add_argument("--hud-url", default="http://127.0.0.1:8770")
    p.add_argument("--engine-url", default="http://127.0.0.1:8771")
    p.add_argument("--flags", default="", help="Comma-separated ts.EffectBits names (e.g. MARSHALL_PLAN_PLAYED,PURGE_US_ACTIVE)")
    p.add_argument("--phase", default=None)
    p.add_argument("--player", default=None)
    p.add_argument("--ar", type=int, default=None)
    args = p.parse_args()
    flag_list = [x.strip() for x in args.flags.split(",") if x.strip()]
    import_live_steam_state(
        args.hud_url,
        args.engine_url,
        flags=flag_list,
        override_phase=args.phase,
        override_player=args.player,
        override_ar=args.ar,
    )


if __name__ == "__main__":
    main()
