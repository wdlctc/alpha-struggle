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
from collections import OrderedDict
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
    find_modal_confirm_xy,
    has_center_card_preview,
    has_modal_confirm_circle,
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


def _detect_influence_tile(patch_bgr: np.ndarray, side: str) -> tuple[bool, bool]:
    """Detect whether a country half-box has a Playdek influence tile and whether it is controlled.

    Returns (present, is_controlled):
      - US controlled: royal blue tile + crisp white digit
      - US uncontrolled: bright white tile + blue digit ink
      - USSR controlled: crimson red tile (R>140, G<88, B<88 — excludes orange Asia / tan Africa / green Americas) + yellow digit
      - USSR uncontrolled: bright white tile + crimson red digit ink
    """
    if patch_bgr.size == 0:
        return False, False
    b = patch_bgr[:, :, 0].astype(np.int32)
    g = patch_bgr[:, :, 1].astype(np.int32)
    r = patch_bgr[:, :, 2].astype(np.int32)
    w_px = float(((b > 200) & (g > 200) & (r > 200)).mean())
    if side == "US":
        b_ink = float(((b > 110) & (r < 105) & (b - r > 50)).mean())
        if w_px >= 0.04 and b_ink >= 0.05:
            us_bg = float(((b > 130) & (r < 105) & (b - r > 65)).mean())
            is_ctrl = us_bg >= 0.17 and w_px < 0.35
            return True, is_ctrl
        return False, False
    else:
        r_bg = float(((r > 140) & (g < 88) & (b < 88)).mean())
        y_px = float(((r > 190) & (g > 170) & (b < 135)).mean())
        if r_bg >= 0.12 and y_px >= 0.04:
            return True, True
        r_ink = float(((r > 125) & (g < 88) & (b < 88)).mean())
        if w_px >= 0.16 and r_ink >= 0.045:
            return True, False
        return False, False


def _has_influence_tile(patch_bgr: np.ndarray, side: str) -> bool:
    """Backward-compatible wrapper returning whether a country half-box contains an influence tile."""
    return _detect_influence_tile(patch_bgr, side)[0]


def _ocr_bw_digit(ocr: Any, bw: np.ndarray) -> int | None:
    """Run RapidOCR on a preprocessed binary tile digit image and parse an influence integer 1..15."""
    if bw.size == 0 or float((bw < 128).mean()) < 0.012:
        return None
    padded = cv2.copyMakeBorder(bw, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    bgr_pad = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    res, _ = ocr(bgr_pad)
    if res:
        for item in res:
            txt = str(item[1]).strip()
            # Common single-digit OCR confusions on bold condensed fonts
            txt = (
                txt.replace("I", "1")
                .replace("l", "1")
                .replace("|", "1")
                .replace("O", "0")
                .replace("o", "0")
                .replace("S", "5")
                .replace("B", "8")
                .replace("Z", "2")
            )
            m = re.search(r"(\d{1,2})", txt)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 15:
                    return val
    return None


def _tile_to_bw(patch_bgr: np.ndarray, side: str, is_controlled: bool) -> np.ndarray:
    """Upscale a Playdek influence tile crop and isolate the digit glyph as black-on-white."""
    up = cv2.resize(patch_bgr, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    b, g, r = up[:, :, 0].astype(np.int32), up[:, :, 1].astype(np.int32), up[:, :, 2].astype(np.int32)
    if is_controlled:
        if side == "US":
            # White digit on blue tile -> minimum RGB channel isolates white glyph cleanly
            score = np.minimum(np.minimum(b, g), r).astype(np.uint8)
        else:
            # Yellow digit on crimson red tile -> green channel cleanly separates yellow (G~220) from red (G~45)
            score = g.astype(np.uint8)
        proc = cv2.bitwise_not(score)
    else:
        # Colored digit on white tile -> red channel isolates blue ink; green channel isolates red ink
        proc = r.astype(np.uint8) if side == "US" else g.astype(np.uint8)
    _, bw = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def _strip_tile_border_bars(bw: np.ndarray) -> np.ndarray:
    """Erase outer box-divider bars touching the frame edge (prevents '3'->'13', '5'->'15', '1'->'11' artifacts)."""
    bh, bw_w = bw.shape
    inv = (bw < 128).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    bw_clean = bw.copy()
    for lbl in range(1, n_lbl):
        x, y, cw, ch, _area = stats[lbl]
        # Left/right divider bars sit in outer margin or span >=78% of full tile height
        is_left_border = (x == 0 and (x + cw <= int(bw_w * 0.28) or ch >= int(bh * 0.78))) or (
            x <= int(bw_w * 0.14) and cw <= int(bw_w * 0.18) and ch >= int(bh * 0.65)
        )
        is_right_border = (x + cw >= bw_w and (x >= int(bw_w * 0.72) or ch >= int(bh * 0.78))) or (
            x + cw >= int(bw_w * 0.86) and cw <= int(bw_w * 0.18) and ch >= int(bh * 0.65)
        )
        # Top/bottom divider bars are very flat or full-width horizontal lines (never chop rounded tops like '6')
        is_tb_border = ((y == 0) or (y + ch >= bh)) and (ch <= int(bh * 0.14) or cw >= int(bw_w * 0.78))
        if is_left_border or is_right_border or is_tb_border:
            bw_clean[labels == lbl] = 255
    return bw_clean


_TILE_DIGIT_CACHE: OrderedDict[tuple[str, bool, bytes], int | None] = OrderedDict()


def _ocr_tile_digit(perceptor: ScreenPerceptor, patch_bgr: np.ndarray, side: str, is_controlled: bool | None = None) -> int | None:
    """Read influence integer (1..15) from a single Playdek country half-box tile using channel isolation.

    Fast path:
      1. Exact pixel-patch LRU cache (<0.01ms on unchanged tiles between ARs — cuts Pre-AR scan from 3.4s -> ~30ms!)
      2. Direct tight-glyph rec-only OCR (~11ms, skips heavy DBNet detector on isolated digits & avoids '9'->'1' trim bug)
      3. Falls back to full det+rec and tighter horizontal crop only when rec-only is uncertain.
    """
    if patch_bgr.size == 0:
        return None
    if is_controlled is None:
        _pres, is_controlled = _detect_influence_tile(patch_bgr, side)
    # Trim 1px outer frame to remove dark box divider lines (prevents "1" -> "11" OCR artifacts)
    inner = patch_bgr[1:-1, 1:-1] if (patch_bgr.shape[0] > 4 and patch_bgr.shape[1] > 4) else patch_bgr

    # Exact byte cache for unchanged country tiles (only cache when using real RapidOCR, not unit-test mocks)
    ocr = perceptor._get_ocr()
    use_cache = type(ocr).__name__ == "RapidOCR"
    cache_key: tuple[str, bool, bytes] | None = None
    if use_cache:
        cache_key = (side, bool(is_controlled), np.ascontiguousarray(inner).tobytes())
        if cache_key in _TILE_DIGIT_CACHE:
            _TILE_DIGIT_CACHE.move_to_end(cache_key)
            return _TILE_DIGIT_CACHE[cache_key]

    def _store(v: int | None) -> int | None:
        if cache_key is not None:
            _TILE_DIGIT_CACHE[cache_key] = v
            if len(_TILE_DIGIT_CACHE) > 512:
                _TILE_DIGIT_CACHE.popitem(last=False)
        return v

    bw_raw = _tile_to_bw(inner, side, is_controlled)
    bw_clean = _strip_tile_border_bars(bw_raw)

    # Fast Path: tight glyph rec-only FIRST (~11ms vs ~110ms for det+rec, and reads wide '9' at ~99% conf!)
    ys, xs = np.where(bw_clean < 128)
    if len(xs) >= 15:
        crop_g = bw_clean[
            max(0, int(ys.min()) - 4) : min(bw_clean.shape[0], int(ys.max()) + 5),
            max(0, int(xs.min()) - 6) : min(bw_clean.shape[1], int(xs.max()) + 7),
        ]
        pad_g = cv2.copyMakeBorder(crop_g, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
        try:
            rec_res, _ = ocr(cv2.cvtColor(pad_g, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
            if rec_res:
                rtxt = (
                    str(rec_res[0][0])
                    .strip()
                    .replace("I", "1")
                    .replace("l", "1")
                    .replace("|", "1")
                    .replace("O", "0")
                    .replace("o", "0")
                    .replace("S", "5")
                    .replace("B", "8")
                    .replace("Z", "2")
                )
                rsc = float(rec_res[0][1])
                rm = re.search(r"(\d{1,2})", rtxt)
                if rm and rsc >= 0.65:
                    rval = int(rm.group(1))
                    if 1 <= rval <= 15:
                        return _store(rval)
        except Exception:
            pass

    val = _ocr_bw_digit(ocr, bw_clean)

    # Re-verify >=10 readings (which are almost always residual divider bars '1'+digit) or remaining misses on a tighter horizontal crop
    if (val is None or val >= 10) and inner.shape[1] > 6:
        trim = inner[:, 2:-2]
        bw_trim = _strip_tile_border_bars(_tile_to_bw(trim, side, is_controlled))
        val_trim = _ocr_bw_digit(ocr, bw_trim)
        if val_trim is not None and (val is None or (val >= 10 and val_trim < 10)):
            return _store(val_trim)

    # If border stripping over-erased a genuine single-digit glyph (e.g. '6' touching top), fall back to raw bw ONLY if < 10
    if val is None:
        val_raw = _ocr_bw_digit(ocr, bw_raw)
        if val_raw is not None and val_raw < 10:
            return _store(val_raw)
    return _store(val)


def _count_detected_tiles(frame: np.ndarray, countries: dict[str, list[float]], dy: float) -> int:
    """Fast (<2ms) count of populated countries at vertical camera offset `dy`."""
    h, w = frame.shape[:2]
    cnt = 0
    for _cid_str, (nx, ny) in countries.items():
        ny_adj = ny + dy
        if not (0.01 <= nx <= 0.99 and 0.11 <= ny_adj <= 0.77):
            continue
        px, py = int(round(nx * w)), int(round(ny_adj * h))
        u_pres, _ = _detect_influence_tile(frame[max(0, py - 3) : min(h, py + 15), max(0, px - 19) : max(1, px)], "US")
        r_pres, _ = _detect_influence_tile(frame[max(0, py - 3) : min(h, py + 15), max(0, px) : min(w, px + 19)], "USSR")
        if u_pres or r_pres:
            cnt += 1
    return cnt


def read_board_countries_from_frame(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    countries: dict[str, list[float]],
    existing_board: dict[int, tuple[int, int]] | None = None,
) -> dict[int, tuple[int, int]]:
    """Read (us_influence, ussr_influence) for all visible calibrated countries on Playdek's map.

    When `existing_board` is supplied and digit OCR returns `None` on a present tile, preserves the
    existing shadow influence value (rather than downgrading overprotected countries like Thailand 3/0
    or France 5/0 down to `stability`) whenever it remains consistent with observed presence & control.
    """
    h, w = frame.shape[:2]
    cam_dy = detect_camera_dy(frame)
    # Cross-validate non-zero camera dy against unshifted dy=0.0 in <2ms so a false Europe-banner
    # shift (e.g. dy=+0.019 on 16:10 macOS) can never blind the 84-country scanner!
    if cam_dy != 0.0:
        hits_shifted = _count_detected_tiles(frame, countries, cam_dy)
        hits_zero = _count_detected_tiles(frame, countries, 0.0)
        if hits_zero >= hits_shifted:
            cam_dy = 0.0
    out: dict[int, tuple[int, int]] = {}
    for cid_str, (nx, ny) in countries.items():
        cid = int(cid_str)
        ny_adj = ny + cam_dy
        if not (0.01 <= nx <= 0.99 and 0.11 <= ny_adj <= 0.77):
            continue
        stab = int(COUNTRIES_BY_ID.get(cid, {}).get("stability", 1))
        px, py = int(round(nx * w)), int(round(ny_adj * h))
        # Left half = US influence tile; right half = USSR influence tile
        us_patch = frame[max(0, py - 3) : min(h, py + 15), max(0, px - 19) : max(1, px)]
        ussr_patch = frame[max(0, py - 3) : min(h, py + 15), max(0, px) : min(w, px + 19)]
        u_pres, u_ctrl = _detect_influence_tile(us_patch, "US")
        r_pres, r_ctrl = _detect_influence_tile(ussr_patch, "USSR")
        us_raw = _ocr_tile_digit(perceptor, us_patch, "US", is_controlled=u_ctrl) if u_pres else 0
        ur_raw = _ocr_tile_digit(perceptor, ussr_patch, "USSR", is_controlled=r_ctrl) if r_pres else 0
        prev_u, prev_r = (existing_board.get(cid, (0, 0)) if existing_board else (0, 0))
        if u_pres:
            if us_raw is not None:
                us_val = us_raw
            elif prev_u > 0:
                us_val = int(prev_u)
            else:
                us_val = stab if u_ctrl else 1
        else:
            us_val = 0
        if r_pres:
            if ur_raw is not None:
                ussr_val = ur_raw
            elif prev_r > 0:
                ussr_val = int(prev_r)
            else:
                ussr_val = stab if r_ctrl else 1
        else:
            ussr_val = 0
        # Enforce Twilight Struggle control-vs-stability invariants to eliminate single-digit OCR outliers (e.g. "11" on uncontrolled)
        if u_pres and not u_ctrl and us_val >= ussr_val + stab:
            us_val = max(1, ussr_val + stab - 1)
        if r_pres and not r_ctrl and ussr_val >= us_val + stab:
            ussr_val = max(1, us_val + stab - 1)
        if u_ctrl and us_val < ussr_val + stab:
            us_val = ussr_val + stab
        if r_ctrl and ussr_val < us_val + stab:
            ussr_val = us_val + stab
        out[cid] = (us_val, ussr_val)
    return out


def read_china_card_and_hand_counts(perceptor: ScreenPerceptor, frame: np.ndarray) -> dict[str, Any]:
    """Read China Card holder/playable status and US/USSR hand counts from Playdek's top bar."""
    h, w = frame.shape[:2]
    # US China Card icon sits on US's blue top-left bar [0.110..0.145, 0.028..0.068] (16:10 & 4:3) — unambiguous red-on-blue!
    us_cc = frame[int(0.028 * h) : int(0.068 * h), int(0.110 * w) : int(0.145 * w)]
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
    min_turn: int | None = None,
    allow_turn_regression: bool = False,
) -> dict[str, Any]:
    perceptor = ScreenPerceptor()
    frame = _capture_raw(hud_url)
    # Dismiss any Round/Turn Continue banner or open info/scoring modal covering the map before scanning!
    cont_items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
    cont_hit = next((cxy for t, _, cxy in cont_items if "continue" in t.lower()), None)
    if cont_hit is not None:
        _req(f"{hud_url}/api/click_norm", {"nx": cont_hit[0], "ny": cont_hit[1], "label": "Dismiss Banner Before Import"})
        time.sleep(0.55)
        frame = _capture_raw(hud_url)
    if has_modal_confirm_circle(frame):
        mx, my = find_modal_confirm_xy(frame)
        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Modal Before Import"})
        time.sleep(0.55)
        frame = _capture_raw(hud_url)
    # Clear any zoomed card preview, Game Log tooltip, and ensure PLAYER HAND tab is selected before scanning board & hand!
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
    # Click empty Pacific ocean (0.120, 0.700) to clear any hovering Game Log tooltip (which otherwise covers Australia/SE Asia!)
    _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Clear Tooltip Before Import"})
    time.sleep(0.25)
    frame = _capture_raw(hud_url)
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

    cur_sh_meta: dict[str, Any] = {}
    existing_board: dict[int, tuple[int, int]] = {}
    try:
        cur_sh_meta = _req(f"{engine_url}/summary", method="POST")
        for cid_k, pair in (cur_sh_meta.get("countries") or {}).items():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                existing_board[int(cid_k)] = (int(pair[0]), int(pair[1]))
    except Exception:
        pass

    # Close any genuinely open dark-charcoal Game Log popups covering the hand tray before scanning cards!
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popups

    open_gl_xs = find_open_gamelog_popups(frame)
    for sx_imp in open_gl_xs:
        _req(f"{hud_url}/api/click_norm", {"nx": sx_imp, "ny": 0.715, "label": "Close Game Log Before Import"})
        time.sleep(0.30)
    if open_gl_xs:
        time.sleep(0.25)
        frame = _capture_raw(hud_url)

    hud = read_top_hud(perceptor, frame)
    cc = read_china_card_and_hand_counts(perceptor, frame)
    board = read_board_countries_from_frame(perceptor, frame, countries_xy, existing_board=existing_board or None)
    raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
    clean_cards = _dedup_cards(raw_cards)
    us_hand = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]

    turn = int(hud["turn"]) if hud.get("turn") else 1
    # Monotonic Turn guard: never let a single-frame OCR misread (e.g. bold '09' -> '1' or '7')
    # regress shadow engine back to an earlier Era and wipe MilOps/Space/Effects!
    if not allow_turn_regression:
        floor_turn = int(min_turn) if min_turn is not None else max(1, int(cur_sh_meta.get("turn") or 1))
        if floor_turn > 1 and turn < floor_turn:
            print(
                f"[import_steam] Ignoring regressive Turn OCR T{turn} < shadow T{floor_turn} -> keeping T{floor_turn}",
                flush=True,
            )
            turn = floor_turn
    is_hl = bool(hud.get("is_headline", False))
    ar = int(override_ar) if override_ar is not None else (0 if is_hl else int(hud.get("ar") or 1))
    phase = override_phase or ("HEADLINE" if is_hl else "ACTION_ROUND")
    player = override_player or (hud.get("active_side") or "US")

    # Guard 1: If a modal / Turn Summary / card preview covered the board during import,
    # NEVER wipe a healthy 20-50 country shadow board down to 0/1/12 countries!
    prev_pop = sum(1 for u, r in existing_board.values() if u > 0 or r > 0)
    cur_pop = sum(1 for u, r in board.values() if u > 0 or r > 0)
    if prev_pop >= 10 and cur_pop < max(6, prev_pop // 2):
        print(
            f"[import_steam] Board scan appears occluded by modal ({cur_pop} < {prev_pop} populated) -> preserving existing shadow board!",
            flush=True,
        )
        board = dict(existing_board)

    # Guard 2: During HEADLINE, never import a 1-card mid-deal snapshot (which causes shadow to
    # think US ran out of cards after AR1 and hallucinate jumping ahead to the next Turn!).
    if phase == "HEADLINE" and len(us_hand) < 6:
        for _deal_retry in range(4):
            time.sleep(0.55)
            f_deal = _capture_raw(hud_url)
            if f_deal is None:
                break
            rc_d = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_deal, [0.06, 0.77, 0.94, 0.95])])
            uh_d = [int(c["card_id"]) for c in rc_d if int(c["card_id"]) != 6]
            if len(uh_d) > len(us_hand):
                clean_cards = rc_d
                us_hand = uh_d
            if len(us_hand) >= 6:
                break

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
        allow_turn_regression=True,
    )


if __name__ == "__main__":
    main()
