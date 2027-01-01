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
    detect_camera_offset,
    find_modal_confirm_xy,
    has_center_card_preview,
    has_modal_confirm_circle,
    is_player_hand_tab_active,
    ocr_roi,
    read_top_hud,
)
from alpha_struggle.steam_bridge.shadow_sync import CARDS_BY_ID, COUNTRIES_BY_ID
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
                if 1 <= val <= 30:
                    return val
    return None


def _tile_to_bw(patch_bgr: np.ndarray, side: str, is_controlled: bool) -> np.ndarray:
    """Upscale a Playdek influence tile crop to ~72px tall and isolate the digit glyph as black-on-white."""
    up_f = max(1.5, min(4.0, 4.0 * 18.0 / max(10.0, float(patch_bgr.shape[0]))))
    up = cv2.resize(patch_bgr, None, fx=up_f, fy=up_f, interpolation=cv2.INTER_CUBIC)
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
        # Top/bottom divider bars are very flat or full-width horizontal lines (never chop '7' top bar or '6' top curve!)
        is_tb_border = ((y == 0) or (y + ch >= bh)) and (ch <= int(bh * 0.10) or cw >= int(bw_w * 0.78))
        if is_left_border or is_right_border or is_tb_border:
            bw_clean[labels == lbl] = 255
    return bw_clean


_TILE_DIGIT_CACHE: OrderedDict[tuple[str, bool, bytes], int | None] = OrderedDict()
_TILE_SLOT_CACHE: OrderedDict[tuple[int, str, bool, tuple[int, ...]], tuple[np.ndarray, int | None]] = OrderedDict()


def _ocr_tile_digit(
    perceptor: ScreenPerceptor,
    patch_bgr: np.ndarray,
    side: str,
    is_controlled: bool | None = None,
    slot_key: tuple[int, str] | None = None,
) -> int | None:
    """Read influence integer (1..30) from a single Playdek country half-box tile using channel isolation.

    Fast path:
      1. Exact pixel-patch LRU cache + JPEG-tolerant per-country slot cache (<0.02ms on unchanged tiles
         across frames — cuts Pre-AR 84-country scan from ~1.0-4.2s down to ~50-150ms on Windows DirectML!)
      2. Direct tight-glyph rec-only OCR (~11ms, skips heavy DBNet detector on isolated digits & avoids '9'->'1' trim bug)
      3. Falls back to full det+rec and tighter horizontal crop only when rec-only is uncertain.
    """
    if patch_bgr.size == 0:
        return None
    if is_controlled is None:
        _pres, is_controlled = _detect_influence_tile(patch_bgr, side)
    # Scale outer-frame trim proportionally (1px at 1024x640, 2px at 2048x1280 Retina) to strip dark box dividers
    # and bright beige outer edges (prevents 2x Retina "3" -> "13" artifacts on edge tiles like South Africa!).
    if patch_bgr.shape[0] > 6 and patch_bgr.shape[1] > 6:
        my = max(1, patch_bgr.shape[0] // 16)
        mx = max(1, patch_bgr.shape[1] // 16)
        inner = patch_bgr[my:-my, mx:-mx]
    else:
        inner = patch_bgr

    # Exact byte cache + per-country JPEG-tolerant slot cache (only when using real RapidOCR or opted-in test stub)
    ocr = perceptor._get_ocr()
    use_cache = type(ocr).__name__ == "RapidOCR" or bool(getattr(ocr, "_enable_tile_cache", False))
    cache_key: tuple[str, bool, bytes] | None = None
    slot_cache_key: tuple[int, str, bool, tuple[int, ...]] | None = None
    if use_cache:
        cache_key = (side, bool(is_controlled), np.ascontiguousarray(inner).tobytes())
        if cache_key in _TILE_DIGIT_CACHE:
            _TILE_DIGIT_CACHE.move_to_end(cache_key)
            return _TILE_DIGIT_CACHE[cache_key]
        if slot_key is not None:
            slot_cache_key = (int(slot_key[0]), str(slot_key[1]), bool(is_controlled), tuple(inner.shape))
            prev_slot = _TILE_SLOT_CACHE.get(slot_cache_key)
            if prev_slot is not None:
                prev_inner, prev_val = prev_slot
                adiff = np.abs(inner.astype(np.int16) - prev_inner.astype(np.int16))
                if float(adiff.mean()) < 3.5 and int(adiff.max()) < 36 and int((adiff >= 25).sum()) <= 4:
                    _TILE_SLOT_CACHE.move_to_end(slot_cache_key)
                    return prev_val

    def _store(v: int | None) -> int | None:
        if cache_key is not None:
            _TILE_DIGIT_CACHE[cache_key] = v
            if len(_TILE_DIGIT_CACHE) > 1024:
                _TILE_DIGIT_CACHE.popitem(last=False)
        if slot_cache_key is not None:
            _TILE_SLOT_CACHE[slot_cache_key] = (inner.copy(), v)
            if len(_TILE_SLOT_CACHE) > 512:
                _TILE_SLOT_CACHE.popitem(last=False)
        return v

    bw_raw = _tile_to_bw(inner, side, is_controlled)
    bw_clean = _strip_tile_border_bars(bw_raw)

    # Fast Path: tight glyph rec-only FIRST (~11ms vs ~110ms for det+rec, and reads wide '9' at ~99% conf!)
    # Only short-circuit immediately for single-digit 1..9; >=10 readings MUST pass the tighter horizontal
    # trim re-verification below so a residual vertical border bar next to '3' never short-circuits as '13'!
    fast_ge10: int | None = None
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
                if rm:
                    rval = int(rm.group(1))
                    # Require higher confidence for '1' on fast-path (the #1 misread of thin '7' on red tiles!)
                    min_fast_conf = 0.90 if rval == 1 else 0.65
                    if 1 <= rval <= 9 and rsc >= min_fast_conf:
                        return _store(rval)
                    if 10 <= rval <= 30 and rsc >= min_fast_conf:
                        fast_ge10 = rval
        except Exception:
            pass

    val = fast_ge10 if fast_ge10 is not None else _ocr_bw_digit(ocr, bw_clean)

    # Re-verify >=10 readings (which are almost always residual divider/beige border bars '1'+digit) or remaining misses on a tighter proportional horizontal crop
    if (val is None or val >= 10) and inner.shape[1] > 6:
        tx = max(2, inner.shape[1] // 8)
        trim = inner[:, tx:-tx]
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


_DEFAULT_OCR_TILE_DIGIT = _ocr_tile_digit


def _call_ocr_tile_digit(
    perceptor: ScreenPerceptor,
    patch_bgr: np.ndarray,
    side: str,
    is_controlled: bool,
    cid: int,
) -> int | None:
    """Invoke `_ocr_tile_digit` with `slot_key=(cid, side)` while staying compatible with 4-arg test monkeypatches."""
    if _ocr_tile_digit is _DEFAULT_OCR_TILE_DIGIT:
        return _ocr_tile_digit(perceptor, patch_bgr, side, is_controlled=is_controlled, slot_key=(int(cid), side))
    return _ocr_tile_digit(perceptor, patch_bgr, side, is_controlled=is_controlled)


def _count_detected_tiles(
    frame: np.ndarray,
    countries: dict[str, list[float]],
    dy: float,
    *,
    dx: float = 0.0,
    max_base_ny: float = 0.77,
) -> tuple[int, float]:
    """Fast (<2ms) count of populated countries & saturated controlled-tile fill score at offset `(dx, dy)`.

    Using a shared `max_base_ny` (comparing the exact same country set at `(dx, dy)` vs `(0.0, 0.0)`) prevents
    southern edge countries (South Africa / Argentina) scrolling past `y=0.77` from biasing `(0, 0)`
    higher than a genuine camera shift like `dx=-0.026, dy=+0.008`!
    """
    h, w = frame.shape[:2]
    sx = float(w) / 1024.0
    sy = float(h) / 640.0
    dy_top = max(2, int(round(3.0 * sy)))
    dy_bot = max(8, int(round(15.0 * sy)))
    dx_half = max(10, int(round(19.0 * sx)))
    cnt = 0
    ctrl_score = 0.0
    for _cid_str, (nx, ny) in countries.items():
        if not (0.01 <= nx <= 0.99 and 0.12 <= ny <= max_base_ny):
            continue
        nx_adj = nx + dx
        ny_adj = ny + dy
        if not (0.01 <= nx_adj <= 0.99 and 0.08 <= ny_adj <= 0.78):
            continue
        px, py = int(round(nx_adj * w)), int(round(ny_adj * h))
        u_patch = frame[max(0, py - dy_top) : min(h, py + dy_bot), max(0, px - dx_half) : max(1, px)]
        r_patch = frame[max(0, py - dy_top) : min(h, py + dy_bot), max(0, px) : min(w, px + dx_half)]
        u_pres, _ = _detect_influence_tile(u_patch, "US")
        r_pres, _ = _detect_influence_tile(r_patch, "USSR")
        if u_pres or r_pres:
            cnt += 1
        for patch in (u_patch, r_patch):
            if patch.size == 0:
                continue
            b = patch[:, :, 0].astype(np.int16)
            r = patch[:, :, 2].astype(np.int16)
            frac = float((((b - r >= 45) & (b >= 110)) | ((r - b >= 45) & (r >= 110))).mean())
            if frac >= 0.25:
                ctrl_score += frac
    return cnt, ctrl_score


def read_single_country_tile(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    nx: float,
    ny_adj: float,
    cid: int,
) -> tuple[int, int]:
    """Read live (us_influence, ussr_influence) for a single country tile at screen coords (nx, ny_adj)."""
    h, w = frame.shape[:2]
    sx = float(w) / 1024.0
    sy = float(h) / 640.0
    dy_top = max(2, int(round(3.0 * sy)))
    dy_bot = max(8, int(round(15.0 * sy)))
    dx_half = max(10, int(round(19.0 * sx)))
    px, py = int(round(nx * w)), int(round(ny_adj * h))
    us_patch = frame[max(0, py - dy_top) : min(h, py + dy_bot), max(0, px - dx_half) : max(1, px)]
    ussr_patch = frame[max(0, py - dy_top) : min(h, py + dy_bot), max(0, px) : min(w, px + dx_half)]
    stab = int(COUNTRIES_BY_ID.get(int(cid), {}).get("stability", 1))
    u_pres, u_ctrl = _detect_influence_tile(us_patch, "US")
    r_pres, r_ctrl = _detect_influence_tile(ussr_patch, "USSR")
    u_val = (_call_ocr_tile_digit(perceptor, us_patch, "US", u_ctrl, cid) or (stab if u_ctrl else 1)) if u_pres else 0
    r_val = (_call_ocr_tile_digit(perceptor, ussr_patch, "USSR", r_ctrl, cid) or (stab if r_ctrl else 1)) if r_pres else 0
    return (int(u_val), int(r_val))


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
    cam_dx, cam_dy = detect_camera_offset(frame)
    # Cross-validate non-zero 2D camera offset (cam_dx, cam_dy) against unshifted (0.0, 0.0) on the EXACT
    # same country subset. Only discard if unshifted finds strictly more tiles (+3) OR decisively better
    # controlled-tile centering (+12% fill) — NEVER discard a real horizontal/vertical camera pan!
    if cam_dx != 0.0 or cam_dy != 0.0:
        hits_shifted, score_shifted = _count_detected_tiles(frame, countries, cam_dy, dx=cam_dx, max_base_ny=0.74)
        hits_zero, score_zero = _count_detected_tiles(frame, countries, 0.0, dx=0.0, max_base_ny=0.74)
        if hits_zero > hits_shifted + 2 or (hits_zero >= hits_shifted and score_zero > score_shifted * 1.12):
            cam_dx, cam_dy = 0.0, 0.0
    out: dict[int, tuple[int, int]] = {}
    sx = float(w) / 1024.0
    sy = float(h) / 640.0
    dy_top = max(2, int(round(3.0 * sy)))
    dy_bot = max(8, int(round(15.0 * sy)))
    dx_half = max(10, int(round(19.0 * sx)))
    for cid_str, (nx, ny) in countries.items():
        cid = int(cid_str)
        nx_adj = nx + cam_dx
        ny_adj = ny + cam_dy
        if not (0.01 <= nx_adj <= 0.99 and 0.11 <= ny_adj <= 0.77):
            continue
        stab = int(COUNTRIES_BY_ID.get(cid, {}).get("stability", 1))
        px, py = int(round(nx_adj * w)), int(round(ny_adj * h))
        # Left half = US influence tile; right half = USSR influence tile (scaled for 1024x640, 2048x1280 Retina, etc.)
        us_patch = frame[max(0, py - dy_top) : min(h, py + dy_bot), max(0, px - dx_half) : max(1, px)]
        ussr_patch = frame[max(0, py - dy_top) : min(h, py + dy_bot), max(0, px) : min(w, px + dx_half)]
        u_pres, u_ctrl = _detect_influence_tile(us_patch, "US")
        r_pres, r_ctrl = _detect_influence_tile(ussr_patch, "USSR")
        us_raw = _call_ocr_tile_digit(perceptor, us_patch, "US", u_ctrl, cid) if u_pres else 0
        ur_raw = _call_ocr_tile_digit(perceptor, ussr_patch, "USSR", r_ctrl, cid) if r_pres else 0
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
        # Reject impossible +10 leading-'1' border-bleed OCR jumps (e.g. South Africa 3/0 -> 13/0
        # where the hand-tray border line next to '3' OCRs as '13'; no single AR can add +10!).
        if prev_u > 0 and us_val >= 10 and us_val - prev_u == 10:
            us_val = int(prev_u)
        if prev_r > 0 and ussr_val >= 10 and ussr_val - prev_r == 10:
            ussr_val = int(prev_r)
        # Enforce Twilight Struggle control-vs-stability invariants. When OCR returns a physically impossible
        # digit (e.g. misreading '7' as '1' on a solid-red USSR-controlled North Korea 3/7), preserve the
        # existing valid shadow value (`prev_r=7`) rather than clamping down to `us_val + stab` (`6`)!
        if u_pres and not u_ctrl and us_val >= ussr_val + stab:
            us_val = int(prev_u) if (1 <= prev_u < ussr_val + stab) else max(1, ussr_val + stab - 1)
        if r_pres and not r_ctrl and ussr_val >= us_val + stab:
            ussr_val = int(prev_r) if (1 <= prev_r < us_val + stab) else max(1, us_val + stab - 1)
        if u_ctrl and us_val < ussr_val + stab:
            us_val = int(prev_u) if (prev_u >= ussr_val + stab) else (ussr_val + stab)
        if r_ctrl and ussr_val < us_val + stab:
            ussr_val = int(prev_r) if (prev_r >= us_val + stab) else (us_val + stab)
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
        # USSR China Card icon sits at top-right [0.870..0.902, 0.030..0.066]:
        # bright red (bright_red_frac ~ 0.45..0.55) when FACE-UP vs dimmed dark maroon (~ 0.00) when FACE-DOWN!
        ussr_cc = frame[int(0.030 * h) : int(0.066 * h), int(0.870 * w) : int(0.902 * w)]
        if ussr_cc.size > 0:
            u_hsv = cv2.cvtColor(ussr_cc, cv2.COLOR_BGR2HSV)
            u_red = ((u_hsv[:, :, 0] < 15) | (u_hsv[:, :, 0] > 165)) & (u_hsv[:, :, 1] > 75) & (u_hsv[:, :, 2] > 75)
            u_bright_red = float((u_red & (u_hsv[:, :, 1] > 130) & (u_hsv[:, :, 2] > 140)).mean())
            playable = u_bright_red > 0.12
        else:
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


def read_space_and_milops(frame: np.ndarray) -> dict[str, int | None]:
    """Read exact Space Race (0..8) and Military Operations (0..5) for both superpowers from Playdek's top bar.

    Uses verified 16:10/4:3 pip RGB signatures:
      - Space Race widget [x=0.293..0.429]:
          * Upper row (y=0.053..0.058, 8 pips): USSR filled = bright red (r>100, g<70, b<55); gold/dark-red = unfilled
          * Lower row (y=0.064..0.069, 8 pips): US filled = bright blue (b>100, b>r+35); gold/dark-blue = unfilled
      - MilOps widget [x=0.588..0.710] under DEFCON:
          * Upper row (y=0.051..0.059, 5 pips): USSR filled = bright red (r>85, g<70, b<60)
          * Lower row (y=0.063..0.071, 5 pips): US filled = bright blue (b>95, b>r+25)
    Returns None for any track if the top bar appears dimmed/occluded.
    """
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return {"us_space": None, "ussr_space": None, "us_mil_ops": None, "ussr_mil_ops": None}

    # Sanity check: ensure top HUD bar is not completely blacked out / dimmed under a full-screen overlay
    bar_probe = frame[int(0.015 * h) : int(0.045 * h), int(0.32 * w) : int(0.43 * w)]
    if bar_probe.size == 0 or float(bar_probe.mean()) < 40.0:
        return {"us_space": None, "ussr_space": None, "us_mil_ops": None, "ussr_mil_ops": None}

    # Playdek scales the top HUD horizontally around x=0.5 for widescreen 16:9 (1600x900 / 1920x1080)
    # relative to 16:10 (aspect=1.60), keeping 16:10 / 4:3 byte-identical (sx_hud = 1.0).
    aspect_hud = float(w) / float(max(1, h))
    sx_hud = (1.60 / aspect_hud) if aspect_hud > 1.62 else 1.0

    def _hud_x(ref_x: float) -> float:
        return 0.5 + (ref_x - 0.5) * sx_hud

    ussr_space = 0
    us_space = 0
    for i in range(8):
        cx = _hud_x(0.293 + (i + 0.5) * 0.0170)
        half_w = 0.005 * sx_hud
        x0, x1 = int((cx - half_w) * w), int((cx + half_w) * w)
        p_r = frame[int(0.053 * h) : int(0.058 * h), x0:x1]
        if p_r.size > 0:
            br, gr, rr = float(p_r[:, :, 0].mean()), float(p_r[:, :, 1].mean()), float(p_r[:, :, 2].mean())
            if rr > 100.0 and gr < 70.0 and br < 55.0:
                ussr_space += 1
        p_u = frame[int(0.064 * h) : int(0.069 * h), x0:x1]
        if p_u.size > 0:
            bu, _gu, ru = float(p_u[:, :, 0].mean()), float(p_u[:, :, 1].mean()), float(p_u[:, :, 2].mean())
            if bu > 100.0 and bu > ru + 35.0:
                us_space += 1

    ussr_mil = 0
    us_mil = 0
    for i in range(5):
        x0 = int(_hud_x(0.588 + i * 0.0245) * w)
        x1 = int(_hud_x(0.588 + (i + 1) * 0.0245) * w)
        p_mr = frame[int(0.051 * h) : int(0.059 * h), x0:x1]
        if p_mr.size > 0:
            br, gr, rr = float(p_mr[:, :, 0].mean()), float(p_mr[:, :, 1].mean()), float(p_mr[:, :, 2].mean())
            if rr > 85.0 and gr < 70.0 and br < 60.0:
                ussr_mil += 1
        p_mu = frame[int(0.063 * h) : int(0.071 * h), x0:x1]
        if p_mu.size > 0:
            bu, _gu, ru = float(p_mu[:, :, 0].mean()), float(p_mu[:, :, 1].mean()), float(p_mu[:, :, 2].mean())
            if bu > 95.0 and bu > ru + 25.0:
                us_mil += 1

    return {
        "us_space": us_space,
        "ussr_space": ussr_space,
        "us_mil_ops": us_mil,
        "ussr_mil_ops": ussr_mil,
    }


def _api_drag(
    hud_url: str,
    src_nx: float,
    src_ny: float,
    dst_nx: float,
    dst_ny: float,
    label: str = "import_drag",
    duration: float = 0.35,
) -> bool:
    """Execute a drag through :8770 `/api/drag_norm` (inheriting daemon Accessibility permissions)."""
    try:
        res = _req(
            f"{hud_url}/api/drag_norm",
            {
                "src_nx": float(src_nx),
                "src_ny": float(src_ny),
                "dst_nx": float(dst_nx),
                "dst_ny": float(dst_ny),
                "label": label,
                "duration": float(duration),
            },
        )
        return bool(isinstance(res, dict) and res.get("ok"))
    except Exception:
        return False


def _scan_edge_map_countries(
    hud_url: str,
    perceptor: ScreenPerceptor,
    countries_xy: dict[str, list[float]],
    board: dict[int, tuple[int, int]],
) -> dict[int, tuple[int, int]]:
    """Pan map down (Nordics) and up (Argentina/far South) to capture all 84/84 countries, then recenter."""
    merged = dict(board)
    # Use empty Pacific Ocean x=0.08 (matching `_restore_map_pan`) instead of x=0.30 (over South America tiles)
    # so drags are never swallowed by country boxes and never leave dy=+0.060 drift after `--mode resume`!
    drag_x = 0.08
    # 1. Pan DOWN to reveal Nordics (Norway, Sweden, Finland, Denmark: ny < 0.14)
    if _api_drag(hud_url, drag_x, 0.28, drag_x, 0.66, label="FullScan Pan North (Nordics)", duration=0.38):
        time.sleep(0.42)
        f_top = _capture_raw(hud_url)
        if f_top is not None:
            top_board = read_board_countries_from_frame(perceptor, f_top, countries_xy, existing_board=merged)
            for cid_str, (_nx, ny) in countries_xy.items():
                cid = int(cid_str)
                if cid in top_board and (cid not in merged or float(ny) < 0.14):
                    merged[cid] = top_board[cid]

    # 2. Pan UP twice to reveal far South (Argentina, Uruguay, Chile: ny > 0.72)
    if _api_drag(hud_url, drag_x, 0.66, drag_x, 0.28, label="FullScan Pan South #1", duration=0.38):
        time.sleep(0.35)
        _api_drag(hud_url, drag_x, 0.66, drag_x, 0.28, label="FullScan Pan South #2", duration=0.38)
        time.sleep(0.42)
        f_bot = _capture_raw(hud_url)
        if f_bot is not None:
            bot_board = read_board_countries_from_frame(perceptor, f_bot, countries_xy, existing_board=merged)
            for cid_str, (_nx, ny) in countries_xy.items():
                cid = int(cid_str)
                if cid in bot_board and (cid not in merged or float(ny) > 0.72):
                    merged[cid] = bot_board[cid]

    # 3. Closed-loop restore back to default center (|dy| < 0.008)
    prev_dy: float | None = None
    gain = 0.58
    for attempt in range(7):
        f_chk = _capture_raw(hud_url)
        if f_chk is None:
            break
        cur_dy = detect_camera_dy(f_chk)
        if abs(cur_dy) < 0.008:
            break
        if prev_dy is not None and (prev_dy * cur_dy < 0):
            gain *= 0.5
        prev_dy = cur_dy
        mag = max(0.030, min(0.095, abs(cur_dy) * gain + 0.010))
        if cur_dy > 0:
            y0, y1 = 0.54, max(0.32, 0.54 - mag)
        else:
            y0, y1 = 0.36, min(0.58, 0.36 + mag)
        _api_drag(hud_url, drag_x, y0, drag_x, y1, label=f"FullScan Recenter #{attempt + 1}", duration=0.40)
        time.sleep(0.36)
    return merged


def _card_allowed_for_turn(card_id: int, turn: int) -> bool:
    """Return True iff card_id belongs to an Era already shuffled into play by `turn`."""
    meta = CARDS_BY_ID.get(int(card_id))
    if not meta:
        return False
    age = str(meta.get("age", meta.get("era", ""))).lower()
    if turn <= 3:
        return "early" in age
    if turn <= 7:
        return ("early" in age) or ("mid" in age)
    return True


def _scan_card_pile_tab(
    hud_url: str,
    perceptor: ScreenPerceptor,
    tab_x: float,
    tab_label: str,
    exclude_ids: set[int] | None = None,
    max_scrolls: int = 5,
    turn: int = 10,
) -> list[int] | None:
    """Click Playdek's DISCARD or REMOVED tab, verify the tab actually switched off PLAYER HAND
    (returning None if occluded by a modal so an unreadable tab never falsely wipes DISCARD_PILE to []),
    scroll BOTH left and right to cover the full tray, filter out impossible future-era OCR glitches,
    and return all unique card IDs.
    """
    excl = set(exclude_ids or set()) | {6}
    _req(f"{hud_url}/api/click_norm", {"nx": float(tab_x), "ny": 0.798, "label": f"Open {tab_label} Tab"})
    time.sleep(0.45)
    f_chk_tab = _capture_raw(hud_url)
    if f_chk_tab is None or (f_chk_tab.size > 0 and int(f_chk_tab.max()) > 0 and is_player_hand_tab_active(f_chk_tab)):
        return None
    found: set[int] = set()

    def _collect_page(prefetched: np.ndarray | None = None) -> int:
        f_tab = prefetched if prefetched is not None else _capture_raw(hud_url)
        if f_tab is None:
            return 0
        raw = [c.to_dict() for c in perceptor.detect_hand_cards(f_tab, [0.04, 0.81, 0.96, 0.95])]
        # Filter by era BEFORE slot-dedup so a future-era fuzzy ghost (e.g. 'Puppet Governments' on T2)
        # never outscores the real Early War card ('Socialist Governments') at the same x-slot!
        era_raw = [c for c in raw if _card_allowed_for_turn(int(c["card_id"]), turn)]
        clean = _dedup_cards(era_raw)
        for c in clean:
            cid = int(c["card_id"])
            if cid not in excl and float(c.get("match_score", 0.0)) >= 0.72:
                found.add(cid)
        return len(clean)

    first_cnt = _collect_page(f_chk_tab)
    if first_cnt >= 9:
        # 1. Scroll ALL THE WAY LEFT first (Playdek remembers prior scroll position!)
        for l_idx in range(3):
            before_l = len(found)
            if not _api_drag(hud_url, 0.14, 0.88, 0.86, 0.88, label=f"Scroll {tab_label} Left #{l_idx + 1}", duration=0.38):
                break
            time.sleep(0.38)
            _collect_page()
            if len(found) == before_l and l_idx >= 1:
                break
        # 2. Scroll ALL THE WAY RIGHT to capture every card through the far right end!
        unchanged_r = 0
        for r_idx in range(max_scrolls):
            before_r = len(found)
            if not _api_drag(hud_url, 0.86, 0.88, 0.14, 0.88, label=f"Scroll {tab_label} Right #{r_idx + 1}", duration=0.38):
                break
            time.sleep(0.38)
            _collect_page()
            if len(found) == before_r:
                unchanged_r += 1
                if unchanged_r >= 2:
                    break
            else:
                unchanged_r = 0
    return sorted(found)


def _restore_active_opponent_event_response(
    engine_url: str,
    top_txt: str,
    floating_card: tuple[int, str] | None,
    us_hand: list[int],
    player: str,
    phase: str,
) -> dict[str, Any] | None:
    """If Steam is currently prompting US to respond to an opponent-played Event (e.g. USSR Truman Doctrine*
    'Remove Influence in 1 Countries', Blockade 'Discard', CIA Created 'Select Use'), advance shadow from
    USSR SELECT_CARD -> SelectCard #<fc_cid> -> EVENT_FIRST so shadow lands directly on US's response prompt!
    """
    from alpha_struggle.steam_bridge.playdek_ui import is_map_influence_prompt

    if phase != "ACTION_ROUND" or player != "USSR" or floating_card is None:
        return None
    fc_cid, fc_name = int(floating_card[0]), str(floating_card[1])
    if fc_cid == 6 or fc_cid in set(us_hand):
        return None
    top_flat = re.sub(r"[^a-z0-9]", "", top_txt.lower())
    is_us_event_prompt = is_map_influence_prompt(top_txt) or any(
        k in top_flat
        for k in (
            "discard",
            "blockade",
            "westgermany",
            "selectuse",
            "foroperations",
            "useforevent",
            "selectwar",
            "selectaregion",
            "chernobyl",
            "olympic",
            "summit",
            "reveal",
            "returnacard",
        )
    )
    if not is_us_event_prompt:
        return None
    try:
        ens = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": fc_cid})
        if not ens.get("ok", True):
            return None
        legal = _req(f"{engine_url}/legal_actions").get("actions", [])
        sel = next((a for a in legal if a.get("target_card_id") == fc_cid), None)
        if sel is None:
            return None
        _req(f"{engine_url}/commit_action", {"flat_action_id": sel["flat_action_id"]})
        for _ in range(3):
            sh = _req(f"{engine_url}/summary")
            if sh.get("decision_player") == "US":
                print(
                    f"[import_steam] Restored active opponent-event response -> USSR #{fc_cid} ({fc_name}) "
                    f"EVENT_FIRST -> US {sh['decision_type']} (rcid={sh.get('resolving_card_id')})",
                    flush=True,
                )
                return sh
            if sh.get("decision_player") != "USSR":
                break
            leg2 = _req(f"{engine_url}/legal_actions").get("actions", [])
            ev_act = next(
                (
                    a
                    for a in leg2
                    if a.get("semantic_button") in ("play_mode_event_first", "play_mode_event", "timing_event_first")
                    or "event" in str(a.get("action_name", "")).lower()
                ),
                None,
            )
            if ev_act is None:
                break
            _req(f"{engine_url}/commit_action", {"flat_action_id": ev_act["flat_action_id"]})
        sh_end = _req(f"{engine_url}/summary")
        if sh_end.get("decision_player") == "US":
            print(
                f"[import_steam] Restored active opponent-event response -> USSR #{fc_cid} ({fc_name}) "
                f"EVENT_FIRST -> US {sh_end['decision_type']} (rcid={sh_end.get('resolving_card_id')})",
                flush=True,
            )
            return sh_end
    except Exception as exc:
        print(f"[import_steam] Opponent-event response restore skipped ({exc})", flush=True)
    return None


def _scan_active_effect_card_ids(
    hud_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
) -> dict[str, Any]:
    """Read active persistent effect icons under the US/USSR bars by briefly opening & closing each icon's card popup.

    Returns dict with `active_card_ids` plus side-specific flags (`purge_us`, `purge_ussr`, `cmc_us`, `cmc_ussr`).
    """
    from alpha_struggle.steam_bridge.playdek_ui import detect_active_effect_icon_slots, parse_effect_card_popup

    slots = detect_active_effect_icon_slots(frame)
    out: dict[str, Any] = {
        "active_card_ids": [],
        "purge_us": None,
        "purge_ussr": None,
        "cmc_us": None,
        "cmc_ussr": None,
    }
    if not slots:
        return out
    active_cids: list[int] = []
    for slot in slots:
        sx, sy = float(slot["click_xy"][0]), float(slot["click_xy"][1])
        side = str(slot.get("side", "left"))
        _req(f"{hud_url}/api/click_norm", {"nx": sx, "ny": sy, "label": f"FullScan Effect {side}"})
        time.sleep(0.42)
        f_pop = _capture_raw(hud_url)
        if f_pop is None:
            continue
        top_check = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_pop, [0.22, 0.06, 0.78, 0.14])))
        if any(k in top_check for k in ("cuban", "missile", "cancelcuban", "westgermanyorturkey")):
            # Clicked interactive US Cuban Missile Crisis icon -> back out cleanly without removing influence!
            active_cids.append(40)
            if side == "left":
                out["cmc_us"] = True
            else:
                out["cmc_ussr"] = True
            bot_items = ocr_roi(perceptor, f_pop, [0.76, 0.65, 0.99, 0.79])
            cancel_xy = next(
                (cxy for t, _, cxy in bot_items if float(cxy[0]) >= 0.84 and re.sub(r"[^a-z]", "", t.lower()) in ("cancel", "back", "decline")),
                None,
            )
            if cancel_xy is not None:
                _req(f"{hud_url}/api/click_norm", {"nx": cancel_xy[0], "ny": cancel_xy[1], "label": "Cancel CMC Effect Scan"})
            else:
                _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Back CMC Effect Scan"})
            time.sleep(0.40)
            continue
        roi = [0.00, 0.19, 0.24, 0.66] if side == "left" else [0.76, 0.19, 1.00, 0.66]
        pop_lines = [t for t, _, _ in ocr_roi(perceptor, f_pop, roi)]
        cid = parse_effect_card_popup(pop_lines)
        if cid is not None:
            cid_i = int(cid)
            active_cids.append(cid_i)
            if cid_i == 31:
                if side == "left":
                    out["purge_us"] = True
                else:
                    out["purge_ussr"] = True
            elif cid_i == 40:
                if side == "left":
                    out["cmc_us"] = True
                else:
                    out["cmc_ussr"] = True
        # Click empty Pacific Ocean (0.120, 0.700) to dismiss the side effect card popup reliably
        # (re-clicking the icon at (sx, sy) can leave a right-edge Red Scare/Purge white popup open over (0.96, 0.42)!).
        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": f"Close Effect {side}"})
        time.sleep(0.30)
    out["active_card_ids"] = sorted(set(active_cids))
    return out


def _resolve_import_turn(
    hud_turn: int | None,
    floor_turn: int,
    allow_turn_regression: bool = False,
    confirm_turn_fn=None,
) -> tuple[int, str]:
    """Resolve the live Turn number during import_live_steam_state.

    - Twilight Struggle only has Turns 1..10, so floor_turn is capped at 10 (prevents a
      phantom-terminal shadow Turn 11 from clamping real Turn 10 back up to 11).
    - Single-frame wild OCR drops (e.g. bold '09' -> '1' or '7') are still rejected.
    - A 1-turn rollback (`hud_turn == floor_turn - 1`, e.g. Match 32 T8 AR7 empty-hand
      where shadow prematurely advanced to T9 while Steam stayed on T8 AR7) is accepted
      when `confirm_turn_fn` confirms the exact same Turn on a second live frame!
    """
    turn = int(hud_turn) if hud_turn else 1
    capped_floor = min(10, max(1, int(floor_turn or 1)))
    if allow_turn_regression or capped_floor <= 1 or turn >= capped_floor:
        return min(10, max(1, turn)), "direct"
    if turn == capped_floor - 1 and confirm_turn_fn is not None:
        try:
            turn2 = confirm_turn_fn()
            if turn2 is not None and int(turn2) == turn:
                return turn, "confirmed_rollback"
        except Exception:
            pass
    return capped_floor, "clamped"


def import_live_steam_state(
    hud_url: str,
    engine_url: str,
    flags: list[str] | None = None,
    override_phase: str | None = None,
    override_player: str | None = None,
    override_ar: int | None = None,
    min_turn: int | None = None,
    allow_turn_regression: bool = False,
    full_scan: bool = False,
    scan_edges: bool = False,
    scan_piles: bool = False,
    my_side: str = "US",
    forced_card_id: int | None = None,
    forced_card_player: str | None = None,
) -> dict[str, Any]:
    my_side_u = str(my_side or "US").upper()
    perceptor = ScreenPerceptor()
    # Ensure :8770 actuator is armed for live clicks/drags before dismissing banners or scanning tabs!
    try:
        _req(f"{hud_url}/api/dry_run", {"dry_run": False})
    except Exception:
        pass
    frame = _capture_raw(hud_url)
    # Dismiss any Round/Turn Continue banner, End-of-Turn curtain, or open info/scoring modal before scanning!
    for _dismiss_i in range(6):
        cont_items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
        cont_hit = next((cxy for t, _, cxy in cont_items if "continue" in t.lower()), None)
        if cont_hit is not None:
            _req(f"{hud_url}/api/click_norm", {"nx": cont_hit[0], "ny": cont_hit[1], "label": "Dismiss Banner Before Import"})
            time.sleep(0.95)
            frame = _capture_raw(hud_url)
            continue
        if has_modal_confirm_circle(frame):
            mx, my = find_modal_confirm_xy(frame)
            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Modal Before Import"})
            time.sleep(0.85)
            frame = _capture_raw(hud_url)
            continue
        # If Playdek is mid-transition on End of Turn (before next Turn's Headline deal finishes), wait briefly!
        top_probe = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.04, 0.78, 0.13])))
        if "endofturn" in top_probe or "dofturn" in top_probe:
            time.sleep(0.90)
            frame = _capture_raw(hud_url)
            continue
        break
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
        from alpha_struggle.steam_bridge.window_io import select_default_layout_profile

        tag = "mac" if sys.platform == "darwin" else "win"
        for cand in (select_default_layout_profile(ROOT), ROOT / "configs" / f"steam_layout_{tag}.json", ROOT / "configs" / "steam_layout_win.json"):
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

    # Re-center severely panned map camera (e.g. left shifted south at dy=-0.08 after a South America coup)
    # BEFORE scanning the 84 board countries so Canada/UK/West Germany/East Germany/Poland are not clipped off-screen!
    if frame is not None and not full_scan:
        cur_imp_dy = detect_camera_dy(frame)
        if abs(cur_imp_dy) >= 0.035:
            try:
                from scripts.play_vs_steam_ai import _restore_map_pan

                _restore_map_pan(hud_url, "down" if cur_imp_dy > 0 else "up")
                f_rec_imp = _capture_raw(hud_url)
                if f_rec_imp is not None:
                    frame = f_rec_imp
            except Exception:
                pass

    from alpha_struggle.steam_bridge.playdek_ui import read_floating_event_card

    hud = read_top_hud(perceptor, frame)
    pre_top_txt = " ".join(t for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.06, 0.78, 0.14]))
    floating_card = read_floating_event_card(perceptor, frame)
    cc = read_china_card_and_hand_counts(perceptor, frame)
    sp_mil = read_space_and_milops(frame)
    board = read_board_countries_from_frame(perceptor, frame, countries_xy, existing_board=existing_board or None)
    raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
    clean_cards = _dedup_cards(raw_cards)
    us_hand = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]

    raw_hud_turn = int(hud["turn"]) if hud.get("turn") else 1
    floor_turn = int(min_turn) if min_turn is not None else max(1, int(cur_sh_meta.get("turn") or 1))

    def _confirm_turn_second_frame() -> int | None:
        time.sleep(0.25)
        f_chk = _capture_raw(hud_url)
        if f_chk is None:
            return None
        h_chk = read_top_hud(perceptor, f_chk)
        return int(h_chk["turn"]) if h_chk.get("turn") else None

    turn, turn_reason = _resolve_import_turn(
        raw_hud_turn,
        floor_turn,
        allow_turn_regression=allow_turn_regression,
        confirm_turn_fn=_confirm_turn_second_frame,
    )
    if turn_reason == "confirmed_rollback":
        print(
            f"[import_steam] Confirmed 1-turn rollback T{turn} (shadow prematurely at T{floor_turn}) across 2 frames -> accepting T{turn}",
            flush=True,
        )
    elif turn_reason == "clamped":
        print(
            f"[import_steam] Ignoring regressive Turn OCR T{raw_hud_turn} < shadow T{min(10, floor_turn)} -> keeping T{turn}",
            flush=True,
        )
    is_hl = bool(hud.get("is_headline", False))
    ar = int(override_ar) if override_ar is not None else (0 if is_hl else int(hud.get("ar") or 1))
    phase = override_phase or ("HEADLINE" if is_hl else "ACTION_ROUND")
    player = override_player or (hud.get("active_side") or my_side_u)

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
    elif existing_board:
        # Preserve off-screen clipped edge countries (Nordics ny < 0.11, Argentina/Uruguay ny > 0.77)
        # that are outside the centered viewport so a mid-game re-import NEVER wipes e.g. USSR's
        # Argentina 0/2 or Uruguay 0/2 to 0/0 (which later tricks Puppet Governments into clicking them!).
        for cid_ex, pair_ex in existing_board.items():
            if cid_ex not in board:
                board[cid_ex] = pair_ex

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

    discard_pile: list[int] | None = None
    removed_pile: list[int] | None = None
    active_effect_info: dict[str, Any] = {"active_card_ids": []}
    if full_scan:
        print("[import_steam] Full-state scan: panning edge countries (Nordics/South), DISCARD, REMOVED & active effect icons...", flush=True)
        board = _scan_edge_map_countries(hud_url, perceptor, countries_xy, board)
        us_hand_set = set(us_hand)
        if floating_card is not None:
            us_hand_set.add(int(floating_card[0]))
        discard_pile = _scan_card_pile_tab(hud_url, perceptor, 0.276, "DISCARD", exclude_ids=us_hand_set, turn=turn)
        removed_pile = _scan_card_pile_tab(
            hud_url, perceptor, 0.439, "REMOVED", exclude_ids=us_hand_set | set(discard_pile or []), turn=turn
        )
        # Always switch back to PLAYER HAND tab cleanly before scanning active effect icons / starting play!
        _req(f"{hud_url}/api/click_norm", {"nx": 0.112, "ny": 0.798, "label": "Return To Player Hand Tab"})
        time.sleep(0.40)
        f_back = _capture_raw(hud_url)
        if f_back is not None:
            active_effect_info = _scan_active_effect_card_ids(hud_url, perceptor, f_back)
        active_effect_cids = active_effect_info.get("active_card_ids") or []
        print(
            f"[import_steam] Full scan piles -> DISCARD ({len(discard_pile) if discard_pile is not None else 'skip'}): "
            f"{[CARDS_BY_ID.get(c, {}).get('name', f'#{c}') for c in (discard_pile or [])]} | "
            f"REMOVED ({len(removed_pile) if removed_pile is not None else 'skip'}): "
            f"{[CARDS_BY_ID.get(c, {}).get('name', f'#{c}') for c in (removed_pile or [])]} | "
            f"Effects ({len(active_effect_cids)}): {[CARDS_BY_ID.get(c, {}).get('name', f'#{c}') for c in active_effect_cids]}",
            flush=True,
        )
    else:
        if scan_edges:
            print("[import_steam] Edge-country scan: panning Nordics & far South (Argentina/Uruguay) to refresh off-screen tiles...", flush=True)
            board = _scan_edge_map_countries(hud_url, perceptor, countries_xy, board)
        if scan_piles:
            us_hand_set = set(us_hand)
            if floating_card is not None:
                us_hand_set.add(int(floating_card[0]))
            discard_pile = _scan_card_pile_tab(hud_url, perceptor, 0.276, "DISCARD", exclude_ids=us_hand_set, turn=turn)
            removed_pile = _scan_card_pile_tab(
                hud_url, perceptor, 0.439, "REMOVED", exclude_ids=us_hand_set | set(discard_pile or []), turn=turn
            )
            _req(f"{hud_url}/api/click_norm", {"nx": 0.112, "ny": 0.798, "label": "Return To Player Hand Tab"})
            time.sleep(0.38)
            print(
                f"[import_steam] Live pile sync -> DISCARD ({len(discard_pile) if discard_pile is not None else 'skip'}), "
                f"REMOVED ({len(removed_pile) if removed_pile is not None else 'skip'})",
                flush=True,
            )

    # Summarize non-zero countries
    populated = [(cid, COUNTRIES_BY_ID[cid]["name"], uv, rv) for cid, (uv, rv) in sorted(board.items()) if uv > 0 or rv > 0]
    print(
        f"[import_steam] Read T{turn} AR{ar} {phase} ({player}) | VP={hud.get('vp')} DEFCON={hud.get('defcon')} "
        f"| Space={sp_mil['us_space']}/{sp_mil['ussr_space']} MilOps={sp_mil['us_mil_ops']}/{sp_mil['ussr_mil_ops']} "
        f"| China={cc['china_card_holder']}({'UP' if cc['china_card_playable'] else 'DOWN'}) "
        f"| {my_side_u} hand ({len(us_hand)}): {[c['name'] for c in clean_cards if c['card_id'] != 6]}",
        flush=True,
    )
    print(f"[import_steam] Populated countries ({len(populated)}): {[(nm, f'{u}/{r}') for _, nm, u, r in populated]}", flush=True)

    payload: dict[str, Any] = {
        "turn": turn,
        "ar": ar,
        "phase": phase,
        "decision_player": player,
        "vp": int(hud["vp"]) if hud.get("vp") is not None else (int(cur_sh_meta.get("vp", 0)) if not full_scan else 0),
        "defcon": int(hud["defcon"]) if hud.get("defcon") is not None else (int(cur_sh_meta.get("defcon", 5)) if not full_scan else 5),
        "us_space": sp_mil["us_space"],
        "ussr_space": sp_mil["ussr_space"],
        "us_mil_ops": sp_mil["us_mil_ops"],
        "ussr_mil_ops": sp_mil["ussr_mil_ops"],
        "china_card_holder": cc["china_card_holder"],
        "china_card_playable": cc["china_card_playable"],
        "countries": {str(cid): [uv, rv] for cid, (uv, rv) in board.items()},
        "flags": list(flags or []),
        "preserve_existing": not full_scan,
    }
    if my_side_u == "USSR":
        payload["ussr_hand"] = us_hand
        payload["us_hand_count"] = cc.get("us_hand_count")
    else:
        payload["us_hand"] = us_hand
        payload["ussr_hand_count"] = cc.get("ussr_hand_count")
    if discard_pile is not None:
        payload["discard_pile"] = discard_pile
    if removed_pile is not None:
        payload["removed_pile"] = removed_pile
    if forced_card_id is not None and int(forced_card_id) > 0:
        payload["forced_card_id"] = int(forced_card_id)
        payload["forced_card_player"] = str(forced_card_player or my_side_u).upper()
    res = _req(f"{engine_url}/import_board_state", payload)
    if full_scan and active_effect_info.get("active_card_ids"):
        try:
            eff_payload: dict[str, Any] = {
                "active_card_ids": active_effect_info["active_card_ids"],
                "clear_missing": True,
            }
            for k_side in ("purge_us", "purge_ussr", "cmc_us", "cmc_ussr"):
                if active_effect_info.get(k_side) is not None:
                    eff_payload[k_side] = active_effect_info[k_side]
            _req(f"{engine_url}/sync_active_effects", eff_payload)
        except Exception:
            pass
    # If Steam is mid-event waiting for US to respond to an opponent-played Event (e.g. USSR Truman Doctrine*
    # prompting "Remove Influence in 1 Countries"), advance shadow into US's exact in-event decision!
    if my_side_u == "US":
        ev_restored = _restore_active_opponent_event_response(
            engine_url,
            pre_top_txt,
            floating_card,
            us_hand,
            player,
            phase,
        )
        if ev_restored is not None:
            res = ev_restored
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
    p.add_argument("--fast", action="store_true", help="Skip panning edge countries & scanning DISCARD/REMOVED/effect tabs.")
    p.add_argument("--side", default="US", choices=("US", "USSR", "us", "ussr"), help="Local player side (default: US).")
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
        full_scan=not args.fast,
        my_side=args.side.upper(),
    )


if __name__ == "__main__":
    main()
