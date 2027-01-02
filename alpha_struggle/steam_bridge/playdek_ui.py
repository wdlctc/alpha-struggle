"""Playdek Steam Twilight Struggle UI perception & event/modal resolution helpers.

Shared by `scripts/play_vs_steam_ai.py` and `scripts/auto_play_steam.py` so both modes benefit
from exact Top-HUD VP/DEFCON/Turn/AR reading, universal event modal detection, floating card
tracking, and branch/DEFCON/region button matching.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from alpha_struggle.steam_bridge.perception import ScreenPerceptor, match_card_title
from alpha_struggle.steam_bridge.shadow_sync import COUNTRIES_BY_ID


def ocr_roi(perceptor: ScreenPerceptor | None, frame: np.ndarray, roi: list[float]) -> list[tuple[str, float, list[float]]]:
    if perceptor is None:
        return []
    boxes = perceptor.ocr_roi(frame, roi)
    return [
        (b.text.strip(), float(b.score), [round(float(b.center_norm[0]), 4), round(float(b.center_norm[1]), 4)])
        for b in boxes
    ]


def _scale_center_x(x_43: float, w: int, h: int) -> float:
    """Map a centered-HUD normalized x coordinate calibrated at 4:3 (1024x768) to any aspect ratio w/h.

    Playdek's Unity Canvas scales by screen height anchored to horizontal center (0.5), so
    `x(A) = 0.5 + (x_43 - 0.5) * (4/3) / A`. At 4:3 (A = 4/3) this is exact identity.
    """
    aspect = float(w) / max(float(h), 1.0)
    return 0.5 + (float(x_43) - 0.5) * ((4.0 / 3.0) / aspect)


def detect_defcon_from_top_bar(frame: np.ndarray) -> int | None:
    """Detect active DEFCON (1..5) from Playdek's top HUD bar in <0.1ms via bright-red/white box highlight.

    Playdek renders the 5 DEFCON boxes across x=[0.605..0.750], y=[0.006..0.052] at 4:3 (1024x768)
    and scales them around x=0.5 for wider aspect ratios (e.g. 16:10 1024x640 on macOS).
    The active level is bright saturated red with a bright white glyph, while inactive levels
    are dark maroon.
    """
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return None
    scores: list[tuple[float, int]] = []
    for i in range(5):
        x0 = _scale_center_x(0.605 + i * 0.029, w, h)
        x1 = _scale_center_x(0.605 + i * 0.029 + 0.026, w, h)
        crop = frame[int(0.006 * h) : int(0.052 * h), int(x0 * w) : int(x1 * w)]
        if crop.size == 0:
            scores.append((0.0, i + 1))
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bright_red = float(((hsv[:, :, 1] > 130) & (hsv[:, :, 2] > 130)).mean())
        bright_white = float(((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 195)).mean())
        scores.append((bright_red + bright_white, i + 1))
    scores.sort(reverse=True)
    best_sc, best_level = scores[0]
    second_sc = scores[1][0] if len(scores) > 1 else 0.0
    if best_sc >= 0.12 and best_sc >= second_sc * 1.8:
        return best_level
    return None


def read_top_hud(perceptor: ScreenPerceptor, frame: np.ndarray) -> dict[str, Any]:
    """Read live VP (signed: +US / -USSR), DEFCON (1..5), Turn (1..10), AR, and active side from top HUD."""
    h, w = frame.shape[:2]
    defcon = detect_defcon_from_top_bar(frame)

    # 1. VP box color sign (4:3 [0.422..0.483], scaled around x=0.5 for 16:10 / 16:9)
    vp_x0 = _scale_center_x(0.422, w, h)
    vp_x1 = _scale_center_x(0.483, w, h)
    split_x = _scale_center_x(0.484, w, h)
    vp_crop = frame[int(0.005 * h) : int(0.075 * h), int(vp_x0 * w) : int(vp_x1 * w)]
    vp_sign = 0
    if vp_crop.size > 0:
        b, _g, r = vp_crop.mean(axis=(0, 1))
        if b > r + 22.0:
            vp_sign = 1
        elif r > b + 22.0:
            vp_sign = -1

    # 2. OCR VP + Turn + AR strip (4:3 [0.415..0.562, 0.002..0.078])
    hud_x0 = _scale_center_x(0.415, w, h)
    hud_x1 = _scale_center_x(0.562, w, h)
    hud_boxes = ocr_roi(perceptor, frame, [hud_x0, 0.002, hud_x1, 0.078])
    vp_val: int | None = None
    vp_label_sign: int | None = None
    turn_val: int | None = None
    ar_val: int | None = None
    active_side: str | None = None
    is_headline = False

    for text, _sc, cxy in hud_boxes:
        cx, cy = cxy
        t_clean = text.strip()
        tl = t_clean.lower()
        tflat = re.sub(r"[^a-z0-9]", "", tl)

        # Left half (cx < split_x): VP digits / side label
        if cx < split_x:
            if cy < 0.055:
                m_vp = re.search(r"\b(\d{1,2})\b", t_clean)
                if m_vp:
                    v = int(m_vp.group(1))
                    # Playdek VP=0 is ALWAYS neutral grey ("EVEN", vp_sign==0); a solid red (USSR) or
                    # blue (US) VP box can NEVER have value 0 (reject "6"->"0" / Turn-"03" bleed misreads!).
                    if v == 0:
                        if vp_sign == 0:
                            vp_val = 0
                    elif 1 <= v <= 25 and vp_sign != 0:
                        vp_val = vp_sign * min(20, v)
            else:
                if "ussr" in tflat:
                    vp_label_sign = -1
                    if vp_sign == 0:
                        vp_sign = -1
                elif "us" in tflat:
                    vp_label_sign = 1
                    if vp_sign == 0:
                        vp_sign = 1
                elif "even" in tflat:
                    vp_label_sign = 0
        # Right half (cx >= split_x): Turn digits (top) & AR / Headline label (bottom)
        else:
            if cy < 0.055:
                t_norm = (
                    t_clean.replace("O", "0")
                    .replace("o", "0")
                    .replace("Q", "0")
                    .replace("D", "0")
                    .replace("I", "1")
                    .replace("l", "1")
                    .replace("|", "1")
                    .replace("g", "9")
                    .replace("q", "9")
                )
                m_t = re.search(r"\b(\d{1,2})\b", t_norm)
                if m_t:
                    tv = int(m_t.group(1))
                    if 1 <= tv <= 10:
                        turn_val = tv
            else:
                if "headline" in tflat or "head" in tflat:
                    is_headline = True
                    ar_val = 0
                m_ar = re.search(r"ar\s*(\d)", tl)
                if m_ar:
                    ar_val = int(m_ar.group(1))
                if "ussr" in tflat:
                    active_side = "USSR"
                elif "us" in tflat:
                    active_side = "US"

    # Dedicated clean-scale BGR Turn-digit fallback (48px target height matches RapidOCR DBNet/CRNN optimal scale)
    if turn_val is None or turn_val == 1:
        t_x0 = _scale_center_x(0.492, w, h)
        t_x1 = _scale_center_x(0.556, w, h)
        t_crop = frame[int(0.005 * h) : int(0.057 * h), int(t_x0 * w) : int(t_x1 * w)]
        if t_crop.size > 0:
            scale_t = 48.0 / max(1, t_crop.shape[0])
            interp_t = cv2.INTER_AREA if scale_t < 1.0 else cv2.INTER_CUBIC
            rs_t = cv2.resize(t_crop, None, fx=scale_t, fy=scale_t, interpolation=interp_t)
            pad_t = cv2.copyMakeBorder(rs_t, 12, 12, 16, 16, cv2.BORDER_REPLICATE)
            if hasattr(perceptor, "ocr_crop_cached"):
                t_res = perceptor.ocr_crop_cached(pad_t, tag="turn48")
            else:
                ocr_fn = perceptor._get_ocr()
                t_res, _ = ocr_fn(pad_t)
            if t_res:
                for item in t_res:
                    t_norm = (
                        str(item[1])
                        .strip()
                        .replace("O", "0")
                        .replace("o", "0")
                        .replace("Q", "0")
                        .replace("I", "1")
                        .replace("l", "1")
                        .replace("g", "9")
                        .replace("q", "9")
                    )
                    m_t2 = re.search(r"(\d{1,2})", t_norm)
                    if m_t2:
                        tv2 = int(m_t2.group(1))
                        if 1 <= tv2 <= 10 and (turn_val is None or tv2 > 1):
                            turn_val = tv2
                            break
            # Secondary morphological-closing fallback: bridges Playdek's dark horizontal flip-clock
            # split line across white Turn digits (e.g. JPEG-compressed "09" misread as "U!" or empty).
            if turn_val is None:
                gray_t = cv2.cvtColor(t_crop, cv2.COLOR_BGR2GRAY)
                _, bw_t = cv2.threshold(gray_t, 130, 255, cv2.THRESH_BINARY)
                k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
                closed_t = cv2.morphologyEx(bw_t, cv2.MORPH_CLOSE, k_close)
                rs_c = cv2.resize(closed_t, None, fx=scale_t, fy=scale_t, interpolation=interp_t)
                pad_c = cv2.copyMakeBorder(rs_c, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=0)
                pad_c_bgr = cv2.cvtColor(pad_c, cv2.COLOR_GRAY2BGR)
                if hasattr(perceptor, "ocr_crop_cached"):
                    c_res = perceptor.ocr_crop_cached(pad_c_bgr, tag="turn48_closed")
                else:
                    ocr_fn_c = perceptor._get_ocr()
                    c_res, _ = ocr_fn_c(pad_c_bgr)
                if c_res:
                    for item in c_res:
                        t_norm = (
                            str(item[1])
                            .strip()
                            .replace("O", "0")
                            .replace("o", "0")
                            .replace("Q", "0")
                            .replace("I", "1")
                            .replace("l", "1")
                            .replace("g", "9")
                            .replace("q", "9")
                        )
                        m_t3 = re.search(r"(\d{1,2})", t_norm)
                        if m_t3:
                            tv3 = int(m_t3.group(1))
                            if 1 <= tv3 <= 10:
                                turn_val = tv3
                                break

    # Re-apply vp_sign if US/USSR text box came after digit box
    if vp_val is None and vp_sign != 0:
        for text, _sc, cxy in hud_boxes:
            if cxy[0] < split_x and cxy[1] < 0.055:
                m_vp = re.search(r"\b(\d{1,2})\b", text)
                if m_vp:
                    v = int(m_vp.group(1))
                    if 1 <= v <= 25:
                        vp_val = vp_sign * min(20, v)
                        break

    # Dedicated clean-scale 48px BGR VP-digit read whenever VP != 0 (colored blue/red box).
    # Dark ink on bright red/blue reads at 0.999 confidence at 48px BGR height, whereas inverted Otsu +
    # wide-strip scaling frequently misreads bold 2-digit VP (e.g. "16"->"7", "12"->"7", "18"->"1", "21"->"1").
    # Trust the 48px BGR read directly whenever it returns a valid 1..25 VP number (keeping wide-strip only as fallback).
    if vp_sign != 0:
        vp_d_crop = frame[int(0.005 * h) : int(0.058 * h), int(vp_x0 * w) : int(vp_x1 * w)]
        if vp_d_crop.size > 0:
            scale_v = 48.0 / max(1, vp_d_crop.shape[0])
            interp_v = cv2.INTER_AREA if scale_v < 1.0 else cv2.INTER_CUBIC
            rs_v = cv2.resize(vp_d_crop, None, fx=scale_v, fy=scale_v, interpolation=interp_v)
            pad_v = cv2.copyMakeBorder(rs_v, 12, 12, 16, 16, cv2.BORDER_REPLICATE)
            if hasattr(perceptor, "ocr_crop_cached"):
                v_res = perceptor.ocr_crop_cached(pad_v, tag="vp48")
            else:
                ocr_fn_v = perceptor._get_ocr()
                v_res, _ = ocr_fn_v(pad_v)
            if v_res:
                best_vp: tuple[float, int] | None = None
                for item in v_res:
                    v_norm = (
                        str(item[1])
                        .strip()
                        .replace("O", "0")
                        .replace("o", "0")
                        .replace("I", "1")
                        .replace("l", "1")
                    )
                    m_v2 = re.search(r"(\d{1,2})", v_norm)
                    if m_v2:
                        vv2 = int(m_v2.group(1))
                        sc2 = float(item[2]) if len(item) > 2 else 0.0
                        if 1 <= vv2 <= 25 and (best_vp is None or sc2 > best_vp[0]):
                            best_vp = (sc2, vv2)
                if best_vp is not None:
                    vp_val = vp_sign * min(20, best_vp[1])

    # Reject transient Playdek floating VP-gain popups (e.g. red USSR "+1" sliding over a blue "US"
    # VP box -> vp_sign=-1 while bottom label still reads "US" vp_label_sign=+1!).
    if vp_label_sign is not None and vp_sign != 0 and vp_label_sign != 0 and vp_label_sign != vp_sign:
        vp_val = None

    return {
        "vp": vp_val,
        "defcon": defcon,
        "turn": turn_val,
        "ar": ar_val,
        "active_side": active_side,
        "is_headline": is_headline,
    }


def detect_camera_offset(
    frame: np.ndarray,
    reference_eu_flag_y: float | None = None,
    reference_eu_flag_x: float | None = None,
) -> tuple[float, float]:
    """Detect Playdek 2D map-camera offset `(dx, dy)` in <0.3ms using the fixed Europe region banner.

    Playdek can auto-pan BOTH vertically (`dy`, e.g. Nordics/South America) AND horizontally (`dx`,
    e.g. `dx=-0.026` when USSR plays Formosan Resolution* / events near Taiwan or edges of the map!).
    At 4:3 (1024x768), the Europe flag bar sits at `(x=0.2894, y=0.2878)`.
    At 16:10 (1024x640), the default-camera Europe flag sits at `(x=0.3245, y=0.220)`.
    """
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return 0.0, 0.0
    aspect = float(w) / float(h)
    if reference_eu_flag_y is None:
        reference_eu_flag_y = 0.220 if aspect >= 1.48 else 0.2878
    ref_x = float(reference_eu_flag_x) if reference_eu_flag_x is not None else _scale_center_x(0.2894, w, h)
    # Widen horizontal search slightly vs [0.255..0.320] so horizontal pan up to |dx| <= 0.045 still finds the ribbon,
    # while staying strictly left of Spain/Portugal's purple box (x >= 0.365 on 16:9) so dimmed Europe banner during
    # #30 Decolonization never locks onto Spain/Portugal at y=0.30 (`dx=+0.035, dy=+0.074`)!
    eu_x0 = _scale_center_x(0.235, w, h)
    eu_x1 = _scale_center_x(0.312, w, h)
    y0_px = int(0.10 * h)
    y1_px = int(0.37 * h)
    strip = frame[y0_px:y1_px, int(eu_x0 * w) : int(eu_x1 * w)]
    if strip.size == 0:
        return 0.0, 0.0
    # Darkened modal overlays suppress map contrast and corrupt Europe-banner tracking
    if float(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).mean()) < 58.0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    sat_row = ((hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 75)).mean(axis=1)
    k_len = max(6, int(round(12 * h / 768.0)))
    kernel = np.ones(k_len, dtype=np.float32) / float(k_len)
    sm = np.convolve(sat_row, kernel, mode="same")
    sm_max = float(sm.max())
    # During DEFCON<=3 'Select Coup Country', Playdek dims the locked Europe banner so its smoothed
    # saturation drops to ~0.16..0.28 while surrounding ocean flanks stay near ~0.004 (50:1 SNR).
    if sm_max < 0.14:
        return 0.0, 0.0
    # A solid Turn Banner / Modal / Coup-restriction overlay overlapping the lower portion of the strip
    # (y=0.345..0.370) drives sat_row >> 0.45 all the way to the bottom edge — never confuse it with
    # the thin isolated Europe flag ribbon (which sits at y<=0.323 with pale ocean below it!).
    bot_tail_px = max(4, int(round(0.025 * h)))
    if float(sat_row[-bot_tail_px:].mean()) > 0.45:
        return 0.0, 0.0
    peak_idx = int(np.argmax(sm))
    # Verify the peak is a thin isolated horizontal ribbon (contiguous width <= 0.065*h) rather than a
    # tall banner/modal overlay, and drops back to low-saturation ocean on at least one adjacent flank.
    peak_thr = max(0.12 if sm_max < 0.28 else 0.24, sm_max * 0.55)
    lo = peak_idx
    while lo > 0 and sm[lo - 1] >= peak_thr:
        lo -= 1
    hi = peak_idx
    while hi + 1 < len(sm) and sm[hi + 1] >= peak_thr:
        hi += 1
    if (hi - lo + 1) > int(round(0.065 * h)):
        return 0.0, 0.0
    flank_off = max(k_len, int(round(0.042 * h)))
    flank_vals: list[float] = []
    if peak_idx - flank_off >= 0:
        flank_vals.append(float(sm[peak_idx - flank_off]))
    if peak_idx + flank_off < len(sm):
        flank_vals.append(float(sm[peak_idx + flank_off]))
    if flank_vals and min(flank_vals) > (0.08 if sm_max < 0.28 else 0.25):
        return 0.0, 0.0
    best_y = (y0_px + peak_idx) / float(h)
    dy = best_y - reference_eu_flag_y
    # Match 23 T3 AR1 regression: during DEFCON<=3 'Select Coup Country', Playdek dims the locked Europe
    # banner so sm_max drops to ~0.16..0.27 and only its upper purple edge survives thresholding, shifting
    # peak_idx up by ~17px (dy=-0.0189, dx=-0.0077) and missing small country hitboxes like Lebanon (#21).
    # Reject dimmed-edge jitter (sm_max < 0.28 and |dy| < 0.035) while preserving real Nordics/South pans!
    if sm_max < 0.28 and abs(dy) < 0.035:
        return 0.0, 0.0
    if abs(dy) < 0.005 or not (-0.12 <= dy <= 0.13):
        dy = 0.0
    else:
        dy = round(float(dy), 4)

    # Measure horizontal offset `dx` from the isolated Europe flag bar span at `best_y`
    dx = 0.0
    sx0 = max(0, int((ref_x - 0.105) * w))
    sx1 = min(w, int((ref_x + 0.095) * w))
    by0 = max(0, int((best_y - 0.015) * h))
    by1 = min(h, int((best_y + 0.015) * h))
    band = frame[by0:by1, sx0:sx1]
    if band.size > 0:
        bhsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        non_ocean = ((bhsv[:, :, 1] > 75) | (bhsv[:, :, 2] < 95)).mean(axis=0) > 0.30
        runs: list[tuple[int, int]] = []
        st: int | None = None
        for idx, val in enumerate(non_ocean):
            if val and st is None:
                st = idx
            elif not val and st is not None:
                runs.append((st, idx))
                st = None
        if st is not None:
            runs.append((st, len(non_ocean)))
        # Expected Europe banner width: ~0.060*w at 16:10, ~0.072*w at 4:3
        exp_w = 0.072 * min(1.0, (4.0 / 3.0) / max(aspect, 0.5))
        cands: list[tuple[float, float]] = []
        for a, b in runs:
            # Must be strictly isolated in ocean (never touching left USA flag or right crop border)
            if a <= 2 or b >= len(non_ocean) - 2:
                continue
            nw = (b - a) / float(w)
            if 0.72 * exp_w <= nw <= 1.32 * exp_w:
                sat_in = float(((bhsv[:, a:b, 1] > 95) & (bhsv[:, a:b, 2] > 65)).mean())
                if sat_in >= 0.08:
                    cx = (sx0 + (a + b) / 2.0) / float(w)
                    cands.append((abs(cx - ref_x), cx))
        if cands:
            cands.sort(key=lambda item: item[0])
            raw_dx = cands[0][1] - ref_x
            if abs(raw_dx) >= 0.004 and -0.065 <= raw_dx <= 0.065:
                dx = round(float(raw_dx), 4)
    return dx, dy


def detect_camera_dy(frame: np.ndarray, reference_eu_flag_y: float | None = None) -> float:
    """Detect Playdek vertical map-camera offset `dy` in <0.2ms (thin wrapper over `detect_camera_offset`)."""
    return detect_camera_offset(frame, reference_eu_flag_y=reference_eu_flag_y)[1]


def find_floating_event_card_xy(frame: np.ndarray) -> tuple[float, float]:
    """Find the rightmost active floating Event/Ops card in Playdek's lower-right dock.

    At 4:3 (1024x768), a single floating card sits at ~(0.790, 0.750) and a stacked second card
    sits at ~(0.842, 0.750). Both x positions scale around screen center via `_scale_center_x`
    (e.g. ~(0.742, 0.750) and ~(0.785, 0.750) at 16:10 1024x640).
    """
    h, w = frame.shape[:2]
    # Check whether a second bright card face occupies the stacked right slot (4:3 x=[0.835..0.875])
    rs_x0 = _scale_center_x(0.835, w, h)
    rs_x1 = _scale_center_x(0.875, w, h)
    right_slot = frame[int(0.70 * h) : int(0.79 * h), int(rs_x0 * w) : int(rs_x1 * w)]
    if right_slot.size > 0:
        gray = cv2.cvtColor(right_slot, cv2.COLOR_BGR2GRAY)
        if float((gray > 190).mean()) >= 0.22:
            return (round(_scale_center_x(0.842, w, h), 4), 0.750)
    return (round(_scale_center_x(0.790, w, h), 4), 0.750)


def read_floating_event_card(perceptor: ScreenPerceptor, frame: np.ndarray) -> tuple[int, str] | None:
    """OCR the active floating event card in Playdek's lower-right dock (auto-scaled for 16:10 & 4:3).

    Filters era/ops boilerplate and tries 1/2/3-line title windows before falling back to joined text so
    card titles below the artwork or adjacent numbers never dilute fuzzy matching.
    """
    fx, _fy = find_floating_event_card_xy(frame)
    x0 = max(0.66, fx - 0.068)
    x1 = min(0.92, max(fx + 0.068, 0.84))
    boxes = ocr_roi(perceptor, frame, [x0, 0.68, x1, 0.81])
    if not boxes:
        return None
    # Split side-by-side dual floating cards (e.g. T10 AR7 `#5 Five-Year Plan` at x~0.70 beside
    # `#63 Colonial Rear Guards` at x~0.79) by x-center so two adjacent cards never merge into a bogus match!
    # When two side-by-side cards appear, prioritize the RIGHT card (the newly triggered secondary event)
    # and then the LEFT card (the primary played card).
    def _match_box_group(grp: list[tuple[str, float, list[float]]]) -> tuple[int, str] | None:
        clean_lines: list[str] = []
        for t, _sc, _cxy in grp:
            s = t.strip()
            sf = re.sub(r"[^a-z]", "", s.lower())
            if not sf or sf in ("earlywar", "midwar", "latewar", "optional", "event"):
                continue
            clean_lines.append(s)
        for win in (1, 2, 3):
            for i in range(max(0, len(clean_lines) - win + 1)):
                cand = " ".join(clean_lines[i : i + win])
                if len(cand) > 64:
                    continue
                m = match_card_title(cand, min_score=0.72 if win == 1 else 0.70)
                if m is not None:
                    return int(m[0]), str(m[1])
        joined = " ".join(clean_lines or [t for t, _, _ in grp])
        m = match_card_title(joined, min_score=0.68)
        if m is not None:
            return int(m[0]), str(m[1])
        return None

    xs = [float(cxy[0]) for _t, _sc, cxy in boxes]
    if len(boxes) >= 2 and (max(xs) - min(xs)) >= 0.055:
        mid_x = 0.5 * (min(xs) + max(xs))
        left_grp = [b for b in boxes if float(b[2][0]) <= mid_x]
        right_grp = [b for b in boxes if float(b[2][0]) > mid_x]
        for grp in (right_grp, left_grp):
            if grp:
                hit = _match_box_group(grp)
                if hit is not None:
                    return hit
    return _match_box_group(boxes)


def is_map_influence_prompt(top_txt: str) -> bool:
    """Robustly detect Playdek map influence/country prompts even with RapidOCR typos like 'place7lnfluence' or 'selectcountrytomatchopponentinfluence'."""
    low = top_txt.lower()
    flat = re.sub(r"[^a-z]", "", low)
    if re.search(r"(?:place|add|remove)\s*\d*\s*(?:more\s*)?[il1]nf", low):
        return True
    if any(
        k in flat
        for k in (
            "removeinfluence",
            "placeinfluence",
            "addinfluence",
            "moreinfluence",
            "matchopponent",
            "selectcountry",
            "selectacountry",
            "selectcountries",
            "choosecountry",
            "chooseacountry",
            "relocate",
        )
    ):
        return True
    return False


def extract_prompt_count(top_txt: str) -> int | None:
    """Extract remaining count N from prompts like 'Place 7 Influence' / 'place6moreinfluence' / 'Remove 3 Influence'."""
    low = top_txt.lower()
    m = re.search(r"(?:place|add|remove)\s*(\d{1,2})\s*(?:more\s*)?[il1]nf", low)
    if m:
        return int(m.group(1))
    # Handle single-digit OCR confusion where '1' is read as 'l'/'i'/'|' (e.g. 'place l influence')
    if re.search(r"(?:place|add|remove)\s*[il|]\s*(?:more\s*)?[il1]nf", low):
        return 1
    # Strip Action Round / Turn prefixes and '5.5.r.' (OCR for 'U.S.S.R.') before bare-digit fallback
    cleaned = re.sub(r"\b(?:turn|ar)\s*\d{1,2}\b", " ", low)
    cleaned = re.sub(r"\b5\s*\.?\s*5\s*\.?\s*r\.?\b", " ", cleaned)
    m2 = re.search(r"\b(\d{1,2})\b", cleaned)
    return int(m2.group(1)) if m2 else None


def get_event_candidate_countries(card_id: int | None, countries: dict[str, list[float]]) -> list[int]:
    """Return prioritized legal candidate country IDs for a given Twilight Struggle event card.

    Battlegrounds are always prioritized first, and offscreen hand-tray countries (ny > 0.77)
    are deprioritized so clicks land cleanly on visible countries.
    """
    all_ids = [int(k) for k in countries.keys()]

    def _in_sub(cid: int, sub: str) -> bool:
        subs = [str(s).lower() for s in COUNTRIES_BY_ID.get(cid, {}).get("subregions", [])]
        return sub.lower() in subs

    def _region(cid: int) -> str:
        return str(COUNTRIES_BY_ID.get(cid, {}).get("region", "")).lower()

    if card_id == 105:  # Special Relationship -> UK-adjacent first (France, Benelux, Canada, Norway), then rest of WE
        uk_adj = [8, 6, 0, 2]
        rest_we = [c for c in all_ids if _in_sub(c, "Western Europe") and c not in uk_adj]
        return uk_adj + rest_we
    elif card_id in (23, 7):  # Marshall Plan, Socialist Governments -> Western Europe
        cands = [c for c in all_ids if _in_sub(c, "Western Europe")]
    elif card_id in (29, 14, 16):  # East European Unrest, Comecon, Warsaw Pact -> Eastern Europe
        cands = [c for c in all_ids if _in_sub(c, "Eastern Europe")]
    elif card_id == 22:  # Independent Reds -> Yugo, Rom, Bulg, Hung, Czech
        cands = [18, 19, 20, 17, 16]
    elif card_id in (19, 96, 99):  # Truman Doctrine, Tear Down This Wall, Pershing II Deployed -> Europe
        cands = [c for c in all_ids if _region(c) == "europe"]
    elif card_id == 28:  # Suez Crisis -> UK, France, Israel
        cands = [8, 23, 1]
    elif card_id in (30, 63):  # Decolonization, Colonial Rear Guards -> Africa + Southeast Asia
        cands = [c for c in all_ids if _region(c) == "africa" or _in_sub(c, "Southeast Asia")]
    elif card_id in (70, 75, 47):  # OAS Founded, Liberation Theology, Junta -> Central + South America
        cands = [c for c in all_ids if _region(c) in ("central america", "south america")]
    elif card_id == 74:  # Voice of America -> non-Europe
        cands = [c for c in all_ids if _region(c) != "europe"]
    elif card_id == 88:  # Marine Barracks Bombing -> Middle East
        cands = [c for c in all_ids if _region(c) == "middle east"]
    elif card_id == 53:  # South African Unrest -> South Africa / adjacent
        cands = [63, 62, 59]
    else:
        cands = list(all_ids)

    def _rank(cid: int) -> tuple[int, int, int]:
        nx, ny = countries[str(cid)]
        visible = 1 if (0.04 <= nx <= 0.96 and 0.11 <= ny <= 0.77) else 0
        bg = 1 if COUNTRIES_BY_ID.get(cid, {}).get("battleground") else 0
        stab = int(COUNTRIES_BY_ID.get(cid, {}).get("stability", 1))
        return (visible, bg, stab)

    cands.sort(key=_rank, reverse=True)
    return cands


def find_glowing_countries(
    frame: np.ndarray,
    countries: dict[str, list[float]],
    cam_dy: float = 0.0,
) -> list[int]:
    """Detect countries currently highlighted with Playdek's bright-white legal-target glow."""
    h, w = frame.shape[:2]
    ry = max(8, int(round(14 * h / 768.0)))
    rx = max(12, int(round(22 * w / 1024.0)))
    scored: list[tuple[float, int]] = []
    for cid_str, (nx, ny) in countries.items():
        ny_adj = float(ny) + float(cam_dy)
        if not (0.04 <= nx <= 0.96 and 0.11 <= ny_adj <= 0.77):
            continue
        px, py = int(nx * w), int(ny_adj * h)
        patch = frame[max(0, py - ry) : min(h, py + ry), max(0, px - rx) : min(w, px + rx)]
        if patch.size == 0:
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        bright_frac = float((gray > 225).mean())
        if bright_frac >= 0.26:
            cid = int(cid_str)
            is_bg = 1.0 if COUNTRIES_BY_ID.get(cid, {}).get("battleground") else 0.0
            scored.append((is_bg + bright_frac, cid))
    scored.sort(reverse=True)
    return [cid for _, cid in scored]


def find_pulsing_countries(
    frames: list[np.ndarray],
    countries: dict[str, list[float]],
    cam_dy: float = 0.0,
    cam_dx: float = 0.0,
) -> list[int]:
    """Detect Playdek's truly legal pulsing target countries across 2+ consecutive frames (~0.25-0.5s apart).

    Unlike single-frame `find_glowing_countries` (which false-positives on static white uncontrolled tiles
    like West Germany 7/5 or Egypt 2/3 and misses dark solid-red controlled tiles like Brazil 0/12 during
    #95 Latin American Debt Crisis), temporal pulsing isolates ONLY active legal targets at ~100% precision.
    """
    valid = [f for f in (frames or []) if f is not None and getattr(f, "size", 0) > 0]
    if len(valid) < 2:
        return find_glowing_countries(valid[0], countries, cam_dy=cam_dy) if valid else []
    h, w = valid[0].shape[:2]
    same_shape = [f for f in valid if f.shape[:2] == (h, w)]
    if len(same_shape) < 2:
        return find_glowing_countries(valid[0], countries, cam_dy=cam_dy)
    # Phase-invariant max pairwise channel-mean abs diff across frames
    max_diff = np.zeros((h, w), dtype=np.float32)
    for i in range(len(same_shape)):
        fi = same_shape[i].astype(np.int16)
        for j in range(i + 1, len(same_shape)):
            d = np.abs(fi - same_shape[j].astype(np.int16)).mean(axis=2)
            np.maximum(max_diff, d, out=max_diff)
    ry = max(8, int(round(14 * h / 768.0)))
    rx = max(12, int(round(22 * w / 1024.0)))
    scored: list[tuple[float, int]] = []
    for cid_str, (nx, ny) in countries.items():
        nx_adj = float(nx) + float(cam_dx)
        ny_adj = float(ny) + float(cam_dy)
        if not (0.04 <= nx_adj <= 0.96 and 0.11 <= ny_adj <= 0.77):
            continue
        px, py = int(nx_adj * w), int(ny_adj * h)
        patch = max_diff[max(0, py - ry) : min(h, py + ry), max(0, px - rx) : min(w, px + rx)]
        if patch.size == 0:
            continue
        m_d = float(patch.mean())
        p90 = float(np.percentile(patch, 90))
        if m_d >= 2.5 and p90 >= 6.0:
            cid = int(cid_str)
            is_bg = 100.0 if COUNTRIES_BY_ID.get(cid, {}).get("battleground") else 0.0
            scored.append((is_bg + m_d, cid))
    scored.sort(reverse=True)
    return [cid for _, cid in scored]


def _count_pips_in_die_mask(die_mask: np.ndarray, scale: float) -> tuple[int, float] | None:
    """Find the largest true die-shaped rounded square contour in a single-color (blue/red) HSV die mask
    and count its 1..6 circular pip holes. Returns `(pip_count, die_area)` or `None`.

    Strictly enforces area, squareness, convex solidity, and rectangular extent — NEVER falling back to
    arbitrary irregular contours (like yellow Asia map tiles or UI borders) when no real die is present!
    """
    cnts, _ = cv2.findContours(die_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    min_die_area = max(140.0, 220.0 * scale)
    max_die_area = 12000.0 * scale
    valid: list[tuple[float, np.ndarray]] = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_die_area or area > max_die_area:
            continue
        _x, _y, cw, ch = cv2.boundingRect(c)
        if ch <= 0 or cw <= 0:
            continue
        aspect = float(cw) / float(ch)
        if not (0.72 <= aspect <= 1.38):
            continue
        extent = area / float(cw * ch)
        hull_area = float(cv2.contourArea(cv2.convexHull(c)))
        solidity = area / max(1.0, hull_area)
        if extent < 0.65 or solidity < 0.80:
            continue
        valid.append((area, c))
    if not valid:
        return None
    valid.sort(key=lambda item: item[0], reverse=True)
    die_area, chosen = valid[0]

    filled = np.zeros_like(die_mask)
    cv2.drawContours(filled, [chosen], -1, 255, thickness=cv2.FILLED)
    holes = cv2.bitwise_and(filled, cv2.bitwise_not(die_mask))
    min_a = max(6.0, 14.0 * scale)
    max_a = min(450.0 * scale, 0.14 * die_area)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(holes)
    pips = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_labels) if min_a <= stats[i, cv2.CC_STAT_AREA] <= max_a]
    if 1 <= len(pips) <= 6:
        if len(pips) >= 2 and (max(pips) / max(1.0, float(min(pips)))) > 3.8:
            return None
        return (len(pips), die_area)
    return None


def count_playdek_die_pips(
    frame: np.ndarray,
    roi: tuple[float, float, float, float] = (0.710, 0.370, 0.815, 0.535),
) -> int | None:
    """Count dark pips (1..6) inside Playdek's red (USSR) or blue (US) die face using strict HSV hue +
    rounded-square geometry so yellow/green/brown map regions (e.g. India/Burma/Thailand behind a
    Quagmire banner) NEVER false-trigger as a die roll."""
    h, w = frame.shape[:2]
    rx0 = _scale_center_x(roi[0], w, h)
    rx1 = _scale_center_x(roi[2], w, h)
    crop = frame[int(roi[1] * h) : int(roi[3] * h), int(rx0 * w) : int(rx1 * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue_mask = ((H >= 95) & (H <= 132) & (S > 90) & (V > 70)).astype(np.uint8) * 255
    red_mask = (((H <= 14) | (H >= 164)) & (S > 90) & (V > 70)).astype(np.uint8) * 255
    scale = (w * h) / (1024.0 * 768.0)
    cands = [r for r in (_count_pips_in_die_mask(blue_mask, scale), _count_pips_in_die_mask(red_mask, scale)) if r is not None]
    if not cands:
        return None
    cands.sort(key=lambda item: item[1], reverse=True)
    return cands[0][0]


def find_modal_confirm_xy(frame: np.ndarray) -> tuple[float, float]:
    """Locate Playdek's circular checkmark/confirm button along y=0.42 (works on both wide & narrow center modals).

    Wide modals (Coup/War/Scoring) place the circle near x~0.960..0.968; narrow center modals
    (Olympic Games, Summit, smaller events) attach it to the modal's right border at x~0.796 (16:10)
    or x~0.855 (4:3). Returns the highest-scoring blue-circle center, defaulting to (0.960, 0.420).
    """
    xy, _sc = _detect_modal_confirm_circle(frame)
    return xy if xy is not None else (0.960, 0.420)


def has_modal_confirm_circle(frame: np.ndarray) -> bool:
    """Return True if a Playdek circular checkmark button is visible on either wide (0.964) or narrow (0.796) modals."""
    xy, _sc = _detect_modal_confirm_circle(frame)
    return xy is not None


def has_zoomed_scoring_card_overlay(frame: np.ndarray) -> bool:
    """Detect a zoomed white-bordered Scoring card preview sitting ON TOP of Playdek's Scoring Summary modal.

    Unlike generic `has_center_card_preview`, this checks BOTH the pure-white top margin (y=0.105..0.145,
    strictly above the dark Scoring Summary header) and bottom margin (y=0.735..0.770), giving 0% false
    positives on an uncovered Scoring Summary panel while reliably catching zoomed scoring card overlays.
    """
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return False
    top_border = frame[int(0.105 * h) : int(0.145 * h), int(0.38 * w) : int(0.62 * w)]
    bot_border = frame[int(0.735 * h) : int(0.770 * h), int(0.38 * w) : int(0.62 * w)]
    if top_border.size == 0 or bot_border.size == 0:
        return False
    top_w = float((cv2.cvtColor(top_border, cv2.COLOR_BGR2GRAY) > 210).mean())
    bot_w = float((cv2.cvtColor(bot_border, cv2.COLOR_BGR2GRAY) > 210).mean())
    return top_w >= 0.70 and bot_w >= 0.70


def has_center_card_preview(frame: np.ndarray) -> bool:
    """Detect a large Playdek center card preview (normal or colored Scoring card) blocking progress/modals."""
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return False
    patch = frame[int(0.24 * h) : int(0.68 * h), int(0.41 * w) : int(0.59 * w)]
    if patch.size == 0:
        return False
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if float((gray > 165).mean()) >= 0.52:
        return True
    # Zoomed Scoring card previews extend up to y=0.10..0.15 with a pure-white top card margin
    top_border = frame[int(0.105 * h) : int(0.145 * h), int(0.38 * w) : int(0.62 * w)]
    if top_border.size > 0 and float((cv2.cvtColor(top_border, cv2.COLOR_BGR2GRAY) > 215).mean()) >= 0.70:
        return True
    # Right-offset discarded/revealed card popups (e.g. Five Year Plan, Terrorism, Grain Sales) sit at [0.58..0.71, 0.45..0.74]
    right_card = frame[int(0.45 * h) : int(0.74 * h), int(0.58 * w) : int(0.71 * w)]
    if right_card.size > 0 and float((cv2.cvtColor(right_card, cv2.COLOR_BGR2GRAY) > 200).mean()) >= 0.55:
        return True
    # Upper-right-offset stolen/revealed card popups (e.g. Missile Envy #49 showing #57 ABM Treaty at
    # x=[0.495..0.70], y=[0.095..0.555]): pure-white top header strip + bright rules text body!
    ur_body = frame[int(0.32 * h) : int(0.53 * h), int(0.51 * w) : int(0.68 * w)]
    ur_top = frame[int(0.10 * h) : int(0.135 * h), int(0.51 * w) : int(0.68 * w)]
    if (
        ur_body.size > 0
        and ur_top.size > 0
        and float((cv2.cvtColor(ur_body, cv2.COLOR_BGR2GRAY) > 200).mean()) >= 0.65
        and float((cv2.cvtColor(ur_top, cv2.COLOR_BGR2GRAY) > 200).mean()) >= 0.70
    ):
        return True
    return False


def is_player_hand_tab_active(frame: np.ndarray) -> bool:
    """Return False if Playdek's bottom DISCARD or REMOVED tab is highlighted instead of PLAYER HAND."""
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return True

    def _blue_excess(x0: float, x1: float) -> float:
        crop = frame[int(h * 0.782) : int(h * 0.812), int(w * x0) : int(w * x1)]
        if crop.size == 0:
            return 0.0
        return float((crop[:, :, 0].astype(np.int32) - crop[:, :, 2].astype(np.int32)).mean())

    hand_b = _blue_excess(0.05, 0.18)
    disc_b = _blue_excess(0.21, 0.34)
    rem_b = _blue_excess(0.37, 0.50)
    # US theme: active tab is highlighted bright blue (B-R ~ 55-65) vs dark navy inactive (~15-25)
    if max(disc_b, rem_b) > hand_b + 12.0 and max(disc_b, rem_b) > 35.0:
        return False
    # USSR theme: active tab is highlighted bright crimson (R-B ~ 130-155) vs dark maroon inactive (~50-75)
    hand_r, disc_r, rem_r = -hand_b, -disc_b, -rem_b
    if max(disc_r, rem_r) > hand_r + 20.0 and max(disc_r, rem_r) > 85.0:
        return False
    return True


def _detect_modal_confirm_circle(frame: np.ndarray) -> tuple[tuple[float, float] | None, float]:
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return None, 0.0
    narrow_x = _scale_center_x(0.855, w, h)
    # Real Playdek narrow center modals dim the entire map behind the dialog (making the left Pacific Ocean
    # margin [0.03..0.11, 0.28..0.52] noticeably darker <128 vs ~150-190 on an undimmed bare map).
    # Checking this prevents US-controlled blue Asia tiles (Laos/Vietnam near x=0.796, y=0.420) from
    # false-triggering narrow modal detection on a bare map!
    ocean_margin = frame[int(0.28 * h) : int(0.52 * h), int(0.03 * w) : int(0.11 * w)]
    ocean_gray = (
        float(cv2.cvtColor(ocean_margin, cv2.COLOR_BGR2GRAY).mean())
        if ocean_margin.size > 0
        else 0.0
    )
    backdrop_dimmed = ocean_gray < 128.0
    strong_backdrop_dimmed = ocean_gray < 95.0
    cands = [(0.964, 0.420), (round(narrow_x, 4), 0.420)]
    best_xy: tuple[float, float] | None = None
    best_score = 0.0
    for cx, cy in cands:
        is_narrow = cx < 0.90
        if is_narrow and not backdrop_dimmed:
            continue
        x0 = max(0, int((cx - 0.032) * w))
        x1 = min(w, int((cx + 0.032) * w))
        y0 = max(0, int((cy - 0.055) * h))
        y1 = min(h, int((cy + 0.055) * h))
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        blue_frac = float(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 80)).mean())
        white_frac = float(((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 195)).mean())
        # USSR modals use a glowing crimson/gold circle (Roll Die / Commit / Checkmark) with zero blue pixels!
        warm_frac = float((((hsv[:, :, 0] <= 26) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 75)).mean())
        gold_frac = float(((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 170)).mean())
        bright_warm_frac = float((((hsv[:, :, 0] <= 34) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 165)).mean())
        min_blue = 0.16 if is_narrow else 0.12
        min_white = 0.05 if is_narrow else 0.03
        min_warm = 0.22 if is_narrow else 0.16
        us_hit = blue_frac >= min_blue and white_frac >= min_white
        # Only match USSR warm crimson/gold circle on the right edge (0.964, 0.420) — NEVER on narrow_x (~0.766)
        # which overlaps red China on a bare 16:9 map! Also verify:
        #   (a) bright gold checkmark/halo (`gold_frac >= 0.05`) — excludes flat crimson Play Mode menu bars (`0.008`)
        #   (b) non-menu gap immediately to its left `[0.86..0.915, 0.37..0.47]` (`lg_warm < 0.50`) — excludes both
        #       right-aligned USSR Play Mode menu bars (`0.85`) and full-width Turn Round red banners (`1.00`)
        #       while tolerating yellow/orange Taiwan (`~0.24`) on 16:10 macOS / 4:3 bare maps!
        ussr_hit = False
        if (not is_narrow) and warm_frac >= min_warm and (gold_frac >= 0.05 or white_frac >= 0.06):
            lg = frame[int(0.37 * h) : int(0.47 * h), int(0.86 * w) : int(0.915 * w)]
            if lg.size > 0:
                lg_hsv = cv2.cvtColor(lg, cv2.COLOR_BGR2HSV)
                lg_warm = float((((lg_hsv[:, :, 0] <= 26) | (lg_hsv[:, :, 0] >= 165)) & (lg_hsv[:, :, 1] >= 80) & (lg_hsv[:, :, 2] >= 75)).mean())
                ussr_hit = lg_warm < 0.50
            else:
                ussr_hit = True
        elif is_narrow and strong_backdrop_dimmed and warm_frac >= 0.25 and gold_frac >= 0.06:
            # Narrow center USSR modals (Olympic Games, Summit) dim the ocean margin to ~63 (vs ~127 on bare 16:9 map)
            # and place a crimson+gold checkmark at narrow_x (~0.766); also ensure right margin [0.84..0.96, 0.35..0.50]
            # is dark dimmed map (`rwarm < 0.22`) so right-side USSR Play Mode menu bars (`0.73`) NEVER false-trigger!
            rg = frame[int(0.35 * h) : int(0.50 * h), int(0.84 * w) : int(0.96 * w)]
            if rg.size > 0:
                rg_hsv = cv2.cvtColor(rg, cv2.COLOR_BGR2HSV)
                rg_warm = float((((rg_hsv[:, :, 0] <= 26) | (rg_hsv[:, :, 0] >= 165)) & (rg_hsv[:, :, 1] >= 80) & (rg_hsv[:, :, 2] >= 75)).mean())
                ussr_hit = rg_warm < 0.22
            else:
                ussr_hit = True
        if us_hit:
            # Prefer wide right-edge (0.964, 0.420) over narrow (~0.796, 0.420) whenever wide already matched,
            # since wide Coup Result Preview modals place red/gold Soviet '3' icons right at narrow_x!
            # Bonus +2.5 exceeds max narrow score (<=2.0) so a narrow hit can NEVER beat a real wide circle.
            score = blue_frac + white_frac + (2.5 if not is_narrow else 0.0)
            if score > best_score:
                best_score = score
                best_xy = (cx, cy)
        elif ussr_hit:
            # Prefer wide right-edge (0.964, 0.420) over narrow (0.766, 0.420) whenever wide already matched,
            # since wide Coup/War Preview modals can have crimson/gold art behind narrow_x!
            score = warm_frac + max(bright_warm_frac, white_frac) + (2.5 if not is_narrow else 0.0)
            if score > best_score:
                best_score = score
                best_xy = (cx, cy)
    return best_xy, best_score


def count_two_playdek_dice(frame: np.ndarray, roller_side: str = "US") -> tuple[int | None, int | None]:
    """Detect the blue (US) and red (USSR) Playdek dice on Realignment / Olympic Games / Summit result panels.

    First scans the exact Playdek Result Summary dice strip [0.51..0.84, 0.42..0.60] (calibrated against live
    Steam Realignment screenshots where 64x65 blue/red dice sit cleanly below the country tile and to the right
    of Target Summary / Roll Modifiers), then widens to [0.34..0.90, 0.26..0.64] for narrower Olympic/Summit
    modals, and finally falls back to legacy ROI pairs. Returns `(roller_die, opp_die)` ordered for `roller_side`.
    """
    h, w = frame.shape[:2]
    if h >= 100 and w >= 200:
        scale = (w * h) / (1024.0 * 768.0)
        min_die_area = max(140.0, 220.0 * scale)
        max_die_area = 12000.0 * scale

        def _strict_die_pips(mask: np.ndarray) -> int | None:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cands: list[tuple[float, np.ndarray]] = []
            for c in cnts:
                area = float(cv2.contourArea(c))
                if area < min_die_area or area > max_die_area:
                    continue
                _bx, _by, cw, ch = cv2.boundingRect(c)
                if ch <= 0 or cw <= 0:
                    continue
                asp = float(cw) / float(ch)
                if 0.68 <= asp <= 1.45:
                    cands.append((area, c))
            if not cands:
                return None
            cands.sort(key=lambda it: it[0], reverse=True)
            chosen = cands[0][1]
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, [chosen], -1, 255, thickness=cv2.FILLED)
            holes = cv2.bitwise_and(filled, cv2.bitwise_not(mask))
            min_a = max(6.0, 14.0 * scale)
            max_a = 450.0 * scale
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(holes)
            pips = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_lbl) if min_a <= stats[i, cv2.CC_STAT_AREA] <= max_a]
            return len(pips) if 1 <= len(pips) <= 6 else None

        # Pass 1: exact Result Summary dice strip (zero overlap with Target Summary [3] tiles or +1/+2 modifiers!)
        # Pass 2: wider modal scan for Olympic Games / Summit center modals
        for rx0_n, ry0_n, rx1_n, ry1_n in (
            (0.51, 0.31, 0.84, 0.60),
            (0.34, 0.26, 0.90, 0.64),
        ):
            x0 = max(0, int(_scale_center_x(rx0_n, w, h) * w))
            x1 = min(w, int(_scale_center_x(rx1_n, w, h) * w))
            y0 = int(ry0_n * h)
            y1 = int(ry1_n * h)
            panel = frame[y0:y1, x0:x1]
            if panel.size == 0:
                continue
            hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
            H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            blue_mask = ((H >= 95) & (H <= 130) & (S > 90) & (V > 75)).astype(np.uint8) * 255
            red_mask = (((H <= 12) | (H >= 165)) & (S > 90) & (V > 75)).astype(np.uint8) * 255
            us_die = _strict_die_pips(blue_mask)
            ussr_die = _strict_die_pips(red_mask)
            if us_die is not None and ussr_die is not None:
                return (ussr_die, us_die) if roller_side.upper() == "USSR" else (us_die, ussr_die)

    # Fallback: legacy side-by-side ROI pairs (now protected by die-shaped contour filtering)
    candidate_pairs = [
        ((0.640, 0.410, 0.745, 0.545), (0.750, 0.410, 0.860, 0.545)),
        ((0.540, 0.310, 0.640, 0.440), (0.660, 0.310, 0.760, 0.440)),
        ((0.360, 0.400, 0.485, 0.560), (0.515, 0.400, 0.640, 0.560)),
        ((0.680, 0.360, 0.800, 0.475), (0.680, 0.480, 0.800, 0.595)),
    ]
    for roi_a, roi_b in candidate_pairs:
        a = count_playdek_die_pips(frame, roi=roi_a)
        b = count_playdek_die_pips(frame, roi=roi_b)
        if a is not None and b is not None:
            return a, b
    return None, None


def classify_playdek_modal(modal_lines: list[str]) -> str | None:
    """Classify a visible Playdek center/right modal from its OCR lines.

    Returns one of:
      'defcon_change', 'view_hand', 'coup_result', 'war_result', 'realign_result',
      'space_result', 'scoring_result', 'olympic_result', 'summit_result', 'trap_result',
      'turn_summary', 'generic_summary', or None if no blocking modal is detected.
    """
    joined = " ".join(t.lower() for t in modal_lines)
    flat = re.sub(r"[^a-z0-9]", "", joined)
    if not flat:
        return None
    # Never classify an open card action menu ("Play Event / Place Influence / Realignment / Coup Attempt") as a result modal!
    if any(k in flat for k in ("placeinfluence", "coupattempt", "playevent", "resolveeventfirst", "conductoperationsfirst")):
        return None
    # Never classify a zoomed standalone card preview (era banner / rules boilerplate without a modal header) as a result modal!
    has_modal_header = any(
        k in flat
        for k in (
            "resultsummary",
            "targetsummary",
            "totalpoints",
            "scoringregion",
            "defconchange",
            "militarycoup",
            "coupdefense",
            "spacerace",
            "opponentshand",
            "militaryoperations",
            "nonbattleground",
            "ussrsummary",
        )
    )
    if not has_modal_header and any(
        k in flat
        for k in ("earlywar", "midwar", "latewar", "removefromplayifused", "playersponsorsolympics", "mustparticipateorboycott")
    ):
        return None

    if "defconchange" in flat or ("defcon" in joined and "warning" in joined):
        return "defcon_change"
    # Check revealed-hand modals (Lone Gunman, CIA Created) BEFORE scoring_result so holding a Scoring card
    # (e.g. Asia Scoring) or a card mentioning battleground/non-battleground inside Opponent's Hand NEVER
    # hijacks a view_hand modal into a fake scoring_result!
    if any(k in flat for k in ("opponentshand", "ussrhand", "ushand", "revealedhand", "soviethand", "americanhand")):
        return "view_hand"
    if (
        "scoringregion" in flat
        or "totalpoints" in flat
        or ("nonbattleground" in flat and "battleground" in flat)
        or ("ussrsummary" in flat and "battleground" in flat)
    ):
        return "scoring_result"
    if "spacerace" in flat and any(k in joined for k in ("success", "failure", "failed")):
        return "space_result"
    if "militarycoup" in flat or "coupdefense" in flat:
        if any(k in flat for k in ("resultsummary", "success", "failed", "failure")):
            return "coup_result"
        if "resultpreview" not in flat:
            return "coup_result"
    if "realignment" in flat and any(k in flat for k in ("resultsummary", "success", "failed", "failure", "nochange")):
        return "realign_result"
    # Match 37 T6 AR1 regression: check Quagmire / Bear Trap escape modals BEFORE war/olympic/summit!
    # When a trapped player discards a War card (e.g. Brush War, Korean War, Indo-Pakistani War) or
    # Olympic/Summit to roll for escape, Playdek renders BOTH the discarded card and Quagmire/Bear Trap
    # + Failed/Escaped/Remains. Checking war_result first misclassified a failed Quagmire roll as
    # `war_result` (Failed -> die=1), which inverted TRAP_ESCAPE (1=escaped instead of 5=failed)!
    if any(k in flat for k in ("quagmire", "beartrap")) and any(
        k in flat for k in ("escaped", "remains", "result", "failed", "failure", "success", "traproll")
    ):
        return "trap_result"
    if any(
        k in flat
        for k in (
            "koreanwar",
            "arabisraeli",
            "arablsraeli",
            "israeliwar",
            "lsraeliwar",
            "indopakistani",
            "lndopakistani",
            "brushwar",
            "iraniraq",
            "lraniraq",
            "warinisrael",
            "warinsouthkorea",
            "warinpakistan",
            "warinindia",
        )
    ):
        if any(k in flat for k in ("resultsummary", "failed", "failure", "success", "targetsummary", "victory", "defeat")):
            return "war_result"
    if "olympicgames" in flat and any(k in flat for k in ("result", "wins", "victory", "boycott", "reroll")):
        # Do NOT misclassify the active "Participate in Olympic Games?" choice dialog as a result summary!
        if not ("participate" in flat and "boycott" in flat and ("options" in flat or "participatein" in flat)):
            return "olympic_result"
    if "summit" in flat and any(k in flat for k in ("result", "wins", "victory", "tie")):
        return "summit_result"
    if any(k in flat for k in ("opponentshand", "ussrhand", "ushand", "revealedhand", "soviethand", "americanhand")):
        return "view_hand"
    if any(k in flat for k in ("militaryoperations", "requiredmilitary", "endofturn", "turnsummary", "turnactiontrack")):
        return "turn_summary"
    if any(k in flat for k in ("resultsummary", "eventcancelled", "eventcanceled", "noeffect")):
        return "generic_summary"
    return None


def has_olympic_choice_buttons(items: list[tuple[str, float, list[float]]]) -> bool:
    """Return True ONLY when Playdek shows separate short Participate & Boycott choice buttons
    (never on the Olympic Games zoomed card preview whose description reads 'must participate or boycott.').
    """
    has_part = False
    has_boyc = False
    for text, _sc, cxy in items:
        if float(cxy[1]) < 0.34:
            continue
        tflat = re.sub(r"[^a-z]", "", text.lower())
        if not tflat or len(tflat) > 20:
            continue
        if "participate" in tflat and "boycott" not in tflat:
            has_part = True
        elif "boycott" in tflat and "participate" not in tflat:
            has_boyc = True
    return has_part and has_boyc


def match_event_choice_button(
    items: list[tuple[str, float, list[float]]],
    semantic_key: str,
    current_defcon: int | None = None,
) -> tuple[str, list[float]] | None:
    """Match an OCR'd Playdek button for event branches, DEFCON choices, regions, or card confirms."""
    branch_patterns: dict[str, tuple[str, ...]] = {
        "olympic_participate": ("participate", "compete", "play"),
        "olympic_boycott": ("boycott",),
        "warsaw_remove": ("remove all", "remove us", "remove"),
        "warsaw_add": ("add", "place"),
        "wargames_end": ("end game", "end the game", "yes"),
        "wargames_continue": ("continue", "no", "decline"),
        "region_europe": ("europe",),
        "region_asia": ("asia",),
        "region_middle_east": ("middle east", "mideast"),
        "region_africa": ("africa",),
        "region_central_america": ("central america",),
        "region_south_america": ("south america",),
        "event_confirm_card": ("copy", "give", "exchange", "trade", "swap", "take", "retrieve", "recover", "add to hand", "draw", "discard", "select", "return", "reveal", "play event", "play", "confirm"),
    }

    if semantic_key.startswith("defcon_"):
        try:
            target_d = int(semantic_key.split("_", 1)[1])
        except ValueError:
            target_d = 3
        # First try exact digit button ("1".."5" for How I Learned to Stop Worrying)
        for text, _sc, cxy in items:
            if text.strip() == str(target_d):
                return text, cxy
        # Next try relative Improve / Degrade / No Change buttons (for Summit)
        if current_defcon is not None:
            if target_d > current_defcon:
                wanted = ("improve", "raise", "increase", "+1")
            elif target_d < current_defcon:
                wanted = ("degrade", "lower", "decrease", "-1")
            else:
                wanted = ("no change", "unchanged", "leave", "none", "skip", "pass")
            for kw in wanted:
                kw_flat = kw.replace(" ", "")
                for text, _sc, cxy in items:
                    tl = text.lower()
                    tflat = re.sub(r"[^a-z0-9+\-]", "", tl)
                    if kw in tl or kw_flat in tflat:
                        return text, cxy
        return None

    wanted = branch_patterns.get(semantic_key, ())
    # Prefer exact/short button labels and skip header questions / card body prose
    # (e.g. "Participate in Olympic Games?" or "must participate or boycott.")
    candidates: list[tuple[int, int, str, list[float]]] = []
    for kw in wanted:
        kw_flat = kw.replace(" ", "")
        for text, _sc, cxy in items:
            t_strip = text.strip()
            if "?" in t_strip or float(cxy[1]) < 0.27:
                continue
            tl = t_strip.lower()
            tflat = re.sub(r"[^a-z0-9]", "", tl)
            if semantic_key in ("olympic_participate", "olympic_boycott"):
                if ("participate" in tflat and "boycott" in tflat) or len(tflat) > 20 or float(cxy[1]) < 0.34:
                    continue
            if tflat == kw_flat or tl == kw:
                candidates.append((0, len(tflat), text, cxy))
            elif kw in tl or kw_flat in tflat:
                candidates.append((1, len(tflat), text, cxy))
    if candidates:
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[0][2], candidates[0][3]

    # Generic fallback for branch_0 / branch_1 if card-specific label wasn't mapped
    if semantic_key.startswith("branch_") and items:
        try:
            idx = int(semantic_key.split("_", 1)[1])
        except ValueError:
            idx = 0
        # Sort vertically (top-to-bottom) and pick idx-th button
        ordered = sorted(items, key=lambda x: x[2][1])
        if 0 <= idx < len(ordered):
            return ordered[idx][0], ordered[idx][2]
    return None


def detect_active_effect_icon_slots(frame: np.ndarray) -> list[dict[str, Any]]:
    """Detect occupied active-effect dashed-border icons beneath the top US/USSR HUD bars (<0.2ms, zero OCR).

    Playdek renders active persistent & turn-long effects (Containment*, Red Scare/Purge,
    US/Japan Mutual Defense Pact*, Formosan Resolution*, Warsaw Pact*, NATO*, NORAD*,
    Brezhnev Doctrine*, Vietnam Revolts*, De Gaulle*, Willy Brandt*, Quagmire*, Bear Trap*, etc.)
    left-to-right at y=0.135, x=0.0165 + i*0.0285 (and optionally right-to-left under the USSR bar).
    Each slot carries a deterministic perceptual hash (`sig`) so callers only need to click each
    newly-appeared icon once to identify its exact Card ID.
    """
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    slots: list[dict[str, Any]] = []

    def _scan_row(side: str, row_idx: int, yc: float, start_x: float, step_x: float, max_slots: int) -> None:
        for i in range(max_slots):
            xc = start_x + i * step_x
            x0 = max(0, int((xc - 0.0135) * w))
            x1 = min(w, int((xc + 0.0135) * w))
            y0 = max(0, int((yc - 0.022) * h))
            y1 = min(h, int((yc + 0.022) * h))
            patch = gray[y0:y1, x0:x1]
            if patch.shape[0] < 10 or patch.shape[1] < 10:
                break
            bw_p = max(2, int(round(2.0 * h / 640.0)))
            pad_p = max(3, int(round(3.0 * h / 640.0)))
            border = np.concatenate([patch[:bw_p, :].ravel(), patch[-bw_p:, :].ravel(), patch[:, :bw_p].ravel(), patch[:, -bw_p:].ravel()])
            b_hi = float((border > 175).mean())
            b_std = float(border.std())
            inner = patch[pad_p:-pad_p, pad_p:-pad_p]
            in_hi = float((inner > 170).mean())
            in_std = float(inner.std())
            if row_idx == 0:
                # Row 0 (permanent rest-of-game effects): dashed white border + bright glyph
                if b_hi < 0.08 or b_std < 35.0 or in_hi < 0.10:
                    break
            else:
                # Row 1 (turn-long effects like Containment*, Red Scare/Purge, Brezhnev*, North Sea Oil*, Chernobyl*):
                # solid blue/red bordered square with crisp high-contrast white glyph inside
                if in_hi < 0.12 or in_std < 48.0:
                    break
            small = cv2.resize(inner, (8, 8), interpolation=cv2.INTER_AREA)
            med = float(np.median(small))
            bits = (small > med).astype(np.uint8).ravel()
            sig_int = 0
            for bit in bits:
                sig_int = (sig_int << 1) | int(bit)
            slots.append(
                {
                    "side": side,
                    "row": row_idx,
                    "slot": i,
                    "click_xy": [round(xc, 4), round(yc, 4)],
                    "sig": f"{side}:r{row_idx}:{sig_int:016x}",
                }
            )

    # Row 0: permanent / rest-of-game effects (y=0.135); Row 1: turn-long effects (y=0.181)
    _scan_row("left", 0, 0.135, 0.0165, 0.0285, 12)
    _scan_row("left", 1, 0.181, 0.0165, 0.0285, 8)
    _scan_row("right", 0, 0.135, 0.9835, -0.0285, 8)
    _scan_row("right", 1, 0.181, 0.9835, -0.0285, 6)
    return slots


_VALID_EFFECT_ICON_CARD_IDS: frozenset[int] = frozenset(
    {
        9, 16, 17, 21, 23, 25, 27, 31, 35, 40, 41, 42, 43, 44, 50, 51,
        55, 59, 60, 65, 68, 69, 73, 82, 83, 86, 87, 93, 94, 96, 97, 98,
        106, 109, 110,
    }
)


def parse_effect_card_popup(ocr_lines: list[str]) -> int | None:
    """Parse exact Twilight Struggle active-effect Card ID from a clicked active-effect card popup.

    Restricts matches strictly to valid persistent/turn-long effect cards so map labels ('Middle East')
    or rules-text mentions ('The China Card') behind/inside the popup are never mis-parsed as effect icons.
    """
    from alpha_struggle.steam_bridge.perception import match_card_title

    header_lines = [ln.strip() for ln in ocr_lines[:10] if ln.strip()]
    numeric_cid: int | None = None
    for ln in header_lines[:3]:
        m_num = re.fullmatch(r"\s*#?(\d{1,3})\s*", ln)
        if m_num:
            cand = int(m_num.group(1))
            if cand in _VALID_EFFECT_ICON_CARD_IDS:
                numeric_cid = cand
                break

    title_parts = [
        ln
        for ln in header_lines
        if not re.fullmatch(r"#?\d{1,3}", ln)
        and re.sub(r"[^a-z]", "", ln.lower()) not in ("earlywar", "midwar", "latewar", "optional", "event")
    ]
    cands: list[str] = []
    for win in (2, 3, 1):
        for idx in range(max(0, len(title_parts[:8]) - win + 1)):
            c = " ".join(title_parts[idx : idx + win]).strip()
            if c and len(c) <= 64:
                cands.append(c)
    for cand_txt in cands:
        m = match_card_title(cand_txt, min_score=0.72)
        if m is not None and int(m[0]) in _VALID_EFFECT_ICON_CARD_IDS:
            return int(m[0])

    return numeric_cid


def find_open_gamelog_popup_spans(frame: np.ndarray) -> list[tuple[float, float, float]]:
    """Return pixel-exact (x0, x1, cx) normalized spans of all genuinely OPEN Playdek Game Log popups.

    Handles ALL Playdek popup color themes — neutral charcoal Headline/US popups AND warm dark-maroon/brown
    USSR popups (e.g. De-Stalinization* with dense beige text where R - B ~ 20) — while strictly excluding
    the blue-dominant dark-navy Player Hand tray (where B - R ~ +40 and bottom strip is uncovered).
    Expands each detected core along the solid dark bottom (y=0.945..0.990) so left-aligned text is never clipped.
    """
    hh, ww = frame.shape[:2]
    if hh < 100 or ww < 200:
        return []

    def _nonblue_dark(band: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        b = band[:, :, 0].astype(np.int16)
        g = band[:, :, 1].astype(np.int16)
        r = band[:, :, 2].astype(np.int16)
        # Real open Game Log popups have neutral charcoal (B-R ~ 0) or warm maroon/brown (R-B ~ 15..24, R-G ~ 12);
        # exclude BOTH US dark-navy hand tray (B-R >= +10) AND USSR pure-crimson empty hand tray (BGR ~(0,0,40): R-B ~ +40, R-G ~ +40).
        is_ussr_crimson_tray = ((r - b) > 30) & ((r - g) > 25)
        return (gray < 95) & ((b - r) <= 6) & (~is_ussr_crimson_tray)

    m_mid = _nonblue_dark(frame[int(0.76 * hh) : int(0.92 * hh), :, :]).mean(axis=0)
    m_bot = _nonblue_dark(frame[int(0.945 * hh) : int(0.990 * hh), :, :]).mean(axis=0)
    # Smooth m_bot horizontally across a narrow 5-7px window so 1-2px stacked bright beige text
    # strokes inside a 2-line bottom log entry (e.g. "US/Japan Mutual Defense Pact*" with
    # "USSR +1 in Japan" / "USSR +2 in Iraq") do not fracture a single popup into <0.10-wide
    # fragments, while keeping m_mid unsmoothed so 2px dividers between adjacent popups stay split!
    k_bot = max(5, int(0.007 * ww) | 1)
    kern_bot = np.ones(k_bot, dtype=np.float32) / float(k_bot)
    sm_bot = np.convolve(m_bot.astype(np.float32), kern_bot, mode="same")
    # Scrolled dense-text popups (e.g. Marshall Plan* with 7 US + 4 USSR lines, CIA Created*, or Camp David Accords*)
    # pack 3 stacked lines of bright beige text into y=0.945..0.990: on crisp 2048x1280 Retina frames, a single
    # 1px vertical column through stacked letter stems can dip raw `m_bot` to ~0.25 even while smoothed `sm_bot` >= 0.55.
    # Rely on `sm_bot >= 0.48` (not unsmoothed `m_bot >= 0.30`) so dense text never fractures a popup in half,
    # while unsmoothed `m_mid >= 0.40` + non-blue (B-R <= 6) still splits adjacent popups and rejects the navy hand tray!
    core = (m_mid >= 0.40) & (sm_bot >= 0.48)
    # Exclude left/right vertical region bars (CA/SA/Af and Eu/ME/As)
    x_min_px = int(0.038 * ww)
    x_max_px = int(0.965 * ww)
    core[:x_min_px] = False
    core[x_max_px:] = False

    runs: list[list[int]] = []
    start: int | None = None
    for xi in range(x_min_px, x_max_px):
        if core[xi] and start is None:
            start = xi
        elif not core[xi] and start is not None:
            w_frac = (xi - start) / float(ww)
            if 0.10 <= w_frac <= 0.25:
                runs.append([start, xi])
            start = None
    if start is not None:
        w_frac = (x_max_px - start) / float(ww)
        if 0.10 <= w_frac <= 0.25:
            runs.append([start, x_max_px])

    spans: list[tuple[float, float, float]] = []
    for a, b in runs:
        while a > x_min_px and sm_bot[a - 1] >= 0.70 and m_bot[a - 1] >= 0.45 and (b - a) / float(ww) < 0.205:
            a -= 1
        while b < x_max_px and sm_bot[b] >= 0.70 and m_bot[b] >= 0.45 and (b - a) / float(ww) < 0.205:
            b += 1
        w_final = (b - a) / float(ww)
        if 0.13 <= w_final <= 0.25:
            x0 = round(a / float(ww), 4)
            x1 = round(b / float(ww), 4)
            cx = round(0.5 * (a + b) / float(ww), 4)
            spans.append((x0, x1, cx))
    return spans


def find_open_gamelog_popups(frame: np.ndarray) -> list[float]:
    """Return normalized x centers of all genuinely OPEN Playdek Game Log popups covering the bottom bar."""
    return [cx for _x0, _x1, cx in find_open_gamelog_popup_spans(frame)]
