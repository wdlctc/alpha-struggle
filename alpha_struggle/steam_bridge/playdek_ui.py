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


def ocr_roi(perceptor: ScreenPerceptor, frame: np.ndarray, roi: list[float]) -> list[tuple[str, float, list[float]]]:
    boxes = perceptor.ocr_roi(frame, roi)
    return [
        (b.text.strip(), float(b.score), [round(float(b.center_norm[0]), 4), round(float(b.center_norm[1]), 4)])
        for b in boxes
    ]


def detect_defcon_from_top_bar(frame: np.ndarray) -> int | None:
    """Detect active DEFCON (1..5) from Playdek's top HUD bar in <0.1ms via bright-red/white box highlight.

    Playdek renders the 5 DEFCON boxes across x=[0.605..0.750], y=[0.006..0.052] (1024x768).
    The active level is bright saturated red with a bright white glyph, while inactive levels
    are dark maroon.
    """
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return None
    scores: list[tuple[float, int]] = []
    for i in range(5):
        x0 = 0.605 + i * 0.029
        x1 = x0 + 0.026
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

    # 1. VP box color sign ([0.422..0.483, 0.005..0.075])
    vp_crop = frame[int(0.005 * h) : int(0.075 * h), int(0.422 * w) : int(0.483 * w)]
    vp_sign = 0
    if vp_crop.size > 0:
        b, _g, r = vp_crop.mean(axis=(0, 1))
        if b > r + 22.0:
            vp_sign = 1
        elif r > b + 22.0:
            vp_sign = -1

    # 2. OCR VP + Turn + AR strip ([0.415..0.562, 0.002..0.078])
    hud_boxes = ocr_roi(perceptor, frame, [0.415, 0.002, 0.562, 0.078])
    vp_val: int | None = None
    turn_val: int | None = None
    ar_val: int | None = None
    active_side: str | None = None
    is_headline = False

    for text, _sc, cxy in hud_boxes:
        cx, cy = cxy
        t_clean = text.strip()
        tl = t_clean.lower()
        tflat = re.sub(r"[^a-z0-9]", "", tl)

        # Left half (cx < 0.484): VP digits / side label
        if cx < 0.484:
            if cy < 0.055:
                m_vp = re.search(r"\b(\d{1,2})\b", t_clean)
                if m_vp:
                    v = int(m_vp.group(1))
                    if 0 <= v <= 20:
                        vp_val = 0 if v == 0 else (vp_sign * v if vp_sign != 0 else None)
            else:
                if "ussr" in tflat and vp_sign == 0:
                    vp_sign = -1
                elif "us" in tflat and vp_sign == 0:
                    vp_sign = 1
        # Right half (cx >= 0.484): Turn digits (top) & AR / Headline label (bottom)
        else:
            if cy < 0.055:
                m_t = re.search(r"\b(\d{1,2})\b", t_clean)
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

    # Re-apply vp_sign if US/USSR text box came after digit box
    if vp_val is None and vp_sign != 0:
        for text, _sc, cxy in hud_boxes:
            if cxy[0] < 0.484 and cxy[1] < 0.055:
                m_vp = re.search(r"\b(\d{1,2})\b", text)
                if m_vp:
                    v = int(m_vp.group(1))
                    if 0 <= v <= 20:
                        vp_val = 0 if v == 0 else vp_sign * v
                        break

    return {
        "vp": vp_val,
        "defcon": defcon,
        "turn": turn_val,
        "ar": ar_val,
        "active_side": active_side,
        "is_headline": is_headline,
    }


def detect_camera_dy(frame: np.ndarray, reference_eu_flag_y: float = 0.2878) -> float:
    """Detect Playdek vertical map-camera offset `dy` in <0.2ms using the fixed Europe region banner.

    `configs/steam_layout_win.json` is calibrated for the Eu-toggled full-Europe viewport where the
    Europe flag bar sits at `y=0.2878`. After modals or turns, Playdek often snaps back to its default
    camera where the Europe flag sits at `y=0.2174` (`dy = -0.0704`). Adding `dy` to every calibrated
    country `ny` keeps clicks pixel-accurate across camera resets.
    """
    h, w = frame.shape[:2]
    if h < 100 or w < 200:
        return 0.0
    y0_px = int(0.16 * h)
    y1_px = int(0.33 * h)
    strip = frame[y0_px:y1_px, int(0.255 * w) : int(0.320 * w)]
    if strip.size == 0:
        return 0.0
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    sat_row = (hsv[:, :, 1] > 100).mean(axis=1)
    kernel = np.ones(12, dtype=np.float32) / 12.0
    sm = np.convolve(sat_row, kernel, mode="same")
    if float(sm.max()) < 0.30:
        return 0.0
    best_y = (y0_px + int(np.argmax(sm))) / float(h)
    dy = best_y - reference_eu_flag_y
    # Clamp to plausible Playdek camera scroll range [-0.09, +0.04]
    if abs(dy) < 0.012 or not (-0.09 <= dy <= 0.04):
        return 0.0
    return round(float(dy), 4)


def find_floating_event_card_xy(frame: np.ndarray) -> tuple[float, float]:
    """Find the rightmost active floating Event/Ops card in Playdek's lower-right dock [0.73..0.90, 0.69..0.81].

    When a single floating card is active (e.g. normal Event-First play), its center is ~(0.790, 0.750).
    When two floating cards stack side-by-side (e.g. Five Year Plan triggering CIA Created*),
    the second active card extends into x=[0.825..0.885] and its center is ~(0.842, 0.750).
    """
    h, w = frame.shape[:2]
    # Check whether a second bright card face occupies x=[0.835..0.875], y=[0.70..0.79]
    right_slot = frame[int(0.70 * h) : int(0.79 * h), int(0.835 * w) : int(0.875 * w)]
    if right_slot.size > 0:
        gray = cv2.cvtColor(right_slot, cv2.COLOR_BGR2GRAY)
        if float((gray > 190).mean()) >= 0.22:
            return (0.842, 0.750)
    return (0.790, 0.750)


def read_floating_event_card(perceptor: ScreenPerceptor, frame: np.ndarray) -> tuple[int, str] | None:
    """OCR the active floating event card in Playdek's lower-right dock [0.73..0.89, 0.68..0.81]."""
    fx, _fy = find_floating_event_card_xy(frame)
    x0 = max(0.70, fx - 0.065)
    x1 = min(0.92, fx + 0.065)
    boxes = ocr_roi(perceptor, frame, [x0, 0.68, x1, 0.81])
    if not boxes:
        return None
    joined = " ".join(t for t, _, _ in boxes)
    m = match_card_title(joined, min_score=0.65)
    if m is not None:
        return int(m[0]), str(m[1])
    return None


def is_map_influence_prompt(top_txt: str) -> bool:
    """Robustly detect Playdek map influence/country prompts even with RapidOCR typos like 'place7lnfluence'."""
    low = top_txt.lower()
    if re.search(r"(?:place|add|remove)\s*\d*\s*[il1]nf", low):
        return True
    if any(k in low for k in ("remove influence", "removeinfluence", "place influence", "placeinfluence", "select a country", "select countries", "choose a country")):
        return True
    return False


def extract_prompt_count(top_txt: str) -> int | None:
    """Extract remaining count N from prompts like 'Place 7 Influence' / 'place7lnfluence' / 'Remove 3 Influence'."""
    m = re.search(r"(?:place|add|remove)\s*(\d{1,2})\s*[il1]nf", top_txt.lower())
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d{1,2})\b", top_txt)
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
    elif card_id in (19, 90, 92):  # Truman Doctrine, Tear Down This Wall, Pershing II -> Europe
        cands = [c for c in all_ids if _region(c) == "europe"]
    elif card_id == 28:  # Suez Crisis -> UK, France, Israel
        cands = [8, 23, 1]
    elif card_id in (30, 64):  # Decolonization, Colonial Rear Guards -> Africa + Southeast Asia
        cands = [c for c in all_ids if _region(c) == "africa" or _in_sub(c, "Southeast Asia")]
    elif card_id in (72, 75, 47):  # OAS Founded, Liberation Theology, Junta -> Central + South America
        cands = [c for c in all_ids if _region(c) in ("central america", "south america")]
    elif card_id == 74:  # Voice of America -> non-Europe
        cands = [c for c in all_ids if _region(c) != "europe"]
    elif card_id == 85:  # Marine Barracks Bombing -> Middle East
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


def find_glowing_countries(frame: np.ndarray, countries: dict[str, list[float]]) -> list[int]:
    """Detect countries currently highlighted with Playdek's bright-white legal-target glow."""
    h, w = frame.shape[:2]
    scored: list[tuple[float, int]] = []
    for cid_str, (nx, ny) in countries.items():
        if not (0.04 <= nx <= 0.96 and 0.11 <= ny <= 0.77):
            continue
        px, py = int(nx * w), int(ny * h)
        patch = frame[max(0, py - 14) : min(h, py + 14), max(0, px - 22) : min(w, px + 22)]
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


def count_playdek_die_pips(
    frame: np.ndarray,
    roi: tuple[float, float, float, float] = (0.730, 0.428, 0.810, 0.530),
) -> int | None:
    """Count dark pips (1..6) inside Playdek's red/blue die face using HSV external-contour hole extraction."""
    h, w = frame.shape[:2]
    crop = frame[int(roi[1] * h) : int(roi[3] * h), int(roi[0] * w) : int(roi[2] * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    die_face = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 70)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(die_face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    filled = die_face.copy()
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    holes = cv2.bitwise_and(filled, cv2.bitwise_not(die_face))
    scale = (w * h) / (1024.0 * 768.0)
    min_a = max(6.0, 14.0 * scale)
    max_a = 450.0 * scale
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(holes)
    pips = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_labels) if min_a <= stats[i, cv2.CC_STAT_AREA] <= max_a]
    if 1 <= len(pips) <= 6:
        return len(pips)
    return None


def count_two_playdek_dice(frame: np.ndarray) -> tuple[int | None, int | None]:
    """Detect two side-by-side Playdek dice (e.g. Realignment, Olympic Games, Summit) in the result panel.

    Returns (left_die, right_die) or (None, None) if not cleanly found.
    """
    # Try common Playdek 2-die horizontal layouts inside the right/center result modal
    candidate_pairs = [
        ((0.640, 0.410, 0.745, 0.545), (0.750, 0.410, 0.860, 0.545)),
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

    if "defconchange" in flat or ("defcon" in joined and "warning" in joined):
        return "defcon_change"
    if "scoringregion" in flat or "totalpoints" in flat:
        return "scoring_result"
    if "spacerace" in flat and any(k in joined for k in ("success", "failure", "failed")):
        return "space_result"
    if "militarycoup" in flat or "coupdefense" in flat:
        if any(k in flat for k in ("resultsummary", "success", "failed", "failure")):
            return "coup_result"
        if "resultpreview" not in flat:
            return "coup_result"
    if any(k in flat for k in ("koreanwar", "arabisraeliwar", "indopakistaniwar", "brushwar", "iraniraqwar")):
        if any(k in flat for k in ("resultsummary", "success", "failed", "failure", "victory", "wins")):
            return "war_result"
    if "realignment" in flat and any(k in flat for k in ("resultsummary", "success", "failed", "failure", "nochange")):
        return "realign_result"
    if "olympicgames" in flat and any(k in flat for k in ("result", "wins", "victory", "boycott", "reroll")):
        return "olympic_result"
    if "summit" in flat and any(k in flat for k in ("result", "wins", "victory", "tie")):
        return "summit_result"
    if any(k in flat for k in ("quagmire", "beartrap")) and any(k in flat for k in ("escaped", "remains", "result", "failed", "success")):
        return "trap_result"
    if any(k in flat for k in ("opponentshand", "ussrhand", "ushand", "revealedhand", "soviethand", "americanhand")):
        return "view_hand"
    if any(k in flat for k in ("militaryoperations", "requiredmilitary", "endofturn", "turnsummary")):
        return "turn_summary"
    if any(k in flat for k in ("resultsummary", "eventcancelled", "eventcanceled", "noeffect")):
        return "generic_summary"
    return None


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
        "event_confirm_card": ("discard", "select", "return", "reveal", "play event", "play", "confirm"),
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
    for kw in wanted:
        kw_flat = kw.replace(" ", "")
        for text, _sc, cxy in items:
            tl = text.lower()
            tflat = re.sub(r"[^a-z0-9]", "", tl)
            if kw in tl or kw_flat in tflat:
                return text, cxy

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
