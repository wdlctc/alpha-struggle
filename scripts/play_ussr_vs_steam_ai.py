#!/usr/bin/env python3
"""Autonomous AlphaStruggle (USSR) vs Steam Twilight Struggle Built-in AI (US) driver.

Mirrors `scripts/play_vs_steam_ai.py` for playing the **USSR** side against Playdek's built-in
**US** AI, reusing all calibrated 16:9 / 4:3 vision, OCR, die-roll, camera-pan, board-alignment,
and Game Log popup primitives:
  - Setup: USSR places 6 Eastern Europe influence FIRST -> Commit -> waits for US AI Setup ->
    reads US's 7 WE + 2 Extra Setup placements via `read_us_setup_from_frame` and commits them.
  - Headline & Action Rounds (AR1-AR7): USSR acts first each AR; observes US AI modals & blue
    `Turn X, US AR Y` Game Log tabs to keep the `:8771` C++20 shadow engine synchronized.
  - Self-healing: DEFCON-1 suicide guard, Nordics/South camera pan, active effect icon sync,
    top-HUD scalar sync, phantom-terminal live board re-import (`my_side="USSR"`), and clean
    game-over detection.

Usage:
    .venv/Scripts/python.exe scripts/play_ussr_vs_steam_ai.py \
        --hud-url http://127.0.0.1:8770 --engine-url http://127.0.0.1:8771
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.perception import ScreenPerceptor
from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen, read_us_setup_from_frame
from alpha_struggle.steam_bridge.playdek_ui import (
    classify_playdek_modal,
    count_playdek_die_pips,
    count_two_playdek_dice,
    detect_camera_dy,
    detect_camera_offset,
    detect_defcon_from_top_bar,
    find_floating_event_card_xy,
    find_modal_confirm_xy,
    find_open_gamelog_popups,
    find_pulsing_countries,
    has_center_card_preview,
    has_modal_confirm_circle,
    has_olympic_choice_buttons,
    has_zoomed_scoring_card_overlay,
    is_map_influence_prompt,
    is_player_hand_tab_active,
    match_event_choice_button,
    ocr_roi,
    read_floating_event_card,
    read_top_hud,
)
from alpha_struggle.steam_bridge.shadow_sync import CARDS_BY_ID, COUNTRIES_BY_ID
from scripts.auto_play_steam import _dedup_cards, _has_colored_continue_btn, _match_right_button
from scripts.import_steam_state import import_live_steam_state, read_single_country_tile
from scripts.play_vs_steam_ai import (
    SCORING_CARD_IDS,
    _ClientCrashedError,
    _WindowUnfocusedError,
    _align_live_board_in_place,
    _capture_raw,
    _commit_legal,
    _drag_norm,
    _ensure_gamelog_popups_closed,
    _era_excluded_card_ids,
    _execute_cmc_cancel_or_pass,
    _extract_gamelog_exact_countries,
    _extract_gamelog_exact_vp,
    _find_gamelog_popup_top_y,
    _find_glowing_with_dy,
    _find_opened_gamelog_popup_xspan,
    _gamelog_popup_matches_target,
    _has_glowing_right_circle,
    _is_coup_realign_war_prompt,
    _load_countries_profile,
    _merge_scrolled_gamelog_pages,
    _normalize_gamelog_digits,
    _pan_map_for_country,
    _parse_trap_escape_outcome,
    _pick_legal,
    _req,
    _restore_map_pan,
    _right_menu_ocr_ready,
    _safe_gamelog_header_click_x,
    _safe_match_card,
    _sync_active_effect_icons,
    _sync_live_hud_scalars,
    match_country_name,
)


def _match_card_id(text: str, excluded_ids: set[int] | None = None, min_score: float = 0.78) -> int | None:
    """Wrapper around `_safe_match_card` returning just the matched `int` card_id (or None)."""
    res = _safe_match_card(text, min_score=min_score, excluded_ids=excluded_ids)
    if res is None:
        return None
    return int(res[0]) if isinstance(res, tuple) else int(res)


def _detect_live_pulsing_countries(
    hud_url: str,
    first_frame: np.ndarray,
    countries: dict[str, list[float]],
    cam_dy: float = 0.0,
    cam_dx: float = 0.0,
) -> list[int]:
    """Capture 2 quick follow-up frames (0.25s apart) to isolate Playdek's truly legal pulsing target countries.

    Falls back to single-frame `find_glowing_countries` only if no pulsing countries are detected.
    """
    frames = [first_frame]
    for _ in range(2):
        time.sleep(0.25)
        f_next = _capture_raw(hud_url)
        if f_next is not None:
            frames.append(f_next)
    pulsing = find_pulsing_countries(frames, countries, cam_dy=cam_dy, cam_dx=cam_dx)
    if pulsing:
        return pulsing
    return find_glowing_countries(first_frame, countries, cam_dy=cam_dy)


def _find_continue_banner_xy(perceptor: ScreenPerceptor, frame: np.ndarray) -> list[float] | None:
    """Detect Playdek's bottom-right colored 'Continue' banner button and return its `[nx, ny]`.

    NEVER blindly click colored bottom-right buttons whose text is NOT 'Continue' (e.g. Junta/SALT 'Pass',
    Grain Sales 'Return It', Blockade 'Do Not Discard', or 'End Realignment')!
    """
    if not _has_colored_continue_btn(frame):
        return None
    items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
    for t, _, cxy in items:
        if "continue" in t.lower():
            return [round(float(cxy[0]), 4), round(float(cxy[1]), 4)]
    return None


def _inspect_modal(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    turn: int,
    roller_side: str = "US",
    extra_excluded_ids: set[int] | None = None,
) -> tuple[str | None, list[str], int | None, int | None, int | None, int | None]:
    """Read and classify an open Playdek modal: `(kind, lines, card_id, country_id, die1, die2)`."""
    items = ocr_roi(perceptor, frame, [0.18, 0.14, 0.96, 0.76])
    lines = [t for t, _, _ in items]
    kind = classify_playdek_modal(lines)
    if kind is None:
        return None, lines, None, None, None, None
    excl = _era_excluded_card_ids(turn)
    if extra_excluded_ids:
        excl = excl | set(extra_excluded_ids)
    cid: int | None = None
    country_id: int | None = None
    if kind == "scoring_result":
        # Strictly map scoring_result modals to the 7 canonical Scoring cards (NEVER fuzzy-match
        # non-scoring cards like #74 The Voice of America from 3-line 'CENTRAL / AMERICA / SCORING'!).
        flat_modal = re.sub(r"[^a-z]", "", " ".join(ln.lower() for ln in lines))
        if "southeastasia" in flat_modal:
            cid = 38
        elif "centralamerica" in flat_modal:
            cid = 37
        elif "southamerica" in flat_modal:
            cid = 81
        elif "middleeast" in flat_modal:
            cid = 3
        elif "europe" in flat_modal:
            cid = 2
        elif "africa" in flat_modal:
            cid = 79
        elif "asia" in flat_modal:
            cid = 1
        if cid is None:
            non_scoring_excl = (set(range(1, 111)) - set(SCORING_CARD_IDS)) | excl
            for idx, ln in enumerate(lines):
                for span in (1, 2, 3):
                    if idx + span <= len(lines):
                        c_sc = _match_card_id(" ".join(lines[idx : idx + span]), excluded_ids=non_scoring_excl, min_score=0.74)
                        if c_sc is not None:
                            cid = c_sc
                            break
                if cid is not None:
                    break
    if kind in ("coup_result", "realign_result", "war_result"):
        # Pass 1: prioritize explicit modal target phrases (e.g. 'COUP ATTEMPT IN SAHARAN STATES', 'Target: Panama')
        # and restrict bare `in <Country>` matching to the right-hand result panel (cx >= 0.54) so card rules text
        # on the left half (e.g. #53 South African Unrest: 'adds 2 Influence in South Africa') NEVER overrides
        # the real Coup target ('Colombia') and triggers a phantom DEFCON-1 battleground coup!
        for _pass_strict in (True, False):
            if country_id is not None:
                break
            pat = (
                r"(?:target|coup\s+attempt\s+in|coup\s+in|realignment\s+in|war\s+in|invades?)\s*[:\s]+([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)"
                if _pass_strict
                else r"(?:target|coup\s+attempt\s+in|coup\s+in|realignment\s+in|war\s+in|invades?|in)\s*[:\s]+([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)"
            )
            for ln, _sc_p1, cxy_p1 in items:
                if not _pass_strict and float(cxy_p1[0]) < 0.54:
                    continue
                m_t = re.search(pat, ln, re.IGNORECASE)
                if m_t:
                    cm = match_country_name(m_t.group(1))
                    if cm is not None:
                        country_id = cm
                        break
        # Pass 2: standalone country title inside the modal dialog box, strictly rejecting map labels
        # that carry a trailing stability digit (e.g. 'Gulf States 3', 'France 3', 'South Africa 1')!
        if country_id is None:
            _modal_noise = (
                "summary",
                "result",
                "target",
                "coup",
                "operations",
                "military",
                "victory",
                "influence",
                "failure",
                "success",
                "roll",
                "unrest",
                "adds",
                "removes",
                "either",
            )
            # Scan right-hand result panel (cx >= 0.54) before left-half card preview!
            for _min_x in (0.54, 0.24):
                if country_id is not None:
                    break
                for idx_it, (ln, _sc_it, cxy_it) in enumerate(items):
                    s_ln = ln.strip()
                    cx_it, cy_it = float(cxy_it[0]), float(cxy_it[1])
                    if not (_min_x <= cx_it <= 0.90 and 0.18 <= cy_it <= 0.62):
                        continue
                    if not (3 <= len(s_ln) <= 26):
                        continue
                    if re.search(r"\s+[1-5]$", s_ln):
                        continue
                    if any(k in s_ln.lower() for k in _modal_noise):
                        continue
                    # Try adjacent 2-line join first for wrapped names ('Saharan' + 'States', 'West African' + 'States')
                    if idx_it + 1 < len(items):
                        s_next = items[idx_it + 1][0].strip()
                        nx_it, ny_it = float(items[idx_it + 1][2][0]), float(items[idx_it + 1][2][1])
                        if (
                            _min_x <= nx_it <= 0.90
                            and 0.18 <= ny_it <= 0.62
                            and 2 <= len(s_next) <= 22
                            and not re.search(r"\s+[1-5]$", s_next)
                            and not any(k in s_next.lower() for k in _modal_noise)
                        ):
                            cm_pair = match_country_name(f"{s_ln} {s_next}")
                            if cm_pair is not None:
                                country_id = cm_pair
                                break
                    cm2 = match_country_name(s_ln)
                    if cm2 is not None:
                        country_id = cm2
                        break

    def _is_target_country_line(text_ln: str) -> bool:
        """On coup/realign/war modals, never fuzzy-match the target country name (e.g. 'North Korea',
        'Pakistan', 'Vietnam', 'Panama') into a War/Event card like #11 Korean War or #24 Indo-Pakistani War!"""
        if kind not in ("coup_result", "realign_result", "war_result"):
            return False
        s_clean = re.sub(
            r"^(?:target|coup\s+attempt\s+in|coup\s+in|realignment\s+in|war\s+in|invades?)\s*[:\s]*",
            "",
            text_ln.strip(),
            flags=re.IGNORECASE,
        )
        s_clean = re.sub(r"\s+[1-5]$", "", s_clean).strip()
        if not s_clean:
            return False
        cm_chk = match_country_name(s_clean)
        return cm_chk is not None and (country_id is None or cm_chk == country_id)

    excl_modal_cards = excl | ({42, 44} if kind == "trap_result" else set())
    # Match 21 T1 AR2 (#26 CIA Created vs 'North Korea' -> #11 Korean War) & T6 AR2 (#36 Brush War vs 'Pakistan'
    # -> #24 Indo-Pakistani War) regression: Playdek renders the played Card Title on the LEFT half (cx <= 0.56)
    # and the Result Summary / Target Country on the RIGHT half (cx > 0.56). Scan left-half lines FIRST!
    left_modal_lines = [t for t, _, cxy in items if float(cxy[0]) <= 0.56]
    scan_passes = (
        (left_modal_lines, lines)
        if kind in ("coup_result", "realign_result", "war_result", "space_result") and left_modal_lines
        else (lines,)
    )
    for cand_lines in scan_passes:
        if cid is not None or kind == "scoring_result":
            break
        for idx, ln in enumerate(cand_lines):
            if cid is not None:
                break
            if _is_target_country_line(ln):
                continue
            c_hit = _match_card_id(ln, excluded_ids=excl_modal_cards, min_score=0.78)
            if c_hit is not None:
                cid = c_hit
            elif idx + 1 < len(cand_lines) and not _is_target_country_line(cand_lines[idx + 1]):
                c_hit2 = _match_card_id(f"{ln} {cand_lines[idx+1]}", excluded_ids=excl_modal_cards, min_score=0.80)
                if c_hit2 is not None:
                    cid = c_hit2
                elif idx + 2 < len(cand_lines) and not _is_target_country_line(cand_lines[idx + 2]):
                    c_hit3 = _match_card_id(" ".join(cand_lines[idx : idx + 3]), excluded_ids=excl_modal_cards, min_score=0.80)
                    if c_hit3 is not None:
                        cid = c_hit3
    die1: int | None = None
    die2: int | None = None
    if kind in ("realign_result", "olympic_result", "summit_result"):
        d_pair = count_two_playdek_dice(frame, roller_side=roller_side)
        if d_pair is not None:
            die1, die2 = d_pair
    elif kind in ("coup_result", "war_result", "space_result", "trap_result"):
        if kind == "space_result":
            die1 = count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
        elif kind == "trap_result":
            die1 = count_playdek_die_pips(frame, roi=(0.62, 0.28, 0.78, 0.50))
            if die1 is None:
                die1 = count_playdek_die_pips(frame)
            right_trap_lines = [ln for ln, _, cxy in items if float(cxy[0]) >= 0.54]
            right_die = _parse_trap_escape_outcome(right_trap_lines, None) if right_trap_lines else None
            die1 = right_die if right_die is not None else _parse_trap_escape_outcome(lines, die1)
        else:
            die1 = count_playdek_die_pips(frame)
            if die1 is None and kind == "war_result":
                die1 = count_playdek_die_pips(frame, roi=(0.48, 0.32, 0.88, 0.64))
            if die1 is None and kind == "war_result":
                die1 = count_playdek_die_pips(frame, roi=(0.14, 0.24, 0.88, 0.66))
        if kind == "war_result":
            # Match-19 T3 (#24) & T5 (#36) regression: prioritize right-hand result panel (cx >= 0.54)
            # and strip 'Victory Points'/'Victory on' so left-half card rules text never spoofs or cancels
            # explicit Victory/Success vs Defeat/Failure!
            m_right_low = re.sub(
                r"victory\s*(?:points?|on\b)",
                "",
                " ".join(ln.lower() for ln, _, cxy in items if float(cxy[0]) >= 0.54),
            )
            m_low = re.sub(r"victory\s*(?:points?|on\b)", "", " ".join(ln.lower() for ln in lines))
            chk_low = m_right_low if any(
                k in m_right_low
                for k in ("victory", "success", "succeeded", "wins", "won", "conquered", "defeat", "failed", "failure", "unsuccessful", "repelled", "stalemate")
            ) else m_low
            has_vic = any(k in chk_low for k in ("victory", "success", "succeeded", "wins", "won", "conquered"))
            has_def = any(k in chk_low for k in ("defeat", "failed", "failure", "unsuccessful", "no change", "no effect", "repelled", "stalemate"))
            if has_def and not has_vic:
                die1 = 1
            elif has_vic and not has_def:
                die1 = 6
            elif die1 is None:
                m_wd = re.search(r"(?:victory|defeat|roll|die|result)\s*[:=]?\s*([1-6])", chk_low)
                if m_wd:
                    die1 = int(m_wd.group(1))
    return kind, lines, cid, country_id, die1, die2


def _extract_cambridge_five_scoring_ids(lines: list[str]) -> list[int]:
    """Extract revealed US Scoring card IDs from Playdek's The Cambridge Five (#104) Game Log lines.

    Playdek prints e.g. `USrevealsMideastScoring`, `US reveals Europe Scoring`, `US reveals Asia Scoring`,
    `US reveals Central America Scoring`, `US reveals South America Scoring`, `US reveals Africa Scoring`,
    or `US reveals Southeast Asia Scoring`.
    """
    joined = re.sub(r"[^a-z]", "", " ".join(lines).lower())
    if not joined:
        return []
    found: list[int] = []
    # Check Southeast Asia BEFORE Asia so `southeastasiascoring` never falsely triggers `#1 Asia Scoring`!
    if "southeastasiascoring" in joined or "seascoring" in joined:
        found.append(38)
        joined = joined.replace("southeastasiascoring", "").replace("seascoring", "")
    if "centralamericascoring" in joined:
        found.append(37)
        joined = joined.replace("centralamericascoring", "")
    if "southamericascoring" in joined:
        found.append(81)
        joined = joined.replace("southamericascoring", "")
    if "middleeastscoring" in joined or "mideastscoring" in joined:
        found.append(3)
    if "europescoring" in joined:
        found.append(2)
    if "asiascoring" in joined:
        found.append(1)
    if "africascoring" in joined:
        found.append(79)
    return sorted(set(found))


def _countries_for_scoring_cards(scoring_ids: list[int]) -> set[int]:
    """Return the union of country IDs belonging to the regions named on `scoring_ids`."""
    se_asia_ids = {34, 35, 36, 37, 38, 39, 40}
    region_map = {
        1: "Asia",
        2: "Europe",
        3: "Middle East",
        37: "Central America",
        79: "Africa",
        81: "South America",
    }
    allowed: set[int] = set()
    for sc in scoring_ids:
        if sc == 38:
            allowed.update(se_asia_ids)
        elif sc in region_map:
            want_reg = region_map[sc]
            for cid, info in COUNTRIES_BY_ID.items():
                if info.get("region") == want_reg:
                    allowed.add(int(cid))
    return allowed


def _is_confirmed_past_headline_select(top_flat: str) -> bool:
    """Return True ONLY when Playdek's top bar positively moved past 'Select a Card to Headline'.

    Never treat OCR-garbled 'Select a Card to Headline' (e.g. Match-18 'headline cy celeeta garada')
    as proof of Headline confirmation!
    """
    if not top_flat:
        return False
    if any(k in top_flat for k in ("selectacard", "toheadline", "celeeta", "selectcardtohead")):
        return False
    return any(
        k in top_flat
        for k in (
            "waitingforopponent",
            "waitingforplayer",
            "place",
            "remove",
            "selectcoup",
            "attemptrealign",
            "discard",
            "choose",
            "playyouraction",
            "endofturn",
        )
    )


def _looks_like_headline_card_select(top_flat: str) -> bool:
    """Return True when Playdek is still asking USSR to pick a Headline card (including OCR garbles)."""
    if not top_flat:
        return False
    if any(k in top_flat for k in ("selectacardtoheadline", "selectacard", "toheadline", "celeeta")):
        return True
    return (
        "headline" in top_flat
        and not any(
            k in top_flat
            for k in (
                "waiting",
                "opponent",
                "place",
                "remove",
                "discard",
                "choose",
                "coup",
                "realign",
                "playyouraction",
            )
        )
    )


def _detect_revealed_headline_pair(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    turn: int,
    known_ussr_cid: int | None = None,
) -> tuple[int | None, int | None]:
    """Read revealed US and USSR Headline cards during Playdek Headline resolution.

    Playdek moves whichever Headline card is CURRENTLY resolving (US or USSR!) into the
    lower-right floating card dock `[0.66, 0.67, 0.80, 0.82]` and leaves the waiting card
    at top-left `[0.095, 0.04, 0.19, 0.17]` or top-right `[0.75, 0.03, 0.93, 0.18]`, while
    the bottom Game Log bar displays `CardA & CardB`. Never assume the floating dock belongs
    to USSR! When `known_ussr_cid` is provided, any distinct matched card is US's Headline.
    """
    excl = _era_excluded_card_ids(turn)

    def _ocr_slot(roi: list[float], min_score: float = 0.72) -> int | None:
        items = ocr_roi(perceptor, frame, roi)
        kept: list[str] = []
        has_scoring_hdr = False
        for t, _, _ in items:
            ft = re.sub(r"[^a-z]", "", t.lower())
            if any(k in ft for k in ("maynotbe", "notbeheld", "notbehelo", "maynot")):
                has_scoring_hdr = True
                continue
            kept.append(t)
        txt = " ".join(kept)
        if not txt:
            return None
        # Match-18 T10 Headline regression: when 'MAY NOT BE HELD' (red Scoring card banner) is present
        # on the top-left/top-right Headline slot, ALWAYS resolve Scoring cards FIRST so a clipped
        # 'SOUTH AMERICA' (missing 'SCORING' at bottom edge) NEVER fuzzy-matches #53 South African Unrest!
        flat_txt = re.sub(r"[^a-z]", "", txt.lower())
        if has_scoring_hdr or "oring" in flat_txt or "scori" in flat_txt:
            if "southeast" in flat_txt:
                return 38
            if "central" in flat_txt:
                return 37
            if "southamerica" in flat_txt or ("south" in flat_txt and "amer" in flat_txt):
                return 81
            if "middleeast" in flat_txt or "mideast" in flat_txt:
                return 3
            if "africa" in flat_txt:
                return 79
            if "europe" in flat_txt:
                return 2
            if "asia" in flat_txt or "asla" in flat_txt:
                return 1
        hit = _match_card_id(txt, excluded_ids=excl, min_score=min_score)
        if hit is not None:
            return hit
        # Match-10 T9 Headline regression: Playdek card artwork can contain printed photo text
        # (e.g. `#88 Reagan Bombs Libya*` prints 'BENINA AIRFIELD / 15 APR 86' below the title!),
        # which dilutes full-join fuzzy matching below `min_score`. Retry top title prefixes!
        if len(kept) >= 2:
            for k_pref in (2, 3, 1):
                if k_pref < len(kept):
                    hit_p = _match_card_id(" ".join(kept[:k_pref]), excluded_ids=excl, min_score=min_score)
                    if hit_p is not None:
                        return hit_p
        return None

    tl_cid = _ocr_slot([0.095, 0.04, 0.19, 0.17])
    tr_cid = _ocr_slot([0.75, 0.03, 0.93, 0.18])
    dock_cid = _ocr_slot([0.66, 0.67, 0.80, 0.82])

    # Parse bottom 'Turn X, Headline Phase: CardA & CardB' tab
    tab_pair: list[int] = []
    bot_items = ocr_roi(perceptor, frame, [0.25, 0.94, 0.95, 0.995])
    for txt, _, _ in bot_items:
        if "&" in txt:
            parts = [p.strip() for p in txt.split("&", 1)]
            cids = [_match_card_id(p, excluded_ids=excl, min_score=0.70) for p in parts]
            cids_clean = [int(c) for c in cids if c is not None]
            if len(cids_clean) == 2 and cids_clean[0] != cids_clean[1]:
                tab_pair = cids_clean
                break

    if known_ussr_cid is not None:
        ussr_cid: int | None = int(known_ussr_cid)
        us_cid: int | None = None
        if tab_pair and ussr_cid in tab_pair:
            other = [c for c in tab_pair if c != ussr_cid]
            if other:
                us_cid = other[0]
        if us_cid is None:
            for cand in (tl_cid, dock_cid, tr_cid):
                if cand is not None and int(cand) != ussr_cid:
                    us_cid = int(cand)
                    break
        return us_cid, ussr_cid

    us_cid = tl_cid
    ussr_cid = tr_cid if (tr_cid is not None and tr_cid != us_cid) else (dock_cid if dock_cid != us_cid else None)
    if (us_cid is None or ussr_cid is None) and tab_pair:
        if ussr_cid is not None and us_cid is None:
            other = [c for c in tab_pair if c != ussr_cid]
            if other:
                us_cid = other[0]
        elif us_cid is not None and ussr_cid is None:
            other = [c for c in tab_pair if c != us_cid]
            if other:
                ussr_cid = other[0]
    if us_cid is not None and ussr_cid is not None and us_cid == ussr_cid:
        return None, None
    return us_cid, ussr_cid


def _match_us_gamelog_tab(text: str, turn: int, ar: int) -> bool:
    """Return True if a bottom Game Log tab label corresponds to `Turn <turn>, US AR <ar>` (or Headline)."""
    flat = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", text.lower()))
    if not flat:
        return False
    if ar == 0:
        return ("headline" in flat) and (f"turn{turn}" in flat or f"{turn}headline" in flat or f"n{turn}headline" in flat)
    if "ussr" in flat or "ssrar" in flat:
        return False
    if f"usar{ar}" in flat:
        if any(f"turn{ot}" in flat for ot in range(1, 11) if ot != turn):
            return False
        return True
    return False


def _read_latest_us_gamelog(
    hud_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    turn: int,
    ar: int,
    retries: int = 3,
) -> list[str]:
    """Open Playdek's bottom Game Log tab for `Turn <turn>, US AR <ar>` (or Headline), read all lines, and close."""
    for attempt in range(retries):
        if attempt > 0:
            f_retry = _capture_raw(hud_url)
            if f_retry is not None:
                frame = f_retry
        bar_items = ocr_roi(perceptor, frame, [0.08, 0.945, 0.96, 1.00])
        hit_xy: list[float] | None = None
        for t, _, cxy in bar_items:
            if _match_us_gamelog_tab(t, turn, ar):
                hit_xy = cxy
                break
        if hit_xy is None and attempt < retries - 1:
            # Start drag at x=0.78 (not 0.86) to avoid bottom-right Steam overlay notifications [0.82..0.99]!
            # Late War (Turn >= 7) accumulates many bottom Game Log tabs, so perform 2 drags per attempt.
            n_drags = 2 if int(turn) >= 7 else 1
            for d_idx in range(n_drags):
                print(
                    f"[vs_ai_ussr] Scrolling bottom Game Log bar right (attempt {attempt+1}{f'.{d_idx+1}' if n_drags > 1 else ''}) -> drag (0.78->0.14, 0.972)",
                    flush=True,
                )
                _drag_norm(hud_url, 0.78, 0.972, 0.14, 0.972, label=f"Scroll Game Log #{attempt+1}", duration=0.30)
                time.sleep(0.32)
            continue
        if hit_xy is None:
            return []

        tx = max(0.10, min(0.92, float(hit_xy[0])))
        _req(f"{hud_url}/api/click_norm", {"nx": tx, "ny": 0.972, "label": f"Open US Game Log T{turn} AR{ar}"})
        time.sleep(0.42)
        f_pop = _capture_raw(hud_url)
        if f_pop is None:
            return []

        span = _find_opened_gamelog_popup_xspan(f_pop, tx)
        if span is None:
            # Close any stray popup & retry
            _ensure_gamelog_popups_closed(hud_url, f_pop, reason="retry_us_gamelog")
            time.sleep(0.25)
            continue

        x0, x1 = span
        top_y = _find_gamelog_popup_top_y(f_pop, x0, x1)
        pages: list[list[str]] = []
        p1_lines = [t for t, _, _ in ocr_roi(perceptor, f_pop, [x0, top_y, x1, 0.985])]
        if p1_lines:
            pages.append(p1_lines)

        # Only scroll inside tall Game Log popups that can overflow (top_y <= 0.74 or >= 6 lines);
        # short 2-5 line popups (standard Ops/Space/Coup) have no scrollbar and skipping saves ~1.1s per AR!
        mid_x = 0.5 * (x0 + x1)
        if ar == 0 or top_y <= 0.74 or len(p1_lines) >= 6:
            prev_merged_len = len(p1_lines)
            for _scr_i in range(5):
                if not _drag_norm(
                    hud_url,
                    mid_x,
                    0.93,
                    mid_x,
                    0.75,
                    label=f"Scroll US Game Log Popup Down #{_scr_i + 1}",
                    duration=0.32,
                ):
                    break
                time.sleep(0.30)
                f_pop2 = _capture_raw(hud_url)
                if f_pop2 is None:
                    break
                p2_lines = [t for t, _, _ in ocr_roi(perceptor, f_pop2, [x0, top_y, x1, 0.985])]
                if not p2_lines:
                    break
                pages.append(p2_lines)
                merged_now = _merge_scrolled_gamelog_pages(pages)
                if len(merged_now) <= prev_merged_len:
                    break
                prev_merged_len = len(merged_now)

        # Close popup cleanly: ALWAYS click the opened popup's header directly (even if scrolled dense white text
        # makes `find_open_gamelog_popup_spans(f_pop2)` miss it!), then verify all popups are closed!
        close_x = _safe_gamelog_header_click_x(x0, x1, mid_x)
        _req(f"{hud_url}/api/click_norm", {"nx": close_x, "ny": top_y, "label": "Close US Game Log Popup"})
        time.sleep(0.22)
        _ensure_gamelog_popups_closed(hud_url, None, reason="after_us_gamelog_read")
        merged = _merge_scrolled_gamelog_pages(pages) if len(pages) > 1 else (pages[0] if pages else [])
        if merged:
            # Playdek creates an in-progress body-less US AR tab (e.g. ['SocialistGovernments'] or ['KoreanWar*'])
            # BEFORE US AI finishes placing its Ops / rolling its War die, and an occluded Headline popup can
            # return garbage OCR like ['3', 'I3'] while an interactive dialog (e.g. Olympic Games) is still open!
            body_joined = re.sub(r"[^a-z0-9:\+\-]", "", " ".join(merged).lower())
            if ar == 0:
                has_hl_body = (
                    any(
                        k in body_joined
                        for k in ("headline", "event:", "us+", "us-", "ussr+", "ussr-", "defcon", "scoring", "victory", "defeat", "boycott", "participate")
                    )
                    or _extract_us_headline_card(merged, _era_excluded_card_ids(turn)) is not None
                )
                if not has_hl_body:
                    return []
            elif ar > 0:
                has_ar_body = any(
                    k in body_joined
                    for k in (
                        "placeinfluence",
                        "coup",
                        "realign",
                        "space",
                        "event:",
                        "us+",
                        "us-",
                        "ussr+",
                        "ussr-",
                        "discard",
                        "trap",
                        "success",
                        "fail",
                        "defeat",
                        "victory",
                        "scoring",
                        "gains",
                        "loses",
                        "defcon",
                        "milops",
                        "militaryops",
                    )
                )
                if not has_ar_body:
                    return []
            print(f"[vs_ai_ussr] Read US Game Log (T{turn} AR{ar}): {merged}", flush=True)
            return merged
    return []


def _extract_us_headline_card(lines: list[str], excluded_ids: set[int]) -> int | None:
    """Extract US's Headline card ID from Playdek's `Turn X, Headline Phase` Game Log popup."""
    # Playdek format: "USHeadlinesMarshallPlan*", "US plays ...", "Event:MarshallPlan*"
    for pat in (
        r"(?:us\s*headlines?[:\s]*|us\s+plays?\s+)([A-Za-z0-9\s\-\'\.\"&/\*]+?)(?:\.|,|;|$)",
        r"event\s*:\s*([A-Za-z0-9\s\-\'\.\"&/\*]+?)(?:\.|,|;|$)",
    ):
        for ln in lines:
            if "ussr" in ln.lower() and "usheadlines" not in ln.lower().replace(" ", ""):
                continue
            m = re.search(pat, ln, re.IGNORECASE)
            if m:
                cid = _match_card_id(m.group(1), excluded_ids=excluded_ids, min_score=0.72)
                if cid is not None:
                    return cid
    # Try matching card titles line by line (excluding USSR's own headline card in excluded_ids)
    for idx, ln in enumerate(lines):
        if any(k in ln.lower() for k in ("turn", "headline", "click to", "score is", "defcon", "ussr")):
            continue
        cid = _match_card_id(ln, excluded_ids=excluded_ids, min_score=0.78)
        if cid is not None:
            return cid
        if idx + 1 < len(lines):
            cid2 = _match_card_id(f"{ln} {lines[idx+1]}", excluded_ids=excluded_ids, min_score=0.80)
            if cid2 is not None:
                return cid2
    return None


def _finish_current_us_card_substeps(engine_url: str, max_steps: int = 16) -> int:
    """Safely finish any remaining shadow substeps belonging to US so control returns cleanly to USSR."""
    done = 0
    for _ in range(max_steps):
        sh = _req(f"{engine_url}/summary")
        if sh.get("is_terminal"):
            break
        if sh.get("waiting_for_die"):
            die_info = sh["waiting_for_die"]
            if die_info.get("actor") != "US":
                break
            _req(f"{engine_url}/commit_die_roll", {"roller_die": 3, "opp_die": 3 if die_info.get("needs_two_dice") else 0})
            done += 1
            continue
        if sh.get("decision_player") != "US":
            break
        if sh.get("decision_type") == "SELECT_CARD" and int(sh.get("resolving_card_id", 0)) == 0:
            break
        legal = _req(f"{engine_url}/legal_actions")["actions"]
        if not legal:
            break
        # Prefer confirm_done / early stop if allowed; at DEFCON<=2 prefer non-battleground POINT_NODE to avoid phantom DEFCON-1!
        pick = next((a for a in legal if a.get("ui_intent") == "confirm_done"), None)
        if pick is None:
            pick = next((a for a in legal if a.get("semantic_button") == "play_mode_ops_influence"), None)
        if pick is None and sh.get("decision_type") == "POINT_NODE" and int(sh.get("defcon", 5)) <= 2:
            pick = next(
                (
                    a
                    for a in legal
                    if a.get("target_country_id") is not None
                    and not COUNTRIES_BY_ID.get(int(a["target_country_id"]), {}).get("battleground", False)
                ),
                None,
            )
        if pick is None:
            pick = legal[0]
        rec = _req(f"{engine_url}/commit_action", {"flat_action_id": pick["flat_action_id"]})["record"]
        print(f"[vs_ai_ussr] Finished US shadow substep -> {rec['action_name']}", flush=True)
        done += 1
    return done


def _strip_lone_gunman_ussr_ops(lines: list[str]) -> list[str]:
    """Strip USSR's own 1-Op Event resolution from a US `#62 "Lone Gunman"` Game Log!

    Handles BOTH Playdek orderings:
      1. Ops-First (`PlaceInfluence(1Ops): US +1 in Zaire ... Event: "Lone Gunman" ... Coup(1Ops): Target: Angola`):
         strip everything from `Event: "Lone Gunman"` / `US reveals` onward.
      2. Event-First (`Event: "Lone Gunman" ... US reveals ... Coup(1Ops): Target: Angola ... PlaceInfluence(1Ops): US +1 in Zaire`):
         there are TWO Ops sections after `Event:`; the 1st belongs to USSR's free Event Op and the LAST belongs to US!
         Keep the preamble lines (`Turn...`, `"Lone Gunman"*`) plus strictly the LAST Ops section.
    """
    ev_idx = next(
        (
            i
            for i, ln in enumerate(lines)
            if ("event" in re.sub(r"[^a-z0-9]", "", ln.lower()) and "lonegunman" in re.sub(r"[^a-z0-9]", "", ln.lower()))
            or "usreveals" in re.sub(r"[^a-z0-9]", "", ln.lower())
        ),
        None,
    )
    if ev_idx is None:
        return list(lines)

    def _is_ops_hdr(ln: str) -> bool:
        fl = re.sub(r"[^a-z]", "", ln.lower())
        if "ussrmilitary" in fl or "usmilitary" in fl:
            return False
        return any(k in fl for k in ("placeinfluence", "einfluence", "coup", "realign", "spacerace"))

    before_ev = lines[:ev_idx]
    if any(_is_ops_hdr(ln) for ln in before_ev):
        return before_ev
    # Event-First ordering: find Ops headers after `Event: "Lone Gunman"`
    after_hdrs = [i for i in range(ev_idx + 1, len(lines)) if _is_ops_hdr(lines[i])]
    if len(after_hdrs) >= 2:
        return before_ev + lines[after_hdrs[-1] :]
    if len(after_hdrs) == 1:
        tail = lines[after_hdrs[0] :]
        tail_flat = re.sub(r"[^a-z0-9+]", "", " ".join(tail).lower())
        # Single post-event block belonging to USSR (not US) -> omit so USSR's Coup isn't replayed as US!
        if "ussrmilitaryops" in tail_flat or "ussr+" in tail_flat:
            return before_ev
        return before_ev + tail
    return before_ev


def _strip_che_ussr_event_lines(lines: list[str]) -> tuple[list[str], bool]:
    """Strip USSR's `Event: Che` Coup block from a US `#107 Che` Game Log!

    When US plays `#107 Che` for Ops (either Ops-First `PlaceInfluence(3Ops): US+1... Event:Che Coup(3Ops): ...`
    or Event-First `Event:Che Coup(3Ops): ... PlaceInfluence(3Ops): US+1...`), the `Event:Che` section belongs
    to **USSR's** free Coup(s) — NEVER parse USSR's `Coup(3Ops)` as a US battleground Coup (which would trigger
    a phantom DEFCON-1 terminal + full re-import)! Returns `(us_only_lines, had_che_event)`.
    """
    out: list[str] = []
    in_che_event = False
    had_che_event = False
    for ln in lines:
        fl = re.sub(r"[^a-z0-9]", "", ln.lower())
        if "event" in fl and "che" in fl:
            in_che_event = True
            had_che_event = True
            continue
        if in_che_event:
            # Stop skipping once US's own subsequent Ops block starts (Event-First ordering)
            if any(k in fl for k in ("placeinfluence", "realignment", "spacerace")) or fl.startswith(("us+", "us-", "usrolls")):
                in_che_event = False
            else:
                continue
        out.append(ln)
    return out, had_che_event


def _filter_revealed_opp_hand_cards(frame: np.ndarray | None, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter `#98 Aldrich Ames` revealed mid-screen opponent hand detections (`[0.12..0.88, 0.48..0.69]`).

    Match-17 T9 AR7 regression:
      1. Never include #6 (The China Card) or #98 (floating Aldrich Ames Remix itself).
      2. Never confuse exposed world-map region banners (e.g. 'South America' at y=0.58 -> #81 South America
         Scoring with white_frac=0.000!) for a revealed opponent card: require 'scoring' in OCR text for
         Scoring cards AND require bright white Playdek card-face pixels (white_frac >= 0.12) on non-blank frames.
      3. Aim `click_norm` at the true center of `bbox_norm` (instead of the bottom-tray downward offset that
         pushed single revealed cards onto their bottom border at y=0.686).
    """
    has_real_pixels = frame is not None and frame.size > 0 and int(frame.max()) > 0
    h, w = (frame.shape[:2] if has_real_pixels else (0, 0))
    out: list[dict[str, Any]] = []
    for c in cards:
        cid = int(c.get("card_id") or 0)
        if cid in (0, 6, 98):
            continue
        ocr_low = str(c.get("ocr_text") or "").lower()
        if cid in SCORING_CARD_IDS and "scoring" not in ocr_low:
            continue
        bbox = c.get("bbox_norm")
        if has_real_pixels and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x0, y0, x1, y1 = [float(v) for v in bbox]
            px0, px1 = max(0, int(x0 * w)), min(w, int(x1 * w))
            py0, py1 = max(0, int((y0 - 0.01) * h)), min(h, int((y1 + 0.03) * h))
            patch = frame[py0:py1, px0:px1]
            if patch.size > 0:
                white_frac = float(((patch[:, :, 0] > 195) & (patch[:, :, 1] > 195) & (patch[:, :, 2] > 195)).mean())
                if white_frac < 0.12:
                    continue
        c_copy = dict(c)
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x0, y0, x1, y1 = [float(v) for v in bbox]
            c_copy["click_norm"] = [round(0.5 * (x0 + x1), 4), round(min(0.66, 0.5 * (y0 + y1)), 4)]
        out.append(c_copy)
    return out


def _sync_us_from_gamelog_lines(
    engine_url: str,
    lines: list[str],
    shadow: dict[str, Any],
    modal_card_id: int | None = None,
    modal_mode: str | None = None,
    modal_country_id: int | None = None,
    modal_die: int | None = None,
    modal_opp_die: int | None = None,
    live_defcon: int | None = None,
    allow_card_fallback: bool = False,
) -> bool:
    """Replay US AI's observed move (from modal and/or blue Game Log) into `:8771` shadow engine."""
    summary = _req(f"{engine_url}/summary")
    if summary.get("decision_player") != "US" and not (
        summary.get("waiting_for_die") and summary["waiting_for_die"].get("actor") == "US"
    ):
        return False

    turn = int(summary.get("turn", 1))
    era_excl = _era_excluded_card_ids(turn)
    ussr_hand_ids = {int(c["id"]) for c in summary.get("ussr_hand", [])}
    excl = era_excl | ussr_hand_ids

    joined = " ".join(lines)
    low = joined.lower()
    flat = re.sub(r"[^a-z0-9]", "", low)
    if summary.get("phase") == "HEADLINE" and modal_card_id is None and "reshuffle" in flat:
        try:
            res_shuf = _req(f"{engine_url}/sync_reshuffle", {})
            if res_shuf.get("count"):
                print(f"[vs_ai_ussr] Headline Game Log *RESHUFFLE* -> cleared {res_shuf['count']} stale DISCARD_PILE cards", flush=True)
        except Exception:
            pass

    # Match 37 T6 AR2 regression: detect US Quagmire trap-discard modals / Game Log entries BEFORE SelectCard
    # and BEFORE mode selection! A Quagmire discard NEVER triggers the discarded card's Event (e.g. #33
    # De-Stalinization). If shadow lost QUAGMIRE_ACTIVE (e.g. after an earlier failed roll), restore
    # QUAGMIRE_ACTIVE before committing US SelectCard so ts_engine takes the true TRAP_ESCAPE discard path!
    is_trap_discard = (
        modal_mode == "trap"
        or any(k in flat for k in ("traproll", "trapescaped", "trapfailed"))
        or ("usdiscards" in flat and "event:" not in low and any(k in flat for k in ("quagmire", "beartrap", "trap")))
    )
    if (
        is_trap_discard
        and summary.get("decision_player") == "US"
        and summary.get("decision_type") == "SELECT_CARD"
        and int(summary.get("resolving_card_id") or 0) == 0
    ):
        eff_us_tr = {str(e).upper() for e in (summary.get("active_effects") or [])}
        if "QUAGMIRE_ACTIVE" not in eff_us_tr:
            if modal_mode == "trap" or "quagmire" in flat or "usdiscards" in flat or "traproll" in flat:
                _req(f"{engine_url}/sync_active_effects", {"active_card_ids": [42], "clear_missing": False})
                summary = _req(f"{engine_url}/summary")
                print(
                    f"[vs_ai_ussr] Restored QUAGMIRE_ACTIVE before US trap-discard SelectCard #{modal_card_id} (preventing phantom Event!)",
                    flush=True,
                )
            else:
                print(
                    f"[vs_ai_ussr] Observed US trap discard while QUAGMIRE_ACTIVE not active -> skipping Event replay (lines={lines[:4]!r})",
                    flush=True,
                )
                return False

    # 1. Determine US card ID
    cid = modal_card_id
    if (
        cid is None
        and summary.get("decision_player") == "US"
        and summary.get("decision_type") == "SELECT_CARD"
        and int(summary.get("resolving_card_id") or 0) == 49
    ):
        # Match-13 T5 Headline regression: USSR played #49 Missile Envy and US must reveal & give its
        # highest-Op card (e.g. 'USrevealsFlowerPower*'). Parse the REAL revealed card from Game Log
        # BEFORE fallback can hallucinate a US-event card like #23 Marshall Plan!
        rev_us_cid: int | None = None
        for r_idx, r_ln in enumerate(lines):
            if "reveals" in r_ln.lower() and "ussrreveals" not in re.sub(r"[^a-z]", "", r_ln.lower()):
                after_r = re.sub(r"^.*?reveals\s*", "", r_ln, flags=re.IGNORECASE).strip()
                cands_r = [after_r]
                if r_idx + 1 < len(lines):
                    cands_r.append(f"{after_r} {lines[r_idx + 1]}".strip())
                for ct_r in cands_r:
                    rm = _match_card_id(ct_r, excluded_ids=excl | {49}, min_score=0.72)
                    if rm is not None:
                        rev_us_cid = int(rm)
                        break
                if rev_us_cid is not None:
                    break
        if rev_us_cid is not None:
            _req(
                f"{engine_url}/ensure_card_in_hand",
                {"side": "US", "card_id": int(rev_us_cid), "force_from_opp": True},
            )
            rec_me_us = _commit_legal(
                engine_url,
                lambda a, tc=int(rev_us_cid): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                f"US MissileEnvy Reveal #{rev_us_cid}",
            )
            if rec_me_us is not None:
                return True

    if (
        cid is None
        and summary.get("decision_player") == "US"
        and summary.get("decision_type") == "SELECT_CARD"
        and int(summary.get("resolving_card_id") or 0) == 10
    ):
        # Blockade (#10) discard substep: extract the exact card US discarded (e.g. 'USdiscardsNuclearTestBan')
        # instead of re-matching Blockade (#10) itself from the Headline header!
        disc_cid: int | None = None
        for d_idx, d_ln in enumerate(lines):
            d_low = d_ln.lower()
            if "discards" in d_low:
                after_d = re.sub(r"^.*?discards\s*", "", d_ln, flags=re.IGNORECASE).strip()
                cands = [after_d]
                if d_idx + 1 < len(lines):
                    cands.append(f"{after_d} {lines[d_idx + 1]}".strip())
                for ct in cands:
                    dm = _match_card_id(ct, excluded_ids=excl | {10}, min_score=0.72)
                    if dm is not None:
                        disc_cid = dm
                        break
                if disc_cid is not None:
                    break
        if disc_cid is not None:
            _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": int(disc_cid), "force_from_opp": False})
            _commit_legal(
                engine_url,
                lambda a, tc=int(disc_cid): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                f"US Blockade Discard #{disc_cid}",
            )
            _finish_current_us_card_substeps(engine_url)
            return True
        if "westgermany" in flat or "removesall" in flat:
            _commit_legal(engine_url, lambda a: a.get("ui_intent") == "confirm_done", "US Blockade Decline Discard")
            _finish_current_us_card_substeps(engine_url)
            return True

    if cid is None:
        if summary.get("phase") == "HEADLINE":
            # Exclude USSR's own headline card too
            ussr_hl_ids: set[int] = set()
            for rec in reversed(summary.get("history", [])[-6:]):
                m_h = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                if m_h and rec.get("side") == "USSR":
                    ussr_hl_ids.add(int(m_h.group(1)))
                    break
            cid = _extract_us_headline_card(lines, excl | ussr_hl_ids)
        else:
            for idx, ln in enumerate(lines[:5]):
                if any(k in ln.lower() for k in ("turn", "place influence", "coup", "realignment", "space race")):
                    continue
                m_c = _match_card_id(ln, excluded_ids=excl, min_score=0.76)
                if m_c is not None:
                    cid = m_c
                    break
                if idx + 1 < min(len(lines), 5):
                    m_c2 = _match_card_id(f"{ln} {lines[idx+1]}", excluded_ids=excl, min_score=0.78)
                    if m_c2 is not None:
                        cid = m_c2
                        break

    # Guard: periodic Game Log reads can catch an IN-PROGRESS US Realignment popup (e.g.
    # `['FormosanResolution*', 'Realignment(2Ops):']` with 0 `Target:` / `rolls` lines yet) BEFORE Playdek
    # shows the first `realign_result` modal! Never commit an empty Realignment and prematurely PASS!
    if (
        modal_mode is None
        and not allow_card_fallback
        and "realign" in flat
        and "target" not in flat
        and "rolls" not in flat
        and "placeinfluence" not in flat
        and "event:" not in low
    ):
        return False

    # 2. Commit US SELECT_CARD if needed (first finish any leftover USSR-triggered US event substeps like
    # CIA Created SELECT_OP_MODE or Blockade #10 discard SELECT_CARD where resolving_card_id != 0 and != cid!)
    summary = _req(f"{engine_url}/summary")
    cur_rcid = int(summary.get("resolving_card_id") or 0)
    cur_pcid = int(summary.get("pending_op_card_id") or 0)
    # Match-2 T2 Headline regression: when US is executing a pending Ops action (`SELECT_OP_MODE`, e.g.
    # CIA Created #26 / Lone Gunman #62 / ABM Treaty #57 / opponent-event Ops), a `coup_result`/`realign_result`
    # modal's country text (e.g. 'Vietnam') can fuzzy-match another card (`#9 Vietnam Revolts`)!
    # Lock `cid` to the active op card (`cur_pcid` / `cur_rcid`) so we commit Coup/Realign instead of draining!
    if (
        summary.get("decision_player") == "US"
        and summary.get("decision_type") == "SELECT_OP_MODE"
        and (cur_pcid != 0 or cur_rcid != 0)
        and modal_mode in ("coup", "realign")
    ):
        cid = cur_pcid or cur_rcid
    if (
        summary.get("decision_player") == "US"
        and cid is not None
        and not (modal_mode == "realign" and summary.get("decision_type") == "POINT_NODE")
        and (cur_rcid not in (0, 67, int(cid)) or cur_pcid not in (0, int(cid)))
        and cur_rcid not in (67, int(cid))
        and cur_pcid != int(cid)
    ):
        _finish_current_us_card_substeps(engine_url)
        summary = _req(f"{engine_url}/summary")
    if summary.get("decision_player") == "US" and summary.get("decision_type") == "SELECT_CARD":
        if int(summary.get("resolving_card_id") or 0) == 10 and "usdiscards" not in flat:
            # Blockade (#10) where US declined to discard a 3+ Op card (West Germany wiped) -> commit PASS!
            _commit_legal(
                engine_url,
                lambda a: a.get("ui_intent") == "confirm_done",
                "US Blockade Decline Discard (PASS)",
            )
            summary = _req(f"{engine_url}/summary")
        elif int(summary.get("resolving_card_id") or 0) == 108 and (cid is None or int(cid) == 108):
            # Match-15 T6 Headline regression: #108 Our Man in Tehran is ALREADY resolving its hidden
            # top-5 deck discard substep (so #108 itself is not a legal SelectCard). Commit PASS cleanly!
            _commit_legal(
                engine_url,
                lambda a: a.get("ui_intent") == "confirm_done",
                "US Our Man in Tehran Done (PASS)",
            )
            summary = _req(f"{engine_url}/summary")
    if summary.get("decision_player") == "US" and summary.get("decision_type") == "SELECT_CARD":
        if cid is not None:
            if int(cid) == 6:
                # If a pre-AR board alignment already saw China Card flipped face-down to USSR on Steam
                # BEFORE US's China Card AR Game Log was committed, temporarily restore US China Card
                # ownership so SelectCard #6 is legal (committing #6 flips it back face-down to USSR!).
                legal_now = _req(f"{engine_url}/legal_actions")["actions"]
                if not any(a.get("ui_intent") == "select_card" and a.get("target_card_id") == 6 for a in legal_now):
                    _req(
                        f"{engine_url}/sync_board_countries",
                        {"countries": {}, "china_card_holder": "US", "china_card_playable": True},
                    )
            _req(
                f"{engine_url}/ensure_card_in_hand",
                {"side": "US", "card_id": int(cid), "force_from_opp": bool(modal_card_id is not None)},
            )
            committed = _commit_legal(
                engine_url,
                lambda a, target=int(cid): a.get("ui_intent") == "select_card" and a.get("target_card_id") == target,
                f"US SelectCard #{cid}",
            )
            # Explicit recovery fallback only when Steam already moved past US's turn: NEVER prefer Scoring
            # cards OR hand-mutating / trap / game-ending cards (#5 Five Year Plan randomly discards a USSR
            # card from shadow — in Match 22 T4 Headline that evicted USSR's real #81 South America Scoring!).
            _UNSAFE_US_FALLBACK_CARDS = frozenset(SCORING_CARD_IDS) | frozenset(
                {5, 10, 26, 42, 44, 45, 49, 50, 62, 67, 87, 94, 98, 100}
            )
            if committed is None:
                if not allow_card_fallback:
                    print(
                        f"[vs_ai_ussr] Refused US SelectCard fallback (card=#{cid} not legal in shadow) -> waiting for cleaner read",
                        flush=True,
                    )
                    return False
                (
                    _commit_legal(
                        engine_url,
                        lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") not in _UNSAFE_US_FALLBACK_CARDS,
                        "US SelectCard Safe Fallback",
                    )
                    or _commit_legal(
                        engine_url,
                        lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") not in SCORING_CARD_IDS,
                        "US SelectCard NonScoring Fallback",
                    )
                    or _commit_legal(engine_url, lambda a: a.get("ui_intent") == "select_card", "US SelectCard Fallback")
                )
        else:
            if not allow_card_fallback:
                print(
                    f"[vs_ai_ussr] Refused US SelectCard fallback (no readable card in lines={lines[:4]!r})",
                    flush=True,
                )
                return False
            _UNSAFE_US_FALLBACK_CARDS = frozenset(SCORING_CARD_IDS) | frozenset(
                {5, 10, 26, 42, 44, 45, 49, 50, 62, 67, 87, 94, 98, 100}
            )
            # Explicit recovery fallback only when Steam already moved past US's turn: NEVER prefer Scoring
            # or hand-destroying cards (#5 Five Year Plan)!
            (
                _commit_legal(
                    engine_url,
                    lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") not in _UNSAFE_US_FALLBACK_CARDS,
                    "US SelectCard Safe Fallback",
                )
                or _commit_legal(
                    engine_url,
                    lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") not in SCORING_CARD_IDS,
                    "US SelectCard NonScoring Fallback",
                )
                or _commit_legal(engine_url, lambda a: a.get("ui_intent") == "select_card", "US SelectCard Fallback")
            )

    # 3. Determine Play Mode / Op Mode (handle Event-grants-Ops cards like #32 UN Intervention, #49 Missile Envy,
    #    #47 Junta, #57 ABM Treaty, #26 CIA Created, #67 Grain Sales, #107 Che BEFORE bare Ops!)
    #    Note: #62 "Lone Gunman" grants 1 Op to USSR (not US), so strip USSR's post-Event Ops lines before
    #    parsing US's mode/targets/die (prevents USSR's Lone Gunman Coup from being re-applied as US DEFCON-1!).
    _EVENT_GRANTS_OPS_CARDS: frozenset[int] = frozenset({26, 32, 47, 49, 57, 67, 107})
    if cid == 62 and modal_mode is None:
        lg_us_lines = _strip_lone_gunman_ussr_ops(lines)
        if lg_us_lines:
            lines = lg_us_lines
            joined = " ".join(lines)
            low = joined.lower()
            flat = re.sub(r"[^a-z0-9]", "", low)
    che_had_event = False
    if (cid == 107 or cur_pcid == 107) and modal_mode is None:
        che_us_lines, che_had_event = _strip_che_ussr_event_lines(lines)
        if che_had_event and che_us_lines:
            lines = che_us_lines
            joined = " ".join(lines)
            low = joined.lower()
            flat = re.sub(r"[^a-z0-9]", "", low)
    un_paired_mode: str | None = None
    event_followup_mode: str | None = None
    if cid == 32 and "eventunintervention" in flat:
        mode = "event"
        if "coup" in flat:
            un_paired_mode = "coup"
        elif "realign" in flat:
            un_paired_mode = "realign"
        else:
            un_paired_mode = "influence"
    else:
        mode = modal_mode
        if mode is None:
            if (
                ("spacerace" in flat or ("space" in low and "attempt" in low))
                and not (int(summary.get("pending_op_card_id") or 0) in (18, 80) and "event:" in low)
            ):
                mode = "space"
            elif "coup" in flat:
                mode = "coup"
            elif "realign" in flat:
                mode = "realign"
            elif "placeinfluence" in flat or "us+" in flat:
                mode = "influence"
            elif "event:" in low or "isnowinplay" in flat:
                mode = "event"
            else:
                mode = "influence"
        if (
            cid in _EVENT_GRANTS_OPS_CARDS
            and cid != 32
            and mode in ("influence", "coup", "realign")
            and ("event:" in low or "event:" in flat or (cid == 49 and "reveals" in flat))
        ):
            event_followup_mode = mode
            mode = "event"
        # Match-14 T6 AR4 (#57 ABM Treaty) & T8 AR3 (#90 Glasnost) regression:
        # When US plays #57 ABM Treaty (Event -> DEFCON +1 + 4 Ops) or #90 Glasnost (Event First -> DEFCON +1 + 4 Ops)
        # to Coup a battleground at DEFCON 2, Playdek's `coup_result` modal omits 'Event:' while live DEFCON stays >=
        # shadow DEFCON (without Nuclear Subs). Commit Event/Event-First BEFORE Coup to avoid phantom DEFCON-1!
        _is_bg_coup = (
            mode == "coup"
            and modal_country_id is not None
            and bool(COUNTRIES_BY_ID.get(int(modal_country_id), {}).get("battleground"))
        )
        _has_nuc_subs = "NUCLEAR_SUBS_ACTIVE" in set(summary.get("active_effects") or [])
        if (
            _is_bg_coup
            and not _has_nuc_subs
            and cid in (57, 90)
            and event_followup_mode is None
            and (
                int(summary.get("defcon", 5)) <= 2
                or (live_defcon is not None and int(live_defcon) >= int(summary.get("defcon", 5)))
            )
        ):
            event_followup_mode = "coup"
            mode = "event"

    # Pre-inject UN Intervention (#32)'s paired opponent-event card BEFORE `SELECT_PLAY_MODE` (`Mode=event`)
    # so ts_engine ALWAYS offers `play_mode_event` even when US's hidden shadow hand lacked any USSR-event card!
    pre_un_paired_cid: int | None = None
    if un_paired_mode is not None:
        for p_idx, p_ln in enumerate(lines):
            if "plays" in p_ln.lower():
                after_plays = re.sub(r"^.*?plays\s*", "", p_ln, flags=re.IGNORECASE).strip()
                cand_texts = [after_plays]
                if p_idx + 1 < len(lines):
                    cand_texts.append(f"{after_plays} {lines[p_idx + 1]}".strip())
                for ct in cand_texts:
                    pm = _match_card_id(ct, excluded_ids=excl | {32}, min_score=0.72)
                    if pm is not None:
                        pre_un_paired_cid = int(pm)
                        break
                if pre_un_paired_cid is not None:
                    break
        if pre_un_paired_cid is not None:
            _req(
                f"{engine_url}/ensure_card_in_hand",
                {"side": "US", "card_id": pre_un_paired_cid, "force_from_opp": True},
            )

    summary = _req(f"{engine_url}/summary")
    # Grain Sales to Soviets (#67): when Playdek's modal shows US playing card #67 itself (not a stolen USSR card)
    # for Ops/Coup/Realign, US chose 'Return It' -> commit confirm_done first so ts_engine returns the drawn card
    # to USSR's hand instead of consuming a real USSR card!
    if (
        summary.get("decision_player") == "US"
        and int(summary.get("resolving_card_id") or 0) == 67
        and modal_card_id == 67
    ):
        _commit_legal(
            engine_url,
            lambda a: a.get("ui_intent") == "confirm_done",
            "US Grain Sales Return Card",
        )
        summary = _req(f"{engine_url}/summary")
    if summary.get("decision_player") == "US" and summary.get("decision_type") in ("SELECT_PLAY_MODE", "SELECT_OP_MODE"):
        if is_trap_discard or mode == "trap":
            # Never replay a Quagmire trap discard as a phantom card Event (e.g. De-Stalinization #33)!
            print(
                f"[vs_ai_ussr] Refusing SELECT_PLAY_MODE Event replay on US trap discard (card=#{cid}, dt={summary.get('decision_type')})",
                flush=True,
            )
            return False
        sem_map = {
            "event": ("play_mode_event", "play_mode_event_first"),
            "influence": ("play_mode_ops_influence", "op_mode_influence", "play_mode_ops_first"),
            "coup": ("play_mode_ops_coup", "op_mode_coup"),
            "realign": ("play_mode_ops_realign", "op_mode_realign"),
            "space": ("play_mode_space",),
        }
        want_mode = event_followup_mode if (event_followup_mode and summary.get("decision_type") == "SELECT_OP_MODE") else mode
        if summary.get("decision_type") == "SELECT_OP_MODE" and want_mode == "event":
            # Match 33 T3 AR6 (#16 Warsaw Pact Formed*) regression: when Event ALREADY resolved and shadow is
            # strictly at `SELECT_OP_MODE`, `event` is never a legal choice — select `influence` cleanly
            # without emitting a spurious `US ModeFallback(event)`!
            want_mode = "influence"
            mode = "influence"
        want_sems = sem_map.get(want_mode, ("play_mode_ops_influence", "op_mode_influence"))
        hit = _commit_legal(
            engine_url,
            lambda a, ws=want_sems: a.get("semantic_button") in ws,
            f"US Mode={want_mode}",
        )
        if hit is None:
            hit = _commit_legal(
                engine_url,
                lambda a: a.get("semantic_button") in ("play_mode_ops_influence", "op_mode_influence"),
                f"US ModeFallback({want_mode})",
            )
            if hit is not None:
                mode = "influence"
        if hit is None:
            _commit_legal(engine_url, lambda a: True, f"US ModeFallback({want_mode})")
        # If Event-grants-Ops (e.g. Missile Envy #49 / Junta #47 / ABM Treaty #57) transitioned into
        # USSR tied-card give or US SELECT_OP_MODE, advance straight into US's follow-up Ops mode!
        if event_followup_mode is not None:
            sh_ef = _req(f"{engine_url}/summary")
            if (
                sh_ef.get("decision_player") == "USSR"
                and sh_ef.get("decision_type") == "SELECT_CARD"
                and int(sh_ef.get("resolving_card_id") or 0) == 49
            ):
                rev_u_cid: int | None = None
                for r_idx, r_ln in enumerate(lines):
                    if "reveals" in r_ln.lower():
                        after_r = re.sub(r"^.*?reveals\s*", "", r_ln, flags=re.IGNORECASE).strip()
                        cands_r = [after_r] + ([f"{after_r} {lines[r_idx + 1]}".strip()] if r_idx + 1 < len(lines) else [])
                        for ct_r in cands_r:
                            mr = _match_card_id(ct_r, excluded_ids=era_excl | {49}, min_score=0.72)
                            if mr is not None:
                                rev_u_cid = int(mr)
                                break
                        if rev_u_cid is not None:
                            break
                if rev_u_cid is not None:
                    _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": rev_u_cid})
                    _commit_legal(
                        engine_url,
                        lambda a, tc=rev_u_cid: a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                        f"USSR MissileEnvy Give #{rev_u_cid}",
                    )
                    sh_ef = _req(f"{engine_url}/summary")
            if sh_ef.get("decision_player") == "US" and sh_ef.get("decision_type") == "SELECT_OP_MODE":
                ef_sems = sem_map.get(event_followup_mode, ("op_mode_influence", "play_mode_ops_influence"))
                _commit_legal(
                    engine_url,
                    lambda a, ws=ef_sems: a.get("semantic_button") in ws,
                    f"US EventFollowupMode={event_followup_mode}",
                )

    # UN Intervention (#32) Event: extract & commit US's paired opponent-event card (e.g. 'USplaysDe-Stalinization*')
    # and then commit the paired card's OpMode (influence / coup / realign) so shadow removes the real paired card
    # and applies all of its Ops (e.g. 3 Ops in Cuba instead of UN Intervention's 1 Op)!
    if un_paired_mode is not None:
        summary = _req(f"{engine_url}/summary")
        if summary.get("decision_player") == "US" and summary.get("decision_type") == "SELECT_CARD":
            paired_cid = pre_un_paired_cid
            if paired_cid is not None:
                _req(
                    f"{engine_url}/ensure_card_in_hand",
                    {"side": "US", "card_id": int(paired_cid), "force_from_opp": True},
                )
                _commit_legal(
                    engine_url,
                    lambda a, tc=int(paired_cid): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                    f"US UN PairedCard #{paired_cid}",
                )
            else:
                _commit_legal(engine_url, lambda a: a.get("ui_intent") == "select_card", "US UN PairedCard Fallback")
        summary = _req(f"{engine_url}/summary")
        if summary.get("decision_player") == "US" and summary.get("decision_type") in ("SELECT_PLAY_MODE", "SELECT_OP_MODE"):
            mode = un_paired_mode
            op_map = {
                "influence": ("op_mode_influence", "play_mode_ops_influence"),
                "coup": ("op_mode_coup", "play_mode_ops_coup"),
                "realign": ("op_mode_realign", "play_mode_ops_realign"),
            }
            _commit_legal(
                engine_url,
                lambda a, ws=op_map.get(mode, ("op_mode_influence",)): a.get("semantic_button") in ws,
                f"US UN PairedMode={mode}",
            )

    # Match 33 T8 AR4 regression: Star Wars (#85) lets US pick & trigger any non-scoring card from the
    # Discard Pile (e.g. ['StarWars*', 'Event:StarWars*', 'Event:TheVoiceofAmerica', 'USSR-2inZaire[0][0]', ...]).
    # Parse the secondary `Event:<Card>` from `lines` and commit that exact discard-pile card BEFORE Section 4
    # replays the country influence deltas, so shadow doesn't fall back to legal[0] (#17 De Gaulle)!
    sh_sw = _req(f"{engine_url}/summary")
    if (
        sh_sw.get("decision_player") == "US"
        and sh_sw.get("decision_type") == "SELECT_CARD"
        and int(sh_sw.get("resolving_card_id") or 0) == 85
    ):
        sw_cid: int | None = None
        for sw_i, sw_ln in enumerate(lines):
            if "event:" in re.sub(r"\s+", "", sw_ln.lower()):
                after_ev = re.sub(r"^.*?event\s*:\s*", "", sw_ln, flags=re.IGNORECASE).strip()
                cands_sw = [after_ev] + ([f"{after_ev} {lines[sw_i + 1]}".strip()] if sw_i + 1 < len(lines) else [])
                for ct_sw in cands_sw:
                    m_sw = _match_card_id(ct_sw, excluded_ids={85}, min_score=0.72)
                    if m_sw is not None and int(m_sw) != 85:
                        sw_cid = int(m_sw)
                        break
                if sw_cid is not None:
                    break
        if sw_cid is not None:
            _commit_legal(
                engine_url,
                lambda a, tc=sw_cid: a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                f"US StarWars DiscardEvent #{sw_cid}",
            )

    # 4. Extract target countries from modal / Game Log
    # When US played an opponent-event card for Influence (`OPS_FIRST` / `EVENT_FIRST`, e.g. Warsaw Pact Formed*),
    # isolate ONLY US's `Place Influence` section so USSR's `Event:` placements don't hijack US's Ops!
    country_ops: list[int] = []
    explicit_targets: list[int] = []
    if modal_country_id is not None:
        country_ops.append(int(modal_country_id))
    else:
        ops_lines = lines
        if mode == "influence":
            filtered_ops: list[str] = []
            in_event_section = False
            saw_place_hdr = any("placeinfluence" in re.sub(r"[^a-z]", "", ln.lower()) for ln in lines)
            in_place_section = not saw_place_hdr
            for ln in lines:
                ln_flat = re.sub(r"[^a-z:]", "", ln.lower())
                if "placeinfluence" in ln_flat:
                    in_place_section = True
                    in_event_section = False
                    continue
                if ln_flat.startswith("event:") or "event:" in ln_flat:
                    in_event_section = True
                    continue
                if in_place_section and not in_event_section:
                    filtered_ops.append(ln)
            if filtered_ops:
                ops_lines = filtered_ops
        for ln in ops_lines:
            m_tgt = re.search(r"target\s*:\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)", ln, re.IGNORECASE)
            if m_tgt:
                c_t = match_country_name(m_tgt.group(1))
                if c_t is not None:
                    explicit_targets.append(c_t)
            side_pat = (
                r"\bus\s*\+\s*(\d+)\s*in\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*\[|$)"
                if mode == "influence"
                else r"\b(?:us|ussr)\s*([+\-])\s*(\d+)\s*in\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*\[|$)"
            )
            m = re.search(side_pat, ln, re.IGNORECASE)
            if m:
                cnt = int(m.group(1)) if mode == "influence" else int(m.group(2))
                c_m = match_country_name(m.group(2) if mode == "influence" else m.group(3))
                if c_m is not None:
                    country_ops.extend([c_m] * cnt)
            else:
                m2 = re.search(r"(?:coup|realignment|war|invades?|target:?)\s*(?:in\s*)?([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)", ln, re.IGNORECASE)
                if m2:
                    c_m2 = match_country_name(m2.group(1))
                    if c_m2 is not None:
                        country_ops.append(c_m2)
        if mode in ("coup", "realign") and explicit_targets:
            country_ops = explicit_targets

    # Parse Game Log multi-roll Realignment pairs (normalizing full-width Chinese parentheses '（'/'）')
    # e.g. ['Target:Brazil', 'USSRrolls6(+1)=7', 'USrolls5（+1)=6', 'Target:Brazil', 'USSRrolls1（+1)=2', 'USrolls2（+1)=3']
    gl_realign_pairs: list[tuple[int, int]] = []
    if mode == "realign" and modal_die is None:
        norm_gl_lines = [ln.replace("（", "(").replace("）", ")") for ln in lines]
        cur_us_r: int | None = None
        cur_sr_r: int | None = None
        for r_ln in norm_gl_lines:
            r_low = re.sub(r"\s+", "", r_ln.lower())
            m_sr = re.search(r"ussrrolls?([1-6])", r_low)
            m_us = re.search(r"(?<!s)usrolls?([1-6])", r_low)
            if m_sr:
                cur_sr_r = int(m_sr.group(1))
            if m_us:
                cur_us_r = int(m_us.group(1))
            if cur_us_r is not None and cur_sr_r is not None:
                gl_realign_pairs.append((cur_us_r, cur_sr_r))
                cur_us_r = None
                cur_sr_r = None

    for c_idx, c_target in enumerate(country_ops):
        summary = _req(f"{engine_url}/summary")
        if summary.get("decision_player") != "US" or summary.get("decision_type") != "POINT_NODE":
            break
        _commit_legal(engine_url, lambda a, tc=c_target: a.get("target_country_id") == tc, f"US Country #{c_target}")
        if mode == "realign" and modal_die is None and c_idx < len(gl_realign_pairs):
            sh_r = _req(f"{engine_url}/summary")
            di_r = sh_r.get("waiting_for_die")
            if di_r and di_r.get("actor") == "US":
                us_d, sr_d = gl_realign_pairs[c_idx]
                rec_r = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(us_d), "opp_die": int(sr_d)})["record"]
                print(
                    f"[vs_ai_ussr] Synced US Game Log Realignment roll #{c_idx+1} -> {rec_r['action_name']} (VP={rec_r['vp']}, DEFCON={rec_r['defcon']})",
                    flush=True,
                )

    # 5. Branch / DEFCON choices BEFORE die roll! (e.g. Olympic Games `Participate` unlocks `OLYMPIC_GAMES` die roll!)
    summary = _req(f"{engine_url}/summary")
    if summary.get("decision_player") == "US" and summary.get("decision_type") == "CHOOSE_BRANCH":
        if "boycott" in low:
            _commit_legal(engine_url, lambda a: "boycott" in str(a.get("semantic_button", "")), "US Branch(Boycott)")
        elif "participate" in low or modal_die is not None:
            _commit_legal(engine_url, lambda a: "participate" in str(a.get("semantic_button", "")), "US Branch(Participate)")
        else:
            # Match-18 T6 Headline regression (#46 How I Learned to Stop Worrying): SetDEFCON 1..5 is a
            # CHOOSE_BRANCH action — NEVER pick legal[0] (`SetDEFCON 1`) as a blind BranchFallback!
            gl_defcon_br = re.findall(r"defcon(?:set|improves|degrades)?to([2-5])", flat)
            target_d_br = (
                int(gl_defcon_br[-1])
                if gl_defcon_br
                else (int(live_defcon) if live_defcon is not None and 2 <= int(live_defcon) <= 5 else None)
            )
            hit_br = None
            if target_d_br is not None:
                hit_br = _commit_legal(
                    engine_url,
                    lambda a, d=int(target_d_br): a.get("semantic_button") == f"defcon_{d}"
                    or f"setdefcon {d}" in str(a.get("action_name", "")).lower(),
                    f"US Branch DEFCON={target_d_br}",
                )
            if hit_br is None:
                _commit_legal(
                    engine_url,
                    lambda a: a.get("semantic_button") != "defcon_1" and "setdefcon 1" not in str(a.get("action_name", "")).lower(),
                    "US Safe BranchFallback",
                ) or _commit_legal(engine_url, lambda a: True, "US BranchFallback")

    summary = _req(f"{engine_url}/summary")
    if summary.get("decision_player") == "US" and summary.get("decision_type") == "CHOOSE_DEFCON":
        gl_defcon = re.findall(r"defcon(?:set|improves|degrades)?to([2-5])", flat)
        target_d = int(gl_defcon[-1]) if gl_defcon else (int(live_defcon) if live_defcon is not None and 2 <= int(live_defcon) <= 5 else None)
        if target_d is not None:
            _commit_legal(
                engine_url,
                lambda a, d=int(target_d): a.get("semantic_button") == f"defcon_{d}",
                f"US DEFCON={target_d}",
            )

    # 6. Commit die roll if waiting (including 2-dice Olympic Games / Summit or USSR War events
    # triggered by US AI on an observed result modal where waiting_for_die.actor == "USSR"!)
    summary = _req(f"{engine_url}/summary")
    die_info = summary.get("waiting_for_die")
    if die_info and (
        die_info.get("actor") == "US"
        or (
            modal_die is not None
            and str(die_info.get("roll_type", "")).upper() in ("OLYMPIC_GAMES", "SUMMIT", "WAR_EVENT")
        )
    ):
        d1 = modal_die
        d2 = modal_opp_die or 0
        if die_info.get("actor") == "USSR" and die_info.get("needs_two_dice") and modal_die is not None and modal_opp_die:
            # Modal was inspected with roller_side="US" -> (US_die, USSR_die); swap so roller_die is USSR's die!
            d1, d2 = int(modal_opp_die), int(modal_die)
        if d1 is None:
            if str(die_info.get("roll_type", "")).upper() == "TRAP_ESCAPE":
                d1 = _parse_trap_escape_outcome(lines, None)
            if d1 is None:
                m_d = re.search(r"(?:success|fail|roll|die)\s*[:\s]*([1-6])", low)
                d1 = int(m_d.group(1)) if m_d else 3
        if die_info.get("needs_two_dice") and not d2:
            d2 = 3
        rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(d1), "opp_die": int(d2)})["record"]
        print(f"[vs_ai_ussr] Synced US die roll -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})", flush=True)

    # 7. Sync exact post-move `[us][ussr]` pairs from Game Log if present
    exact_c = _extract_gamelog_exact_countries(lines)
    if exact_c:
        try:
            _req(f"{engine_url}/sync_board_countries", {"countries": {str(k): [u, r] for k, (u, r) in exact_c.items()}})
        except Exception:
            pass

    # 8. Preserve remaining interactive substeps on live modals instead of blindly draining them:
    #    - Multi-roll Realignment (`realign_result`): stay in `US POINT_NODE` so Rolls #2/#3/#4 sync cleanly
    #      instead of immediately calling `CONFIRM_DONE / PASS` after Roll #1!
    #    - Opponent-associated War card (`war_result`, e.g. Korean War #11 / Arab-Israeli War #13): stay in
    #      `US SELECT_OP_MODE` so US's real Ops (from subsequent modal or Game Log) sync instead of dumping Canada x2!
    summary_end = _req(f"{engine_url}/summary")
    if (
        modal_mode == "realign"
        and summary_end.get("decision_player") == "US"
        and summary_end.get("decision_type") == "POINT_NODE"
    ):
        return True
    if (
        modal_mode == "event"
        and summary_end.get("decision_player") == "US"
        and summary_end.get("decision_type") == "SELECT_OP_MODE"
    ):
        return True

    _finish_current_us_card_substeps(engine_url)
    if modal_card_id is None:
        gl_vp = _extract_gamelog_exact_vp(lines)
        if gl_vp is not None:
            summary_vp = _req(f"{engine_url}/summary")
            if (
                not summary_vp.get("is_terminal")
                and summary_vp.get("waiting_for_die") is None
                and int(summary_vp.get("vp", 0)) != gl_vp
            ):
                try:
                    res_vp = _req(f"{engine_url}/sync_scalars", {"vp": gl_vp})
                    if res_vp.get("changed"):
                        print(f"[vs_ai_ussr] Game Log exact VP sync -> {res_vp['changed']}", flush=True)
                except Exception:
                    pass
    return True


def _resolve_south_african_unrest_dialog(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    prop: dict[str, Any],
) -> str:
    """Handle Playdek's 2-button `SOUTH AFRICAN UNREST / Choose Effect` modal on Stage 0 (`rcid=53, stage=0`).

    In `ts_engine`, Stage 0 ALWAYS has only 1 legal action (`PointNode #63 South Africa`), while Stage 1
    chooses between `#63 South Africa` ('Gain 2 Influence in South Africa') and `#59 Angola / #62 Botswana`
    ('Add Influence Adjacent to South Africa' = +1 SA + 2 adjacent).

    Returns:
      - `'wait'` if Playdek hasn't opened the Choose Effect modal yet (e.g. preceding US Headline animating)
      - `'clicked_plus2'` if we clicked 'Gain 2 Influence in South Africa' and committed both Stage 0 & Stage 1
      - `'clicked_adjacent'` if we clicked 'Add Influence Adjacent to South Africa' and committed Stage 0 only
    """
    sa_items = ocr_roi(perceptor, frame, [0.22, 0.16, 0.78, 0.68])
    sa_flat = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in sa_items))
    sa_dialog_open = ("southafricanunrest" in sa_flat or "chooseeffect" in sa_flat) and (
        "options" in sa_flat or "adjacent" in sa_flat or "gain" in sa_flat
    )
    if not sa_dialog_open:
        return "wait"
    sa_btns = [
        (t, cxy)
        for t, _, cxy in sa_items
        if float(cxy[0]) >= 0.50 and 0.34 <= float(cxy[1]) <= 0.62 and "options" not in t.lower()
    ]
    if not sa_btns:
        return "wait"
    sa_btns.sort(key=lambda it: float(it[1][1]))
    # Commit mandatory Stage 0 (#63 South Africa) in shadow first, then query Stage 1 to see which Playdek option
    # AlphaStruggle actually wants (+2 South Africa vs +1 South Africa + 2 Adjacent)!
    _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
    prop_s1 = _req(f"{engine_url}/propose_action")["proposal"]
    want_sa_2 = int(prop_s1.get("target_country_id") or 0) == 63
    pick_sa = (
        next((b for b in sa_btns if "gain2" in re.sub(r"[^a-z0-9]", "", b[0].lower())), sa_btns[0])
        if want_sa_2
        else next((b for b in sa_btns if "adjacent" in b[0].lower()), sa_btns[-1])
    )
    print(
        f"[vs_ai_ussr] South African Unrest (#53) Choose Effect (stage1_target=#{prop_s1.get('target_country_id')}) -> '{pick_sa[0]}' {pick_sa[1]}",
        flush=True,
    )
    _req(
        f"{hud_url}/api/click_norm",
        {"nx": float(pick_sa[1][0]), "ny": float(pick_sa[1][1]), "label": f"SA Unrest {pick_sa[0]}"},
    )
    if want_sa_2:
        _req(f"{engine_url}/commit_action", {"flat_action_id": prop_s1["flat_action_id"]})
        return "clicked_plus2"
    return "clicked_adjacent"


def _sync_missile_envy_headline_before_give(
    engine_url: str,
    shadow: dict[str, Any],
    pending_ussr_hl_cid: int | None,
    pending_ussr_hl_turn: int,
) -> tuple[bool, dict[str, Any]]:
    """When Playdek prompts USSR 'Select Card to Give' during HEADLINE before US's Revealed
    Headline has been committed to shadow, US's Headline card is guaranteed to be #49 Missile Envy*.
    Commit US=#49 + USSR's pending Headline card FIRST so shadow NEVER mis-syncs the given card
    (e.g. #56 Muslim Revolution) as US's Headline card!
    """
    if (
        shadow.get("phase") != "HEADLINE"
        or shadow.get("decision_player") != "US"
        or shadow.get("decision_type") != "SELECT_CARD"
        or int(shadow.get("resolving_card_id") or 0) != 0
    ):
        return False, shadow
    cur_t = int(shadow.get("turn", 0))
    use_ussr_hl = pending_ussr_hl_cid if (pending_ussr_hl_cid is not None and pending_ussr_hl_turn == cur_t) else None
    if use_ussr_hl is None:
        for rec_h in reversed(shadow.get("history", [])[-4:]):
            if int(rec_h.get("turn", 0)) == cur_t and rec_h.get("side") == "USSR":
                m_uh = re.search(r"SelectCard #(\d+)", str(rec_h.get("action_name", "")))
                if m_uh:
                    use_ussr_hl = int(m_uh.group(1))
                    break
    if use_ussr_hl is None:
        return False, shadow

    _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": 49, "force_from_opp": True})
    rec_us = _commit_legal(
        engine_url,
        lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") == 49,
        "US Revealed Headline #49 (Missile Envy)",
    )
    sh_mid = _req(f"{engine_url}/summary")
    rec_su = None
    if (
        sh_mid.get("phase") == "HEADLINE"
        and sh_mid.get("decision_player") == "USSR"
        and sh_mid.get("decision_type") == "SELECT_CARD"
        and int(sh_mid.get("resolving_card_id") or 0) == 0
    ):
        _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": int(use_ussr_hl)})
        rec_su = _commit_legal(
            engine_url,
            lambda a, tc=int(use_ussr_hl): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
            f"USSR Revealed Headline #{use_ussr_hl}",
        )
    sh_after = _req(f"{engine_url}/summary")
    if rec_us is not None or rec_su is not None:
        print(
            f"[vs_ai_ussr] Synced T{cur_t} Revealed Headlines via Missile Envy prompt: US=#49 vs USSR=#{use_ussr_hl} "
            f"-> next=({sh_after.get('decision_player')} {sh_after.get('decision_type')} rcid={sh_after.get('resolving_card_id')})",
            flush=True,
        )
        return True, sh_after
    return False, sh_after


def _should_reimport_before_ar_pass(
    shadow: dict[str, Any],
    top_flat: str,
    done_items: list[tuple[str, float, list[float]]],
    already_reimported_key: tuple[int, int] | None,
    has_playable_hand_card: bool = False,
) -> bool:
    """Decide whether to re-import live USSR hand before clicking/committing an AR PASS (`confirm_done`).

    Shadow may propose `PASS` during `ACTION_ROUND / SELECT_CARD` either:
    1. Genuinely, because USSR has 0 playable cards left (e.g. UN Intervention + Five Year Plan
       emptied the hand while The China Card is face-down), in which case Playdek displays the
       bottom-right `Pass` button (`x >= 0.84`); OR
    2. Spurious drift, because shadow lost track of a live playable card still in USSR's hand tray.

    Never loop indefinitely:
    - Re-import at most ONCE per `(turn, ar)` (`already_reimported_key == (turn, ar)` -> False).
    - If Playdek already shows a `Pass` button AND no playable card is visible in USSR's hand tray,
      return False immediately so Block 8D clicks `Pass` instead of timing out!
    """
    if (
        shadow.get("phase") != "ACTION_ROUND"
        or shadow.get("decision_type") != "SELECT_CARD"
        or "playyouraction" not in top_flat
    ):
        return False
    cur_key = (int(shadow.get("turn", 0)), int(shadow.get("ar", 0)))
    if already_reimported_key == cur_key:
        return False
    has_pass_btn = any(
        float(cxy[0]) >= 0.84 and "pass" in re.sub(r"[^a-z]", "", t.lower())
        for t, _, cxy in done_items
    )
    if has_pass_btn and not has_playable_hand_card:
        return False
    return True


def run_ussr_vs_steam_ai(
    hud_url: str,
    engine_url: str,
    max_steps: int = 1000,
    profile_path: str | None = None,
) -> bool:
    """Drive AlphaStruggle as **USSR** against Steam Playdek's built-in **US** AI."""
    perceptor = ScreenPerceptor()
    countries = _load_countries_profile(hud_url, profile_path)
    _req(f"{hud_url}/api/dry_run", {"dry_run": False})

    shadow = _req(f"{engine_url}/summary")
    print(
        f"[vs_ai_ussr] Connected to HUD={hud_url} Engine={engine_url} — playing USSR ({shadow['model_label']}) vs Steam AI (US)!",
        flush=True,
    )

    steps = 0
    waits = 0
    ussr_setup_synced = False
    last_aligned_turn_ar: tuple[int, int] | None = None
    last_modal_sig: tuple[Any, ...] | None = None
    effect_icon_cache: dict[str, int | None] = {}
    last_effect_sigs: set[str] = set()
    pending_ussr_hl_cid: int | None = None
    pending_ussr_hl_turn: int = 0
    last_eot_gamelog_key: tuple[int, int] | None = None
    last_pass_reimport_key: tuple[int, int] | None = None
    cambridge5_allowed_cids: set[int] = set()

    while steps < max_steps:
        frame = _capture_raw(hud_url)
        if frame is None:
            waits += 1
            if waits >= 12:
                raise _ClientCrashedError("Twilight Struggle client process exited/crashed (window no longer open)")
            time.sleep(0.75)
            continue

        shadow = _req(f"{engine_url}/summary")

        # 0. Check full-screen Game Over / Menu exit (including Turn 10 Final Scoring modal!)
        if steps == 0 or waits >= 3 or shadow.get("is_terminal") or int(shadow.get("turn", 0)) >= 10:
            full_items = ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])
            full_lines = [t for t, _, _ in full_items]
            scr = classify_playdek_screen(full_lines)
            if scr == "network_lost":
                print(
                    "[vs_ai_ussr] Playdek 'Network Connection Lost' modal detected -> clicking OK (0.500, 0.610) & auto-reconnecting Online game!",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.610, "label": "Dismiss Network Connection Lost OK"})
                time.sleep(1.5)
                try:
                    import subprocess
                    from alpha_struggle.steam_bridge.playdek_menu import accept_online_invite
                    from alpha_struggle.steam_bridge.window_io import find_twilight_window

                    reconnected = accept_online_invite(hud_url, perceptor, wait_timeout_s=90.0)
                    if not reconnected:
                        # Match 32 T8 AR5 regression: Playdek Unity often freezes on a blank parchment background
                        # after clicking OK on 'Network Connection Lost'. Relaunch Twilight Struggle cleanly and
                        # re-enter the active Online match instead of spinning on a blank screen!
                        print(
                            "[vs_ai_ussr] Playdek stuck on blank screen after Network Connection Lost -> relaunching Twilight Struggle client!",
                            flush=True,
                        )
                        if sys.platform == "win32":
                            subprocess.run(["taskkill", "/F", "/IM", "TwilightStruggle.exe"], capture_output=True)
                            time.sleep(2.0)
                            subprocess.Popen(["explorer.exe", "steam://rungameid/406290"])
                        else:
                            subprocess.run(["pkill", "-f", "TwilightStruggle"], capture_output=True)
                            time.sleep(2.0)
                            subprocess.Popen(["open", "steam://rungameid/406290"])
                        for _rw in range(45):
                            time.sleep(1.0)
                            if find_twilight_window() is not None:
                                time.sleep(8.0)
                                break
                        reconnected = accept_online_invite(hud_url, perceptor, wait_timeout_s=90.0)
                    if reconnected:
                        time.sleep(1.0)
                        import_live_steam_state(
                            hud_url, engine_url, allow_turn_regression=False, full_scan=False, my_side="USSR"
                        )
                except Exception as exc_net:
                    print(f"[vs_ai_ussr] Online reconnect after Network Connection Lost note: {exc_net}", flush=True)
                waits = 0
                continue
            if scr in ("game_over", "offline_game_list", "main_menu"):
                hud_end = read_top_hud(perceptor, frame)
                print(
                    f"[vs_ai_ussr] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                    f"VP={hud_end.get('vp')} | DEFCON={hud_end.get('defcon')} | screen={scr} | lines={full_lines[:10]}",
                    flush=True,
                )
                return True

        # Phantom terminal recovery if shadow ended while Steam is still active in-game.
        # First let Playdek commit/animate a genuine winning move (e.g. Cultural Revolution #58 -> -20 VP,
        # which still asks 'Commit Your Decision' and takes ~1.5s before 'GAME RESULTS:' pops up!).
        if shadow.get("is_terminal"):
            term_top_items = ocr_roi(perceptor, frame, [0.22, 0.06, 0.78, 0.14])
            term_top_flat = re.sub(r"[^a-z0-9]", "", " ".join(t.lower() for t, _, _ in term_top_items))
            if any(k in term_top_flat for k in ("commityourdecision", "commitdecision", "cammit", "docicion", "decieicn")):
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai_ussr] Terminal 'Commit Your Decision' -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Commit Terminal Decision"})
                time.sleep(1.0)
                continue
            cont_term = _find_continue_banner_xy(perceptor, frame)
            if cont_term is not None:
                print(f"[vs_ai_ussr] Terminal Banner Continue -> clicking {cont_term}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": cont_term[0], "ny": cont_term[1], "label": "Terminal Banner Continue"})
                time.sleep(0.85)
                continue
            if has_center_card_preview(frame):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Clear Preview Before Terminal Check"})
                time.sleep(0.55)
                continue
            if waits < 5:
                print(
                    f"[vs_ai_ussr] Shadow terminal ({shadow.get('ending_reason')}, VP={shadow.get('vp')}) — waiting for Steam Game Over modal ({waits + 1}/5)...",
                    flush=True,
                )
                waits += 1
                time.sleep(0.75)
                continue
            print(
                f"[vs_ai_ussr] Shadow hit phantom terminal ({shadow.get('ending_reason')}, VP={shadow.get('vp')}) "
                f"while Steam is still in_game -> re-importing live Steam board (my_side=USSR)!",
                flush=True,
            )
            import_live_steam_state(hud_url, engine_url, allow_turn_regression=True, full_scan=False, my_side="USSR")
            waits = 0
            time.sleep(0.5)
            continue

        # 1. Dismiss Continue banner if visible (non-blocking round transition)
        cont_xy = _find_continue_banner_xy(perceptor, frame)
        if cont_xy is not None:
            w_cont = shadow.get("waiting_for_die")
            if w_cont and str(w_cont.get("roll_type", "")).upper() == "TRAP_ESCAPE" and str(w_cont.get("actor", "")).upper() == "USSR":
                trap_lines = [t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.18, 0.24, 0.88, 0.66])]
                trap_pip_raw = count_playdek_die_pips(frame)
                if trap_pip_raw is None:
                    trap_pip_raw = count_playdek_die_pips(frame, roi=(0.18, 0.24, 0.88, 0.66))
                trap_pip = _parse_trap_escape_outcome(trap_lines, trap_pip_raw)
                if trap_pip is not None:
                    rec_tr = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(trap_pip), "opp_die": 0})["record"]
                    print(
                        f"[vs_ai_ussr] USSR Trap Escape Banner die={trap_pip} (pip={trap_pip_raw}, lines={trap_lines[:8]}) -> "
                        f"{rec_tr['action_name']} (VP={rec_tr['vp']}, DEFCON={rec_tr['defcon']})",
                        flush=True,
                    )
            # Match-2 T2 AR6 regression: when US finishes its final AR6/AR7 card, Playdek shows 'End of Turn'
            # Banner Continue BEFORE collapsing Turn T's bottom Game Log into 'TURN T Click to Expand'.
            # Read US's final AR Game Log ONCE while Turn T's tabs are still expanded!
            if (
                shadow.get("phase") == "ACTION_ROUND"
                and int(shadow.get("ar", 0)) >= 6
                and shadow.get("decision_player") == "US"
                and shadow.get("decision_type") in ("SELECT_CARD", "SELECT_OP_MODE", "POINT_NODE")
            ):
                eot_b_key = (int(shadow["turn"]), int(shadow.get("ar", 0)))
                if last_eot_gamelog_key != eot_b_key:
                    top_b_flat = re.sub(
                        r"[^a-z0-9]", "", " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.06, 0.78, 0.14]))
                    )
                    if "endofturn" in top_b_flat:
                        last_eot_gamelog_key = eot_b_key
                        # Match 21 T1-T4 AR6/AR7 regression: retries=1 never scrolled the bottom Game Log bar
                        # right, so Turn T's US AR6/AR7 tab (always off-screen right) was skipped every turn!
                        gl_eot_b = _read_latest_us_gamelog(hud_url, perceptor, frame, eot_b_key[0], eot_b_key[1], retries=3)
                        if gl_eot_b:
                            _sync_us_from_gamelog_lines(
                                engine_url, gl_eot_b, shadow, live_defcon=detect_defcon_from_top_bar(frame), allow_card_fallback=False
                            )
            print(f"[vs_ai_ussr] Banner Continue -> clicking {cont_xy}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": cont_xy[0], "ny": cont_xy[1], "label": "Banner Continue"})
            time.sleep(0.45)
            waits = 0
            continue

        # 2. Read Top HUD + prompt banner
        hud = read_top_hud(perceptor, frame)
        top_items = ocr_roi(perceptor, frame, [0.22, 0.06, 0.78, 0.14])
        top_txt = " ".join(t.lower() for t, _, _ in top_items)
        top_flat = re.sub(r"[^a-z0-9]", "", top_txt)

        # Sync live VP/DEFCON scalars safely when idle (USSR side!)
        _sync_live_hud_scalars(engine_url, hud, shadow, my_side="USSR")

        # 3. Handle End-of-Turn / TURN_CLEANUP automatically (including `waiting_for_die.roll_type == TURN_CLEANUP` / `actor == NONE`!)
        #    Guard the `hud["turn"]` trigger strictly to exact `shadow["turn"] + 1` on AR>=6 Headline so a single
        #    Turn-box OCR glitch (e.g. `03` misread as `6` on T3 AR6!) can NEVER fast-forward shadow through Turn 4+!
        w_die = shadow.get("waiting_for_die") or {}
        if (
            shadow.get("phase") == "TURN_CLEANUP"
            or str(w_die.get("roll_type", "")).upper() == "TURN_CLEANUP"
            or (bool(w_die) and str(w_die.get("actor", "")).upper() == "NONE")
            or (
                int(shadow.get("ar", 0)) >= 6
                and shadow.get("phase") == "ACTION_ROUND"
                and (
                    (
                        hud.get("turn") is not None
                        and int(hud["turn"]) == int(shadow["turn"]) + 1
                        and (bool(hud.get("is_headline")) or "headline" in top_flat)
                    )
                    or "selectacardtoheadline" in top_flat
                )
            )
        ):
            # If Steam jumped straight from US's final AR6/AR7 to Turn T+1 Headline before we synced US's last card
            # (e.g. Bear Trap* #44 on T4 AR7), try reading US's final AR Game Log ONCE so shadow records the real
            # played card instead of hallucinating a fallback card from US's hand!
            eot_key = (int(shadow["turn"]), int(shadow.get("ar", 0)))
            if (
                shadow.get("phase") == "ACTION_ROUND"
                and shadow.get("decision_player") == "US"
                and shadow.get("decision_type") in ("SELECT_CARD", "SELECT_OP_MODE", "POINT_NODE")
                and last_eot_gamelog_key != eot_key
            ):
                last_eot_gamelog_key = eot_key
                gl_eot = _read_latest_us_gamelog(hud_url, perceptor, frame, eot_key[0], eot_key[1], retries=1)
                if gl_eot:
                    if _sync_us_from_gamelog_lines(
                        engine_url, gl_eot, shadow, live_defcon=detect_defcon_from_top_bar(frame), allow_card_fallback=False
                    ):
                        waits = 0
                        time.sleep(0.35)
                        continue
            if shadow.get("waiting_for_die"):
                d_inf = shadow["waiting_for_die"]
                _req(
                    f"{engine_url}/commit_die_roll",
                    {"roller_die": 3, "opp_die": 3 if d_inf.get("needs_two_dice") else 0},
                )
                sh_new = _req(f"{engine_url}/summary")
                print(
                    f"[vs_ai_ussr] Auto-advanced end-of-turn die -> Turn {sh_new['turn']} ({sh_new['phase']}, VP={sh_new['vp']}, DEFCON={sh_new['defcon']})",
                    flush=True,
                )
                waits = 0
                continue
            legal = _req(f"{engine_url}/legal_actions")["actions"]
            if legal:
                pick_e = next((a for a in legal if a.get("ui_intent") == "confirm_done"), None)
                if pick_e is None:
                    pick_e = next((a for a in legal if a.get("semantic_button") == "play_mode_ops_influence"), None)
                if pick_e is None:
                    pick_e = next(
                        (
                            a
                            for a in legal
                            if a.get("ui_intent") == "select_card"
                            and a.get("target_card_id") not in SCORING_CARD_IDS
                            and a.get("target_card_id") != 6
                        ),
                        None,
                    )
                if pick_e is None:
                    pick_e = legal[0]
                rec = _req(f"{engine_url}/commit_action", {"flat_action_id": pick_e["flat_action_id"]})["record"]
                sh_new = _req(f"{engine_url}/summary")
                print(
                    f"[vs_ai_ussr] Auto-advanced end-of-turn cleanup ({rec['action_name']}) -> Turn {sh_new['turn']} "
                    f"({sh_new['phase']}, VP={sh_new['vp']}, DEFCON={sh_new['defcon']})",
                    flush=True,
                )
                waits = 0
                continue

        # 4. Handle Commit Your Decision button whenever Playdek prompts Commit.
        #    Playdek ONLY displays 'Commit Your Decision' once 0 mandatory points remain for the current
        #    card/stage — including between back-to-back USSR map events (e.g. Headline COMECON -> Suez Crisis,
        #    De-Stalinization Stage 0 -> Stage 1, or Setup -> US Setup)! Always click Commit so Steam advances!
        if any(k in top_flat for k in ("commityourdecision", "commitdecision", "cammit", "docicion", "decieicn")):
            mx, my = find_modal_confirm_xy(frame)
            print(f"[vs_ai_ussr] 'Commit Your Decision' -> clicking ({mx:.3f}, {my:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Commit Decision"})
            if shadow.get("decision_player") == "USSR" and not shadow.get("is_terminal") and shadow.get("waiting_for_die") is None:
                leg_c = _req(f"{engine_url}/legal_actions").get("actions") or []
                if len(leg_c) == 1 and leg_c[0].get("ui_intent") == "confirm_done":
                    rec_c = _req(f"{engine_url}/commit_action", {"flat_action_id": leg_c[0]["flat_action_id"]})["record"]
                    print(
                        f"[vs_ai_ussr] Auto-committed forced sole CONFIRM_DONE / PASS (rcid={shadow.get('resolving_card_id')}): "
                        f"{rec_c['action_name']} (VP={rec_c['vp']}, DEFCON={rec_c['defcon']})",
                        flush=True,
                    )
            time.sleep(0.8)
            waits = 0
            continue

        # 4B. Missile Envy (#49) 'Select Card to Give':
        #     First, if shadow is still waiting to sync US's Revealed Headline card, commit US=#49 + USSR's
        #     pending Headline BEFORE touching Steam so Block 7B never mis-syncs the given card as US's Headline!
        #     If USSR has tied highest-Op cards, shadow enters `USSR SELECT_CARD rcid=49` and Block 8A lets
        #     AlphaStruggle choose the optimal card. ONLY auto-click without shadow if USSR has a STRICTLY
        #     unique highest-Op card (forced TS rule, zero choice). NEVER blindly pick `clean_me[0]` among tied cards!
        if ("selectcardtogive" in top_flat or "cardtogive" in top_flat) and not (
            shadow.get("decision_player") == "USSR"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id") or 0) == 49
        ):
            # Sync live top-bar DEFCON BEFORE triggering #49 in shadow so AlphaStruggle sees DEFCON=2 kills!
            d_me_u = detect_defcon_from_top_bar(frame)
            if d_me_u is None and hud.get("defcon") is not None:
                d_me_u = int(hud["defcon"])
            if d_me_u is not None and 2 <= int(d_me_u) <= 5 and int(d_me_u) != int(shadow.get("defcon", 5)):
                try:
                    _req(f"{engine_url}/sync_scalars", {"defcon": int(d_me_u)})
                except Exception:
                    pass
            me_synced, shadow = _sync_missile_envy_headline_before_give(
                engine_url, shadow, pending_ussr_hl_cid, pending_ussr_hl_turn
            )
            if me_synced:
                pending_ussr_hl_cid = None
                if (
                    shadow.get("decision_player") == "USSR"
                    and shadow.get("decision_type") == "SELECT_CARD"
                    and int(shadow.get("resolving_card_id") or 0) == 49
                ):
                    waits = 0
                    continue
            # If still not on USSR SELECT_CARD rcid=49 and USSR has >= 2 tied highest-Op cards,
            # force-import live state as US AR and play #49 EVENT so AlphaStruggle chooses!
            raw_me_pre = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
            clean_me_pre = [
                c
                for c in _dedup_cards(raw_me_pre)
                if int(c["card_id"]) != 6 and int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) > 0
            ]
            max_ops_pre = max((int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) for c in clean_me_pre), default=0)
            tied_me_pre = [
                c for c in clean_me_pre if int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) == max_ops_pre
            ]
            if len(tied_me_pre) >= 2:
                try:
                    import_live_steam_state(
                        hud_url,
                        engine_url,
                        override_player="US",
                        override_phase="ACTION_ROUND",
                        override_ar=max(1, int(shadow.get("ar", 1))),
                        full_scan=False,
                        my_side="USSR",
                    )
                    _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": 49, "force_from_opp": False})
                    _commit_legal(engine_url, lambda a: a.get("target_card_id") == 49, "US #49 Missile Envy Align")
                    _commit_legal(engine_url, lambda a: "EVENT" in str(a.get("action_name", "")).upper(), "US #49 EVENT Align")
                    shadow = _req(f"{engine_url}/summary")
                    if (
                        shadow.get("decision_player") == "USSR"
                        and shadow.get("decision_type") == "SELECT_CARD"
                        and int(shadow.get("resolving_card_id") or 0) == 49
                    ):
                        waits = 0
                        continue
                except Exception as exc_me_u:
                    print(f"[vs_ai_ussr] Missile Envy forced model-align recovery failed ({exc_me_u})", flush=True)
        if (
            ("selectcardtogive" in top_flat or "cardtogive" in top_flat)
            and not (
                shadow.get("decision_player") == "USSR"
                and shadow.get("decision_type") == "SELECT_CARD"
                and int(shadow.get("resolving_card_id") or 0) == 49
            )
        ):
            raw_me = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
            clean_me = [
                c
                for c in _dedup_cards(raw_me)
                if int(c["card_id"]) != 6 and int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) > 0
            ]
            if clean_me:
                max_ops_me = max(int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) for c in clean_me)
                tied_me = [
                    c for c in clean_me if int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) == max_ops_me
                ]
                if len(tied_me) >= 2:
                    waits += 1
                    print(
                        f"[vs_ai_ussr] Refusing blind Missile Envy pick among {len(tied_me)} tied {max_ops_me}-Op cards "
                        f"({[c['name'] for c in tied_me]}, waits={waits}) — must be chosen by AlphaStruggle!",
                        flush=True,
                    )
                    if waits >= 4:
                        print("[vs_ai_ussr] Pausing cleanly rather than blindly picking a tied Missile Envy card.", flush=True)
                        return False
                    time.sleep(0.55)
                    continue
                pick_me = tied_me[0]
                cx, cy = float(pick_me["click_norm"][0]), min(float(pick_me["click_norm"][1]), 0.888)
                print(
                    f"[vs_ai_ussr] Missile Envy 'Select Card to Give' (unique forced {max_ops_me}-Op card) -> clicking #{pick_me['card_id']} ({pick_me['name']}) ({cx:.3f},{cy:.3f})",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Missile Envy Give #{pick_me['card_id']}"})
                time.sleep(0.55)
                f_me = _capture_raw(hud_url)
                if f_me is not None:
                    me_right = ocr_roi(perceptor, f_me, [0.72, 0.25, 0.99, 0.65])
                    me_btn = next(
                        (
                            (t, cxy)
                            for t, _, cxy in me_right
                            if any(k in t.lower() for k in ("give", "select", "confirm", "exchange", "trade"))
                        ),
                        None,
                    )
                    if me_btn is not None:
                        print(f"[vs_ai_ussr] Confirming Missile Envy Give -> '{me_btn[0]}' {me_btn[1]}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": float(me_btn[1][0]), "ny": float(me_btn[1][1]), "label": f"Confirm {me_btn[0]}"})
                    elif has_modal_confirm_circle(f_me):
                        mx, my = find_modal_confirm_xy(f_me)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Missile Envy Give"})
                time.sleep(0.85)
                waits = 0
                continue

        # 5. Setup US AI Sync: USSR finished Setup -> shadow waits for US Setup (7 WE + 2 Extra)
        if shadow.get("phase") == "SETUP" and shadow.get("decision_player") == "US":
            setup_board_clear = (
                "selectacardtoheadline" in top_flat
                or (("headline" in top_flat or bool(hud.get("is_headline"))) and waits >= 4)
            )
            if setup_board_clear and not has_modal_confirm_circle(frame) and not has_center_card_preview(frame):
                we_7, extra_2 = read_us_setup_from_frame(perceptor, frame, countries)
                print(
                    f"[vs_ai_ussr] US AI finished Setup! Committing WE={[COUNTRIES_BY_ID[c]['name'] for c in we_7]} "
                    f"+ Extra={[COUNTRIES_BY_ID[c]['name'] for c in extra_2]}",
                    flush=True,
                )
                for cid in we_7 + extra_2:
                    sh_s = _req(f"{engine_url}/summary")
                    if sh_s.get("phase") != "SETUP" or sh_s.get("decision_player") != "US":
                        break
                    hit = _commit_legal(engine_url, lambda a, tc=cid: a.get("target_country_id") == tc, f"US Setup #{cid}")
                    if hit is None:
                        _commit_legal(engine_url, lambda a: a.get("ui_intent") == "country", "US Setup Fallback")
                sh_post = _req(f"{engine_url}/summary")
                _, _, last_effect_sigs = _align_live_board_in_place(
                    hud_url, engine_url, perceptor, countries, sh_post, effect_icon_cache, last_effect_sigs, "Post-Setup"
                )
                ussr_setup_synced = True
                waits = 0
                continue
            if has_modal_confirm_circle(frame):
                mx, my = find_modal_confirm_xy(frame)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Setup Commit"})
                time.sleep(0.8)
                continue
            print(f"[vs_ai_ussr] Waiting for Steam US AI Setup ({top_txt[:60]!r})...", flush=True)
            waits += 1
            time.sleep(0.8)
            continue

        # 6. Handle USSR pending die roll in shadow
        die_wait = shadow.get("waiting_for_die")
        if die_wait and die_wait.get("actor") == "USSR":
            rtype = str(die_wait.get("roll_type", "COUP")).upper()
            needs_two = bool(die_wait.get("needs_two_dice", False))
            # Fast 0.2ms Space Race path: require the modal confirm circle first so a bare map tile in
            # Indonesia/Australia can never trigger a Space Race pip before the modal opens.
            if rtype == "SPACE_RACE":
                if has_modal_confirm_circle(frame):
                    sp_pips = count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                    if sp_pips is not None:
                        rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(sp_pips), "opp_die": 0})["record"]
                        print(
                            f"[vs_ai_ussr] USSR Space Race OpenCV die={sp_pips} -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})",
                            flush=True,
                        )
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss USSR Space Result"})
                        time.sleep(0.85)
                        waits = 0
                        continue
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai_ussr] USSR Space Race Preview -> Roll ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll USSR Space Die"})
                    waits += 1
                    time.sleep(1.8)
                    continue
            if has_modal_confirm_circle(frame):
                modal_kind, m_lines, _, _, m_die, m_opp = _inspect_modal(perceptor, frame, int(shadow["turn"]), roller_side="USSR")
                joined_m = " ".join(m_lines).lower()
                flat_m = re.sub(r"[^a-z]", "", joined_m)
                is_preview = any(
                    k in flat_m
                    for k in (
                        "resultpreview",
                        "operationssummary",
                        "coupdefense",
                        "realignmentpreview",
                        "rolldie",
                        "rolldice",
                        "attemptspace",
                    )
                ) and not any(k in flat_m for k in ("resultsummary", "success", "failed", "failure"))
                if is_preview:
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai_ussr] USSR Die Preview ({rtype}) -> Roll ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Roll {rtype}"})
                    waits = 0
                    time.sleep(1.4)
                    continue
                # Result modal: read die pip(s) via OpenCV / modal OCR
                d1, d2 = m_die, m_opp or 0
                if rtype == "TRAP_ESCAPE":
                    d1 = _parse_trap_escape_outcome(m_lines, d1)
                elif needs_two:
                    two = count_two_playdek_dice(frame, roller_side="USSR")
                    if two is not None and two[0] is not None:
                        d1, d2 = two[0], two[1] or 3
                else:
                    pips = (
                        count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                        if rtype == "SPACE_RACE"
                        else count_playdek_die_pips(frame)
                    )
                    if pips is None and rtype == "WAR_EVENT":
                        pips = count_playdek_die_pips(frame, roi=(0.48, 0.32, 0.88, 0.64))
                    if pips is None and rtype == "WAR_EVENT":
                        pips = count_playdek_die_pips(frame, roi=(0.14, 0.24, 0.88, 0.66))
                    if pips is not None:
                        d1 = pips
                    if rtype == "WAR_EVENT":
                        w_low = " ".join(ln.lower() for ln in m_lines)
                        w_clean = re.sub(r"victory\s+(?:points?|on\b|for\b)", "", w_low)
                        has_summary_hdr = "result summary" in w_low or "resultsummary" in flat_m
                        has_vic = any(k in w_clean for k in ("victory", "success", "succeeded", "wins", "won", "conquered"))
                        def_kws = (
                            ("defeat", "failed", "failure", "unsuccessful", "no change", "no effect", "repelled", "stalemate")
                            if has_summary_hdr
                            else ("defeat", "failed", "failure", "unsuccessful", "no change", "repelled", "stalemate")
                        )
                        has_def = any(k in w_clean for k in def_kws)
                        if has_def and not has_vic:
                            d1 = 1
                        elif has_vic and not has_def:
                            d1 = 6
                d1 = int(d1) if d1 is not None else 3
                d2 = int(d2) if needs_two else 0
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": d1, "opp_die": d2})["record"]
                print(
                    f"[vs_ai_ussr] USSR Die={d1}" + (f"/{d2}" if needs_two else "") +
                    f" -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})",
                    flush=True,
                )
                mx, my = find_modal_confirm_xy(frame)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss USSR {rtype} Result"})
                time.sleep(0.85)
                waits = 0
                continue
            waits += 1
            # Instant Bear Trap escape sync: after clicking Banner Continue on a Bear Trap roll, if Playdek
            # has ALREADY advanced onto US's turn ('arX:us' / 'waitingforopponent') with no modal open,
            # check live active-effect icons immediately at waits==2 instead of waiting 12 polls (~10s)!
            if (
                rtype == "TRAP_ESCAPE"
                and waits == 2
                and (hud.get("active_side") == "US" or "waitingforopponent" in top_flat)
            ):
                try:
                    last_effect_sigs = _sync_active_effect_icons(
                        hud_url, engine_url, perceptor, frame, effect_icon_cache, last_effect_sigs, shadow=shadow
                    )
                    sh_tr_fast = _req(f"{engine_url}/summary")
                    still_trapped_fast = "BEAR_TRAP_ACTIVE" in {str(e).upper() for e in (sh_tr_fast.get("active_effects") or [])}
                    fast_trap_die = 6 if still_trapped_fast else 1
                    rec_tf = _req(f"{engine_url}/commit_die_roll", {"roller_die": fast_trap_die, "opp_die": 0})["record"]
                    print(
                        f"[vs_ai_ussr] USSR Bear Trap outcome synced via live icon (still_trapped={still_trapped_fast}) "
                        f"-> die={fast_trap_die} ({rec_tf['action_name']}, VP={rec_tf['vp']}, DEFCON={rec_tf['defcon']})",
                        flush=True,
                    )
                    waits = 0
                    continue
                except Exception:
                    pass
            # Match 23 T3 AR1 regression: if USSR clicked a Coup/Realignment/War target and missed its hitbox
            # (e.g. slight camera offset shifting off Lebanon #21) so Steam is STILL on 'Select Coup/War/Realign
            # Country' with no Die Preview modal open, retry clicking the last USSR PointNode at its exact
            # unshifted calibrated coords BEFORE ever timing out and committing a fake die=3!
            if (
                waits in (3, 7)
                and rtype in ("COUP", "REALIGNMENT", "WAR_EVENT")
                and any(k in top_flat for k in ("selectcoup", "selectrealign", "attemptrealignment", "selectwar"))
            ):
                retry_die_cid: int | None = None
                for rec_d in reversed((shadow.get("history") or [])[-6:]):
                    if rec_d.get("side") == "USSR":
                        m_pn_d = re.search(r"PointNode #(\d+)", str(rec_d.get("action_name", "")))
                        if m_pn_d:
                            retry_die_cid = int(m_pn_d.group(1))
                            break
                live_dc_d = detect_defcon_from_top_bar(frame) or int(shadow.get("defcon", 5))
                if (
                    retry_die_cid is not None
                    and str(retry_die_cid) in countries
                    and not (
                        rtype == "COUP"
                        and live_dc_d <= 2
                        and COUNTRIES_BY_ID.get(retry_die_cid, {}).get("battleground")
                    )
                ):
                    rx_d, ry_d = countries[str(retry_die_cid)]
                    ry_off = 0.006 if waits >= 7 else 0.0
                    rx_click = max(0.02, min(0.98, float(rx_d)))
                    ry_click = max(0.08, min(0.77, float(ry_d) + ry_off))
                    print(
                        f"[vs_ai_ussr] Missed USSR {rtype} target click ({top_txt[:40]!r}) -> re-clicking #{retry_die_cid} unshifted ({rx_click:.3f}, {ry_click:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": rx_click, "ny": ry_click, "label": f"Retry USSR {rtype} #{retry_die_cid}"})
                    time.sleep(0.65)
                    continue
            if waits >= 12:
                fb_die = 3
                if rtype == "TRAP_ESCAPE":
                    # Never blind-guess Bear Trap escape! Check live active-effect icons to see if Bear Trap (#44)
                    # is STILL active on Steam (die=6 = failed) or cleared (die=1 = escaped)!
                    try:
                        last_effect_sigs = _sync_active_effect_icons(
                            hud_url, engine_url, perceptor, frame, effect_icon_cache, last_effect_sigs, shadow=shadow
                        )
                        sh_tr = _req(f"{engine_url}/summary")
                        still_trapped = "BEAR_TRAP_ACTIVE" in {str(e).upper() for e in (sh_tr.get("active_effects") or [])}
                        fb_die = 6 if still_trapped else 1
                    except Exception:
                        fb_die = 3
                print(f"[vs_ai_ussr] USSR die wait timed out ({rtype}) -> committing die={fb_die}", flush=True)
                _req(f"{engine_url}/commit_die_roll", {"roller_die": fb_die, "opp_die": 3 if needs_two else 0})
                waits = 0
            else:
                time.sleep(0.6)
            continue

        # 7. Handle Simultaneous HEADLINE & Opponent (US AI) Turn / Modals / Game Log Replay
        # In `ts_engine`, simultaneous Headline is serialized as US SELECT_CARD first, then USSR SELECT_CARD.
        # On Steam when playing USSR, Steam waits for USSR to pick a Headline card FIRST (`selectacardtoheadline`)
        # before revealing US's Headline card! Solve this with exact snapshot -> query USSR -> restore -> click Steam ->
        # observe real US Headline -> commit real US + chosen USSR!
        if (
            shadow.get("phase") == "HEADLINE"
            and shadow.get("decision_player") == "US"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id") or 0) == 0
            and "selectacardtoheadline" in top_flat
            and not has_modal_confirm_circle(frame)
            and pending_ussr_hl_turn != int(shadow["turn"])
        ):
            cur_t = int(shadow["turn"])
            f_glc = _ensure_gamelog_popups_closed(hud_url, frame, reason="before_ussr_headline_hand")
            if f_glc is not None:
                frame = f_glc
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
            clean_cards = _dedup_cards(raw_cards)
            non_china = [c for c in clean_cards if int(c["card_id"]) != 6]
            min_expected = 7 if cur_t <= 3 else 8
            if len(non_china) < min_expected and waits < 6:
                print(f"[vs_ai_ussr] Waiting for T{cur_t} USSR Headline hand deal ({len(non_china)}/{min_expected})...", flush=True)
                waits += 1
                time.sleep(0.7)
                continue
            if non_china:
                _req(f"{engine_url}/sync_observed_hand", {"side": "USSR", "card_ids": [int(c["card_id"]) for c in non_china]})
                print(f"[vs_ai_ussr] Auto-synced T{cur_t} USSR hand ({len(non_china)} cards): {[c['name'] for c in non_china]}", flush=True)

            # Pre-Headline board alignment
            t_ar_key = (cur_t, 0)
            if t_ar_key != last_aligned_turn_ar:
                _, f_al, last_effect_sigs = _align_live_board_in_place(
                    hud_url, engine_url, perceptor, countries, shadow, effect_icon_cache, last_effect_sigs, f"Pre-T{cur_t}Headline"
                )
                if f_al is not None:
                    frame = f_al
                last_aligned_turn_ar = t_ar_key

            # Snapshot pre-Headline shadow -> step real US revealed Headline (Space Box 4) or non-Scoring dummy -> query optimal USSR Headline -> restore snapshot!
            hl_ckpt = str(ROOT / "cache" / "ussr_pre_headline.json")
            _req(f"{engine_url}/save_checkpoint", {"path": hl_ckpt})
            us_legal = _req(f"{engine_url}/legal_actions")["actions"]
            ussr_hand_ids_hl = {int(c["card_id"]) for c in non_china}
            revealed_us_hl_cid: int | None = None
            if int(shadow.get("ussr_space") or 0) >= 4:
                # Space Box 4 ("Opponent reveals Headline first"): read US's revealed Headline card from the
                # top-left Headline thumbnail [0.06..0.25, 0.03..0.22] (covers both 16:10 Mac & 16:9 Windows) so AlphaStruggle sees US's actual Headline!
                tl_lines = [t.strip() for t, _, _ in ocr_roi(perceptor, frame, [0.06, 0.03, 0.25, 0.22]) if t.strip()]
                tl_cands: list[str] = []
                if len(tl_lines) >= 2:
                    tl_cands.append(" ".join(tl_lines))
                    for i_tl in range(len(tl_lines) - 1):
                        tl_cands.append(f"{tl_lines[i_tl]} {tl_lines[i_tl + 1]}")
                tl_cands.extend(tl_lines)
                _excl_us_hl = ussr_hand_ids_hl | _era_excluded_card_ids(cur_t)
                for cand_tl in tl_cands:
                    m_tl = _safe_match_card(cand_tl, min_score=0.68, excluded_ids=_excl_us_hl)
                    if m_tl is not None:
                        revealed_us_hl_cid = int(m_tl[0])
                        break
                if revealed_us_hl_cid is None:
                    _tl_region_scoring = {
                        "asia": 1,
                        "europe": 2,
                        "middleeast": 3,
                        "centralamerica": 37,
                        "southeastasia": 38,
                        "africa": 79,
                        "southamerica": 81,
                    }
                    for cand_tl in tl_cands:
                        sc_tl = _tl_region_scoring.get(re.sub(r"[^a-z]", "", cand_tl.lower()))
                        if sc_tl is not None and sc_tl not in _excl_us_hl:
                            revealed_us_hl_cid = sc_tl
                            break
            dummy_us: dict[str, Any] | None = None
            if revealed_us_hl_cid is not None:
                ens_us = _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": revealed_us_hl_cid})
                if ens_us.get("ok", True):
                    us_legal = _req(f"{engine_url}/legal_actions")["actions"]
                    dummy_us = next((a for a in us_legal if a.get("target_card_id") == revealed_us_hl_cid), None)
                    if dummy_us is not None:
                        print(
                            f"[vs_ai_ussr] Space Box 4: using revealed US Headline #{revealed_us_hl_cid} ({CARDS_BY_ID.get(revealed_us_hl_cid, {}).get('name', '?')}) for USSR Headline query!",
                            flush=True,
                        )
            if dummy_us is None:
                us_hl_opts = [a for a in us_legal if a.get("ui_intent") == "select_card" and a.get("target_card_id") is not None]
                us_hl_opts.sort(
                    key=lambda a: (
                        1 if int(a["target_card_id"]) in SCORING_CARD_IDS else 0,
                        int((CARDS_BY_ID.get(int(a["target_card_id"])) or {}).get("ops", 4)),
                        int(a["target_card_id"]),
                    )
                )
                dummy_us = us_hl_opts[0] if us_hl_opts else next((a for a in us_legal if a.get("ui_intent") == "select_card"), None)
            chosen_hl_prop: dict[str, Any] | None = None
            try:
                if dummy_us is not None:
                    _req(f"{engine_url}/commit_action", {"flat_action_id": dummy_us["flat_action_id"]})
                    chosen_hl_prop = _req(f"{engine_url}/propose_action")["proposal"]
            finally:
                _req(f"{engine_url}/load_checkpoint", {"path": hl_ckpt})

            if chosen_hl_prop is not None and chosen_hl_prop.get("target_card_id") is not None:
                want_cid = int(chosen_hl_prop["target_card_id"])
                hit = next((c for c in clean_cards if int(c["card_id"]) == want_cid), None)
                if hit is not None:
                    cx = float(hit["click_norm"][0])
                    cy = min(float(hit["click_norm"][1]), 0.888)
                    win_p = (1.0 - float(chosen_hl_prop.get("us_win_prob", 0.5))) * 100.0
                    print(
                        f"[vs_ai_ussr] [USSR T{cur_t} HEADLINE] {chosen_hl_prop['action_name']} -> ({cx:.3f},{cy:.3f}) | USSR win {win_p:.1f}%",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"USSR Headline #{want_cid}"})
                    time.sleep(0.75)
                    # Click Playdek's red/blue 'Headline <Card Name>' confirm button on the right (or Scoring preview circle)!
                    # ONLY mark pending_ussr_hl_cid once Playdek actually accepts the Headline (if clicking zoomed the card
                    # preview without a Headline confirm button, dismiss preview and retry cleanly!).
                    hl_confirmed = False
                    f_hl = _capture_raw(hud_url)
                    if f_hl is not None:
                        hl_right = ocr_roi(perceptor, f_hl, [0.72, 0.25, 0.99, 0.65])
                        hl_btn = next(((t, cxy) for t, _, cxy in hl_right if "headline" in t.lower()), None)
                        if hl_btn is None and not (has_modal_confirm_circle(f_hl) and find_modal_confirm_xy(f_hl)[0] >= 0.82):
                            time.sleep(0.40)
                            f_hl2 = _capture_raw(hud_url)
                            if f_hl2 is not None:
                                f_hl = f_hl2
                                hl_right = ocr_roi(perceptor, f_hl, [0.72, 0.25, 0.99, 0.65])
                                hl_btn = next(((t, cxy) for t, _, cxy in hl_right if "headline" in t.lower()), None)
                        if hl_btn is not None:
                            print(f"[vs_ai_ussr] Confirming USSR Headline -> '{hl_btn[0]}' {hl_btn[1]}", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": float(hl_btn[1][0]), "ny": float(hl_btn[1][1]), "label": f"Confirm {hl_btn[0]}"})
                            hl_confirmed = True
                            time.sleep(0.8)
                        elif has_modal_confirm_circle(f_hl) and find_modal_confirm_xy(f_hl)[0] >= 0.82:
                            mx, my = find_modal_confirm_xy(f_hl)
                            print(f"[vs_ai_ussr] Confirming Headline preview -> ({mx:.3f}, {my:.3f})", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Headline Preview"})
                            time.sleep(0.8)
                            f_hl_post = _capture_raw(hud_url)
                            top_post = (
                                re.sub(
                                    r"[^a-z]",
                                    "",
                                    " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_hl_post, [0.22, 0.06, 0.78, 0.14])),
                                )
                                if f_hl_post is not None
                                else ""
                            )
                            if _is_confirmed_past_headline_select(top_post):
                                hl_confirmed = True
                        else:
                            top_chk = re.sub(
                                r"[^a-z]",
                                "",
                                " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_hl, [0.22, 0.06, 0.78, 0.14])),
                            )
                            if _is_confirmed_past_headline_select(top_chk):
                                hl_confirmed = True
                            elif has_center_card_preview(f_hl):
                                print("[vs_ai_ussr] Headline click zoomed preview without confirm button -> dismissing & retrying cleanly!", flush=True)
                                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed Headline Preview"})
                                time.sleep(0.55)
                    if hl_confirmed:
                        pending_ussr_hl_cid = want_cid
                        pending_ussr_hl_turn = cur_t
                        steps += 1
                        waits = 0
                    else:
                        waits += 1
                    continue

        # 7B. Simultaneous HEADLINE reveal sync: once both Headline cards are revealed on Playdek
        # (bottom tab 'CardA & CardB' or top-left/top-right/dock + pending_ussr_hl_cid), commit US then USSR
        # to shadow BEFORE inspecting any resolving Headline modal (e.g. Olympic Games / War / Scoring!).
        if (
            shadow.get("phase") == "HEADLINE"
            and shadow.get("decision_player") == "US"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id") or 0) == 0
            and "selectacardtoheadline" not in top_flat
        ):
            cur_t = int(shadow["turn"])
            known_ussr = pending_ussr_hl_cid if (pending_ussr_hl_cid is not None and pending_ussr_hl_turn == cur_t) else None
            if known_ussr is None:
                # Space-4 order: USSR already committed its Headline card to shadow before US selects theirs!
                for rec_h in reversed(shadow.get("history", [])[-4:]):
                    if int(rec_h.get("turn", 0)) == cur_t and rec_h.get("side") == "USSR":
                        m_uh = re.search(r"SelectCard #(\d+)", str(rec_h.get("action_name", "")))
                        if m_uh:
                            known_ussr = int(m_uh.group(1))
                            break
            obs_us_hl, obs_ussr_hl = _detect_revealed_headline_pair(
                perceptor, frame, cur_t, known_ussr_cid=known_ussr
            )
            use_ussr_hl = known_ussr if known_ussr is not None else obs_ussr_hl
            if obs_us_hl is not None and use_ussr_hl is not None and int(obs_us_hl) != int(use_ussr_hl):
                _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": int(obs_us_hl), "force_from_opp": True})
                rec_us_hl = _commit_legal(
                    engine_url,
                    lambda a, tc=int(obs_us_hl): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                    f"US Revealed Headline #{obs_us_hl}",
                )
                rec_su_hl = None
                sh_mid = _req(f"{engine_url}/summary")
                if (
                    sh_mid.get("phase") == "HEADLINE"
                    and sh_mid.get("decision_player") == "USSR"
                    and sh_mid.get("decision_type") == "SELECT_CARD"
                    and int(sh_mid.get("resolving_card_id") or 0) == 0
                ):
                    _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": int(use_ussr_hl)})
                    rec_su_hl = _commit_legal(
                        engine_url,
                        lambda a, tc=int(use_ussr_hl): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                        f"USSR Revealed Headline #{use_ussr_hl}",
                    )
                if rec_us_hl is not None or rec_su_hl is not None:
                    print(
                        f"[vs_ai_ussr] Synced T{cur_t} Revealed Headlines: US=#{obs_us_hl} vs USSR=#{use_ussr_hl}",
                        flush=True,
                    )
                    pending_ussr_hl_cid = None
                    waits = 0
                    continue

        # Match 35 T6 Headline (#49 Missile Envy -> US revealed #73 Shuttle Diplomacy) regression:
        # When Steam is STILL in HEADLINE with an active USSR floating-card prompt ('Select Use For Event/Ops Card',
        # 'Place N More Influence', etc., NO 'waitingforopponent'), while shadow ALREADY drifted past Headline into
        # ACTION_ROUND (e.g. shadow hallucinated a different stolen card like #56 Muslim Revolution), NEVER play an
        # AR1 hand card or spin on 'Waiting on US AI'!
        # Match 38 T8 Headline (#89 KAL-007 -> USSR 2nd Headline #30 Decolonization) guard: ONLY fire when
        # `shadow["phase"] == "ACTION_ROUND"`! When `shadow["phase"] == "HEADLINE"` and `decision_player == "US"`,
        # let the normal 2nd-Headline US-drain handler below finish US's 1st Headline so shadow transitions
        # naturally into USSR's real 2nd Headline (`POINT_NODE`) without clobbering phase/hand into ACTION_ROUND!
        if (
            "headline" in top_flat
            and "waitingforopponent" not in top_flat
            and "selectacardtoheadline" not in top_flat
            and any(k in top_flat for k in ("selectuse", "useforevent", "foroperations", "place", "coup", "realign"))
            and shadow.get("phase") == "ACTION_ROUND"
            and (
                shadow.get("decision_player") == "US"
                or (
                    shadow.get("decision_type") == "SELECT_CARD"
                    and int(shadow.get("resolving_card_id") or 0) == 0
                )
            )
        ):
            fc_hl = read_floating_event_card(perceptor, frame)
            if fc_hl is not None:
                fc_id, fc_name = int(fc_hl[0]), str(fc_hl[1])
                print(
                    f"[vs_ai_ussr] Headline floating-card desync detected (top={top_txt[:45]!r}, floating=#{fc_id} {fc_name}, "
                    f"shadow={shadow.get('phase')}/{shadow.get('decision_player')}/{shadow.get('decision_type')}) -> aligning shadow to #{fc_id}!",
                    flush=True,
                )
                if re.search(r"place\s*\d+\s*more\s*influence|select\s*coup|attempt\s*realign", top_txt):
                    print("[vs_ai_ussr] Clicking Undo (0.029, 0.419) to restore full floating-card Ops before shadow alignment", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.029, "ny": 0.419, "label": "Undo Headline Floating Ops"})
                    time.sleep(0.85)
                    f_undo = _capture_raw(hud_url)
                    if f_undo is not None:
                        frame = f_undo
                hud_hl = read_top_hud(perceptor, frame)
                _req(
                    f"{engine_url}/import_board_state",
                    {
                        "turn": int(hud_hl["turn"]) if hud_hl.get("turn") else int(shadow["turn"]),
                        "ar": 1,
                        "phase": "ACTION_ROUND",
                        "decision_player": "USSR",
                        "vp": int(hud_hl["vp"]) if hud_hl.get("vp") is not None else int(shadow["vp"]),
                        "defcon": int(hud_hl["defcon"]) if hud_hl.get("defcon") is not None else int(shadow["defcon"]),
                        "preserve_existing": True,
                        "ussr_hand": [fc_id],
                    },
                )
                _commit_legal(
                    engine_url,
                    lambda a, tc=fc_id: a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                    f"USSR Headline Floating Card #{fc_id}",
                )
                waits = 0
                time.sleep(0.4)
                continue

        if shadow.get("decision_player") == "US" or (die_wait and die_wait.get("actor") == "US"):
            # Fast-path: when USSR played an opponent-event card as 'Resolve Event First' (e.g. Independent Reds,
            # Marshall Plan, East European Unrest, Voice of America), shadow briefly gives `decision_player == "US"`
            # for the US event sub-decision; as soon as Steam displays 'Select Use For Event Card' (handing the
            # floating card back to USSR for Ops!), finish the US shadow substeps and align the live map immediately!
            if (
                shadow.get("decision_player") == "US"
                and (
                    shadow.get("decision_type") != "SELECT_CARD"
                    or int(shadow.get("resolving_card_id") or 0) != 0
                )
                and any(k in top_flat for k in ("selectuseforevent", "useforevent", "foroperations"))
            ):
                print(
                    f"[vs_ai_ussr] US finished Resolve-Event-First substep (top={top_txt[:45]!r}) -> finishing US shadow & syncing map!",
                    flush=True,
                )
                # If US boycotted USSR's Olympic Games (#20), Steam jumps straight to USSR's 4-Ops prompt
                # (`Select Use For Event Card` / `For Operations`): explicitly commit `boycott` so shadow gives USSR 4 Ops!
                if shadow.get("decision_type") == "CHOOSE_BRANCH" and int(shadow.get("resolving_card_id") or 0) == 20:
                    _commit_legal(
                        engine_url,
                        lambda a: "boycott" in str(a.get("semantic_button", "")),
                        "US Olympic Boycott -> USSR 4 Ops",
                    )
                _finish_current_us_card_substeps(engine_url)
                sh_after = _req(f"{engine_url}/summary")
                _align_live_board_in_place(
                    hud_url,
                    engine_url,
                    perceptor,
                    countries,
                    sh_after,
                    effect_icon_cache,
                    last_effect_sigs,
                    f"AfterEventFirst-T{sh_after['turn']}AR{sh_after['ar']}",
                )
                waits = 0
                continue

            # Match 36 T6 Headline regression (#74 VOA vs #46 How I Learned to Stop Worrying):
            # When US finishes a multi-step first Headline (e.g. #74 VOA `POINT_NODE`, #23 Marshall Plan) and
            # Playdek advances straight to USSR's second Headline prompt (e.g. `SET DEFCON` modal or USSR
            # Headline map prompt with NO 'waitingforopponent'), drain US's finished Headline substeps so
            # shadow transitions cleanly to USSR's own Headline decision!
            if (
                shadow.get("phase") == "HEADLINE"
                and shadow.get("decision_player") == "US"
                and shadow.get("decision_type") != "SELECT_CARD"
                and (int(shadow.get("resolving_card_id") or 0) != 0 or int(shadow.get("pending_op_card_id") or 0) != 0)
                and "waitingforopponent" not in top_flat
            ):
                _hl2_hdr = re.sub(
                    r"[^a-z]",
                    "",
                    " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.18, 0.16, 0.84, 0.34])),
                )
                _is_ussr_hl2_modal = any(
                    k in _hl2_hdr for k in ("setdefcon", "setthedefcon", "defconstatus", "howilearned")
                )
                _is_ussr_hl2_map = any(
                    k in top_flat for k in ("place", "remove", "selectcountry", "selectacountry", "selectcoup", "attemptrealign")
                )
                if _is_ussr_hl2_modal or _is_ussr_hl2_map:
                    print(
                        f"[vs_ai_ussr] US finished Headline rcid=#{shadow.get('resolving_card_id')} -> USSR 2nd Headline prompt active "
                        f"(top={top_txt[:40]!r}, hdr={_hl2_hdr[:30]!r}) -> finishing US shadow!",
                        flush=True,
                    )
                    _finish_current_us_card_substeps(engine_url)
                    sh_hl2 = _req(f"{engine_url}/summary")
                    if not _is_ussr_hl2_modal:
                        _align_live_board_in_place(
                            hud_url,
                            engine_url,
                            perceptor,
                            countries,
                            sh_hl2,
                            effect_icon_cache,
                            last_effect_sigs,
                            f"AfterUSHeadline-T{sh_hl2['turn']}",
                        )
                    waits = 0
                    continue

            # Probe interactive USSR choice dialogs triggered by US AI (e.g. Olympic Games, Warsaw Pact, Summit,
            # Chernobyl, Wargames, or ANY 'Resolving Card / Options / Choose Effect' USSR event triggered by US!)
            # BEFORE dismissing center card previews, since these dialogs contain a white resolving card thumbnail!
            if not has_modal_confirm_circle(frame):
                c_probe_items = ocr_roi(perceptor, frame, [0.18, 0.16, 0.85, 0.68])
                c_probe_flat = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in c_probe_items))
                is_olympic_dialog = has_olympic_choice_buttons(c_probe_items)
                is_summit_dialog = "improvedefcon" in c_probe_flat and "degradedefcon" in c_probe_flat
                is_warsaw_dialog = "warsawpact" in c_probe_flat and ("remove4us" in c_probe_flat or "add5ussr" in c_probe_flat or "chooseeffect" in c_probe_flat)
                is_generic_resolving_choice = (
                    "resolvingcard" in c_probe_flat
                    and ("options" in c_probe_flat or "chooseeffect" in c_probe_flat)
                    and not ("result" in c_probe_flat and "summary" in c_probe_flat)
                )
                is_wargames_dialog = (
                    "endthegame" in c_probe_flat
                    and any(k in c_probe_flat for k in ("continue", "decline"))
                    and "wargames" not in re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in c_probe_items[:2]))
                )
                if (
                    is_olympic_dialog
                    or is_summit_dialog
                    or is_warsaw_dialog
                    or is_generic_resolving_choice
                    or is_wargames_dialog
                    or "selectaregion" in c_probe_flat
                ):
                    ev_cid: int | None = (
                        20
                        if is_olympic_dialog
                        else (
                            16
                            if is_warsaw_dialog
                            else (
                                93
                                if is_summit_dialog
                                else (94 if "selectaregion" in c_probe_flat else (100 if is_wargames_dialog else None))
                            )
                        )
                    )
                    if ev_cid is None:
                        excl_ev = _era_excluded_card_ids(int(shadow["turn"]))
                        card_box_items = ocr_roi(perceptor, frame, [0.27, 0.30, 0.50, 0.64])
                        card_box_txt = " ".join(t for t, _, _ in card_box_items)
                        ev_cid = _match_card_id(card_box_txt, excluded_ids=excl_ev, min_score=0.72)
                        if ev_cid is None:
                            for t_p, _, _ in c_probe_items:
                                cand_c = _match_card_id(t_p, excluded_ids=excl_ev, min_score=0.76)
                                if cand_c is not None:
                                    ev_cid = cand_c
                                    break
                    if ev_cid is not None:
                        print(
                            f"[vs_ai_ussr] Interactive USSR choice dialog triggered by US AI (card=#{ev_cid}) -> syncing to shadow!",
                            flush=True,
                        )
                        _sync_us_from_gamelog_lines(
                            engine_url,
                            [t for t, _, _ in c_probe_items],
                            shadow,
                            modal_card_id=ev_cid,
                            modal_mode="event",
                            live_defcon=detect_defcon_from_top_bar(frame),
                        )
                        waits = 0
                        continue

                # Self-heal unfinished USSR Realignment/Coup prompt: ONLY click Playdek's safe Confirm/Skip circle
                # if already open — NEVER blindly click a random glowing country (no heuristic fallbacks / DEFCON-1 risk)!
                if (
                    waits >= 2
                    and shadow.get("phase") == "ACTION_ROUND"
                    and hud.get("active_side") == "USSR"
                    and any(k in top_flat for k in ("attemptrealignment", "selectcoup"))
                    and has_modal_confirm_circle(frame)
                ):
                    mx, my = find_modal_confirm_xy(frame)
                    print(
                        f"[vs_ai_ussr] Unfinished USSR Realign/Coup ({top_txt[:40]!r}) -> clicking Confirm/Skip ({mx:.3f}, {my:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm/Skip Realign"})
                    waits = 0
                    time.sleep(0.7)
                    continue

                # Match 23 T3 AR1 regression: if shadow already moved to US (e.g. after a Coup die timeout on
                # #26 CIA Created) while Steam is STILL on USSR's own AR asking 'Select Coup/War/Realign Country'
                # with NO modal confirm circle open yet, re-click USSR's last PointNode at unshifted calibrated
                # coords (with DEFCON<=2 battleground guard) instead of looping forever!
                if (
                    waits >= 2
                    and shadow.get("phase") == "ACTION_ROUND"
                    and hud.get("active_side") == "USSR"
                    and any(k in top_flat for k in ("selectcoup", "selectwar", "selectrealign", "attemptrealignment"))
                    and not has_modal_confirm_circle(frame)
                ):
                    hist_c = shadow.get("history") or []
                    retry_cid_c: int | None = None
                    for rec_h in reversed(hist_c[-8:]):
                        if rec_h.get("side") == "USSR":
                            m_pn = re.search(r"PointNode #(\d+)", str(rec_h.get("action_name", "")))
                            if m_pn:
                                retry_cid_c = int(m_pn.group(1))
                                break
                    live_dc_c = detect_defcon_from_top_bar(frame) or int(shadow.get("defcon", 5))
                    if (
                        retry_cid_c is not None
                        and str(retry_cid_c) in countries
                        and not (
                            "selectcoup" in top_flat
                            and live_dc_c <= 2
                            and COUNTRIES_BY_ID.get(retry_cid_c, {}).get("battleground")
                        )
                    ):
                        rx, ry = countries[str(retry_cid_c)]
                        rx_adj = max(0.02, min(0.98, float(rx)))
                        ry_adj = max(0.08, min(0.77, float(ry)))
                        print(
                            f"[vs_ai_ussr] Missed USSR Coup/Realign/War click ({top_txt[:40]!r}) -> re-clicking #{retry_cid_c} unshifted ({rx_adj:.3f}, {ry_adj:.3f})",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": rx_adj, "ny": ry_adj, "label": f"Retry Missed Coup/War #{retry_cid_c}"})
                        waits = 0
                        time.sleep(0.7)
                        continue

                # Self-heal missed USSR influence click: ONLY retry the exact last model-chosen `retry_cid`
                # if it is actually glowing on Steam (animation dropped the click). NEVER blindly click
                # another country (`glow_inf[0]`) — pause cleanly if the model's target is illegal on Steam!
                if (
                    waits >= 2
                    and shadow.get("phase") == "ACTION_ROUND"
                    and hud.get("active_side") == "USSR"
                    and re.search(r"place\d+moreinfluence", top_flat)
                ):
                    hist_r = shadow.get("history") or []
                    retry_cid: int | None = None
                    for rec_h in reversed(hist_r[-8:]):
                        if rec_h.get("side") == "USSR":
                            m_pn = re.search(r"PointNode #(\d+)", str(rec_h.get("action_name", "")))
                            if m_pn:
                                retry_cid = int(m_pn.group(1))
                                break
                    c_dx, c_dy = detect_camera_offset(frame)
                    p_d_check: str | None = None
                    glow_frame = frame
                    if retry_cid is not None and str(retry_cid) in countries:
                        rx_chk, ry_chk = countries[str(retry_cid)]
                        if (float(ry_chk) + c_dy) > 0.75:
                            # Bottom-edge countries (e.g. Argentina #82, Uruguay #83, South Africa #63) are
                            # clipped behind the hand tray at default camera -> pan South BEFORE checking glow!
                            c_dy, p_d_check = _pan_map_for_country(hud_url, float(ry_chk), c_dy)
                            f_pan_chk = _capture_raw(hud_url)
                            if f_pan_chk is not None:
                                glow_frame = f_pan_chk
                    glow_inf = _detect_live_pulsing_countries(hud_url, glow_frame, countries, cam_dy=c_dy, cam_dx=c_dx)
                    if retry_cid is not None and retry_cid in glow_inf and str(retry_cid) in countries:
                        rx, ry = countries[str(retry_cid)]
                        p_d = p_d_check
                        if p_d is None:
                            c_dy, p_d = _pan_map_for_country(hud_url, ry, c_dy)
                        rx_adj = max(0.02, min(0.98, rx + c_dx))
                        ry_adj = max(0.08, min(0.77, ry + c_dy))
                        print(
                            f"[vs_ai_ussr] Missed USSR influence click ({top_txt[:40]!r}) -> retrying exact glowing model target #{retry_cid} ({COUNTRIES_BY_ID.get(retry_cid, {}).get('name', '?')}) ({rx_adj:.3f}, {ry_adj:.3f})",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": rx_adj, "ny": ry_adj, "label": f"Retry Missed #{retry_cid}"})
                        if p_d is not None:
                            _restore_map_pan(hud_url, p_d)
                        waits = 0
                        time.sleep(0.6)
                        continue
                    if p_d_check is not None:
                        _restore_map_pan(hud_url, p_d_check)
                    retry_name = COUNTRIES_BY_ID.get(retry_cid, {}).get("name", "?") if retry_cid is not None else "?"
                    print(
                        f"[vs_ai_ussr] Refusing blind missed-influence country pick (model retry_cid=#{retry_cid} [{retry_name}] not glowing in {glow_inf[:6]}, waits={waits})",
                        flush=True,
                    )
                    if waits >= 5:
                        print("[vs_ai_ussr] Pausing cleanly rather than blindly clicking another country.", flush=True)
                        return False
                    waits += 1
                    time.sleep(0.55)
                    continue

                # Also catch map/hand-based USSR event prompts triggered when US AI plays a USSR-event card for Ops
                # (e.g. Suez Crisis, Socialist Governments, COMECON, Decolonization, De-Stalinization, Brush War)
                # ONLY when Steam's top bar confirms it is US's Action Round (`active_side == "US"`), NEVER during USSR's own AR!
                if (
                    waits >= 2
                    and shadow.get("phase") == "ACTION_ROUND"
                    and hud.get("active_side") == "US"
                    and "waitingforopponent" not in top_flat
                    and any(
                        k in top_flat
                        for k in (
                            "remove",
                            "place",
                            "selectcountry",
                            "selectacountry",
                            "selectwarcountry",
                            "selectcoup",
                            "selectrealign",
                            "selectcard",
                            "discardacard",
                            "add",
                            "choose",
                        )
                    )
                ):
                    excl_ev = _era_excluded_card_ids(int(shadow["turn"]))
                    flt_items = ocr_roi(perceptor, frame, [0.66, 0.67, 0.78, 0.82])
                    flt_txt = " ".join(t for t, _, _ in flt_items)
                    flt_cid = _match_card_id(flt_txt, excluded_ids=excl_ev, min_score=0.72) if flt_txt else None
                    if flt_cid is not None:
                        print(
                            f"[vs_ai_ussr] US-triggered USSR map/event prompt ({top_txt[:50]!r}, card=#{flt_cid}) -> handing off to USSR!",
                            flush=True,
                        )
                        if int(flt_cid) == 104:
                            # The Cambridge Five (#104): ts_engine only prompts USSR `Place 1 Influence` if shadow's
                            # hidden `us_hand` contains the real Scoring card(s) US revealed! Read Playdek's Game Log
                            # first (e.g. `USrevealsMideastScoring`) and sync them into `us_hand` BEFORE committing #104!
                            gl_c5 = _read_latest_us_gamelog(
                                hud_url, perceptor, frame, int(shadow["turn"]), int(shadow["ar"]), retries=2
                            )
                            rev_sc = _extract_cambridge_five_scoring_ids(gl_c5)
                            if rev_sc:
                                cambridge5_allowed_cids = _countries_for_scoring_cards(rev_sc)
                                for sc_id in rev_sc:
                                    _req(
                                        f"{engine_url}/ensure_card_in_hand",
                                        {"side": "US", "card_id": int(sc_id), "force_from_opp": False},
                                    )
                                print(
                                    f"[vs_ai_ussr] Cambridge Five revealed US scoring card(s) {rev_sc} -> synced into shadow US hand!",
                                    flush=True,
                                )
                        _sync_us_from_gamelog_lines(
                            engine_url,
                            [t for t, _, _ in flt_items],
                            shadow,
                            modal_card_id=flt_cid,
                            modal_mode="event",
                            live_defcon=detect_defcon_from_top_bar(frame),
                        )
                        waits = 0
                        continue

                # Zero blind fallback for unaligned #104 The Cambridge Five: NEVER blindly pick a country!
                if (
                    waits >= 2
                    and "waitingforopponent" not in top_flat
                    and "place1influence" in top_flat
                ):
                    excl_c5 = _era_excluded_card_ids(int(shadow["turn"]))
                    flt_c5_items = ocr_roi(perceptor, frame, [0.66, 0.67, 0.78, 0.82])
                    flt_c5_txt = " ".join(t for t, _, _ in flt_c5_items)
                    if flt_c5_txt and _match_card_id(flt_c5_txt, excluded_ids=excl_c5, min_score=0.72) == 104:
                        print(
                            f"[vs_ai_ussr] Refusing blind Cambridge Five (#104) click while shadow unaligned (waits={waits})",
                            flush=True,
                        )
                        if waits >= 5:
                            print("[vs_ai_ussr] Pausing cleanly rather than blindly clicking Cambridge Five target.", flush=True)
                            return False
                        waits += 1
                        time.sleep(0.55)
                        continue

            # Dismiss center card preview if covering modal/board (NEVER click center (0.500, 0.450) when
            # Bear Trap's drag-target box is open underneath, as Playdek auto-drops a 2+ Ops card into the trap!)
            if has_center_card_preview(frame) and not has_modal_confirm_circle(frame):
                _bt_chk = re.sub(
                    r"[^a-z]",
                    "",
                    " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.16, 0.16, 0.84, 0.34])),
                )
                if any(k in _bt_chk for k in ("dragcardtotarget", "breaktrap", "scoringcardsignore")):
                    print("[vs_ai_ussr] Dismissing preview over Bear Trap modal -> safe margin (0.880, 0.165)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.880, "ny": 0.165, "label": "Dismiss Preview Safe Margin"})
                else:
                    print("[vs_ai_ussr] Dismissing opponent card preview -> clicking (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss US Card Preview"})
                time.sleep(0.35)
                continue

            # Clear modal deduplication signature once the previous modal actually leaves screen so consecutive
            # identical US Realignment rolls (e.g. Cuba 1/1 followed by Cuba 1/1) are BOTH synced cleanly!
            if not has_modal_confirm_circle(frame):
                last_modal_sig = None

            # Immediate board sync after USSR-triggered US interactive events (e.g. Truman Doctrine #19,
            # Independent Reds #22 played by USSR for Ops First): as soon as Steam finishes USSR's AR and
            # advances to `AR X: US` while shadow still waits on that USSR-AR `resolving_card_id`, drain the
            # leftover US substep and align the live map right away so France/Romania sync BEFORE US plays!
            if (
                not has_modal_confirm_circle(frame)
                and not has_center_card_preview(frame)
                and waits >= 1
                and shadow.get("phase") == "ACTION_ROUND"
                and shadow.get("decision_player") == "US"
                and shadow.get("decision_type") != "SELECT_CARD"
                and int(shadow.get("resolving_card_id") or 0) != 0
                and hud.get("active_side") == "US"
                and hud.get("ar") is not None
                and int(hud["ar"]) == int(shadow["ar"])
            ):
                last_sc_side: str | None = None
                for rec_h in reversed(shadow.get("history", [])[-12:]):
                    if int(rec_h.get("turn", 0)) == int(shadow["turn"]) and int(rec_h.get("ar", 0)) == int(shadow["ar"]):
                        if "SelectCard #" in str(rec_h.get("action_name", "")):
                            last_sc_side = str(rec_h.get("side", ""))
                            break
                if last_sc_side == "USSR":
                    rc_done = int(shadow.get("resolving_card_id") or 0)
                    print(
                        f"[vs_ai_ussr] Steam entered AR{shadow['ar']}: US after USSR-triggered US event #{rc_done} -> syncing board before US AR!",
                        flush=True,
                    )
                    _finish_current_us_card_substeps(engine_url)
                    sh_ev = _req(f"{engine_url}/summary")
                    _, _, last_effect_sigs = _align_live_board_in_place(
                        hud_url,
                        engine_url,
                        perceptor,
                        countries,
                        sh_ev,
                        effect_icon_cache,
                        last_effect_sigs,
                        f"AfterUSEvent-T{sh_ev['turn']}AR{sh_ev['ar']}",
                    )
                    waits = 0
                    continue

            # Check opponent result modal (or unfinished USSR Realign/Coup preview/result modal when Steam is still on AR X: USSR,
            # or leftover modal from a PREVIOUS turn when shadow has already advanced to Turn T+1 HEADLINE!)
            if has_modal_confirm_circle(frame):
                if (
                    (hud.get("active_side") == "USSR" and shadow.get("phase") == "ACTION_ROUND")
                    or (
                        shadow.get("phase") == "HEADLINE"
                        and hud.get("turn")
                        and int(hud["turn"]) < int(shadow["turn"])
                    )
                ):
                    if has_zoomed_scoring_card_overlay(frame):
                        print(
                            f"[vs_ai_ussr] Clearing zoomed scoring card overlay on prior-turn modal (hud_t={hud.get('turn')}, sh_t={shadow['turn']}) -> (0.500, 0.450)",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed Scoring Card"})
                        waits = 0
                        time.sleep(0.55)
                        continue
                    mx, my = find_modal_confirm_xy(frame)
                    print(
                        f"[vs_ai_ussr] Dismissing prior-turn/USSR-AR modal (hud_t={hud.get('turn')}, sh_t={shadow['turn']}) -> ({mx:.3f}, {my:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Prior/USSR Modal"})
                    waits = 0
                    time.sleep(1.1)
                    continue
                us_modal_excl = {
                    int(c["id"])
                    for c in shadow.get("ussr_hand", [])
                    if int(c["id"]) != 6
                    and not (
                        shadow.get("phase") == "HEADLINE"
                        and pending_ussr_hl_cid is not None
                        and int(c["id"]) == int(pending_ussr_hl_cid)
                    )
                }
                modal_kind, modal_lines, modal_cid, modal_country, modal_die, modal_opp_die = _inspect_modal(
                    perceptor, frame, int(shadow["turn"]), roller_side="US", extra_excluded_ids=us_modal_excl
                )
                if modal_kind == "view_hand":
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai_ussr] Dismissing US revealed-hand modal (view_hand) -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss View Hand Modal"})
                    waits = 0
                    time.sleep(0.75)
                    continue
                # Guard: during simultaneous HEADLINE, NEVER attribute USSR's OWN `pending_ussr_hl_cid`
                # (e.g. T2 Europe Scoring #2 cancelled/resolved against US Defectors #103!) to US as US's Headline!
                if (
                    shadow.get("phase") == "HEADLINE"
                    and shadow.get("decision_player") == "US"
                    and shadow.get("decision_type") == "SELECT_CARD"
                    and pending_ussr_hl_cid is not None
                    and pending_ussr_hl_turn == int(shadow["turn"])
                    and modal_cid is not None
                    and int(modal_cid) == int(pending_ussr_hl_cid)
                ):
                    mx, my = find_modal_confirm_xy(frame)
                    print(
                        f"[vs_ai_ussr] Ignoring own USSR Headline #{modal_cid} modal during US Headline wait -> dismissing ({mx:.3f}, {my:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss Own Headline #{modal_cid}"})
                    waits = 0
                    time.sleep(0.85)
                    continue
                # Guard: never misattribute USSR's OWN just-played AR card modal (even after a 6+ step
                # ResolveEventFirst sequence!) to US when shadow has already advanced to US SELECT_CARD.
                if (
                    shadow.get("waiting_for_die") is None
                    and shadow.get("decision_type") == "SELECT_CARD"
                    and modal_cid is not None
                ):
                    _last_u_side: str | None = None
                    _last_u_cid: int | None = None
                    for _rec_u in reversed(shadow.get("history", [])):
                        _m_u = re.search(r"SelectCard #(\d+)", str(_rec_u.get("action_name", "")))
                        if _m_u:
                            _last_u_side = str(_rec_u.get("side", ""))
                            _last_u_cid = int(_m_u.group(1))
                            break
                    if _last_u_side == "USSR" and int(modal_cid) == _last_u_cid:
                        mx, my = find_modal_confirm_xy(frame)
                        print(
                            f"[vs_ai_ussr] Modal '{modal_kind}' card #{modal_cid} belongs to USSR's just-played card (#{_last_u_cid}) -> dismissing only",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss Own {modal_kind}"})
                        waits = 0
                        time.sleep(0.85)
                        continue
                if modal_kind in (
                    "coup_result",
                    "realign_result",
                    "war_result",
                    "space_result",
                    "scoring_result",
                    "olympic_result",
                    "summit_result",
                    "trap_result",
                ):
                    sig = (shadow["turn"], shadow["ar"], modal_kind, modal_cid, modal_country, modal_die, modal_opp_die)
                    if sig != last_modal_sig:
                        last_modal_sig = sig
                        print(
                            f"[vs_ai_ussr] Observed US modal '{modal_kind}': card=#{modal_cid}, country=#{modal_country}, die={modal_die}/{modal_opp_die}",
                            flush=True,
                        )
                        live_d = detect_defcon_from_top_bar(frame)
                        # Guard: if shadow is still HEADLINE while Steam is AR>=1, dismiss AR1 modal & read Headline log first
                        modal_dismissed = False
                        if shadow.get("phase") == "HEADLINE" and (hud.get("ar") or 0) >= 1:
                            mx, my = find_modal_confirm_xy(frame)
                            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss US AR1 {modal_kind}"})
                            modal_dismissed = True
                            time.sleep(0.85)
                            f_hl = _capture_raw(hud_url)
                            if f_hl is not None:
                                hl_lines = _read_latest_us_gamelog(hud_url, perceptor, f_hl, int(shadow["turn"]), 0, retries=2)
                                if hl_lines:
                                    _sync_us_from_gamelog_lines(engine_url, hl_lines, shadow, live_defcon=live_d)
                            shadow = _req(f"{engine_url}/summary")
                        mode_map = {
                            "coup_result": "coup",
                            "realign_result": "realign",
                            "war_result": "event",
                            "space_result": "event" if (modal_cid in (18, 48) or modal_die is None) else "space",
                            "scoring_result": "event",
                            "olympic_result": "event",
                            "summit_result": "event",
                            "trap_result": "trap",
                        }
                        _sync_us_from_gamelog_lines(
                            engine_url,
                            modal_lines,
                            shadow,
                            modal_card_id=modal_cid,
                            modal_mode=mode_map.get(modal_kind),
                            modal_country_id=modal_country,
                            modal_die=modal_die,
                            modal_opp_die=modal_opp_die,
                            live_defcon=live_d,
                        )
                        if not modal_dismissed:
                            mx, my = find_modal_confirm_xy(frame)
                            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss US {modal_kind}"})
                            time.sleep(0.75)
                        if modal_kind == "scoring_result":
                            try:
                                f_sc_vp = _capture_raw(hud_url)
                                if f_sc_vp is not None:
                                    hud_sc_vp = read_top_hud(perceptor, f_sc_vp)
                                    lvp_sc = hud_sc_vp.get("vp")
                                    sh_sc_vp = _req(f"{engine_url}/summary")
                                    if (
                                        lvp_sc is not None
                                        and -19 <= int(lvp_sc) <= 19
                                        and int(lvp_sc) != int(sh_sc_vp.get("vp", 0))
                                        and not sh_sc_vp.get("is_terminal")
                                    ):
                                        res_sc = _req(f"{engine_url}/sync_scalars", {"vp": int(lvp_sc)})
                                        if res_sc.get("changed"):
                                            print(
                                                f"[vs_ai_ussr] Post-US Scoring #{modal_cid} -> immediate Top-HUD VP sync {res_sc['changed']}",
                                                flush=True,
                                            )
                            except Exception:
                                pass
                        waits = 0
                        continue
                    else:
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss Dup US {modal_kind}"})
                        time.sleep(0.75)
                        continue

            # Match-8 T7 AR3 regression: when US plays `#62 "Lone Gunman"*` (or another USSR-event card granting
            # USSR free Ops on US's AR!), Playdek shows `Confirm Revealed Cards` then `Select Use For Operations`
            # with the floating card at `[0.64..0.80, 0.66..0.83]` while shadow still expects `US SELECT_CARD`!
            if "confirmrevealedcards" in top_flat and has_modal_confirm_circle(frame):
                mx, my = find_modal_confirm_xy(frame)
                print(
                    f"[vs_ai_ussr] Confirming 'Confirm Revealed Cards' during US AR -> ({mx:.3f}, {my:.3f})",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Revealed Cards"})
                waits = 0
                time.sleep(0.65)
                continue
            if (
                shadow.get("phase") == "ACTION_ROUND"
                and shadow.get("decision_type") == "SELECT_CARD"
                and "waitingforopponent" not in top_flat
                and ("selectuseforoperations" in top_flat or "selectuseforeventcard" in top_flat)
            ):
                # Mirror US T8 AR7 #98 Aldrich Ames fix: if US has a forced sole CONFIRM_DONE / PASS substep
                # (0 legal discardable cards/targets), auto-commit that forced PASS to hand control back to USSR!
                try:
                    _leg_us_fc = (_req(f"{engine_url}/legal_actions") or {}).get("actions") or []
                    if len(_leg_us_fc) == 1 and _leg_us_fc[0].get("ui_intent") == "confirm_done":
                        _rec_us_fc = _req(
                            f"{engine_url}/commit_action",
                            {"flat_action_id": int(_leg_us_fc[0]["flat_action_id"])},
                        )["record"]
                        print(
                            f"[vs_ai_ussr] Auto-committed forced sole US CONFIRM_DONE (rcid={shadow.get('resolving_card_id', 0)}) -> {_rec_us_fc['action_name']} (VP={_rec_us_fc['vp']}, DEFCON={_rec_us_fc['defcon']})",
                            flush=True,
                        )
                        waits = 0
                        continue
                except Exception:
                    pass
                excl_flt = _era_excluded_card_ids(int(shadow["turn"]))
                flt_items = ocr_roi(perceptor, frame, [0.64, 0.66, 0.80, 0.83])
                flt_txt = " ".join(t for t, _, _ in flt_items)
                flt_cid = _match_card_id(flt_txt, excluded_ids=excl_flt, min_score=0.70) if flt_txt else None
                if flt_cid == 62:
                    live_d_lg = detect_defcon_from_top_bar(frame)
                    if live_d_lg is not None and int(live_d_lg) != int(shadow.get("defcon", 5)):
                        _req(f"{engine_url}/sync_scalars", {"defcon": int(live_d_lg)})
                    print(
                        f"[vs_ai_ussr] Detected US-triggered floating #62 (Lone Gunman) '{top_txt[:45]}' -> advancing shadow to USSR 1-Op!",
                        flush=True,
                    )
                    _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": 62, "force_from_opp": True})
                    _commit_legal(
                        engine_url,
                        lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") == 62,
                        "US Floating #62 Lone Gunman",
                    )
                    _commit_legal(
                        engine_url,
                        lambda a: a.get("semantic_button") == "play_mode_event",
                        "US #62 Lone Gunman Event",
                    )
                    waits = 0
                    time.sleep(0.45)
                    continue

            # Match-12 T6 AR6 regression: when US plays `#107 Che` triggering USSR's free Coup(s) on US's AR,
            # Playdek shows floating `#107 Che` at `[0.64..0.80, 0.66..0.83]` (either map coup target prompt or
            # pre-opened `MILITARY COUP IN <COUNTRY>` + `Result Preview` + `Do Not Coup` modal) while shadow
            # still expects `US SELECT_CARD`! Advance shadow straight into USSR's Che Coup (or die roll)!
            if (
                shadow.get("phase") == "ACTION_ROUND"
                and shadow.get("decision_type") == "SELECT_CARD"
                and "waitingforopponent" not in top_flat
                and waits >= 2
            ):
                excl_che = _era_excluded_card_ids(int(shadow["turn"]))
                flt_che_items = ocr_roi(perceptor, frame, [0.64, 0.66, 0.80, 0.83])
                flt_che_txt = " ".join(t for t, _, _ in flt_che_items)
                if flt_che_txt and _match_card_id(flt_che_txt, excluded_ids=excl_che, min_score=0.72) == 107:
                    bot_che = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.76, 0.65, 0.99, 0.79]))
                    mdl_che = ocr_roi(perceptor, frame, [0.18, 0.14, 0.85, 0.50])
                    mdl_che_flat = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in mdl_che))
                    if "donotcoup" in re.sub(r"[^a-z]", "", bot_che) or ("militarycoup" in mdl_che_flat and "resultpreview" in mdl_che_flat) or "coup" in top_flat:
                        print(
                            f"[vs_ai_ussr] Detected US-triggered floating #107 (Che) Coup prompt -> advancing shadow to USSR Che Coup!",
                            flush=True,
                        )
                        _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": 107, "force_from_opp": True})
                        _commit_legal(
                            engine_url,
                            lambda a: a.get("ui_intent") == "select_card" and a.get("target_card_id") == 107,
                            "US Floating #107 Che",
                        )
                        _commit_legal(
                            engine_url,
                            lambda a: a.get("semantic_button") == "play_mode_event",
                            "US #107 Che Event",
                        )
                        if "militarycoup" in mdl_che_flat and "resultpreview" in mdl_che_flat:
                            che_cty: int | None = None
                            for ln_c, _, _ in mdl_che:
                                m_cc = re.search(r"coup\s+in\s+([A-Za-z\s/\-\.]+)$", ln_c.strip(), flags=re.IGNORECASE)
                                if m_cc:
                                    che_cty = match_country_name(m_cc.group(1).strip())
                                    if che_cty is not None:
                                        break
                            if che_cty is not None:
                                _commit_legal(
                                    engine_url,
                                    lambda a, tc=int(che_cty): a.get("ui_intent") == "country" and a.get("target_country_id") == tc,
                                    f"USSR Che Preselected Coup #{che_cty}",
                                )
                        waits = 0
                        time.sleep(0.45)
                        continue

            # If Steam already returned turn to USSR for the NEXT AR/Turn (remember USSR acts FIRST in every AR,
            # so `AR X: USSR` with hud_ar == shadow_ar means USSR's OWN AR X hasn't finished on Steam yet —
            # US has ONLY finished shadow_ar when Steam advances to `hud_ar > shadow_ar`, `hud_turn > shadow_turn`,
            # or `End of Turn`!), read the US Game Log!
            hud_t = int(hud["turn"]) if hud.get("turn") else None
            hud_ar = int(hud["ar"]) if hud.get("ar") is not None else None
            ussr_headline_event_prompt = (
                shadow.get("phase") == "HEADLINE"
                and (
                    shadow.get("decision_type") != "SELECT_CARD"
                    or int(shadow.get("resolving_card_id") or 0) != 0
                    or (pending_ussr_hl_cid is not None and pending_ussr_hl_turn == int(shadow["turn"]))
                )
                and "waitingforopponent" not in top_flat
                and "selectacardtoheadline" not in top_flat
                and "selectcardtogive" not in top_flat
                and "cardtogive" not in top_flat
                and any(
                    k in top_flat
                    for k in ("remove", "place", "select", "discard", "add", "choose", "coup", "realign")
                )
            )
            steam_advanced_past_us = (
                "endofturn" in top_flat
                or (
                    int(shadow.get("ar", 0)) >= 6
                    and shadow.get("phase") == "ACTION_ROUND"
                    and (
                        (
                            hud_t is not None
                            and hud_t == int(shadow["turn"]) + 1
                            and (bool(hud.get("is_headline")) or "headline" in top_flat)
                        )
                        or "selectacardtoheadline" in top_flat
                    )
                )
                or (hud_ar is not None and hud_ar > int(shadow["ar"]))
                or (
                    shadow.get("phase") == "HEADLINE"
                    and (
                        (hud_ar is not None and hud_ar >= 1)
                        or "playyouraction" in top_flat
                        or (ussr_headline_event_prompt and waits >= 4)
                    )
                )
            )
            steam_back_to_ussr = steam_advanced_past_us
            allow_periodic_gamelog = (
                (
                    shadow.get("phase") != "HEADLINE"
                    and (
                        (waits >= 6 and "waitingforopponent" not in top_flat)
                        or (waits >= 48 and waits % 24 == 0)
                    )
                )
                or (ussr_headline_event_prompt and waits >= 2)
            )
            if steam_back_to_ussr or allow_periodic_gamelog:
                target_t = int(shadow["turn"])
                target_ar = 0 if shadow.get("phase") == "HEADLINE" else int(shadow["ar"])
                gl_retries = 3 if ("endofturn" in top_flat or target_ar >= 5) else 2
                gl_lines = _read_latest_us_gamelog(hud_url, perceptor, frame, target_t, target_ar, retries=gl_retries)
                live_d = detect_defcon_from_top_bar(frame)
                if gl_lines:
                    synced_gl = _sync_us_from_gamelog_lines(
                        engine_url, gl_lines, shadow, live_defcon=live_d, allow_card_fallback=False
                    )
                    if synced_gl:
                        waits = 0
                        time.sleep(0.4)
                        continue
                min_fb_waits = 2 if "endofturn" in top_flat else 4
                if steam_back_to_ussr and waits >= min_fb_waits:
                    # NEVER invent a fake US card! Re-import the exact live Steam board!
                    print(
                        f"[vs_ai_ussr] Steam already back to USSR (top={top_txt[:45]!r}) without readable US Game Log -> syncing live board via import_live_steam_state",
                        flush=True,
                    )
                    import_live_steam_state(
                        hud_url,
                        engine_url,
                        allow_turn_regression=False,
                        full_scan=False,
                        my_side="USSR",
                    )
                    sh_fb = _req(f"{engine_url}/summary")
                    f_eff_fb = _capture_raw(hud_url)
                    if f_eff_fb is not None:
                        last_effect_sigs = _sync_active_effect_icons(
                            hud_url, engine_url, perceptor, f_eff_fb, effect_icon_cache, last_effect_sigs, shadow=sh_fb
                        )
                    waits = 0
                    continue

            # Self-heal USSR/US Action Round turn desync: if Steam explicitly asks USSR to 'Play Your Action Round'
            # for the SAME AR (`hud_ar == shadow['ar']`) while shadow already moved to US `SELECT_CARD` (e.g. shadow
            # thought USSR had 0 cards left and passed), re-import live Steam state so shadow sees USSR's real hand!
            if (
                waits >= 4
                and shadow.get("phase") == "ACTION_ROUND"
                and shadow.get("decision_type") == "SELECT_CARD"
                and hud.get("active_side") == "USSR"
                and hud_ar is not None
                and hud_ar == int(shadow["ar"])
                and "playyouraction" in top_flat
            ):
                print(
                    f"[vs_ai_ussr] Steam is on T{hud_t or shadow['turn']} AR{hud_ar} USSR ('{top_txt[:45]}') while shadow expects US SELECT_CARD -> re-importing live USSR state!",
                    flush=True,
                )
                import_live_steam_state(
                    hud_url,
                    engine_url,
                    allow_turn_regression=False,
                    full_scan=False,
                    scan_edges=True,
                    scan_piles=True,
                    my_side="USSR",
                )
                waits = 0
                time.sleep(0.5)
                continue

            print(f"[vs_ai_ussr] Waiting on US AI ({top_txt[:60]!r})...", flush=True)
            waits += 1
            # Match-13 T7 & Match-18 T10 Headline regression: if we marked `pending_ussr_hl_cid` as confirmed
            # but Steam still shows `Select a Card to Headline` (even OCR-garbled like 'celeeta garada')
            # for 6+ polls, clear BOTH `pending_ussr_hl_cid` AND `pending_ussr_hl_turn` so Block 7 retries!
            if (
                shadow.get("phase") == "HEADLINE"
                and pending_ussr_hl_cid is not None
                and _looks_like_headline_card_select(top_flat)
                and waits >= 6
            ):
                print(
                    f"[vs_ai_ussr] Headline #{pending_ussr_hl_cid} was NOT confirmed on Steam ('{top_txt[:45]}') -> resetting pending_ussr_hl_cid & turn to retry!",
                    flush=True,
                )
                pending_ussr_hl_cid = None
                pending_ussr_hl_turn = -1
                waits = 0
                time.sleep(0.45)
                continue
            if waits >= 12 and has_center_card_preview(frame):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Nudge Waiting Popup"})
            time.sleep(0.85)
            continue

        # 8. USSR's Turn! If we already clicked USSR's simultaneous Headline card on Steam, commit it in shadow directly!
        if (
            shadow.get("phase") == "HEADLINE"
            and shadow.get("decision_player") == "USSR"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id") or 0) == 0
            and pending_ussr_hl_cid is not None
            and pending_ussr_hl_turn == int(shadow["turn"])
        ):
            rec_hl = _commit_legal(
                engine_url,
                lambda a, tc=int(pending_ussr_hl_cid): a.get("ui_intent") == "select_card" and a.get("target_card_id") == tc,
                f"USSR Paired Headline #{pending_ussr_hl_cid}",
            )
            if rec_hl is None:
                _commit_legal(engine_url, lambda a: a.get("ui_intent") == "select_card", "USSR Paired Headline Fallback")
            pending_ussr_hl_cid = None
            waits = 0
            continue

        # Guard: if shadow is already in ACTION_ROUND (AR>=1) while Steam's top bar still shows 'Headline',
        # Playdek is still animating/displaying a Headline resolution modal (e.g. second Headline Scoring card).
        # Dismiss any Headline modal or wait — NEVER click a hand card while Headline is still active on Steam!
        if (
            shadow.get("phase") == "ACTION_ROUND"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("ar", 0)) >= 1
            and (hud.get("turn") is None or int(hud["turn"]) == int(shadow["turn"]))
            and ("headline" in top_flat or hud.get("phase") == "HEADLINE" or hud.get("is_headline"))
        ):
            if has_zoomed_scoring_card_overlay(frame):
                print("[vs_ai_ussr] Clearing zoomed scoring card overlay during Headline->AR1 transition -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed Scoring Card"})
                time.sleep(0.55)
                continue
            if has_modal_confirm_circle(frame):
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai_ussr] Dismissing remaining Headline modal before AR1 -> ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Headline Modal"})
                time.sleep(0.95)
                continue
            if has_center_card_preview(frame):
                print("[vs_ai_ussr] Clearing zoomed card preview during Headline->AR1 transition -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed Card"})
                time.sleep(0.55)
                continue
            # Match-9 T2 Headline & Match-16 T3 Headline (#30 Decolonization) regression: if Playdek remains on
            # `Headline / Place 1..4 [More] Influence` while shadow already moved to AR1, click a glowing target!
            # Zero blind fallbacks during Headline->AR1 wait: NEVER blindly click Cambridge Five,
            # Aldrich Ames opponent-hand cards, or pulsing map countries without AlphaStruggle!
            if "waitingforopponent" not in top_flat and (
                re.search(r"place[1-4](?:more)?influence", top_flat)
                or "opponenthand" in top_flat
                or "fromopponent" in top_flat
                or (
                    waits >= 2
                    and "selectcoup" not in top_flat
                    and any(k in top_flat for k in ("doubleinfluence", "selectcountry", "selectacountry", "remove", "place", "add"))
                )
            ):
                waits += 1
                print(
                    f"[vs_ai_ussr] Refusing blind Headline USSR event click ({top_txt[:50]!r}, waits={waits})",
                    flush=True,
                )
                if waits >= 5:
                    print("[vs_ai_ussr] Pausing cleanly rather than blindly clicking a Headline USSR event.", flush=True)
                    return False
                time.sleep(0.55)
                continue
            # Match-14 T9 Headline regression: if shadow skipped Headline (e.g. after a North Sea Oil AR8)
            # and is already in `ACTION_ROUND` while Steam explicitly shows `Select a Card to Headline`,
            # re-import live Steam Headline state so USSR selects its real Headline card instead of spinning!
            if "selectacardtoheadline" in top_flat:
                print(
                    f"[vs_ai_ussr] Steam is on T{hud.get('turn') or shadow['turn']} Headline ('{top_txt[:45]}') while shadow already skipped to AR{shadow.get('ar')} -> re-importing live HEADLINE state!",
                    flush=True,
                )
                import_live_steam_state(
                    hud_url,
                    engine_url,
                    override_phase="HEADLINE",
                    override_player="USSR",
                    override_ar=0,
                    allow_turn_regression=True,
                    full_scan=False,
                    my_side="USSR",
                )
                waits = 0
                time.sleep(0.5)
                continue
            print("[vs_ai_ussr] Waiting for Playdek Headline -> AR1 transition...", flush=True)
            time.sleep(0.55)
            continue

        # Guard: never click a USSR hand card while Steam is still executing US's Action Round (`AR X: US` / Waiting for Opponent)
        # EXCEPT during an active US-triggered USSR card-selection event (e.g. Aldrich Ames Remix #98 `Discard a Card From Opponent Hand`,
        # Blockade, Terrorism, etc.) where `resolving_card_id != 0` and Steam's top bar still shows `AR X: US`!
        if (
            shadow.get("phase") == "ACTION_ROUND"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id") or 0) == 0
            and (hud.get("active_side") == "US" or "waitingforopponent" in top_flat)
        ):
            # Match-9 T4 AR4 & Match-10 T6 AR5 regression: use STRICT `has_zoomed_scoring_card_overlay(frame)`
            # (0% false positives on uncovered Scoring Summary panels, unlike generic `has_center_card_preview`)
            # BEFORE `has_modal_confirm_circle(frame)`!
            if has_zoomed_scoring_card_overlay(frame):
                print(
                    "[vs_ai_ussr] Dismissing zoomed scoring card overlay over US AR modal -> (0.500, 0.450)",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed US Scoring Overlay"})
                waits = 0
                time.sleep(0.6)
                continue
            if has_modal_confirm_circle(frame):
                mx, my = find_modal_confirm_xy(frame)
                print(
                    f"[vs_ai_ussr] Dismissing US AR modal while waiting for USSR SELECT_CARD -> ({mx:.3f}, {my:.3f})",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss US AR Modal"})
                waits = 0
                time.sleep(0.85)
                continue
            # Zero blind fallbacks during US-AR wait before USSR SELECT_CARD: NEVER blindly click
            # Cambridge Five, Aldrich Ames opponent-hand cards, or pulsing map countries without AlphaStruggle!
            if "waitingforopponent" not in top_flat and (
                ("place1influence" in top_flat and waits >= 1)
                or "opponenthand" in top_flat
                or "fromopponent" in top_flat
                or (
                    waits >= 2
                    and "selectcoup" not in top_flat
                    and any(k in top_flat for k in ("doubleinfluence", "selectcountry", "selectacountry", "remove", "place", "add"))
                )
            ):
                waits += 1
                print(
                    f"[vs_ai_ussr] Refusing blind US-AR USSR event click ({top_txt[:50]!r}, waits={waits})",
                    flush=True,
                )
                if waits >= 5:
                    print("[vs_ai_ussr] Pausing cleanly rather than blindly clicking a US-AR USSR event.", flush=True)
                    return False
                time.sleep(0.55)
                continue
            print(f"[vs_ai_ussr] Waiting for Steam US AR to finish before USSR SELECT_CARD ({top_txt[:50]!r})...", flush=True)
            waits += 1
            time.sleep(0.75)
            continue

        # Dismiss any leftover result/scoring/turn-summary modal sitting on screen before USSR's SELECT_CARD turn!
        if shadow.get("decision_type") == "SELECT_CARD" and has_modal_confirm_circle(frame):
            m_kind, _m_lines, _m_cid, _m_cty, _m_d1, _m_d2 = _inspect_modal(
                perceptor, frame, int(shadow["turn"]), roller_side="USSR"
            )
            if m_kind is not None:
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai_ussr] Dismissing modal '{m_kind}' before USSR SELECT_CARD -> ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss {m_kind}"})
                time.sleep(0.8)
                continue

        # Auto-sync USSR hand at start of each Turn (Setup / Headline)
        cur_t = int(shadow["turn"])
        synced_ussr_t = int((shadow.get("synced_turns") or {}).get("USSR", 0))
        if synced_ussr_t < cur_t and shadow.get("decision_player") == "USSR" and shadow.get("phase") in ("SETUP", "HEADLINE"):
            f_glc0 = _ensure_gamelog_popups_closed(hud_url, frame, reason="before_ussr_turn_hand_sync")
            if f_glc0 is not None:
                frame = f_glc0
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
            clean_cards = _dedup_cards(raw_cards)
            non_china = [c for c in clean_cards if int(c["card_id"]) != 6]
            min_expected = 7 if cur_t <= 3 else 8
            if len(non_china) < min_expected:
                # Match 32 T9 Headline regression: Playdek often shows an End-of-Turn 'Continue' banner before
                # dealing the new Turn's 8-9 cards (leaving only 1-2 leftover cards in the tray). Click 'Continue'
                # and wait up to 20 polls so we NEVER lock a 2-card leftover hand as the new Turn's Headline hand!
                cont_deal = _find_continue_banner_xy(perceptor, frame)
                if cont_deal is not None:
                    print(f"[vs_ai_ussr] Dismissing Banner Continue before T{cur_t} hand deal -> {cont_deal}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": cont_deal[0], "ny": cont_deal[1], "label": "Banner Continue Before Deal"})
                    time.sleep(0.85)
                    continue
                if waits < 20:
                    print(f"[vs_ai_ussr] Waiting for T{cur_t} USSR hand deal ({len(non_china)}/{min_expected} cards)...", flush=True)
                    waits += 1
                    time.sleep(0.75)
                    continue
            if non_china:
                cids = [int(c["card_id"]) for c in non_china]
                _req(f"{engine_url}/sync_observed_hand", {"side": "USSR", "card_ids": cids})
                print(f"[vs_ai_ussr] Auto-synced T{cur_t} USSR hand ({len(cids)} cards): {[c['name'] for c in non_china]}", flush=True)
                waits = 0

        # Pre-AR board & active effects alignment once per (turn, ar)
        t_ar_key = (int(shadow["turn"]), int(shadow["ar"]))
        bear_trap_overlay_open = (
            "BEAR_TRAP_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}
            and any(k in top_flat for k in ("beartrap", "discard"))
        )
        if (
            shadow.get("decision_type") == "SELECT_CARD"
            and t_ar_key != last_aligned_turn_ar
            and shadow.get("phase") != "SETUP"
            and not bear_trap_overlay_open
        ):
            _, f_al, last_effect_sigs = _align_live_board_in_place(
                hud_url, engine_url, perceptor, countries, shadow, effect_icon_cache, last_effect_sigs, f"Pre-T{t_ar_key[0]}AR{t_ar_key[1]}"
            )
            if f_al is not None:
                frame = f_al
            last_aligned_turn_ar = t_ar_key

        # Query policy for USSR's next action!
        prop = _req(f"{engine_url}/propose_action")["proposal"]
        if prop is None:
            waits += 1
            time.sleep(0.6)
            continue

        # Pre-AR Cuban Missile Crisis (#40) cancel decision (`POINT_NODE` / `CONFIRM_DONE`, rcid == 40):
        # Playdek opens 'Use Ability -> Remove 2 Influence from Cuba' only when clicking the active CMC icon;
        # handle via shared `_execute_cmc_cancel_or_pass` (0 clicks on PASS, modal option click on Cuba #71)!
        if (
            int(shadow.get("resolving_card_id") or 0) == 40
            and shadow.get("decision_type") in ("POINT_NODE", "CONFIRM_DONE")
        ):
            _execute_cmc_cancel_or_pass(
                hud_url, engine_url, perceptor, frame, countries, prop, effect_icon_cache
            )
            steps += 1
            waits = 0
            time.sleep(0.55)
            continue

        intent = prop["ui_intent"]
        win_pct = (1.0 - float(prop.get("us_win_prob", 0.5))) * 100.0  # USSR win probability!

        # 8A. SELECT_CARD
        if intent == "select_card" and prop.get("target_card_id") is not None:
            want_cid = int(prop["target_card_id"])
            want_name = str(prop.get("target_card_name", f"#{want_cid}"))
            rcid = int(shadow.get("resolving_card_id") or 0)
            if rcid != 0 and "waitingforopponent" in top_flat and waits < 12:
                # Match-16 T6 AR6 regression: when #32 UN Intervention triggers #60 U-2 Incident (+1 VP),
                # Playdek animates U-2 Incident for ~2.5s while the top banner still reads 'Waiting for
                # Opponent to decide...'. Wait for the animation to finish BEFORE clicking the paired card!
                print(
                    f"[vs_ai_ussr] Waiting for Playdek in-event animation (rcid=#{rcid}, top={top_txt[:45]!r})...",
                    flush=True,
                )
                waits += 1
                time.sleep(0.55)
                continue
            is_opp_hand_pick = rcid == 98 or "opponenthand" in top_flat or "fromopponent" in top_flat
            # If Playdek left the DISCARD or REMOVED tab open (e.g. right after SALT Negotiations!),
            # switch back to PLAYER HAND before reading/clicking USSR hand cards! Conversely, when USSR is
            # actively picking from the Discard Pile (rcid == 43 SALT Negotiations), open the DISCARD tab first!
            if not is_opp_hand_pick and rcid in (43, 85) and is_player_hand_tab_active(frame):
                print(f"[vs_ai_ussr] Discard-pile event (rcid=#{rcid}) -> opening DISCARD tab (0.276, 0.798)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.276, "ny": 0.798, "label": "Open Discard Tab"})
                time.sleep(0.6)
                waits = 0
                continue
            if not is_opp_hand_pick and rcid not in (43, 85) and not is_player_hand_tab_active(frame) and not _has_colored_continue_btn(frame):
                print("[vs_ai_ussr] Bottom tray is on DISCARD/REMOVED tab -> switching back to PLAYER HAND (0.115, 0.798)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.115, "ny": 0.798, "label": "Switch To Player Hand Tab"})
                time.sleep(0.55)
                waits = 0
                continue
            if not is_opp_hand_pick:
                f_glc_sc = _ensure_gamelog_popups_closed(hud_url, frame, reason="before_ussr_select_card")
                if f_glc_sc is not None:
                    frame = f_glc_sc
            # Match-12 T8 AR7 & Match-17 T9 AR7 regression: for Aldrich Ames (#98) revealed US hand, keep scan_roi
            # strictly ABOVE the floating card dock (y<=0.69), exclude #98 & #6, reject map region labels like
            # 'South America' (white_frac=0.000), and click the true center of the white card box!
            scan_roi = [0.12, 0.48, 0.88, 0.69] if is_opp_hand_pick else [0.06, 0.77, 0.94, 0.95]
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, scan_roi)]
            clean_cards = _dedup_cards(raw_cards)
            if is_opp_hand_pick:
                clean_cards = _filter_revealed_opp_hand_cards(frame, clean_cards)
            elif rcid == 0 and shadow.get("phase") == "ACTION_ROUND" and clean_cards:
                # Match 22 T4 regression: if ANY real Scoring card is physically present in USSR's Steam tray
                # but missing from shadow['ussr_hand'] (e.g. after a phantom discard), IMMEDIATELY re-sync
                # USSR's live hand into shadow & re-query policy so USSR NEVER holds a Scoring card at EOT!
                live_non_china = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]
                live_scoring = {c for c in live_non_china if c in SCORING_CARD_IDS}
                shadow_ussr_ids = {int(c["id"]) for c in (shadow.get("ussr_hand") or [])}
                missing_scoring = live_scoring - shadow_ussr_ids
                if missing_scoring and waits < 3:
                    print(
                        f"[vs_ai_ussr] Live USSR tray holds Scoring card(s) {sorted(missing_scoring)} missing from shadow "
                        f"-> re-syncing USSR hand ({len(live_non_china)} cards) before T{shadow['turn']} AR{shadow['ar']}!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_observed_hand", {"side": "USSR", "card_ids": live_non_china})
                    waits += 1
                    continue
            if is_opp_hand_pick and clean_cards:
                # Sync US's ACTUAL revealed hand cards to shadow (never USSR's hand and never floating #98!)
                opp_cids = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) not in (6, 98)]
                if opp_cids and want_cid not in opp_cids and waits < 2:
                    print(
                        f"[vs_ai_ussr] Aldrich Ames revealed US hand ({len(opp_cids)} cards): {[c['name'] for c in clean_cards]} -> syncing US hand!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": opp_cids})
                    waits += 1
                    time.sleep(0.35)
                    continue
            hit = next((c for c in clean_cards if int(c["card_id"]) == want_cid), None)
            if hit is None:
                # Discard-pile or Opponent-hand event pickers (SALT #43 / Star Wars #85 / Aldrich Ames #98):
                # STRICTLY NO blind highest-Ops or blind Pass fallback!
                # For discard-pile pickers (SALT #43), scroll horizontally to locate AlphaStruggle's chosen card;
                # if still missing after retries, pause cleanly rather than clicking a heuristic card or Pass!
                if rcid in (43, 85) or is_opp_hand_pick:
                    if rcid in (43, 85) and waits < 6:
                        _dir_x = (0.76, 0.24) if waits % 2 == 0 else (0.24, 0.76)
                        print(
                            f"[vs_ai_ussr] Discard-pile card #{want_cid} ({want_name}) not visible yet (attempt {waits + 1}/6) -> scrolling DISCARD tray",
                            flush=True,
                        )
                        _drag_norm(hud_url, _dir_x[0], 0.888, _dir_x[1], 0.888, duration=0.45, label="Scroll Discard Tray")
                        time.sleep(0.85)
                        waits += 1
                        continue
                    if is_opp_hand_pick and waits < 5:
                        print(
                            f"[vs_ai_ussr] Opponent-hand card #{want_cid} ({want_name}) not visible yet (attempt {waits + 1}/5) -> retrying scan",
                            flush=True,
                        )
                        waits += 1
                        time.sleep(0.55)
                        continue
                    print(
                        f"[vs_ai_ussr] Refusing blind heuristic/Pass fallback for event picker (rcid=#{rcid}, want=#{want_cid}) -> pausing cleanly!",
                        flush=True,
                    )
                    return False
                else:
                    # Close zoomed card preview if it is occluding the hand tray before re-scanning/failing.
                    # Use safe top-right margin (0.880, 0.165) instead of (0.500, 0.450) so closing a preview
                    # over a Bear Trap modal NEVER accidentally clicks the red trap target box!
                    if has_center_card_preview(frame) and waits < 6:
                        print("[vs_ai_ussr] Zoomed card preview covering USSR hand tray -> closing (0.880, 0.165)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.880, "ny": 0.165, "label": "Close Preview Before Hand Scan"})
                        waits += 1
                        time.sleep(0.5)
                        continue
                    # NEVER overwrite USSR hand when shadow is forced to play #49 Missile Envy (e.g. an unclosed
                    # Game Log popup or Steam toast temporarily occluded #49 on the right side of the hand tray)!
                    if want_cid == 49 and int(shadow.get("legal_count") or 0) == 1:
                        print(
                            f"[vs_ai_ussr] Forced #49 (Missile Envy) occluded in hand tray {[c['name'] for c in clean_cards]} -> closing popups & retrying (refusing to break Missile Envy lock)!",
                            flush=True,
                        )
                        _ensure_gamelog_popups_closed(hud_url, None, reason="unblock_missile_envy")
                        waits += 1
                        time.sleep(0.5)
                        continue
                    # Re-sync USSR hand from live screen and re-query policy!
                    non_china = [c for c in clean_cards if int(c["card_id"]) != 6]
                    if non_china and waits < 4:
                        print(
                            f"[vs_ai_ussr] USSR Card #{want_cid} ({want_name}) not in tray {[c['name'] for c in clean_cards]} -> re-syncing hand!",
                            flush=True,
                        )
                        _req(f"{engine_url}/sync_observed_hand", {"side": "USSR", "card_ids": [int(c["card_id"]) for c in non_china]})
                        waits += 1
                        time.sleep(0.4)
                        continue
                    if not clean_cards and waits < 10:
                        print(
                            f"[vs_ai_ussr] USSR hand tray empty/occluded while looking for #{want_cid} ({want_name}) [wait {waits+1}/10]...",
                            flush=True,
                        )
                        waits += 1
                        time.sleep(0.6)
                        continue
                    print(
                        f"[vs_ai_ussr] USSR Card #{want_cid} ({want_name}) not found! Saw: {[c['name'] for c in clean_cards]}",
                        flush=True,
                    )
                    return False

            cx = float(hit["click_norm"][0])
            cy = float(hit["click_norm"][1]) if is_opp_hand_pick else min(float(hit["click_norm"][1]), 0.888)
            print(
                f"[vs_ai_ussr] [USSR T{prop['turn']} AR{prop['ar']}] {prop['action_name']} -> ({cx:.3f},{cy:.3f}) | USSR win {win_pct:.1f}%",
                flush=True,
            )
            # Detect Playdek's Bear Trap / Quagmire drag-to-target modal (`Drag card to target field...`)
            eff_set = {str(e).upper() for e in (shadow.get("active_effects") or [])}
            trap_hdr = re.sub(
                r"[^a-z]",
                "",
                " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.16, 0.16, 0.84, 0.34])),
            )
            is_trap_modal = (
                (rcid == 0 and prop.get("phase") == "ACTION_ROUND" and "BEAR_TRAP_ACTIVE" in eff_set)
                or any(k in trap_hdr for k in ("beartrap", "dragcardtotarget", "breaktrap", "scoringcardsignore"))
            ) and not any(k in trap_hdr for k in ("escaped", "remains", "resultsummary"))
            if is_trap_modal and want_cid in SCORING_CARD_IDS:
                # Match 28 T4 AR7 regression: while Playdek's BEAR TRAP modal is open ("Drag card to target field
                # to attempt to break trap. Scoring cards ignore trap."), single-clicking a Scoring card in the
                # hand tray ONLY opens a zoomed preview (never the right-hand confirm button!).
                # Step 1: Drag the Scoring card straight into the target box (0.500, 0.468).
                # Step 2: If bounced back, click the Bear Trap modal's left collapse tab (0.157, 0.422), then
                #         click the Scoring card in the hand tray and confirm its right-hand 'Play Scoring' button.
                # NEVER commit shadow until Steam actually accepts the Scoring card!
                sc_accepted = False
                f_sc_tr: np.ndarray | None = None
                print(
                    f"[vs_ai_ussr] Bear Trap active while playing Scoring card #{want_cid} ({want_name}) -> dragging to target box (0.500, 0.468)",
                    flush=True,
                )
                _drag_norm(
                    hud_url,
                    cx,
                    min(cy, 0.875),
                    0.500,
                    0.468,
                    label=f"BearTrap Scoring Drag {want_name}",
                    duration=0.60,
                )
                time.sleep(0.85)
                f_sc_tr = _capture_raw(hud_url)
                if f_sc_tr is not None:
                    sc_right_tr = ocr_roi(perceptor, f_sc_tr, [0.72, 0.22, 0.99, 0.68])
                    sc_btn_tr = next(
                        (cxy for t, _, cxy in sc_right_tr if any(k in t.lower() for k in ("score", "scoring", "play event", "play"))),
                        None,
                    )
                    if sc_btn_tr is not None:
                        print(f"[vs_ai_ussr] Confirming Bear Trap Scoring card #{want_cid} -> {sc_btn_tr}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": float(sc_btn_tr[0]), "ny": float(sc_btn_tr[1]), "label": "Confirm BearTrap Scoring"})
                        sc_accepted = True
                        time.sleep(1.0)
                    elif has_modal_confirm_circle(f_sc_tr):
                        sc_accepted = True
                    else:
                        post_sc_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_sc_tr, [0.06, 0.77, 0.94, 0.95])])
                        post_sc_hdr = re.sub(
                            r"[^a-z]",
                            "",
                            " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_sc_tr, [0.16, 0.16, 0.84, 0.34])),
                        )
                        if (want_cid not in {int(c["card_id"]) for c in post_sc_cards}) or not any(
                            k in post_sc_hdr for k in ("breaktrap", "dragcardtotarget", "beartrap", "scoringcardsignore")
                        ):
                            sc_accepted = True
                if not sc_accepted:
                    # Fallback: minimize the Bear Trap modal via its left collapse tab (0.157, 0.422), then click the Scoring card!
                    print(
                        f"[vs_ai_ussr] Bear Trap Scoring drag did not consume #{want_cid} -> collapsing Bear Trap modal (0.157, 0.422) & clicking card",
                        flush=True,
                    )
                    if f_sc_tr is not None and has_center_card_preview(f_sc_tr):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.880, "ny": 0.165, "label": "Dismiss Zoomed Preview Safe"})
                        time.sleep(0.45)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.157, "ny": 0.422, "label": "Collapse Bear Trap Modal"})
                    time.sleep(0.75)
                    f_col = _capture_raw(hud_url)
                    if f_col is not None:
                        col_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_col, [0.06, 0.77, 0.94, 0.95])])
                        col_hit = next((c for c in col_cards if int(c["card_id"]) == want_cid), None)
                        if col_hit is not None:
                            ccx, ccy = float(col_hit["click_norm"][0]), min(float(col_hit["click_norm"][1]), 0.888)
                            _req(f"{hud_url}/api/click_norm", {"nx": ccx, "ny": ccy, "label": f"Click Scoring #{want_cid} After Collapse"})
                            time.sleep(0.70)
                            f_sc_tr = _capture_raw(hud_url)
                            if f_sc_tr is not None:
                                sc_right_c = ocr_roi(perceptor, f_sc_tr, [0.72, 0.22, 0.99, 0.68])
                                sc_btn_c = next(
                                    (cxy for t, _, cxy in sc_right_c if any(k in t.lower() for k in ("score", "scoring", "play event", "play"))),
                                    None,
                                )
                                if sc_btn_c is not None:
                                    print(f"[vs_ai_ussr] Confirming Scoring card #{want_cid} after Bear Trap collapse -> {sc_btn_c}", flush=True)
                                    _req(f"{hud_url}/api/click_norm", {"nx": float(sc_btn_c[0]), "ny": float(sc_btn_c[1]), "label": "Play USSR Scoring Card"})
                                    sc_accepted = True
                                    time.sleep(1.0)
                                elif has_modal_confirm_circle(f_sc_tr):
                                    sc_accepted = True
                if not sc_accepted:
                    print(
                        f"[vs_ai_ussr] Scoring card #{want_cid} ({want_name}) under Bear Trap NOT yet accepted -> retrying without committing shadow!",
                        flush=True,
                    )
                    waits += 1
                    time.sleep(0.55)
                    continue
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                f_sc_done = _capture_raw(hud_url)
                if f_sc_done is not None and has_modal_confirm_circle(f_sc_done):
                    mx, my = find_modal_confirm_xy(f_sc_done)
                    print(f"[vs_ai_ussr] Dismissing Own USSR Scoring Modal (under Bear Trap) -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Own USSR Scoring Modal"})
                    time.sleep(0.95)
                continue
            if is_trap_modal and want_cid not in SCORING_CARD_IDS:
                trap_targets = ((cx, min(cy, 0.875), 0.500, 0.468), (cx, 0.860, 0.500, 0.495), (cx, 0.885, 0.500, 0.435))
                drag_accepted = False
                f_tr: np.ndarray | None = None
                for t_idx, (sx, sy, tx_d, ty_d) in enumerate(trap_targets):
                    print(
                        f"[vs_ai_ussr] Dragging #{want_cid} ({want_name}) into Bear Trap target box "
                        f"({tx_d:.3f}, {ty_d:.3f}) [attempt {t_idx + 1}/3]",
                        flush=True,
                    )
                    _drag_norm(
                        hud_url,
                        sx,
                        sy,
                        tx_d,
                        ty_d,
                        label=f"BearTrap Drag {want_name}",
                        duration=0.55 + 0.10 * t_idx,
                    )
                    time.sleep(0.75)
                    f_tr = _capture_raw(hud_url)
                    if f_tr is None:
                        continue
                    if has_modal_confirm_circle(f_tr):
                        drag_accepted = True
                        break
                    post_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_tr, [0.06, 0.77, 0.94, 0.95])])
                    if want_cid not in {int(c["card_id"]) for c in post_cards}:
                        drag_accepted = True
                        break
                    post_hdr = re.sub(
                        r"[^a-z]",
                        "",
                        " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_tr, [0.16, 0.16, 0.84, 0.34])),
                    )
                    if not any(k in post_hdr for k in ("breaktrap", "dragcardtotarget", "beartrap")):
                        drag_accepted = True
                        break
                if not drag_accepted:
                    print(f"[vs_ai_ussr] Bear Trap drag of #{want_cid} ({want_name}) was NOT accepted after 3 attempts!", flush=True)
                    waits += 1
                    time.sleep(0.5)
                    continue
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                if f_tr is not None and has_modal_confirm_circle(f_tr):
                    mx, my = find_modal_confirm_xy(f_tr)
                    print(f"[vs_ai_ussr] Rolling Bear Trap escape die -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll BearTrap Die"})
                    time.sleep(1.8)
                continue
            # Atomic Headline click when USSR acts first in HEADLINE (e.g. US Space Race level 2+):
            # Verify Playdek opens/confirms the 'Headline <Card>' button BEFORE committing shadow SelectCard!
            if prop.get("phase") == "HEADLINE" and rcid == 0 and not is_opp_hand_pick:
                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["action_name"]})
                time.sleep(0.65)
                hl_confirmed = False
                f_hl = _capture_raw(hud_url)
                if f_hl is not None:
                    hl_right = ocr_roi(perceptor, f_hl, [0.72, 0.25, 0.99, 0.65])
                    hl_btn = next(((t, cxy) for t, _, cxy in hl_right if "headline" in t.lower()), None)
                    if hl_btn is None and not (has_modal_confirm_circle(f_hl) and find_modal_confirm_xy(f_hl)[0] >= 0.82):
                        time.sleep(0.40)
                        f_hl2 = _capture_raw(hud_url)
                        if f_hl2 is not None:
                            f_hl = f_hl2
                            hl_right = ocr_roi(perceptor, f_hl, [0.72, 0.25, 0.99, 0.65])
                            hl_btn = next(((t, cxy) for t, _, cxy in hl_right if "headline" in t.lower()), None)
                    if hl_btn is not None:
                        print(f"[vs_ai_ussr] Confirming USSR Headline (Space-2 order) -> '{hl_btn[0]}' {hl_btn[1]}", flush=True)
                        _req(
                            f"{hud_url}/api/click_norm",
                            {"nx": float(hl_btn[1][0]), "ny": float(hl_btn[1][1]), "label": f"Confirm {hl_btn[0]}"},
                        )
                        hl_confirmed = True
                        time.sleep(0.8)
                    elif has_modal_confirm_circle(f_hl) and find_modal_confirm_xy(f_hl)[0] >= 0.82:
                        mx, my = find_modal_confirm_xy(f_hl)
                        print(f"[vs_ai_ussr] Confirming Headline preview -> ({mx:.3f}, {my:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Headline Preview"})
                        time.sleep(0.8)
                        f_hl_post = _capture_raw(hud_url)
                        top_post = (
                            re.sub(
                                r"[^a-z]",
                                "",
                                " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_hl_post, [0.22, 0.06, 0.78, 0.14])),
                            )
                            if f_hl_post is not None
                            else ""
                        )
                        if _is_confirmed_past_headline_select(top_post):
                            hl_confirmed = True
                    else:
                        top_chk = re.sub(
                            r"[^a-z]",
                            "",
                            " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_hl, [0.22, 0.06, 0.78, 0.14])),
                        )
                        if _is_confirmed_past_headline_select(top_chk):
                            hl_confirmed = True
                        elif has_center_card_preview(f_hl):
                            print("[vs_ai_ussr] Space-2 Headline click zoomed preview -> dismissing & retrying without committing shadow!", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed Headline Preview"})
                            time.sleep(0.55)
                if hl_confirmed:
                    _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                    pending_ussr_hl_cid = want_cid
                    pending_ussr_hl_turn = int(prop["turn"])
                    steps += 1
                    waits = 0
                else:
                    waits += 1
                continue

            # Atomic Aldrich Ames (#98) opponent-hand discard: verify Playdek opened a real right-hand `Discard`
            # confirm button BEFORE committing `/commit_action` in shadow (so a mis-clicked map label can NEVER
            # prematurely advance shadow while Steam still waits on `Discard a Card from Opponent Hand`)!
            if is_opp_hand_pick:
                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["action_name"]})
                time.sleep(0.65)
                aa_confirmed = False
                f_ev = _capture_raw(hud_url)
                if f_ev is not None:
                    ev_right = [
                        it
                        for it in ocr_roi(perceptor, f_ev, [0.65, 0.22, 0.99, 0.65])
                        if "do not" not in it[0].lower() and "donot" not in re.sub(r"[^a-z]", "", it[0].lower())
                    ]
                    ev_btn = match_event_choice_button(ev_right, "event_confirm_card")
                    if ev_btn is not None:
                        print(f"[vs_ai_ussr] In-event card confirm (rcid=#{rcid}) -> '{ev_btn[0]}' {ev_btn[1]}", flush=True)
                        _req(
                            f"{hud_url}/api/click_norm",
                            {"nx": float(ev_btn[1][0]), "ny": float(ev_btn[1][1]), "label": f"EventConfirm {ev_btn[0]}"},
                        )
                        aa_confirmed = True
                        time.sleep(0.75)
                    elif has_modal_confirm_circle(f_ev):
                        mx, my = find_modal_confirm_xy(f_ev)
                        if float(mx) >= 0.82:
                            print(f"[vs_ai_ussr] In-event card confirm circle (rcid=#{rcid}) -> ({mx:.3f}, {my:.3f})", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "EventConfirm Circle"})
                            aa_confirmed = True
                            time.sleep(0.75)
                if not aa_confirmed:
                    print(
                        f"[vs_ai_ussr] Aldrich Ames click #{want_cid} ({want_name}) at ({cx:.3f},{cy:.3f}) did NOT open Discard confirm -> retrying without committing shadow!",
                        flush=True,
                    )
                    waits += 1
                    time.sleep(0.45)
                    continue
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                continue

            if rcid == 0 and want_cid in SCORING_CARD_IDS and prop.get("phase") != "HEADLINE":
                # Match 26 T2 AR4 regression: verify Playdek ACTUALLY opened the right-hand 'Play <Region> Scoring'
                # confirmation button BEFORE committing shadow, so a missed/swallowed click on the hand card never
                # advances shadow to US while Steam stays on 'AR X: USSR Play Your Action Round'!
                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["action_name"]})
                time.sleep(0.65)
                f_sc_btn = _capture_raw(hud_url)
                sc_hit = None
                if f_sc_btn is not None:
                    sc_right = ocr_roi(perceptor, f_sc_btn, [0.72, 0.22, 0.99, 0.68])
                    sc_hit = next(
                        (
                            cxy
                            for t, _, cxy in sc_right
                            if any(k in t.lower() for k in ("score", "scoring", "play event", "play"))
                        ),
                        None,
                    )
                if sc_hit is None:
                    # Match 28 T4 AR7 regression: NEVER blindly click (0.879, 0.422) and commit shadow if Steam
                    # did NOT open the right-hand confirm button while the Scoring card is still in our hand tray!
                    still_in_hand = True
                    if f_sc_btn is not None:
                        chk_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_sc_btn, [0.06, 0.77, 0.94, 0.95])])
                        if chk_cards and want_cid not in {int(c["card_id"]) for c in chk_cards}:
                            still_in_hand = False
                    if still_in_hand:
                        print(
                            f"[vs_ai_ussr] USSR AR Scoring Card #{want_cid} click at ({cx:.3f},{cy:.3f}) did NOT open confirm button -> retrying without committing shadow!",
                            flush=True,
                        )
                        if f_sc_btn is not None and has_center_card_preview(f_sc_btn):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.880, "ny": 0.165, "label": "Dismiss Zoomed AR Scoring Preview Safe"})
                        waits += 1
                        time.sleep(0.45)
                        continue
                sx_btn, sy_btn = (float(sc_hit[0]), float(sc_hit[1])) if sc_hit is not None else (0.879, 0.422)
                if sc_hit is not None:
                    print(f"[vs_ai_ussr] Confirming USSR AR Scoring Card #{want_cid} -> ({sx_btn:.3f}, {sy_btn:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": sx_btn, "ny": sy_btn, "label": "Play USSR Scoring Card"})
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                time.sleep(1.15)
                f_sc = _capture_raw(hud_url)
                if f_sc is not None and has_modal_confirm_circle(f_sc):
                    mx, my = find_modal_confirm_xy(f_sc)
                    print(f"[vs_ai_ussr] Dismissing Own USSR Scoring Modal -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Own USSR Scoring Modal"})
                    time.sleep(0.95)
                continue

            _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["action_name"]})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.65)
            if rcid != 0:
                # In-event card selection confirm (SALT Negotiations Take/Add, UN Intervention, Ask Not, etc.)
                f_ev = _capture_raw(hud_url)
                if f_ev is not None:
                    ev_right = [
                        it
                        for it in ocr_roi(perceptor, f_ev, [0.65, 0.22, 0.99, 0.65])
                        if "do not" not in it[0].lower() and "donot" not in re.sub(r"[^a-z]", "", it[0].lower())
                    ]
                    ev_btn = match_event_choice_button(ev_right, "event_confirm_card")
                    if ev_btn is not None:
                        print(f"[vs_ai_ussr] In-event card confirm (rcid=#{rcid}) -> '{ev_btn[0]}' {ev_btn[1]}", flush=True)
                        _req(
                            f"{hud_url}/api/click_norm",
                            {"nx": float(ev_btn[1][0]), "ny": float(ev_btn[1][1]), "label": f"EventConfirm {ev_btn[0]}"},
                        )
                        time.sleep(0.75)
                    elif has_modal_confirm_circle(f_ev):
                        mx, my = find_modal_confirm_xy(f_ev)
                        if float(mx) >= 0.82:
                            print(f"[vs_ai_ussr] In-event card confirm circle (rcid=#{rcid}) -> ({mx:.3f}, {my:.3f})", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "EventConfirm Circle"})
                            time.sleep(0.75)
            continue

        # 8B. PLAY_MODE / OP_MODE
        if intent in ("play_mode", "op_mode"):
            sem = str(prop.get("semantic_button", ""))
            is_floating_ops_prompt = any(k in top_flat for k in ("selectuse", "useforevent", "foroperations"))
            right_items = ocr_roi(perceptor, frame, [0.72, 0.20, 0.99, 0.78])
            # Only click the floating Event/Ops card if Playdek's right action menu is NOT already open
            # (clicking an already-open floating card toggles its right-hand menu CLOSED!).
            if is_floating_ops_prompt and not _right_menu_ocr_ready(right_items):
                fx, fy = find_floating_event_card_xy(frame)
                print(f"[vs_ai_ussr] 'Select Use For Event/Ops Card' -> clicking floating card ({fx:.3f}, {fy:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": fx, "ny": fy, "label": "Click Floating Card"})
                time.sleep(0.65)
                f_m = _capture_raw(hud_url)
                if f_m is not None:
                    frame = f_m
                    right_items = ocr_roi(perceptor, frame, [0.72, 0.20, 0.99, 0.78])
            if not _right_menu_ocr_ready(right_items):
                # If Playdek already entered an op mode ('Attempt Realignment' / 'Place Influence' / 'Select Coup'),
                # click Playdek's left-edge Undo arrow (0.029, 0.419) to return cleanly to the Play Mode menu!
                if any(k in top_flat for k in ("attemptrealignment", "placeinfluence", "selectcoup")):
                    print(f"[vs_ai_ussr] PlayMode '{sem}' saw active op prompt ({top_txt[:45]!r}) -> clicking Undo (0.029, 0.419)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.029, "ny": 0.419, "label": "Undo To PlayMode"})
                    time.sleep(0.65)
                    continue
                # Only dismiss a blocking modal if OCR confirms a genuine modal is open (NEVER click on red Play Mode bars!)
                if has_modal_confirm_circle(frame) and not _has_colored_continue_btn(frame):
                    rm_kind, _, _, _, _, _ = _inspect_modal(perceptor, frame, int(shadow["turn"]), roller_side="USSR")
                    if rm_kind is not None:
                        mx, my = find_modal_confirm_xy(frame)
                        print(f"[vs_ai_ussr] PlayMode blocked by modal '{rm_kind}' -> dismissing ({mx:.3f}, {my:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss Blocking {rm_kind}"})
                        time.sleep(0.85)
                        continue
            if not _right_menu_ocr_ready(right_items) and waits < 4 and not is_floating_ops_prompt:
                # Re-open last selected USSR card from hand if right menu hasn't appeared yet (never during floating card prompt!)
                hist = shadow.get("history") or []
                for rec in reversed(hist[-5:]):
                    m_sc = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                    if m_sc and rec.get("side") == "USSR":
                        cid_need = int(m_sc.group(1))
                        rc = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])])
                        h_re = next((c for c in rc if int(c["card_id"]) == cid_need), None)
                        if h_re is not None:
                            _req(
                                f"{hud_url}/api/click_norm",
                                {"nx": float(h_re["click_norm"][0]), "ny": min(float(h_re["click_norm"][1]), 0.888), "label": f"Reopen #{cid_need}"},
                            )
                            time.sleep(0.55)
                        break
                waits += 1
                time.sleep(0.45)
                continue

            btn = _match_right_button(right_items, sem)
            if btn is None:
                # If the right-side action menu IS ALREADY OPEN with other modes but lacks 'Space Race',
                # NEVER click Place Influence while committing SPACE to shadow! Roll back SelectCard via
                # `/cancel_unavailable_space` (marking USSR Space exhausted for this turn) so v7 re-picks cleanly!
                _menu_has_other_mode = any(
                    _match_right_button(right_items, _m_sem) is not None
                    for _m_sem in ("play_mode_ops_influence", "play_mode_event", "play_mode_ops_realign", "play_mode_ops_coup")
                )
                if sem == "play_mode_space" and _menu_has_other_mode:
                    try:
                        _cancel_res = _req(f"{engine_url}/cancel_unavailable_space", {})
                    except Exception:
                        _cancel_res = {"ok": False}
                    if _cancel_res.get("ok"):
                        _ccid = _cancel_res.get("cancelled_card_id")
                        print(
                            f"[vs_ai_ussr] Requested 'play_mode_space' unavailable on Steam menu -> cancelling uncommitted card #{_ccid} & marking USSR Space exhausted for T{_cancel_res.get('turn')} so model re-picks!",
                            flush=True,
                        )
                        if has_center_card_preview(frame):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Cancel Unavailable Space Card Preview"})
                            time.sleep(0.45)
                        f_cchk = _capture_raw(hud_url)
                        if f_cchk is not None and _right_menu_ocr_ready(ocr_roi(perceptor, f_cchk, [0.72, 0.20, 0.99, 0.78])):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.500, "label": "Close Space Card Right Menu"})
                            time.sleep(0.45)
                        waits = 0
                        continue
                # If Playdek suppressed an un-triggerable conditional Event (e.g. Kitchen Debates* when USSR leads
                # battlegrounds, NATO*, Truman Doctrine*, Solidarity*) and ONLY offers Ops buttons on the right menu,
                # pick the matching legal Ops mode from shadow so both Steam and shadow stay 100% synchronized!
                if sem in ("play_mode_event", "play_mode_event_first") and _menu_has_other_mode:
                    legal_pm = _req(f"{engine_url}/legal_actions")["actions"]
                    for alt_sem in (
                        "play_mode_ops_influence",
                        "op_mode_influence",
                        "play_mode_ops_first",
                        "play_mode_ops_coup",
                        "play_mode_ops_realign",
                    ):
                        alt_btn = _match_right_button(right_items, alt_sem)
                        alt_act = next((a for a in legal_pm if a.get("semantic_button") == alt_sem), None)
                        if alt_btn is not None and alt_act is not None:
                            print(
                                f"[vs_ai_ussr] Requested '{sem}' unavailable on Steam menu -> switching to legal '{alt_sem}' ({alt_btn[0]})!",
                                flush=True,
                            )
                            btn = alt_btn
                            sem = alt_sem
                            prop = {**prop, "flat_action_id": alt_act["flat_action_id"], "action_name": alt_act["action_name"]}
                            break
            if btn is None:
                waits += 1
                # Match-16 T6 AR6 (#32 UN Intervention) regression: try clearing preview/modal ONCE at waits==6
                # WITHOUT resetting waits=0 (resetting waits=0 made waits>=12 live state re-import unreachable!).
                if waits == 6 and (has_center_card_preview(frame) or has_modal_confirm_circle(frame)):
                    print(f"[vs_ai_ussr] PlayMode '{sem}' blocked (waits={waits}) -> clearing preview/modal", flush=True)
                    if has_center_card_preview(frame):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.500, "label": "Clear Blocking Preview"})
                    elif has_modal_confirm_circle(frame):
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Clear Blocking Modal"})
                elif waits >= 8 and (re.search(r"place\s*\d+\s*influence", top_txt) or "placeinfluence" in top_flat):
                    # Preceding event map click (e.g. Junta Stage 0 'Place 2 Influence') never registered on Steam
                    # while shadow already advanced to SELECT_OP_MODE -> replay USSR's last PointNode country!
                    hist_pm = shadow.get("history") or []
                    replay_cid = None
                    for rec_pm in reversed(hist_pm[-4:]):
                        if rec_pm.get("side") == "USSR":
                            m_pn = re.search(r"PointNode #(\d+)", str(rec_pm.get("action_name", "")))
                            if m_pn and str(int(m_pn.group(1))) in countries:
                                replay_cid = str(int(m_pn.group(1)))
                                break
                    if replay_cid is not None:
                        rx, ry = countries[replay_cid]
                        print(
                            f"[vs_ai_ussr] PlayMode '{sem}' saw '{top_txt[:40]}' (waits={waits}) -> re-clicking prior PointNode #{replay_cid} ({rx:.3f},{ry:.3f})",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": rx, "ny": ry, "label": f"Replay Missed PointNode #{replay_cid}"})
                        waits = 0
                        time.sleep(0.8)
                        continue
                elif waits >= 12 and (
                    shadow.get("phase") in ("ACTION_ROUND", "HEADLINE") or "playyouraction" in top_flat
                ):
                    print(
                        f"[vs_ai_ussr] PlayMode '{sem}' missing right menu for {waits} polls (top={top_txt[:45]!r}, right={[t for t, _, _ in right_items[:8]]}) -> re-importing live USSR state!",
                        flush=True,
                    )
                    import_live_steam_state(
                        hud_url,
                        engine_url,
                        allow_turn_regression=False,
                        full_scan=False,
                        my_side="USSR",
                    )
                    waits = 0
                    time.sleep(0.6)
                    continue
                elif waits % 5 == 0:
                    print(
                        f"[vs_ai_ussr] PlayMode '{sem}' still waiting for right menu (waits={waits}, top={top_txt[:45]!r}, right={[t for t, _, _ in right_items[:8]]}, phase={shadow.get('phase')}, rcid={shadow.get('resolving_card_id')})",
                        flush=True,
                    )
                time.sleep(0.5)
                continue

            lbl, cxy = btn
            print(f"[vs_ai_ussr] [USSR T{prop['turn']} AR{prop['ar']}] {prop['action_name']} -> '{lbl}' {cxy}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": float(cxy[0]), "ny": float(cxy[1]), "label": f"USSR {sem}"})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.65)
            continue

        # 8C. COUNTRY (`POINT_NODE`)
        if intent == "country" and prop.get("target_country_id") is not None:
            # NEVER click map countries while Steam explicitly says 'Waiting for Opponent to decide...'
            # (e.g. online opponent resolving 4 Ops from Missile Envy or Socialist Governments takes 15-30s!).
            if ("waitingforopponent" in top_flat or "waitingforplayer" in top_flat) and waits < 90:
                if waits < 3 or waits % 10 == 0:
                    print(
                        f"[vs_ai_ussr] Waiting for Steam map prompt before clicking #{prop['target_country_id']} ({top_txt[:45]!r}, waits={waits})...",
                        flush=True,
                    )
                waits += 1
                time.sleep(0.55)
                continue
            # Handle Playdek 2-button `Choose Effect / OPTIONS` dialog for #53 South African Unrest BEFORE
            # clicking map coordinates! Never click the map on Stage 0 — wait until Playdek finishes animating
            # any preceding US Headline (e.g. #80 One Small Step) and displays the Choose Effect modal!
            if int(shadow.get("resolving_card_id") or 0) == 53 and int(shadow.get("event_stage") or 0) == 0:
                sa_res = _resolve_south_african_unrest_dialog(hud_url, engine_url, perceptor, frame, prop)
                if sa_res == "wait":
                    # Match-18 T10 Headline & Match-32 T8 AR5 regressions: if Playdek is ALREADY showing an active
                    # USSR map influence prompt (e.g. Junta) OR already advanced to USSR's next Action Round
                    # ('Play Your Action Round' after US resolved South African Unrest Event-First before Coup),
                    # never burn 40 polls waiting for a Choose Effect dialog that won't appear!
                    sa_max_waits = (
                        3
                        if (
                            "waitingforopponent" not in top_flat
                            and (
                                "playyouractionround" in top_flat
                                or re.search(r"place\s*\d*\s*(?:more\s*)?influence", top_txt)
                            )
                        )
                        else 40
                    )
                    if waits < sa_max_waits:
                        if waits < 3 or waits % 10 == 0:
                            print(
                                f"[vs_ai_ussr] Waiting for South African Unrest (#53) Choose Effect dialog (waits={waits}, top={top_txt[:45]!r})...",
                                flush=True,
                            )
                        waits += 1
                        time.sleep(0.5)
                        continue
                elif sa_res == "clicked_plus2":
                    steps += 2
                    waits = 0
                    time.sleep(0.9)
                    continue
                elif sa_res == "clicked_adjacent":
                    steps += 1
                    waits = 0
                    time.sleep(0.85)
                    continue

            # HARD DEFCON-1 SUICIDE GUARD (mirrors US Match-20 T4 AR1 fix): never click a battleground
            # coup target at DEFCON <= 2 on USSR's OWN phasing turn (sync first; if already DEFCON <= 2,
            # Undo + live re-import or redirect to model's top legal non-battleground target!).
            # NEVER block a battleground coup on US's phasing turn (e.g. US played #62 Lone Gunman /
            # #49 Missile Envy / #107 Che at DEFCON=2 -> USSR couping a battleground is an instant USSR win!).
            _is_us_phasing_turn = (
                str(shadow.get("phasing_player") or "").upper() == "US"
                or (
                    str(shadow.get("phase") or "").upper() == "ACTION_ROUND"
                    and str(hud.get("active_side") or "").upper() == "US"
                )
            )
            if (
                "selectcoup" in top_flat
                and _is_us_phasing_turn
                and COUNTRIES_BY_ID.get(int(prop["target_country_id"]), {}).get("battleground")
                and int(shadow.get("defcon", 5)) <= 2
            ):
                print(
                    f"[vs_ai_ussr] Allowing opponent-AR DEFCON-1 battleground coup checkmate #{prop['target_country_id']} "
                    f"during US phasing turn (DEFCON={shadow.get('defcon')})!",
                    flush=True,
                )
            if (
                "selectcoup" in top_flat
                and not _is_us_phasing_turn
                and COUNTRIES_BY_ID.get(int(prop["target_country_id"]), {}).get("battleground")
            ):
                live_d = detect_defcon_from_top_bar(frame)
                eff_d = int(live_d) if live_d is not None else int(shadow.get("defcon", 5))
                if live_d is not None and int(live_d) <= 2 and int(shadow.get("defcon", 5)) > 2:
                    print(
                        f"[vs_ai_ussr] Pre-Coup DEFCON-1 guard blocked battleground #{prop['target_country_id']} -> syncing DEFCON={live_d}",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_scalars", {"defcon": int(live_d)})
                    continue
                if eff_d <= 2:
                    if int(shadow.get("resolving_card_id") or 0) == 0:
                        print(
                            f"[vs_ai_ussr] Pre-Coup DEFCON-1 guard blocked suicide BG #{prop['target_country_id']} at DEFCON={eff_d} -> Undo (0.032, 0.420) & re-import!",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Undo DEFCON-2 Battleground Coup"})
                        time.sleep(0.75)
                        f_undo = _capture_raw(hud_url)
                        top_undo = (
                            re.sub(
                                r"[^a-z]",
                                "",
                                " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_undo, [0.22, 0.06, 0.78, 0.14])),
                            )
                            if f_undo is not None
                            else ""
                        )
                        if "selectcoup" not in top_undo:
                            import_live_steam_state(
                                hud_url,
                                engine_url,
                                allow_turn_regression=False,
                                full_scan=False,
                                my_side="USSR",
                            )
                            waits = 0
                            continue
                    legal_c_bg = _req(f"{engine_url}/legal_actions")["actions"]
                    legal_non_bg_by_id = {
                        int(a["flat_action_id"]): a
                        for a in legal_c_bg
                        if a.get("ui_intent") == "country"
                        and a.get("target_country_id") is not None
                        and not COUNTRIES_BY_ID.get(int(a["target_country_id"]), {}).get("battleground")
                    }
                    ranked_cands = prop.get("top_candidates") or prop.get("top_actions") or []
                    safe_act = next(
                        (
                            legal_non_bg_by_id[int(c.get("action_id") or c.get("flat_action_id"))]
                            for c in ranked_cands
                            if (c.get("action_id") or c.get("flat_action_id")) is not None
                            and int(c.get("action_id") or c.get("flat_action_id")) in legal_non_bg_by_id
                        ),
                        next(iter(legal_non_bg_by_id.values()), None),
                    )
                    if safe_act is not None:
                        print(
                            f"[vs_ai_ussr] Pre-Coup DEFCON-1 guard redirected suicide BG #{prop['target_country_id']} -> model legal non-BG #{safe_act['target_country_id']}",
                            flush=True,
                        )
                        prop = {
                            **prop,
                            "flat_action_id": safe_act["flat_action_id"],
                            "action_name": safe_act["action_name"],
                            "target_country_id": safe_act["target_country_id"],
                        }
                    else:
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Undo Zero-Safe DEFCON-2 Coup"})
                        time.sleep(0.75)
                        waits = 0
                        continue

            # Cambridge Five (#104) region guard: works for BOTH US-triggered AND USSR-Headlined/played #104!
            # Populate `cambridge5_allowed_cids` from Playdek's live glowing countries (or Game Log revealed
            # Scoring cards) so shadow NEVER clicks an unhighlighted region (e.g. Italy when US revealed Asia)!
            c5_steam_override_cid: int | None = None
            if int(shadow.get("resolving_card_id") or 0) == 104:
                if not cambridge5_allowed_cids:
                    _cdx5, _cdy5 = detect_camera_offset(frame)
                    glow_c5 = _find_glowing_with_dy(frame, countries, _cdy5)
                    if glow_c5:
                        cambridge5_allowed_cids = set(int(c) for c in glow_c5)
                        print(
                            f"[vs_ai_ussr] Cambridge Five (#104) detected {len(cambridge5_allowed_cids)} live glowing targets (top={glow_c5[:4]})",
                            flush=True,
                        )
                    else:
                        gl_c5_now = _read_latest_us_gamelog(
                            hud_url,
                            perceptor,
                            frame,
                            int(shadow["turn"]),
                            0 if shadow.get("phase") == "HEADLINE" else int(shadow["ar"]),
                            retries=1,
                        )
                        rev_c5_now = _extract_cambridge_five_scoring_ids(gl_c5_now)
                        if rev_c5_now:
                            cambridge5_allowed_cids = _countries_for_scoring_cards(rev_c5_now)
                if (
                    cambridge5_allowed_cids
                    and prop.get("target_country_id") is not None
                    and int(prop["target_country_id"]) not in cambridge5_allowed_cids
                ):
                    legal_c5 = _req(f"{engine_url}/legal_actions")["actions"]
                    c5_top = next(
                        (
                            a
                            for a in (prop.get("top_actions") or [])
                            if a.get("target_country_id") is not None and int(a["target_country_id"]) in cambridge5_allowed_cids
                        ),
                        None,
                    )
                    if c5_top is not None:
                        c5_legal = next((a for a in legal_c5 if a.get("flat_action_id") == c5_top.get("flat_action_id")), None)
                    else:
                        c5_legal = next(
                            (
                                a
                                for a in legal_c5
                                if a.get("target_country_id") is not None
                                and int(a["target_country_id"]) in cambridge5_allowed_cids
                                and COUNTRIES_BY_ID.get(int(a["target_country_id"]), {}).get("battleground")
                            ),
                            next(
                                (
                                    a
                                    for a in legal_c5
                                    if a.get("target_country_id") is not None and int(a["target_country_id"]) in cambridge5_allowed_cids
                                ),
                                None,
                            ),
                        )
                    if c5_legal is not None:
                        print(
                            f"[vs_ai_ussr] Cambridge Five (#104) region filter: #{prop['target_country_id']} outside revealed region -> using {c5_legal['action_name']}",
                            flush=True,
                        )
                        prop = {**prop, **c5_legal}
                    else:
                        # Shadow's hidden us_hand lacked the real revealed Scoring card: click a real glowing
                        # Battleground on Steam so Playdek advances cleanly (Pre-AR alignment fixes the board!).
                        c5_steam_override_cid = next(
                            (c for c in sorted(cambridge5_allowed_cids) if COUNTRIES_BY_ID.get(c, {}).get("battleground") and str(c) in countries),
                            next((c for c in sorted(cambridge5_allowed_cids) if str(c) in countries), None),
                        )
                        if c5_steam_override_cid is not None:
                            print(
                                f"[vs_ai_ussr] Cambridge Five (#104) Steam override: #{prop['target_country_id']} not glowing -> clicking real glowing #{c5_steam_override_cid} ({COUNTRIES_BY_ID[c5_steam_override_cid]['name']})!",
                                flush=True,
                            )
            if int(shadow.get("resolving_card_id") or 0) != 104 and cambridge5_allowed_cids:
                cambridge5_allowed_cids = set()

            # Match-10 T8 AR7 Chernobyl (#94) live banned-region guard: if US chose a different Chernobyl
            # region than shadow assumed (e.g. US banned South America while shadow defaulted to Europe),
            # every non-banned region glows bright white while the banned region has 0 glowing countries!
            if (
                int(shadow.get("resolving_card_id") or 0) == 0
                and prop.get("target_country_id") is not None
                and (
                    int(shadow.get("pending_op_card_id") or 0) == 94
                    or any("CHERNOBYL" in str(e).upper() for e in (shadow.get("active_effects") or []))
                )
            ):
                _cdx_ch, _cdy_ch = detect_camera_offset(frame)
                glow_ch = set(_find_glowing_with_dy(frame, countries, _cdy_ch))
                if len(glow_ch) >= 5:
                    glow_regs = {COUNTRIES_BY_ID[c]["region"] for c in glow_ch if c in COUNTRIES_BY_ID}
                    want_reg = (COUNTRIES_BY_ID.get(int(prop["target_country_id"])) or {}).get("region")
                    if want_reg and want_reg not in glow_regs:
                        legal_ch = _req(f"{engine_url}/legal_actions")["actions"]
                        ch_pick = next(
                            (
                                next((la for la in legal_ch if la.get("flat_action_id") == a.get("flat_action_id")), None)
                                for a in (prop.get("top_actions") or [])
                                if a.get("target_country_id") is not None
                                and (COUNTRIES_BY_ID.get(int(a["target_country_id"])) or {}).get("region") in glow_regs
                                and next((la for la in legal_ch if la.get("flat_action_id") == a.get("flat_action_id")), None) is not None
                            ),
                            next(
                                (
                                    a
                                    for a in legal_ch
                                    if a.get("target_country_id") is not None
                                    and int(a["target_country_id"]) in glow_ch
                                ),
                                next(
                                    (
                                        a
                                        for a in legal_ch
                                        if a.get("target_country_id") is not None
                                        and (COUNTRIES_BY_ID.get(int(a["target_country_id"])) or {}).get("region") in glow_regs
                                    ),
                                    None,
                                ),
                            ),
                        )
                        if ch_pick is not None:
                            print(
                                f"[vs_ai_ussr] Chernobyl (#94) live region guard: #{prop['target_country_id']} ({want_reg}) is NOT glowing (active={sorted(glow_regs)}) -> using {ch_pick['action_name']}",
                                flush=True,
                            )
                            prop = {**prop, **ch_pick}

            cam_dx, cam_dy = detect_camera_offset(frame)
            if abs(cam_dy) >= 0.075:
                init_dy = cam_dy
                restored = _restore_map_pan(hud_url, "down" if cam_dy > 0 else "up")
                f_rec = _capture_raw(hud_url)
                if f_rec is not None:
                    frame = f_rec
                    cam_dx, cam_dy = detect_camera_offset(frame)
                if not restored and abs(cam_dy - init_dy) < 0.015 and cam_dy > 0.125:
                    cam_dy = 0.0

            last_pan_dir: str | None = None
            last_cid: str | None = None
            burst = 0
            burst_rcid = int(shadow.get("resolving_card_id") or 0)
            burst_stage = int(shadow.get("event_stage") or 0)
            burst_phase = str(shadow.get("phase") or "")
            burst_ar = int(shadow.get("ar", 0))
            while (
                prop is not None
                and prop["side"] == "USSR"
                and prop["ui_intent"] == "country"
                and prop.get("target_country_id") is not None
                and steps < max_steps
                and burst < 8
            ):
                cid_s = str(
                    int(
                        c5_steam_override_cid
                        if (burst == 0 and c5_steam_override_cid is not None)
                        else prop["target_country_id"]
                    )
                )
                if last_cid == cid_s:
                    time.sleep(0.22)
                elif burst > 0 and burst_rcid != 0:
                    # Match 25 T9 AR3 (#95 Latin American Debt Crisis) regression: give Playdek ~0.32s between
                    # multi-country event clicks (Argentina -> Venezuela) so chip animations never drop click #2!
                    time.sleep(0.32)
                nx, ny = countries[cid_s]
                if burst > 0 and not (0.112 <= ny + cam_dy <= 0.758):
                    # Let Playdek's preceding influence chip-flight animation finish before panning the map!
                    time.sleep(0.55)
                cam_dy, p_dir = _pan_map_for_country(hud_url, ny, cam_dy)
                if p_dir is not None:
                    last_pan_dir = p_dir
                nx_adj = max(0.02, min(0.98, nx + cam_dx))
                ny_adj = max(0.08, min(0.77, ny + cam_dy))
                # Pre-click legality guard for USSR remove-US events (#7 Socialist Governments,
                # #28 Suez Crisis, #56 Muslim Revolution, #88 Marine Barracks Bombing, #99 Pershing II):
                # verify on the live Steam frame that the target country truly has US influence > 0!
                if burst_rcid in (7, 28, 56, 88, 99) and (0.105 <= ny_adj <= 0.755):
                    f_rm_u = _capture_raw(hud_url) if p_dir is not None else frame
                    if f_rm_u is not None:
                        u_rm, r_rm = read_single_country_tile(perceptor, f_rm_u, nx_adj, ny_adj, int(cid_s))
                        if u_rm <= 0:
                            print(
                                f"[vs_ai_ussr] Remove-US target #{cid_s} ({prop['target_country_name']}) has 0 US influence on Steam ({u_rm}/{r_rm}) -> syncing & re-querying model!",
                                flush=True,
                            )
                            _req(f"{engine_url}/sync_board_countries", {"countries": {cid_s: [u_rm, r_rm]}})
                            waits = 0
                            break
                n_clicks = max(1, int(prop.get("click_count", 1)))
                win_p = (1.0 - float(prop.get("us_win_prob", 0.5))) * 100.0
                print(
                    f"[vs_ai_ussr] [USSR T{prop['turn']} AR{prop['ar']}] {prop['action_name']} "
                    f"(x{n_clicks}, dx={cam_dx:+.3f}, dy={cam_dy:+.3f}) -> ({nx_adj:.3f},{ny_adj:.3f}) | USSR win {win_p:.1f}%",
                    flush=True,
                )
                for ci in range(n_clicks):
                    if ci > 0:
                        time.sleep(0.22)
                    _req(f"{hud_url}/api/click_norm", {"nx": nx_adj, "ny": ny_adj, "label": prop["action_name"]})
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                last_cid = cid_s
                steps += 1
                burst += 1
                sh_next = _req(f"{engine_url}/summary")
                # Break out of burst whenever the resolving card, event stage, phase, or AR changes
                # (e.g. Headline COMECON -> Suez Crisis, or De-Stalinization Stage 0 -> Stage 1) so
                # Playdek's 'Commit Your Decision' is clicked between back-to-back USSR map prompts!
                if (
                    sh_next.get("waiting_for_die")
                    or sh_next.get("decision_player") != "USSR"
                    or int(sh_next.get("resolving_card_id") or 0) != burst_rcid
                    or int(sh_next.get("event_stage") or 0) != burst_stage
                    or str(sh_next.get("phase") or "") != burst_phase
                    or int(sh_next.get("ar", 0)) != burst_ar
                ):
                    break
                prop = _req(f"{engine_url}/propose_action")["proposal"]

            if last_pan_dir is not None:
                _restore_map_pan(hud_url, last_pan_dir)
            waits = 0
            time.sleep(0.35)
            continue

        # 8D. CONFIRM_DONE / PASS
        if intent == "confirm_done":
            done_items = ocr_roi(perceptor, frame, [0.75, 0.65, 0.99, 0.79])
            # Guard against spurious AR PASS when shadow drifted and USSR still holds a playable card,
            # while NEVER looping when USSR genuinely has 0 playable cards (Playdek shows bottom-right 'Pass')!
            if (
                shadow.get("phase") == "ACTION_ROUND"
                and shadow.get("decision_type") == "SELECT_CARD"
                and "playyouraction" in top_flat
            ):
                pass_tray_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])])
                china_playable_now = (
                    str(shadow.get("china_card_holder") or "").upper() == "USSR"
                    and bool(shadow.get("china_card_playable", False))
                )
                has_playable_card = any(
                    int(c["card_id"]) != 6 or china_playable_now for c in pass_tray_cards
                )
                if _should_reimport_before_ar_pass(
                    shadow,
                    top_flat,
                    done_items,
                    last_pass_reimport_key,
                    has_playable_hand_card=has_playable_card,
                ):
                    last_pass_reimport_key = (int(shadow["turn"]), int(shadow.get("ar", 0)))
                    print(
                        f"[vs_ai_ussr] Shadow proposed AR{shadow['ar']} PASS (0 cards) while Steam prompts '{top_txt[:45]}' -> re-importing live USSR hand (once for T{shadow['turn']} AR{shadow['ar']})!",
                        flush=True,
                    )
                    import_live_steam_state(
                        hud_url,
                        engine_url,
                        allow_turn_regression=False,
                        full_scan=False,
                        my_side="USSR",
                    )
                    waits = 0
                    time.sleep(0.5)
                    continue
            rcid_done = int(shadow.get("resolving_card_id") or 0)
            done_kws = (
                "donotdiscard",
                "donot",
                "endrealign",
                "return",
                "done",
                "decline",
                "skip",
                "pass",
                "cancel",
                "continue",
                "finish",
                "stop",
                "end",
            )
            if rcid_done == 108:
                done_kws = ("donotdiscard", "discard", "donot", "return", "done", "confirm", "continue", "finish")
            elif rcid_done == 67:
                done_kws = ("returnit", "returncard", "return", "done", "decline", "skip", "pass")
            done_hit = next(
                (
                    cxy
                    for t, _, cxy in done_items
                    if float(cxy[0]) >= 0.84
                    and any(k in re.sub(r"[^a-z]", "", t.lower()) for k in done_kws)
                ),
                None,
            )
            if done_hit is None and has_center_card_preview(frame) and rcid_done != 108:
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview Before USSR Confirm Done"})
                time.sleep(0.45)
                f_dn = _capture_raw(hud_url)
                if f_dn is not None:
                    frame = f_dn
                    done_items = ocr_roi(perceptor, frame, [0.75, 0.65, 0.99, 0.79])
                    done_hit = next(
                        (
                            cxy
                            for t, _, cxy in done_items
                            if float(cxy[0]) >= 0.84
                            and any(k in re.sub(r"[^a-z]", "", t.lower()) for k in done_kws)
                        ),
                        None,
                    )
            has_right_confirm = has_modal_confirm_circle(frame)
            has_bottom_btn = _has_colored_continue_btn(frame)
            # Match-18 T9 AR5 regression: Playdek does NOT allow passing with 0 realignments spent after
            # choosing `Realignment Rolls` (`Attempt Realignment in N Countries` shows NO Pass button and
            # NO confirm circle!). Pick a live glowing legal country instead of clicking empty (0.960, 0.420)!
            if done_hit is None and not has_right_confirm and not has_bottom_btn and "realign" in top_flat:
                legal_re = _req(f"{engine_url}/legal_actions")["actions"]
                c_acts_re = [a for a in legal_re if a.get("ui_intent") == "country" and a.get("target_country_id") is not None]
                if c_acts_re:
                    c_dx_re, c_dy_re = detect_camera_offset(frame)
                    glow_re = set(_find_glowing_with_dy(frame, countries, c_dy_re))
                    pick_re = next((a for a in c_acts_re if int(a["target_country_id"]) in glow_re), c_acts_re[0])
                    cid_re = int(pick_re["target_country_id"])
                    if str(cid_re) in countries:
                        rx_re, ry_re = countries[str(cid_re)]
                        c_dy_re, p_re = _pan_map_for_country(hud_url, ry_re, c_dy_re)
                        nx_re = max(0.02, min(0.98, rx_re + c_dx_re))
                        ny_re = max(0.08, min(0.77, ry_re + c_dy_re))
                        print(
                            f"[vs_ai_ussr] Playdek Realignment has no Pass button -> rolling on {pick_re['action_name']} ({nx_re:.3f},{ny_re:.3f}) instead of Confirm Done!",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": nx_re, "ny": ny_re, "label": f"Force Realign {pick_re['action_name']}"})
                        _req(f"{engine_url}/commit_action", {"flat_action_id": pick_re["flat_action_id"]})
                        if p_re is not None:
                            _restore_map_pan(hud_url, p_re)
                        steps += 1
                        waits = 0
                        time.sleep(0.75)
                        continue
            if done_hit is None and not has_right_confirm and not has_bottom_btn and waits < 3:
                waits += 1
                time.sleep(0.45)
                continue
            if done_hit is not None:
                tx, ty = float(done_hit[0]), float(done_hit[1])
            elif has_bottom_btn and not has_right_confirm:
                tx, ty = (0.936, 0.727)
            elif has_right_confirm or "commit" in top_flat or "done" in top_flat:
                tx, ty = find_modal_confirm_xy(frame)
            else:
                tx, ty = (0.960, 0.420)
            print(f"[vs_ai_ussr] [USSR T{prop['turn']} AR{prop['ar']}] Confirm Done -> ({tx:.3f},{ty:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": tx, "ny": ty, "label": "USSR Confirm Done"})
            # Mirror US Match 172308 T9 AR5/AR6 fix: when USSR has 0 legal >=2-Op cards under Bear Trap (#44),
            # Steam requires TWO clicks on the right checkmark: 1st = Skip Trap, 2nd = 'Commit Your Decision'!
            _is_zero_card_trap_pass_u = (
                rcid_done == 0
                and str(shadow.get("phase") or "").upper() == "ACTION_ROUND"
                and str(shadow.get("decision_type") or "").upper() == "SELECT_CARD"
                and "BEAR_TRAP_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}
            )
            if _is_zero_card_trap_pass_u:
                time.sleep(0.55)
                f_trap_u = _capture_raw(hud_url)
                if f_trap_u is not None:
                    top_tu = re.sub(
                        r"[^a-z]",
                        "",
                        " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_trap_u, [0.22, 0.06, 0.78, 0.14])),
                    )
                    if "commit" in top_tu or has_modal_confirm_circle(f_trap_u) or _has_glowing_right_circle(f_trap_u):
                        cx_tu, cy_tu = find_modal_confirm_xy(f_trap_u) if has_modal_confirm_circle(f_trap_u) else (0.960, 0.420)
                        print(f"[vs_ai_ussr] Bear Trap zero-card PASS follow-up 'Commit Your Decision' -> ({cx_tu:.3f}, {cy_tu:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": cx_tu, "ny": cy_tu, "label": "Commit Bear Trap Skip"})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.65)
            continue

        # 8E. BRANCH / DEFCON / REGION
        if intent in ("branch", "defcon", "region"):
            sem = str(prop.get("semantic_button", ""))
            choice_items = ocr_roi(perceptor, frame, [0.16, 0.20, 0.98, 0.76])
            btn_hit = match_event_choice_button(choice_items, sem, current_defcon=int(shadow.get("defcon", 5)))
            if btn_hit is not None:
                lbl, cxy = btn_hit
                print(f"[vs_ai_ussr] [USSR T{prop['turn']} AR{prop['ar']}] {prop['action_name']} -> '{lbl}' {cxy}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": float(cxy[0]), "ny": float(cxy[1]), "label": f"USSR {sem}"})
                if intent == "defcon":
                    # Playdek's 'SET DEFCON' (#46 How I Learned to Stop Worrying) dialog requires TWO confirmations
                    # after highlighting the target DEFCON digit: inner checkmark (~0.878 at 16:10) AND outer
                    # glowing Commit checkmark at (0.964, 0.420)!
                    time.sleep(0.45)
                    h_d, w_d = frame.shape[:2]
                    cx_d = round(0.5 + (0.954 - 0.5) * min(1.0, (4.0 / 3.0) / max(float(w_d) / float(h_d), 0.5)), 4)
                    print(f"[vs_ai_ussr] Confirming SET DEFCON dialog checkmark -> ({cx_d:.3f}, 0.420)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": cx_d, "ny": 0.420, "label": f"USSR Confirm SetDEFCON {lbl}"})
                    time.sleep(0.50)
                    f_def = _capture_raw(hud_url)
                    if f_def is not None and _has_glowing_right_circle(f_def):
                        print("[vs_ai_ussr] Confirming SET DEFCON outer glowing commit -> (0.964, 0.420)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.964, "ny": 0.420, "label": f"USSR Commit SetDEFCON {lbl}"})
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                time.sleep(0.7)
                continue
            waits += 1
            time.sleep(0.5)
            continue

        # Fallback
        print(f"[vs_ai_ussr] Unhandled intent {intent} ({prop['action_name']}) -> committing", flush=True)
        _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
        steps += 1
        time.sleep(0.5)

    print(f"[vs_ai_ussr] Reached max_steps={max_steps} (steps={steps}).", flush=True)
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Play USSR (AlphaStruggle) vs Steam Twilight Struggle AI (US)")
    p.add_argument("--hud-url", default="http://127.0.0.1:8770")
    p.add_argument("--engine-url", default="http://127.0.0.1:8771")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--profile", type=str, default=None, help="Optional explicit steam_layout_*.json path")
    args = p.parse_args()
    try:
        completed = run_ussr_vs_steam_ai(args.hud_url, args.engine_url, args.max_steps, profile_path=args.profile)
    except _ClientCrashedError as exc:
        print(f"[vs_ai_ussr] Client crashed/exited: {exc}", flush=True)
        raise SystemExit(3)
    except _WindowUnfocusedError as exc:
        print(f"[vs_ai_ussr] Pausing cleanly: {exc}", flush=True)
        raise SystemExit(2)
    raise SystemExit(0 if completed else 1)


if __name__ == "__main__":
    main()
