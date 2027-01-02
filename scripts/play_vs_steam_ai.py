#!/usr/bin/env python3
"""Autonomous US (AlphaStruggle / 1573 Elo DeepStruggle) vs Steam Built-in AI (USSR) Driver.

Plays as US against Playdek's built-in offline USSR AI in Steam Twilight Struggle:
- Reads live Top-HUD VP, DEFCON, Turn, AR, and active side every loop and syncs VP/DEFCON
  to the C++20 shadow engine so minor Game-Log replay drifts never trigger false early endings.
- Handles all Playdek event modals & prompts (DEFCON Change, View Opponent Hand, Coup/War/
  Realignment/Space/Scoring/Olympic/Summit/Trap modals, floating 1-or-2 event cards, branch/
  DEFCON/region choices, in-event discards, and opponent-triggered US interrupts).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.perception import ScreenPerceptor, match_card_title, parse_die_rolls_from_text
from alpha_struggle.steam_bridge.playdek_menu import classify_playdek_screen
from alpha_struggle.steam_bridge.playdek_ui import (
    classify_playdek_modal,
    count_playdek_die_pips,
    count_two_playdek_dice,
    detect_active_effect_icon_slots,
    detect_camera_dy,
    detect_camera_offset,
    detect_defcon_from_top_bar,
    extract_prompt_count,
    find_floating_event_card_xy,
    find_glowing_countries,
    find_modal_confirm_xy,
    get_event_candidate_countries,
    has_center_card_preview,
    has_modal_confirm_circle,
    has_olympic_choice_buttons,
    has_zoomed_scoring_card_overlay,
    is_map_influence_prompt,
    is_player_hand_tab_active,
    match_event_choice_button,
    ocr_roi,
    parse_effect_card_popup,
    read_floating_event_card,
    read_top_hud,
)
from alpha_struggle.steam_bridge.shadow_sync import CARDS_BY_ID, COUNTRIES_BY_ID
from scripts.import_steam_state import (
    import_live_steam_state,
    read_board_countries_from_frame,
    read_china_card_and_hand_counts,
    read_single_country_tile,
)
from scripts.auto_play_steam import (
    SCORING_CARD_IDS,
    _dedup_cards,
    _has_colored_continue_btn,
    _has_glowing_right_circle,
    _has_right_action_menu,
    _match_right_button,
)


class _WindowUnfocusedError(RuntimeError):
    """Raised when Twilight Struggle repeatedly loses focus or fails capture while still open."""


class _ClientCrashedError(RuntimeError):
    """Raised when the Twilight Struggle client window/process has genuinely exited/crashed (exit code 3)."""


_FOCUS_ABORT_STREAK = 0


def _req(url: str, body: dict[str, Any] | None = None, method: str = "POST") -> Any:
    global _FOCUS_ABORT_STREAK
    data = json.dumps(body).encode("utf-8") if body is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    last_exc: Exception | None = None
    for _attempt in range(6):
        try:
            r = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(r, timeout=30) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                if url.endswith(("/api/click_norm", "/api/drag_norm")) and isinstance(res, dict):
                    if res.get("error") == "pyautogui_failsafe":
                        raise _WindowUnfocusedError("PyAutoGUI fail-safe triggered (mouse moved to screen corner)")
                    aborted = (res.get("event") or {}).get("aborted")
                    if aborted in ("target_window_not_focused", "desktop_locked"):
                        _FOCUS_ABORT_STREAK += 1
                        if _FOCUS_ABORT_STREAK >= 3:
                            if aborted == "desktop_locked":
                                raise _WindowUnfocusedError("Windows desktop is locked — unlock screen to resume (desktop_locked)")
                            raise _WindowUnfocusedError("Twilight Struggle window not focused or closed (target_window_not_focused)")
                    else:
                        _FOCUS_ABORT_STREAK = 0
                return res
        except _WindowUnfocusedError:
            raise
        except Exception as exc:
            last_exc = exc
            time.sleep(1.2)
    assert last_exc is not None
    raise last_exc


def _capture_raw(hud_url: str) -> np.ndarray | None:
    cap = _req(f"{hud_url}/api/capture")
    if isinstance(cap, dict) and not cap.get("ok", True):
        return None
    with urllib.request.urlopen(f"{hud_url}/api/raw_frame.jpg", timeout=15) as resp:
        raw = resp.read()
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


# Build fuzzy country name lookup (handles Playdek abbreviations like "E. Germany", "W. Germany", "S. Korea", "U.K.")
_COUNTRY_ALIASES: dict[str, int] = {}
for _cid, _meta in COUNTRIES_BY_ID.items():
    _nm = str(_meta["name"]).lower()
    _COUNTRY_ALIASES[_nm] = _cid
    _COUNTRY_ALIASES[re.sub(r"[^a-z0-9]", "", _nm)] = _cid
_COUNTRY_ALIASES.update(
    {
        "e germany": 14,
        "egermany": 14,
        "w germany": 7,
        "wgermany": 7,
        "uk": 1,
        "united kingdom": 1,
        "s korea": 44,
        "skorea": 44,
        "n korea": 43,
        "nkorea": 43,
        "se african states": 61,
        "seafricanstates": 61,
        "w african states": 49,
        "wafricanstates": 49,
        "saharan states": 50,
        "saharanstates": 50,
        "dominican rep": 73,
        "dominicanrep": 73,
        "iraq": 24,
        "irag": 24,
        "lrag": 24,
        "lraq": 24,
        "spain portugal": 9,
        "spainportugal": 9,
        "laos cambodia": 35,
        "laoscambodia": 35,
        "saharan": 50,
        "saharanstates": 50,
        "w african states": 49,
        "wafricanstates": 49,
    }
)

_AMBIGUOUS_COUNTRY_FRAGMENTS: frozenset[str] = frozenset(
    {
        "states",
        "state",
        "african",
        "africanstates",
        "republic",
        "korea",
        "germany",
        "america",
        "africa",
        "south",
        "north",
        "west",
        "east",
        "central",
    }
)


def match_country_name(raw_text: str) -> int | None:
    s = re.sub(r"[^a-z0-9\s]", " ", raw_text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    sflat = s.replace(" ", "")
    if not sflat or sflat in _AMBIGUOUS_COUNTRY_FRAGMENTS:
        return None
    if s in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[s]
    if sflat in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[sflat]
    best_cid: int | None = None
    best_score = 0.0
    for cid, meta in COUNTRIES_BY_ID.items():
        cn = re.sub(r"[^a-z0-9]", "", str(meta["name"]).lower())
        sc = SequenceMatcher(None, sflat, cn).ratio()
        if sc > best_score:
            best_score = sc
            best_cid = cid
    return best_cid if best_score >= 0.72 else None


_EXACT_SHORT_CARDS: dict[str, int] = {
    "che": 107,
    "nato": 21,
    "opec": 61,
    "fidel": 8,
    "suez": 28,
}


def _era_excluded_card_ids(turn: int) -> set[int]:
    """Return card IDs that cannot physically exist in the Twilight Struggle deck on `turn`
    (no Middle/Late War cards on T1-T3; no Late War cards on T4-T7)."""
    t = int(turn)
    if t <= 3:
        return {cid for cid, meta in CARDS_BY_ID.items() if str(meta.get("age", "")).lower() != "early war"}
    if t <= 7:
        return {cid for cid, meta in CARDS_BY_ID.items() if str(meta.get("age", "")).lower() == "late war"}
    return set()


def _safe_match_card(
    text: str,
    min_score: float = 0.76,
    excluded_ids: set[int] | None = None,
) -> tuple[int, str, float] | None:
    """Match a card title while blocking map labels, short truncated OCR fragments, and cards held by US."""
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    if not flat:
        return None
    if len(flat) < 5:
        if flat not in _EXACT_SHORT_CARDS:
            return None
        cid_short = _EXACT_SHORT_CARDS[flat]
        if excluded_ids and cid_short in excluded_ids:
            return None
        return (cid_short, CARDS_BY_ID[cid_short]["name"], 1.0)
    m = match_card_title(text, min_score=min_score)
    if m is None:
        return None
    if excluded_ids and m[0] in excluded_ids:
        return None
    if m[0] in SCORING_CARD_IDS and not ("scoring" in flat or re.search(r"sco(?:r(?:i(?:n(?:g)?)?)?)?$", flat)):
        return None
    return m


def _match_card_from_ocr_boxes(
    ocr_items: list[tuple[str, float, list[float]]],
    *,
    min_score: float = 0.72,
    excluded_ids: set[int] | None = None,
) -> tuple[int, str, float] | None:
    """Match a Playdek card title from OCR boxes using filtered 1/2/3-line windows before joined fallback."""
    _skip = (
        "earlywar",
        "midwar",
        "latewar",
        "optionalcard",
        "resultsummary",
        "resultpreview",
        "targetsummary",
        "militarycoup",
        "spacerace",
        "realignment",
        "coupdefense",
    )
    clean_lines: list[str] = []
    for t, _sc, _cxy in ocr_items:
        s = t.strip()
        if not s or len(s) > 48:
            continue
        sf = re.sub(r"[^a-z]", "", s.lower())
        if not sf or any(b in sf for b in _skip):
            continue
        clean_lines.append(s)
    for ln in clean_lines:
        m_ln = _safe_match_card(ln, min_score=max(min_score, 0.76), excluded_ids=excluded_ids)
        if m_ln is not None:
            return m_ln
    for win in (2, 3):
        for idx in range(max(0, len(clean_lines) - win + 1)):
            jw = " ".join(clean_lines[idx : idx + win])
            if len(jw) > 64:
                continue
            m_w = _safe_match_card(jw, min_score=min_score, excluded_ids=excluded_ids)
            if m_w is not None:
                return m_w
    joined = " ".join(clean_lines or [t for t, _, _ in ocr_items])
    return _safe_match_card(joined, min_score=min(min_score, 0.68), excluded_ids=excluded_ids)


def _read_grain_sales_stolen_card(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    us_hand_ids: set[int] | None = None,
    pending_op_card_id: int = 0,
    top_txt: str = "",
) -> int | None:
    """Identify the real USSR card drawn by Playdek for Grain Sales to Soviets (#67).

    Scans the full card-display region [0.16..0.82, 0.12..0.62] (covers centered previews, left-shifted
    cards beside the right action menu, and dialog previews) using 1/2/3-line sliding windows so card
    titles below the artwork (y~0.34..0.46) are matched cleanly without body-text dilution, then falls
    back to the lower-right floating card dock and top-bar prompt text.
    """
    excluded = (set(us_hand_ids or set()) - {int(pending_op_card_id or 0)}) | {6, 67}
    _boilerplate = (
        "earlywar",
        "midwar",
        "latewar",
        "optionalcard",
        "playevent",
        "placeinfluence",
        "coupattempt",
        "realignment",
        "spacerace",
        "returnit",
        "conductoperations",
        "resolveevent",
        "selectuse",
        "commityourdecision",
    )

    _map_country_noise = {
        "france",
        "pakistan",
        "israel",
        "egypt",
        "india",
        "panama",
        "cuba",
        "vietnam",
        "korea",
        "nkorea",
        "skorea",
        "northkorea",
        "southkorea",
        "egermany",
        "wgermany",
        "eastgermany",
        "westgermany",
        "poland",
        "austria",
        "italy",
        "greece",
        "turkey",
        "iran",
        "iraq",
        "syria",
        "libya",
        "japan",
        "taiwan",
        "burma",
        "thailand",
        "malaysia",
        "indonesia",
        "australia",
        "mexico",
        "brazil",
        "argentina",
        "chile",
        "venezuela",
        "colombia",
        "nigeria",
        "zaire",
        "angola",
        "southafrica",
        "europe",
        "asia",
        "africa",
        "southamerica",
        "centralamerica",
        "middleeast",
        "southeastasia",
    }

    def _match_lines_window(ocr_items: list[tuple[str, float, list[float]]]) -> int | None:
        clean_lines: list[str] = []
        for t, _sc, _cxy in ocr_items:
            s = t.strip()
            if not s or len(s) > 48:
                continue
            sf = re.sub(r"[^a-z]", "", s.lower())
            if not sf or sf in _map_country_noise or any(b in sf for b in _boilerplate):
                continue
            clean_lines.append(s)
        # Try exact/single-line title match first, then 2-line and 3-line adjacent windows (handles wrapped titles!)
        for ln in clean_lines:
            m_ln = _safe_match_card(ln, min_score=0.78, excluded_ids=excluded)
            if m_ln is not None:
                return int(m_ln[0])
        for win in (2, 3):
            for idx in range(max(0, len(clean_lines) - win + 1)):
                joined_w = " ".join(clean_lines[idx : idx + win])
                if len(joined_w) > 64:
                    continue
                m_w = _safe_match_card(joined_w, min_score=0.76, excluded_ids=excluded)
                if m_w is not None:
                    return int(m_w[0])
        return None

    # 1. Top bar prompt text ("Play Central America Scoring?" / "Play <Card>?") — most authoritative, zero map noise!
    if top_txt:
        m_q = re.search(r"\bplay\s+([a-z0-9\s\-\'\"\/\*\.]{3,48}?)\s*\?", top_txt, re.IGNORECASE)
        if m_q:
            m_top_q = _safe_match_card(m_q.group(1).strip(), min_score=0.76, excluded_ids=excluded)
            if m_top_q is not None:
                return int(m_top_q[0])
        m_top = _safe_match_card(top_txt, min_score=0.80, excluded_ids=excluded)
        if m_top is not None:
            return int(m_top[0])
    # 2. Lower-right floating event card dock (handles stacked Grain Sales + stolen card cleanly!)
    gs_fl = read_floating_event_card(perceptor, frame)
    if gs_fl is not None and int(gs_fl[0]) not in excluded:
        return int(gs_fl[0])
    # 3. Centered / left-shifted card preview ONLY when a card preview overlay is actually present
    #    (either has_center_card_preview or an explicit card header like EARLY/MID/LATE WAR).
    #    Scan the TIGHT center card preview box [0.34..0.68, 0.12..0.62] FIRST so surrounding world-map
    #    labels ('France' -> #17, 'Pakistan' -> #24, 'Eastern Europe' -> #29) can never hijack the preview!
    has_preview = has_center_card_preview(frame)
    _hdr_keys = ("earlywar", "midwar", "latewar", "optionalcard", "maynotbe", "notbeheld", "notbehelo")
    if has_preview:
        c_tight = ocr_roi(perceptor, frame, [0.34, 0.12, 0.68, 0.62])
        hit_tight = _match_lines_window(c_tight)
        if hit_tight is not None:
            return hit_tight
    roi_gs = [0.16, 0.12, 0.82, 0.62] if has_preview else [0.22, 0.12, 0.72, 0.60]
    c_gs = ocr_roi(perceptor, frame, roi_gs)
    if has_preview or any(
        k in re.sub(r"[^a-z]", "", t.lower())
        for t, _, _ in c_gs
        for k in _hdr_keys
    ):
        hit_c = _match_lines_window(c_gs)
        if hit_c is not None:
            return hit_c
    return None


def _classify_us_die_panel(die_texts: list[str], top_txt: str = "") -> str:
    """Classify Playdek's right-hand die panel OCR text into 'preview', 'result', or 'unknown'.

    Always checked BEFORE reading OpenCV die pips so a blue/red Asia map tile or unrolled
    Result Preview screen can NEVER prematurely commit a fake die=1 before clicking Roll.
    """
    die_joined = " ".join(str(t).lower() for t in (die_texts or []))
    die_flat = re.sub(r"[^a-z]", "", die_joined)
    top_low = str(top_txt or "").lower()
    # Explicit Playdek preview headers ('Result Preview', 'Operations Summary', 'Roll Die', etc.) MUST win
    # over words like 'Victory' or 'Success' that appear inside War Event preview rules ('Victory on 4-6',
    # '+2 Victory Points') — otherwise US commits a fake die=6 on the Preview screen before rolling!
    has_explicit_preview = (
        any(
            k in die_flat
            for k in (
                "resultpreview",
                "operationssummary",
                "coupdefense",
                "realignmentpreview",
                "rolldie",
                "rolldice",
                "attemptspace",
            )
        )
        or "roll" in top_low
    )
    if has_explicit_preview and "resultsummary" not in die_flat:
        return "preview"
    # Strip preview/rules phrases like 'Victory Points' / 'Victory on' before checking result keywords
    die_res_flat = re.sub(r"victory(?:points?|on)", "", die_flat)
    has_result = any(
        k in die_res_flat
        for k in (
            "resultsummary",
            "success",
            "failed",
            "failure",
            "victory",
            "defeat",
            "wins",
            "nochange",
            "escaped",
            "remains",
        )
    )
    if has_result:
        return "result"
    return "unknown"


def _is_own_just_played_card_modal(
    shadow: dict[str, Any],
    modal_kind: str,
    modal_card_id: int | None,
    hud_active_side: str | None = None,
    own_side: str = "US",
) -> tuple[bool, int | None]:
    """Return (True, last_sel_cid) when a visible result modal belongs to own_side's just-played card.

    Scans the full shadow history backwards (not just history[-5:]) so multi-step ResolveEventFirst
    plays (e.g. #11 Korean War -> EVENT -> WAR_EVENT -> OpMode COUP -> PointNode -> Roll COUP,
    which takes 6+ history entries) are NEVER misattributed to the opponent on the next AR!
    """
    if shadow.get("waiting_for_die") is not None or shadow.get("decision_type") != "SELECT_CARD":
        return False, None
    last_sel_side: str | None = None
    last_sel_cid: int | None = None
    for rec in reversed(shadow.get("history", [])):
        m_sel = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
        if m_sel:
            last_sel_side = str(rec.get("side", ""))
            last_sel_cid = int(m_sel.group(1))
            break
    if last_sel_side != own_side:
        return False, last_sel_cid
    if (modal_card_id is not None and int(modal_card_id) == last_sel_cid) or (
        modal_kind == "space_result" and hud_active_side == own_side
    ):
        return True, last_sel_cid
    return False, last_sel_cid


_PENDING_DEFCON_JUMP: int | None = None
_PENDING_VP_JUMP: int | None = None
_PENDING_VP_DELTA: int | None = None
_PENDING_VP_JUMP_COUNT: int = 0


def _sync_live_hud_scalars(
    engine_url: str,
    hud: dict[str, Any],
    shadow: dict[str, Any],
    my_side: str = "US",
) -> None:
    """Sync live Steam top-HUD VP and DEFCON into shadow engine whenever they diverge."""
    global _PENDING_DEFCON_JUMP, _PENDING_VP_JUMP, _PENDING_VP_DELTA, _PENDING_VP_JUMP_COUNT
    my_side_u = str(my_side or "US").upper()
    opp_side_u = "USSR" if my_side_u == "US" else "US"
    # Never prematurely sync VP/DEFCON while shadow awaits opponent's card replay, ANY pending die roll
    # (TURN_CLEANUP, COUP, WAR_EVENT, etc.), OR an active mid-event prompt (`resolving_card_id != 0`, e.g.
    # Special Relationship #105 awards +2 VP at event entry in ts_engine before Playdek commits the target click!):
    # NOTE: preserve `_PENDING_VP_JUMP` / `_PENDING_VP_DELTA` / `_PENDING_VP_JUMP_COUNT` across AR transitions
    # so a genuine persistent >=6 VP drift (e.g. missed Headline Scoring) isn't starved across 10 ARs when each
    # US turn only stays at `resolving_card_id == 0` for 1 frame before clicking SelectCard!
    if (
        shadow.get("decision_player") == opp_side_u
        or shadow.get("waiting_for_die") is not None
        or int(shadow.get("resolving_card_id") or 0) != 0
        or (
            shadow.get("phase") == "ACTION_ROUND"
            and str(hud.get("active_side") or "").upper() == opp_side_u
        )
    ):
        _PENDING_DEFCON_JUMP = None
        return

    payload: dict[str, Any] = {}
    live_vp = hud.get("vp")
    live_defcon = hud.get("defcon")
    cur_vp = int(shadow.get("vp", 0))
    # Only sync non-terminal values (-19..19, DEFCON 2..5) so a misread digit never terminates the engine
    if live_vp is not None and -19 <= int(live_vp) <= 19 and int(live_vp) != cur_vp:
        lvp = int(live_vp)
        vp_delta = lvp - cur_vp
        # Filter 2-digit VP OCR single-digit drops (4 frames), Playdek's floating red/blue "+1/+2 VP" gain
        # animation covering the scoreboard (4 frames for ANY >=6 VP jump, whether same-sign like -8 -> -1 on
        # Match 25 T9 AR3 USSR Brush War or sign-flipping like +16 -> -1!), AND general >=3 VP single-frame misreads!
        is_single_digit_drop = (
            abs(cur_vp) >= 10
            and (cur_vp * lvp > 0)
            and (abs(cur_vp) - abs(lvp) == 10 or abs(lvp) == abs(cur_vp) // 10)
        )
        is_huge_vp_jump = abs(vp_delta) >= 6
        is_sign_flip = (cur_vp * lvp) < 0
        needed_frames = 4 if (is_single_digit_drop or is_huge_vp_jump or is_sign_flip) else (3 if abs(vp_delta) >= 3 else 1)
        if needed_frames > 1:
            same_pending = (
                _PENDING_VP_JUMP_COUNT > 0
                and _PENDING_VP_JUMP is not None
                and (_PENDING_VP_JUMP == lvp or (_PENDING_VP_DELTA is not None and _PENDING_VP_DELTA == vp_delta))
            )
            if same_pending:
                _PENDING_VP_JUMP_COUNT += 1
                _PENDING_VP_JUMP = lvp
                _PENDING_VP_DELTA = vp_delta
            else:
                _PENDING_VP_JUMP = lvp
                _PENDING_VP_DELTA = vp_delta
                _PENDING_VP_JUMP_COUNT = 1
            if _PENDING_VP_JUMP_COUNT >= needed_frames:
                payload["vp"] = lvp
                _PENDING_VP_JUMP = None
                _PENDING_VP_DELTA = None
                _PENDING_VP_JUMP_COUNT = 0
        else:
            payload["vp"] = lvp
            _PENDING_VP_JUMP = None
            _PENDING_VP_DELTA = None
            _PENDING_VP_JUMP_COUNT = 0
    else:
        _PENDING_VP_JUMP = None
        _PENDING_VP_DELTA = None
        _PENDING_VP_JUMP_COUNT = 0

    cur_defcon = int(shadow.get("defcon", 5))
    # Skip DEFCON sync during End-of-Turn -> Headline transition (Steam still displays Turn N-1's End-of-Turn
    # banner & DEFCON=2 while shadow already auto-advanced Turn N Headline to DEFCON=3, causing 3->2->3 bounces),
    # and while shadow holds a phantom US event substep (e.g. #22 Independent Reds) while Steam already
    # moved on to USSR's AR (prevents dropping DEFCON 4->3 BEFORE replaying USSR's Asia Coup!).
    hud_turn_val = hud.get("turn")
    sh_turn_val = int(shadow.get("turn") or 0)
    skip_defcon_sync = (
        (
            shadow.get("phase") == "HEADLINE"
            and (
                not bool(hud.get("is_headline"))
                or bool(hud.get("is_end_of_turn"))
                or int(hud.get("ar") or 0) >= 6
                or (hud_turn_val is not None and int(hud_turn_val) < sh_turn_val)
                or (
                    shadow.get("decision_type") == "SELECT_CARD"
                    and int(shadow.get("resolving_card_id") or 0) == 0
                    and live_defcon is not None
                    and int(live_defcon) < cur_defcon
                )
            )
        )
        or (
            shadow.get("decision_player") == my_side_u
            and int(shadow.get("resolving_card_id") or 0) != 0
            and (
                str(hud.get("active_side") or "").upper() == opp_side_u
                or (shadow.get("phase") == "HEADLINE" and int(hud.get("ar") or 0) >= 1)
            )
        )
    )
    if (not skip_defcon_sync) and live_defcon is not None and 2 <= int(live_defcon) <= 5 and int(live_defcon) != cur_defcon:
        ld = int(live_defcon)
        # Filter single-frame animation flickers (e.g. DEFCON 2 -> 5 -> 2): require 2 consecutive agreeing frames for >=2 jumps
        if abs(ld - cur_defcon) >= 2 and _PENDING_DEFCON_JUMP != ld:
            _PENDING_DEFCON_JUMP = ld
        else:
            payload["defcon"] = ld
            _PENDING_DEFCON_JUMP = None
    else:
        _PENDING_DEFCON_JUMP = None
    if payload:
        res = _req(f"{engine_url}/sync_scalars", payload)
        if res.get("changed"):
            print(f"[vs_ai] Top-HUD scalar sync -> {res['changed']}", flush=True)


def _pick_legal(engine_url: str, predicate) -> dict[str, Any] | None:
    legal = _req(f"{engine_url}/legal_actions")["actions"]
    for a in legal:
        if predicate(a):
            return a
    return None


def _commit_legal(engine_url: str, predicate, desc: str) -> dict[str, Any] | None:
    hit = _pick_legal(engine_url, predicate)
    if hit is None:
        return None
    rec = _req(f"{engine_url}/commit_action", {"flat_action_id": hit["flat_action_id"]})["record"]
    print(f"[vs_ai] Synced USSR -> {desc}: {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})", flush=True)
    return rec


def _extract_gamelog_exact_vp(lines: list[str]) -> int | None:
    """Extract the final post-move signed VP (+US / -USSR / 0=even) explicitly printed in Playdek's Game Log.

    Handles OCR spacing & line wraps such as:
      - `USgains3VP.ScoreisUS4.` -> +4
      - `USgains1VP.Scoreiseven.` -> 0
      - `['USSRgains3VP.Score isUS', '2.']` -> +2
      - `['USSRgains5VP.ScoreisUSSR', '12.']` -> -12
    Returns None if no valid non-terminal (-19..19) `Score is ...` clause is found.
    """
    if not lines:
        return None
    joined = " ".join(str(ln).strip() for ln in lines if str(ln).strip())
    if not joined:
        return None
    last_vp: int | None = None
    for m in re.finditer(r"score\s*is\s*(even|ussr\s*(\d{1,2})|us\s*(\d{1,2}))\b", joined, flags=re.IGNORECASE):
        tok = m.group(1).lower()
        if tok == "even":
            last_vp = 0
        elif m.group(2) is not None:
            v = int(m.group(2))
            if 1 <= v <= 19:
                last_vp = -v
        elif m.group(3) is not None:
            v = int(m.group(3))
            if 1 <= v <= 19:
                last_vp = v
    return last_vp


def _extract_gamelog_exact_countries(lines: list[str]) -> dict[int, tuple[int, int]]:
    """Extract exact post-move `[us][ussr]` influence pairs explicitly printed in Playdek's Game Log
    (e.g. `USSR+4inNorthKorea[3][7]`, `USSR-1inYugoslavia[O][o]`, or 2-line wrapped `USSR+1inWestGermany` + `[1][1]`).

    Protects freshly Game-Log-verified countries from being downgraded by fuzzy 10x12px map-tile OCR
    (such as misreading red-box yellow `7` in North Korea `3/7` as `6`!).
    """
    out: dict[int, tuple[int, int]] = {}
    joined_lines: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if joined_lines and re.fullmatch(r"[\[\(]\s*[0-9oO]\s*[\]\)]\s*[\[\(]\s*[0-9oO]\s*[\]\)]", s):
            joined_lines[-1] = f"{joined_lines[-1]} {s}"
        else:
            joined_lines.append(s)

    for s in joined_lines:
        m = re.search(
            r"(?:ussr|us)\s*[+\-]\s*\d+\s*in\s*([a-zA-Z\.\-/\s]+?)\s*[\[\(]\s*([0-9oO]{1,2})\s*[\]\)]\s*[\[\(]\s*([0-9oO]{1,2})\s*[\]\)]",
            s,
            re.IGNORECASE,
        )
        if not m:
            continue
        cid = match_country_name(m.group(1).strip())
        if cid is None:
            continue
        u_str = m.group(2).replace("O", "0").replace("o", "0")
        r_str = m.group(3).replace("O", "0").replace("o", "0")
        if u_str.isdigit() and r_str.isdigit():
            out[int(cid)] = (int(u_str), int(r_str))
    return out


def _extract_revealed_ussr_cards_from_gamelog(
    lines: list[str],
    us_hand_ids: set[int] | None = None,
) -> list[int]:
    """Parse revealed USSR hand card IDs from a (possibly scrolled) Game Log entry such as CIA Created*."""
    joined_low = " ".join(lines).lower()
    joined_flat = re.sub(r"[^a-z]", "", joined_low)
    if not any(k in joined_low for k in ("reveal", "cia created", "ciacreated", "ussr hand", "ussrhand")):
        return []
    # Do NOT mistake a 1-card discard pickup (SALT Negotiations* / Star Wars*) or single-card peek
    # ("USSR reveals ABM Treaty") for a full-hand reveal like CIA Created* / Lone Gunman / Aldrich Ames!
    is_explicit_hand_reveal = any(
        k in joined_flat for k in ("ciacreated", "lonegunman", "aldrichames", "ussrhand", "opponenthand", "soviethand")
    )
    if not is_explicit_hand_reveal and any(k in joined_flat for k in ("saltnegotiation", "starwars")):
        return []
    excluded = set(us_hand_ids or set()) | {6, 26, 62}

    # Collect lines after the reveal/hand header until a subsequent Ops/Turn section starts.
    # Playdek prints CIA Created* / Lone Gunman / Aldrich Ames in repeating lines like:
    #   'USSRrevealsSocialist', 'Governments', 'USSRrevealsUN Intervention', 'USSRrevealsEastEuropean', 'Unrest', ...
    # Strip the 'USSR reveals' prefix per entry and append wrapped continuation lines onto the active entry!
    collecting = False
    reveal_entries: list[str] = []
    cand_chunks: list[str] = []
    for ln in lines:
        raw_s = ln.strip()
        low = raw_s.lower()
        flat = re.sub(r"[^a-z0-9]", "", low)
        if not flat:
            continue
        m_rev = re.search(r"(?:ussr|us|opponent)\s*reveals?\s*[:\-]?\s*(.+)", raw_s, re.IGNORECASE)
        if m_rev:
            collecting = True
            after_rev = m_rev.group(1).strip()
            after_flat = re.sub(r"[^a-z]", "", after_rev.lower())
            if after_rev and after_flat not in (
                "hand",
                "cards",
                "theirhand",
                "hishand",
                "opponenthand",
                "ussrhand",
                "soviethand",
                "ushand",
            ):
                reveal_entries.append(after_rev)
            continue
        if not collecting:
            if any(k in flat for k in ("reveals", "revealed", "ussrhand", "opponenthand")):
                collecting = True
                if ":" in raw_s:
                    after = raw_s.split(":", 1)[1].strip()
                    if after:
                        cand_chunks.append(after)
            continue
        if any(k in flat for k in ("placeinfluence", "coup(", "realignment", "spacerace", "us+", "ussr+", "us-", "ussr-", "turn", "event:")):
            break
        if reveal_entries:
            # Wrapped continuation of the current 'USSR reveals <Part1>' line (e.g. 'Governments', 'Unrest', 'Scientist*')
            reveal_entries[-1] = f"{reveal_entries[-1]} {raw_s}".strip()
        else:
            cand_chunks.append(raw_s)

    found: list[int] = []
    seen: set[int] = set()
    if reveal_entries:
        for entry in reveal_entries:
            m_e = _safe_match_card(entry, min_score=0.72, excluded_ids=excluded)
            if m_e is not None and int(m_e[0]) not in seen:
                seen.add(int(m_e[0]))
                found.append(int(m_e[0]))
        if found:
            return found

    if not cand_chunks:
        return []
    # First split comma/semicolon-separated items, plus also check 2-line wrapped titles across adjacent chunks
    tokens: list[str] = []
    for ch in cand_chunks:
        parts = [p.strip() for p in re.split(r"[,;•|]", ch) if p.strip()]
        tokens.extend(parts)

    idx = 0
    while idx < len(tokens):
        matched_cid: int | None = None
        # Try 2-token merge first for wrapped titles (e.g. "South America" + "Scoring", "US/Japan Mutual" + "Defense Pact")
        if idx + 1 < len(tokens):
            m2 = _safe_match_card(f"{tokens[idx]} {tokens[idx + 1]}", min_score=0.80, excluded_ids=excluded)
            m1 = _safe_match_card(tokens[idx], min_score=0.80, excluded_ids=excluded)
            if m2 is not None and (m1 is None or m2[2] > m1[2] + 0.04):
                matched_cid = int(m2[0])
                idx += 2
        if matched_cid is None:
            m1 = _safe_match_card(tokens[idx], min_score=0.76, excluded_ids=excluded)
            if m1 is not None:
                matched_cid = int(m1[0])
            idx += 1
        if matched_cid is not None and matched_cid not in seen:
            seen.add(matched_cid)
            found.append(matched_cid)
    return found


def _merge_scrolled_gamelog_pages(pages: list[list[str]]) -> list[str]:
    """Merge lines OCR'd across top-to-bottom scroll pages of a Playdek Game Log popup without duplicating overlap.

    Uses fuzzy line similarity (>=0.80) so single-character OCR jitter across captures (e.g. 'lraq' vs 'Iraq')
    never causes a non-scrolling short popup to be appended twice!
    """
    from difflib import SequenceMatcher

    def _sim(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        return SequenceMatcher(None, a, b).ratio()

    merged: list[str] = []
    for page in pages:
        clean_page = [ln.strip() for ln in page if ln and ln.strip()]
        if not clean_page:
            continue
        if not merged:
            merged.extend(clean_page)
            continue
        norm_merged = [re.sub(r"[^a-z0-9]", "", s.lower()) for s in merged]
        norm_page = [re.sub(r"[^a-z0-9]", "", s.lower()) for s in clean_page]
        # If the next capture starts with the exact same top header line as page 0 and has no extra tail,
        # the popup is short and did NOT scroll -> skip it completely!
        if len(norm_page) <= len(norm_merged) + 1 and _sim(norm_merged[0], norm_page[0]) >= 0.80:
            matched_cnt = sum(1 for np_ln in norm_page if any(_sim(np_ln, nm_ln) >= 0.80 for nm_ln in norm_merged))
            if matched_cnt >= max(1, len(norm_page) - 1):
                continue
        # Find longest suffix of merged fuzzily matching a prefix of page (typical scroll overlap of 1..5 lines)
        max_ov = min(len(norm_merged), len(norm_page))
        overlap = 0
        for k in range(max_ov, 0, -1):
            if all(_sim(norm_merged[-k + j], norm_page[j]) >= 0.80 for j in range(k)):
                overlap = k
                break
        if overlap > 0:
            merged.extend(clean_page[overlap:])
        else:
            # Fallback: skip lines fuzzily matching any of the last 8 lines of merged
            recent = list(norm_merged[-8:])
            for raw_ln, n_ln in zip(clean_page, norm_page):
                if n_ln and not any(_sim(n_ln, r) >= 0.80 for r in recent):
                    merged.append(raw_ln)
                    recent.append(n_ln)
    return merged


def _extract_paired_card_from_gamelog(lines: list[str], excluded_ids: set[int]) -> int | None:
    """Extract the secondary/paired card from a multi-card Game Log (e.g. UN Intervention -> 'USSRplaysNORAD*',
    or SALT Negotiations* -> 'USSRrevealsABMTreaty')."""
    for ln in lines:
        low_ln = ln.strip().lower()
        m_kw = re.search(r"(?:plays|discards?|returns?|reveals?|takes?)\s*(.+)$", low_ln)
        if m_kw:
            cand = m_kw.group(1).strip()
            m = _safe_match_card(cand, min_score=0.72, excluded_ids=excluded_ids)
            if m is not None:
                return int(m[0])
    for ln in lines:
        if "turn " in ln.lower() and ("ar" in ln.lower() or "headline" in ln.lower()):
            continue
        m = _safe_match_card(ln, min_score=0.76, excluded_ids=excluded_ids)
        if m is not None:
            return int(m[0])
    return None


def _confirm_btn_matches_card(btn_text: str, expected_cid: int) -> bool:
    """Verify Playdek's right-hand discard/event confirm button (e.g. 'RecoverSpecial Relationship',
    'Copy The Voice of America') actually matches `expected_cid` before clicking Confirm!

    Prevents inertia-scroll clicks in SALT Negotiations / Star Wars from confirming the wrong
    adjacent card and silently desyncing US's hand vs shadow engine.
    """
    raw = str(btn_text or "").strip()
    if not raw:
        return True
    stripped = re.sub(
        r"^\s*(?:recover|copy|play|discard|select|choose|return|reveal|trigger|use|headline)\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()
    flat = re.sub(r"[^a-z0-9]", "", stripped.lower())
    # Generic buttons without a card title (e.g. "Confirm", "Continue", "OK") are allowed
    if len(flat) < 4 or flat in ("confirm", "continue", "done", "accept", "yes", "ok"):
        return True
    exp_name = str(CARDS_BY_ID.get(int(expected_cid), {}).get("name", ""))
    exp_flat = re.sub(r"[^a-z0-9]", "", exp_name.lower())
    if exp_flat and (flat in exp_flat or exp_flat in flat):
        return True
    m = _safe_match_card(stripped, min_score=0.68)
    if m is not None:
        return int(m[0]) == int(expected_cid)
    return True


def _extract_ussr_headline_card(lines: list[str], excluded_ids: set[int]) -> int | None:
    """Extract USSR's Headline card from Playdek's Headline Game Log, handling wrapped 2-line titles
    (e.g. ['RHeadlinesCaptured Nazi', 'itist*']) and ignoring CIA Created 'reveals...' lines."""
    # Pass 1: explicit USSR Headlines line (handles left-clipped 'USSRHeadlines' / 'SRHeadlines' / 'RHeadlines')
    for idx, ln in enumerate(lines):
        s = ln.strip()
        low_s = re.sub(r"[^a-z]", "", s.lower())
        if low_s.startswith("usheadline") or low_s.startswith("eadlines"):
            continue
        m_hl = re.match(r"^(?:u?s?s?r|sr|r)\s*headlines?\s*(.+)$", s, flags=re.IGNORECASE)
        if not m_hl:
            continue
        head_part = m_hl.group(1).strip()
        # Try 2-line merged title first when the next line looks like a wrapped continuation (not another event/header)
        cands: list[str] = []
        if idx + 1 < len(lines):
            nxt = lines[idx + 1].strip()
            nxt_flat = re.sub(r"[^a-z]", "", nxt.lower())
            if nxt and not any(
                nxt_flat.startswith(p)
                for p in ("usheadline", "ussrheadline", "eadline", "event", "reveal", "ussr+", "ussr-", "us+", "us-", "defcon", "turn")
            ):
                cands.append(f"{head_part} {nxt}")
                cands.append(f"{head_part}{nxt}")
        cands.append(head_part)
        for cand in cands:
            m = _safe_match_card(cand, min_score=0.72, excluded_ids=excluded_ids)
            if m is not None:
                return int(m[0])
        # Playdek's narrow Headline Game Log popup often right-clips long card titles (e.g.
        # 'USSRHeadlinesAfricaSco' -> 'Africa Scoring', 'USSRHeadlinesMiddleEastSc' -> 'Middle East Scoring').
        # When `head_part` uniquely prefixes exactly one non-excluded card name, accept it deterministically.
        head_flat = re.sub(r"[^a-z0-9]", "", head_part.lower())
        if len(head_flat) >= 7:
            prefix_hits = [
                cid_p
                for cid_p, meta_p in CARDS_BY_ID.items()
                if cid_p not in excluded_ids
                and re.sub(r"[^a-z0-9]", "", str(meta_p.get("name", "")).lower()).startswith(head_flat)
            ]
            if len(prefix_hits) == 1:
                return int(prefix_hits[0])

    # Pass 2: fallback for combined Headline tab headers like "Captured Nazi Scientist* & CIA Created*"
    for idx, ln in enumerate(lines):
        s = ln.strip()
        low_s = re.sub(r"[^a-z]", "", s.lower())
        if low_s.startswith("usheadline") or "reveal" in low_s or low_s.startswith("event"):
            continue
        ln_clean = re.sub(r"^(?:u?s?s?r|us|sr|r)?\s*headlines?\s*", "", s, flags=re.IGNORECASE)
        for part in re.split(r"[&+]", ln_clean):
            m = _safe_match_card(part, min_score=0.76, excluded_ids=excluded_ids)
            if m is not None:
                return int(m[0])
    return None


def _detect_un_intervention_for_ussr_modal(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    turn: int,
    ar: int,
    modal_lines: list[str],
    last_ussr_floating_cid: tuple[int, int, int] | None = None,
) -> bool:
    """Detect whether a USSR Coup/Realignment modal showing a US-event card (e.g. #23 Marshall Plan)
    was actually played via #32 UN Intervention (which cancels the US event!).

    Playdek's Coup/Realignment modal only prints the paired Ops card's name, whereas the bottom
    Game Log tab for the current USSR AR already displays 'UN Intervention' as its subtitle.
    """
    if (
        last_ussr_floating_cid is not None
        and last_ussr_floating_cid[0] == int(turn)
        and last_ussr_floating_cid[1] == int(ar)
        and int(last_ussr_floating_cid[2]) == 32
    ):
        return True
    modal_flat = re.sub(r"[^a-z]", "", " ".join(modal_lines).lower())
    if "unintervention" in modal_flat or "unintervent" in modal_flat:
        return True
    if perceptor is None or frame is None:
        return False
    log_tabs = ocr_roi(perceptor, frame, [0.04, 0.935, 0.995, 0.999])
    if not log_tabs:
        return False
    wanted_ar = f"ussrar{ar}"
    wanted_ar_short = f"ssrar{ar}"
    tab_x: float | None = None
    # Pass 1: exact (turn, ar) USSR tab
    for text, _sc, cxy in reversed(log_tabs):
        if float(cxy[1]) >= 0.975:
            continue
        tl = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", text.lower()))
        if wanted_ar in tl or wanted_ar_short in tl:
            m_t = re.search(r"turn(\d+)", tl)
            if m_t and int(m_t.group(1)) != turn:
                continue
            tab_x = float(cxy[0])
            break
    # Pass 2: rightmost USSR AR tab on screen for the same turn
    if tab_x is None:
        ussr_hdrs = [
            float(cxy[0])
            for text, _sc, cxy in log_tabs
            if float(cxy[1]) < 0.975
            and ("ussr" in re.sub(r"[^a-z0-9]", "", text.lower()) or "ssrar" in re.sub(r"[^a-z0-9]", "", text.lower()))
            and f"turn{turn}" in _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", text.lower()))
        ]
        if ussr_hdrs:
            tab_x = max(ussr_hdrs)
    if tab_x is None:
        return False
    sub_flat = re.sub(
        r"[^a-z]",
        "",
        " ".join(
            t for t, _sc, cxy in log_tabs if float(cxy[1]) >= 0.973 and abs(float(cxy[0]) - tab_x) < 0.115
        ).lower(),
    )
    return "unintervention" in sub_flat or "unintervent" in sub_flat


def _preinject_missile_envy_stolen_card(
    engine_url: str,
    shadow: dict[str, Any],
    stolen_cid: int,
    ussr_hl_cid: int | None = None,
) -> bool:
    """Ensure `stolen_cid` is in USSR's shadow hand AND strictly highest-Ops among all non-Headline USSR
    shadow cards (evicting other cards with `ops >= ops(stolen_cid)` when `stolen_ops >= 2`, else `>`)
    so `ts_engine` Missile Envy (#49) deterministically hands US the real stolen card (e.g. #59 Flower Power
    or #77 Ask Not...) with ZERO ties and ZERO fallback!"""
    stolen_ops = int(CARDS_BY_ID.get(int(stolen_cid), {}).get("ops", 3))
    us_ids = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
    cur_ussr = [int(c["id"]) for c in (shadow.get("ussr_hand") or [])]
    cap_ops = (stolen_ops - 1) if stolen_ops >= 2 else stolen_ops
    higher_dummies = [
        c
        for c in cur_ussr
        if c != int(stolen_cid)
        and (ussr_hl_cid is None or c != int(ussr_hl_cid))
        and int(CARDS_BY_ID.get(c, {}).get("ops", 0)) > cap_ops
    ]
    if higher_dummies:
        keep: list[int] = [c for c in cur_ussr if c not in higher_dummies]
        if int(stolen_cid) not in keep:
            keep.append(int(stolen_cid))
        if ussr_hl_cid is not None and int(ussr_hl_cid) not in keep:
            keep.append(int(ussr_hl_cid))
        # Pad evicted >= stolen_ops dummy slots with valid strictly-lower-Ops non-scoring cards so USSR hand size never shrinks
        excl_pad = set(keep) | us_ids | {6, 49} | _era_excluded_card_ids(int(shadow.get("turn", 10)))
        for cand_c in range(1, 111):
            if len(keep) >= len(cur_ussr):
                break
            if cand_c in excl_pad:
                continue
            c_ops = int(CARDS_BY_ID.get(cand_c, {}).get("ops", 0))
            if 1 <= c_ops <= cap_ops:
                keep.append(cand_c)
                excl_pad.add(cand_c)
        _req(
            f"{engine_url}/sync_observed_hand",
            {"side": "USSR", "card_ids": keep, "mark_known": False, "preserve_min_size": False},
        )
        print(
            f"[vs_ai] Capped USSR shadow hand ops <= {cap_ops} (evicted {higher_dummies}) & injected unique max Missile Envy card #{stolen_cid}",
            flush=True,
        )
        return True
    ens_st = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": int(stolen_cid)})
    if ens_st.get("ok", True):
        print(
            f"[vs_ai] Pre-injected Headline Missile Envy stolen card #{stolen_cid} ({CARDS_BY_ID.get(int(stolen_cid), {}).get('name', '?')}) into USSR shadow hand",
            flush=True,
        )
        return True
    return False


def _sync_ussr_from_gamelog_lines(
    engine_url: str,
    lines: list[str],
    shadow: dict[str, Any],
    modal_card_id: int | None = None,
    modal_mode: str | None = None,
    modal_country_id: int | None = None,
    modal_die: int | None = None,
    modal_opp_die: int | None = None,
    live_defcon: int | None = None,
) -> bool:
    """Replay USSR's move into the C++20 shadow engine using parsed Game Log / Modal observations."""
    phase = shadow["phase"]
    joined = "\n".join(lines)
    low = joined.lower()
    if phase == "HEADLINE" and modal_card_id is None and "reshuffle" in re.sub(r"[^a-z]", "", low):
        try:
            res_shuf = _req(f"{engine_url}/sync_reshuffle", {})
            if res_shuf.get("count"):
                print(f"[vs_ai] Headline Game Log *RESHUFFLE* -> cleared {res_shuf['count']} stale DISCARD_PILE cards", flush=True)
        except Exception:
            pass
    us_hand_ids = {int(c["id"]) for c in shadow.get("us_hand", [])}
    had_nato_before = "NATO_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}

    rev_gl_cids = _extract_revealed_ussr_cards_from_gamelog(lines, us_hand_ids=us_hand_ids)

    def _sync_revealed_ussr_hand_safe() -> None:
        if not rev_gl_cids:
            return
        try:
            _req(
                f"{engine_url}/sync_observed_hand",
                {"side": "USSR", "card_ids": rev_gl_cids, "mark_known": True, "preserve_min_size": True},
            )
            rev_names = [CARDS_BY_ID.get(c, {}).get("name", f"#{c}") for c in rev_gl_cids]
            print(f"[vs_ai] Remembered USSR hand from scrolled Game Log ({len(rev_gl_cids)} cards, mark_known=True): {rev_names}", flush=True)
        except Exception:
            pass

    # During ACTION_ROUND, sync revealed cards before replaying; during HEADLINE, commit USSR's Headline card
    # FIRST because Playdek's CIA Created* reveal lists USSR's POST-Headline hand (not pre-Headline)!
    if phase != "HEADLINE":
        _sync_revealed_ussr_hand_safe()

    # Case A: Headline Phase (only when choosing USSR's initial Headline card, NOT inside an active
    # Headline event substep such as SALT Negotiations #43 picking a card from DISCARD_PILE!)
    if phase == "HEADLINE" and shadow["decision_type"] == "SELECT_CARD" and int(shadow.get("resolving_card_id", 0)) == 0:
        us_hl_id = None
        for rec in reversed(shadow.get("history", [])[-4:]):
            m = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
            if m and rec.get("side") == "US":
                us_hl_id = int(m.group(1))
                break
        excluded = set(us_hand_ids) | _era_excluded_card_ids(int(shadow.get("turn", 10)))
        if us_hl_id is not None:
            excluded.add(us_hl_id)
        cid = modal_card_id if (modal_card_id is not None and modal_card_id not in excluded) else None
        if cid is None:
            cid = _extract_ussr_headline_card(lines, excluded_ids=excluded)
        if cid is None:
            print(f"[vs_ai] Could not identify USSR Headline card from lines={lines}", flush=True)
            return False
        # Match 9 T5 Headline regression: when US Headlined #49 Missile Envy and the Headline Game Log
        # reveals the card USSR gave to US (e.g. wrapped 'USSRreveals"AskNotWhat' + 'Your Country..."*' -> #77),
        # pre-inject that stolen card into USSR's shadow hand BEFORE committing USSR's Headline so ts_engine
        # resolves the real stolen card event instead of auto-stealing a dummy card and skipping US's prompt!
        me_stolen_cid: int | None = None
        if us_hl_id == 49:
            for idx_r, ln_r in enumerate(lines):
                ln_rf = re.sub(r"[^a-z]", "", ln_r.lower())
                if "ussrreveals" in ln_rf or "ussrgives" in ln_rf:
                    after_r = re.sub(r"(?i).*?(?:ussr\s*reveals|ussr\s*gives)\s*", "", ln_r).strip()
                    cand_strs = [after_r]
                    if idx_r + 1 < len(lines):
                        cand_strs.insert(0, f"{after_r} {lines[idx_r + 1].strip()}".strip())
                    if idx_r + 2 < len(lines):
                        cand_strs.insert(0, f"{after_r} {lines[idx_r + 1].strip()} {lines[idx_r + 2].strip()}".strip())
                    for cs in cand_strs:
                        if not cs:
                            continue
                        m_st = _safe_match_card(cs, min_score=0.70, excluded_ids=excluded | {int(cid), 49})
                        if m_st is not None:
                            me_stolen_cid = int(m_st[0])
                            break
                    if me_stolen_cid is not None:
                        break
            if me_stolen_cid is not None:
                _preinject_missile_envy_stolen_card(engine_url, shadow, me_stolen_cid, ussr_hl_cid=int(cid))
        ens = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": cid})
        if not ens.get("ok", True):
            print(f"[vs_ai] Refused USSR Headline #{cid}: {ens}", flush=True)
            return False
        rec = _commit_legal(engine_url, lambda a: a.get("target_card_id") == cid, f"Headline #{cid}")
        if rec is None:
            return False
        if me_stolen_cid is not None:
            sh_me = _req(f"{engine_url}/summary")
            if (
                sh_me.get("phase") == "HEADLINE"
                and sh_me.get("decision_player") == "USSR"
                and sh_me.get("decision_type") == "SELECT_CARD"
                and int(sh_me.get("resolving_card_id") or 0) == 49
            ):
                _commit_legal(
                    engine_url,
                    lambda a: a.get("target_card_id") == me_stolen_cid,
                    f"MissileEnvy Give #{me_stolen_cid}",
                )
        _sync_revealed_ussr_hand_safe()
        # If USSR's Headline immediately asks USSR for countries/branch (e.g. Decolonization, Socialist Governments,
        # Warsaw Pact, COMECON, De-Stalinization), fall through into Step 3/4 so the real Headline placements in
        # `lines` are committed into shadow instead of being guessed later!
        # Sync final Headline DEFCON change (e.g. Missile Envy -> Nuclear Test Ban raising DEFCON to 5)
        # BEFORE USSR AR1 runs so a subsequent AR1 battleground coup at real DEFCON 5 (5->4) never drops
        # shadow DEFCON 3->2 and triggers a phantom NORAD (#106) placement!
        summary_hl = _req(f"{engine_url}/summary")
        if summary_hl.get("phase") == "ACTION_ROUND":
            hl_defcon_matches = re.findall(r"defcon(?:improves|degrades|set)?to([2-5])", re.sub(r"[^a-z0-9]", "", low))
            if hl_defcon_matches:
                hl_d = int(hl_defcon_matches[-1])
                if hl_d != int(summary_hl.get("defcon", 5)):
                    try:
                        _req(f"{engine_url}/sync_scalars", {"defcon": hl_d})
                        print(f"[vs_ai] Synced post-Headline DEFCON -> {hl_d} from Game Log", flush=True)
                    except Exception:
                        pass
        if not (
            summary_hl.get("phase") == "HEADLINE"
            and summary_hl.get("decision_player") == "USSR"
            and summary_hl.get("decision_type")
            in ("POINT_NODE", "CHOOSE_BRANCH", "SELECT_OP_MODE", "SELECT_PLAY_MODE", "CHOOSE_DEFCON")
        ):
            return True

    # Detect USSR Bear Trap / Quagmire discard entries BEFORE Case B so a trap-discarded US event card
    # (e.g. "Ask Not What Your Country Can Do For You..." #77) is NEVER replayed as Mode=event!
    low_ns = re.sub(r"[^a-z0-9:\-\+\(\)\*]", "", low)
    is_trap_discard = (
        modal_mode == "trap"
        or any(k in low_ns for k in ("traproll", "trapescaped", "trapfailed"))
        or ("ussrdiscards" in low_ns and "event:" not in low_ns and any(k in low_ns for k in ("beartrap", "quagmire", "trap")))
    )

    # Case B: USSR Action Round / Event sub-steps
    summary = _req(f"{engine_url}/summary")
    if is_trap_discard:
        eff_u = {str(e).upper() for e in (summary.get("active_effects") or [])}
        in_shadow_trap = ("BEAR_TRAP_ACTIVE" in eff_u) or (int(summary.get("resolving_card_id", 0)) == 44)
        if not in_shadow_trap:
            if (
                modal_mode == "trap"
                and summary.get("decision_player") == "USSR"
                and summary.get("decision_type") == "SELECT_CARD"
                and int(summary.get("resolving_card_id", 0)) == 0
            ):
                _req(f"{engine_url}/sync_active_effects", {"active_card_ids": [44], "clear_missing": False})
                summary = _req(f"{engine_url}/summary")
                print(
                    f"[vs_ai] Restored BEAR_TRAP_ACTIVE before USSR trap-discard modal (card=#{modal_card_id}) to prevent phantom Event!",
                    flush=True,
                )
            else:
                print(
                    f"[vs_ai] Observed USSR Bear Trap discard in Game Log while Bear Trap not active in shadow -> skipping Event replay (lines={lines})",
                    flush=True,
                )
                return False

    if summary["decision_player"] == "USSR" and summary["decision_type"] == "SELECT_CARD":
        cur_rcid = int(summary.get("resolving_card_id", 0))
        from_gamelog_title = False
        if cur_rcid != 0:
            # Already inside a resolving USSR event asking for a secondary card (e.g. UN Intervention #32 -> NORAD*)!
            cid = _extract_paired_card_from_gamelog(lines, us_hand_ids | {cur_rcid})
        else:
            cid = modal_card_id if (modal_card_id is not None and modal_card_id not in us_hand_ids) else None
            if cid is None:
                for ln in lines:
                    if "turn " in ln.lower() and ("ar" in ln.lower() or "headline" in ln.lower()):
                        continue
                    m = _safe_match_card(ln, min_score=0.76, excluded_ids=us_hand_ids)
                    if m is not None:
                        cid = m[0]
                        from_gamelog_title = True
                        break
            if cid is None:
                # Pass 2: Playdek's Game Log title line (lines[1:4]) is ground truth — if shadow's US hand
                # drifted and contains a phantom copy of USSR's played card (e.g. Panama Canal Returned* #64),
                # still match the authoritative Game Log card title and pull it out of stale US shadow hand!
                for ln in lines[:4]:
                    ln_l = ln.lower()
                    if ("turn" in ln_l and ("ar" in ln_l or "headline" in ln_l)) or ln_l.startswith(("place", "coup", "realign", "event:", "ussr+", "us+")):
                        continue
                    m = _safe_match_card(ln, min_score=0.84, excluded_ids=None)
                    if m is not None:
                        cid = m[0]
                        from_gamelog_title = True
                        break
        if cid is None:
            print(f"[vs_ai] Could not identify USSR played card from lines={lines}", flush=True)
            return False
        # For discard-pile pick events (SALT Negotiations #43 / Star Wars #85), the chosen card lives
        # in DISCARD_PILE, NOT USSR's hand — calling ensure_card_in_hand would pull it out of discard!
        if cur_rcid not in (43, 85):
            if int(cid) == 6:
                # Match 7 T5 AR1 regression: if a board sync already observed China Card flipped face-down
                # to US on Steam BEFORE USSR's China Card AR Game Log was committed, temporarily restore
                # USSR China Card ownership so SelectCard #6 is legal (committing #6 flips it back to US!).
                legal_now = _req(f"{engine_url}/legal_actions")["actions"]
                if not any(a.get("ui_intent") == "select_card" and a.get("target_card_id") == 6 for a in legal_now):
                    _req(
                        f"{engine_url}/sync_board_countries",
                        {"countries": {}, "china_card_holder": "USSR", "china_card_playable": True},
                    )
            ens = _req(
                f"{engine_url}/ensure_card_in_hand",
                {"side": "USSR", "card_id": cid, "force_from_opp": bool(from_gamelog_title and cid in us_hand_ids)},
            )
            if not ens.get("ok", True):
                print(f"[vs_ai] Refused USSR SelectCard #{cid}: {ens}", flush=True)
                return False
        rec = _commit_legal(engine_url, lambda a: a.get("target_card_id") == cid, f"SelectCard #{cid}")
        if rec is None and cur_rcid in (43, 85):
            # Fallback if USSR skipped or card location drifted in discard pile: check CONFIRM_DONE / pass
            rec = _commit_legal(engine_url, lambda a: a.get("ui_intent") == "confirm_done", f"SkipDiscardPick #{cur_rcid}")
        if rec is None:
            print(f"[vs_ai] SelectCard #{cid} was not legal in shadow engine!", flush=True)
            return False
        if is_trap_discard:
            sh_trap = _req(f"{engine_url}/summary")
            if sh_trap.get("waiting_for_die"):
                if modal_die is not None and 1 <= int(modal_die) <= 6:
                    trap_die = int(modal_die)
                else:
                    m_td = re.search(r"trap\s*roll\s*[:=]?\s*([1-6])", low)
                    trap_die = int(m_td.group(1)) if m_td else (3 if "escaped" in low_ns else 6)
                rec_td = _req(f"{engine_url}/commit_die_roll", {"roller_die": trap_die, "opp_die": 0})["record"]
                print(f"[vs_ai] Synced USSR Bear Trap roll -> {rec_td['action_name']} (VP={rec_td['vp']}, DEFCON={rec_td['defcon']})", flush=True)
            sh_trap_after = _req(f"{engine_url}/summary")
            return sh_trap_after["decision_player"] != "USSR" or sh_trap_after.get("is_terminal", False)

    # 2. Select Play Mode / Op Mode, Timing Branch, AND in-event secondary SELECT_CARD (e.g. UN Intervention #32 -> NORAD* -> Place Influence!)
    low_ns = low.replace(" ", "")
    mode = modal_mode
    _is_cia_dual_ops = False
    if mode is None:
        # Match 164042 T3 AR1 regression: when USSR plays #26 CIA Created* (Event First), Playdek's Game Log
        # prints US's free 1-Op action (e.g. `Coup (1 Ops): Target: Egypt ... US Military Ops to 1`) BEFORE
        # USSR's own 1-Op action (`Place Influence (1 Ops): USSR +1 in Saharan States`). Isolate USSR's own
        # Ops section (the LAST Ops header in the log) so US's CIA Coup is never misread as USSR Mode=coup!
        _is_cia_dual_ops = (
            int(summary.get("pending_op_card_id") or 0) == 26
            or "ciacreated" in low_ns
            or "clacreated" in low_ns
        ) and any(k in low_ns for k in ("usmilitaryops", "us+", "ussr-"))
        if _is_cia_dual_ops:
            # Determine whether USSR played Event-First (`Event: CIA Created*` BEFORE Ops -> USSR's Ops is the LAST block)
            # vs Ops-First (USSR's Ops BEFORE `Event: CIA Created*` -> USSR's Ops is the FIRST block).
            _ev_cia_idx = next(
                (i for i, ln in enumerate(lines) if "event:" in re.sub(r"[^a-z:]", "", ln.lower())),
                -1,
            )
            _first_ops_idx = next(
                (
                    i
                    for i, ln in enumerate(lines)
                    if any(
                        k in re.sub(r"[^a-z]", "", ln.lower())
                        for k in ("spacerace", "placeinfluence", "einfluence", "realign", "coup")
                    )
                    and "usmilitary" not in re.sub(r"[^a-z]", "", ln.lower())
                ),
                -1,
            )
            _cia_ops_first = _first_ops_idx >= 0 and (_ev_cia_idx < 0 or _first_ops_idx < _ev_cia_idx)
            _scan_cia = lines[:_ev_cia_idx] if (_cia_ops_first and _ev_cia_idx > 0) else list(reversed(lines))
            for ln_cia in _scan_cia:
                ln_cns = re.sub(r"[^a-z]", "", ln_cia.lower())
                if "spacerace" in ln_cns:
                    mode = "space"
                    break
                if "placeinfluence" in ln_cns or "einfluence" in ln_cns:
                    mode = "influence"
                    break
                if "realign" in ln_cns:
                    mode = "realign"
                    break
                if "coup" in ln_cns and "usmilitary" not in ln_cns:
                    mode = "coup"
                    break
    if mode is None:
        if "spacerace" in low_ns and not (
            int(summary.get("pending_op_card_id") or 0) in (18, 80) and "event:" in low_ns
        ):
            mode = "space"
        elif "coup" in low:
            mode = "coup"
        elif "realign" in low:
            mode = "realign"
        elif "placeinfluence" in low_ns or "einfluence(" in low_ns:
            mode = "influence"
        elif "event:" in low_ns or "nt:unintervention" in low_ns:
            mode = "event"
        elif "ussr+" in low_ns:
            mode = "influence"
        elif len(lines) <= 2 and int(summary.get("pending_op_card_id", 0)) not in SCORING_CARD_IDS:
            # Body-less 2-line bottom tab subtitle fallback (e.g. ['Turn7,USSRAR3', 'ArmsRace'] when the popup
            # body failed to open): default to safe OPS_INFLUENCE rather than risking a phantom permanent USSR Event!
            mode = "influence"
        else:
            mode = "event"

    sem_prefs: dict[str, tuple[str, ...]] = {
        "space": ("play_mode_space",),
        "coup": ("play_mode_ops_coup", "op_mode_coup"),
        "realign": ("play_mode_ops_realign", "op_mode_realign"),
        "influence": ("play_mode_ops_influence", "op_mode_influence"),
        "event": ("play_mode_event", "play_mode_event_first"),
    }
    _EVENT_GRANTS_OPS_CARDS: frozenset[int] = frozenset({26, 32, 47, 49, 57, 62, 90, 107})
    for _ in range(6):
        summary = _req(f"{engine_url}/summary")
        dt = str(summary["decision_type"])
        cur_rcid = int(summary.get("resolving_card_id", 0))
        # Missile Envy (#49) played by USSR on an Action Round when US had tied highest-Op cards:
        # Steam ALREADY finished the exchange ('USrevealsBearTrap*') and USSR's follow-up Ops in `lines`,
        # so commit US's revealed given card here to hand control straight back to USSR SELECT_OP_MODE!
        if summary["decision_player"] == "US" and dt == "SELECT_CARD" and cur_rcid == 49:
            rev_cids = _extract_revealed_ussr_cards(lines, excluded_ids={49})
            rev_cid = rev_cids[0] if rev_cids else None
            if rev_cid is None:
                for r_idx, r_ln in enumerate(lines):
                    if "reveals" in r_ln.lower():
                        after_r = re.sub(r"^.*?reveals\s*", "", r_ln, flags=re.IGNORECASE).strip()
                        cands_r = [after_r] + ([f"{after_r} {lines[r_idx + 1]}".strip()] if r_idx + 1 < len(lines) else [])
                        for ct_r in cands_r:
                            mr = _safe_match_card(ct_r, min_score=0.72, excluded_ids={49})
                            if mr is not None:
                                rev_cid = int(mr[0])
                                break
                        if rev_cid is not None:
                            break
            if rev_cid is not None:
                _req(f"{engine_url}/ensure_card_in_hand", {"side": "US", "card_id": rev_cid})
                rec_me_us = _commit_legal(
                    engine_url, lambda a, tc=rev_cid: a.get("target_card_id") == tc, f"US MissileEnvy Give #{rev_cid}"
                )
                if rec_me_us is not None:
                    continue
            break
        if summary["decision_player"] != "USSR":
            break
        if dt == "SELECT_CARD" and cur_rcid != 0:
            # Multi-card USSR event (e.g. UN Intervention #32 pairing with a US-event card like NORAD* #106!)
            paired_cid = _extract_paired_card_from_gamelog(lines, us_hand_ids | {cur_rcid})
            if paired_cid is None:
                break
            ens_p = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": paired_cid})
            if not ens_p.get("ok", True):
                break
            rec_p = _commit_legal(engine_url, lambda a: a.get("target_card_id") == paired_cid, f"PairedCard #{paired_cid}")
            if rec_p is None:
                break
            continue
        if dt in ("SELECT_PLAY_MODE", "SELECT_OP_MODE"):
            # For Event-grants-Ops cards (#32 UN Intervention, #49 Missile Envy, #47 Junta, #57 ABM Treaty,
            # #26 CIA Created, #62 Lone Gunman, #107 Che), Playdek's Game Log prints `Event: <Card>` followed by
            # the event-granted `Place Influence / Coup / Realignment`. SELECT_PLAY_MODE MUST pick EVENT first
            # (so e.g. Missile Envy steals US's highest-Op card and locks US to play #49 next AR!), and then the
            # subsequent SELECT_OP_MODE picks `mode` (`influence` / `coup` / `realign`)!
            cur_mode = mode
            pend_cid = int(summary.get("pending_op_card_id", 0))
            if dt == "SELECT_PLAY_MODE" and pend_cid in _EVENT_GRANTS_OPS_CARDS and (
                "event:" in low_ns
                or (pend_cid == 32 and "unintervention" in low_ns and "plays" in low_ns)
                or (pend_cid == 49 and "reveals" in low_ns)
            ):
                cur_mode = "event"
                if pend_cid == 32:
                    # Pre-inject UN Intervention's paired US-event card into USSR shadow hand BEFORE Mode=event
                    # so ts_engine always offers `play_mode_event` even if USSR's hidden hand lacked a US-event card!
                    pre_p32 = _extract_paired_card_from_gamelog(lines, us_hand_ids | {32})
                    if pre_p32 is not None:
                        _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": int(pre_p32)})
            elif (
                dt == "SELECT_PLAY_MODE"
                and pend_cid in (57, 90)
                and cur_mode == "coup"
                and (
                    "event:" in low_ns
                    or (
                        modal_country_id is not None
                        and bool(COUNTRIES_BY_ID.get(int(modal_country_id), {}).get("battleground"))
                        and (
                            int(summary.get("defcon", 5)) <= 2
                            or (live_defcon is not None and int(live_defcon) >= int(summary.get("defcon", 5)))
                        )
                    )
                )
            ):
                cur_mode = "event"
            wanted = sem_prefs.get(cur_mode, ("play_mode_event",))
            rec = _commit_legal(engine_url, lambda a: a.get("semantic_button") in wanted, f"Mode={cur_mode}")
            if rec is None:
                # Prefer OPS_INFLUENCE over SPACE/COUP/REALIGN when a non-event card (e.g. China Card #6) falls back
                rec = _commit_legal(
                    engine_url,
                    lambda a: a.get("semantic_button") in ("play_mode_ops_influence", "op_mode_influence"),
                    f"FallbackMode({cur_mode})",
                )
            if rec is None:
                rec = _commit_legal(engine_url, lambda a: a.get("ui_intent") in ("play_mode", "op_mode"), f"FallbackMode({cur_mode})")
            if rec is None:
                break
        elif dt == "CHOOSE_TIMING_BRANCH":
            # Determine from Game Log ordering whether Event fired before Ops (e.g. 'Event: Containment*' before 'Place Influence')
            ev_pos = low.find("event:")
            ops_positions = [p for p in (low.find("place influence"), low.find("placeinfluence"), low.find("coup"), low.find("realign")) if p >= 0]
            ops_pos = min(ops_positions) if ops_positions else -1
            prefer_event_first = ev_pos >= 0 and (ops_pos < 0 or ev_pos < ops_pos)
            t_wanted = ("play_mode_event_first", "timing_event_first") if prefer_event_first else ("play_mode_ops_first", "timing_ops_first")
            rec = _commit_legal(
                engine_url,
                lambda a: (a.get("semantic_button") in t_wanted)
                or (("event_first" if prefer_event_first else "ops_first") in str(a.get("action_name", "")).lower()),
                f"Timing({'EVENT_FIRST' if prefer_event_first else 'OPS_FIRST'})",
            )
            if rec is None:
                rec = _commit_legal(engine_url, lambda a: True, "TimingFallback")
            if rec is None:
                break
        else:
            break

    # 3. Point Node / Country placements or Coup/Realignment/War target
    country_ops: list[int] = []
    minus_ops: list[int] = []
    plus_ops: list[int] = []
    explicit_targets: list[int] = []
    summary_p3 = _req(f"{engine_url}/summary")
    if modal_country_id is not None:
        country_ops.append(modal_country_id)
    else:
        ops_lines = lines
        cur_rcid_ops = int(summary.get("resolving_card_id") or 0)
        if summary.get("phase") == "HEADLINE" and cur_rcid_ops > 0:
            # A Playdek Headline Game Log contains BOTH US and USSR Headline events in one popup.
            # Slice strictly the `Event: <resolving_card>` section so US's Headline lines (e.g. East European Unrest)
            # never leak into USSR's Headline event replay (e.g. Socialist Governments)!
            rc_name = str(CARDS_BY_ID.get(cur_rcid_ops, {}).get("name", ""))
            rc_flat = re.sub(r"[^a-z0-9]", "", rc_name.lower())
            ev_start = next(
                (
                    i
                    for i, ln in enumerate(lines)
                    if rc_flat
                    and rc_flat[:10] in re.sub(r"[^a-z0-9]", "", ln.lower())
                    and "event:" in re.sub(r"[^a-z0-9:]", "", ln.lower())
                ),
                None,
            )
            if ev_start is not None:
                ev_end = next(
                    (
                        j
                        for j in range(ev_start + 1, len(lines))
                        if re.sub(r"[^a-z0-9:]", "", lines[j].lower()).startswith("event:")
                    ),
                    len(lines),
                )
                ops_lines = lines[ev_start + 1 : ev_end]
        if mode == "influence":
            _pi_indices = [
                i
                for i, ln in enumerate(lines)
                if any(k in re.sub(r"[^a-z0-9\(]", "", ln.lower()) for k in ("placeinfluence", "einfluence("))
            ]
            # Match 185442 T1 AR6 (#26 CIA Created* Event-First) regression: Playdek prints TWO
            # `PlaceInfluence(1Ops):` sections — first `US +1 in South Korea` (free Event Op), then
            # `USSR +1 in North Korea` (USSR's own 1 Op). Pick the LAST PlaceInfluence header when
            # multiple exist after `Event:` so US's free CIA placement never hijacks USSR's Ops!
            _ev_first_pi = next(
                (i for i, ln in enumerate(lines) if re.sub(r"[^a-z0-9:]", "", ln.lower()).startswith("event:")),
                None,
            )
            if _pi_indices:
                if len(_pi_indices) >= 2 and _ev_first_pi is not None and _ev_first_pi < _pi_indices[0]:
                    pi_idx = _pi_indices[-1]
                else:
                    pi_idx = _pi_indices[0]
            else:
                pi_idx = None
            if pi_idx is not None:
                # Slice strictly the PlaceInfluence block (stop at any subsequent `Event:` section for OPS_FIRST cards)
                # so automatic Event +/- lines (e.g. John Paul II `USSR-2inPoland`, `US+1inPoland`) never hijack Ops placements!
                end_idx = next(
                    (
                        j
                        for j in range(pi_idx + 1, len(lines))
                        if re.sub(r"[^a-z0-9:]", "", lines[j].lower()).startswith("event:")
                    ),
                    len(lines),
                )
                tail_on_header = [lines[pi_idx].split(":", 1)[1]] if ":" in lines[pi_idx] else []
                ops_lines = tail_on_header + lines[pi_idx + 1 : end_idx]
        elif mode in ("coup", "realign") and _is_cia_dual_ops:
            # Event-First #26 CIA Created* where US used CIA for Coup/Influence and USSR followed up with Coup/Realign:
            # isolate USSR's own LAST Ops block so US's CIA `Target:` never overrides USSR's target!
            _ev_c_idx = next(
                (i for i, ln in enumerate(lines) if re.sub(r"[^a-z0-9:]", "", ln.lower()).startswith("event:")),
                None,
            )
            _ops_hdr_idxs = [
                i
                for i, ln in enumerate(lines)
                if any(k in re.sub(r"[^a-z]", "", ln.lower()) for k in ("placeinfluence", "einfluence", "coup", "realign"))
                and "usmilitary" not in re.sub(r"[^a-z]", "", ln.lower())
            ]
            if _ev_c_idx is not None and len(_ops_hdr_idxs) >= 2 and _ev_c_idx < _ops_hdr_idxs[0]:
                ops_lines = lines[_ops_hdr_idxs[-1] :]
        explicit_targets: list[int] = []
        _strict_ussr_inf = mode == "influence" and cur_rcid_ops == 0
        for ln in ops_lines:
            m_tgt = re.search(r"target\s*:\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)", ln, re.IGNORECASE)
            if m_tgt:
                cid_t = match_country_name(m_tgt.group(1))
                if cid_t is not None:
                    explicit_targets.append(cid_t)
            _inf_pat = (
                r"\bussr\s*([+\-])\s*(\d+)\s*in\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*\[|$)"
                if _strict_ussr_inf
                else r"(?:ussr|us)\s*([+\-])\s*(\d+)\s*in\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*\[|$)"
            )
            m = re.search(_inf_pat, ln, re.IGNORECASE)
            if m:
                sign = m.group(1)
                cnt = int(m.group(2))
                cid = match_country_name(m.group(3))
                if cid is not None:
                    country_ops.extend([cid] * cnt)
                    if sign == "-":
                        minus_ops.extend([cid] * cnt)
                    else:
                        plus_ops.extend([cid] * cnt)
            else:
                m2 = re.search(r"(?:coup|realignment|war|invades?|target:?)\s*(?:in\s*)?([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)", ln, re.IGNORECASE)
                if m2:
                    cid = match_country_name(m2.group(1))
                    if cid is not None:
                        country_ops.append(cid)
        # Special 2-stage check BEFORE overwriting country_ops: #47 Junta Stage 0 places +2 inf in
        # `plus_ops[0]` (e.g. Venezuela) BEFORE Stage 1's `Target:` Coup/Realignment (e.g. Mexico)!
        # For Coup / Realignment logs (e.g. Missile Envy after Cuban Missile Crisis cancellation:
        # `USSR -2 in Cuba [5][1]` followed by `Target: Haiti`), explicit `Target:` MUST override
        # any pre-coup influence removal lines so CMC cancellation in Cuba never causes DEFCON-1!
        if (
            mode in ("coup", "realign")
            and explicit_targets
            and not (
                int(summary_p3.get("resolving_card_id", 0)) == 47
                and int(summary_p3.get("event_stage", 0)) == 0
                and plus_ops
            )
        ):
            country_ops = explicit_targets

    # Special 2-stage handling for De-Stalinization* (#33): USSR may move fewer than 4 influence (e.g. 2 removals
    # + 2 placements) by clicking CONFIRM_DONE after Stage 0 removals to advance into Stage 1 placements!
    if (
        int(summary_p3.get("resolving_card_id", 0)) == 33
        and summary_p3.get("decision_player") == "USSR"
        and minus_ops
        and plus_ops
    ):
        for cid in minus_ops:
            summary = _req(f"{engine_url}/summary")
            if summary["decision_player"] != "USSR" or summary["decision_type"] != "POINT_NODE" or int(summary.get("event_stage", 0)) != 0:
                break
            _commit_legal(engine_url, lambda a, target=cid: a.get("target_country_id") == target, f"DeStal Remove #{cid}")
        summary = _req(f"{engine_url}/summary")
        if (
            summary["decision_player"] == "USSR"
            and int(summary.get("resolving_card_id", 0)) == 33
            and int(summary.get("event_stage", 0)) == 0
            and summary.get("allow_early_stop")
        ):
            _commit_legal(engine_url, lambda a: a.get("ui_intent") == "confirm_done", "DeStal EndRemovals")
        for cid in plus_ops:
            summary = _req(f"{engine_url}/summary")
            if summary["decision_player"] != "USSR" or summary["decision_type"] != "POINT_NODE":
                break
            _commit_legal(engine_url, lambda a, target=cid: a.get("target_country_id") == target, f"DeStal Place #{cid}")
    else:
        for cid in country_ops:
            summary = _req(f"{engine_url}/summary")
            if summary["decision_player"] != "USSR" or summary["decision_type"] != "POINT_NODE":
                break
            _commit_legal(engine_url, lambda a, target=cid: a.get("target_country_id") == target, f"Country #{cid}")

    # 3b. Two-stage events that place influence in Stage 0 and then enter a free Coup/Realignment in Stage 1
    # (e.g. Match 27 T5 Headline / Match 33 T4 Headline #47 Junta: Stage 0 `USSR +2 in Venezuela` ->
    # Stage 1 `SELECT_OP_MODE COUP` -> `Target: Mexico` -> `Roll COUP: 2`). Supports BOTH modal and Game Log replay!
    summary = _req(f"{engine_url}/summary")
    post_s0_mode = modal_mode if modal_mode in ("coup", "realign") else (mode if mode in ("coup", "realign") else None)
    post_s0_cid = (
        int(modal_country_id)
        if modal_country_id is not None
        else (int(explicit_targets[0]) if explicit_targets else None)
    )
    if (
        post_s0_mode in ("coup", "realign")
        and post_s0_cid is not None
        and summary["decision_player"] == "USSR"
        and summary["decision_type"] == "SELECT_OP_MODE"
    ):
        _commit_legal(
            engine_url,
            lambda a, m=post_s0_mode: m in str(a.get("semantic_button", "")).lower(),
            f"PostStage0 Mode={post_s0_mode}",
        )
        summary = _req(f"{engine_url}/summary")
        if summary["decision_player"] == "USSR" and summary["decision_type"] == "POINT_NODE":
            _commit_legal(
                engine_url,
                lambda a, target=post_s0_cid: a.get("target_country_id") == target,
                f"PostStage0 Country #{post_s0_cid}",
            )

    # 4. Branch / DEFCON / Region choices if USSR event prompted one
    summary = _req(f"{engine_url}/summary")
    if summary["decision_player"] == "USSR" and summary["decision_type"] == "CHOOSE_BRANCH":
        if "boycott" in low:
            _commit_legal(engine_url, lambda a: "boycott" in str(a.get("semantic_button", "")), "Branch(Boycott)")
        elif "participate" in low:
            _commit_legal(engine_url, lambda a: "participate" in str(a.get("semantic_button", "")), "Branch(Participate)")
        else:
            p_u = _req(f"{engine_url}/propose_action")["proposal"]
            if p_u is not None and p_u["side"] == "USSR":
                _req(f"{engine_url}/commit_action", {"flat_action_id": p_u["flat_action_id"]})
    elif summary["decision_player"] == "USSR" and summary["decision_type"] == "CHOOSE_DEFCON":
        # e.g. #46 How I Learned to Stop Worrying*: parse DEFCON from Game Log or use live Steam top-bar DEFCON
        # instead of defaulting to DEFCON 5 while Steam is actually at DEFCON 2!
        gl_defcon = re.findall(r"defcon(?:set|improves|degrades)?to([2-5])", re.sub(r"[^a-z0-9]", "", low))
        target_d = int(gl_defcon[-1]) if gl_defcon else (int(live_defcon) if live_defcon is not None and 2 <= int(live_defcon) <= 5 else None)
        if target_d is not None:
            _commit_legal(engine_url, lambda a, td=target_d: a.get("semantic_button") == f"defcon_{td}", f"DEFCON({target_d})")
        else:
            p_u = _req(f"{engine_url}/propose_action")["proposal"]
            if p_u is not None and p_u["side"] == "USSR":
                _req(f"{engine_url}/commit_action", {"flat_action_id": p_u["flat_action_id"]})

    # 5. Die roll if USSR triggered a roll (Coup / Space / War / Realignment / Olympic / Summit / Trap)
    summary = _req(f"{engine_url}/summary")
    if summary.get("waiting_for_die"):
        w = summary["waiting_for_die"]
        needs_two = bool(w.get("needs_two_dice", False))
        die_val = modal_die
        opp_val = modal_opp_die
        if die_val is None:
            r = parse_die_rolls_from_text(lines, needs_two_dice=needs_two)
            die_val = r.roller_die
            opp_val = r.opp_die
        if die_val is not None and (not needs_two or opp_val is not None):
            rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(die_val), "opp_die": int(opp_val or 0)})["record"]
            print(f"[vs_ai] Synced USSR die roll -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})", flush=True)

    # 6. Confirm done if shadow still asks USSR for CONFIRM_DONE
    summary = _req(f"{engine_url}/summary")
    if summary["decision_player"] == "USSR" and summary["decision_type"] == "CONFIRM_DONE":
        _commit_legal(engine_url, lambda a: a.get("ui_intent") == "confirm_done", "ConfirmDone")

    summary = _req(f"{engine_url}/summary")
    # Guard: if USSR played #21 NATO* for Ops from a real Game Log that does NOT contain "Event: NATO"
    # (because neither Marshall Plan nor Warsaw Pact had triggered on Steam), never let a stale shadow
    # MARSHALL_PLAN_PLAYED flag falsely activate NATO_ACTIVE!
    if (
        not had_nato_before
        and modal_card_id is None
        and "nato" in low_ns
        and "event:nato" not in low_ns
        and any(k in low_ns for k in ("placeinfluence", "coup", "realign", "spacerace"))
        and "NATO_ACTIVE" in {str(e).upper() for e in (summary.get("active_effects") or [])}
    ):
        try:
            _req(
                f"{engine_url}/sync_active_effects",
                {"active_card_ids": [], "clear_missing": False, "clear_flags": ["NATO_ACTIVE", "MARSHALL_PLAN_PLAYED"]},
            )
            print("[vs_ai] Cleared phantom NATO_ACTIVE/MARSHALL_PLAN_PLAYED (USSR NATO* Game Log had no Event: NATO*)", flush=True)
            summary = _req(f"{engine_url}/summary")
        except Exception:
            pass
    if (
        modal_card_id is None
        and not summary.get("is_terminal")
        and summary.get("waiting_for_die") is None
        and (summary["decision_player"] != "USSR" or (phase == "HEADLINE" and summary.get("phase") != "HEADLINE"))
    ):
        gl_vp = _extract_gamelog_exact_vp(lines)
        if gl_vp is not None and int(summary.get("vp", 0)) != gl_vp:
            try:
                res_vp = _req(f"{engine_url}/sync_scalars", {"vp": gl_vp})
                if res_vp.get("changed"):
                    print(f"[vs_ai] Game Log exact VP sync -> {res_vp['changed']}", flush=True)
                    summary = _req(f"{engine_url}/summary")
            except Exception:
                pass
    return (
        summary["decision_player"] != "USSR"
        or (phase == "HEADLINE" and summary.get("phase") != "HEADLINE")
        or summary.get("is_terminal", False)
    )


def _finish_current_ussr_card_substeps(engine_url: str, max_steps: int = 16) -> int:
    """Finish residual non-SELECT_CARD USSR substeps of an ALREADY-KNOWN real card (e.g. a US-triggered
    USSR event like Warsaw Pact Formed, or leftover POINT_NODE/CONFIRM_DONE/die roll after replaying the
    real card from the Game Log).

    NEVER selects a fake/placeholder USSR card — hard-stops the instant `decision_type == 'SELECT_CARD'`!
    """
    n_done = 0
    for _ in range(max_steps):
        sh = _req(f"{engine_url}/summary")
        if sh.get("is_terminal"):
            break
        w = sh.get("waiting_for_die")
        if w is not None:
            if w.get("roll_type") == "TURN_CLEANUP" or w.get("actor") in ("USSR", "NONE"):
                d2 = 3 if w.get("needs_two_dice") else 0
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": 3, "opp_die": d2})["record"]
                print(f"[vs_ai] Finished USSR/Cleanup die substep -> {rec['action_name']}", flush=True)
                n_done += 1
                continue
            break
        if sh["decision_player"] != "USSR":
            break
        if sh["decision_type"] == "SELECT_CARD" and int(sh.get("resolving_card_id", 0)) == 0 and not sh.get("allow_early_stop"):
            # NEVER play a fake/placeholder AR card for USSR! (In-event resolving_card_id != 0 substeps
            # and optional Space-Box-7 AR8 allow_early_stop -> CONFIRM_DONE/PASS are allowed.)
            break
        # Prefer early stop (CONFIRM_DONE) when optional extra USSR substeps remain (e.g. De-Stalinization / Junta)
        # so we never invent extra phantom USSR influence in off-screen countries like Argentina (#82)!
        if sh.get("allow_early_stop"):
            done_rec = _commit_legal(engine_url, lambda a: a.get("ui_intent") == "confirm_done", "EarlyStop Substep")
            if done_rec is not None:
                n_done += 1
                continue
        # When finishing an unobserved residual OpMode/PlayMode substep (e.g. after US resolved Independent Reds),
        # strongly prefer OPS_INFLUENCE over COUP so shadow NEVER invents a phantom battleground coup that drops
        # DEFCON 3->2 and triggers a phantom NORAD (#106) placement!
        if sh.get("decision_type") in ("SELECT_OP_MODE", "SELECT_PLAY_MODE"):
            inf_rec = _commit_legal(
                engine_url,
                lambda a: a.get("semantic_button") in ("op_mode_influence", "play_mode_ops_influence"),
                "SafeInfluence Substep",
            )
            if inf_rec is not None:
                n_done += 1
                continue
        p_u = _req(f"{engine_url}/propose_action")["proposal"]
        if p_u is None or p_u["side"] != "USSR":
            break
        rec = _req(f"{engine_url}/commit_action", {"flat_action_id": p_u["flat_action_id"]})["record"]
        print(f"[vs_ai] Finished current USSR card substep -> {rec['action_name']}", flush=True)
        n_done += 1
    return n_done


def _normalize_gamelog_digits(flat: str) -> str:
    """Normalize common RapidOCR digit confusions after 'ar' (e.g. 'ussrars' -> 'ussrar5', 'ussrari' -> 'ussrar1')."""
    def _repl(m: re.Match[str]) -> str:
        ch = m.group(1)
        table = {"s": "5", "i": "1", "l": "1", "o": "0", "z": "2", "b": "8"}
        return "ussrar" + table.get(ch, ch)

    return re.sub(r"ussrar([0-9silozb])", _repl, flat)


def _gamelog_popup_matches_target(page_lines: list[str], turn: int, ar: int) -> bool:
    """Strictly verify an opened Game Log popup actually belongs to (turn, USSR, ar).

    Prevents reading an adjacent shifted 'Turn 1, US AR4' popup when requesting 'Turn 1, USSR AR5',
    or an older 'Turn 2, USSR AR1' popup when requesting 'Turn 2, USSR AR2'.
    """
    if not page_lines:
        return False
    hdr_flat = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", " ".join(page_lines[:2]).lower()))
    body_flat = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", " ".join(page_lines).lower()))
    if ar > 0:
        # Reject Headline or US Action Round headers immediately!
        if "headline" in hdr_flat or "adlinephase" in hdr_flat:
            return False
        if re.search(r"usar\d+", hdr_flat) and "ussrar" not in hdr_flat:
            return False
        m_ar = re.search(r"ussrar(\d+)", hdr_flat)
        if m_ar is not None and int(m_ar.group(1)) != ar:
            return False
        m_t = re.search(r"turn(\d+)", hdr_flat)
        if m_t is not None and int(m_t.group(1)) != turn:
            return False
        return any(
            k in body_flat for k in ("turn", "ussr", "placeinfluence", "coup", "realign", "spacerace", "event")
        )
    # Headline (ar == 0): must NOT be an AR popup; if turn appears in header, must match.
    if re.search(r"(?:ussr|us)ar\d+", hdr_flat):
        return False
    m_t = re.search(r"turn(\d+)", hdr_flat)
    if m_t is not None and int(m_t.group(1)) != turn:
        return False
    return "headline" in body_flat or "adlinephase" in body_flat or "event" in body_flat


def _drag_norm(
    hud_url: str,
    src_nx: float,
    src_ny: float,
    dst_nx: float,
    dst_ny: float,
    *,
    label: str = "drag",
    duration: float = 0.30,
) -> bool:
    """Perform a normalized mouse drag via :8770 `/api/drag_norm` (inheriting daemon OS permissions).

    Falls back to local `SafeActuator.drag_norm` only if `/api/drag_norm` is unavailable (e.g. older daemon).
    """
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
        if isinstance(res, dict) and res.get("ok"):
            return True
    except Exception:
        pass
    try:
        from alpha_struggle.steam_bridge.window_io import SafeActuator, find_twilight_window

        win = find_twilight_window()
        if win is not None:
            SafeActuator(dry_run=False).drag_norm(
                win,
                float(src_nx),
                float(src_ny),
                float(dst_nx),
                float(dst_ny),
                label=label,
                duration=float(duration),
            )
            return True
    except Exception:
        pass
    return False


def _right_menu_ocr_ready(right_items: list[tuple[str, float, list[float]]]) -> bool:
    """Return True iff Playdek's right-hand card action menu buttons are actually present in OCR.

    NEVER relies on `_has_right_action_menu(frame)` color saturation, because the bare map's red
    China flag / yellow Asia countries inside [0.72..0.98, 0.26..0.58] false-positive on that check.
    Also rejects lingering right-edge effect-icon tooltip text (e.g. De Gaulle's 'Remove 2 US Influence in France')!
    """
    _BAD_TOOLTIP_KWS = (
        "defense",
        "summary",
        "result",
        "failed",
        "success",
        "military",
        "remove",
        "usinfluence",
        "ussrinfluence",
        "infrance",
    )
    _MENU_KWS = (
        "placeinfluence",
        "placelnfluence",
        "placenfluence",
        "coupattempt",
        "realignment",
        "spacerace",
        "resolveevent",
        "playevent",
        "conductoperations",
        "operations",
        "coup",
        "realign",
    )
    for t, _, _ in right_items:
        tl = str(t).lower()
        tf = "".join(ch for ch in tl if ch.isalnum())
        if not tf or any(b in tf for b in _BAD_TOOLTIP_KWS):
            continue
        if any(k in tl or k in tf for k in _MENU_KWS):
            return True
    return False


def _safe_gamelog_header_click_x(x0: float, x1: float, cx: float) -> float:
    """Choose an x inside an open Game Log popup header [x0, x1] that avoids the floating card dock (0.70..0.785)."""
    if 0.695 <= cx <= 0.790:
        left_x = x0 + 0.042
        right_x = x1 - 0.035
        if left_x < 0.690 and left_x < x1 - 0.02:
            return round(left_x, 4)
        if right_x > 0.795 and right_x > x0 + 0.02:
            return round(right_x, 4)
    return round(min(0.95, max(0.06, cx)), 4)


def _find_gamelog_popup_top_y(frame: np.ndarray | None, x0: float, x1: float) -> float:
    """Measure the exact top header y-coordinate of an open Playdek Game Log popup in [x0, x1].

    Tall popups reach up to y~0.698 (-> header click y~0.712), whereas short 2-4 line popups
    (e.g. 'Turn 7, USSR AR3 / Arms Race') start much lower around y~0.80..0.88 where hardcoded
    y=0.712 misses completely on open ocean!
    """
    if frame is None or frame.size == 0:
        return 0.712
    hh, ww = frame.shape[:2]
    px0 = max(0, int((x0 + 0.01) * ww))
    px1 = min(ww, int((x1 - 0.01) * ww))
    py0 = int(0.65 * hh)
    py1 = int(0.935 * hh)
    if px1 <= px0 + 4 or py1 <= py0 + 4:
        return 0.712
    band = frame[py0:py1, px0:px1]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    b = band[:, :, 0].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    row_dark = ((gray < 95) & ((b - r) <= 6)).mean(axis=1)
    hits = np.where(row_dark >= 0.45)[0]
    if hits.size == 0:
        return 0.712
    top_y = (py0 + int(hits[0])) / float(hh)
    if top_y < 0.77:
        return 0.712
    return round(min(0.925, top_y + 0.014), 4)


def _ensure_gamelog_popups_closed(
    hud_url: str,
    initial_frame: np.ndarray | None = None,
    *,
    reason: str = "",
    recheck_if_empty: bool = False,
    max_passes: int = 3,
) -> np.ndarray | None:
    """Close ALL genuinely open Playdek Game Log popups and verify they are gone before returning.

    Clicks each popup's top header bar at y=0.712 using an x coordinate that avoids the floating card
    dock (x=0.70..0.785), verifies closure via `find_open_gamelog_popup_spans`, and falls back to center
    header / bottom tab toggle if any popup remains open.
    """
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans

    cur_f = initial_frame if initial_frame is not None else _capture_raw(hud_url)
    if cur_f is None:
        return None
    spans = find_open_gamelog_popup_spans(cur_f)
    if not spans and recheck_if_empty:
        # After clicking a bottom Game Log tab, Playdek's slide-up animation can finish ~0.2-0.3s later;
        # re-check once so a late-opening popup is NEVER left open covering hand/floating cards!
        time.sleep(0.30)
        f_re = _capture_raw(hud_url)
        if f_re is not None:
            cur_f = f_re
            spans = find_open_gamelog_popup_spans(cur_f)
    if not spans:
        return cur_f

    tag = f" ({reason})" if reason else ""
    for p_idx in range(max_passes):
        if not spans:
            break
        for x0, x1, cx in spans:
            hdr_y = _find_gamelog_popup_top_y(cur_f, x0, x1)
            if p_idx == 0:
                click_x = _safe_gamelog_header_click_x(x0, x1, cx)
                click_y = hdr_y
                lbl = "Close Game Log Header"
            elif p_idx == 1:
                click_x = round(min(0.95, max(0.06, cx)), 4)
                click_y = 0.972
                lbl = "Close Game Log Tab Fallback"
            else:
                click_x = round(min(0.95, max(0.06, cx)), 4)
                click_y = hdr_y
                lbl = "Close Game Log Header Retry"
            print(
                f"[vs_ai] Closing open Game Log popup [{x0:.2f}..{x1:.2f}]{tag} -> ({click_x:.3f}, {click_y:.3f})",
                flush=True,
            )
            _req(f"{hud_url}/api/click_norm", {"nx": click_x, "ny": click_y, "label": lbl})
            time.sleep(0.34)
        f_chk = _capture_raw(hud_url)
        if f_chk is None:
            break
        cur_f = f_chk
        spans = find_open_gamelog_popup_spans(cur_f)
    return cur_f


def _find_opened_gamelog_popup_xspan(frame: np.ndarray, target_x: float) -> tuple[float, float] | None:
    """Locate the pixel-exact horizontal span [x0, x1] of an opened Game Log popup near target_x.

    Delegates to `find_open_gamelog_popup_spans` so both neutral-charcoal Headline/US popups and
    warm dark-brown USSR popups (e.g. De-Stalinization* with dense beige text) are detected cleanly
    without left-edge clipping or right-neighbor bleed.
    """
    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans

    spans = find_open_gamelog_popup_spans(frame)
    if not spans:
        return None
    best = min(spans, key=lambda item: abs(item[2] - target_x))
    max_dx = 0.35 if len(spans) == 1 else 0.20
    if abs(best[2] - target_x) > max_dx:
        return None
    return (max(0.01, best[0] - 0.004), min(0.995, best[1] + 0.004))


def _read_latest_ussr_gamelog(
    hud_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    turn: int,
    ar: int,
    retries: int = 3,
) -> list[str] | None:
    """Locate and open the exact USSR Game Log card for (turn, ar) at the bottom of the screen, OCR its body, then close it.

    Uses full bottom-strip width [0.04..0.995], OCR digit-confusion normalization, and retries across
    Playdek's post-Continue slide animation so USSR moves (like Containment* / Red Scare) are never missed.
    """
    target_xy: list[float] | None = None
    target_hdr: str = ""
    log_tabs: list[tuple[str, float, list[float]]] = []
    max_attempts = max(6, retries + 4)
    last_rightmost_sig: str | None = None
    unchanged_drags = 0
    closed_open_once = False

    for attempt in range(max_attempts):
        cur_f = frame if attempt == 0 else _capture_raw(hud_url)
        if cur_f is None:
            time.sleep(0.25)
            cur_f = _capture_raw(hud_url)
            if cur_f is None:
                break
        log_tabs = ocr_roi(perceptor, cur_f, [0.04, 0.935, 0.995, 0.999])
        target_xy = None
        target_hdr = ""
        if ar > 0:
            wanted_ar = f"ussrar{ar}"
            wanted_ar_short = f"ssrar{ar}"  # OCR occasionally drops leading 'U' ('Turn2,SSRAR6' vs 'Turn2,USAR6')
            # Pass 1: exact (turn, ar) match with OCR digit normalization
            for text, _sc, cxy in reversed(log_tabs):
                tl = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", text.lower()))
                if wanted_ar in tl or wanted_ar_short in tl:
                    m_t = re.search(r"turn(\d+)", tl)
                    if m_t and int(m_t.group(1)) != turn:
                        continue
                    target_xy = cxy
                    target_hdr = text
                    break
            # Pass 2: ONLY after scrolling to the far right (attempt >= 1 with unchanged signature or bar stopped moving),
            # allow garbled-digit fallback for the rightmost 'Turn{turn} USSR AR' header (e.g. 'Turn2,SSRAR').
            bar_tabs_x = sorted(
                ((float(c[0]), t) for t, _, c in log_tabs if float(c[0]) < 0.955),
                key=lambda item: item[0],
            )
            left_x_tag_p2 = f"{bar_tabs_x[0][0]:.2f}" if bar_tabs_x else ""
            cur_rightmost = (
                left_x_tag_p2 + "|" + "|".join(t for _, t in bar_tabs_x[-2:]) if bar_tabs_x else ""
            )
            at_far_right = (
                (attempt >= 1 and last_rightmost_sig is not None and cur_rightmost == last_rightmost_sig)
                or unchanged_drags >= 1
            )
            if target_xy is None and (attempt == max_attempts - 1 or at_far_right):
                for text, _sc, cxy in reversed(log_tabs):
                    if float(cxy[1]) >= 0.975:
                        continue
                    tl = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", text.lower()))
                    if ("ussr" in tl or "ssrar" in tl) and f"turn{turn}" in tl:
                        m_other = re.search(r"u?ssrar(\d+)", tl)
                        if m_other and int(m_other.group(1)) != ar:
                            continue
                        target_xy = cxy
                        target_hdr = text
                        break
        else:
            for text, _sc, cxy in reversed(log_tabs):
                tl = re.sub(r"[^a-z0-9]", "", text.lower())
                if "headline" in tl or "adlinephase" in tl:
                    m_t = re.search(r"turn(\d+)", tl)
                    if m_t and int(m_t.group(1)) != turn:
                        continue
                    target_xy = cxy
                    target_hdr = text
                    break
        if target_xy is not None:
            break
        if attempt + 1 < max_attempts:
            # First check (at most once) if one or more GENUINELY OPEN neutral-charcoal Game Log popups
            # (spanning y=0.70..0.995) are physically covering the bottom tab strip! Never mistake the
            # dark-navy empty Player Hand tray (B - R ~ 40) for an open popup or starve scrolling!
            if not closed_open_once:
                from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popups

                if find_open_gamelog_popups(cur_f):
                    closed_open_once = True
                    _ensure_gamelog_popups_closed(hud_url, cur_f, reason="before_gamelog_scroll")
                    time.sleep(0.20)
                    continue
            # Playdek's bottom Game Log bar only shows ~5 tabs at once and frequently hides the newest
            # USSR AR tab off the right edge! Scroll all the way right (drag mouse RIGHT->LEFT: 0.86->0.14)
            # until the target tab appears or 2 consecutive drags show zero movement (handles fading Banner Continue).
            bar_tabs_x = sorted(
                ((float(c[0]), t) for t, _, c in log_tabs if float(c[0]) < 0.955),
                key=lambda item: item[0],
            )
            left_x_tag = f"{bar_tabs_x[0][0]:.2f}" if bar_tabs_x else ""
            cur_rightmost = left_x_tag + "|" + "|".join(t for _, t in bar_tabs_x[-2:]) if bar_tabs_x else ""
            if last_rightmost_sig is not None and cur_rightmost == last_rightmost_sig:
                unchanged_drags += 1
            else:
                unchanged_drags = 0
            if log_tabs and unchanged_drags < 2:
                last_rightmost_sig = cur_rightmost
                print(f"[vs_ai] Scrolling bottom Game Log bar right (attempt {attempt + 1}) -> drag (0.78->0.14, 0.972)", flush=True)
                if _drag_norm(hud_url, 0.78, 0.972, 0.14, 0.972, label="Scroll Game Log Far Right", duration=0.35):
                    time.sleep(0.42)
                    continue
            else:
                # Already at far right edge of Game Log bar -> no point scrolling further
                break
            time.sleep(0.45)

    if target_xy is None:
        print(
            f"[vs_ai] Game Log tab for T{turn} {'HEADLINE' if ar == 0 else f'USSR AR{ar}'} not found in bottom bar: "
            f"{[(t, round(c[0], 3)) for t, _, c in log_tabs]}",
            flush=True,
        )
        return None

    # Subtitle line right beneath the tab header already prints the exact played card name (e.g. 'Containment*', 'Red Scare/Purge')!
    subtitle_lines = [
        t
        for t, _sc, cxy in log_tabs
        if float(cxy[1]) >= 0.974 and abs(float(cxy[0]) - float(target_xy[0])) < 0.105 and t != target_hdr
    ]
    # Playdek creates an EMPTY in-progress tab ('Turn X, USSR AR Y' with no card subtitle) the instant USSR's AR
    # begins, BEFORE USSR plays its card -> return None immediately without clicking to open an empty popup!
    if ar > 0 and not subtitle_lines:
        return None

    def _read_popup_page(f_img: np.ndarray, x0_p: float, x1_p: float) -> tuple[list[str], float]:
        hh, ww = f_img.shape[:2]
        boxes_p = ocr_roi(perceptor, f_img, [x0_p, 0.64, x1_p, 0.985])
        dark_b: list[tuple[str, float, list[float]]] = []
        ry_p = max(10, int(round(10.0 * hh / 640.0)))
        rx_p = max(18, int(round(18.0 * ww / 1024.0)))
        for t, sc, cxy in boxes_p:
            px, py = int(cxy[0] * ww), int(cxy[1] * hh)
            patch = f_img[max(0, py - ry_p) : min(hh, py + ry_p), max(0, px - rx_p) : min(ww, px + rx_p)]
            if patch.size > 0 and float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean()) <= 122.0:
                dark_b.append((t, sc, cxy))
        max_by = max((float(cxy[1]) for _, _, cxy in dark_b), default=0.0)
        return [t for t, _, _ in dark_b], max_by

    # Sample pre-click brightness directly above the tab so we can detect & toggle-close an open popup
    # even if its color profile missed find_open_gamelog_popups()!
    def _tab_above_luma(img_f: np.ndarray | None, tx: float) -> float | None:
        if img_f is None or img_f.size == 0:
            return None
        hh_l, ww_l = img_f.shape[:2]
        x0_l = max(0, int((tx - 0.06) * ww_l))
        x1_l = min(ww_l, int((tx + 0.06) * ww_l))
        y0_l = max(0, int(0.74 * hh_l))
        y1_l = min(hh_l, int(0.90 * hh_l))
        patch_l = img_f[y0_l:y1_l, x0_l:x1_l]
        if patch_l.size == 0:
            return None
        return float(cv2.cvtColor(patch_l, cv2.COLOR_BGR2GRAY).mean())

    pre_tab_luma = _tab_above_luma(cur_f, float(target_xy[0]))
    _req(f"{hud_url}/api/click_norm", {"nx": target_xy[0], "ny": 0.972, "label": "Open USSR Game Log"})
    time.sleep(0.55)
    f_open = _capture_raw(hud_url)
    lines: list[str] = []
    exact_span: tuple[float, float] | None = None
    f_last_open: np.ndarray | None = f_open
    try:
        if f_open is not None:
            exact_span = _find_opened_gamelog_popup_xspan(f_open, float(target_xy[0]))
            if exact_span is None:
                # Playdek's popup slide-up animation right after Banner Continue can take >0.55s;
                # wait once more so we BOTH read its full body AND guarantee closing it in `finally`!
                time.sleep(0.35)
                f_retry = _capture_raw(hud_url)
                if f_retry is not None:
                    f_open = f_retry
                    f_last_open = f_retry
                    exact_span = _find_opened_gamelog_popup_xspan(f_open, float(target_xy[0]))
            if exact_span is not None:
                x0, x1 = exact_span
                popup_cx = min(0.95, max(0.08, 0.5 * (x0 + x1)))
                page0_lines, max_by = _read_popup_page(f_open, x0, x1)
                # Validate that the opened Game Log popup actually belongs to (turn, USSR, ar)
                # (never an adjacent shifted 'Turn 1, US AR4' or stale 'Turn 2, USSR AR1' popup!).
                flat_lines = re.sub(r"[^a-z0-9]", "", " ".join(page0_lines).lower())
                if _gamelog_popup_matches_target(page0_lines, turn, ar):
                    pages: list[list[str]] = [page0_lines]
                    # Long entries (CIA Created* revealing 7-8 USSR cards, Lone Gunman, or multi-effect Headline Phase)
                    # overflow the fixed-height Game Log box -> scroll DOWN inside the popup body to capture every line!
                    needs_scroll = (
                        ar == 0
                        or max_by >= 0.915
                        or len(page0_lines) >= 6
                        or any(k in flat_lines for k in ("cia", "reveal", "hand", "gunman", "ames", "marshall", "decolon", "destalin"))
                    )
                    if needs_scroll:
                        try:
                            prev_merged_len = len(page0_lines)
                            for _scr_i in range(5):
                                if not _drag_norm(
                                    hud_url,
                                    popup_cx,
                                    0.93,
                                    popup_cx,
                                    0.75,
                                    label=f"Scroll Game Log Popup Down #{_scr_i + 1}",
                                    duration=0.32,
                                ):
                                    break
                                time.sleep(0.32)
                                f_scr = _capture_raw(hud_url)
                                if f_scr is None:
                                    break
                                f_last_open = f_scr
                                pg_lines, _ = _read_popup_page(f_scr, x0, x1)
                                if not pg_lines:
                                    break
                                pages.append(pg_lines)
                                merged_now = _merge_scrolled_gamelog_pages(pages)
                                if len(merged_now) <= prev_merged_len:
                                    break
                                prev_merged_len = len(merged_now)
                        except Exception:
                            pass
                    lines = _merge_scrolled_gamelog_pages(pages)
    finally:
        # UNCONDITIONALLY close ANY open Game Log popup before returning — even when exact_span was None
        # on the first frame, header validation failed, or scrolling raised an error — so a lingering popup
        # can NEVER block the floating card dock or hand cards on subsequent actions!
        closed_f = _ensure_gamelog_popups_closed(
            hud_url,
            initial_frame=f_last_open,
            reason="after_gamelog_read",
            recheck_if_empty=(exact_span is None),
        )
        post_img = closed_f if isinstance(closed_f, np.ndarray) else f_last_open
        if pre_tab_luma is not None and post_img is not None:
            from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popup_spans

            post_luma = _tab_above_luma(post_img, float(target_xy[0]))
            has_open_spans_now = bool(find_open_gamelog_popup_spans(post_img))
            # If the screen was already dimmed by an active center modal before clicking the tab (pre_tab_luma < 80)
            # and no Game Log popup span remains open, skip redundant blind fallback clicks!
            if (
                post_luma is not None
                and (pre_tab_luma - post_luma >= 12.0)
                and (pre_tab_luma >= 80.0 or has_open_spans_now)
            ):
                # Playdek's open/scrolled Game Log popups ONLY close when clicking their TOP HEADER BAR (measured via
                # _find_gamelog_popup_top_y so short 2-line popups at y~0.85 AND tall scrolled popups at y~0.712 both hit!)
                if exact_span is not None:
                    ex_cx = min(0.95, max(0.08, 0.5 * (exact_span[0] + exact_span[1])))
                    safe_hx = _safe_gamelog_header_click_x(exact_span[0], exact_span[1], ex_cx)
                    hdr_y_fb = _find_gamelog_popup_top_y(post_img, exact_span[0], exact_span[1])
                    close_attempts = [
                        (safe_hx, hdr_y_fb, "Close Scrolled Game Log Header"),
                        (round(ex_cx, 4), hdr_y_fb, "Close Scrolled Game Log Center Header"),
                        (float(target_xy[0]), 0.972, "Toggle Close USSR Game Log"),
                    ]
                else:
                    tx_clamped = round(min(0.95, max(0.06, float(target_xy[0]))), 4)
                    hdr_y_fb = _find_gamelog_popup_top_y(post_img, max(0.02, tx_clamped - 0.09), min(0.98, tx_clamped + 0.09))
                    close_attempts = [
                        (tx_clamped, hdr_y_fb, "Close USSR Game Log Header"),
                        (tx_clamped, 0.972, "Toggle Close USSR Game Log"),
                    ]
                for cx_c, cy_c, lbl_c in close_attempts:
                    print(
                        f"[vs_ai] Game Log popup above tab x={target_xy[0]:.3f} stayed dark ({pre_tab_luma:.0f}->{post_luma:.0f}) -> clicking ({cx_c:.3f}, {cy_c:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": cx_c, "ny": cy_c, "label": lbl_c})
                    time.sleep(0.35)
                    f_after_c = _capture_raw(hud_url)
                    if f_after_c is not None:
                        luma_after_c = _tab_above_luma(f_after_c, float(target_xy[0]))
                        if luma_after_c is None or (pre_tab_luma - luma_after_c < 12.0):
                            break
                        post_luma = luma_after_c
    # Filter map-bleed / TS logo artifacts ('Austral', 'Australia', 'TS') before deciding if we read a real body.
    _MAP_BLEED = {"austral", "australia", "australla", "newzealand", "ts"}
    lines = [ln for ln in lines if re.sub(r"[^a-z]", "", ln.lower()) not in _MAP_BLEED]
    if len(lines) < 2 and subtitle_lines:
        clean_sub = [ln for ln in subtitle_lines if re.sub(r"[^a-z]", "", ln.lower()) not in _MAP_BLEED]
        if clean_sub:
            lines = [target_hdr] + clean_sub
    if len(lines) < 2:
        return None
    # For ACTION_ROUND (ar > 0), a body-less tab containing ONLY header + card title (e.g. ['Turn3,USSRAR4',
    # 'Indo-Pakistani War'] while USSR's war_result/coup_result modal is still about to pop!) is IN-PROGRESS:
    # return None so we wait for the real modal / completed log instead of prematurely guessing its resolution!
    if ar > 0:
        body_flat = re.sub(r"[^a-z0-9:+\\-]", "", " ".join(lines).lower())
        has_action_body = any(
            k in body_flat
            for k in (
                "event:",
                "placeinfluence",
                "einfluence(",
                "coup",
                "realign",
                "spacerace",
                "ussr+",
                "us+",
                "ussr-",
                "us-",
                "dieroll",
                "scoreis",
                "gains",
                "defcon",
                "plays",
                "reveals",
                "discards",
                "trap",
                "scoring",
                "isnowinplay",
            )
        )
        if not has_action_body:
            return None
    return lines


def _find_cmc_modal_buttons(
    modal_items: list[tuple[str, float, list[float]]],
    target_cid: int,
) -> tuple[bool, tuple[float, float] | None, tuple[float, float] | None]:
    """Inspect Playdek's '★ CUBAN MISSILE CRISIS ★ — Use Ability:' center modal OCR items.

    Returns `(is_cmc_modal, option_xy, close_x_xy)`:
      - `is_cmc_modal`: True when the 'Use Ability:' / 'CUBAN MISSILE CRISIS' OPTIONS dialog is open
      - `option_xy`: center of the matching 'Remove 2 Influence from West Germany / Turkey' blue button
      - `close_x_xy`: center of the circular 'X' close button on the left border of the modal
    """
    joined_flat = re.sub(r"[^a-z]", "", " ".join(str(t).lower() for t, _, _ in (modal_items or [])))
    is_cmc_modal = (
        ("cubanmissile" in joined_flat or "missilecrisis" in joined_flat)
        and ("useability" in joined_flat or "options" in joined_flat or "remove" in joined_flat)
    )
    if not is_cmc_modal:
        return False, None, None

    close_x_xy: tuple[float, float] | None = None
    for t, _sc, cxy in modal_items:
        if re.sub(r"[^a-z]", "", str(t).lower()) == "x" and 0.12 <= float(cxy[0]) <= 0.30 and 0.32 <= float(cxy[1]) <= 0.54:
            close_x_xy = (float(cxy[0]), float(cxy[1]))
            break

    target_keys = (
        ("westgermany", "wgermany", "germany")
        if int(target_cid) == 7
        else (("turkey",) if int(target_cid) == 12 else ("cuba",))
    )
    option_xy: tuple[float, float] | None = None
    fallback_remove_xy: tuple[float, float] | None = None
    for t, _sc, cxy in modal_items:
        cx, cy = float(cxy[0]), float(cxy[1])
        if cx < 0.48 or not (0.30 <= cy <= 0.68):
            continue
        tf = re.sub(r"[^a-z]", "", str(t).lower())
        if any(k in tf for k in target_keys):
            option_xy = (cx, cy)
            break
        if "remove" in tf and "influence" in tf and fallback_remove_xy is None:
            fallback_remove_xy = (cx, cy)
    return True, (option_xy or fallback_remove_xy), close_x_xy


def _execute_cmc_cancel_or_pass(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    countries: dict[str, list[float]],
    prop: dict[str, Any],
    icon_cache: dict[str, int],
) -> bool:
    """Handle ts_engine's US Cuban Missile Crisis (#40) pre-AR cancel choice (`SELECT_CARD` -> `CMC_CANCEL`).

    On Playdek, clicking the active Cuban Missile Crisis icon opens the center dialog:
      `★ CUBAN MISSILE CRISIS ★ — Use Ability: — OPTIONS -> [Remove 2 Influence from West Germany / Turkey]`
      with a circular `X` close button on the left edge (~0.205, 0.423).
    - If AlphaStruggle chose `CONFIRM_DONE` (PASS / keep CMC active): commit PASS in shadow with zero clicks.
    - If AlphaStruggle chose `PointNode #7 (West Germany)` or `PointNode #12 (Turkey)`:
        1. Open the CMC 'Use Ability:' dialog by clicking the red CMC icon (unless already open).
        2. Click the matching blue `Remove 2 Influence from <Country>` button inside the dialog (or fall back
           to map click if Playdek ever shows a direct map prompt).
        3. If cancellation could not be confirmed, ALWAYS close the modal via its `X` button before committing
           `CONFIRM_DONE / PASS` in shadow so the modal NEVER stays open blocking the map!
    """
    intent = str(prop.get("ui_intent", ""))
    if intent == "confirm_done":
        _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
        print("[vs_ai] Cuban Missile Crisis (#40): model kept CMC active (PASS) -> proceeding to SELECT_CARD", flush=True)
        return True

    target_cid = int(prop["target_country_id"]) if prop.get("target_country_id") is not None else -1
    if intent == "country" and target_cid in (7, 12, 71) and str(target_cid) in countries:
        cname = prop.get("target_country_name", f"#{target_cid}")
        slots = detect_active_effect_icon_slots(frame)
        cmc_slot = next((s for s in slots if icon_cache.get(s["sig"]) == 40), None)
        modal_items = ocr_roi(perceptor, frame, [0.15, 0.14, 0.80, 0.70])
        is_cmc_modal, opt_xy, close_x_xy = _find_cmc_modal_buttons(modal_items, target_cid)
        f_cmc: np.ndarray | None = frame if is_cmc_modal else None

        if not is_cmc_modal and cmc_slot is not None:
            ix, iy = float(cmc_slot["click_xy"][0]), float(cmc_slot["click_xy"][1])
            print(
                f"[vs_ai] Cuban Missile Crisis (#40): clicking icon {cmc_slot['side']}:{cmc_slot['slot']} ({ix:.3f},{iy:.3f}) "
                f"to cancel via {cname}",
                flush=True,
            )
            _req(f"{hud_url}/api/click_norm", {"nx": ix, "ny": iy, "label": "Open CMC Cancel Prompt"})
            time.sleep(0.55)
            f_cmc = _capture_raw(hud_url)
            if f_cmc is not None:
                modal_items = ocr_roi(perceptor, f_cmc, [0.15, 0.14, 0.80, 0.70])
                is_cmc_modal, opt_xy, close_x_xy = _find_cmc_modal_buttons(modal_items, target_cid)

        if f_cmc is not None:
            if is_cmc_modal and opt_xy is not None:
                print(
                    f"[vs_ai] Cuban Missile Crisis (#40): clicking modal option 'Remove 2 Influence from {cname}' ({opt_xy[0]:.3f},{opt_xy[1]:.3f})",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": opt_xy[0], "ny": opt_xy[1], "label": f"Cancel CMC {cname}"})
                time.sleep(0.65)
                f_cmc2 = _capture_raw(hud_url)
                if f_cmc2 is not None:
                    if _has_glowing_right_circle(f_cmc2) or has_modal_confirm_circle(f_cmc2):
                        mx, my = find_modal_confirm_xy(f_cmc2)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Commit CMC Cancel"})
                        time.sleep(0.65)
                        f_cmc2 = _capture_raw(hud_url)
                    still_open = False
                    if f_cmc2 is not None:
                        still_open, _, _ = _find_cmc_modal_buttons(
                            ocr_roi(perceptor, f_cmc2, [0.15, 0.14, 0.80, 0.70]), target_cid
                        )
                    if not still_open:
                        _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                        print(f"[vs_ai] Cuban Missile Crisis (#40) cancelled on Steam & shadow via {cname}!", flush=True)
                        return True
            elif is_cmc_modal:
                # Modal opened but matching target option wasn't shown -> close via X button so map is never blocked!
                cx_x, cy_x = close_x_xy if close_x_xy is not None else (0.205, 0.423)
                print(f"[vs_ai] Cuban Missile Crisis (#40) option for {cname} missing -> closing modal via X ({cx_x:.3f},{cy_x:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": cx_x, "ny": cy_x, "label": "Close CMC Modal"})
                time.sleep(0.45)
            else:
                # Legacy fallback if Playdek shows a direct map prompt instead of center dialog
                c_top = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_cmc, [0.22, 0.06, 0.78, 0.14]))
                c_top_flat = re.sub(r"[^a-z]", "", c_top)
                if is_map_influence_prompt(c_top) or any(k in c_top_flat for k in ("cuban", "missile", "remove", "westgermany", "turkey")):
                    cam_dx, cam_dy = detect_camera_offset(f_cmc)
                    nx, ny = countries[str(target_cid)]
                    nx_adj = max(0.02, min(0.98, float(nx) + cam_dx))
                    ny_adj = max(0.09, min(0.768, float(ny) + cam_dy))
                    print(f"[vs_ai] Cuban Missile Crisis (#40): removing 2 US influence from {cname} ({nx_adj:.3f},{ny_adj:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": nx_adj, "ny": ny_adj, "label": f"Cancel CMC {cname}"})
                    time.sleep(0.55)
                    f_cmc2 = _capture_raw(hud_url)
                    if f_cmc2 is not None:
                        t2 = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_cmc2, [0.22, 0.06, 0.78, 0.14]))
                        if "commit" in t2 or _has_glowing_right_circle(f_cmc2) or has_modal_confirm_circle(f_cmc2):
                            mx, my = find_modal_confirm_xy(f_cmc2)
                            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Commit CMC Cancel"})
                            time.sleep(0.65)
                    _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                    print(f"[vs_ai] Cuban Missile Crisis (#40) cancelled on Steam & shadow via {cname}!", flush=True)
                    return True
                elif cmc_slot is not None:
                    # Clicked icon opened a read-only tooltip -> close it cleanly before falling back to PASS!
                    _req(f"{hud_url}/api/click_norm", {"nx": float(cmc_slot["click_xy"][0]), "ny": float(cmc_slot["click_xy"][1]), "label": "Close Read-Only CMC Tooltip"})
                    time.sleep(0.30)

    # Safe fallback: NEVER phantom-drain PointNode #7/#12 in shadow when Steam didn't cancel CMC!
    pass_act = _pick_legal(engine_url, lambda a: a.get("ui_intent") == "confirm_done")
    if pass_act is not None:
        _req(f"{engine_url}/commit_action", {"flat_action_id": pass_act["flat_action_id"]})
        print(
            f"[vs_ai] Cuban Missile Crisis (#40) cancel not executed on Steam -> committed PASS in shadow to keep CMC_ACTIVE_USSR truthfully synced!",
            flush=True,
        )
        return True
    return False


def _sync_active_effect_icons(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    icon_cache: dict[str, int],
    last_effect_sigs: list[str],
    shadow: dict[str, Any] | None = None,
) -> list[str]:
    """Read Playdek's live active-effect icon tray (under US/USSR bars) and sync into ts_engine EffectBits.

    Costs <0.2ms with zero clicks when no new effect icon appeared. When a brand-new icon signature appears,
    clicks it once (~0.4s) to read its exact Card ID from Playdek's card popup, closes it, caches sig -> card_id,
    and updates ts_engine via POST /sync_active_effects.
    """
    if has_center_card_preview(frame) or has_modal_confirm_circle(frame) or _has_colored_continue_btn(frame):
        return last_effect_sigs

    slots = detect_active_effect_icon_slots(frame)
    cur_sigs = [s["sig"] for s in slots]
    cur_eff = set((shadow or {}).get("active_effects") or [])
    # Match-24 T4 AR1 regression: even when the live icon tray did NOT change (`cur_sigs == last_effect_sigs`),
    # if shadow holds a phantom icon-backed turn effect (e.g. NUCLEAR_SUBS_ACTIVE from misread #34->#41)
    # whose card ID is NOT in the live tray's cached icons, fall through and clear it immediately (0 clicks)!
    _PHANTOM_ICON_FLAGS = {
        "NUCLEAR_SUBS_ACTIVE": 41,
        "QUAGMIRE_ACTIVE": 42,
        "BEAR_TRAP_ACTIVE": 44,
    }
    _all_cur_cached = all(s in icon_cache for s in cur_sigs)
    _cached_cids = {icon_cache[s] for s in cur_sigs} if _all_cur_cached else set()
    _has_phantom_effect = _all_cur_cached and any(
        flg in cur_eff and cid_req not in _cached_cids for flg, cid_req in _PHANTOM_ICON_FLAGS.items()
    )
    if cur_sigs == last_effect_sigs and not _has_phantom_effect:
        return last_effect_sigs

    recent_hist = (shadow or {}).get("history") or []
    # ts_engine semantics: CMC_ACTIVE_US = US played #40 Event (left icon, threatens USSR);
    # CMC_ACTIVE_USSR = USSR played #40 Event (right icon, threatens US)!
    # Match-14 T7 AR2 regression: NEVER infer CMC from `SelectCard #40` in `recent_hist` when
    # the next record for that side played #40 for Ops/Space (`OPS_INFLUENCE` / `OPS_COUP` /
    # `OPS_REALIGN` / `SPACE`) — doing so mislabeled #41 Nuclear Subs as #40 and cleared NUCLEAR_SUBS_ACTIVE!
    def _cmc_event_in_hist(side_name: str) -> bool:
        tail = list(recent_hist[-14:])
        for idx_h, rec in enumerate(tail):
            if rec.get("side") == side_name and "SelectCard #40" in str(rec.get("action_name", "")):
                next_mode = next(
                    (
                        str(r2.get("action_name", ""))
                        for r2 in tail[idx_h + 1 :]
                        if r2.get("side") == side_name and ("Resolution:" in str(r2.get("action_name", "")) or "SelectCard #" in str(r2.get("action_name", "")))
                    ),
                    "",
                )
                if any(k in next_mode for k in ("OPS_INFLUENCE", "OPS_COUP", "OPS_REALIGN", "SPACE")):
                    continue
                return True
        return False

    cmc_us_known = "CMC_ACTIVE_US" in cur_eff or _cmc_event_in_hist("US")
    cmc_ussr_known = "CMC_ACTIVE_USSR" in cur_eff or _cmc_event_in_hist("USSR")

    # Count uncached slots per side on Row 1 (turn-long effects) so if Cuban Missile Crisis (#40)
    # is already known active in shadow, we recognize its icon WITHOUT clicking it (clicking an active
    # CMC icon in Playdek can enter the interactive "Cancel Cuban Missile Crisis / Remove 2 Influence" prompt!).
    uncached_left_r1 = [s for s in slots if s["side"] == "left" and s.get("row") == 1 and s["sig"] not in icon_cache]
    uncached_left_all = [s for s in slots if s["side"] == "left" and s["sig"] not in icon_cache]
    uncached_right_r1 = [s for s in slots if s["side"] == "right" and s.get("row") == 1 and s["sig"] not in icon_cache]
    uncached_right_all = [s for s in slots if s["side"] == "right" and s["sig"] not in icon_cache]

    pre_top_txt = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.06, 0.78, 0.14]))
    pre_top_flat = re.sub(r"[^a-z]", "", pre_top_txt)
    pre_was_map_prompt = is_map_influence_prompt(pre_top_txt) or ("remove" in pre_top_flat)

    active_cids: list[int] = []
    cmc_us: bool | None = None
    cmc_ussr: bool | None = None

    for slot in slots:
        sig = slot["sig"]
        cid = icon_cache.get(sig)
        if cid is None:
            # Layer 1: Skip clicking known Cuban Missile Crisis (#40) icon entirely!
            if cmc_us_known and slot["side"] == "left" and (
                (len(uncached_left_r1) == 1 and slot in uncached_left_r1)
                or (len(uncached_left_r1) == 0 and len(uncached_left_all) == 1)
            ):
                cid = 40
                icon_cache[sig] = 40
                print(f"[vs_ai] Recognized US Cuban Missile Crisis (#40) icon {slot['slot']} without clicking", flush=True)
            elif cmc_ussr_known and slot["side"] == "right" and (
                (len(uncached_right_r1) == 1 and slot in uncached_right_r1)
                or (len(uncached_right_r1) == 0 and len(uncached_right_all) == 1)
            ):
                cid = 40
                icon_cache[sig] = 40
                print(f"[vs_ai] Recognized USSR Cuban Missile Crisis (#40) icon {slot['slot']} without clicking", flush=True)

        if cid is None:
            cx, cy = float(slot["click_xy"][0]), float(slot["click_xy"][1])
            _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Inspect Effect Icon {slot['slot']}"})
            time.sleep(0.45)
            f_pop = _capture_raw(hud_url)
            entered_interactive = False
            if f_pop is not None:
                # Layer 2: Detect if clicking this icon entered an interactive event prompt (Cuban Missile Crisis!)
                # instead of opening a read-only side card tooltip!
                pop_top_txt = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_pop, [0.22, 0.06, 0.78, 0.14]))
                pop_top_flat = re.sub(r"[^a-z]", "", pop_top_txt)
                pop_bot_items = ocr_roi(perceptor, f_pop, [0.74, 0.65, 0.99, 0.79])
                cancel_hit = next(
                    (
                        (t, cxy)
                        for t, _, cxy in pop_bot_items
                        if float(cxy[0]) >= 0.82 and re.sub(r"[^a-z]", "", t.lower()) in ("cancel", "back", "decline", "no")
                    ),
                    None,
                )
                center_cmc = False
                if has_center_card_preview(f_pop) or has_modal_confirm_circle(f_pop):
                    c_txt = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_pop, [0.18, 0.18, 0.85, 0.68])))
                    if any(k in c_txt for k in ("cubanmissile", "cancelcuban", "westgermanyorturkey", "remove2")):
                        center_cmc = True
                if (
                    (not pre_was_map_prompt and (is_map_influence_prompt(pop_top_txt) or "remove" in pop_top_flat))
                    or any(k in pop_top_flat for k in ("cuban", "missile", "cancel", "westgermany", "turkey"))
                    or cancel_hit is not None
                    or center_cmc
                ):
                    entered_interactive = True
                    cid = 40
                    icon_cache[sig] = 40
                    print(
                        f"[vs_ai] Effect icon {slot['side']}:r{slot.get('row', 0)}:{slot['slot']} triggered interactive Cuban Missile Crisis prompt "
                        f"(top='{pop_top_txt}', cancel={cancel_hit}) -> cancelling cleanly & caching #40!",
                        flush=True,
                    )
                    # Exit interactive prompt cleanly (NEVER toggle the CMC icon a second time!)
                    for _exit_try in range(2):
                        if cancel_hit is not None:
                            _req(f"{hud_url}/api/click_norm", {"nx": cancel_hit[1][0], "ny": cancel_hit[1][1], "label": f"Cancel CMC ({cancel_hit[0]})"})
                        else:
                            # Check center dialog for Cancel/No/Decline, else click Playdek's left-edge Undo/Back circle (0.032, 0.420)
                            c_btns = ocr_roi(perceptor, f_pop, [0.18, 0.25, 0.92, 0.76])
                            c_cancel = next(
                                (
                                    cxy
                                    for t, _, cxy in c_btns
                                    if "?" not in t and re.sub(r"[^a-z]", "", t.lower()) in ("cancel", "no", "decline", "back")
                                ),
                                None,
                            )
                            if c_cancel is not None:
                                _req(f"{hud_url}/api/click_norm", {"nx": c_cancel[0], "ny": c_cancel[1], "label": "Cancel CMC Dialog"})
                            else:
                                _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Back Out Of CMC Prompt"})
                        time.sleep(0.50)
                        f_after = _capture_raw(hud_url)
                        if f_after is None:
                            break
                        if has_center_card_preview(f_after):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close CMC Preview"})
                            time.sleep(0.35)
                            f_after_cap = _capture_raw(hud_url)
                            if f_after_cap is not None:
                                f_after = f_after_cap
                        after_top = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_after, [0.22, 0.06, 0.78, 0.14])))
                        if not any(k in after_top for k in ("cuban", "missile", "remove", "cancel", "westgermany", "turkey")):
                            break
                        f_pop = f_after
                        pop_bot_items = ocr_roi(perceptor, f_pop, [0.74, 0.65, 0.99, 0.79])
                        cancel_hit = next(
                            (
                                (t, cxy)
                                for t, _, cxy in pop_bot_items
                                if float(cxy[0]) >= 0.82 and re.sub(r"[^a-z]", "", t.lower()) in ("cancel", "back", "decline", "no")
                            ),
                            None,
                        )
                else:
                    if slot["side"] == "left":
                        roi = [0.00, 0.19, 0.24, 0.66] if cx <= 0.12 else [max(0.00, round(cx - 0.12, 3)), 0.19, min(0.42, round(cx + 0.14, 3)), 0.66]
                    else:
                        roi = [0.76, 0.19, 1.00, 0.66] if cx >= 0.88 else [max(0.58, round(cx - 0.14, 3)), 0.19, min(1.00, round(cx + 0.12, 3)), 0.66]
                    pop_lines = [t for t, _, _ in ocr_roi(perceptor, f_pop, roi)]
                    cid = parse_effect_card_popup(pop_lines)
                    if cid is not None:
                        icon_cache[sig] = cid
            if not entered_interactive:
                # Click empty Pacific Ocean (0.120, 0.700) to close the side card popup reliably
                # (re-clicking the icon can leave a white right-edge effect popup covering (0.96, 0.42)!).
                _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": f"Close Effect Icon {slot['slot']}"})
                time.sleep(0.28)
        if cid is not None:
            active_cids.append(cid)
            if cid == 40:
                if slot["side"] == "left":
                    cmc_us = True
                else:
                    cmc_ussr = True

    # Side-specific Red Scare/Purge (#31): if icon #31 is visible and neither flag is set yet in shadow, infer victim
    purge_us: bool | None = None
    purge_ussr: bool | None = None
    if 31 in active_cids:
        if "PURGE_US_ACTIVE" not in cur_eff and "PURGE_USSR_ACTIVE" not in cur_eff:
            # Check recent shadow history to see who played #31 Red Scare/Purge
            us_played_31 = any(
                rec.get("side") == "US" and "SelectCard #31" in str(rec.get("action_name", ""))
                for rec in recent_hist[-12:]
            )
            if us_played_31:
                purge_ussr = True
            else:
                purge_us = True

    res = _req(
        f"{engine_url}/sync_active_effects",
        {
            "active_card_ids": active_cids,
            "purge_us": purge_us,
            "purge_ussr": purge_ussr,
            "cmc_us": cmc_us,
            "cmc_ussr": cmc_ussr,
            "clear_missing": True,
        },
    )
    if res.get("added") or res.get("cleared"):
        names = [CARDS_BY_ID.get(c, {}).get("name", f"#{c}") for c in active_cids]
        print(
            f"[vs_ai] Active effect icons synced ({names}) -> added={res.get('added')} cleared={res.get('cleared')}",
            flush=True,
        )
    return cur_sigs


def _align_shadow_to_us_event(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    countries: dict[str, list[float]],
    hud: dict[str, Any],
    shadow: dict[str, Any],
    ev_cid_hint: int | None = None,
    pre_stolen_cid_hint: int | None = None,
) -> bool:
    """Align shadow engine directly into US's active event decision so DeepStruggle 1573 Elo plays the event itself!

    Handles BOTH:
      1. HEADLINE phase (e.g. US headlined Marshall Plan / East European Unrest / Indo-Pakistani War, or USSR headlined Olympic Games / Blockade):
         syncs USSR's Headline card so ts_engine immediately enters US's Headline event decision.
      2. ACTION_ROUND phase (e.g. USSR played East European Unrest, Independent Reds, CIA Created, Marshall Plan, Blockade, Olympic Games):
         syncs live 84-country board + USSR SelectCard #<ev_cid> + EVENT_FIRST so ts_engine immediately hands off to US!
    Returns True iff shadow's decision_player is now 'US' (ready for Section 5 propose_action).
    """
    if shadow.get("decision_player") == "US":
        return True

    # 1. Sync live 84-country board in place first so the model sees exact live US/USSR influence!
    if not has_center_card_preview(frame) and not has_modal_confirm_circle(frame) and not _has_colored_continue_btn(frame):
        try:
            existing_board = {
                int(k): (int(v[0]), int(v[1]))
                for k, v in (shadow.get("countries") or {}).items()
                if isinstance(v, (list, tuple)) and len(v) == 2
            }
            live_board = read_board_countries_from_frame(perceptor, frame, countries, existing_board=existing_board or None)
            pop_cnt = sum(1 for u, r in live_board.values() if u or r)
            if pop_cnt >= 8:
                cc_live = read_china_card_and_hand_counts(perceptor, frame)
                _req(
                    f"{engine_url}/sync_board_countries",
                    {
                        "countries": {str(cid): [u, r] for cid, (u, r) in live_board.items()},
                        "china_card_holder": cc_live["china_card_holder"],
                        "china_card_playable": cc_live["china_card_playable"],
                    },
                )
        except Exception:
            pass

    us_hand_ids = {int(c["id"]) for c in shadow.get("us_hand", [])}
    phase = str(shadow.get("phase", ""))

    # 2. HEADLINE: sync USSR's Headline card (if not yet selected) AND finish any remaining USSR Headline
    #    substeps (e.g. Che #107 optional 2nd coup CONFIRM_DONE) so ts_engine enters US's active Headline event!
    if phase == "HEADLINE" and shadow.get("decision_player") == "USSR":
        if shadow.get("decision_type") == "SELECT_CARD":
            us_hl_id = None
            for rec in reversed(shadow.get("history", [])[-4:]):
                m = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                if m and rec.get("side") == "US":
                    us_hl_id = int(m.group(1))
                    break
            # Allow #49 (Missile Envy) even if it already sits in US's hand (USSR Headlining #49 hands
            # Missile Envy to US immediately during Headline resolution!).
            excluded = (set(us_hand_ids) - {49}) | _era_excluded_card_ids(int(shadow.get("turn", 10)))
            if us_hl_id is not None:
                excluded.add(us_hl_id)
            live_ar_align = int(hud.get("ar") or 0)
            # ALWAYS read live on-screen Headline sources (bottom Headline tab, top-right USSR Headline
            # thumbnail, floating card dock) FIRST; only fall back to `ev_cid_hint` (cached preview) if
            # live OCR finds nothing! A stale/misread cached preview (e.g. #29 East European Unrest)
            # must NEVER override the live revealed USSR Headline card (#33 De-Stalinization*)!
            ussr_hl_cid: int | None = None
            _hl_hint_fallback = (
                int(ev_cid_hint)
                if (ev_cid_hint is not None and int(ev_cid_hint) not in excluded and live_ar_align == 0)
                else None
            )
            # When Steam is ALREADY in AR1+ while shadow is still in HEADLINE (e.g. USSR headlined #49
            # Missile Envy and then immediately played #108 Our Man in Tehran on AR1), NEVER mistake
            # the AR1 floating card for USSR's Headline — read the bottom 'Turn N, Headline Phase' tab FIRST!
            if ussr_hl_cid is None and live_ar_align >= 1:
                bot_items_hl = ocr_roi(perceptor, frame, [0.05, 0.94, 0.98, 0.998])
                cur_t_str_hl = str(int(shadow.get("turn", 0)))
                hl_tab_x_ar = None
                for t_b, _sc_b, cxy_b in reversed(bot_items_hl):
                    fl_b = re.sub(r"[^a-z0-9]", "", t_b.lower())
                    if "headline" in fl_b and (not cur_t_str_hl or f"turn{cur_t_str_hl}" in fl_b):
                        hl_tab_x_ar = float(cxy_b[0])
                        break
                if hl_tab_x_ar is not None:
                    for t_b, _sc_b, cxy_b in bot_items_hl:
                        if abs(float(cxy_b[0]) - hl_tab_x_ar) > 0.14:
                            continue
                        if "turn" in t_b.lower() and "headline" in t_b.lower():
                            continue
                        for part in re.split(r"[&+]", t_b):
                            m = _safe_match_card(part, min_score=0.72, excluded_ids=excluded)
                            if m is not None:
                                ussr_hl_cid = int(m[0])
                                break
                        if ussr_hl_cid is not None:
                            break
            # 1. Prioritize the top-right USSR Headline thumbnail [0.78..0.92, 0.03..0.22] FIRST!
            #    Join wrapped 2/3-line titles (e.g. ["LONE", "GUNMAN*"] -> "LONE GUNMAN*" #62, ["ABM", "TREATY"] -> #57,
            #    ["EUROPE", "SCORING"] -> #2) and also check the lower-right floating card dock (Space Box 4) before bottom bar!
            if ussr_hl_cid is None and live_ar_align == 0:
                tr_lines = [t.strip() for t, _, _ in ocr_roi(perceptor, frame, [0.75, 0.03, 0.94, 0.22]) if t.strip()]
                tr_cands: list[str] = []
                if len(tr_lines) >= 2:
                    tr_cands.append(" ".join(tr_lines))
                    for i_tr in range(len(tr_lines) - 1):
                        tr_cands.append(f"{tr_lines[i_tr]} {tr_lines[i_tr + 1]}")
                tr_cands.extend(tr_lines)
                for cand in tr_cands:
                    m = _safe_match_card(cand, min_score=0.68, excluded_ids=excluded)
                    if m is not None:
                        ussr_hl_cid = int(m[0])
                        break
                # Dedicated top-right USSR Headline thumbnail fallback for Scoring cards whose gold "SCORING"
                # sub-banner fails OCR and leaves only the exact region name ("EUROPE", "ASIA", "AFRICA", etc.).
                if ussr_hl_cid is None:
                    _tr_region_scoring = {
                        "asia": 1,
                        "europe": 2,
                        "middleeast": 3,
                        "centralamerica": 37,
                        "southeastasia": 38,
                        "africa": 79,
                        "southamerica": 81,
                    }
                    for cand in tr_cands:
                        cf = re.sub(r"[^a-z]", "", cand.lower())
                        sc_cid = _tr_region_scoring.get(cf)
                        if sc_cid is not None and sc_cid not in excluded:
                            ussr_hl_cid = sc_cid
                            break
            if ussr_hl_cid is None and live_ar_align == 0 and us_hl_id not in (49, 67):
                fc_hl = read_floating_event_card(perceptor, frame)
                if fc_hl is not None and int(fc_hl[0]) not in excluded:
                    ussr_hl_cid = int(fc_hl[0])
            # 2. Fallback: scan ONLY the rightmost Headline tab in the bottom Game Log bar (right-to-left),
            #    splitting on '&'/'+' (e.g. '"Lone Gunman"* & Missile Envy'), NEVER matching older Turn tabs!
            if ussr_hl_cid is None:
                bot_items = ocr_roi(perceptor, frame, [0.05, 0.94, 0.98, 0.998])
                cur_t_str = str(int(shadow.get("turn", 0)))
                hl_tab_x = None
                for t_b, _sc_b, cxy_b in reversed(bot_items):
                    fl_b = re.sub(r"[^a-z0-9]", "", t_b.lower())
                    if "headline" in fl_b and (not cur_t_str or f"turn{cur_t_str}" in fl_b):
                        hl_tab_x = float(cxy_b[0])
                        break
                sub_items = (
                    [t_b for t_b, _sc_b, cxy_b in bot_items if abs(float(cxy_b[0]) - hl_tab_x) <= 0.14]
                    if hl_tab_x is not None
                    else [t_b for t_b, _sc_b, _cxy_b in reversed(bot_items)]
                )
                for ln in sub_items:
                    if "turn" in ln.lower() and "headline" in ln.lower():
                        continue
                    for part in re.split(r"[&+]", ln):
                        m = _safe_match_card(part, min_score=0.72, excluded_ids=excluded)
                        if m is not None:
                            ussr_hl_cid = int(m[0])
                            break
                    if ussr_hl_cid is not None:
                        break
            if ussr_hl_cid is None and _hl_hint_fallback is not None:
                ussr_hl_cid = _hl_hint_fallback
            # Special case: when US headlined #49 Missile Envy and Playdek's zoomed preview or floating dock
            # already reveals the card USSR gave to US (e.g. #28 Suez Crisis / #56 Muslim Revolution), ensure
            # that stolen card is in USSR's shadow hand AND cap other USSR cards <= its Ops BEFORE committing
            # USSR's Headline so ts_engine cannot auto-steal a wrong 4-Op dummy card!
            if us_hl_id == 49:
                try:
                    # Match 31 T4 Headline regression: ALWAYS read the LIVE lower-right floating card dock
                    # FIRST (`read_floating_event_card`, e.g. #50 'WE WILL BURY YOU*') BEFORE falling back to
                    # any earlier cached preview `pre_stolen_cid_hint` (which can be a stale card like #29
                    # East European Unrest!). Also reject US-side cards when Steam explicitly prompts
                    # 'Select Use For Operations' (which guarantees USSR/Ops-only card!).
                    top_me_flat = (
                        re.sub(
                            r"[^a-z]",
                            "",
                            " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.05, 0.78, 0.14])),
                        )
                        if perceptor is not None
                        else ""
                    )
                    _for_ops_only = "foroperations" in top_me_flat
                    pre_stolen_cid: int | None = None
                    fc_pre_me = read_floating_event_card(perceptor, frame)
                    if fc_pre_me is None and _for_ops_only:
                        # Card may still be finishing its slide-down animation into the lower-right floating dock
                        time.sleep(0.45)
                        f_me_retry = _capture_raw(hud_url)
                        if f_me_retry is not None:
                            fc_pre_me = read_floating_event_card(perceptor, f_me_retry)
                    # Under Missile Envy (#49), Playdek ONLY prompts 'Select Use For Operations' when USSR
                    # handed US a strictly USSR-aligned card (both US AND Neutral cards like #24 Indo-Pakistani
                    # War trigger their Event immediately!). Reject ANY non-USSR card when `_for_ops_only`.
                    if fc_pre_me is not None:
                        _fc_id = int(fc_pre_me[0])
                        _fc_side = str(CARDS_BY_ID.get(_fc_id, {}).get("side", "")).upper()
                        if _fc_id != 49 and _fc_id not in us_hand_ids and _fc_id != ussr_hl_cid and not (_for_ops_only and _fc_side != "USSR"):
                            pre_stolen_cid = _fc_id
                    if pre_stolen_cid is None and pre_stolen_cid_hint is not None:
                        _h_id = int(pre_stolen_cid_hint)
                        _h_side = str(CARDS_BY_ID.get(_h_id, {}).get("side", "")).upper()
                        if _h_id != 49 and _h_id not in us_hand_ids and _h_id != ussr_hl_cid and not (_for_ops_only and _h_side != "USSR"):
                            pre_stolen_cid = _h_id
                    if pre_stolen_cid is None:
                        _gs_id = _read_grain_sales_stolen_card(
                            perceptor,
                            frame,
                            us_hand_ids=us_hand_ids | ({int(ussr_hl_cid)} if ussr_hl_cid is not None else set()) | {49},
                        )
                        if _gs_id is not None:
                            _gs_side = str(CARDS_BY_ID.get(int(_gs_id), {}).get("side", "")).upper()
                            if not (_for_ops_only and _gs_side != "USSR"):
                                pre_stolen_cid = int(_gs_id)
                    if (
                        pre_stolen_cid is not None
                        and pre_stolen_cid not in us_hand_ids
                        and pre_stolen_cid != ussr_hl_cid
                        and pre_stolen_cid != 49
                    ):
                        _preinject_missile_envy_stolen_card(engine_url, shadow, pre_stolen_cid, ussr_hl_cid=ussr_hl_cid)
                except Exception:
                    pass
            if ussr_hl_cid is not None:
                ens = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": ussr_hl_cid})
                if ens.get("ok", True):
                    _commit_legal(engine_url, lambda a: a.get("target_card_id") == ussr_hl_cid, f"ModelAlign USSR Headline #{ussr_hl_cid}")
            else:
                # USSR's Headline not revealed yet because US's higher-Ops Headline is resolving first -> pick lowest-Ops
                # NON-SCORING legal USSR Headline card so we NEVER trigger a phantom Scoring VP swing (e.g. Europe Scoring +6 VP)!
                legal = _req(f"{engine_url}/legal_actions")["actions"]
                hl_opts = [a for a in legal if a.get("target_card_id") is not None and int(a["target_card_id"]) not in excluded]
                if hl_opts:
                    hl_opts.sort(
                        key=lambda a: (
                            2 if int(a["target_card_id"]) in SCORING_CARD_IDS else (1 if int(a["target_card_id"]) in (10, 20, 45, 49, 95, 103) else 0),
                            int(CARDS_BY_ID.get(int(a["target_card_id"]), {}).get("ops", 4)),
                            int(a["target_card_id"]),
                        )
                    )
                    pick = hl_opts[0]
                    _req(f"{engine_url}/commit_action", {"flat_action_id": pick["flat_action_id"]})
                    print(f"[vs_ai] ModelAlign HEADLINE -> committed low-Ops USSR Headline {pick['action_name']} so US model plays Headline event!", flush=True)
        sh_now = _req(f"{engine_url}/summary")
        # If USSR's higher-Ops Headline resolves first in ts_engine while Steam has already moved on to US's Headline,
        # drain USSR's pending Headline steps in shadow until ts_engine hands off to US, then re-sync the live board!
        # Special case: Missile Envy (#49) asking USSR which highest-Op card to give US -> read the REAL stolen
        # card from Playdek's lower-right floating dock (e.g. #50 "We Will Bury You") so US plays its exact Ops!
        for _ in range(12):
            if sh_now.get("is_terminal") or sh_now.get("phase") != "HEADLINE":
                break
            if sh_now.get("decision_player") == "US":
                break
            w_d = sh_now.get("waiting_for_die")
            if w_d is not None:
                _req(f"{engine_url}/commit_die_roll", {"roller_die": 3, "opp_die": 3})
            elif sh_now.get("decision_type") == "SELECT_CARD" and int(sh_now.get("resolving_card_id", 0)) == 49:
                fc_me = read_floating_event_card(perceptor, frame)
                stolen_cid = int(fc_me[0]) if fc_me is not None else None
                committed_me = False
                if stolen_cid is not None and stolen_cid not in us_hand_ids:
                    ens_me = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": stolen_cid})
                    if ens_me.get("ok", True):
                        rec_me = _commit_legal(
                            engine_url,
                            lambda a, sc=stolen_cid: a.get("target_card_id") == sc,
                            f"MissileEnvy Stolen #{stolen_cid}",
                        )
                        committed_me = rec_me is not None
                if not committed_me:
                    leg = _req(f"{engine_url}/legal_actions")["actions"]
                    if not leg:
                        break
                    _req(f"{engine_url}/commit_action", {"flat_action_id": leg[0]["flat_action_id"]})
            else:
                leg = _req(f"{engine_url}/legal_actions")["actions"]
                if not leg:
                    break
                pick = next(
                    (
                        a
                        for a in leg
                        if a.get("ui_intent") == "confirm_done"
                        or a.get("semantic_button") in ("done", "decline", "cancel", "skip")
                    ),
                    leg[0],
                )
                _req(f"{engine_url}/commit_action", {"flat_action_id": pick["flat_action_id"]})
            sh_now = _req(f"{engine_url}/summary")
        if sh_now.get("decision_player") == "US":
            if not has_center_card_preview(frame) and not has_modal_confirm_circle(frame):
                try:
                    live_board = read_board_countries_from_frame(perceptor, frame, countries)
                    if sum(1 for u, r in live_board.values() if u or r) >= 8:
                        cc_live = read_china_card_and_hand_counts(perceptor, frame)
                        _req(
                            f"{engine_url}/sync_board_countries",
                            {
                                "countries": {str(cid): [u, r] for cid, (u, r) in live_board.items()},
                                "china_card_holder": cc_live["china_card_holder"],
                                "china_card_playable": cc_live["china_card_playable"],
                            },
                        )
                except Exception:
                    pass
            print(
                f"[vs_ai] Model-driven Headline handoff ready -> US {sh_now['decision_type']} (rcid={sh_now.get('resolving_card_id')})",
                flush=True,
            )
            return True
        if sh_now.get("phase") == "ACTION_ROUND" and sh_now.get("decision_player") == "USSR":
            # Headline completed (e.g. USSR #49 Missile Envy -> MISSILE_ENVY_MUST_PLAY_US) and Steam is
            # already in AR1 USSR event (e.g. #108 Our Man in Tehran) -> fall through to Section 3!
            shadow = sh_now
            phase = "ACTION_ROUND"
        else:
            return False

    # 3. ACTION_ROUND: first check if USSR is merely finishing the event half of a US Resolve-Event-First card (e.g. Che / Lone Gunman / De-Stalinization / Warsaw Pact)!
    if phase == "ACTION_ROUND" and shadow.get("decision_player") == "USSR" and shadow.get("decision_type") != "SELECT_CARD":
        _finish_current_ussr_card_substeps(engine_url)
        sh_now = _req(f"{engine_url}/summary")
        if sh_now.get("decision_player") == "US":
            # Immediately sync live top-bar DEFCON (e.g. USSR just couped a battleground during Lone Gunman #62 / Che #107
            # dropping DEFCON 3->2!) BEFORE AlphaStruggle chooses US's post-event Ops — prevents DEFCON-1 suicide!
            d_live_post = detect_defcon_from_top_bar(frame)
            if d_live_post is None and hud.get("defcon") is not None:
                d_live_post = int(hud["defcon"])
            if d_live_post is not None and 2 <= int(d_live_post) <= 5 and int(d_live_post) != int(sh_now.get("defcon", 5)):
                try:
                    _req(f"{engine_url}/sync_scalars", {"defcon": int(d_live_post)})
                    print(
                        f"[vs_ai] Post-event DEFCON sync -> {sh_now.get('defcon')}->{d_live_post} before US {sh_now['decision_type']}",
                        flush=True,
                    )
                    sh_now = _req(f"{engine_url}/summary")
                except Exception:
                    pass
            # Immediately align live board countries after USSR's event substeps (e.g. Suez Crisis #28 removals
            # or Warsaw Pact #16 placements) BEFORE US chooses its post-event Ops so shadow matches the exact map!
            if not has_center_card_preview(frame) and not has_modal_confirm_circle(frame):
                try:
                    live_board_pe = read_board_countries_from_frame(perceptor, frame, countries)
                    pop_pe = sum(1 for u, r in live_board_pe.values() if u or r)
                    sh_c = sh_now.get("countries") or {}
                    sh_pop = sum(1 for v in sh_c.values() if (v[0] or v[1]))
                    diff_pe = sum(
                        1
                        for cid_i in set(int(k) for k in sh_c.keys()) | set(live_board_pe.keys())
                        if tuple(sh_c.get(str(cid_i), (0, 0))) != tuple(live_board_pe.get(cid_i, (0, 0)))
                    )
                    if pop_pe >= 8 and (sh_pop == 0 or diff_pe <= max(14, int(sh_pop * 0.45))):
                        if diff_pe > 0:
                            cc_pe = read_china_card_and_hand_counts(perceptor, frame)
                            _req(
                                f"{engine_url}/sync_board_countries",
                                {
                                    "countries": {str(cid): [u, r] for cid, (u, r) in live_board_pe.items()},
                                    "china_card_holder": cc_pe["china_card_holder"],
                                    "china_card_playable": cc_pe["china_card_playable"],
                                },
                            )
                            print(
                                f"[vs_ai] Post-event board alignment before US {sh_now['decision_type']}: updated {diff_pe} countries (pop={pop_pe})",
                                flush=True,
                            )
                            sh_now = _req(f"{engine_url}/summary")
                except Exception:
                    pass
            print(
                f"[vs_ai] Model-driven post-event US Ops handoff ready -> US {sh_now['decision_type']} (pcid={sh_now.get('pending_op_card_id')}, rcid={sh_now.get('resolving_card_id')}, DEFCON={sh_now.get('defcon')})",
                flush=True,
            )
            return True
        shadow = sh_now

    # 3b. ACTION_ROUND: identify USSR's played card from floating card dock or bottom Game Log tab, then play EVENT_FIRST into shadow!
    if phase == "ACTION_ROUND" and shadow.get("decision_player") == "USSR":
        # Guard: if Steam's top HUD is STILL on US's own active AR (e.g. a leftover Op click from US's own card
        # like Marshall Plan), NEVER misread US's floating card as USSR playing that same card on the next AR!
        # Exception: when `ev_cid_hint` is explicitly known (e.g. USSR #10 Blockade prompting US to discard, or
        # USSR #49 Missile Envy resolving in Headline after Grain Sales overshot shadow to AR1!), do NOT reject
        # on `active_side == "US"` OR `hud["ar"] < shadow["ar"]`!
        if ev_cid_hint is None and (
            hud.get("active_side") == "US"
            or (hud.get("ar") is not None and int(hud["ar"]) < int(shadow.get("ar", 1)))
        ):
            return False
        ev_cid: int | None = ev_cid_hint if ev_cid_hint in (10, 49) else None
        if ev_cid is None:
            ev_info = read_floating_event_card(perceptor, frame)
            if ev_info is not None and int(ev_info[0]) not in us_hand_ids:
                ev_cid = int(ev_info[0])
        if ev_cid is None and ev_cid_hint is not None:
            ev_cid = ev_cid_hint
        if ev_cid is None:
            # Check bottom Game Log tab subtitle for current USSR AR
            live_ar = int(hud["ar"]) if hud.get("ar") is not None else int(shadow.get("ar", 1))
            log_tabs = ocr_roi(perceptor, frame, [0.05, 0.935, 0.96, 0.998])
            for text, _sc, cxy in reversed(log_tabs):
                tl = re.sub(r"[^a-z0-9]", "", text.lower())
                if f"ussrar{live_ar}" in tl:
                    subs = [t for t, _, scxy in log_tabs if float(scxy[1]) >= 0.975 and abs(float(scxy[0]) - float(cxy[0])) < 0.085 and t != text]
                    for stxt in subs:
                        m = _safe_match_card(stxt, min_score=0.70, excluded_ids=us_hand_ids)
                        if m is not None:
                            ev_cid = int(m[0])
                            break
                    break
        if ev_cid is None or ev_cid in us_hand_ids:
            return False
        # Never attribute a card that US literally just played in recent history to USSR!
        cur_turn_num = int(shadow.get("turn", 1))
        if any(
            rec.get("side") == "US"
            and int(rec.get("turn", -1)) == cur_turn_num
            and f"SelectCard #{ev_cid}" in str(rec.get("action_name", ""))
            for rec in (shadow.get("history") or [])[-12:]
        ):
            return False

        sh_now = _req(f"{engine_url}/summary")
        if sh_now.get("decision_player") == "USSR" and sh_now.get("decision_type") == "SELECT_CARD":
            ens = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": ev_cid})
            if not ens.get("ok", True):
                return False
            if _commit_legal(engine_url, lambda a: a.get("target_card_id") == ev_cid, f"ModelAlign USSR Card #{ev_cid}") is None:
                return False

        for _ in range(3):
            sh_now = _req(f"{engine_url}/summary")
            if sh_now.get("decision_player") == "US":
                print(
                    f"[vs_ai] Model-driven Event handoff ready (#{ev_cid} {CARDS_BY_ID.get(ev_cid, {}).get('name', '')}) -> US {sh_now['decision_type']} (rcid={sh_now.get('resolving_card_id')})",
                    flush=True,
                )
                return True
            if sh_now.get("decision_player") != "USSR":
                break
            dt = str(sh_now.get("decision_type", ""))
            if dt in ("SELECT_PLAY_MODE", "CHOOSE_TIMING_BRANCH"):
                rec = _commit_legal(
                    engine_url,
                    lambda a: a.get("semantic_button") in ("play_mode_event", "play_mode_event_first"),
                    f"ModelAlign EVENT_FIRST #{ev_cid}",
                )
                if rec is None:
                    break
            else:
                break
        sh_now = _req(f"{engine_url}/summary")
        if sh_now.get("decision_player") == "US":
            print(
                f"[vs_ai] Model-driven Event handoff ready (#{ev_cid} {CARDS_BY_ID.get(ev_cid, {}).get('name', '')}) -> US {sh_now['decision_type']} (rcid={sh_now.get('resolving_card_id')})",
                flush=True,
            )
            return True
    return False


def _resolve_unexpected_floating_ops(
    hud_url: str,
    perceptor: ScreenPerceptor,
    countries: dict[str, list[float]],
    fx: float,
    fy: float,
) -> None:
    """Resolve an unexpected opponent-triggered floating card prompt (e.g. CIA Created* via Five Year Plan, or leftover Junta Pass)."""
    f_init = _capture_raw(hud_url)
    if f_init is not None:
        if has_center_card_preview(f_init):
            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview Before Floating Ops"})
            time.sleep(0.45)
            f_init_cap = _capture_raw(hud_url)
            if f_init_cap is not None:
                f_init = f_init_cap
        pass_items = ocr_roi(perceptor, f_init, [0.80, 0.67, 0.99, 0.78])
        pass_hit = next(
            (
                (t, cxy)
                for t, _, cxy in pass_items
                if float(cxy[0]) >= 0.87 and re.sub(r"[^a-z]", "", t.lower()) in ("pass", "done", "skip", "decline")
            ),
            None,
        )
        if pass_hit is not None:
            print(f"[vs_ai] Unexpected floating card has right-bottom '{pass_hit[0]}' -> clicking {pass_hit[1]}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": pass_hit[1][0], "ny": pass_hit[1][1], "label": f"Floating {pass_hit[0]}"})
            time.sleep(0.85)
            return

    print(f"[vs_ai] Resolving unexpected floating card at ({fx:.3f}, {fy:.3f})", flush=True)
    _req(f"{hud_url}/api/click_norm", {"nx": fx, "ny": fy, "label": "Open Floating Ops/Event Card"})
    time.sleep(0.55)
    f_menu = _capture_raw(hud_url)
    if f_menu is not None:
        right_items = ocr_roi(perceptor, f_menu, [0.64, 0.22, 0.99, 0.68])
        btn = (
            _match_right_button(right_items, "op_mode_influence")
            or _match_right_button(right_items, "play_mode_ops_influence")
            or _match_right_button(right_items, "play_mode_event")
        )
        if btn is not None:
            print(f"[vs_ai] Unexpected floating card -> clicking menu button '{btn[0]}' at {btn[1]}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Floating {btn[0]}"})
            time.sleep(0.55)
        else:
            if has_center_card_preview(f_menu):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Zoomed Floating Preview"})
                time.sleep(0.45)
            # Fallback to standard Place Influence y-coordinate
            _req(f"{hud_url}/api/click_norm", {"nx": 0.850, "ny": 0.356, "label": "Fallback Place Influence"})
            time.sleep(0.55)

    # Spend free Ops or event clicks one-by-one until Commit / Done appears!
    for _step in range(5):
        f_ops = _capture_raw(hud_url)
        if f_ops is None:
            break
        top_items = ocr_roi(perceptor, f_ops, [0.24, 0.06, 0.76, 0.13])
        top_txt = " ".join(t.lower() for t, _, _ in top_items)
        if "commit" in top_txt:
            _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Commit Floating Ops"})
            time.sleep(0.85)
            return
        if "waiting" in top_txt or "play your action" in top_txt or "select a card" in top_txt:
            return
        glowing = find_glowing_countries(f_ops, countries)
        if glowing:
            gx, gy = countries[str(glowing[0])]
            print(f"[vs_ai] Unexpected floating ops -> clicking glowing country #{glowing[0]} ({gx:.3f},{gy:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": gx, "ny": gy, "label": f"Free Ops #{glowing[0]}"})
            time.sleep(0.45)
        elif _has_glowing_right_circle(f_ops):
            _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Finish Floating Ops"})
            time.sleep(0.85)
            return
        else:
            break


def _pan_map_for_country(hud_url: str, ny: float, cam_dy: float) -> tuple[float, str | None]:
    """If a country's vertical position `ny + cam_dy` is clipped under the top HUD (<0.112)
    or bottom hand tray (>0.758), closed-loop drag the empty Atlantic ocean vertically until the
    country is cleanly inside [0.112, 0.758], returning `(new_cam_dy, pan_dir)`.

    Handles BOTH edge countries (Nordics ny<0.112, Argentina ny>0.758) AND drifted game cameras
    (e.g. Playdek auto-scrolling south to cam_dy=-0.08 so East Germany/Poland clip under top HUD!).
    If Playdek ignores a drag because a prior influence chip-flight animation is still playing
    (`detect_camera_dy` shows the camera did not budge), wait for the animation to finish and
    actually retry the drag — NEVER pretend `cur_dy = fallback_dy` when the camera did not move!
    """
    if 0.112 <= ny + cam_dy <= 0.758:
        return cam_dy, None
    try:
        cur_dy = cam_dy
        pan_dir: str | None = None
        # Drag strictly in 100% empty open-ocean lanes — NEVER over Brazil (0.30, 0.66),
        # Europe banner (0.30, 0.28), or Morocco/W. African States (0.34, 0.37..0.46)!
        # Primary: South Pacific Ocean (x=0.08, y=0.46..0.72); Secondary: Indian Ocean (x=0.65, y=0.50..0.72).
        pan_lanes = ((0.08, 0.46, 0.72), (0.65, 0.50, 0.72), (0.08, 0.46, 0.72), (0.65, 0.50, 0.72))
        for drag_i in range(4):
            ny_adj = ny + cur_dy
            if 0.112 <= ny_adj <= 0.758:
                return cur_dy, pan_dir
            drag_x, y_top, y_bot = pan_lanes[drag_i]
            if ny_adj < 0.112:
                print(
                    f"[vs_ai] Country y={ny_adj:.3f} (ny={ny:.3f}, dy={cur_dy:+.3f}) clipped under top HUD -> panning map DOWN (x={drag_x:.2f})",
                    flush=True,
                )
                _drag_norm(hud_url, drag_x, y_top, drag_x, y_bot, label="Pan Map Down (Top/Europe)", duration=0.38)
                pan_dir = "down"
                fallback_dy = 0.1031
            else:
                print(
                    f"[vs_ai] Country y={ny_adj:.3f} (ny={ny:.3f}, dy={cur_dy:+.3f}) clipped under hand tray -> panning map UP (x={drag_x:.2f})",
                    flush=True,
                )
                _drag_norm(hud_url, drag_x, y_bot, drag_x, y_top, label="Pan Map Up (South)", duration=0.38)
                pan_dir = "up"
                fallback_dy = -0.0828
            time.sleep(0.45)
            f_pan = _capture_raw(hud_url)
            if f_pan is None:
                cur_dy = fallback_dy
                continue
            new_dy = detect_camera_dy(f_pan)
            if 0.112 <= ny + new_dy <= 0.758:
                return new_dy, pan_dir
            if abs(new_dy - cur_dy) >= 0.015:
                cur_dy = new_dy
                continue
            # Camera did not budge (e.g. Playdek chip-flight animation was still locking drags) -> wait & retry!
            print(
                f"[vs_ai] Map pan drag #{drag_i + 1}/4 did not move camera (dy stayed {new_dy:+.3f}) -> waiting for animation & retrying",
                flush=True,
            )
            cur_dy = new_dy
            time.sleep(0.55)
        return cur_dy, pan_dir
    except Exception:
        return cam_dy, None


def _restore_map_pan(hud_url: str, pan_dir: str | None) -> bool:
    """After temporarily panning to click an edge country (Nordics / Argentina), closed-loop drag the map
    back to default center (|dy| < 0.015), adapting drag magnitude to Playdek's real scroll sensitivity
    so the camera converges smoothly instead of oscillating (-0.05 <-> +0.05).

    Returns True when the camera is centered (|dy| < 0.020), False if map panning was locked (e.g. by a
    Coup/Realignment Die Preview modal) or left a significant residual offset.
    """
    if pan_dir is None:
        return True
    try:
        print(f"[vs_ai] Restoring map camera back to default center (from {'Nordics' if pan_dir == 'down' else 'South'})", flush=True)
        prev_dy: float | None = None
        prev_mag: float | None = None
        sens_est = 2.4  # Playdek Unity drag moves camera ~2.4x the normalized drag distance
        no_improve = 0
        for attempt in range(4):
            f_chk = _capture_raw(hud_url)
            if f_chk is None:
                break
            cur_dy = detect_camera_dy(f_chk)
            if attempt == 0 and cur_dy == 0.0:
                # Exact 0.0 on attempt 0 means the Europe ocean banner was occluded (e.g. fading Banner Continue
                # or modal) — wait once for it to clear, and NEVER falsely report 'centered after 0 drags' while
                # the camera is still panned!
                time.sleep(0.50)
                f_chk2 = _capture_raw(hud_url)
                if f_chk2 is not None:
                    cur_dy = detect_camera_dy(f_chk2)
                if cur_dy == 0.0:
                    print("[vs_ai] Map camera Europe banner occluded (dy=0.0) -> deferring camera restore", flush=True)
                    return False
            if abs(cur_dy) < 0.015:
                print(f"[vs_ai] Map camera centered (dy={cur_dy:+.4f}) after {attempt} drag(s)", flush=True)
                return True
            boost_mag = False
            if prev_dy is not None and prev_mag is not None and prev_mag > 1e-4:
                actual_delta = abs(cur_dy - prev_dy)
                if actual_delta >= 0.005:
                    sens_est = max(0.4, min(6.0, actual_delta / prev_mag))
                if abs(cur_dy) >= abs(prev_dy) - 0.004:
                    no_improve += 1
                    if no_improve == 1 and actual_delta < 0.004:
                        # Previous small drag did not cross Unity's drag deadzone -> escalate once
                        boost_mag = True
                    elif no_improve >= 2:
                        print(f"[vs_ai] Map camera restore stopped early (dy={cur_dy:+.4f}, no further improvement)", flush=True)
                        return abs(cur_dy) < 0.020
                else:
                    no_improve = 0
            prev_dy = cur_dy
            # Proportional step with tiny 0.006 floor (prevents oscillation); escalate only if deadzone ate prev drag
            if boost_mag and prev_mag is not None:
                mag = min(0.28, max(0.16, prev_mag * 3.0))
            else:
                mag = max(0.006, min(0.060, (abs(cur_dy) / sens_est) * 0.85))
            prev_mag = mag
            # Drag strictly in empty open ocean (South Pacific x=0.08, alternating to Indian Ocean x=0.65 on retry)
            drag_x = 0.65 if (no_improve >= 1 or attempt % 2 == 1) else 0.08
            y_min_ocean = 0.50 if drag_x > 0.5 else 0.46
            y_max_ocean = 0.72
            if cur_dy > 0:
                # Currently panned down (+dy, Nordics visible) -> drag UP in empty ocean
                y0 = y_max_ocean
                y1 = max(y_min_ocean, y0 - mag)
            else:
                # Currently panned up (-dy, South visible) -> drag DOWN in empty ocean
                y0 = y_min_ocean
                y1 = min(y_max_ocean, y0 + mag)
            _drag_norm(hud_url, drag_x, y0, drag_x, y1, label=f"Restore Map Center #{attempt+1}", duration=0.38)
            time.sleep(0.36)
        f_end = _capture_raw(hud_url)
        if f_end is not None:
            end_dy = detect_camera_dy(f_end)
            if abs(end_dy) >= 0.015:
                print(f"[vs_ai] Map camera restore finished with residual dy={end_dy:+.4f}", flush=True)
            return abs(end_dy) < 0.020
    except Exception:
        pass
    return False


def _find_glowing_with_dy(frame: np.ndarray, countries: dict[str, list[float]], cam_dy: float) -> list[int]:
    """Call `find_glowing_countries` with `cam_dy` while remaining compatible with 2-arg test monkeypatches."""
    try:
        return find_glowing_countries(frame, countries, cam_dy=cam_dy)
    except TypeError:
        return find_glowing_countries(frame, countries)


def _resolve_unexpected_map_prompt(
    hud_url: str,
    perceptor: ScreenPerceptor,
    countries: dict[str, list[float]],
    top_txt: str,
    initial_frame: np.ndarray | None = None,
) -> bool:
    """Resolve an opponent-triggered US map event prompt (e.g. Marshall Plan*, East European Unrest, Truman Doctrine,
    Independent Reds*, Voice of America, OAS Founded, Colonial Rear Guards, Puppet Governments).

    Reads the exact floating event card in the lower-right dock to get 100% rules-legal candidate countries
    (prioritizing battlegrounds), clicks candidates sequentially while watching the top-bar countdown decrement
    (skipping illegal/already-clicked countries), and commits when 'Commit Your Decision' or 'Done' appears.
    """
    f0 = initial_frame if initial_frame is not None else _capture_raw(hud_url)
    if f0 is None:
        return False
    if "setup" in re.sub(r"[^a-z]", "", top_txt.lower()):
        return False

    floating = read_floating_event_card(perceptor, f0)
    event_cid = floating[0] if floating is not None else None
    event_name = floating[1] if floating is not None else "UnknownEvent"
    event_cands = get_event_candidate_countries(event_cid, countries)
    if ("remove" in top_txt.lower() or event_cid == 66) and not has_center_card_preview(f0) and not has_modal_confirm_circle(f0):
        try:
            lb = read_board_countries_from_frame(perceptor, f0, countries)
            if sum(1 for u, r in lb.values() if u or r) >= 8:
                if event_cid == 66:
                    # Puppet Governments (#66): ONLY countries with 0 US and 0 USSR influence are legal!
                    filtered = [c for c in event_cands if lb.get(c, (0, 0)) == (0, 0)]
                else:
                    filtered = [c for c in event_cands if lb.get(c, (0, 0))[1] > 0]
                if filtered:
                    event_cands = filtered
        except Exception:
            pass
    init_cam_dy = detect_camera_dy(f0)
    glow_cands = _find_glowing_with_dy(f0, countries, init_cam_dy)
    glow_set = set(glow_cands)
    seen_c: set[int] = set()
    candidates: list[int] = []
    for cid in [c for c in event_cands if c in glow_set] + glow_cands + event_cands:
        if cid not in seen_c:
            seen_c.add(cid)
            candidates.append(cid)
    print(
        f"[vs_ai] Resolving map prompt #{event_cid} ({event_name}, top='{top_txt}') "
        f"with {len(glow_cands)} glowing + {len(candidates)} total candidates",
        flush=True,
    )

    clicked_any = False
    cand_idx = 0
    last_before_cnt: int | None = None
    # Up to 24 attempts handles 7-click Marshall Plan* or Ops remainders cleanly
    for _attempt in range(24):
        f = f0 if (_attempt == 0 and f0 is not None) else _capture_raw(hud_url)
        if f is None:
            break
        cur_top = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f, [0.24, 0.06, 0.76, 0.13]))
        if "commit" in cur_top:
            mx, my = find_modal_confirm_xy(f)
            print(f"[vs_ai] Event {event_name} complete -> clicking Commit ({mx:.3f}, {my:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Commit {event_name}"})
            time.sleep(0.85)
            return True
        if _has_colored_continue_btn(f):
            btn_items = ocr_roi(perceptor, f, [0.80, 0.67, 0.99, 0.78])
            done_hit = next((cxy for t, _, cxy in btn_items if any(k in t.lower() for k in ("done", "continue"))), None)
            if done_hit is not None and (clicked_any or cand_idx >= len(candidates)):
                print(f"[vs_ai] Event {event_name} -> clicking Done/Continue {done_hit}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": done_hit[0], "ny": done_hit[1], "label": f"Done {event_name}"})
                time.sleep(0.8)
                return True
        if not is_map_influence_prompt(cur_top):
            # Right after the final click (rem=1 -> 0), Playdek briefly flashes 'waitingforopponenttodecide...'
            # for ~0.35s BEFORE displaying 'Commit Your Decision' + the right-edge Commit checkmark circle!
            # Wait once and click Commit if it appears so Puppet Governments / East European Unrest never hang!
            if clicked_any and (last_before_cnt == 1 or _has_glowing_right_circle(f) or has_modal_confirm_circle(f)):
                time.sleep(0.45)
                f_chk_c = _capture_raw(hud_url)
                if f_chk_c is not None:
                    cur_top_c = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_chk_c, [0.24, 0.06, 0.76, 0.13]))
                    if "commit" in cur_top_c or _has_glowing_right_circle(f_chk_c) or has_modal_confirm_circle(f_chk_c):
                        mx, my = find_modal_confirm_xy(f_chk_c)
                        print(f"[vs_ai] Event {event_name} post-click Commit -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Commit {event_name}"})
                        time.sleep(0.85)
                        return True
            if any(k in cur_top for k in ("play", "waiting", "headline", "select a card", "selectacard")):
                return clicked_any
            # Transient OCR glitch on top bar: keep advancing candidates instead of resetting cand_idx to 0!
        if cand_idx >= len(candidates):
            # Exhausted candidates -> click Done or glowing circle if available
            if _has_glowing_right_circle(f):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": f"Finish {event_name}"})
                time.sleep(0.85)
                return True
            break

        before_cnt = extract_prompt_count(cur_top)
        last_before_cnt = before_cnt
        cid_g = candidates[cand_idx]
        cam_dx, cam_dy = detect_camera_offset(f)
        gx, gy = countries[str(cid_g)]
        cam_dy, panned_dir = _pan_map_for_country(hud_url, gy, cam_dy)
        gx_adj = max(0.02, min(0.98, gx + cam_dx))
        gy_adj = max(0.09, min(0.768, gy + cam_dy))
        cname = COUNTRIES_BY_ID.get(cid_g, {}).get("name", f"#{cid_g}")
        print(f"[vs_ai] Event {event_name} (rem={before_cnt}, dx={cam_dx:+.3f}, dy={cam_dy:+.3f}) -> clicking #{cid_g} {cname} ({gx_adj:.3f},{gy_adj:.3f})", flush=True)
        _req(f"{hud_url}/api/click_norm", {"nx": gx_adj, "ny": gy_adj, "label": f"Event {event_name}: {cname}"})
        if panned_dir is not None:
            time.sleep(0.25)
            _restore_map_pan(hud_url, panned_dir)
        clicked_any = True
        time.sleep(0.35)

        # Check if remaining count decreased; for Marshall Plan / max-1-per-country events, always advance cand_idx!
        # Even for multi-point events, advancing across battlegrounds spreads influence cleanly and avoids loops.
        cand_idx += 1
    return clicked_any


def _effective_us_card_ops(card_id: int, active_effects: list[str] | tuple[str, ...] = ()) -> int:
    """Compute US effective Ops for a card under Containment (+1) / Red Scare (-1)."""
    base_ops = int(CARDS_BY_ID.get(int(card_id), {}).get("ops", 0))
    if base_ops <= 0:
        return 0
    eff_set = {str(e).upper() for e in (active_effects or ())}
    delta = 0
    if any("CONTAINMENT" in e for e in eff_set):
        delta += 1
    if any(("PURGE_US" in e or "RED_SCARE_US" in e) for e in eff_set):
        delta -= 1
    return max(1, min(4, base_ops + delta))


def _resolve_unexpected_discard_prompt(
    hud_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    *,
    top_txt: str = "",
    active_effects: list[str] | tuple[str, ...] = (),
    engine_url: str | None = None,
) -> bool:
    """Handle an unexpected US discard prompt (e.g. Blockade / Bear Trap / Quagmire).

    Strictly respects effective-Ops thresholds (Blockade >= 3 Ops, Quagmire/Bear Trap >= 2 Ops):
    when US holds NO qualifying card, declines/skips immediately instead of clicking unclickable 1-Op cards!
    """
    top_low = top_txt.lower()
    top_flat = re.sub(r"[^a-z0-9]", "", top_low)
    min_ops = 1
    if any(k in top_flat for k in ("quagmire", "beartrap", "2ops", "2or")) or " 2 " in f" {top_low} ":
        min_ops = 2
    elif any(k in top_flat for k in ("blockade", "westgermany", "3ops", "3or")) or " 3 " in f" {top_low} ":
        min_ops = 3
    elif "discard" in top_flat and not any(k in top_flat for k in ("asknot", "tehran", "fiveyear", "terrorism", "reveal")):
        # Unrecognized standalone discard prompt (typically Blockade when top banner truncated to "Discard a card...")
        min_ops = 3

    raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
    clean_cards = [
        c
        for c in _dedup_cards(raw_cards)
        if int(c["card_id"]) not in SCORING_CARD_IDS
        and int(c["card_id"]) != 6
        and _effective_us_card_ops(int(c["card_id"]), active_effects) >= min_ops
    ]
    if not clean_cards:
        # No card meets the effective-Ops threshold (e.g. Blockade with only 1-2 Op cards) ->
        # NEVER click unclickable low-Op cards! Click Decline / Pass / Cancel / Continue / Glowing circle!
        btn_items = ocr_roi(perceptor, frame, [0.66, 0.22, 0.99, 0.78])
        hit = next(
            (
                (t, cxy)
                for t, _, cxy in btn_items
                if any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("decline", "skip", "pass", "continue", "done", "cancel", "donot", "forfeit", "remove"))
            ),
            None,
        )
        if hit is not None:
            print(f"[vs_ai] Unexpected discard prompt (min_ops={min_ops}, no qualifying card) -> clicking '{hit[0]}' {hit[1]}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": hit[1][0], "ny": hit[1][1], "label": f"Decline Discard ({hit[0]})"})
            time.sleep(0.85)
            return True
        if _has_colored_continue_btn(frame):
            print(f"[vs_ai] Unexpected discard prompt (min_ops={min_ops}, no qualifying card) -> Banner Continue [0.936, 0.727]", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": 0.936, "ny": 0.7266, "label": "Decline Discard Banner"})
            time.sleep(0.85)
            return True
        if _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame):
            mx, my = find_modal_confirm_xy(frame)
            print(f"[vs_ai] Unexpected discard prompt (min_ops={min_ops}, no qualifying card) -> confirm circle ({mx:.3f}, {my:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Decline Discard Circle"})
            time.sleep(0.85)
            return True
        return False

    # Prefer discarding the lowest qualifying Ops USSR/Neutral card (saves 4-Op US cards while satisfying Blockade/Trap)
    def _discard_rank(c: dict[str, Any]) -> tuple[int, int]:
        cid_c = int(c["card_id"])
        eff = _effective_us_card_ops(cid_c, active_effects)
        side_str = str(CARDS_BY_ID.get(cid_c, {}).get("side", "NEUTRAL")).upper()
        is_ussr = 1 if side_str == "USSR" else 0
        return (is_ussr, -eff)

    chosen = max(clean_cards, key=_discard_rank)
    cx, cy = float(chosen["click_norm"][0]), min(float(chosen["click_norm"][1]), 0.888)
    print(f"[vs_ai] Unexpected discard prompt (min_ops={min_ops}) -> discarding #{chosen['card_id']} ({chosen['name']})", flush=True)
    _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Discard {chosen['name']}"})
    time.sleep(0.55)
    f_after = _capture_raw(hud_url)
    if f_after is not None:
        r_items = ocr_roi(perceptor, f_after, [0.75, 0.22, 0.99, 0.75])
        btn = match_event_choice_button(r_items, "event_confirm_card")
        if btn is not None:
            _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Confirm {btn[0]}"})
            time.sleep(0.85)
        elif _has_glowing_right_circle(f_after):
            _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Confirm Discard Circle"})
            time.sleep(0.85)
    # Sync remaining US hand into shadow so shadow doesn't later try to play the discarded card!
    if engine_url:
        try:
            f_post = _capture_raw(hud_url)
            if f_post is not None:
                rem_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_post, [0.06, 0.77, 0.94, 0.95])])
                rem_ids = [int(c["card_id"]) for c in rem_cards if int(c["card_id"]) != 6]
                if int(chosen["card_id"]) not in rem_ids:
                    _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": rem_ids})
        except Exception:
            pass
    return True


def _handle_unexpected_choice_modal(
    hud_url: str,
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    cur_vp: int = 0,
    cur_defcon: int = 3,
    modal_items: list[tuple[str, float, list[float]]] | None = None,
) -> bool:
    """Resolve unexpected center choice dialogs (Olympic Games, Wargames, Summit) even if shadow drifted."""
    items = modal_items if modal_items is not None else ocr_roi(perceptor, frame, [0.20, 0.15, 0.80, 0.70])
    if not items:
        return False
    low = " ".join(t.lower() for t, _, _ in items)
    if any(k in low for k in ("participate", "boycott")):
        btn = match_event_choice_button(items, "olympic_participate")
        if btn is not None:
            print(f"[vs_ai] Unexpected Olympic Games dialog -> clicking '{btn[0]}' at {btn[1]}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Olympic {btn[0]}"})
            time.sleep(1.0)
            return True
    if any(k in low for k in ("end the game", "endgame")) and any(k in low for k in ("continue", "decline")):
        wg_key = "wargames_end" if cur_vp >= 7 else "wargames_continue"
        btn = match_event_choice_button(items, wg_key)
        if btn is not None:
            print(f"[vs_ai] Unexpected Wargames dialog (VP={cur_vp}) -> clicking '{btn[0]}' at {btn[1]}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Wargames {btn[0]}"})
            time.sleep(1.0)
            return True
    if ("summit" in low and any(k in low for k in ("improve defcon", "degrade defcon", "no change"))) or (
        "improve defcon" in low and "degrade defcon" in low
    ):
        btn = match_event_choice_button(items, f"defcon_{min(5, cur_defcon + 1)}", current_defcon=cur_defcon) or match_event_choice_button(
            items, f"defcon_{cur_defcon}", current_defcon=cur_defcon
        )
        if btn is not None:
            print(f"[vs_ai] Unexpected Summit DEFCON dialog -> clicking '{btn[0]}' at {btn[1]}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Summit {btn[0]}"})
            time.sleep(1.0)
            return True
    return False


def _commit_empty_hand_pass_in_shadow(engine_url: str, shadow: dict[str, Any]) -> bool:
    """When US has 0 playable cards on AR6/AR7 (e.g. after Blockade/UN Intervention discard) and clicks Pass
    on Steam, sync empty US hand and commit `CONFIRM_DONE / PASS` in shadow so both advance to End-of-Turn together.
    """
    if (
        shadow.get("decision_player") != "US"
        or shadow.get("phase") != "ACTION_ROUND"
        or shadow.get("decision_type") != "SELECT_CARD"
        or int(shadow.get("resolving_card_id") or 0) != 0
    ):
        return False
    try:
        if shadow.get("us_hand"):
            _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": []})
        leg = _req(f"{engine_url}/legal_actions").get("actions", [])
        pass_act = next((a for a in leg if a.get("ui_intent") == "confirm_done"), None)
        if pass_act is not None:
            rec = _req(f"{engine_url}/commit_action", {"flat_action_id": pass_act["flat_action_id"]})["record"]
            print(f"[vs_ai] Synced US empty-hand AR Pass into shadow -> {rec['action_name']}", flush=True)
            return True
    except Exception:
        pass
    return False


def _is_coup_realign_war_prompt(top_flat: str) -> bool:
    """Unified predicate for Playdek's Select Coup / Realignment / War target prompts."""
    return any(k in top_flat for k in ("selectcoup", "selectrealign", "attemptrealign", "selectwar"))


def _resolve_unexpected_coup_or_realign(
    hud_url: str,
    perceptor: ScreenPerceptor,
    countries: dict[str, list[float]],
    initial_frame: np.ndarray | None = None,
    top_flat: str = "",
    cur_defcon: int = 5,
) -> bool:
    """Self-heal when Steam prompts 'Select Coup Country' / 'Select Realignment Country' / 'Select War Country'."""
    frame = initial_frame if initial_frame is not None else _capture_raw(hud_url)
    if frame is None:
        return False
    cam_dy = detect_camera_dy(frame)
    glow = _find_glowing_with_dy(frame, countries, cam_dy)
    is_defcon2_coup = "selectcoup" in top_flat and int(cur_defcon) <= 2
    if "selectwar" in top_flat:
        # Indo-Pakistani War (India #33, Pakistan #32), Iran-Iraq War (Iran #25, Iraq #24), then Brush War (stability <= 2)
        war_priority = [33, 32, 25, 24]
        stab2_glow = [cid for cid in glow if int(COUNTRIES_BY_ID.get(cid, {}).get("stability", 9)) <= 2]
        stab2_bgs = [
            cid
            for cid, meta in COUNTRIES_BY_ID.items()
            if int(meta.get("stability", 9)) <= 2 and meta.get("battleground")
        ]
        stab2_other = [cid for cid, meta in COUNTRIES_BY_ID.items() if int(meta.get("stability", 9)) <= 2]
        seen_w: set[int] = set()
        cands: list[int] = []
        for cid in stab2_glow + war_priority + stab2_bgs + stab2_other:
            if cid not in seen_w:
                seen_w.add(cid)
                cands.append(cid)
        max_tries = 12
    elif is_defcon2_coup:
        # NEVER coup a battleground country at DEFCON <= 2 (that causes instant DEFCON 1 thermonuclear suicide!).
        # Restrict strictly to non-battleground Africa / Central America / South America targets!
        safe_glow = [cid for cid in glow if not COUNTRIES_BY_ID.get(cid, {}).get("battleground")]
        safe_non_bg = [
            cid
            for cid, meta in COUNTRIES_BY_ID.items()
            if not meta.get("battleground")
            and str(meta.get("region", "")) in ("Africa", "Central America", "South America")
        ]
        seen_s: set[int] = set()
        cands = []
        for cid in safe_glow + safe_non_bg:
            if cid not in seen_s:
                seen_s.add(cid)
                cands.append(cid)
        max_tries = 14
    else:
        # Respect DEFCON regional restrictions (DEFCON 4: no Europe; DEFCON 3: no Europe/Asia; DEFCON 2: only Africa/CA/SA!)
        forbidden_regions: set[str] = set()
        if int(cur_defcon) <= 4:
            forbidden_regions.add("Europe")
        if int(cur_defcon) <= 3:
            forbidden_regions.add("Asia")
        if int(cur_defcon) <= 2:
            forbidden_regions.add("Middle East")
        # Include Central/South America & Africa countries prominently so DEFCON-2 / Junta realignments find legal targets!
        fallback = [
            71, 69, 64, 70, 77, 79, 75, 82, 74, 72,
            59, 55, 47, 53, 56, 61, 62,
            24, 25, 22, 29, 30, 36, 37, 32, 33, 10, 8, 7,
        ]
        seen_c: set[int] = set()
        cands = []
        # Always trust Playdek's live glowing highlights first (prioritizing DEFCON-legal regions),
        # then try DEFCON-legal fallback targets (Africa/CA/SA at DEFCON 2) so we never spam Europe/Asia/ME!
        for cid in [c for c in glow if str(COUNTRIES_BY_ID.get(c, {}).get("region", "")) not in forbidden_regions] + list(
            glow
        ) + [c for c in fallback if str(COUNTRIES_BY_ID.get(c, {}).get("region", "")) not in forbidden_regions]:
            if cid not in seen_c:
                seen_c.add(cid)
                cands.append(cid)
        max_tries = 14
    for cid in cands[:max_tries]:
        xy = countries.get(str(cid))
        if not xy:
            continue
        nx, ny = float(xy[0]), max(0.09, min(0.768, float(xy[1]) + cam_dy))
        cname = COUNTRIES_BY_ID.get(cid, {}).get("name", f"#{cid}")
        print(f"[vs_ai] Self-healing Select Coup/Realign/War -> clicking target #{cid} {cname} ({nx:.3f},{ny:.3f})", flush=True)
        _req(f"{hud_url}/api/click_norm", {"nx": nx, "ny": ny, "label": f"Heal Coup/Realign/War {cname}"})
        time.sleep(0.75)
        f2 = _capture_raw(hud_url)
        if f2 is None:
            return True
        t2 = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f2, [0.24, 0.06, 0.76, 0.13]))
        t2f = re.sub(r"[^a-z]", "", t2)
        if not _is_coup_realign_war_prompt(t2f):
            # Target accepted! If Roll Die preview appeared, roll and dismiss cleanly
            if _has_glowing_right_circle(f2) or has_modal_confirm_circle(f2):
                mx, my = find_modal_confirm_xy(f2)
                print(f"[vs_ai] Rolling healed Coup/Realign/War die -> ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll Healed Coup/Realign/War"})
                time.sleep(1.8)
                f3 = _capture_raw(hud_url)
                if f3 is not None and (_has_glowing_right_circle(f3) or has_modal_confirm_circle(f3)):
                    mx3, my3 = find_modal_confirm_xy(f3)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx3, "ny": my3, "label": "Dismiss Healed Coup/Realign/War"})
                    time.sleep(0.8)
            return True
    # All candidates rejected -> back out via Continue/Done or Playdek's left blue Undo arrow (0.032, 0.420)
    # (e.g. DEFCON 2 Select Coup Country when zero safe non-battleground targets exist on the board!)
    if _has_colored_continue_btn(frame):
        _req(f"{hud_url}/api/click_norm", {"nx": 0.936, "ny": 0.7266, "label": "Finish Healed Coup/Realign/War"})
        time.sleep(0.7)
        return True
    print(
        "[vs_ai] No safe Coup/Realign/War target accepted (e.g. DEFCON-2 zero non-BG targets) -> clicking left Undo arrow (0.032, 0.420)",
        flush=True,
    )
    _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Undo Impossible Coup/Realign/War"})
    time.sleep(0.85)
    return True


def _load_countries_profile(hud_url: str, profile_path: str | None = None) -> dict[str, list[float]]:
    """Load calibrated 84-country map coordinates from explicit --profile, live HUD /api/state, or local config."""
    if profile_path:
        with Path(profile_path).open("r", encoding="utf-8") as f:
            return json.load(f)["countries"]
    try:
        st = _req(f"{hud_url}/api/state", method="GET")
        prof_p = st.get("profile_path")
        if prof_p and Path(prof_p).exists():
            with Path(prof_p).open("r", encoding="utf-8") as f:
                return json.load(f)["countries"]
    except Exception:
        pass
    from alpha_struggle.steam_bridge.window_io import select_default_layout_profile

    tag = "mac" if sys.platform == "darwin" else "win"
    for cand in (select_default_layout_profile(ROOT), ROOT / "configs" / f"steam_layout_{tag}.json", ROOT / "configs" / "steam_layout_win.json"):
        if cand.exists():
            with cand.open("r", encoding="utf-8") as f:
                return json.load(f)["countries"]
    raise FileNotFoundError("No calibrated steam_layout_*.json profile found")


def _parse_trap_escape_outcome(trap_lines: list[str], pip_die: int | None) -> int | None:
    """Resolve binary Quagmire / Bear Trap escape die (1-4 = escaped, 5-6 = still trapped).

    Explicit Playdek banner text overrides OpenCV pip counts (since the trap banner layout differs
    from Coup's die ROI and false pip counts like 5 on an 'Escaped' banner leave stale QUAGMIRE_ACTIVE).
    Strips instructional rule lines ('Roll 1-4 to escape', 'DEFCON status will remain') and ignores
    bare map digits so a stray map '5' can never falsely mark an escaped US player as still trapped!
    """
    outcome_lines: list[str] = []
    for ln in trap_lines:
        ln_low = ln.lower()
        ln_flat = re.sub(r"[^a-z0-9]", "", ln_low)
        if any(
            noise in ln_flat
            for noise in (
                "defcon",
                "willremain",
                "roll14",
                "14toescape",
                "56",
                "discarda",
                "discardan",
                "operationsvalue",
                "untilsuccessful",
                "cancels",
                "cancelthis",
                "scoringcards",
                "noappropriate",
                "untilthe",
            )
        ):
            continue
        outcome_lines.append(ln)
    trap_flat = re.sub(r"[^a-z]", "", " ".join(outcome_lines).lower())
    has_escaped = any(
        k in trap_flat
        for k in ("trapescaped", "escaped", "escape", "cancel", "broken", "success", "ended", "nolongerinplay", "cleared", "removed", "lifted")
    )
    has_trapped = any(
        k in trap_flat
        for k in (
            "trapfailed",
            "stilltrapped",
            "failed",
            "failure",
            "unsuccessful",
            "continues",
            "quagmireremains",
            "beartrapremains",
            "remainsinplay",
            "stillinplay",
        )
    )
    if has_escaped and not has_trapped:
        return 2
    if has_trapped and not has_escaped:
        return 5
    # Only accept explicit prefixed roll/die text (e.g. 'Roll: 3', 'Success: 2'), NEVER bare map digits!
    joined_out = " | ".join(outcome_lines).lower()
    m_pref = re.search(
        r"(?:success|fail(?:ed|ure)?|roll(?:s|ed)?|die|result)\s*[:=]?\s*(?:a\s*)?([1-6])(?!\s*[-–]\s*\d)\b",
        joined_out,
    )
    if m_pref:
        return int(m_pref.group(1))
    return int(pip_die) if pip_die is not None else None


def _match_modal_target_country_from_boxes(mid_boxes: list[tuple[str, float, tuple[float, float]]]) -> int | None:
    """Match a Playdek Coup/Realign/War modal target country, prioritizing the right-hand
    result panel (cx >= 0.54) BEFORE the left-half card rules box so card body text
    (e.g. #53 South African Unrest: 'adds 2 Influence in South Africa') never overrides
    the real right-panel target country (e.g. 'Colombia')."""
    _m_noise = (
        "result",
        "summary",
        "military",
        "coup",
        "realign",
        "war",
        "success",
        "failure",
        "failed",
        "victory",
        "defeat",
        "roll",
        "unrest",
        "adds",
        "removes",
        "either",
        "influence",
    )
    for _min_x_m in (0.54, 0.35):
        for idx_m, (t, _, cxy_m) in enumerate(mid_boxes):
            cx_m = float(cxy_m[0])
            if cx_m < _min_x_m:
                continue
            s_m = t.strip()
            if not s_m or len(s_m) > 26 or re.search(r"\s+[1-5]$", s_m):
                continue
            if any(k in s_m.lower() for k in _m_noise):
                continue
            if idx_m + 1 < len(mid_boxes):
                s_m2 = mid_boxes[idx_m + 1][0].strip()
                cx_m2 = float(mid_boxes[idx_m + 1][2][0])
                if (
                    cx_m2 >= _min_x_m
                    and s_m2
                    and len(s_m2) <= 22
                    and not re.search(r"\s+[1-5]$", s_m2)
                    and not any(k in s_m2.lower() for k in _m_noise)
                ):
                    mc_pair = match_country_name(f"{s_m} {s_m2}")
                    if mc_pair is not None:
                        return mc_pair
            mc = match_country_name(s_m)
            if mc is not None:
                return mc
    return None


def _select_phantom_drain_action(engine_url: str, shadow: dict, fallback_prop: dict | None) -> dict | None:
    """When draining a phantom shadow-only US event substep, ALWAYS prefer CONFIRM_DONE / PASS
    on optional SELECT_CARD substeps (#77 Ask Not / #108 Tehran / Space Box 6) so draining
    never discards cards from US's shadow hand or deck."""
    if shadow.get("decision_type") == "SELECT_CARD":
        leg_ph = _req(f"{engine_url}/legal_actions").get("actions") or []
        pass_act = next((a for a in leg_ph if a.get("ui_intent") == "confirm_done"), None)
        if pass_act is not None:
            return pass_act
    return fallback_prop


def _maybe_commit_forced_pass(engine_url: str, shadow: dict, my_side: str = "US") -> dict | None:
    """When shadow is on my_side and the ONLY legal action is CONFIRM_DONE / PASS
    (e.g. #29 East European Unrest after removing from the only 2 USSR countries in Eastern Europe),
    auto-commit that forced PASS so Playdek's 'Commit Your Decision' / 'Waiting for Opponent' never
    leaves shadow stranded on the finished event."""
    if shadow.get("is_terminal") or shadow.get("waiting_for_die") is not None:
        return None
    if shadow.get("decision_player") != my_side:
        return None
    leg = _req(f"{engine_url}/legal_actions").get("actions") or []
    if len(leg) == 1 and leg[0].get("ui_intent") == "confirm_done":
        rec = _req(f"{engine_url}/commit_action", {"flat_action_id": leg[0]["flat_action_id"]})["record"]
        print(
            f"[vs_ai] Auto-committed forced sole CONFIRM_DONE / PASS (rcid={shadow.get('resolving_card_id')}): "
            f"{rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})",
            flush=True,
        )
        return rec
    return None


def _is_phantom_us_event_during_ussr_modal(
    shadow: dict[str, Any], hud: dict[str, Any], modal_kind: str | None
) -> bool:
    """Return True when shadow is stuck on a phantom US event substep (e.g. #22 Independent Reds
    skipped by Playdek when no Eastern European country has USSR > US) while Steam has already
    advanced to USSR's turn and popped a USSR action modal ('coup_result', 'war_result', etc.)."""
    if modal_kind not in (
        "coup_result",
        "war_result",
        "realign_result",
        "space_result",
        "scoring_result",
        "olympic_result",
        "summit_result",
        "trap_result",
    ):
        return False
    if shadow.get("decision_player") != "US":
        return False
    rcid = int(shadow.get("resolving_card_id") or 0)
    if rcid == 0:
        return False
    sh_phase = str(shadow.get("phase") or "")
    sh_ar = int(shadow.get("ar") or 0)
    hud_ar = int(hud.get("ar") or 0)
    hud_side = str(hud.get("active_side") or "").upper()
    if sh_phase == "HEADLINE" and hud_ar >= 1:
        return True
    if rcid == 22 and (hud_side == "USSR" or hud_ar > sh_ar):
        return True
    return hud_side == "USSR" and hud_ar > sh_ar


def _align_live_board_in_place(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor,
    countries: dict[str, list[float]],
    shadow: dict[str, Any],
    effect_icon_cache: dict[str, int | None],
    last_effect_sigs: set[str],
    label: str,
    gamelog_exact_turn: int = 0,
    gamelog_exact_countries: dict[int, tuple[int, int]] | None = None,
    protect_exact: bool = True,
) -> tuple[bool, Any | None, set[str]]:
    """Safely read unobstructed 84-country live board + China Card and align shadow engine in place.
    Returns `(synced_ok, captured_frame_or_None, updated_effect_sigs)`.
    """
    try:
        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": f"Clear Tooltip For {label} Board Sync"})
        time.sleep(0.18)
        f_sync = _capture_raw(hud_url)
        if (
            f_sync is None
            or has_center_card_preview(f_sync)
            or has_modal_confirm_circle(f_sync)
            or _has_colored_continue_btn(f_sync)
        ):
            return False, None, last_effect_sigs
        existing_board = {
            int(k): (int(v[0]), int(v[1]))
            for k, v in (shadow.get("countries") or {}).items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        }
        live_board = read_board_countries_from_frame(perceptor, f_sync, countries, existing_board=existing_board or None)
        # Protect countries whose exact `[us][ussr]` was just confirmed by Playdek's Game Log this turn
        # (e.g. `USSR+4inNorthKorea[3][7]`) so fuzzy 10x12px tile OCR never downgrades `3/7` -> `3/6`!
        if protect_exact and gamelog_exact_turn == int(shadow.get("turn", 0)) and gamelog_exact_countries:
            for cid_g, pair_g in gamelog_exact_countries.items():
                if existing_board.get(cid_g) == pair_g and live_board.get(cid_g) != pair_g:
                    live_board[cid_g] = pair_g
        pop_cnt = sum(1 for u, r in live_board.values() if u or r)
        # Compare ONLY over countries actually scanned in `live_board` (centered single-frame scan omits
        # ~5 clipped Nordics/South America edge countries; comparing against all 84 falsely rejects valid
        # alignments whenever >=4 edge countries hold influence!).
        prev_pop = sum(1 for cid_c in live_board if any(existing_board.get(cid_c, (0, 0))))
        changed_est = sum(
            1
            for cid_c, pair_c in live_board.items()
            if existing_board.get(cid_c, (0, 0)) != pair_c
        )
        is_board_recovery = prev_pop < 25 and pop_cnt >= prev_pop + 10
        if prev_pop >= 12 and not is_board_recovery and (pop_cnt < prev_pop - 3 or changed_est >= 10):
            print(
                f"[vs_ai] {label} board alignment rejected suspicious mass diff "
                f"(changed={changed_est}, pop={prev_pop}->{pop_cnt}) — skipping to protect shadow board!",
                flush=True,
            )
            return False, None, last_effect_sigs
        if pop_cnt < 8:
            return False, None, last_effect_sigs
        cc_live = read_china_card_and_hand_counts(perceptor, f_sync)
        sync_res = _req(
            f"{engine_url}/sync_board_countries",
            {
                "countries": {str(cid): [u, r] for cid, (u, r) in live_board.items()},
                "china_card_holder": cc_live["china_card_holder"],
                "china_card_playable": cc_live["china_card_playable"],
            },
        )
        if sync_res.get("changed_countries", 0):
            print(
                f"[vs_ai] {label} board alignment: updated {sync_res['changed_countries']} countries (pop={pop_cnt}, China={cc_live['china_card_holder']})",
                flush=True,
            )
        # Reconcile Space Race track from top HUD pips so shadow never drifts into false Space-4 Headline order
        try:
            from scripts.import_steam_state import read_space_and_milops

            sp_live = read_space_and_milops(f_sync)
            sp_patch: dict[str, int] = {}
            for sk in ("us_space", "ussr_space"):
                sv = sp_live.get(sk)
                if sv is not None and 0 <= int(sv) <= 8 and int(shadow.get(sk, -1)) != int(sv):
                    sp_patch[sk] = int(sv)
            if sp_patch:
                sp_res = _req(f"{engine_url}/sync_scalars", sp_patch)
                if sp_res.get("changed"):
                    print(f"[vs_ai] {label} Space track sync -> {sp_res['changed']}", flush=True)
        except Exception:
            pass
        new_sigs = _sync_active_effect_icons(
            hud_url, engine_url, perceptor, f_sync, effect_icon_cache, last_effect_sigs, shadow=shadow
        )
        return True, f_sync, new_sigs
    except Exception as exc:
        print(f"[vs_ai] {label} board alignment skipped ({exc})", flush=True)
        return False, None, last_effect_sigs


def run_vs_steam_ai(hud_url: str, engine_url: str, max_steps: int = 800, profile_path: str | None = None) -> bool:
    perceptor = ScreenPerceptor()
    _req(f"{hud_url}/api/dry_run", {"dry_run": False})

    countries: dict[str, list[float]] = _load_countries_profile(hud_url, profile_path)

    try:
        _init_meta = _req(f"{engine_url}/summary")
        _model_tag = str(_init_meta.get("model_label") or "AlphaStruggle")
    except Exception:
        _model_tag = "AlphaStruggle"
    print(f"[vs_ai] Connected to HUD={hud_url} Engine={engine_url} — playing US ({_model_tag}) vs Steam AI (USSR)!", flush=True)
    steps = 0
    waits = 0
    loop_idx = 0
    last_hud: dict[str, Any] = {}
    last_hud_key: tuple[int, int, str] = (-1, -1, "")
    last_read_log_key: tuple[int, int] | None = None
    last_board_sync_key: tuple[int, int] | None = None
    needs_post_ussr_board_sync: bool = False
    needs_us_hand_resync: bool = False
    gamelog_exact_countries: dict[int, tuple[int, int]] = {}
    gamelog_exact_turn: int = 0
    last_tehran_sync_key: tuple[int, int] | None = None
    last_grain_sales_sync_key: tuple[int, int] | None = None
    pending_camera_restore: str | None = None
    effect_icon_cache: dict[str, int] = {}
    last_effect_sigs: list[str] = []
    last_ussr_floating_cid: tuple[int, int, int] | None = None  # (turn, ar, card_id)
    last_headline_preview_cid: tuple[int, int] | None = None  # (turn, card_id) for Missile Envy stolen card
    capture_misses = 0
    commit_streak = 0
    modal_dismiss_streak = 0
    gamelog_fail_key: tuple[int, int] | None = None
    gamelog_fail_count = 0
    gamelog_miss_waits = 0
    game_completed = False

    while steps < max_steps:
        loop_idx += 1
        shadow = _req(f"{engine_url}/summary")
        frame = _capture_raw(hud_url)
        if frame is None:
            capture_misses += 1
            if capture_misses >= 6:
                from alpha_struggle.steam_bridge.window_io import find_twilight_window

                if find_twilight_window() is None:
                    raise _ClientCrashedError("Twilight Struggle client process exited/crashed (window no longer open)")
                raise _WindowUnfocusedError("Twilight Struggle capture failed while window is still open (6 consecutive misses)")
            time.sleep(0.5)
            continue
        capture_misses = 0

        if shadow.get("is_terminal"):
            # Never trust a phantom shadow-only terminal state without verifying Steam is actually Game Over!
            # However, on a real ±20 VP walk-off (e.g. Space Race Box 5 -> VP=+20), Playdek may still be
            # showing the final Space/Scoring result modal for ~1-2s before switching to "GAME RESULTS:".
            term_hud = read_top_hud(perceptor, frame)
            full_lines = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
            scr_kind = classify_playdek_screen(full_lines)
            live_vp_20 = term_hud.get("vp") is not None and abs(int(term_hud["vp"])) >= 20
            if scr_kind not in ("game_over", "offline_game_list", "main_menu") and (
                abs(int(shadow.get("vp", 0))) >= 20 or live_vp_20
            ):
                # Playdek's walk-off Headline / Scoring / Space Race 20 VP animation (card preview + VP tally +
                # Continue banner -> "GAME RESULTS") can take 3-5s; allow up to 6 steps and dismiss center card
                # previews so a real 20 VP win is never misclassified as a phantom terminal!
                for _t_try in range(6):
                    if has_center_card_preview(frame):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Final Card Preview"})
                    elif _has_colored_continue_btn(frame):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.936, "ny": 0.7266, "label": "Advance Final Victory Banner"})
                    elif _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame):
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Final Result Modal"})
                    time.sleep(1.0)
                    f_term = _capture_raw(hud_url)
                    if f_term is None:
                        break
                    frame = f_term
                    term_hud = read_top_hud(perceptor, frame)
                    full_lines = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
                    scr_kind = classify_playdek_screen(full_lines)
                    live_vp_20 = term_hud.get("vp") is not None and abs(int(term_hud["vp"])) >= 20
                    if scr_kind in ("game_over", "offline_game_list", "main_menu") or live_vp_20:
                        break
            if scr_kind in ("game_over", "offline_game_list", "main_menu") or (
                abs(int(shadow.get("vp", 0))) >= 20 and live_vp_20
            ):
                print(
                    f"[vs_ai] === GAME OVER (CONFIRMED ON STEAM) === {shadow.get('ending_reason')} | "
                    f"VP={shadow['vp']} (live_vp={term_hud.get('vp')}) | DEFCON={shadow['defcon']} | screen={scr_kind}",
                    flush=True,
                )
                game_completed = True
                break
            print(
                f"[vs_ai] Shadow hit phantom terminal ({shadow.get('ending_reason')}, VP={shadow['vp']}) while Steam is still {scr_kind} -> re-importing live Steam board!",
                flush=True,
            )
            try:
                import_live_steam_state(hud_url, engine_url, allow_turn_regression=True)
                shadow = _req(f"{engine_url}/summary")
                waits = 0
                time.sleep(0.5)
                continue
            except Exception as exc:
                print(f"[vs_ai] Live re-import failed ({exc}), stopping cleanly.", flush=True)
                break

        # 0. Fast <0.1ms DEFCON pixel sync every loop; full Top-HUD VP/Turn/AR OCR only on phase/AR change or every 6 loops!
        cur_hud_key = (int(shadow["turn"]), int(shadow["ar"]), str(shadow["decision_player"]))
        if cur_hud_key != last_hud_key or loop_idx % 6 == 1:
            last_hud = read_top_hud(perceptor, frame)
            last_hud_key = cur_hud_key
        else:
            d_fast = detect_defcon_from_top_bar(frame)
            if d_fast is not None:
                last_hud["defcon"] = d_fast
        hud = last_hud
        if not has_center_card_preview(frame):
            _sync_live_hud_scalars(engine_url, hud, shadow)
        elif hud.get("defcon") is not None:
            # Top-bar DEFCON strip (y=0.00..0.06) is NEVER occluded by a center card preview (y=0.14..0.72);
            # always sync DEFCON even when a card preview is open (prevents stale DEFCON=3 coups after Lone Gunman)!
            _sync_live_hud_scalars(engine_url, {k: v for k, v in hud.items() if k != "vp"}, shadow)

        # 0b. Ensure PLAYER HAND tab is selected — EXCEPT when Star Wars* (#85) or SALT Negotiations* (#43)
        # intentionally opened the DISCARD tab to select a card from the Discard Pile!
        top_probe_items = ocr_roi(perceptor, frame, [0.24, 0.06, 0.76, 0.13])
        top_probe_txt = " ".join(t.lower() for t, _, _ in top_probe_items)
        top_probe_flat = re.sub(r"[^a-z]", "", top_probe_txt)
        fl_ev = read_floating_event_card(perceptor, frame) if (not is_player_hand_tab_active(frame) or has_center_card_preview(frame)) else None
        # Guard against phantom #5 Five Year Plan RNG draws in shadow (e.g. shadow randomly discarded
        # #85 Star Wars* from USSR's hand while Steam discarded a different card!): when the last US card
        # in shadow history was #5 (Five Year Plan), NEVER enter discard-pile pick from shadow alone —
        # require LIVE Steam confirmation (top prompt or floating card #43/#85)!
        _recent_five_year_plan = any(
            rec_h.get("side") == "US" and "SelectCard #5 " in str(rec_h.get("action_name", ""))
            for rec_h in (shadow.get("history") or [])[-4:]
        )
        is_shadow_discard_pick = (
            shadow.get("decision_player") == "US"
            and int(shadow.get("resolving_card_id") or 0) in (43, 85)
            and shadow.get("decision_type") == "SELECT_CARD"
            and not _recent_five_year_plan
        )
        # Note: during US SALT (#43) / Star Wars (#85), Playdek displays a bright blue "Pass" button at
        # [0.86..0.98, 0.705..0.740] (`_has_colored_continue_btn == True`!). Only suppress discard-pile pick
        # when an actual "Continue" banner is blocking the screen, NEVER because of the SALT "Pass" button!
        has_continue_banner = False
        if _has_colored_continue_btn(frame):
            _cb_probe = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
            has_continue_banner = any("continue" in t.lower() for t, _, _ in _cb_probe)
        is_discard_pile_pick = (
            (not is_map_influence_prompt(top_probe_txt))
            and (not has_continue_banner)
            and (not any(k in top_probe_flat for k in ("selectuse", "foroperations", "useforevent")))
            and (
                is_shadow_discard_pick
                or any(k in top_probe_flat for k in ("discardpile", "fromthediscard", "eventcardfrom", "selectaneventcard"))
                or (
                    shadow.get("decision_player") == "US"
                    and shadow.get("decision_type") == "SELECT_CARD"
                    and fl_ev is not None
                    and int(fl_ev[0]) in (43, 85)
                    and "waiting" not in top_probe_flat
                )
            )
        )
        if is_discard_pile_pick:
            if has_center_card_preview(frame):
                print("[vs_ai] Discard-pile event (Star Wars / SALT) -> closing zoomed card preview (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Zoomed Card Preview"})
                time.sleep(0.5)
                f_b = _capture_raw(hud_url)
                if f_b is not None:
                    frame = f_b
            if is_player_hand_tab_active(frame):
                print("[vs_ai] Discard-pile event (Star Wars / SALT) -> opening DISCARD tab (0.276, 0.798)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.276, "ny": 0.798, "label": "Open Discard Tab"})
                time.sleep(0.6)
                f_d = _capture_raw(hud_url)
                if f_d is not None:
                    frame = f_d

            # If a DEFCON CHANGE / info 'Continue' banner is blocking the screen, dismiss it BEFORE scanning DISCARD!
            _disc_cont_items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
            _disc_cont_hit = next((cxy for t, _, cxy in _disc_cont_items if "continue" in t.lower()), None)
            if _disc_cont_hit is not None:
                print(f"[vs_ai] Discard-pile event blocked by 'Continue' banner -> clicking {_disc_cont_hit}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": _disc_cont_hit[0], "ny": _disc_cont_hit[1], "label": "Dismiss Banner Before Discard Pick"})
                waits = 0
                time.sleep(0.85)
                continue

            # If US Headlined SALT (#43) / Star Wars (#85) first while shadow still awaits USSR's Headline card,
            # align shadow into US's discard-pile decision BEFORE querying AlphaStruggle!
            if not is_shadow_discard_pick and shadow.get("decision_player") == "USSR":
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow):
                    shadow = _req(f"{engine_url}/summary")
                    is_shadow_discard_pick = (
                        shadow.get("decision_player") == "US"
                        and int(shadow.get("resolving_card_id") or 0) in (43, 85)
                        and shadow.get("decision_type") == "SELECT_CARD"
                    )

            # Ask AlphaStruggle what card it wants to retrieve from the Discard Pile (or Pass)!
            disc_prop = _req(f"{engine_url}/propose_action").get("proposal") if is_shadow_discard_pick else None
            if disc_prop is not None and disc_prop.get("ui_intent") == "confirm_done":
                pass_items_d = ocr_roi(perceptor, frame, [0.78, 0.66, 0.99, 0.79])
                p_hit_d = next((cxy for t, _, cxy in pass_items_d if any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("pass", "decline", "done", "skip"))), None)
                if p_hit_d is not None:
                    print(f"[vs_ai] Discard-pile event -> model chose Pass/Done -> clicking {p_hit_d}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": p_hit_d[0], "ny": p_hit_d[1], "label": "DiscardPick Pass"})
                    _req(f"{engine_url}/commit_action", {"flat_action_id": disc_prop["flat_action_id"]})
                    steps += 1
                    waits = 0
                    time.sleep(0.8)
                    continue

            wanted_disc_cid = int(disc_prop["target_card_id"]) if (disc_prop and disc_prop.get("target_card_id") is not None) else None
            disc_legal = _req(f"{engine_url}/legal_actions").get("actions", []) if is_shadow_discard_pick else []
            legal_by_cid = {int(a["target_card_id"]): int(a["flat_action_id"]) for a in disc_legal if a.get("target_card_id") is not None}

            cur_d_sw = int(hud["defcon"]) if hud.get("defcon") is not None else int(shadow.get("defcon", 3))
            unsafe_defcon_cids = {4, 40, 50, 100} if cur_d_sw <= 2 else set()

            def _scan_disc_cards(f_scan: np.ndarray) -> list[dict[str, Any]]:
                raw_d = [c.to_dict() for c in perceptor.detect_hand_cards(f_scan, [0.04, 0.81, 0.96, 0.95])]
                return [
                    c
                    for c in _dedup_cards(raw_d)
                    if int(c["card_id"]) not in SCORING_CARD_IDS
                    and int(c["card_id"]) != 6
                    and int(c["card_id"]) not in unsafe_defcon_cids
                ]

            disc_cands = _scan_disc_cards(frame)
            pick: dict[str, Any] | None = (
                next((c for c in disc_cands if int(c["card_id"]) == wanted_disc_cid), None)
                if wanted_disc_cid is not None
                else None
            )
            # Scroll the DISCARD tray horizontally (right then left) to locate the model's exact target card!
            if wanted_disc_cid is not None and pick is None:
                for swipe_dir, sx0, sx1 in (("right", 0.80, 0.22), ("left", 0.22, 0.80)):
                    prev_sig: tuple[int, ...] = tuple(sorted(int(c["card_id"]) for c in disc_cands))
                    for _sw_i in range(4):
                        _drag_norm(hud_url, sx0, 0.888, sx1, 0.888, label=f"Scroll Discard {swipe_dir}", duration=0.35)
                        # Playdek's discard tray uses inertial momentum scrolling: wait 0.85s so cards come to
                        # a complete stop before OCR captures click coordinates (prevents clicking an adjacent card!).
                        time.sleep(0.85)
                        f_sw = _capture_raw(hud_url)
                        if f_sw is None:
                            break
                        frame = f_sw
                        disc_cands = _scan_disc_cards(frame)
                        pick = next((c for c in disc_cands if int(c["card_id"]) == wanted_disc_cid), None)
                        if pick is not None:
                            # Double-check after 0.35s so residual scroll drift never shifts the target slot
                            time.sleep(0.35)
                            f_settle = _capture_raw(hud_url)
                            if f_settle is not None:
                                frame = f_settle
                                settled_cands = _scan_disc_cards(frame)
                                settled_pick = next(
                                    (c for c in settled_cands if int(c["card_id"]) == wanted_disc_cid),
                                    None,
                                )
                                if settled_pick is not None:
                                    pick = settled_pick
                                    disc_cands = settled_cands
                            break
                        cur_sig = tuple(sorted(int(c["card_id"]) for c in disc_cands))
                        if cur_sig == prev_sig:
                            break
                        prev_sig = cur_sig
                    if pick is not None:
                        break

            if pick is None and disc_cands and disc_prop is not None:
                cands_by_cid = {int(c["card_id"]): c for c in disc_cands}
                legal_cid_by_aid = {
                    int(a["flat_action_id"]): int(a["target_card_id"])
                    for a in disc_legal
                    if a.get("target_card_id") is not None
                }
                for cand in (disc_prop.get("top_candidates") or []):
                    cand_aid = int(cand.get("action_id", -1))
                    cand_cid = legal_cid_by_aid.get(cand_aid)
                    if cand_cid is not None and cand_cid in cands_by_cid:
                        pick = cands_by_cid[cand_cid]
                        print(
                            f"[vs_ai] Discard-pile event: wanted #{wanted_disc_cid} not visible -> taking model's next-ranked legal discard #{cand_cid} ({pick['name']}, prob={float(cand.get('prob', 0.0))*100:.1f}%)",
                            flush=True,
                        )
                        break

            if pick is None:
                waits += 1
                print(
                    f"[vs_ai] Refusing blind discard-pile pick (wanted=#{wanted_disc_cid}, shadow_aligned={is_shadow_discard_pick}, visible={[c['name'] for c in disc_cands]}, waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly picking a discard-pile card.", flush=True)
                    break
                time.sleep(0.55)
                continue

            if pick is not None:
                pick_cid = int(pick["card_id"])
                dx, dy = float(pick["click_norm"][0]), min(float(pick["click_norm"][1]), 0.888)
                print(
                    f"[vs_ai] Discard-pile event (wanted=#{wanted_disc_cid}) -> selecting #{pick_cid} ({pick['name']}) at ({dx:.3f},{dy:.3f})",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": dx, "ny": dy, "label": f"DiscardPick {pick['name']}"})
                time.sleep(0.65)
                f_after = _capture_raw(hud_url)
                confirmed = False
                if f_after is not None:
                    r_items = ocr_roi(perceptor, f_after, [0.75, 0.22, 0.99, 0.75])
                    btn = match_event_choice_button(r_items, "event_confirm_card")
                    if btn is not None:
                        if not _confirm_btn_matches_card(btn[0], pick_cid):
                            print(
                                f"[vs_ai] Discard-pile confirm mismatch! Wanted #{pick_cid} ({pick['name']}) "
                                f"but Steam opened '{btn[0]}' -> dismissing preview & retrying",
                                flush=True,
                            )
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Wrong Discard Preview"})
                            waits += 1
                            time.sleep(0.55)
                            continue
                        print(f"[vs_ai] Confirming discard-pile pick -> '{btn[0]}' at {btn[1]}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"ConfirmDiscardPick {btn[0]}"})
                        confirmed = True
                        time.sleep(0.9)
                    elif _has_glowing_right_circle(f_after) or has_modal_confirm_circle(f_after):
                        mx, my = find_modal_confirm_xy(f_after)
                        print(f"[vs_ai] Confirming discard-pile pick via circle ({mx:.3f},{my:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "ConfirmDiscardPick Circle"})
                        confirmed = True
                        time.sleep(0.9)
                if confirmed and is_shadow_discard_pick:
                    commit_aid = legal_by_cid.get(pick_cid)
                    if commit_aid is None and disc_prop is not None:
                        commit_aid = int(disc_prop["flat_action_id"])
                    if commit_aid is not None:
                        _req(f"{engine_url}/commit_action", {"flat_action_id": commit_aid})
                        steps += 1
                waits = 0
                continue
        elif not is_player_hand_tab_active(frame) and not _has_colored_continue_btn(frame):
            if has_center_card_preview(frame):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Discard Card Preview"})
                time.sleep(0.45)
            print("[vs_ai] DISCARD/REMOVED tab active -> switching back to PLAYER HAND (0.115, 0.798)", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": 0.115, "ny": 0.798, "label": "Select Player Hand Tab"})
            waits = 0
            time.sleep(0.45)
            continue

        # 1. Check Right-Bottom Continue / Return It / Pass / Done banner button
        if _has_colored_continue_btn(frame) or waits >= 1:
            cont_items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
            cont_hit = next((cxy for t, _, cxy in cont_items if "continue" in t.lower()), None)
            if cont_hit is not None:
                # If US is waiting on a Quagmire/Bear Trap escape die roll (`TRAP_ESCAPE`) and Playdek shows
                # the result banner with a blue Continue button, read the die / escape outcome BEFORE dismissing!
                # Match 34 T5 AR1 & Match 35 T6 AR4 regression: if Playdek already transitioned to the blue
                # `TURN N ROUND M` banner, that banner covers the top-left active-effect icons! When OCR
                # cannot read explicit escape/fail text or die pips on the banner, click `Banner Continue`
                # FIRST, wait 0.75s for the banner to slide off-screen, and THEN scan the uncovered live
                # active-effect icon tray to determine with 100% accuracy whether `QUAGMIRE_ACTIVE` cleared!
                w_cont = shadow.get("waiting_for_die")
                defer_trap_icon_check = False
                if w_cont and w_cont.get("roll_type") == "TRAP_ESCAPE" and w_cont.get("actor") == "US":
                    # Trap escape (Quagmire / Bear Trap) is purely binary (1-4 escaped, 5-6 still trapped):
                    # check Playdek's explicit result banner text FIRST so a false pip count or bare map digit
                    # can NEVER leave stale QUAGMIRE_ACTIVE!
                    trap_lines = [t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.14, 0.12, 0.88, 0.68])]
                    trap_pip_raw = count_playdek_die_pips(frame)
                    if trap_pip_raw is None:
                        trap_pip_raw = count_playdek_die_pips(frame, roi=(0.14, 0.12, 0.88, 0.68))
                    trap_pip = _parse_trap_escape_outcome(trap_lines, trap_pip_raw)
                    if trap_pip is not None:
                        rec_tr = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(trap_pip), "opp_die": 0})["record"]
                        print(
                            f"[vs_ai] US Trap Escape Banner die={trap_pip} (pip={trap_pip_raw}, lines={trap_lines[:8]}) -> "
                            f"{rec_tr['action_name']} (VP={rec_tr['vp']}, DEFCON={rec_tr['defcon']})",
                            flush=True,
                        )
                    else:
                        defer_trap_icon_check = True
                if has_center_card_preview(frame):
                    print("[vs_ai] Closing zoomed card preview before Banner Continue -> (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview Before Banner Continue"})
                    time.sleep(0.35)
                print(f"[vs_ai] Banner Continue -> clicking {cont_hit}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": cont_hit[0], "ny": cont_hit[1], "label": "Banner Continue"})
                waits = 0
                # Playdek's TURN/ROUND banner takes ~0.7s to slide off-screen; dragging the bottom Game Log bar
                # (or reading the top-left active-effect icons) before the banner clears is occluded!
                time.sleep(0.75)
                if defer_trap_icon_check:
                    try:
                        f_tr_after = _capture_raw(hud_url)
                        if f_tr_after is not None:
                            last_effect_sigs = _sync_active_effect_icons(
                                hud_url, engine_url, perceptor, f_tr_after, effect_icon_cache, [], shadow=shadow
                            )
                        sh_tr_b = _req(f"{engine_url}/summary")
                        trap_pip_after = (
                            6
                            if "QUAGMIRE_ACTIVE" in {str(e).upper() for e in (sh_tr_b.get("active_effects") or [])}
                            else 3
                        )
                    except Exception:
                        trap_pip_after = 3
                    rec_tr = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(trap_pip_after), "opp_die": 0})["record"]
                    print(
                        f"[vs_ai] US Trap Escape Post-Banner icon check -> die={trap_pip_after} "
                        f"({rec_tr['action_name']}, VP={rec_tr['vp']}, DEFCON={rec_tr['defcon']})",
                        flush=True,
                    )
                if pending_camera_restore is not None:
                    # Restore map camera deferred from an edge-country Coup/Realign/War (which locked the
                    # camera behind its Die Preview modal until now!)
                    if _restore_map_pan(hud_url, pending_camera_restore):
                        pending_camera_restore = None
                continue
            # Grain Sales to Soviets (#67) "Return It" banner: NEVER blindly click Return It before AlphaStruggle
            # evaluates the REAL stolen USSR card! If shadow is still awaiting USSR Headline/substeps, hand off
            # shadow into US SELECT_PLAY_MODE (rcid=67) first so the model makes the Play vs Return It decision!
            return_hit = next(
                (
                    (t, cxy)
                    for t, _, cxy in cont_items
                    if float(cxy[0]) >= 0.87
                    and any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("returnit", "returncard"))
                ),
                None,
            )
            if return_hit is not None:
                if shadow["decision_player"] == "USSR":
                    if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow):
                        waits = 0
                        continue
                if shadow["decision_player"] == "US" and int(shadow.get("resolving_card_id", 0)) == 67:
                    # Fall through to Section 5 where the real stolen card is synced into shadow & AlphaStruggle decides!
                    pass
                elif waits >= 4:
                    print(
                        f"[vs_ai] Refusing blind 'Return It' fallback after {waits} waits (shadow={shadow['decision_player']}/{shadow['decision_type']} rcid={shadow.get('resolving_card_id', 0)}) -> pausing cleanly!",
                        flush=True,
                    )
                    break
            # Blockade (#10) or Latin American Debt Crisis (#95) with ZERO legal 3+ Op cards in US hand
            # (including under Red Scare/Purge where 3-Op cards drop to 2 Ops — Match 25 T9 AR3!):
            # Playdek still shows "You May Discard a Card from Your Hand" with a blue "Do Not Discard" button at
            # (0.932, 0.727), whereas ts_engine already skipped the empty discard menu and advanced to either:
            #   - US SELECT_OP_MODE (US-played #10 Blockade), OR
            #   - USSR POINT_NODE rcid=95 (US-played #95 Debt Crisis awaiting USSR to double 2 SA countries!), OR
            #   - USSR SELECT_OP_MODE pcid=10 (USSR-played #10 Blockade).
            # Click "Do Not Discard" cleanly WITHOUT prematurely draining USSR's #95 event in shadow!
            dnd_hit = next(
                (
                    (t, cxy)
                    for t, _, cxy in cont_items
                    if float(cxy[0]) >= 0.85
                    and any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("donotdiscar", "nodiscard"))
                ),
                None,
            )
            if dnd_hit is not None and (
                (
                    shadow["decision_player"] == "US"
                    and (
                        shadow["decision_type"] != "SELECT_CARD"
                        or int(shadow.get("resolving_card_id") or 0) == 0
                    )
                )
                or (
                    shadow["decision_player"] == "USSR"
                    and shadow["decision_type"] != "SELECT_CARD"
                    and (
                        int(shadow.get("resolving_card_id") or 0) == 95
                        or int(shadow.get("pending_op_card_id") or 0) == 10
                    )
                )
            ):
                print(
                    f"[vs_ai] Auto-clicking '{dnd_hit[0]}' (shadow already past zero-3op discard at {shadow['decision_player']} {shadow['decision_type']} rcid={shadow.get('resolving_card_id', 0)}) -> {dnd_hit[1]}",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": dnd_hit[1][0], "ny": dnd_hit[1][1], "label": "Do Not Discard"})
                waits = 0
                time.sleep(0.75)
                continue
            # Right-bottom non-Continue banners:
            # NEVER blindly click gameplay choice buttons (`decline`, `no`, `nothanks`, `skip`, `cancel`)!
            # Only auto-click `End Turn` / empty-hand `Pass` (pure forced empty-hand turn end), and if
            # an unaligned choice banner (`pass`/`decline`/`skip`/`no`) appears while shadow is on USSR,
            # align shadow to US's event so AlphaStruggle makes the real decision!
            choice_banner_hit = next(
                (
                    (t, cxy)
                    for t, _, cxy in cont_items
                    if float(cxy[0]) >= 0.87
                    and any(
                        k in re.sub(r"[^a-z]", "", t.lower())
                        for k in ("decline", "nothanks", "skip", "cancel")
                    )
                ),
                None,
            )
            if choice_banner_hit is not None and shadow["decision_player"] == "USSR":
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow):
                    waits = 0
                    continue
            opt_hit = next(
                (
                    (t, cxy)
                    for t, _, cxy in cont_items
                    if float(cxy[0]) >= 0.87
                    and (
                        "endturn" in re.sub(r"[^a-z]", "", t.lower())
                        or (
                            waits >= 2
                            and re.sub(r"[^a-z]", "", t.lower()) == "pass"
                            and not (shadow.get("us_hand") or [])
                        )
                    )
                ),
                None,
            )
            if opt_hit is not None and not (
                shadow["decision_player"] == "US"
                and (
                    shadow["decision_type"] in ("SELECT_PLAY_MODE", "SELECT_OP_MODE", "CHOOSE_TIMING_BRANCH", "CONFIRM_DONE")
                    or (shadow["decision_type"] == "SELECT_CARD" and int(shadow.get("resolving_card_id") or 0) != 0)
                )
            ):
                if (
                    re.sub(r"[^a-z]", "", opt_hit[0].lower()) == "pass"
                    and shadow["decision_player"] == "USSR"
                    and _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow)
                ):
                    waits = 0
                    continue
                if has_center_card_preview(frame):
                    print(f"[vs_ai] Closing zoomed card preview before banner '{opt_hit[0]}' -> (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Close Preview Before {opt_hit[0]}"})
                    time.sleep(0.50)
                    f_new = _capture_raw(hud_url)
                    if f_new is not None:
                        frame = f_new
                print(f"[vs_ai] Right-bottom empty-hand banner '{opt_hit[0]}' -> clicking {opt_hit[1]}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": opt_hit[1][0], "ny": opt_hit[1][1], "label": f"Banner {opt_hit[0]}"})
                if re.sub(r"[^a-z]", "", opt_hit[0].lower()) in ("pass", "endturn"):
                    _commit_empty_hand_pass_in_shadow(engine_url, shadow)
                waits = 0
                time.sleep(0.45)
                continue

        if (waits >= 3 and loop_idx % 3 == 0) or loop_idx % 20 == 0:
            full_lines = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
            scr_kind = classify_playdek_screen(full_lines)
            if scr_kind == "network_lost":
                print(
                    "[vs_ai] Playdek 'Network Connection Lost' modal detected -> clicking OK (0.500, 0.610) & auto-reconnecting Online game!",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.610, "label": "Dismiss Network Connection Lost OK"})
                time.sleep(1.5)
                try:
                    from alpha_struggle.steam_bridge.playdek_menu import accept_online_invite

                    if accept_online_invite(hud_url, perceptor, wait_timeout_s=90.0):
                        time.sleep(1.0)
                        import_live_steam_state(hud_url, engine_url, allow_turn_regression=False, full_scan=False)
                    else:
                        print("[vs_ai] Playdek froze on blank screen after Network Connection Lost -> requesting client relaunch!", flush=True)
                        return False
                except Exception as exc_net:
                    print(f"[vs_ai] Online reconnect after Network Connection Lost note: {exc_net}", flush=True)
                waits = 0
                continue
            if scr_kind in ("game_over", "offline_game_list"):
                print(
                    f"[vs_ai] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                    f"VP={hud.get('vp', shadow['vp'])} | DEFCON={hud.get('defcon', shadow['defcon'])} | screen={scr_kind} | lines={full_lines[:10]}",
                    flush=True,
                )
                game_completed = True
                break

        # 2. Check Top status bar (widened ROI to catch full event instructions)
        top_items = ocr_roi(perceptor, frame, [0.24, 0.06, 0.76, 0.13])
        top_txt = " ".join(t.lower() for t, _, _ in top_items)
        top_flat = re.sub(r"[^a-z]", "", top_txt)

        if (
            "waiting" in top_txt
            or "waitingforopponent" in top_flat
            or "foropponent" in top_flat
            or "opponenttodecide" in top_flat
            or "resolving" in top_txt
        ) and not _has_glowing_right_circle(frame):
            # If US already opened a card/floating-card OpMode menu (e.g. Nasser ResolveEventFirst -> floating card
            # clicked -> Place Influence/Coup/Realignment buttons visible on the right), NEVER dismiss our own card
            # preview or stall on transient 'Waiting...' top-bar text — fall straight through to click the button!
            _us_op_menu_open = False
            if shadow["decision_player"] == "US" and shadow["decision_type"] in (
                "SELECT_PLAY_MODE",
                "SELECT_OP_MODE",
                "CHOOSE_TIMING_BRANCH",
            ):
                _rt_wait = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.76, 0.22, 0.99, 0.65]))
                if any(k in _rt_wait for k in ("influence", "coup", "realign", "space", "resolve")):
                    _us_op_menu_open = True
            if _us_op_menu_open:
                waits = 0
            else:
                waits += 1
                is_us_choice_wait = False
                if waits >= 2 and waits % 2 == 0 and has_center_card_preview(frame):
                    # First verify it is NOT an interactive US choice dialog (e.g. Olympic Games Participate/Boycott,
                    # Summit DEFCON, Chernobyl Region, Wargames) before dismissing! Never click (0.645, 0.580) which
                    # sits directly on the second choice button ('Boycott')!
                    c_probe_items = ocr_roi(perceptor, frame, [0.18, 0.18, 0.85, 0.68])
                    c_probe_flat = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in c_probe_items))
                    is_olympic_dialog = has_olympic_choice_buttons(c_probe_items)
                    is_summit_dialog = "improvedefcon" in c_probe_flat and "degradedefcon" in c_probe_flat
                    if is_olympic_dialog or is_summit_dialog or any(
                        k in c_probe_flat for k in ("selectaregion", "endthegame")
                    ):
                        ev_hint = 20 if is_olympic_dialog else (94 if "selectaregion" in c_probe_flat else None)
                        print(
                            f"[vs_ai] Interactive US choice modal detected during wait (hint=#{ev_hint}) -> handing off to model!",
                            flush=True,
                        )
                        if shadow["decision_player"] == "USSR":
                            _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=ev_hint)
                        shadow = _req(f"{engine_url}/summary")
                        waits = 0
                        is_us_choice_wait = True
                    else:
                        if shadow.get("phase") == "HEADLINE" and shadow.get("decision_player") == "USSR":
                            try:
                                # On Space Box 4 (before US has selected its own Headline card this turn), shadow's
                                # `us_hand` may still hold leftover Turn T-1 cards that were reshuffled into USSR's
                                # hand — do NOT exclude those stale cards when caching USSR's revealed Headline preview!
                                _has_us_hl_this_turn = any(
                                    int(rec_h.get("turn", 0)) == int(shadow.get("turn", 0))
                                    and int(rec_h.get("ar", 0)) == 0
                                    and rec_h.get("side") == "US"
                                    and "SelectCard #" in str(rec_h.get("action_name", ""))
                                    for rec_h in (shadow.get("history") or [])[-8:]
                                )
                                us_h_prev = (
                                    ({int(c["id"]) for c in (shadow.get("us_hand") or [])} | {49})
                                    if _has_us_hl_this_turn
                                    else set()
                                )
                                prev_me_cid = _read_grain_sales_stolen_card(
                                    perceptor, frame, us_hand_ids=us_h_prev, top_txt=top_txt
                                )
                                if prev_me_cid is not None:
                                    last_headline_preview_cid = (int(shadow["turn"]), int(prev_me_cid))
                                    print(
                                        f"[vs_ai] Cached Headline preview card #{prev_me_cid} ({CARDS_BY_ID.get(prev_me_cid, {}).get('name', '?')})",
                                        flush=True,
                                    )
                            except Exception:
                                pass
                        # Click strictly outside upper-right-offset card previews (x=[0.495..0.70], e.g. Missile Envy
                        # #57 ABM Treaty popup) because clicking (0.500, 0.450) hits inside the card and won't close it!
                        _h_cp, _w_cp = frame.shape[:2]
                        _ur_top_cp = frame[int(0.10 * _h_cp) : int(0.135 * _h_cp), int(0.51 * _w_cp) : int(0.68 * _w_cp)]
                        _is_ur_cp = _ur_top_cp.size > 0 and float((cv2.cvtColor(_ur_top_cp, cv2.COLOR_BGR2GRAY) > 200).mean()) >= 0.70
                        _dx_cp, _dy_cp = (0.300, 0.500) if _is_ur_cp else (0.500, 0.450)
                        print(f"[vs_ai] Dismissing opponent card preview -> clicking ({_dx_cp:.3f}, {_dy_cp:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": _dx_cp, "ny": _dy_cp, "label": "Dismiss Card Preview"})
                        time.sleep(0.85)
                        continue
                if not is_us_choice_wait:
                    if shadow.get("decision_player") == "US" and shadow.get("decision_type") == "POINT_NODE":
                        if _maybe_commit_forced_pass(engine_url, shadow, my_side="US") is not None:
                            waits = 0
                            continue
                    if waits >= 12 and waits % 12 == 0:
                        _wx_n, _wy_n = (0.300, 0.500) if (waits % 24 == 0) else (0.500, 0.450)
                        print(f"[vs_ai] Still waiting ({waits}x) on '{top_txt}' -> clicking neutral ({_wx_n:.3f}, {_wy_n:.3f}) to advance popup", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": _wx_n, "ny": _wy_n, "label": "Advance Waiting Popup"})
                        time.sleep(0.85)
                        continue
                    if waits >= 8 and waits % 8 == 0 and (shadow["decision_player"] == "US" or waits == 16):
                        fc_wait = read_floating_event_card(perceptor, frame)
                        if fc_wait is not None:
                            last_ussr_floating_cid = (int(shadow["turn"]), int(shadow["ar"]), int(fc_wait[0]))
                            # Only click the floating card during US waits (never while Steam top bar is still on :ussr);
                            # clicking USSR's floating card opens zoomed previews that stall USSR's animation!
                            if shadow["decision_player"] == "US" and hud.get("active_side") != "USSR" and "ussr" not in top_flat:
                                fx_w, fy_w = find_floating_event_card_xy(frame)
                                print(
                                    f"[vs_ai] Still waiting ({waits}x) with floating card #{fc_wait[0]} ({fc_wait[1]}) -> clicking ({fx_w:.3f}, {fy_w:.3f})",
                                    flush=True,
                                )
                                _req(f"{hud_url}/api/click_norm", {"nx": fx_w, "ny": fy_w, "label": f"Advance Floating {fc_wait[1]}"})
                                time.sleep(0.85)
                                continue
                    if waits == 1 or waits % 8 == 0:
                        print(f"[vs_ai] Waiting on Steam ('{top_txt}')...", flush=True)
                    time.sleep(0.35)
                    continue

        if "commit" in top_txt:
            commit_streak += 1
            if commit_streak >= 3 and has_center_card_preview(frame):
                print("[vs_ai] 'Commit Your Decision' repeated with card preview -> dismissing (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Preview Before Commit"})
                time.sleep(0.45)
                continue
            cx, cy = find_modal_confirm_xy(frame) if commit_streak >= 3 else (0.960, 0.420)
            print(f"[vs_ai] 'Commit Your Decision' -> clicking ({cx:.3f}, {cy:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": "Commit Your Decision"})
            _maybe_commit_forced_pass(engine_url, shadow, my_side="US")
            waits = 0
            time.sleep(0.40)
            continue
        commit_streak = 0

        # Missile Envy (#49) 'Select Card to Give':
        # Match 30 T7 Headline & Trevanian88 T5 Headline (#67 Grain Sales + #49 Missile Envy DEFCON=2
        # We Will Bury You 99.66% instant win!) regression:
        # 1) ALWAYS sync live US hand + live DEFCON and align shadow into `US SELECT_CARD rcid=49` FIRST
        #    so AlphaStruggle itself picks among tied highest-Op cards (even when Grain Sales overshot
        #    shadow from Headline AR0 to AR1, or when shadow is on US SELECT_CARD rcid=0!).
        # 2) ONLY auto-click without shadow if there is STRICTLY 1 unique highest-Op card in US's hand
        #    (a forced TS rule with zero choice). NEVER blindly click `clean_me[0]` on tied cards!
        if ("selectcardtogive" in top_flat or "cardtogive" in top_flat) and not (
            shadow.get("decision_player") == "US"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id") or 0) == 49
        ):
            # Sync live US hand & DEFCON BEFORE triggering #49 in shadow so AlphaStruggle sees all tied cards & DEFCON=2!
            raw_me_pre = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
            clean_me_pre = [
                c
                for c in _dedup_cards(raw_me_pre)
                if int(c["card_id"]) != 6 and int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) > 0
            ]
            d_me_live = detect_defcon_from_top_bar(frame)
            if d_me_live is None and hud.get("defcon") is not None:
                d_me_live = int(hud["defcon"])
            if d_me_live is not None and 2 <= int(d_me_live) <= 5 and int(d_me_live) != int(shadow.get("defcon", 5)):
                try:
                    _req(f"{engine_url}/sync_scalars", {"defcon": int(d_me_live)})
                except Exception:
                    pass
            if shadow.get("decision_player") == "USSR":
                _align_shadow_to_us_event(
                    hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=49
                )
                shadow = _req(f"{engine_url}/summary")
                if (
                    shadow.get("decision_player") == "US"
                    and shadow.get("decision_type") == "SELECT_CARD"
                    and int(shadow.get("resolving_card_id") or 0) == 49
                ):
                    waits = 0
                    continue
            # If shadow was NOT on USSR (or in-place align didn't reach rcid=49) and US has >=2 tied highest-Op cards,
            # force-import live board as USSR AR so we can execute #49 EVENT and let AlphaStruggle choose!
            max_ops_pre = max((int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) for c in clean_me_pre), default=0)
            tied_me_pre = [
                c for c in clean_me_pre if int((CARDS_BY_ID.get(int(c["card_id"])) or {}).get("ops", 0)) == max_ops_pre
            ]
            if len(tied_me_pre) >= 2:
                try:
                    import_live_steam_state(
                        hud_url,
                        engine_url,
                        override_player="USSR",
                        override_phase="ACTION_ROUND",
                        override_ar=max(1, int(shadow.get("ar", 1))),
                    )
                    shadow = _req(f"{engine_url}/summary")
                    _align_shadow_to_us_event(
                        hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=49
                    )
                    shadow = _req(f"{engine_url}/summary")
                    if (
                        shadow.get("decision_player") == "US"
                        and shadow.get("decision_type") == "SELECT_CARD"
                        and int(shadow.get("resolving_card_id") or 0) == 49
                    ):
                        waits = 0
                        continue
                except Exception as exc_me:
                    print(f"[vs_ai] Missile Envy forced model-align recovery failed ({exc_me})", flush=True)
        if (
            ("selectcardtogive" in top_flat or "cardtogive" in top_flat)
            and not (
                shadow.get("decision_player") == "US"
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
                        f"[vs_ai] Refusing blind Missile Envy pick among {len(tied_me)} tied {max_ops_me}-Op cards "
                        f"({[c['name'] for c in tied_me]}, waits={waits}) — must be chosen by AlphaStruggle!",
                        flush=True,
                    )
                    if waits >= 4:
                        print("[vs_ai] Pausing cleanly rather than blindly picking a tied Missile Envy card.", flush=True)
                        break
                    time.sleep(0.55)
                    continue
                pick_me = tied_me[0]
                cx_m, cy_m = float(pick_me["click_norm"][0]), min(float(pick_me["click_norm"][1]), 0.888)
                print(
                    f"[vs_ai] Missile Envy 'Select Card to Give' (unique forced {max_ops_me}-Op card) -> clicking #{pick_me['card_id']} ({pick_me['name']}) ({cx_m:.3f},{cy_m:.3f})",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": cx_m, "ny": cy_m, "label": f"Missile Envy Give #{pick_me['card_id']}"})
                time.sleep(0.55)
                f_me = _capture_raw(hud_url)
                if f_me is not None:
                    me_right = ocr_roi(perceptor, f_me, [0.72, 0.25, 0.99, 0.65])
                    me_btn = match_event_choice_button(me_right, "event_confirm_card")
                    if me_btn is not None:
                        print(f"[vs_ai] Confirming Missile Envy Give -> '{me_btn[0]}' {me_btn[1]}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": float(me_btn[1][0]), "ny": float(me_btn[1][1]), "label": f"Confirm {me_btn[0]}"})
                    elif has_modal_confirm_circle(f_me):
                        mx_m, my_m = find_modal_confirm_xy(f_me)
                        print(f"[vs_ai] Confirming Missile Envy Give circle -> ({mx_m:.3f}, {my_m:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx_m, "ny": my_m, "label": "Confirm Missile Envy Give"})
                waits = 0
                time.sleep(0.8)
                continue

        # Handle 'Select Coup / Realignment / War Country' while shadow is not on US POINT_NODE:
        # 1) Align shadow to US event if USSR triggered it (e.g. CIA Created / Junta / Brush War),
        # 2) If US's own exact last model-chosen PointNode IS glowing on Steam (animation dropped click), re-click ONLY that exact target,
        # 3) NEVER blindly pick a hardcoded fallback country (_resolve_unexpected_coup_or_realign)!
        if _is_coup_realign_war_prompt(top_flat) and (
            shadow["decision_player"] != "US" or shadow["decision_type"] != "POINT_NODE" or shadow.get("waiting_for_die") is not None
        ):
            if shadow["decision_player"] == "USSR":
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow):
                    waits = 0
                    continue
            retry_crw_cid: int | None = None
            for rec_crw in reversed((shadow.get("history") or [])[-6:]):
                if rec_crw.get("side") == "US":
                    m_crw = re.search(r"PointNode #(\d+)", str(rec_crw.get("action_name", "")))
                    if m_crw:
                        retry_crw_cid = int(m_crw.group(1))
                        break
            if waits <= 2 and retry_crw_cid is not None and str(retry_crw_cid) in countries:
                crw_dx, crw_dy = detect_camera_offset(frame)
                crw_glow = _find_glowing_countries_compat(frame, countries, cam_dy=crw_dy)
                if retry_crw_cid in crw_glow:
                    rx_c, ry_c = countries[str(retry_crw_cid)]
                    crw_dy, p_crw = _pan_map_for_country(hud_url, ry_c, crw_dy)
                    rx_ca = max(0.02, min(0.98, float(rx_c) + crw_dx))
                    ry_ca = max(0.08, min(0.77, float(ry_c) + crw_dy))
                    print(
                        f"[vs_ai] Re-clicking dropped model Coup/Realign/War target #{retry_crw_cid} ({COUNTRIES_BY_ID.get(retry_crw_cid, {}).get('name', '?')}) ({rx_ca:.3f}, {ry_ca:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": rx_ca, "ny": ry_ca, "label": f"Retry Model Target #{retry_crw_cid}"})
                    if p_crw is not None:
                        _restore_map_pan(hud_url, p_crw)
                    waits += 1
                    time.sleep(0.65)
                    continue
            waits += 1
            print(
                f"[vs_ai] Refusing blind Coup/Realign/War fallback ('{top_txt[:50]}', shadow={shadow['decision_player']}/{shadow['decision_type']}, waits={waits})",
                flush=True,
            )
            if waits >= 4:
                print("[vs_ai] Pausing cleanly rather than blindly picking a Coup/Realign/War country.", flush=True)
                break
            time.sleep(0.6)
            continue

        is_grain_sales_play_prompt = (
            int(shadow.get("resolving_card_id", 0)) == 67
            and shadow.get("decision_type") == "SELECT_PLAY_MODE"
            and "playyouraction" not in top_flat
            and ("play" in top_flat and ("?" in top_txt or "scoring" in top_flat))
        )
        if (
            any(k in top_flat for k in ("selectuse", "foroperations", "useforevent"))
            or "select use" in top_txt
            or is_grain_sales_play_prompt
        ):
            # First check via OCR if the right-side OpMode/PlayMode buttons are ALREADY open
            # (alongside the zoomed card preview)! Never use `_has_right_action_menu(frame)` here:
            # China's red map flag inside [0.72..0.98, 0.26..0.58] triggers its saturation check
            # even on a bare map, which would skip clicking the floating event/ops card!
            # If Grain Sales (#67) is active and a zoomed card preview is currently showing the stolen USSR card,
            # read & sync the REAL stolen card into shadow BEFORE closing the preview or querying `/propose_action`!
            if (
                int(shadow.get("resolving_card_id", 0)) == 67
                and shadow.get("decision_type") == "SELECT_PLAY_MODE"
                and last_grain_sales_sync_key != (int(shadow["turn"]), int(shadow["ar"]))
            ):
                us_hand_set_su = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                cur_pcid_su = int(shadow.get("pending_op_card_id") or 0)
                su_stolen = _read_grain_sales_stolen_card(
                    perceptor,
                    frame,
                    us_hand_ids=us_hand_set_su,
                    pending_op_card_id=cur_pcid_su,
                    top_txt=top_txt,
                )
                if su_stolen is not None:
                    gs_res_su = _req(f"{engine_url}/sync_grain_sales_card", {"card_id": su_stolen})
                    if gs_res_su.get("ok"):
                        last_grain_sales_sync_key = (int(shadow["turn"]), int(shadow["ar"]))
                        shadow = _req(f"{engine_url}/summary")
                        print(
                            f"[vs_ai] Synced Grain Sales (#67) real stolen USSR card -> #{su_stolen} ({gs_res_su.get('card_name', '')}) for AlphaStruggle decision!",
                            flush=True,
                        )
            cur_right_items = ocr_roi(perceptor, frame, [0.65, 0.22, 0.99, 0.72])
            _right_menu_ready = _right_menu_ocr_ready(cur_right_items)
            pre_stolen_me_cid: int | None = None
            if (
                shadow.get("phase") == "HEADLINE"
                and shadow.get("decision_player") == "USSR"
                and has_center_card_preview(frame)
            ):
                us_hand_me = {int(c["id"]) for c in (shadow.get("us_hand") or [])} | {49}
                pre_stolen_me_cid = _read_grain_sales_stolen_card(
                    perceptor,
                    frame,
                    us_hand_ids=us_hand_me,
                    top_txt=top_txt,
                )
            if (
                pre_stolen_me_cid is None
                and shadow.get("phase") == "HEADLINE"
                and shadow.get("decision_player") == "USSR"
                and last_headline_preview_cid is not None
                and last_headline_preview_cid[0] == int(shadow.get("turn", 0))
            ):
                pre_stolen_me_cid = int(last_headline_preview_cid[1])
            if not _right_menu_ready and has_center_card_preview(frame):
                print("[vs_ai] Closing zoomed card preview before 'Select Use' floating card -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview For Floating Card"})
                time.sleep(0.60)
                f_new = _capture_raw(hud_url)
                if f_new is not None:
                    frame = f_new
                    cur_right_items = ocr_roi(perceptor, frame, [0.65, 0.22, 0.99, 0.72])
                    _right_menu_ready = _right_menu_ocr_ready(cur_right_items)
            # If shadow is still awaiting a resolved opponent event die (e.g. US played Arab-Israeli War #13
            # ResolveEventFirst -> War die already finished on Steam and Steam now prompts 'Select Use' for US Ops!),
            # commit the die so shadow immediately hands off to US SELECT_OP_MODE (model plays the Ops itself!).
            w_die_su = shadow.get("waiting_for_die")
            if w_die_su and w_die_su.get("actor") == "USSR":
                rec_w = _req(f"{engine_url}/commit_die_roll", {"roller_die": 3, "opp_die": 3})["record"]
                print(f"[vs_ai] Auto-completed resolved USSR event die before 'Select Use' -> {rec_w['action_name']}", flush=True)
                shadow = _req(f"{engine_url}/summary")
            # If USSR has a forced sole CONFIRM_DONE / PASS substep (e.g. T8 AR7 #98 Aldrich Ames Remix
            # played EVENT_FIRST when US has 0 discardable cards left besides China Card!), auto-commit that
            # deterministic forced PASS in shadow so control hands straight back to US SELECT_OP_MODE!
            if shadow["decision_player"] == "USSR" and not shadow.get("waiting_for_die"):
                try:
                    _leg_u_fc = (_req(f"{engine_url}/legal_actions") or {}).get("actions") or []
                    if len(_leg_u_fc) == 1 and _leg_u_fc[0].get("ui_intent") == "confirm_done":
                        _rec_u_fc = _req(
                            f"{engine_url}/commit_action",
                            {"flat_action_id": int(_leg_u_fc[0]["flat_action_id"])},
                        )["record"]
                        print(
                            f"[vs_ai] Auto-committed forced sole USSR CONFIRM_DONE (rcid={shadow.get('resolving_card_id', 0)}) -> {_rec_u_fc['action_name']} (VP={_rec_u_fc['vp']}, DEFCON={_rec_u_fc['defcon']})",
                            flush=True,
                        )
                        shadow = _req(f"{engine_url}/summary")
                except Exception:
                    pass
            # If USSR played a card granting US free Ops (e.g. CIA Created* #26 or Missile Envy #49 stealing a USSR card), hand off to shadow US SELECT_OP_MODE first!
            if shadow["decision_player"] == "USSR":
                if _align_shadow_to_us_event(
                    hud_url,
                    engine_url,
                    perceptor,
                    frame,
                    countries,
                    hud,
                    shadow,
                    pre_stolen_cid_hint=pre_stolen_me_cid,
                ):
                    shadow = _req(f"{engine_url}/summary")
            fx, fy = find_floating_event_card_xy(frame)
            _skip_floating_for_done = False
            if shadow["decision_player"] == "US" and shadow["decision_type"] == "CONFIRM_DONE":
                _skip_floating_for_done = True
            elif (
                shadow["decision_player"] == "US"
                and shadow["decision_type"] in ("SELECT_PLAY_MODE", "SELECT_OP_MODE", "CHOOSE_TIMING_BRANCH")
                and shadow.get("allow_early_stop")
            ):
                # e.g. Junta with zero USSR influence in CA/SA, OR Grain Sales (#67) where AlphaStruggle
                # explicitly decides to Return It (CONFIRM_DONE) after seeing the real stolen USSR card!
                try:
                    _p_check = (_req(f"{engine_url}/propose_action") or {}).get("proposal") or {}
                    if _p_check.get("ui_intent") == "confirm_done":
                        _skip_floating_for_done = True
                except Exception:
                    pass
            if _skip_floating_for_done:
                # Model explicitly chose to Pass/Done on the optional floating Ops (e.g. Junta) -> fall through to Section 5 confirm_done!
                pass
            elif (
                shadow["decision_player"] == "US"
                and shadow["decision_type"] in ("SELECT_PLAY_MODE", "SELECT_OP_MODE", "CHOOSE_TIMING_BRANCH")
            ):
                if not _right_menu_ready:
                    # ALWAYS close any genuinely open Game Log popup BEFORE clicking the floating card
                    # (even on waits == 0!), using the verified header-first closer that avoids the dock.
                    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popups

                    if find_open_gamelog_popups(frame):
                        f_fc_gl = _ensure_gamelog_popups_closed(hud_url, frame, reason="before_floating_card")
                        if f_fc_gl is not None:
                            frame = f_fc_gl
                    elif waits >= 2 and waits % 3 == 2:
                        # If a scrolled Game Log popup over the floating dock missed span detection, its body
                        # right of the card (x=[0.76..0.88], y=[0.74..0.90]) stays dark -> click its safe header!
                        hh_fc, ww_fc = frame.shape[:2]
                        r_patch = frame[int(0.74 * hh_fc) : int(0.90 * hh_fc), int(0.76 * ww_fc) : int(0.88 * ww_fc)]
                        if r_patch.size > 0 and float(cv2.cvtColor(r_patch, cv2.COLOR_BGR2GRAY).mean()) < 90.0:
                            print("[vs_ai] Dark lingering Game Log popup over floating dock -> clicking header (0.845, 0.712)", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.845, "ny": 0.712, "label": "Close Lingering Popup Over Floating Card"})
                            time.sleep(0.35)
                        else:
                            print("[vs_ai] Clearing possible Game Log tooltip covering floating card -> (0.120, 0.700)", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Clear Tooltip"})
                            time.sleep(0.35)
                    elif waits == 1 or (waits > 1 and waits % 4 == 0):
                        print("[vs_ai] Clearing possible Game Log tooltip covering floating card -> (0.120, 0.700)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Clear Tooltip"})
                        time.sleep(0.35)
                    print(f"[vs_ai] 'Select Use For Event/Ops Card' -> clicking floating card ({fx:.3f}, {fy:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": fx, "ny": fy, "label": "Open Floating Card"})
                    waits += 1
                    time.sleep(0.65)
                    continue
            else:
                # Match 31 T4 Headline regression: NEVER blindly dump 4 Ops into a random glowing country
                # (like South Africa #63 x4 -> South Africa 5!) when a floating card failed to align into shadow!
                # Strictly no heuristic fallback: wait briefly for alignment or pause cleanly.
                waits += 1
                print(
                    f"[vs_ai] Refusing blind heuristic fallback on unaligned floating card ('{top_txt[:50]}', shadow={shadow['decision_player']}/{shadow['decision_type']} rcid={shadow.get('resolving_card_id', 0)}, waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly spending floating card Ops.", flush=True)
                    break
                time.sleep(0.6)
                continue

        # 2b. Check center/right blocking non-die modals (View Hand, DEFCON Change, Turn Summary, Event Cancelled, Olympic/Summit)
        # Never run when shadow expects a US PlayMode/OpMode menu click (where blue right-panel buttons sit at y=0.42!).
        if (
            not shadow.get("waiting_for_die")
            and shadow["decision_player"] != "USSR"
            and shadow["decision_type"] not in ("SELECT_PLAY_MODE", "SELECT_OP_MODE")
        ):
            if (_has_glowing_right_circle(frame) or has_modal_confirm_circle(frame)) and not any(k in top_flat for k in ("playyouraction", "selectacard", "headline")):
                center_items = ocr_roi(perceptor, frame, [0.12, 0.14, 0.90, 0.72])
                m_kind = classify_playdek_modal([t for t, _, _ in center_items])
                if m_kind is None and has_center_card_preview(frame):
                    # A zoomed center card preview physically obscures an unclassified underlying modal's title/body text
                    # (e.g. Independent Reds* hiding "REALIGNMENT IN JORDAN") -> uncover it BEFORE re-classifying!
                    # Note: if `m_kind` is already classified (e.g. 'scoring_result' whose bright center panel mimics a card
                    # preview), do NOT click center (0.500, 0.450) in a loop!
                    print("[vs_ai] Uncovering center card preview hiding modal confirm circle -> clicking center (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Uncover Hidden Modal"})
                    time.sleep(0.50)
                    f_unc = _capture_raw(hud_url)
                    if f_unc is not None:
                        frame = f_unc
                        center_items = ocr_roi(perceptor, frame, [0.12, 0.14, 0.90, 0.72])
                        m_kind = classify_playdek_modal([t for t, _, _ in center_items])
                if m_kind == "view_hand":
                    # Remember revealed opponent cards (e.g. CIA Created* / Lone Gunman / Aldrich Ames),
                    # NEVER mis-syncing a "US Hand / American Hand" modal back into USSR's hand!
                    vh_flat = re.sub(r"[^a-z]", "", " ".join(t.lower() for t, _, _ in center_items))
                    if not any(k in vh_flat for k in ("ushand", "americanhand")):
                        us_own = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                        rev_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.08, 0.20, 0.92, 0.72])])
                        all_rev = [int(c["card_id"]) for c in rev_cards if int(c["card_id"]) != 6]
                        rev_ids = [cid_r for cid_r in all_rev if cid_r not in us_own]
                        if rev_ids and (not all_rev or len(rev_ids) * 2 >= len(all_rev)):
                            _req(
                                f"{engine_url}/sync_observed_hand",
                                {"side": "USSR", "card_ids": rev_ids, "mark_known": True, "preserve_min_size": True},
                            )
                            print(f"[vs_ai] Remembered USSR revealed hand ({len(rev_ids)} cards, mark_known=True): {[c['name'] for c in rev_cards if int(c['card_id']) in rev_ids]}", flush=True)
                if _is_phantom_us_event_during_ussr_modal(shadow, hud, m_kind):
                    # Shadow is stuck on a phantom US event substep (e.g. #22 Independent Reds skipped by Playdek)
                    # while Steam already moved to USSR's turn and opened USSR's action modal! Drain the phantom
                    # step WITHOUT dismissing the modal so the next loop replays USSR's modal cleanly at true DEFCON!
                    ph_act = _select_phantom_drain_action(engine_url, shadow, None)
                    if ph_act is None:
                        prop_ph = _req(f"{engine_url}/propose_action")["proposal"]
                        if prop_ph is not None and prop_ph.get("side") == "US":
                            ph_act = prop_ph
                    if ph_act is not None:
                        print(
                            f"[vs_ai] Draining phantom US event rcid={shadow.get('resolving_card_id')} "
                            f"({ph_act['action_name']}) BEFORE USSR '{m_kind}' modal (preserving modal & DEFCON)",
                            flush=True,
                        )
                        _req(f"{engine_url}/commit_action", {"flat_action_id": ph_act["flat_action_id"]})
                        waits = 0
                        continue
                if m_kind in ("view_hand", "defcon_change", "turn_summary", "generic_summary", "scoring_result", "coup_result", "war_result", "realign_result", "space_result", "olympic_result", "summit_result", "trap_result"):
                    modal_dismiss_streak += 1
                    _need_uncover = (
                        has_zoomed_scoring_card_overlay(frame)
                        if m_kind == "scoring_result"
                        else has_center_card_preview(frame)
                    )
                    if _need_uncover or modal_dismiss_streak >= 2:
                        print(f"[vs_ai] Clearing center card preview covering modal '{m_kind}' (streak={modal_dismiss_streak}) -> clicking center (0.500, 0.450)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover {m_kind}"})
                        time.sleep(0.65)
                        f_unc2 = _capture_raw(hud_url)
                        if f_unc2 is not None and (
                            has_zoomed_scoring_card_overlay(f_unc2)
                            if m_kind == "scoring_result"
                            else has_center_card_preview(f_unc2)
                        ):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.742, "ny": 0.750, "label": f"Toggle Floating {m_kind}"})
                            time.sleep(0.45)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover Retry {m_kind}"})
                            time.sleep(0.55)
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai] Dismissing non-blocking modal '{m_kind}' -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss {m_kind}"})
                    waits = 0
                    time.sleep(0.8)
                    continue
        modal_dismiss_streak = 0

        # 3. Check if it is USSR's (Steam AI's) turn OR a USSR/TURN_CLEANUP die roll in our shadow engine!
        w_die = shadow.get("waiting_for_die")
        if w_die and (w_die.get("roll_type") == "TURN_CLEANUP" or w_die.get("actor") == "NONE"):
            # Match-25 T6 Headline regression: `#45 Summit` has `actor == "NONE"` AND `needs_two_dice == True`!
            # Passing `opp_die=0` threw HTTP 500 in ts_engine; always pass `opp_die=1` when `needs_two_dice`!
            rec = _req(
                f"{engine_url}/commit_die_roll",
                {"roller_die": 1, "opp_die": 1 if w_die.get("needs_two_dice") else 0},
            )["record"]
            print(f"[vs_ai] Auto-advanced end-of-turn cleanup -> Turn {rec['turn']} (VP={rec['vp']}, DEFCON={rec['defcon']})", flush=True)
            waits = 0
            time.sleep(0.5)
            continue

        is_ussr_turn = shadow["decision_player"] == "USSR" or (w_die is not None and w_die.get("actor") == "USSR")
        if is_ussr_turn:
            # Scan the center modal region when a glowing circle is visible OR after 2 idle waits (catches choice modals like Olympic Games / Wargames that have no right circle!)
            modal_items: list[tuple[str, float, list[float]]] = []
            modal_lines: list[str] = []
            modal_low = ""
            modal_kind: str | None = None
            if _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame) or waits >= 2:
                modal_items = ocr_roi(perceptor, frame, [0.10, 0.14, 0.92, 0.72])
                modal_lines = [t for t, _, _ in modal_items]
                modal_low = " ".join(t.lower() for t in modal_lines)
                modal_kind = classify_playdek_modal(modal_lines)
                # If shadow is actively waiting on a WAR_EVENT die roll (e.g. US played Arab-Israeli War #13
                # for Ops First and the war event modal fired afterwards), NEVER dismiss it as 'generic_summary'
                # without committing the WAR_EVENT die roll!
                if modal_kind == "generic_summary" and w_die is not None and w_die.get("roll_type") == "WAR_EVENT":
                    modal_kind = "war_result"

            if modal_kind in ("defcon_change", "view_hand", "turn_summary", "generic_summary"):
                if modal_kind == "view_hand":
                    # Remember revealed opponent cards when USSR triggers CIA Created*,
                    # NEVER mis-syncing a "US Hand / American Hand" modal (Lone Gunman / Aldrich Ames) into USSR's hand!
                    vh_flat_u = re.sub(r"[^a-z]", "", modal_low)
                    if not any(k in vh_flat_u for k in ("ushand", "americanhand")):
                        us_own_u = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                        rev_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.08, 0.20, 0.92, 0.72])])
                        all_rev_u = [int(c["card_id"]) for c in rev_cards if int(c["card_id"]) != 6]
                        rev_ids = [cid_r for cid_r in all_rev_u if cid_r not in us_own_u]
                        if rev_ids and (not all_rev_u or len(rev_ids) * 2 >= len(all_rev_u)):
                            _req(
                                f"{engine_url}/sync_observed_hand",
                                {"side": "USSR", "card_ids": rev_ids, "mark_known": True, "preserve_min_size": True},
                            )
                            print(f"[vs_ai] Remembered USSR revealed hand from USSR-side modal ({len(rev_ids)} cards, mark_known=True): {[c['name'] for c in rev_cards if int(c['card_id']) in rev_ids]}", flush=True)
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai] Dismissing USSR-side info modal '{modal_kind}' -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss {modal_kind}"})
                waits = 0
                time.sleep(0.8)
                continue

            if modal_kind in ("coup_result", "war_result", "realign_result", "space_result", "scoring_result", "olympic_result", "summit_result", "trap_result"):
                modal_card_id: int | None = None
                modal_mode: str | None = None
                modal_country_id: int | None = None
                modal_die: int | None = None
                modal_opp_die: int | None = None

                if modal_kind == "scoring_result":
                    us_hand_ids = {int(c["id"]) for c in shadow.get("us_hand", [])}
                    us_hl_id = None
                    if shadow.get("phase") == "HEADLINE":
                        for rec in reversed(shadow.get("history", [])[-4:]):
                            m_hl = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                            if m_hl and rec.get("side") == "US":
                                us_hl_id = int(m_hl.group(1))
                                break
                    # Match full multi-line modal text first (longest region name first so South America / Southeast Asia never match Asia!)
                    m_flat = re.sub(r"[^a-z]", "", " ".join(modal_lines).lower())
                    for r_kw, r_cid in (
                        ("southeastasia", 38),
                        ("southamerica", 81),
                        ("centralamerica", 37),
                        ("middleeast", 3),
                        ("africa", 79),
                        ("europe", 2),
                        ("asia", 1),
                    ):
                        if r_kw in m_flat:
                            modal_card_id = r_cid
                            break
                    if modal_card_id is None:
                        for ln in modal_lines:
                            if "scoring" in ln.lower():
                                cm = match_card_title(ln, min_score=0.72)
                                if cm and cm[0] in SCORING_CARD_IDS:
                                    modal_card_id = cm[0]
                                    break
                    if modal_card_id is not None and (modal_card_id in us_hand_ids or modal_card_id == us_hl_id):
                        print(f"[vs_ai] Scoring modal #{modal_card_id} belongs to US (not USSR Headline) -> dismissing only", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Dismiss Own Headline Scoring"})
                        waits = 0
                        time.sleep(0.9)
                        continue
                    modal_mode = "event"
                elif modal_kind == "space_result":
                    # Own US Headline auto-space event (e.g. #18 Captured Nazi Scientist*, #80 One Small Step) pops
                    # 'AUTO SUCCESS!' while shadow still awaits USSR's Headline card -> dismiss without syncing as USSR!
                    sp_flat = re.sub(r"[^a-z]", "", " ".join(modal_lines).lower())
                    us_hl_sp_id = None
                    if shadow.get("phase") == "HEADLINE":
                        for rec in reversed(shadow.get("history", [])[-4:]):
                            m_hl = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                            if m_hl and rec.get("side") == "US":
                                us_hl_sp_id = int(m_hl.group(1))
                                break
                    if (
                        shadow.get("phase") == "HEADLINE"
                        and us_hl_sp_id in (18, 80)
                        and (
                            "autosuccess" in sp_flat
                            or (us_hl_sp_id == 18 and "capturednazi" in sp_flat)
                            or (us_hl_sp_id == 80 and "onesmallstep" in sp_flat)
                        )
                    ):
                        print(f"[vs_ai] Space AUTO SUCCESS modal belongs to US Headline #{us_hl_sp_id} -> dismissing only", flush=True)
                        mx_sp, my_sp = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx_sp, "ny": my_sp, "label": "Dismiss Own Headline Space Modal"})
                        waits = 0
                        time.sleep(0.9)
                        continue
                    era_excl = _era_excluded_card_ids(int(shadow.get("turn", 10)))
                    us_hand_ids_sp = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                    eff_s = {str(e).upper() for e in (shadow.get("active_effects") or [])}
                    fc_sp = read_floating_event_card(perceptor, frame)
                    if (
                        fc_sp is not None
                        and int(fc_sp[0]) not in era_excl
                        and int(fc_sp[0]) not in us_hand_ids_sp
                    ):
                        c_ops = int(CARDS_BY_ID.get(int(fc_sp[0]), {}).get("ops", 0))
                        if c_ops >= 2 or int(fc_sp[0]) in (18, 80) or any("BREZHNEV" in e for e in eff_s):
                            modal_card_id = int(fc_sp[0])
                    if modal_card_id is None:
                        card_boxes = ocr_roi(perceptor, frame, [0.11, 0.31, 0.34, 0.50])
                        cm = _match_card_from_ocr_boxes(card_boxes, min_score=0.72, excluded_ids=era_excl | us_hand_ids_sp)
                        if cm:
                            c_ops = int(CARDS_BY_ID.get(int(cm[0]), {}).get("ops", 0))
                            if c_ops >= 2 or int(cm[0]) in (18, 80) or any("BREZHNEV" in e for e in eff_s):
                                modal_card_id = cm[0]
                    modal_die = count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                    # Captured Nazi Scientist (#18) and "One Small Step..." (#80) advance the Space Race track as
                    # EVENTS with NO die roll — classify them as 'event' rather than 'space' so shadow never
                    # rejects them as a duplicate Space Race attempt!
                    modal_mode = "event" if (modal_card_id in (18, 80) and modal_die is None) else "space"
                else:
                    era_excl = _era_excluded_card_ids(int(shadow.get("turn", 10)))
                    us_hand_ids_mod = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                    # On multi-Realignment cards (e.g. Pershing II #99 2nd/3rd realign), shadow already knows the
                    # active USSR card — keep it instead of mis-OCR'ing a map country label!
                    if (
                        modal_kind == "realign_result"
                        and shadow.get("decision_player") == "USSR"
                        and shadow.get("decision_type") != "SELECT_CARD"
                        and int(shadow.get("pending_op_card_id") or 0) > 0
                    ):
                        modal_card_id = int(shadow["pending_op_card_id"])
                    else:
                        # Prefer the crisp lower-right floating card dock (pure white header at 2048x1280 Retina!)
                        # over the left-modal box [0.11..0.35, 0.25..0.56] — on realign_result that left-modal box
                        # is the TARGET COUNTRY TILE (e.g. 'Panama' -> false #64 Panama Canal Returned!), NOT a card!
                        fc_pref = read_floating_event_card(perceptor, frame)
                        if (
                            fc_pref is not None
                            and int(fc_pref[0]) not in era_excl
                            and int(fc_pref[0]) not in us_hand_ids_mod
                        ):
                            modal_card_id = int(fc_pref[0])
                        elif modal_kind != "realign_result":
                            card_boxes = ocr_roi(perceptor, frame, [0.11, 0.25, 0.35, 0.56])
                            cm = _match_card_from_ocr_boxes(
                                card_boxes,
                                min_score=0.74,
                                excluded_ids=era_excl | us_hand_ids_mod,
                            )
                            if cm:
                                modal_card_id = cm[0]
                    if modal_kind == "coup_result":
                        modal_mode = "coup"
                        m_ctry = re.search(r"coup\s+in\s+([a-z\s\.\-/]+)", modal_low)
                        if m_ctry:
                            modal_country_id = match_country_name(m_ctry.group(1))
                        modal_die = count_playdek_die_pips(frame)
                    elif modal_kind == "realign_result":
                        modal_mode = "realign"
                        m_re = re.search(r"realignment\s*(?:in\s*)?([a-z\s\.\-/]+)", modal_low)
                        if m_re:
                            modal_country_id = match_country_name(m_re.group(1))
                        if modal_country_id is None:
                            for ml in modal_lines:
                                ml_c = re.sub(r"(?i)realignment|result|summary|success|failed|failure|no\s*change|target", "", ml).strip(" :-")
                                if 3 <= len(ml_c) <= 28:
                                    mc_re = match_country_name(ml_c)
                                    if mc_re is not None:
                                        modal_country_id = mc_re
                                        break
                        try:
                            modal_die, modal_opp_die = count_two_playdek_dice(frame, roller_side="USSR")
                        except TypeError:
                            modal_die, modal_opp_die = count_two_playdek_dice(frame)
                        try:
                            (ROOT / "cache").mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(ROOT / "cache" / "last_realign_modal.png"), frame)
                        except Exception:
                            pass
                    elif modal_kind in ("olympic_result", "summit_result"):
                        modal_mode = "event"
                        try:
                            modal_die, modal_opp_die = count_two_playdek_dice(frame, roller_side="USSR")
                        except TypeError:
                            modal_die, modal_opp_die = count_two_playdek_dice(frame)
                        try:
                            (ROOT / "cache").mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(ROOT / "cache" / "last_realign_modal.png"), frame)
                        except Exception:
                            pass
                    elif modal_kind == "trap_result":
                        modal_mode = "trap"
                        modal_die = count_playdek_die_pips(frame, roi=(0.62, 0.28, 0.78, 0.50))
                        if modal_die is None:
                            modal_die = count_playdek_die_pips(frame)
                        modal_die = _parse_trap_escape_outcome(modal_lines, modal_die)
                    else:
                        modal_mode = "event"
                        modal_die = count_playdek_die_pips(frame)
                        if modal_die is None:
                            # War/Event modals often place their red/blue die outside the Coup ROI; our strict
                            # red/blue HSV + rounded-square geometry makes scanning the wider modal strip safe!
                            modal_die = count_playdek_die_pips(frame, roi=(0.48, 0.32, 0.88, 0.64))
                        if modal_die is None and modal_kind == "war_result":
                            modal_die = count_playdek_die_pips(frame, roi=(0.14, 0.24, 0.88, 0.66))
                        if modal_kind == "war_result":
                            # Playdek explicitly displays 'VICTORY' or 'DEFEAT' on War Event modals (#11 Korean War,
                            # #13 Arab-Israeli War, #24 Indo-Pakistani War, #36 Brush War, #102 Iran-Iraq War).
                            # War outcomes are binary (win vs lose) — override any miscounted pip so e.g. a failed
                            # Korean War showing 'DEFEAT' can NEVER commit die=6 and flip South Korea / VP backwards!
                            has_vic = any(k in modal_low for k in ("victory", "success", "succeeded", "wins", "won", "conquered"))
                            has_def = any(k in modal_low for k in ("defeat", "failed", "failure", "unsuccessful", "no change", "no effect", "repelled", "stalemate"))
                            if has_def and not has_vic:
                                modal_die = 1
                            elif has_vic and not has_def:
                                modal_die = 6
                            elif modal_die is None:
                                m_wd = re.search(r"(?:victory|defeat|roll|die|result)\s*[:=]?\s*([1-6])", modal_low)
                                if m_wd:
                                    modal_die = int(m_wd.group(1))
                                else:
                                    # Never dismiss a war_result modal with die=None (even when USSR starts directly
                                    # from SELECT_CARD so w_die is still None): commit fallback die=2 and schedule
                                    # an immediate post-USSR board sync to align the true war outcome!
                                    print(
                                        f"[vs_ai] USSR war_result die unreadable (lines={modal_lines[:12]}) -> fallback die=2 + board sync",
                                        flush=True,
                                    )
                                    modal_die = 2
                                    needs_post_ussr_board_sync = True

                    if modal_country_id is None and modal_kind in ("coup_result", "realign_result", "war_result"):
                        mid_boxes = ocr_roi(perceptor, frame, [0.35, 0.20, 0.88, 0.56])
                        modal_country_id = _match_modal_target_country_from_boxes(mid_boxes)

                # Never misattribute US's own just-played card modal (e.g. Captured Nazi Scientist Space Race, Korean War, etc.) to USSR
                # when shadow is already on USSR's NEXT Action Round (`SELECT_CARD`).
                # CRITICAL EXCEPTION: when `shadow["decision_type"] != "SELECT_CARD"` (e.g. US played Lone Gunman #62 or
                # Che #107 with ResolveEventFirst and shadow is actively waiting for USSR's event Coup/Ops!), this modal
                # IS USSR's event action (and may drop DEFCON 3->2!) — NEVER dismiss it without syncing into shadow!
                is_own_modal, last_sel_cid = _is_own_just_played_card_modal(
                    shadow,
                    modal_kind,
                    modal_card_id,
                    hud_active_side=hud.get("active_side"),
                    own_side="US",
                )
                if is_own_modal:
                    print(
                        f"[vs_ai] Modal '{modal_kind}' card #{modal_card_id} belongs to US's just-played card (#{last_sel_cid}) -> dismissing only",
                        flush=True,
                    )
                    if has_center_card_preview(frame):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover Own {modal_kind}"})
                        time.sleep(0.45)
                    mx, my = find_modal_confirm_xy(frame)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss Own {modal_kind}"})
                    waits = 0
                    time.sleep(0.9)
                    continue

                if modal_card_id is None:
                    # Fallback to Playdek's floating card dock (e.g. Che #107 Coup modal omits card title!)
                    us_hand_ids = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                    fc_mod = read_floating_event_card(perceptor, frame)
                    if fc_mod is not None and int(fc_mod[0]) not in us_hand_ids:
                        modal_card_id = int(fc_mod[0])
                        last_ussr_floating_cid = (int(shadow["turn"]), int(shadow["ar"]), modal_card_id)
                    elif (
                        last_ussr_floating_cid is not None
                        and last_ussr_floating_cid[0] == int(shadow["turn"])
                        and last_ussr_floating_cid[1] == int(shadow["ar"])
                        and last_ussr_floating_cid[2] not in us_hand_ids
                    ):
                        modal_card_id = int(last_ussr_floating_cid[2])
                if modal_kind == "space_result" and modal_card_id in (18, 80) and modal_die is None:
                    modal_mode = "event"

                print(
                    f"[vs_ai] Observed USSR modal '{modal_kind}': card=#{modal_card_id}, country=#{modal_country_id}, die={modal_die}/{modal_opp_die}",
                    flush=True,
                )
                # Refresh top HUD so we never misattribute a lingering Headline modal to AR1 (or double-commit the same modal!)
                hud = read_top_hud(perceptor, frame)
                last_hud = hud
                is_lingering_hl = shadow.get("phase") == "ACTION_ROUND" and (hud.get("is_headline") or hud.get("ar") == 0)
                is_pending_event_first_ops = (
                    modal_card_id is not None
                    and shadow.get("decision_player") == "USSR"
                    and shadow.get("decision_type") in ("SELECT_OP_MODE", "SELECT_PLAY_MODE")
                    and int(shadow.get("pending_op_card_id") or 0) == int(modal_card_id)
                )
                is_multi_realign_step = (
                    modal_kind == "realign_result"
                    and shadow.get("decision_player") == "USSR"
                    and shadow.get("decision_type") == "POINT_NODE"
                )
                is_dup_modal_card = (
                    not is_pending_event_first_ops
                    and not is_multi_realign_step
                    and shadow.get("waiting_for_die") is None
                    and modal_card_id is not None
                    and any(
                        rec.get("side") == "USSR" and f"SelectCard #{modal_card_id}" in str(rec.get("action_name", ""))
                        for rec in (shadow.get("history") or [])[-3:]
                    )
                )
                modal_already_dismissed = False
                missed_hl_scoring_cid: int | None = None
                if is_lingering_hl or is_dup_modal_card:
                    if (
                        is_lingering_hl
                        and not is_dup_modal_card
                        and modal_kind == "scoring_result"
                        and modal_card_id is not None
                        and int(modal_card_id) in SCORING_CARD_IDS
                        and not any(
                            int(rec_h.get("turn", 0)) == int(shadow.get("turn", 0))
                            and int(rec_h.get("ar", 0)) == 0
                            and f"SelectCard #{int(modal_card_id)}" in str(rec_h.get("action_name", ""))
                            for rec_h in (shadow.get("history") or [])[-16:]
                        )
                    ):
                        missed_hl_scoring_cid = int(modal_card_id)
                        print(
                            f"[vs_ai] Missed USSR Headline Scoring modal card=#{missed_hl_scoring_cid} -> dismissing & forcing immediate VP sync!",
                            flush=True,
                        )
                    else:
                        print(
                            f"[vs_ai] Skipping duplicate/lingering USSR modal '{modal_kind}' card=#{modal_card_id} (hl={is_lingering_hl}, dup={is_dup_modal_card}) -> dismissing only",
                            flush=True,
                        )
                else:
                    live_defcon_modal = detect_defcon_from_top_bar(frame)
                    # Do NOT feed an AR >= 1 Coup/War/Realign/Space modal into shadow's HEADLINE phase!
                    if (
                        shadow.get("phase") == "HEADLINE"
                        and modal_kind in ("coup_result", "realign_result", "space_result", "scoring_result", "war_result", "trap_result")
                        and (hud.get("ar") or 0) >= 1
                    ):
                        sh_t = int(shadow["turn"])
                        hud_t = int(hud["turn"]) if hud.get("turn") else sh_t
                        live_t = hud_t if abs(hud_t - sh_t) <= 1 else sh_t
                        # We already extracted all AR1 modal fields above -> dismiss the dark AR1 modal FIRST
                        # so the bottom Game Log bar is bright & unobstructed (eliminates 'stayed dark' loops!).
                        if (
                            has_zoomed_scoring_card_overlay(frame)
                            if modal_kind == "scoring_result"
                            else has_center_card_preview(frame)
                        ):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover AR1 {modal_kind}"})
                            time.sleep(0.55)
                        mx_pre, my_pre = find_modal_confirm_xy(frame)
                        print(
                            f"[vs_ai] Shadow still in HEADLINE while Steam is AR{hud.get('ar')} -> "
                            f"dismissing AR1 '{modal_kind}' modal ({mx_pre:.3f}, {my_pre:.3f}) before reading T{live_t} Headline Game Log",
                            flush=True,
                        )
                        _req(
                            f"{hud_url}/api/click_norm",
                            {"nx": mx_pre, "ny": my_pre, "label": f"Dismiss AR1 {modal_kind} Before Headline Log"},
                        )
                        modal_already_dismissed = True
                        time.sleep(0.85)
                        f_hl_cap = _capture_raw(hud_url)
                        f_hl_bright = f_hl_cap if f_hl_cap is not None else frame
                        hl_lines = _read_latest_ussr_gamelog(hud_url, perceptor, f_hl_bright, live_t, 0, retries=2)
                        if hl_lines:
                            _sync_ussr_from_gamelog_lines(
                                engine_url, hl_lines, shadow, live_defcon=live_defcon_modal
                            )
                        _finish_current_ussr_card_substeps(engine_url)
                        shadow = _req(f"{engine_url}/summary")
                        if shadow.get("phase") == "HEADLINE" and perceptor is not None:
                            # Backup: read the untruncated bottom 'Turn N, Headline Phase' tab subtitle
                            # (e.g. 'Africa Scoring & Defectors') directly if the popup body was right-clipped.
                            bot_hl_items = ocr_roi(perceptor, f_hl_bright, [0.05, 0.935, 0.995, 0.999])
                            hl_tx = None
                            for tb_h, _sb_h, cxy_h in reversed(bot_hl_items):
                                fl_h = _normalize_gamelog_digits(re.sub(r"[^a-z0-9]", "", tb_h.lower()))
                                if "headline" in fl_h and f"turn{live_t}" in fl_h:
                                    hl_tx = float(cxy_h[0])
                                    break
                            if hl_tx is not None:
                                tab_hl_lines = [
                                    tb_h
                                    for tb_h, _sb_h, cxy_h in bot_hl_items
                                    if abs(float(cxy_h[0]) - hl_tx) <= 0.14
                                    and not ("turn" in tb_h.lower() and "headline" in tb_h.lower())
                                ]
                                if tab_hl_lines:
                                    _sync_ussr_from_gamelog_lines(
                                        engine_url, tab_hl_lines, shadow, live_defcon=live_defcon_modal
                                    )
                                    _finish_current_ussr_card_substeps(engine_url)
                                    shadow = _req(f"{engine_url}/summary")
                    sync_modal_lines = list(modal_lines)
                    sync_modal_cid = modal_card_id
                    if (
                        modal_kind in ("coup_result", "realign_result")
                        and sync_modal_cid is not None
                        and str(CARDS_BY_ID.get(int(sync_modal_cid), {}).get("side", "")).upper() == "US"
                    ):
                        sh_t_un = int(shadow["turn"])
                        sh_ar_un = int(shadow["ar"])
                        if _detect_un_intervention_for_ussr_modal(
                            perceptor,
                            frame,
                            sh_t_un,
                            sh_ar_un,
                            sync_modal_lines,
                            last_ussr_floating_cid=last_ussr_floating_cid,
                        ):
                            paired_name = CARDS_BY_ID.get(int(sync_modal_cid), {}).get("name", f"#{sync_modal_cid}")
                            print(
                                f"[vs_ai] Detected USSR #32 (UN Intervention) pairing with US card #{sync_modal_cid} ({paired_name}) from Game Log bar -> replaying UN Intervention!",
                                flush=True,
                            )
                            sync_modal_lines.extend(["Event: UN Intervention", f"USSR plays {paired_name}"])
                            sync_modal_cid = 32
                    if (
                        shadow.get("phase") == "HEADLINE"
                        and modal_kind in ("coup_result", "realign_result", "space_result", "scoring_result", "war_result", "trap_result")
                        and (hud.get("ar") or 0) >= 1
                    ):
                        print(
                            f"[vs_ai] Refusing to feed AR{hud.get('ar')} modal '{modal_kind}' card=#{sync_modal_cid} into shadow HEADLINE phase",
                            flush=True,
                        )
                    else:
                        _sync_ussr_from_gamelog_lines(
                            engine_url,
                            sync_modal_lines,
                            shadow,
                            modal_card_id=sync_modal_cid,
                            modal_mode=modal_mode,
                            modal_country_id=modal_country_id,
                            modal_die=modal_die,
                            modal_opp_die=modal_opp_die,
                            live_defcon=live_defcon_modal,
                        )
                if not modal_already_dismissed:
                    mx, my = find_modal_confirm_xy(frame)
                    _ussr_need_uncover = (
                        has_zoomed_scoring_card_overlay(frame)
                        if modal_kind == "scoring_result"
                        else has_center_card_preview(frame)
                    )
                    if _ussr_need_uncover:
                        # Wait 0.65s after tapping center preview so Playdek finishes dismissing the zoomed scoring card
                        # before clicking the right-side checkmark circle (0.964, 0.420)!
                        if is_lingering_hl or is_dup_modal_card:
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.742, "ny": 0.750, "label": f"Toggle Preview {modal_kind}"})
                            time.sleep(0.40)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover USSR {modal_kind}"})
                        time.sleep(0.65)
                        f_unc_u = _capture_raw(hud_url)
                        if f_unc_u is not None and (
                            has_zoomed_scoring_card_overlay(f_unc_u)
                            if modal_kind == "scoring_result"
                            else has_center_card_preview(f_unc_u)
                        ):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.742, "ny": 0.750, "label": f"Toggle Preview2 {modal_kind}"})
                            time.sleep(0.40)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover2 USSR {modal_kind}"})
                            time.sleep(0.55)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss USSR {modal_kind}"})
                    time.sleep(0.9)
                if missed_hl_scoring_cid is not None:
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
                                        f"[vs_ai] Missed USSR Headline Scoring #{missed_hl_scoring_cid} -> immediate Top-HUD VP sync {res_sc['changed']}",
                                        flush=True,
                                    )
                    except Exception:
                        pass
                waits = 0
                continue

            # Check if an event interrupted USSR turn for a US decision (Marshall Plan, East European Unrest, Independent Reds, Blockade, Olympic Games, Wargames, Summit)!
            # ALWAYS align shadow to US's event decision FIRST so DeepStruggle 1573 Elo itself makes the move (only fall back if alignment fails)!
            if is_map_influence_prompt(top_txt):
                if shadow.get("phase") == "SETUP" or "setup" in top_flat:
                    # USSR AI already finished Setup on Steam and Playdek is prompting US to place its 7 WE
                    # Setup influence: advance shadow past USSR's 6 EE Setup points & sync USSR's live board
                    # so AlphaStruggle itself places US's Setup (NEVER hijack Setup as UnknownEvent!).
                    print("[vs_ai] Steam finished USSR Setup -> advancing shadow to US SETUP & aligning live board!", flush=True)
                    _finish_current_ussr_card_substeps(engine_url)
                    sh_su = _req(f"{engine_url}/summary")
                    _, _, last_effect_sigs = _align_live_board_in_place(
                        hud_url,
                        engine_url,
                        perceptor,
                        countries,
                        sh_su,
                        effect_icon_cache,
                        last_effect_sigs,
                        label="Post-USSR-Setup",
                    )
                    waits = 0
                    continue
                _map_ev_hint = (
                    int(last_headline_preview_cid[1])
                    if (
                        shadow.get("phase") == "HEADLINE"
                        and last_headline_preview_cid is not None
                        and int(last_headline_preview_cid[0]) == int(shadow.get("turn", 0))
                    )
                    else None
                )
                if _align_shadow_to_us_event(
                    hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=_map_ev_hint
                ):
                    waits = 0
                    continue
                # Match 234105 T9 AR1 regression: when USSR plays a DEFCON-degrading card (e.g. #89 KAL-007
                # + 4 Ops) while NORAD* (#106) is active, Steam prompts `Place 1 Influence` AFTER USSR finishes
                # its full AR1 -> read USSR's finished AR Game Log to replay USSR's card+Ops and land on US NORAD!
                if (
                    shadow.get("phase") == "ACTION_ROUND"
                    and shadow["decision_player"] == "USSR"
                    and "NORAD_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}
                    and "place1influence" in top_flat
                ):
                    try:
                        gl_norad = _read_latest_ussr_gamelog(
                            hud_url, perceptor, frame, int(shadow["turn"]), int(shadow["ar"]), retries=2
                        )
                        if gl_norad:
                            _sync_ussr_from_gamelog_lines(
                                engine_url, gl_norad, shadow, live_defcon=detect_defcon_from_top_bar(frame)
                            )
                            sh_nr = _req(f"{engine_url}/summary")
                            if sh_nr.get("decision_player") == "US" and sh_nr.get("decision_type") == "POINT_NODE":
                                print(
                                    f"[vs_ai] NORAD* end-of-USSR-AR sync succeeded via Game Log -> US POINT_NODE (rcid={sh_nr.get('resolving_card_id', 0)})!",
                                    flush=True,
                                )
                                waits = 0
                                continue
                    except Exception as exc_nr:
                        print(f"[vs_ai] NORAD Game Log sync note: {exc_nr}", flush=True)
                if hud.get("active_side") == "US":
                    # First: if Steam simply dropped/swallowed our click on AlphaStruggle's exact chosen country
                    # (`retry_cid` from recent US PointNode history) and that exact country IS glowing on Steam,
                    # re-click that exact model-chosen target once (never a blind heuristic country!).
                    if waits == 1 and re.search(r"place\d+moreinfluence", top_flat):
                        retry_exact_cid: int | None = None
                        for rec_ex in reversed((shadow.get("history") or [])[-6:]):
                            if rec_ex.get("side") == "US":
                                m_ex = re.search(r"PointNode #(\d+)", str(rec_ex.get("action_name", "")))
                                if m_ex:
                                    retry_exact_cid = int(m_ex.group(1))
                                    break
                        if retry_exact_cid is not None and str(retry_exact_cid) in countries:
                            ex_dx, ex_dy = detect_camera_offset(frame)
                            ex_glow = _find_glowing_countries_compat(frame, countries, cam_dy=ex_dy)
                            if retry_exact_cid in ex_glow:
                                rx_ex, ry_ex = countries[str(retry_exact_cid)]
                                ex_dy, p_ex = _pan_map_for_country(hud_url, ry_ex, ex_dy)
                                rx_ea = max(0.02, min(0.98, float(rx_ex) + ex_dx))
                                ry_ea = max(0.08, min(0.77, float(ry_ex) + ex_dy))
                                print(
                                    f"[vs_ai] Re-clicking dropped model target #{retry_exact_cid} ({COUNTRIES_BY_ID.get(retry_exact_cid, {}).get('name', '?')}) ({rx_ea:.3f}, {ry_ea:.3f})",
                                    flush=True,
                                )
                                _req(f"{hud_url}/api/click_norm", {"nx": rx_ea, "ny": ry_ea, "label": f"Retry Model Target #{retry_exact_cid}"})
                                if p_ex is not None:
                                    _restore_map_pan(hud_url, p_ex)
                                waits += 1
                                time.sleep(0.65)
                                continue
                    # NEVER blindly click hardcoded fallback countries when US's own AR Ops/China Card still
                    # has remaining points on Steam due to board drift (strictly no heuristic fallback)!
                    waits += 1
                    print(
                        f"[vs_ai] Refusing blind heuristic fallback on US AR Ops prompt ('{top_txt[:50]}', waits={waits})",
                        flush=True,
                    )
                    if waits >= 4:
                        print("[vs_ai] Pausing cleanly rather than blindly placing remaining US Ops.", flush=True)
                        break
                    time.sleep(0.6)
                    continue
                waits += 1
                print(
                    f"[vs_ai] Refusing blind map-prompt fallback ('{top_txt[:50]}', waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly clicking map countries.", flush=True)
                    break
                time.sleep(0.6)
                continue
            if any(k in top_flat for k in ("discard", "reveal", "returnacard")) and "headline" not in top_flat:
                ev_hint_disc = (
                    10
                    if any(k in top_flat for k in ("blockade", "westgermany", "3ops", "3or"))
                    else None
                )
                if _align_shadow_to_us_event(
                    hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=ev_hint_disc
                ):
                    waits = 0
                    continue
                waits += 1
                print(
                    f"[vs_ai] Refusing blind discard fallback ('{top_txt[:50]}', waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly discarding a card.", flush=True)
                    break
                time.sleep(0.6)
                continue
            # If a blue "Headline <Card>" confirm button is already visible on the right (e.g. after Headline-vs-AR offset), click it!
            if "headline" in top_flat and waits >= 1:
                hl_items = ocr_roi(perceptor, frame, [0.68, 0.28, 0.99, 0.55])
                hl_btn = next(((t, cxy) for t, _, cxy in hl_items if t.strip().lower().startswith("headline")), None)
                if hl_btn is not None:
                    print(f"[vs_ai] USSR-wait Headline confirm button '{hl_btn[0]}' -> clicking {hl_btn[1]}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": hl_btn[1][0], "ny": hl_btn[1][1], "label": hl_btn[0]})
                    waits = 0
                    time.sleep(2.2)
                    continue
                if "selectacardtoheadline" in top_flat and shadow.get("phase") == "HEADLINE" and waits >= 2:
                    # Space Race Box 4 ("Opponent reveals Headline first"): USSR already committed its Headline card
                    # and Steam is prompting US to pick Headline! Sync US's freshly dealt hand FIRST (so dummy fallback
                    # can never pick a card US holds), pass any cached Headline preview card ID (`last_headline_preview_cid`),
                    # and sync USSR's revealed Headline card in-place so AlphaStruggle sees USSR's actual revealed Headline!
                    cur_t_sb4 = int(shadow.get("turn", 0))
                    try:
                        raw_sb4 = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
                        clean_sb4 = _dedup_cards(raw_sb4)
                        dealt_sb4 = [int(c["card_id"]) for c in clean_sb4 if int(c["card_id"]) != 6]
                        min_sb4 = 7 if cur_t_sb4 <= 3 else 8
                        if len(dealt_sb4) >= min_sb4:
                            _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": dealt_sb4})
                            shadow = _req(f"{engine_url}/summary")
                    except Exception:
                        pass
                    sb4_hint = (
                        int(last_headline_preview_cid[1])
                        if (last_headline_preview_cid is not None and last_headline_preview_cid[0] == cur_t_sb4)
                        else None
                    )
                    print(
                        f"[vs_ai] Steam is on 'Select a Card to Headline' while shadow awaits USSR -> syncing USSR revealed Headline (Space Box 4, hint=#{sb4_hint}) first",
                        flush=True,
                    )
                    aligned_hl = _align_shadow_to_us_event(
                        hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=sb4_hint
                    )
                    if not aligned_hl:
                        print("[vs_ai] In-place Headline handoff did not reach US -> falling back to import_live_steam_state", flush=True)
                        try:
                            import_live_steam_state(hud_url, engine_url)
                        except Exception as exc:
                            print(f"[vs_ai] Headline re-align failed ({exc})", flush=True)
                    waits = 0
                    continue
            cur_vp = int(hud["vp"]) if hud.get("vp") is not None else int(shadow.get("vp", 0))
            cur_d = int(hud["defcon"]) if hud.get("defcon") is not None else int(shadow.get("defcon", 3))
            modal_flat = re.sub(r"[^a-z]", "", modal_low)
            if "selectaregion" in modal_flat or ("chernobyl" in modal_flat and "options" in modal_flat):
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=94):
                    waits = 0
                    continue
            if has_olympic_choice_buttons(modal_items):
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=20):
                    waits = 0
                    continue
            if any(k in modal_low for k in ("end the game", "endgame")) and any(k in modal_low for k in ("continue", "decline")):
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=100):
                    waits = 0
                    continue
            if ("summit" in modal_low and any(k in modal_low for k in ("improve defcon", "degrade defcon", "no change"))) or (
                "improve defcon" in modal_low and "degrade defcon" in modal_low
            ):
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow, ev_cid_hint=45):
                    waits = 0
                    continue
            # Strictly no blind heuristic choice-modal fallback (_handle_unexpected_choice_modal)!
            # Optional US discard prompt during USSR/Headline wait (e.g. #108 Our Man in Tehran
            # 'You May Discard Cards from the Deck' or #77 "Ask Not What Your Country Can Do For You..."
            # 'You May Discard a Card from Your Hand'): ALWAYS align shadow into US's SELECT_CARD substep
            # FIRST so AlphaStruggle makes the real neural discard decision instead of blindly clicking
            # 'Do Not Discard' and desyncing shadow!
            if any(k in top_flat for k in ("youmaydiscard", "maydiscardacard", "discardacardfromyourhand", "discardcardsfromthedeck")):
                # Match 25 T9 AR3 guard: if shadow is ALREADY on USSR rcid=95 (zero-3op #95 Debt Crisis under Purge)
                # or USSR pcid=10 (zero-3op #10 Blockade), NEVER call `_align_shadow_to_us_event` — that would
                # prematurely drain USSR's #95 double-influence substeps before US even clicks 'Do Not Discard'!
                _is_zero_3op_ussr_handoff = (
                    shadow.get("decision_player") == "USSR"
                    and shadow.get("decision_type") != "SELECT_CARD"
                    and (
                        int(shadow.get("resolving_card_id") or 0) == 95
                        or int(shadow.get("pending_op_card_id") or 0) == 10
                    )
                )
                if (not _is_zero_3op_ussr_handoff) and _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow):
                    waits = 0
                    continue
                if _is_zero_3op_ussr_handoff:
                    dnd_items = ocr_roi(perceptor, frame, [0.76, 0.65, 0.99, 0.79])
                    dnd_btn = next(
                        (
                            (t, cxy)
                            for t, _, cxy in dnd_items
                            if any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("donotdiscar", "donot", "done", "cancel", "skip"))
                        ),
                        None,
                    )
                    if dnd_btn is not None:
                        print(
                            f"[vs_ai] Forced zero-3op discard prompt '{top_txt}' -> clicking '{dnd_btn[0]}' {dnd_btn[1]}",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": dnd_btn[1][0], "ny": dnd_btn[1][1], "label": f"Dismiss Zero-3Op Discard ({dnd_btn[0]})"})
                        waits = 0
                        time.sleep(0.9)
                        continue
            # Question prompt ("Play <Card>?", "Return It", etc.) during USSR/Headline wait -> align to model ONLY (never blind click!)
            if "?" in top_txt and waits >= 2:
                if _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, shadow):
                    waits = 0
                    continue

            # If a zoomed center card preview (e.g. from tapping floating USSR card #21 NATO*) is open on screen,
            # Playdek pauses the game, covers 'Waiting for Opponent to decide...', and swallows bottom Game Log
            # clicks -> dismiss the zoomed card preview FIRST before trying to read the Game Log!
            if has_center_card_preview(frame):
                print("[vs_ai] Dismissing zoomed card preview blocking USSR turn/Game Log -> clicking (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Center Preview Before Game Log"})
                time.sleep(0.45)
                continue

            # No modal -> ALWAYS refresh live top HUD before reading USSR's Game Log (never rely on stale cached AR!)
            hud = read_top_hud(perceptor, frame)
            last_hud = hud
            _sync_live_hud_scalars(engine_url, hud, shadow)
            m_top_ar = re.search(r"ar\s*(\d+)", top_txt)
            # Guard against single-frame Top-HUD turn OCR jumps (e.g. "04" -> "7") when querying bottom Game Log
            sh_turn = int(shadow["turn"])
            hud_turn = int(hud["turn"]) if hud.get("turn") else sh_turn
            live_turn = hud_turn if abs(hud_turn - sh_turn) <= 1 else sh_turn
            if hud.get("ar") is not None:
                live_ar = int(hud["ar"])
            elif m_top_ar is not None:
                live_ar = int(m_top_ar.group(1))
            else:
                live_ar = int(shadow["ar"])
            is_us_ready = any(k in top_flat for k in ("playyouraction", "selectacard", "chooseaheadline", "selectaheadline")) or (
                shadow.get("decision_type") == "SELECT_CARD"
                and "commit" not in top_flat
                and "waiting" not in top_flat
                and hud.get("active_side") == "US"
                and live_ar == int(shadow.get("ar", 0))
                and live_turn == int(shadow.get("turn", 0))
            )

            # If Steam has ALREADY advanced to the NEXT Turn's Headline (live_turn > sh_turn, OR HUD shows
            # Headline while shadow is already at AR>=6 — e.g. USSR passed optional Space-Box-7 AR8 and
            # flip-clock Turn "09" momentarily OCR'd as None!), finish residual turn substeps immediately
            # so shadow advances into Turn `sh_turn + 1` HEADLINE instead of deadlocking!
            if shadow.get("phase") == "ACTION_ROUND" and (hud.get("is_headline") or live_ar == 0):
                sh_ar_hl = int(shadow.get("ar", 0))
                next_turn_headline_evident = live_turn > sh_turn or (
                    bool(hud.get("is_headline"))
                    and sh_ar_hl >= 6
                    and ("selectacardtoheadline" in top_flat or "headline" in top_flat or waits >= 3)
                )
                if next_turn_headline_evident:
                    print(
                        f"[vs_ai] Steam already in T{max(live_turn, sh_turn + 1)} HEADLINE while shadow stuck on T{sh_turn} AR{sh_ar_hl} "
                        f"(dt={shadow.get('decision_type')}, w_die={w_die}) -> finishing residual turn substeps!",
                        flush=True,
                    )
                    if _finish_current_ussr_card_substeps(engine_url) > 0:
                        needs_post_ussr_board_sync = True
                        waits = 0
                        continue
                if has_center_card_preview(frame):
                    print("[vs_ai] Clearing lingering Headline card preview before AR1 -> clicking center (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Clear Lingering Headline Preview"})
                    waits = 0
                    time.sleep(0.5)
                    continue
                if _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame):
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai] Dismissing lingering Headline modal before AR1 -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Lingering Headline Modal"})
                    waits = 0
                    time.sleep(0.8)
                    continue
                waits += 1
                if waits % 10 == 0:
                    print(
                        f"[vs_ai] Waiting on ACTION_ROUND->HEADLINE transition (sh_t={sh_turn}, sh_ar={sh_ar_hl}, live_t={live_turn}, hud_hl={hud.get('is_headline')}, top={top_txt!r})",
                        flush=True,
                    )
                time.sleep(0.6)
                continue

            # Self-heal missed US influence click (mirror of Match 25 USSR fix 8f394b6): if shadow already moved
            # to USSR while Steam is STILL on US's own AR asking `Place N More Influence`, verify `retry_cid`
            # from US's recent PointNode history is actually glowing on Steam; otherwise click a glowing legal country!
            if (
                waits >= 2
                and shadow.get("phase") == "ACTION_ROUND"
                and hud.get("active_side") == "US"
                and "selectcoup" not in top_flat
                and re.search(r"place\d+moreinfluence", top_flat)
            ):
                hist_r = shadow.get("history") or []
                retry_cid: int | None = None
                for rec_h in reversed(hist_r[-8:]):
                    if rec_h.get("side") == "US":
                        m_pn = re.search(r"PointNode #(\d+)", str(rec_h.get("action_name", "")))
                        if m_pn:
                            retry_cid = int(m_pn.group(1))
                            break
                c_dx, c_dy = detect_camera_offset(frame)
                glow_inf = _find_glowing_countries_compat(frame, countries, cam_dy=c_dy)
                # Strictly NO blind country substitution: ONLY re-click AlphaStruggle's exact last PointNode
                # if that exact country IS glowing on Steam (click dropped by animation)!
                if retry_cid is not None and retry_cid in glow_inf and str(retry_cid) in countries:
                    rx, ry = countries[str(retry_cid)]
                    c_dy, p_d = _pan_map_for_country(hud_url, ry, c_dy)
                    rx_adj = max(0.02, min(0.98, rx + c_dx))
                    ry_adj = max(0.08, min(0.77, ry + c_dy))
                    print(
                        f"[vs_ai] Missed US influence click ({top_txt[:40]!r}) -> clicking #{retry_cid} ({COUNTRIES_BY_ID.get(retry_cid, {}).get('name', '?')}) ({rx_adj:.3f}, {ry_adj:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": rx_adj, "ny": ry_adj, "label": f"Retry Missed US #{retry_cid}"})
                    if p_d is not None:
                        _restore_map_pan(hud_url, p_d)
                    waits = 0
                    time.sleep(0.6)
                    continue

            # First: if shadow is stuck on residual non-SELECT_CARD substeps of an ALREADY-KNOWN card (e.g. USSR resolving
            # US-triggered Warsaw Pact Formed from the prior AR, OR an unresolved USSR WAR_EVENT die roll) while Steam is
            # already on US, finish ONLY those substeps (hard-stops at SELECT_CARD — never invents a fake USSR card!).
            # Exceptions:
            #   1) During HEADLINE (e.g. USSR's Reformer #87 resolving 4 Europe placements after US KAL-007), read the
            #      real Headline Game Log FIRST if we haven't read it yet so exact placements are replayed!
            #   2) During ACTION_ROUND when shadow is at USSR's post-US-event Ops (`SELECT_OP_MODE / SELECT_PLAY_MODE`,
            #      e.g. after US resolved Truman Doctrine #19 or Independent Reds #22), read USSR's completed AR Game Log
            #      FIRST so USSR's exact Ops (e.g. Cuba +1, Saudi Arabia +1) are replayed instead of SafeInfluence guesses!
            if (
                is_us_ready
                and (shadow.get("decision_player") == "USSR" or (w_die is not None and w_die.get("actor") == "USSR"))
                and shadow.get("decision_type") != "SELECT_CARD"
                and not (shadow.get("phase") == "HEADLINE" and last_read_log_key != (live_turn, 0))
                and not (
                    shadow.get("phase") == "ACTION_ROUND"
                    and shadow.get("decision_type") in ("SELECT_OP_MODE", "SELECT_PLAY_MODE")
                    and last_read_log_key != (live_turn, int(shadow.get("ar", 0)))
                )
            ):
                if _finish_current_ussr_card_substeps(engine_url) > 0:
                    needs_post_ussr_board_sync = True
                    waits = 0
                    continue

            # If Steam's top HUD is still momentarily lagging on the PREVIOUS Action Round right after
            # Banner Continue (e.g. shadow already advanced to T2 AR2 USSR while HUD still shows AR 1: US),
            # WAIT cleanly instead of re-reading the already-played T2 USSR AR1 Game Log tab!
            sh_ar = int(shadow.get("ar", 0))
            if (
                shadow.get("phase") == "ACTION_ROUND"
                and live_turn == sh_turn
                and live_ar < sh_ar
                and not is_us_ready
            ):
                waits += 1
                if waits % 10 == 0:
                    print(
                        f"[vs_ai] Waiting for Steam AR{live_ar} to finish transitioning to shadow AR{sh_ar} (waits={waits}, top={top_txt!r})",
                        flush=True,
                    )
                    if any(k in modal_low for k in ("set defcon", "defcon status")):
                        if _has_glowing_right_circle(frame):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.964, "ny": 0.420, "label": "Recover Stuck SetDEFCON Outer Commit"})
                        else:
                            h_d, w_d = frame.shape[:2]
                            cx_d = round(0.5 + (0.954 - 0.5) * min(1.0, (4.0 / 3.0) / max(float(w_d) / float(h_d), 0.5)), 4)
                            _req(f"{hud_url}/api/click_norm", {"nx": cx_d, "ny": 0.420, "label": "Recover Stuck SetDEFCON Checkmark"})
                    elif waits >= 20 and hud.get("active_side") == "US" and "waiting" not in top_flat:
                        # Shadow jumped ahead to AR+1 USSR while Steam is still actively waiting on US AR{live_ar}
                        # (e.g. a failed drag or panned camera obscuring 'Play Your Action Round') -> restore camera
                        # & re-import live Steam state so US never spins until timeout!
                        print(
                            f"[vs_ai] Shadow AR{sh_ar} ahead of live US AR{live_ar} after {waits} waits -> restoring camera & re-importing live state!",
                            flush=True,
                        )
                        try:
                            import_live_steam_state(hud_url, engine_url)
                            waits = 0
                            continue
                        except Exception as exc:
                            print(f"[vs_ai] Live AR re-import failed ({exc})", flush=True)
                time.sleep(0.50)
                continue

            # If shadow is still in HEADLINE while Steam has already moved into ACTION_ROUND (e.g. Defectors canceled USSR Headline),
            # read the real Turn Headline Game Log (ar=0) first rather than trying to match AR1 into HEADLINE!
            if shadow.get("phase") == "HEADLINE" and live_ar >= 1:
                target_log_ar = 0
            elif shadow.get("phase") == "ACTION_ROUND" and live_turn == sh_turn:
                target_log_ar = max(live_ar, sh_ar)
            else:
                target_log_ar = live_ar
            cur_log_key = (live_turn, target_log_ar)

            if last_read_log_key == cur_log_key:
                if shadow.get("decision_type") != "SELECT_CARD":
                    print(f"[vs_ai] Already read Game Log for T{cur_log_key[0]} AR{cur_log_key[1]} -> finishing residual non-card USSR substeps", flush=True)
                    if _finish_current_ussr_card_substeps(engine_url) > 0:
                        needs_post_ussr_board_sync = True
                    waits = 0
                    continue
                # Already tried this (turn, ar) and still on SELECT_CARD -> fall through to live re-import cleanly if US is ready
                log_lines = None
            elif (
                not is_us_ready
                and (
                    "waiting" in top_flat
                    or "opponenttodecide" in top_flat
                    or (shadow.get("phase") == "ACTION_ROUND" and hud.get("active_side") == "USSR" and waits < 2)
                )
            ):
                # Steam HUD explicitly shows USSR is still deciding (including Headline 'Waiting for opponent to decide...')
                # -> wait cleanly instead of dragging the bottom Game Log bar for an unfinished tab!
                waits += 1
                time.sleep(0.65)
                continue
            else:
                log_lines = _read_latest_ussr_gamelog(hud_url, perceptor, frame, cur_log_key[0], cur_log_key[1], retries=3 if is_us_ready else 1)

            if log_lines is None:
                if is_us_ready:
                    # NEVER invent a fake/placeholder USSR card! Re-import the exact live Steam board + active effect icons!
                    print(
                        f"[vs_ai] Could not read USSR Game Log for T{cur_log_key[0]} AR{cur_log_key[1]} while Steam is on US ('{top_txt}') -> syncing live board & active effects via import_live_steam_state",
                        flush=True,
                    )
                    try:
                        import_live_steam_state(hud_url, engine_url, scan_edges=True, scan_piles=True)
                        f_eff = _capture_raw(hud_url)
                        if f_eff is not None:
                            sh_imp = _req(f"{engine_url}/summary")
                            last_effect_sigs = _sync_active_effect_icons(
                                hud_url, engine_url, perceptor, f_eff, effect_icon_cache, last_effect_sigs, shadow=sh_imp
                            )
                        last_read_log_key = cur_log_key
                    except Exception as exc:
                        print(f"[vs_ai] Live board re-import failed ({exc})", flush=True)
                    waits = 0
                    continue
                waits += 1
                gamelog_miss_waits += 1
                if waits >= 2 and has_center_card_preview(frame):
                    print("[vs_ai] USSR wait blocked by zoomed card preview -> dismissing (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Blocking Card Preview"})
                    waits = 0
                    gamelog_miss_waits = 0
                    time.sleep(0.6)
                    continue
                if waits >= 3 and (_has_glowing_right_circle(frame) or has_modal_confirm_circle(frame)):
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai] USSR wait with confirm circle -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss USSR Wait Circle"})
                    waits = 0
                    gamelog_miss_waits = 0
                    time.sleep(0.85)
                    continue
                if gamelog_miss_waits >= 2 or waits >= 120:
                    full_lines_to = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
                    scr_to = classify_playdek_screen(full_lines_to)
                    if scr_to in ("game_over", "offline_game_list", "online_menu"):
                        print(
                            f"[vs_ai] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                            f"VP={hud.get('vp', shadow['vp'])} | DEFCON={hud.get('defcon', shadow['defcon'])} | screen={scr_to} | lines={full_lines_to[:10]}",
                            flush=True,
                        )
                        game_completed = True
                        break
                print(f"[vs_ai] Waiting for Steam AI to complete T{shadow['turn']} AR{shadow['ar']} (top='{top_txt}')...", flush=True)
                time.sleep(0.95)
                # Track consecutive missed Game Log polls separately from opponent-thinking `waits`
                # (Match-10 & Match-19 regression: after long opponent thinking waits=1632x, the very first
                # Game Log miss immediately aborted with `completed=False`!).
                if gamelog_miss_waits >= 60:
                    print("[vs_ai] Timed out waiting for USSR Game Log tab. Stopping cleanly.", flush=True)
                    break
                continue

            gamelog_miss_waits = 0
            print(f"[vs_ai] Read USSR Game Log (T{shadow['turn']} AR{shadow['ar']} {shadow['phase']}): {log_lines}", flush=True)
            gl_exact = _extract_gamelog_exact_countries(log_lines)
            if gl_exact:
                cur_sh_turn_gl = int(shadow.get("turn", 0))
                if cur_sh_turn_gl != gamelog_exact_turn:
                    gamelog_exact_countries.clear()
                    gamelog_exact_turn = cur_sh_turn_gl
                gamelog_exact_countries.update(gl_exact)
            ok = _sync_ussr_from_gamelog_lines(
                engine_url, log_lines, shadow, live_defcon=detect_defcon_from_top_bar(frame)
            )
            if ok:
                last_read_log_key = cur_log_key
                gamelog_fail_key = None
                gamelog_fail_count = 0
                waits = 0
                time.sleep(0.35)
                continue
            # If the Headline/AR tab had not populated USSR's card yet (e.g. ['Turn 1,Headline Phase', 'TS'] or
            # an empty in-progress tab), wait briefly and retry — EXCEPT if Steam is already on US's turn and the
            # same non-empty Game Log entry failed twice (e.g. Bear Trap discard or unmapped card), recover cleanly
            # via import_live_steam_state instead of looping forever!
            sh_after = _req(f"{engine_url}/summary")
            if sh_after.get("decision_type") == "SELECT_CARD" or len(log_lines) < 2:
                if gamelog_fail_key == cur_log_key:
                    gamelog_fail_count += 1
                else:
                    gamelog_fail_key = cur_log_key
                    gamelog_fail_count = 1
                is_trap_log = any(k in re.sub(r"[^a-z]", "", " ".join(log_lines).lower()) for k in ("traproll", "trapescaped", "beartrap"))
                if is_us_ready and (is_trap_log or (len(log_lines) >= 2 and gamelog_fail_count >= 2)):
                    print(
                        f"[vs_ai] USSR Game Log T{cur_log_key[0]} AR{cur_log_key[1]} could not be replayed ({gamelog_fail_count}x, trap={is_trap_log}) while Steam is on US -> syncing live state via import_live_steam_state",
                        flush=True,
                    )
                    try:
                        import_live_steam_state(hud_url, engine_url, scan_edges=True, scan_piles=True)
                        f_eff = _capture_raw(hud_url)
                        if f_eff is not None:
                            sh_imp = _req(f"{engine_url}/summary")
                            last_effect_sigs = _sync_active_effect_icons(
                                hud_url, engine_url, perceptor, f_eff, effect_icon_cache, last_effect_sigs, shadow=sh_imp
                            )
                        last_read_log_key = cur_log_key
                        gamelog_fail_key = None
                        gamelog_fail_count = 0
                    except Exception as exc:
                        print(f"[vs_ai] Live board re-import failed ({exc})", flush=True)
                    waits = 0
                    continue
                waits += 1
                time.sleep(0.9)
                continue
            last_read_log_key = cur_log_key
            # Only finish residual non-SELECT_CARD substeps of this real card (never invent a fake card!)
            _finish_current_ussr_card_substeps(engine_url)
            waits = 0
            continue

        # 4. US Die Roll (Coup / Space / War / Realignment / Olympic / Summit / Trap)
        if shadow.get("waiting_for_die"):
            roll_info = shadow["waiting_for_die"]
            rtype = str(roll_info.get("roll_type", "")).upper()
            needs_two = bool(roll_info.get("needs_two_dice", False))

            # 4a. Fast 0.2ms Space Race path (no slow full-modal OCR over 45 lines of Space Race table text!)
            # Require the modal confirm circle to be visible first so a bare map tile in Indonesia/Australia
            # can NEVER false-trigger a Space Race die pip before the modal finishes opening!
            if rtype == "SPACE_RACE":
                if _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame):
                    pip_val = count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                    if pip_val is not None:
                        rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": pip_val, "opp_die": 0})["record"]
                        print(f"[vs_ai] US Space Race OpenCV die={pip_val} -> {rec['action_name']} (VP={rec['vp']})", flush=True)
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "US Space Continue"})
                        waits = 0
                        time.sleep(0.8)
                        continue
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai] Rolling/continuing US Space Race die -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll US Space Die"})
                    waits += 1
                    time.sleep(1.8)
                    continue
                if waits >= 4:
                    # Modal already closed on Steam -> infer success/fail from live VP/HUD so Space Race never loops!
                    inferred = 1 if (hud.get("vp") is not None and int(hud["vp"]) > int(shadow.get("vp", 0))) else 6
                    rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": inferred, "opp_die": 0})["record"]
                    print(f"[vs_ai] Space Race modal already closed -> inferred die={inferred} ({rec['action_name']})", flush=True)
                    waits = 0
                    continue
                waits += 1
                time.sleep(0.7)
                continue

            # 4b. ALWAYS scan the compact right-hand die panel [0.58..0.92, 0.20..0.68] BEFORE reading
            # OpenCV die pips so Result Preview (or a bare Asia map tile while the modal fades in) can
            # NEVER prematurely commit a fake die=1 before Roll is clicked!
            die_items = ocr_roi(perceptor, frame, [0.58, 0.20, 0.92, 0.68])
            die_texts = [t for t, _, _ in die_items]
            die_joined = " ".join(t.lower() for t in die_texts)
            panel_state = _classify_us_die_panel(die_texts, top_txt)

            if panel_state == "preview":
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai] US Die Preview ({roll_info['roll_type']} {roll_info['target_country']}) -> Roll ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll US Die"})
                waits = 0
                time.sleep(1.8)
                continue

            if panel_state == "result":
                d1: int | None = None
                d2: int | None = None
                if needs_two:
                    try:
                        (ROOT / "cache").mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(ROOT / "cache" / "last_us_realign_modal.png"), frame)
                    except Exception:
                        pass
                    try:
                        d1, d2 = count_two_playdek_dice(frame, roller_side="US")
                    except TypeError:
                        d1, d2 = count_two_playdek_dice(frame)
                    if d1 is None or d2 is None:
                        parsed = parse_die_rolls_from_text(die_texts, needs_two_dice=True)
                        d1 = d1 or parsed.roller_die
                        d2 = d2 or parsed.opp_die
                    if d1 is None or d2 is None:
                        d1, d2 = (d1 or 4), (d2 or 3)
                else:
                    if rtype == "WAR_EVENT":
                        # War outcomes (#36 Brush War, #24 Indo-Pakistani War) are binary: Playdek's explicit
                        # 'VICTORY' / 'DEFEAT' banner text overrides any miscounted die pip (strip 'Victory Points'
                        # / 'Victory on' so rules phrases never spoof a Victory!).
                        war_clean = re.sub(r"victory\s*(?:points?|on\b)", "", die_joined)
                        has_vic_u = any(k in war_clean for k in ("victory", "success"))
                        has_def_u = any(k in war_clean for k in ("defeat", "failed", "failure"))
                        if has_def_u and not has_vic_u:
                            d1 = 1
                        elif has_vic_u and not has_def_u:
                            d1 = 6
                    if d1 is None:
                        d1 = count_playdek_die_pips(frame)
                    if d1 is None and rtype == "WAR_EVENT":
                        d1 = count_playdek_die_pips(frame, roi=(0.48, 0.32, 0.88, 0.64))
                    if d1 is None and rtype == "WAR_EVENT":
                        d1 = count_playdek_die_pips(frame, roi=(0.14, 0.24, 0.88, 0.66))
                    if d1 is None:
                        parsed = parse_die_rolls_from_text(die_texts, needs_two_dice=False)
                        d1 = parsed.roller_die or (5 if "success" in die_joined or "victory" in die_joined else 2)
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(d1), "opp_die": int(d2 or 0)})["record"]
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai] US Die={d1}/{d2 or 0} -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']}) | dismiss ({mx:.3f},{my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "US Die Continue"})
                waits = 0
                time.sleep(0.85)
                continue

            # Match 23 mirror (d717bdd): if US clicked a Coup/Realignment/War target and missed its hitbox
            # so Steam is STILL on 'Select Coup/War/Realign Country' with no Die Preview modal open, retry
            # clicking the last US PointNode at its exact unshifted calibrated coords BEFORE committing a
            # fallback die!
            _still_target_prompt = rtype in ("COUP", "REALIGNMENT", "WAR_EVENT") and any(
                k in top_flat for k in ("selectcoup", "selectrealign", "attemptrealignment", "selectwar")
            )
            if _still_target_prompt and waits in (2, 5):
                retry_die_cid: int | None = None
                for rec_d in reversed((shadow.get("history") or [])[-6:]):
                    if rec_d.get("side") == "US":
                        m_pn_d = re.search(r"PointNode #(\d+)", str(rec_d.get("action_name", "")))
                        if m_pn_d:
                            retry_die_cid = int(m_pn_d.group(1))
                            break
                live_dc_d = detect_defcon_from_top_bar(frame) or int(shadow.get("defcon", 5))
                _has_nuke_subs_d = "NUCLEAR_SUBS_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}
                if (
                    retry_die_cid is not None
                    and str(retry_die_cid) in countries
                    and not (
                        rtype == "COUP"
                        and live_dc_d <= 2
                        and not _has_nuke_subs_d
                        and COUNTRIES_BY_ID.get(retry_die_cid, {}).get("battleground")
                    )
                ):
                    rx_d, ry_d = countries[str(retry_die_cid)]
                    ry_off = 0.006 if waits >= 5 else 0.0
                    rx_click = max(0.02, min(0.98, float(rx_d)))
                    ry_click = max(0.08, min(0.77, float(ry_d) + ry_off))
                    print(
                        f"[vs_ai] Missed US {rtype} target click ({top_txt[:40]!r}) -> re-clicking #{retry_die_cid} unshifted ({rx_click:.3f}, {ry_click:.3f})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": rx_click, "ny": ry_click, "label": f"Retry US {rtype} #{retry_die_cid}"})
                    waits += 1
                    time.sleep(0.65)
                    continue

            # If Steam already moved past the die modal without showing it (e.g. fast auto-resolved event)
            _die_fb_limit = 8 if _still_target_prompt else 3
            if waits >= _die_fb_limit:
                d1_fb = 3
                d2_fb = 3 if needs_two else 0
                if rtype == "TRAP_ESCAPE":
                    # Ground-truth Quagmire (#42) check via live active-effect icon tray:
                    # if Quagmire icon is STILL present, US failed the escape roll (commit 6); if gone, escaped (3)!
                    try:
                        _sync_active_effect_icons(
                            hud_url, engine_url, perceptor, frame, effect_icon_cache, [], shadow=shadow
                        )
                        sh_tr = _req(f"{engine_url}/summary")
                        if "QUAGMIRE_ACTIVE" in {str(e).upper() for e in (sh_tr.get("active_effects") or [])}:
                            d1_fb = 6
                    except Exception:
                        pass
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": d1_fb, "opp_die": d2_fb})["record"]
                print(f"[vs_ai] Die modal not shown after {waits} waits -> auto-committed fallback die ({rec['action_name']})", flush=True)
                waits = 0
                continue
            if waits >= 1 and (_has_glowing_right_circle(frame) or has_modal_confirm_circle(frame)):
                mx, my = find_modal_confirm_xy(frame)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll/Dismiss Die Circle"})
                waits += 1
                time.sleep(1.4)
                continue
            waits += 1
            time.sleep(0.75)
            continue

        # 5. US Turn -> continuously align live 84-country board + China Card before EVERY US Action Round decision,
        # AND immediately after any guessed USSR interactive-event fallback (e.g. Suez Crisis / Muslim Revolution /
        # Warsaw Pact / South African Unrest) so shadow board stays exact before the very next US decision!
        ar_board_key = (int(shadow["turn"]), int(shadow["ar"]))
        is_pre_ar_sync = (
            shadow.get("phase") == "ACTION_ROUND"
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id", 0)) == 0
            and (
                any(k in top_flat for k in ("playyouraction", "playyouract", "actionround"))
                or (hud.get("active_side") == "US" and (hud.get("ar") or 0) >= 1)
            )
            and not has_center_card_preview(frame)
            and last_board_sync_key != ar_board_key
        )
        is_post_ussr_sync = (
            needs_post_ussr_board_sync
            and shadow.get("decision_type") in ("SELECT_CARD", "SELECT_OP_MODE", "SELECT_PLAY_MODE", "POINT_NODE", "CHOOSE_BRANCH")
            and not has_center_card_preview(frame)
            and not has_modal_confirm_circle(frame)
            and not _has_colored_continue_btn(frame)
        )
        if is_pre_ar_sync or is_post_ussr_sync:
            sync_label = f"Pre-AR{ar_board_key[1]}" if is_pre_ar_sync else f"Post-USSR-Event T{ar_board_key[0]} AR{ar_board_key[1]}"
            ok_b, f_sync, last_effect_sigs = _align_live_board_in_place(
                hud_url,
                engine_url,
                perceptor,
                countries,
                shadow,
                effect_icon_cache,
                last_effect_sigs,
                label=sync_label,
                gamelog_exact_turn=gamelog_exact_turn,
                gamelog_exact_countries=gamelog_exact_countries,
                protect_exact=not is_post_ussr_sync,
            )
            if ok_b:
                if is_pre_ar_sync:
                    last_board_sync_key = ar_board_key
                needs_post_ussr_board_sync = False
                if f_sync is not None:
                    frame = f_sync

        # After #77 "Ask Not What Your Country Can Do For You..." draws random replacement cards on Steam,
        # immediately sync US's REAL newly-drawn hand before the very next AlphaStruggle decision!
        if (
            needs_us_hand_resync
            and shadow.get("decision_type") == "SELECT_CARD"
            and int(shadow.get("resolving_card_id", 0)) == 0
            and not has_center_card_preview(frame)
            and not has_modal_confirm_circle(frame)
            and not _has_colored_continue_btn(frame)
        ):
            raw_an = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
            clean_an = _dedup_cards(raw_an)
            live_an_ids = [int(c["card_id"]) for c in clean_an if int(c["card_id"]) != 6]
            expected_an = len([c for c in (shadow.get("us_hand") or []) if int(c["id"]) != 6])
            if live_an_ids and len(live_an_ids) >= max(1, expected_an - 1):
                _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": live_an_ids})
                print(
                    f"[vs_ai] Post-Ask-Not US hand resynced ({len(live_an_ids)} cards): {[c['name'] for c in clean_an if int(c['card_id']) != 6]}",
                    flush=True,
                )
                shadow = _req(f"{engine_url}/summary")
                needs_us_hand_resync = False

        # Grain Sales to Soviets (#67): sync Steam's REAL randomly drawn USSR hand card into shadow's
        # `pending_op_card` BEFORE querying AlphaStruggle so the model evaluates the REAL stolen card and
        # decides itself whether to play it (Event / Ops / Space) or Return It (`CONFIRM_DONE`)!
        if (
            int(shadow.get("resolving_card_id", 0)) == 67
            and shadow.get("decision_type") == "SELECT_PLAY_MODE"
            and last_grain_sales_sync_key != ar_board_key
        ):
            us_hand_set_gs = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
            cur_pcid_gs = int(shadow.get("pending_op_card_id") or 0)
            steam_stolen_cid = _read_grain_sales_stolen_card(
                perceptor,
                frame,
                us_hand_ids=us_hand_set_gs,
                pending_op_card_id=cur_pcid_gs,
                top_txt=top_txt,
            )
            if steam_stolen_cid is not None:
                gs_res = _req(f"{engine_url}/sync_grain_sales_card", {"card_id": steam_stolen_cid})
                if gs_res.get("ok"):
                    last_grain_sales_sync_key = ar_board_key
                    shadow = _req(f"{engine_url}/summary")
                    print(
                        f"[vs_ai] Synced Grain Sales (#67) real stolen USSR card -> #{steam_stolen_cid} ({gs_res.get('card_name', '')}) for AlphaStruggle decision!",
                        flush=True,
                    )
            elif waits < 3:
                if waits == 2 and not has_center_card_preview(frame):
                    fx_gs, fy_gs = find_floating_event_card_xy(frame)
                    print(f"[vs_ai] Grain Sales (#67) stolen card not readable yet -> clicking floating card ({fx_gs:.3f},{fy_gs:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": fx_gs, "ny": fy_gs, "label": "Reveal Grain Sales Stolen Card"})
                waits += 1
                time.sleep(0.45)
                continue

        # Our Man in Tehran (#108): sync Steam's real revealed top-5 Draw Deck row ([0.29, 0.54, 0.71, 0.69])
        # into shadow PEEKED_TEMP BEFORE querying AlphaStruggle so the model evaluates the REAL 5 cards!
        # Wait for Playdek's 5-card reveal animation to finish (len >= 5 or prompt visible + waits >= 2)
        # so a 1-card transient background artifact (Match 9 T6 AR5 'Africa Scoring') NEVER locks out the real 5 cards!
        if (
            int(shadow.get("resolving_card_id", 0)) == 108
            and shadow.get("decision_type") == "SELECT_CARD"
            and last_tehran_sync_key != ar_board_key
        ):
            tehran_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.29, 0.54, 0.71, 0.69])])
            tehran_ids = [int(c["card_id"]) for c in tehran_cards if int(c["card_id"]) not in (6, 108)]
            is_tehran_prompt = any(k in top_flat for k in ("discardcards", "maydiscard", "fromthedeck"))
            if (len(tehran_ids) < 5 or not is_tehran_prompt) and waits < 4:
                waits += 1
                time.sleep(0.45)
                continue
            if tehran_ids:
                t_res = _req(f"{engine_url}/sync_peeked_cards", {"card_ids": tehran_ids})
                if t_res.get("ok"):
                    last_tehran_sync_key = ar_board_key
                    waits = 0
                    print(
                        f"[vs_ai] Synced Our Man in Tehran (#108) revealed deck ({len(tehran_ids)} cards): {[c['name'] for c in tehran_cards if c['card_id'] not in (6, 108)]}",
                        flush=True,
                    )

        # Phase-mismatch guard: if Steam is clearly on 'Select a Card to Headline' (HEADLINE phase)
        # while shadow is still stuck in ACTION_ROUND (e.g. after an End-of-Turn phantom import),
        # NEVER try to play The China Card (#6) or click AR PlayMode buttons during Headline — re-sync live Headline!
        if shadow.get("phase") == "ACTION_ROUND" and (
            "selectacardtoheadline" in top_flat
            or (bool(hud.get("is_headline")) and "headline" in top_flat and "waiting" not in top_flat)
        ):
            print(
                f"[vs_ai] Steam is on HEADLINE ('{top_txt}') while shadow is still in T{shadow['turn']} AR{shadow['ar']} ACTION_ROUND -> re-syncing live HEADLINE!",
                flush=True,
            )
            try:
                import_live_steam_state(hud_url, engine_url, override_phase="HEADLINE", override_player="US", override_ar=0)
            except Exception as exc:
                print(f"[vs_ai] Headline phase re-sync failed ({exc})", flush=True)
            waits = 0
            time.sleep(0.45)
            continue

        # Query 1573 Elo proposal and act!
        prop = _req(f"{engine_url}/propose_action")["proposal"]
        if prop is None or prop["side"] != "US":
            time.sleep(0.4)
            continue

        turn = int(prop["turn"])
        intent = prop["ui_intent"]
        rcid = int(prop.get("resolving_card_id", 0))

        # Check right-side Headline / Scoring modal dismiss if already open
        right_items: list[tuple[str, float, list[float]]] = []
        is_clean_card_prompt = intent == "select_card" and rcid == 0 and any(
            k in top_flat for k in ("playyouraction", "selectacard", "headline")
        )
        if intent in ("play_mode", "op_mode", "branch", "defcon", "region") or (
            not is_clean_card_prompt and (_has_glowing_right_circle(frame) or _has_right_action_menu(frame))
        ):
            right_items = ocr_roi(perceptor, frame, [0.65, 0.22, 0.99, 0.72])
            right_joined = " ".join(t.lower() for t, _, _ in right_items)
            hl_btn = next(((t, cxy) for t, _, cxy in right_items if t.strip().lower().startswith("headline")), None)
            if hl_btn is not None:
                print(f"[vs_ai] Clicking Headline confirm '{hl_btn[0]}' at {hl_btn[1]}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": hl_btn[1][0], "ny": hl_btn[1][1], "label": hl_btn[0]})
                waits = 0
                time.sleep(2.4)
                continue
            if "total points" in right_joined or "totalpoints" in right_joined.replace(" ", ""):
                if has_center_card_preview(frame):
                    print("[vs_ai] Clearing center card preview covering US Scoring modal -> clicking center (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Uncover US Scoring"})
                    time.sleep(0.45)
                mx, my = find_modal_confirm_xy(frame)
                print(f"[vs_ai] Dismissing US Scoring modal -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss US Scoring"})
                waits = 0
                time.sleep(0.8)
                continue

        # Auto-sync US hand at start of any new turn
        if int(shadow.get("synced_turns", {}).get("US", 0)) < turn:
            # If a zoomed card preview is open (e.g. clicking a Headline card right before Playdek finished
            # entering Headline popped it out of the hand tray into center preview!), close it first so
            # the card returns to the hand tray before scanning!
            if has_center_card_preview(frame) and rcid != 108:
                print("[vs_ai] Closing zoomed card preview before scanning US hand -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview Before Hand Scan"})
                time.sleep(0.30)
                f_unzoom = _capture_raw(hud_url)
                if f_unzoom is not None:
                    frame = f_unzoom
            # Our Man in Tehran (#108) displays the top-5 revealed Draw Deck cards in a floating row
            # ABOVE the hand tray ([0.29, 0.54, 0.71, 0.69]), excluding map labels & the floating #108 card!
            card_scan_roi = [0.29, 0.54, 0.71, 0.69] if rcid == 108 else [0.06, 0.77, 0.94, 0.95]
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, card_scan_roi)]
            clean_cards = _dedup_cards(raw_cards)
            dealt_ids = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]
            expected_deal = 8 if turn <= 3 else 9
            if 6 <= len(dealt_ids) < expected_deal:
                # Playdek slides dealt cards in one-by-one (~1.2s for 8-9 cards). Never sync a mid-deal
                # 6-card snapshot whose x-coordinates will shift left when cards #7-#8 arrive!
                time.sleep(0.45)
                f_settle = _capture_raw(hud_url)
                if f_settle is not None:
                    frame = f_settle
                    raw_cards2 = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
                    clean_cards2 = _dedup_cards(raw_cards2)
                    dealt_ids2 = [int(c["card_id"]) for c in clean_cards2 if int(c["card_id"]) != 6]
                    if sorted(dealt_ids2) != sorted(dealt_ids):
                        print(
                            f"[vs_ai] T{turn} Headline deal still sliding in ({len(dealt_ids)} -> {len(dealt_ids2)}/{expected_deal} cards) -> waiting to settle",
                            flush=True,
                        )
                        time.sleep(0.35)
                        continue
                    clean_cards = clean_cards2
                    dealt_ids = dealt_ids2
            if len(dealt_ids) >= 6:
                _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": dealt_ids})
                print(f"[vs_ai] Auto-synced T{turn} US hand ({len(dealt_ids)} cards): {[c['name'] for c in clean_cards if c['card_id'] != 6]}", flush=True)
                if turn >= 2:
                    # Align board once the Turn 2+ deal animation settles so end-of-turn USSR events
                    # (e.g. T5 AR7 De-Stalinization) are synced BEFORE Headline selection and Headline Scoring!
                    ok_hl_b, f_hl_b, last_effect_sigs = _align_live_board_in_place(
                        hud_url,
                        engine_url,
                        perceptor,
                        countries,
                        shadow,
                        effect_icon_cache,
                        last_effect_sigs,
                        label=f"Pre-T{turn} Headline",
                        protect_exact=False,
                    )
                    if ok_hl_b:
                        needs_post_ussr_board_sync = False
                        if f_hl_b is not None:
                            frame = f_hl_b
                    else:
                        last_effect_sigs = _sync_active_effect_icons(
                            hud_url, engine_url, perceptor, frame, effect_icon_cache, last_effect_sigs, shadow=shadow
                        )
                else:
                    last_effect_sigs = _sync_active_effect_icons(
                        hud_url, engine_url, perceptor, frame, effect_icon_cache, last_effect_sigs, shadow=shadow
                    )
                prop = _req(f"{engine_url}/propose_action")["proposal"]
                if prop is None:
                    continue
                intent = prop["ui_intent"]
                rcid = int(prop.get("resolving_card_id", 0))

        # If shadow is stuck on a stale SELECT_OP_MODE (e.g. from a prior AR) while Steam is already on a fresh 'Play Your Action Round'
        # without an open right-hand action menu, re-import the live Steam board + active effects instead of pausing!
        has_real_right_btns = any(
            k in " ".join(t.lower() for t, _, _ in right_items) for k in ("influence", "coup", "realign", "space", "resolve")
        )
        if intent == "op_mode" and ("playyouraction" in top_flat or "selectacardtoheadline" in top_flat) and not has_real_right_btns:
            if waits < 1:
                waits += 1
                time.sleep(0.45)
                continue
            print(
                f"[vs_ai] Stale US SELECT_OP_MODE (pcid={prop.get('pending_op_card_id')}) while Steam is on 'Play Your Action Round' -> syncing live board & active effects",
                flush=True,
            )
            try:
                import_live_steam_state(hud_url, engine_url)
                f_eff = _capture_raw(hud_url)
                if f_eff is not None:
                    sh_imp = _req(f"{engine_url}/summary")
                    last_effect_sigs = _sync_active_effect_icons(
                        hud_url, engine_url, perceptor, f_eff, effect_icon_cache, last_effect_sigs, shadow=sh_imp
                    )
            except Exception as exc:
                print(f"[vs_ai] Live board re-import failed ({exc})", flush=True)
            waits = 0
            continue

        # Handle optional US Cuban Missile Crisis (#40) cancel decision explicitly on 'Play Your Action Round'
        # — NEVER phantom-drain PointNode #7 (West Germany) / #12 (Turkey) in shadow without cancelling on Steam!
        if rcid == 40 and "playyouraction" in top_flat:
            if _execute_cmc_cancel_or_pass(hud_url, engine_url, perceptor, frame, countries, prop, effect_icon_cache):
                waits = 0
                time.sleep(0.35)
                continue

        # Drain phantom shadow-only US EVENT sub-steps (rcid != 0, or USSR-event-granted free op_mode like phantom CIA Created)
        # when Steam is clearly sitting on "Play Your Action Round"!
        # NEVER drain normal rcid == 0 play_mode steps (Steam keeps "Play Your Action Round" visible while the right card menu is open!).
        recent_us_sel = any(
            rec.get("side") == "US" and "SelectCard" in str(rec.get("action_name", ""))
            for rec in (shadow.get("history") or [])[-3:]
        )
        is_phantom_event_op = intent == "op_mode" and not recent_us_sel
        if "playyouraction" in top_flat and ((rcid != 0 and rcid != 40) or is_phantom_event_op):
            if waits < 2:
                waits += 1
                time.sleep(0.45)
                continue
            drain_act = _select_phantom_drain_action(engine_url, shadow, prop) or prop
            print(
                f"[vs_ai] Shadow-only phantom drain (Steam='Play Your Action Round'): {drain_act['action_name']} (rcid={rcid}, op_mode={is_phantom_event_op})",
                flush=True,
            )
            _req(f"{engine_url}/commit_action", {"flat_action_id": drain_act["flat_action_id"]})
            if rcid == 23:
                # Phantom Marshall Plan drain means Marshall Plan Event never happened on Steam
                # (e.g. cancelled by USSR UN Intervention) -> clear MARSHALL_PLAN_PLAYED so future NATO* won't falsely activate!
                try:
                    _req(
                        f"{engine_url}/sync_active_effects",
                        {"active_card_ids": [], "clear_missing": False, "clear_flags": ["MARSHALL_PLAN_PLAYED"]},
                    )
                except Exception:
                    pass
            continue

        # Execute US action by intent
        if intent == "country" and prop.get("target_country_id") is not None:
            # NEVER click map countries while Steam explicitly says 'Waiting for Opponent to decide...'
            # (e.g. Online opponent resolving a higher-Ops Headline like ABM Treaty before Playdek hands
            # US its Junta 'Place 2 Influence' prompt — clicking early drops the click on Steam!).
            if ("waitingforopponent" in top_flat or "waitingforplayer" in top_flat) and waits < 90:
                if waits < 3 or waits % 10 == 0:
                    print(
                        f"[vs_ai] Waiting for Steam map prompt before clicking #{prop['target_country_id']} ({top_txt[:45]!r}, waits={waits})...",
                        flush=True,
                    )
                waits += 1
                time.sleep(0.55)
                continue
            # HARD DEFCON-1 SUICIDE GUARD: if Steam is on 'Select Coup Country' and DEFCON is <= 2
            # (live Steam OR shadow), NEVER click a battleground country on US's OWN phasing turn
            # (100% deterministic instant loss), UNLESS:
            #   1. Nuclear Subs (#41, NUCLEAR_SUBS_ACTIVE) is active for US (US coups do not degrade DEFCON!), OR
            #   2. It is USSR's phasing turn (e.g. Match 172308 T9 AR7: USSR played #67 Grain Sales -> US stole
            #      #85 Star Wars* -> US couping a battleground at DEFCON=2 makes phasing player USSR lose immediately!).
            _us_has_nuclear_subs = "NUCLEAR_SUBS_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}
            _is_ussr_phasing_turn = (
                str(shadow.get("phasing_player") or "").upper() == "USSR"
                or (
                    str(shadow.get("phase") or "").upper() == "ACTION_ROUND"
                    and str(hud.get("active_side") or "").upper() == "USSR"
                )
            )
            if (
                "selectcoup" in top_flat
                and not _us_has_nuclear_subs
                and _is_ussr_phasing_turn
                and COUNTRIES_BY_ID.get(int(prop["target_country_id"]), {}).get("battleground")
                and int(shadow.get("defcon", 5)) <= 2
            ):
                print(
                    f"[vs_ai] Allowing opponent-AR DEFCON-1 battleground coup checkmate #{prop['target_country_id']} "
                    f"during USSR phasing turn (DEFCON={shadow.get('defcon')})!",
                    flush=True,
                )
            if (
                "selectcoup" in top_flat
                and not _us_has_nuclear_subs
                and not _is_ussr_phasing_turn
                and COUNTRIES_BY_ID.get(int(prop["target_country_id"]), {}).get("battleground")
            ):
                live_d_bg = detect_defcon_from_top_bar(frame)
                eff_d_bg = int(live_d_bg) if live_d_bg is not None else int(shadow.get("defcon", 5))
                if live_d_bg is not None and int(live_d_bg) <= 2 and int(shadow.get("defcon", 5)) > 2:
                    print(
                        f"[vs_ai] Pre-Coup-Target DEFCON-1 guard blocked battleground #{prop['target_country_id']} "
                        f"(shadow DEFCON={shadow.get('defcon')} vs Steam={live_d_bg}) -> syncing DEFCON & re-querying!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_scalars", {"defcon": int(live_d_bg)})
                    waits = 0
                    continue
                if eff_d_bg <= 2:
                    # Match-20 T4 AR1 regression: shadow already has DEFCON=2 (e.g. entered Coup Attempt under
                    # stale DEFCON=3 before Top-HUD synced 3->2). Back out via Playdek's left-edge Undo arrow so
                    # AlphaStruggle chooses Place Influence / Realign / Event at real DEFCON=2; if Undo does not
                    # exit Select Coup (mandatory coup event), redirect to model's top legal non-BG target!
                    if rcid == 0:
                        print(
                            f"[vs_ai] Pre-Coup-Target DEFCON-1 guard blocked suicide battleground #{prop['target_country_id']} "
                            f"at DEFCON={eff_d_bg} -> clicking Undo arrow (0.032, 0.420) & re-importing live state!",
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
                            try:
                                import_live_steam_state(hud_url, engine_url)
                            except Exception as exc:
                                print(f"[vs_ai] Post-Undo live re-import failed ({exc})", flush=True)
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
                            f"[vs_ai] Pre-Coup-Target DEFCON-1 guard redirected suicide BG #{prop['target_country_id']} "
                            f"-> model legal non-BG #{safe_act['target_country_id']} ({safe_act['action_name']})",
                            flush=True,
                        )
                        prop = {
                            **prop,
                            "flat_action_id": safe_act["flat_action_id"],
                            "action_name": safe_act["action_name"],
                            "target_country_id": safe_act["target_country_id"],
                        }
                    else:
                        print(
                            f"[vs_ai] Pre-Coup-Target DEFCON-1 guard: zero safe non-BG targets at DEFCON={eff_d_bg} -> Undo (0.032, 0.420)",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Undo Zero-Safe DEFCON-2 Coup"})
                        time.sleep(0.75)
                        waits = 0
                        continue
            # If Steam ALREADY moved past Headline (AR >= 1) while shadow is catching up on a pre-resolved Headline event
            # (e.g. Marshall Plan* resolved via _resolve_unexpected_map_prompt), commit in shadow only without clicking Steam!
            if prop.get("phase") == "HEADLINE" and ((hud.get("ar") or 0) >= 1 or "playyouraction" in top_flat):
                print(f"[vs_ai] Shadow-only Headline catch-up (Steam already AR{hud.get('ar')}): {prop['action_name']}", flush=True)
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                waits = 0
                continue
            if any(k in top_txt for k in ("commit", "waiting", "play your action")) or "playyouraction" in top_flat:
                if "playyouraction" in top_flat and waits >= 4:
                    print(
                        f"[vs_ai] Shadow-only phantom country drain (Steam='Play Your Action Round'): {prop['action_name']}",
                        flush=True,
                    )
                    _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                    continue
                waits += 1
                time.sleep(0.5)
                continue
            # Wait until Playdek explicitly enters "Place ... Influence" (and dismisses any card preview)
            # BEFORE firing click #1 (prevents menu-closing / card-deal animations from swallowing click #1
            # WITHOUT ever risking a mid-animation double-click on far-away countries like Canada!).
            if (
                (prop.get("phase") == "SETUP" and not is_map_influence_prompt(top_txt) and waits < 10)
                or (
                    not _is_coup_realign_war_prompt(top_flat)
                    and not is_map_influence_prompt(top_txt)
                    and (
                        any(k in top_flat for k in ("selectuse", "foroperations", "useforevent"))
                        or has_center_card_preview(frame)
                        or (waits < 3)
                    )
                    and waits < 4
                )
            ):
                if has_center_card_preview(frame):
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Preview Before Influence Click"})
                waits += 1
                time.sleep(0.35)
                continue
            burst = 0
            cam_dx, cam_dy = detect_camera_offset(frame)
            if abs(cam_dy) >= 0.075:
                # Re-center severely drifted Playdek auto-camera (e.g. shifted south hiding East Germany/Poland!) before clicking;
                # moderate offsets (|dy| < 0.075) are already compensated cleanly by `nx_adj = nx + cam_dx, ny_adj = ny + cam_dy`.
                init_cam_dy = cam_dy
                restored_ok = _restore_map_pan(hud_url, "down" if cam_dy > 0 else "up")
                f_rec = _capture_raw(hud_url)
                if f_rec is not None:
                    frame = f_rec
                    cam_dx, cam_dy = detect_camera_offset(frame)
                if not restored_ok and abs(cam_dy - init_cam_dy) < 0.015 and cam_dy > 0.125:
                    # Dragging the map did not budge a large positive feature (>+0.125) at all -> it's a static overlay/banner
                    # artifact (NOT a real panned camera; real 16:9 Nordics pan reaches +0.107); reset cam_dy=0.0!
                    print(
                        f"[vs_ai] Static camera-dy overlay artifact (dy stayed {cam_dy:+.4f} vs {init_cam_dy:+.4f}) -> resetting cam_dy=0.0",
                        flush=True,
                    )
                    cam_dy = 0.0
            last_pan_dir: str | None = None
            last_clicked_cid: str | None = None
            prev_rem = int(shadow.get("remaining_steps", 0))
            burst_stage = int(shadow.get("event_stage") or 0)
            burst_phase = str(shadow.get("phase") or "")
            burst_ar = int(shadow.get("ar", 0))
            m_setup_rem = re.search(r"place\s*(\d+)", top_txt.lower()) if prop.get("phase") == "SETUP" else None
            setup_rem_before = int(m_setup_rem.group(1)) if m_setup_rem else None
            while (
                prop is not None
                and prop["side"] == "US"
                and prop["ui_intent"] == "country"
                and prop.get("target_country_id") is not None
                and steps < max_steps
            ):
                cid = str(int(prop["target_country_id"]))
                burst_rcid = int(prop.get("resolving_card_id") or 0)
                if last_clicked_cid == cid:
                    # Avoid Unity/macOS coalescing rapid consecutive clicks on the SAME country into a single click!
                    time.sleep(0.22)
                elif burst > 0 and burst_rcid != 0:
                    # Match 25 T9 AR3 event-burst regression (mirror of 0f96e81): give Playdek ~0.32s between
                    # multi-country event clicks so chip animations never drop click #2!
                    time.sleep(0.32)
                nx, ny = countries[cid]
                if burst > 0 and not (0.112 <= ny + cam_dy <= 0.758):
                    # Let Playdek's preceding influence chip-flight animation finish before panning the map!
                    time.sleep(0.55)
                cam_dy, p_dir = _pan_map_for_country(hud_url, ny, cam_dy)
                if p_dir is not None:
                    last_pan_dir = p_dir
                nx_adj = max(0.02, min(0.98, nx + cam_dx))
                ny_adj = max(0.09, min(0.768, ny + cam_dy))
                # Pre-click legality guard for panned off-screen edge countries (e.g. Argentina #82, Uruguay #83,
                # Nordics) during 1-Op remaining Place Influence (Match 27 T5 AR1 regression): centered board sync
                # cannot see clipped edge tiles, so if USSR actually controls the panned country (costs 2 Ops > 1 left),
                # sync its real live influence into shadow & let AlphaStruggle choose a legal 1-Op country!
                # Match 28 T4 AR7 guard: ONLY run during Place Influence — NEVER during Realignment or Coup where
                # targeting a USSR-controlled country (e.g. Argentina 0/2) with 1 roll remaining is 100% legal!
                _is_place_inf_edge = (
                    "place" in top_flat
                    and "influence" in top_flat
                    and not any(k in top_flat for k in ("realign", "coup", "war"))
                )
                if _is_place_inf_edge and p_dir is not None and burst_rcid == 0 and prev_rem == 1 and prop.get("phase") == "ACTION_ROUND":
                    f_edge = _capture_raw(hud_url)
                    if f_edge is not None:
                        u_ed, r_ed = read_single_country_tile(perceptor, f_edge, nx_adj, ny_adj, int(cid))
                        stab_ed = int((COUNTRIES_BY_ID.get(int(cid)) or {}).get("stability", 2))
                        if r_ed >= u_ed + stab_ed:
                            print(
                                f"[vs_ai] Panned edge target #{cid} ({prop['target_country_name']}) is USSR-controlled on Steam ({u_ed}/{r_ed}, cost 2 > 1 Op left) -> syncing & re-querying model!",
                                flush=True,
                            )
                            _req(f"{engine_url}/sync_board_countries", {"countries": {cid: [u_ed, r_ed]}})
                            waits = 0
                            break
                # Pre-click legality guard for #66 Puppet Governments (requires US==0 && USSR==0):
                # verify on the live (post-pan) Steam frame that the target country truly has NO influence chip!
                # If Steam already has US or USSR influence there (e.g. off-screen Argentina 0/2), sync that
                # country into shadow and let AlphaStruggle pick a legal empty country instead of clicking illegally!
                if int(prop.get("resolving_card_id", 0)) == 66:
                    f_pg = _capture_raw(hud_url) if p_dir is not None else frame
                    if f_pg is not None:
                        u_pg, r_pg = read_single_country_tile(perceptor, f_pg, nx_adj, ny_adj, int(cid))
                        if u_pg > 0 or r_pg > 0:
                            print(
                                f"[vs_ai] Puppet Governments target #{cid} ({prop['target_country_name']}) is NOT empty on Steam ({u_pg}/{r_pg}) -> syncing & re-querying model!",
                                flush=True,
                            )
                            _req(f"{engine_url}/sync_board_countries", {"countries": {cid: [u_pg, r_pg]}})
                            waits = 0
                            break
                # Pre-click legality guard for US remove-USSR events (#19 Truman Doctrine,
                # #29 East European Unrest, #42 Voice of America): verify on the live Steam
                # frame that the target country truly has USSR influence > 0 before clicking!
                # Prevents clicking a 0/0 country if Setup or prior turns drifted on 1 country.
                if int(prop.get("resolving_card_id", 0)) in (19, 29, 42) and (0.105 <= ny_adj <= 0.755):
                    f_rm = _capture_raw(hud_url) if p_dir is not None else frame
                    if f_rm is not None:
                        u_rm, r_rm = read_single_country_tile(perceptor, f_rm, nx_adj, ny_adj, int(cid))
                        if r_rm <= 0:
                            print(
                                f"[vs_ai] Remove-USSR target #{cid} ({prop['target_country_name']}) has 0 USSR influence on Steam ({u_rm}/{r_rm}) -> syncing & re-querying model!",
                                flush=True,
                            )
                            _req(f"{engine_url}/sync_board_countries", {"countries": {cid: [u_rm, r_rm]}})
                            waits = 0
                            break
                n_clicks = max(1, int(prop.get("click_count", 1)))
                print(
                    f"[vs_ai] [US T{turn} AR{prop['ar']}] {prop['action_name']} (x{n_clicks}, dx={cam_dx:+.3f}, dy={cam_dy:+.3f}) -> ({nx_adj:.3f},{ny_adj:.3f}) | US win {prop['us_win_prob']*100:.1f}%",
                    flush=True,
                )
                for _ in range(n_clicks):
                    _req(f"{hud_url}/api/click_norm", {"nx": nx_adj, "ny": ny_adj, "label": prop["target_country_name"]})
                    if n_clicks > 1:
                        time.sleep(0.22)
                # During SETUP only, verify Playdek accepted click #1 (waiting 0.48s so the chip-flight animation
                # finishes!). NEVER re-click during ACTION_ROUND: Playdek's chip flight to far-corner countries like
                # Canada (0.202, 0.184) and Containment 'Place N (+1)' displays cause false retries -> double clicks!
                if prop.get("phase") == "SETUP" and burst == 0 and setup_rem_before is not None:
                    time.sleep(0.48)
                    f_s_chk = _capture_raw(hud_url)
                    if f_s_chk is not None:
                        top_s_chk = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_s_chk, [0.22, 0.06, 0.78, 0.14]))
                        m_after = re.search(r"place\s*(\d+)", top_s_chk)
                        if m_after is not None and int(m_after.group(1)) == setup_rem_before:
                            waits += 1
                            print(
                                f"[vs_ai] Setup click on {prop['target_country_name']} not yet registered by Playdek (still rem={setup_rem_before}, try={waits}) -> waiting & retrying without committing",
                                flush=True,
                            )
                            if has_center_card_preview(f_s_chk):
                                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Preview Blocking Influence Click"})
                            if waits >= 8:
                                raise _WindowUnfocusedError(
                                    f"Setup click on {prop['target_country_name']} not accepted after {waits} tries (system dialog or unfocused window?)"
                                )
                            time.sleep(0.35)
                            break
                last_clicked_cid = cid
                gamelog_exact_countries.pop(int(cid), None)
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                burst += 1
                waits = 0
                sh_now = _req(f"{engine_url}/summary")
                cur_rem = int(sh_now.get("remaining_steps", 0))
                # Break out of burst whenever the resolving card, event stage, phase, or AR changes
                # (e.g. Match 32 T2 AR2 #22 Independent Reds -> #106 NORAD, Headline event 1 -> event 2,
                # or multi-stage events requiring an intermediate 'Commit Your Decision' click on Steam)!
                if (
                    sh_now.get("waiting_for_die")
                    or sh_now.get("is_terminal")
                    or sh_now["decision_player"] != "US"
                    or int(sh_now.get("resolving_card_id") or 0) != burst_rcid
                    or int(sh_now.get("event_stage") or 0) != burst_stage
                    or str(sh_now.get("phase") or "") != burst_phase
                    or int(sh_now.get("ar", 0)) != burst_ar
                ):
                    break
                # Pause cleanly between Setup sub-phases (7 Western Europe -> +2 US handicap transition)
                if sh_now.get("phase") == "SETUP" and cur_rem > prev_rem:
                    time.sleep(0.55)
                    break
                prev_rem = cur_rem
                prop = _req(f"{engine_url}/propose_action")["proposal"]
                time.sleep(0.18 if sh_now.get("phase") == "SETUP" else (0.10 if int(prop.get("resolving_card_id", 0) if prop else 0) else 0.06))
            if last_pan_dir is not None:
                w_pan = sh_now.get("waiting_for_die")
                is_die_preview_lock = bool(
                    w_pan and str(w_pan.get("roll_type", "")).upper() in ("COUP", "REALIGNMENT", "WAR_EVENT")
                )
                if is_die_preview_lock:
                    # Clicking an edge country (e.g. Uruguay/Argentina) for Coup/Realignment/War immediately
                    # opens Playdek's Die Preview modal, which locks map panning — defer restoring camera
                    # until AFTER the die roll completes and Banner Continue clears! (Do NOT defer for
                    # TURN_CLEANUP at the end of AR7 PlaceInfluence / Puppet Governments!)
                    print(
                        f"[vs_ai] Deferring map camera restore until after die roll & Banner Continue (pan_dir={last_pan_dir})",
                        flush=True,
                    )
                    pending_camera_restore = last_pan_dir
                else:
                    time.sleep(0.20)
                    if not _restore_map_pan(hud_url, last_pan_dir):
                        pending_camera_restore = last_pan_dir
            if burst > 0:
                time.sleep(0.32)
            continue

        if intent == "select_card" and prop.get("target_card_id") is not None:
            # Self-recovery when shadow expects normal AR SELECT_CARD (rcid==0) but Steam is prompting an event sub-step!
            if rcid == 0 and is_map_influence_prompt(top_txt):
                # Never accidentally remove 2 US influence from West Germany / Turkey if Steam entered an optional
                # Cuban Missile Crisis cancel prompt (which has a right-bottom 'Cancel' button)!
                cmc_bot_items = ocr_roi(perceptor, frame, [0.76, 0.65, 0.99, 0.79])
                cmc_cancel = next(
                    (
                        (t, cxy)
                        for t, _, cxy in cmc_bot_items
                        if float(cxy[0]) >= 0.84 and re.sub(r"[^a-z]", "", t.lower()) in ("cancel", "back", "decline")
                    ),
                    None,
                )
                if cmc_cancel is not None or any(k in top_flat for k in ("cuban", "missile", "cancelcuban", "westgermanyorturkey")):
                    print(f"[vs_ai] Accidental interactive CMC/cancelable map prompt ('{top_txt}') -> backing out cleanly!", flush=True)
                    if cmc_cancel is not None:
                        _req(f"{hud_url}/api/click_norm", {"nx": cmc_cancel[1][0], "ny": cmc_cancel[1][1], "label": f"Cancel {cmc_cancel[0]}"})
                    else:
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.032, "ny": 0.420, "label": "Back Out Of CMC Prompt"})
                    waits = 0
                    time.sleep(0.55)
                    continue
                waits += 1
                print(
                    f"[vs_ai] Refusing blind map-prompt fallback during SELECT_CARD ('{top_txt[:50]}', waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly clicking map countries.", flush=True)
                    break
                time.sleep(0.6)
                continue
            if rcid == 0 and "discard" in top_txt:
                waits += 1
                print(
                    f"[vs_ai] Refusing blind discard fallback during SELECT_CARD ('{top_txt[:50]}', waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly discarding a card.", flush=True)
                    break
                time.sleep(0.6)
                continue
            is_trap_modal = False
            # QUAGMIRE_ACTIVE only triggers the Break-Trap modal on US's own Action Round card play (rcid == 0,
            # ACTION_ROUND) — NEVER during an in-event card discard like #10 Blockade, #77 Ask Not, or #108 Tehran!
            if (
                rcid == 0
                and prop.get("phase") == "ACTION_ROUND"
                and "QUAGMIRE_ACTIVE" in (shadow.get("active_effects") or [])
            ) or not any(
                k in top_txt for k in ("play", "action", "headline", "select", "discard", "card", "choose", "return", "reveal")
            ):
                trap_hdr = re.sub(
                    r"[^a-z]",
                    "",
                    " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.16, 0.16, 0.84, 0.34])),
                )
                # Playdek UI quirk: US's interactive Quagmire modal literally renders "BEAR TRAP" in the title bar
                # above "Drag card to target field to attempt to break trap. Scoring cards ignore trap." (with the
                # QUAGMIRE* card at left!). NEVER exclude `"beartrap"` when `"dragcardtotarget"` / `"breaktrap"` /
                # `"scoringcardsignore"` is present — USSR's Bear Trap result modal NEVER shows drag instructions!
                if any(
                    k in trap_hdr
                    for k in ("breaktrap", "dragcardtotarget", "scoringcardsignore", "quagmire")
                ):
                    is_trap_modal = True
                    if "QUAGMIRE_ACTIVE" not in (shadow.get("active_effects") or []):
                        _req(f"{engine_url}/sync_active_effects", {"active_card_ids": [42], "clear_missing": False})
                        print("[vs_ai] Quagmire trap modal detected -> synced QUAGMIRE_ACTIVE so AlphaStruggle picks discard!", flush=True)
                        prop = _req(f"{engine_url}/propose_action")["proposal"]
                        if prop is None or prop.get("target_card_id") is None:
                            continue
                elif "selectaregion" in trap_hdr or "chernobyl" in trap_hdr:
                    # USSR played Chernobyl* (#94) while shadow was offset on US SELECT_CARD -> align shadow cleanly to US CHOOSE_REGION!
                    print("[vs_ai] Chernobyl* region modal detected while shadow on US SELECT_CARD -> aligning shadow to USSR #94 EVENT_FIRST -> US CHOOSE_REGION!", flush=True)
                    _req(
                        f"{engine_url}/import_board_state",
                        {
                            "turn": int(hud["turn"]) if hud.get("turn") else int(shadow["turn"]),
                            "ar": int(hud["ar"]) if hud.get("ar") is not None else int(shadow["ar"]),
                            "phase": "ACTION_ROUND",
                            "decision_player": "USSR",
                            "vp": int(hud["vp"]) if hud.get("vp") is not None else int(shadow["vp"]),
                            "defcon": int(hud["defcon"]) if hud.get("defcon") is not None else int(shadow["defcon"]),
                            "preserve_existing": True,
                            "us_hand": [int(c["id"]) for c in (shadow.get("us_hand") or [])],
                        },
                    )
                    sh_u = _req(f"{engine_url}/summary")
                    _align_shadow_to_us_event(hud_url, engine_url, perceptor, frame, countries, hud, sh_u, ev_cid_hint=94)
                    waits = 0
                    continue
                elif (
                    "QUAGMIRE_ACTIVE" in (shadow.get("active_effects") or [])
                    and any(k in top_flat for k in ("playyouraction", "playyouract", "selectacardtoheadline"))
                    and waits >= 2
                ):
                    print(
                        f"[vs_ai] Steam is on normal '{top_txt}' with NO Quagmire modal -> clearing stale QUAGMIRE_ACTIVE in shadow!",
                        flush=True,
                    )
                    _req(
                        f"{engine_url}/sync_active_effects",
                        {"active_card_ids": [], "clear_missing": False, "clear_flags": ["QUAGMIRE_ACTIVE"]},
                    )
                    waits = 0
                    continue
                else:
                    waits += 1
                    if waits >= 2 and has_center_card_preview(frame):
                        print("[vs_ai] Dismissing zoomed card preview while waiting for US card prompt -> (0.500, 0.450)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Preview On Card Prompt Wait"})
                        time.sleep(0.55)
                        continue
                    if waits >= 2 and (_has_glowing_right_circle(frame) or has_modal_confirm_circle(frame)):
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Idle Auto-Continue"})
                        time.sleep(0.8)
                        continue
                    time.sleep(0.55)
                    # Match 9 T9 AR7 regression: during US's own AR when US triggered a USSR event (e.g. #95
                    # Latin American Debt Crisis), top bar shows 'AR7: US — Waiting for Opponent to decide...'
                    # (active_side == 'US', no 'ussr' in top_flat!). Wait generously (120 ticks ~70s) instead of
                    # timing out after 16 ticks (~9s) right before USSR finishes its event!
                    _is_opp_wait = (
                        "ussr" in top_flat
                        or hud.get("active_side") == "USSR"
                        or any(k in top_flat for k in ("waitingfor", "opponent", "todecide", "decide"))
                    )
                    if _is_opp_wait and waits % 20 == 0:
                        full_lines_cp = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
                        scr_cp = classify_playdek_screen(full_lines_cp)
                        if scr_cp in ("game_over", "offline_game_list", "online_menu"):
                            print(
                                f"[vs_ai] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                                f"VP={hud.get('vp', shadow['vp'])} | DEFCON={hud.get('defcon', shadow['defcon'])} | screen={scr_cp}",
                                flush=True,
                            )
                            game_completed = True
                            break
                    _wait_limit = 240 if _is_opp_wait else 24
                    if waits >= _wait_limit:
                        print(f"[vs_ai] Timed out waiting for US card prompt (top='{top_txt}'). Stopping.", flush=True)
                        break
                    continue
            # If a zoomed card preview is open (e.g. clicking a Headline card right before Playdek finished
            # entering Headline popped it out of the hand tray into center preview!), close it first so
            # the card returns to the hand tray before scanning!
            if has_center_card_preview(frame) and not is_trap_modal and rcid != 108:
                print("[vs_ai] Closing zoomed card preview before scanning US hand -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview Before Hand Scan"})
                time.sleep(0.45)
                f_unzoom = _capture_raw(hud_url)
                if f_unzoom is not None:
                    frame = f_unzoom
            # Close ANY open bottom Game Log popup BEFORE scanning US hand cards so a lingering USSR Game Log
            # popup covering a hand slot can NEVER be OCR'd as a fake US card and trigger a bogus hand resync!
            if not is_trap_modal:
                f_gl_closed = _ensure_gamelog_popups_closed(hud_url, frame, reason="before_hand_scan")
                if f_gl_closed is not None:
                    frame = f_gl_closed
            # Our Man in Tehran (#108) displays the top-5 revealed Draw Deck cards in a floating row
            # ABOVE the hand tray ([0.29, 0.54, 0.71, 0.69]), excluding map labels & the floating #108 card!
            card_scan_roi = [0.29, 0.54, 0.71, 0.69] if rcid == 108 else [0.06, 0.77, 0.94, 0.95]
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, card_scan_roi)]
            clean_cards = _dedup_cards(raw_cards)
            visible_ids = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]
            # Match-22 mirror (afff63d): if ANY real Scoring card is physically present in US's Steam tray
            # during ACTION_ROUND but missing from shadow['us_hand'] (e.g. after a phantom discard), IMMEDIATELY
            # re-sync US's live hand into shadow & re-query policy so US NEVER holds a Scoring card at EOT!
            if rcid == 0 and shadow.get("phase") == "ACTION_ROUND" and visible_ids:
                live_scoring_us = {c for c in visible_ids if c in SCORING_CARD_IDS}
                shadow_us_ids = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                missing_scoring_us = live_scoring_us - shadow_us_ids
                if missing_scoring_us and waits < 3:
                    print(
                        f"[vs_ai] Live US tray holds Scoring card(s) {sorted(missing_scoring_us)} missing from shadow "
                        f"-> re-syncing US hand ({len(visible_ids)} cards) before T{shadow['turn']} AR{shadow['ar']}!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": visible_ids})
                    waits += 1
                    continue
            # During Turn-start HEADLINE, wait for the card-dealing animation to finish (>= 6 cards visible)
            # before syncing or picking a Headline card — NEVER overwrite Turn hand with 1 leftover held card!
            if prop.get("phase") == "HEADLINE" and rcid == 0 and int(shadow.get("synced_turns", {}).get("US", 0)) < turn and len(visible_ids) < 6:
                if ("playyouraction" in top_flat or (not hud.get("is_headline") and (hud.get("ar") or 0) >= 1)) and waits >= 2:
                    print(
                        f"[vs_ai] Shadow advanced early to T{turn} HEADLINE while Steam is still on ACTION_ROUND ('{top_txt}', {len(visible_ids)} cards) -> re-aligning shadow to live AR!",
                        flush=True,
                    )
                    try:
                        import_live_steam_state(
                            hud_url,
                            engine_url,
                            override_phase="ACTION_ROUND",
                            override_player="US",
                            allow_turn_regression=True,
                        )
                    except Exception as exc:
                        print(f"[vs_ai] Early-Headline re-align failed ({exc})", flush=True)
                    waits = 0
                    continue
                waits += 1
                if waits == 1 or waits % 4 == 0:
                    print(f"[vs_ai] Waiting for T{turn} Headline deal animation (only {len(visible_ids)} cards visible so far)...", flush=True)
                time.sleep(0.65)
                if waits >= 18:
                    print(f"[vs_ai] Timed out waiting for T{turn} Headline cards. Stopping.", flush=True)
                    break
                continue
            target_cid = int(prop["target_card_id"])
            hit = next((c for c in clean_cards if int(c["card_id"]) == target_cid), None)
            if hit is None:
                # Auto-resync US hand on card mismatch ONLY when we aren't dropping cards due to temporary OCR occlusion!
                # Check live top-left US hand count badge [0.080..0.112, 0.025..0.072] so a tooltip covering 3 cards never shrinks shadow hand 7->4!
                cur_shadow_hand_len = len(shadow.get("us_hand") or [])
                live_us_cnt: int | None = None
                try:
                    us_cnt_boxes = ocr_roi(perceptor, frame, [0.080, 0.025, 0.112, 0.072])
                    for t_c, _, _ in us_cnt_boxes:
                        m_c = re.search(r"(\d)", t_c)
                        if m_c:
                            live_us_cnt = int(m_c.group(1))
                            break
                except Exception:
                    pass
                min_resync_cards = (
                    max(6, live_us_cnt or cur_shadow_hand_len)
                    if prop.get("phase") == "HEADLINE"
                    else max(1, live_us_cnt if live_us_cnt is not None else cur_shadow_hand_len)
                )
                # If Steam has ALREADY advanced to a newer Turn or HEADLINE (e.g. after empty-hand Pass on AR6!)
                # while shadow is still stuck on the old turn's ACTION_ROUND, import live Steam state cleanly!
                live_turn_miss = int(hud.get("turn") or 0)
                steam_advanced_past_shadow = (
                    rcid == 0
                    and prop.get("phase") == "ACTION_ROUND"
                    and len(visible_ids) >= 6
                    and (live_turn_miss > turn or bool(hud.get("is_headline")))
                )
                if steam_advanced_past_shadow:
                    print(
                        f"[vs_ai] US Card #{target_cid} missing & Steam already at T{live_turn_miss} "
                        f"{'HEADLINE' if hud.get('is_headline') else 'AR'} (shadow T{turn} AR) -> re-syncing live state!",
                        flush=True,
                    )
                    try:
                        import_live_steam_state(hud_url, engine_url)
                    except Exception as exc:
                        print(f"[vs_ai] Turn-advance re-sync failed ({exc})", flush=True)
                    waits = 0
                    time.sleep(0.35)
                    continue
                if rcid == 0 and len(visible_ids) >= min_resync_cards and waits <= 3:
                    print(
                        f"[vs_ai] US Card #{target_cid} ({prop['target_card_name']}) missing from screen -> auto-resyncing hand ({len(visible_ids)} cards, live_cnt={live_us_cnt})!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": visible_ids})
                    waits = 4
                    time.sleep(0.3)
                    continue
                if rcid == 0 and len(visible_ids) < min_resync_cards and waits < 3:
                    # A genuine open Game Log popup may be covering part of the hand tray -> close it!
                    from alpha_struggle.steam_bridge.playdek_ui import find_open_gamelog_popups

                    if find_open_gamelog_popups(frame):
                        _ensure_gamelog_popups_closed(hud_url, frame, reason=f"missing_card_{target_cid}")
                    else:
                        print(
                            f"[vs_ai] US Card #{target_cid} missing with partial hand scan ({len(visible_ids)} < {min_resync_cards}) -> clearing tooltips & re-scanning",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Clear Tooltip For Hand Scan"})
                    waits += 1
                    time.sleep(0.45)
                    continue
                # Empty hand tray -> check for blue "Pass" banner (e.g. AR6 after UN Intervention + Blockade discard) or Turn-dealing animation!
                if len(clean_cards) == 0:
                    pass_items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
                    pass_hit = next((cxy for t, _, cxy in pass_items if t.strip().lower() in ("pass", "end turn", "continue")), None)
                    if pass_hit is not None:
                        print(f"[vs_ai] Empty hand tray -> clicking right-bottom '{pass_items}' at {pass_hit}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": pass_hit[0], "ny": pass_hit[1], "label": "Empty-Hand Pass"})
                        _commit_empty_hand_pass_in_shadow(engine_url, shadow)
                        waits = 0
                        time.sleep(1.0)
                        continue
                print(f"[vs_ai] US Card #{target_cid} ({prop['target_card_name']}) not found! Saw: {[c['name'] for c in clean_cards]}", flush=True)
                waits += 1
                max_card_waits = 16 if len(clean_cards) == 0 else 5
                if waits >= max_card_waits:
                    break
                time.sleep(0.7)
                continue
            cx, cy = float(hit["click_norm"][0]), min(float(hit["click_norm"][1]), 0.888)
            print(f"[vs_ai] [US T{turn} AR{prop['ar']}] {prop['action_name']} -> ({cx:.3f},{cy:.3f}) | US win {prop['us_win_prob']*100:.1f}%", flush=True)
            if is_trap_modal and target_cid in SCORING_CARD_IDS:
                # Match 28 T4 AR7 mirror (Quagmire Scoring Card): while Playdek's Quagmire/Bear Trap modal is open,
                # clicking a Scoring card in hand only zooms it. Drag it into the target box first; if bounced back,
                # collapse the modal via its left tab (0.157, 0.422) and click + confirm normally. Only commit shadow
                # once Steam confirms the Scoring card was accepted!
                sc_accepted = False
                f_sc_tr: np.ndarray | None = None
                print(
                    f"[vs_ai] Quagmire active while playing Scoring card #{target_cid} ({prop['target_card_name']}) -> dragging to target box (0.500, 0.468)",
                    flush=True,
                )
                _drag_norm(
                    hud_url,
                    cx,
                    min(cy, 0.875),
                    0.500,
                    0.468,
                    label=f"Quagmire Scoring Drag {prop['target_card_name']}",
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
                        print(f"[vs_ai] Confirming Quagmire Scoring card #{target_cid} -> {sc_btn_tr}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": float(sc_btn_tr[0]), "ny": float(sc_btn_tr[1]), "label": "Confirm Quagmire Scoring"})
                        sc_accepted = True
                        time.sleep(1.0)
                    elif _has_glowing_right_circle(f_sc_tr) or has_modal_confirm_circle(f_sc_tr):
                        sc_accepted = True
                    else:
                        post_sc_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_sc_tr, [0.06, 0.77, 0.94, 0.95])])
                        post_sc_hdr = re.sub(
                            r"[^a-z]",
                            "",
                            " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_sc_tr, [0.16, 0.16, 0.84, 0.34])),
                        )
                        if (target_cid not in {int(c["card_id"]) for c in post_sc_cards}) or not any(
                            k in post_sc_hdr for k in ("breaktrap", "dragcardtotarget", "quagmire", "beartrap", "scoringcardsignore")
                        ):
                            sc_accepted = True
                if not sc_accepted:
                    print(
                        f"[vs_ai] Quagmire Scoring drag did not consume #{target_cid} -> collapsing modal (0.157, 0.422) & clicking card",
                        flush=True,
                    )
                    if f_sc_tr is not None and has_center_card_preview(f_sc_tr):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.880, "ny": 0.165, "label": "Dismiss Zoomed Preview Safe"})
                        time.sleep(0.45)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.157, "ny": 0.422, "label": "Collapse Quagmire Modal"})
                    time.sleep(0.75)
                    f_col = _capture_raw(hud_url)
                    if f_col is not None:
                        col_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_col, [0.06, 0.77, 0.94, 0.95])])
                        col_hit = next((c for c in col_cards if int(c["card_id"]) == target_cid), None)
                        if col_hit is not None:
                            ccx, ccy = float(col_hit["click_norm"][0]), min(float(col_hit["click_norm"][1]), 0.888)
                            _req(f"{hud_url}/api/click_norm", {"nx": ccx, "ny": ccy, "label": f"Click Scoring #{target_cid} After Collapse"})
                            time.sleep(0.70)
                            f_sc_tr = _capture_raw(hud_url)
                            if f_sc_tr is not None:
                                sc_right_c = ocr_roi(perceptor, f_sc_tr, [0.72, 0.22, 0.99, 0.68])
                                sc_btn_c = next(
                                    (cxy for t, _, cxy in sc_right_c if any(k in t.lower() for k in ("score", "scoring", "play event", "play"))),
                                    None,
                                )
                                if sc_btn_c is not None:
                                    print(f"[vs_ai] Confirming Scoring card #{target_cid} after Quagmire collapse -> {sc_btn_c}", flush=True)
                                    _req(f"{hud_url}/api/click_norm", {"nx": float(sc_btn_c[0]), "ny": float(sc_btn_c[1]), "label": "Play US Scoring Card"})
                                    sc_accepted = True
                                    time.sleep(1.0)
                                elif _has_glowing_right_circle(f_sc_tr) or has_modal_confirm_circle(f_sc_tr):
                                    sc_accepted = True
                if not sc_accepted:
                    print(
                        f"[vs_ai] Scoring card #{target_cid} ({prop['target_card_name']}) under Quagmire NOT yet accepted -> retrying without committing shadow!",
                        flush=True,
                    )
                    waits += 1
                    time.sleep(0.55)
                    continue
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                f_sc_done = _capture_raw(hud_url)
                if f_sc_done is not None and (_has_glowing_right_circle(f_sc_done) or has_modal_confirm_circle(f_sc_done)):
                    mx, my = find_modal_confirm_xy(f_sc_done)
                    print(f"[vs_ai] Dismissing Own US Scoring Modal (under Quagmire) -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Own US Scoring Modal"})
                    time.sleep(0.95)
                continue
            if is_trap_modal and target_cid not in SCORING_CARD_IDS:
                # Atomic Quagmire / Bear Trap card drag: retry up to 3 target offsets and ONLY commit
                # `SelectCard` in shadow AFTER Steam confirms the drop (die circle appeared, dragged card
                # left the hand tray, or "Break Trap / Drag Card To Target" modal header disappeared).
                trap_targets = ((cx, min(cy, 0.875), 0.500, 0.468), (cx, 0.860, 0.500, 0.495), (cx, 0.885, 0.500, 0.435))
                drag_accepted = False
                f_tr: np.ndarray | None = None
                for t_idx, (sx, sy, tx_d, ty_d) in enumerate(trap_targets):
                    print(
                        f"[vs_ai] Dragging #{target_cid} ({prop['target_card_name']}) into Quagmire target box "
                        f"({tx_d:.3f}, {ty_d:.3f}) [attempt {t_idx + 1}/3]",
                        flush=True,
                    )
                    _drag_norm(
                        hud_url,
                        sx,
                        sy,
                        tx_d,
                        ty_d,
                        label=f"Quagmire Drag {prop['target_card_name']}",
                        duration=0.55 + 0.10 * t_idx,
                    )
                    time.sleep(0.75)
                    f_tr = _capture_raw(hud_url)
                    if f_tr is None:
                        continue
                    if _has_glowing_right_circle(f_tr) or has_modal_confirm_circle(f_tr):
                        drag_accepted = True
                        break
                    post_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_tr, [0.06, 0.77, 0.94, 0.95])])
                    post_ids = {int(c["card_id"]) for c in post_cards}
                    if target_cid not in post_ids:
                        drag_accepted = True
                        break
                    post_hdr = re.sub(
                        r"[^a-z]",
                        "",
                        " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_tr, [0.16, 0.16, 0.84, 0.34])),
                    )
                    if not any(k in post_hdr for k in ("breaktrap", "dragcardtotarget", "quagmire", "beartrap")):
                        drag_accepted = True
                        break
                if not drag_accepted:
                    print(
                        f"[vs_ai] Quagmire drag of #{target_cid} ({prop['target_card_name']}) was NOT accepted by Steam after 3 attempts -> pausing without desyncing shadow!",
                        flush=True,
                    )
                    break
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                if f_tr is not None and (_has_glowing_right_circle(f_tr) or has_modal_confirm_circle(f_tr)):
                    mx, my = find_modal_confirm_xy(f_tr)
                    print(f"[vs_ai] Rolling Quagmire escape die -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Roll Quagmire Die"})
                    # Poll briefly right after clicking Roll so we capture the real Quagmire result die
                    # BEFORE Playdek auto-transitions to the End-of-Turn banner on AR6/AR7!
                    for _qt_i in range(5):
                        time.sleep(0.35)
                        f_qt = _capture_raw(hud_url)
                        if f_qt is None:
                            continue
                        qt_pip_raw = count_playdek_die_pips(f_qt)
                        if qt_pip_raw is None:
                            qt_pip_raw = count_playdek_die_pips(f_qt, roi=(0.14, 0.12, 0.88, 0.68))
                        qt_lines = [t.lower() for t, _, _ in ocr_roi(perceptor, f_qt, [0.14, 0.12, 0.88, 0.68])]
                        qt_pip = _parse_trap_escape_outcome(qt_lines, qt_pip_raw)
                        if qt_pip is not None:
                            rec_qt = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(qt_pip), "opp_die": 0})["record"]
                            print(
                                f"[vs_ai] US Quagmire Escape Die={qt_pip} (pip={qt_pip_raw}) -> "
                                f"{rec_qt['action_name']} (VP={rec_qt['vp']}, DEFCON={rec_qt['defcon']})",
                                flush=True,
                            )
                            break
                continue
            if prop.get("phase") == "HEADLINE" and rcid == 0:
                # Atomic Headline commit: click the card FIRST and ONLY commit `SelectCard` in shadow AFTER
                # verifying Playdek actually presented & accepted the Headline confirm button (eliminates
                # all Headline-vs-AR 1-step desyncs permanently!).
                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["target_card_name"]})
                time.sleep(0.55)
                f_hl = _capture_raw(hud_url)
                hl_confirmed = False
                hl_ar_offset = False
                for _hl_try in range(2):
                    if f_hl is None:
                        break
                    hl_right = ocr_roi(perceptor, f_hl, [0.65, 0.22, 0.99, 0.65])
                    hl_btn = next((cxy for t, _, cxy in hl_right if t.strip().lower().startswith("headline")), None)
                    if hl_btn is not None:
                        _req(f"{hud_url}/api/click_norm", {"nx": hl_btn[0], "ny": hl_btn[1], "label": "Confirm Headline"})
                        _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                        steps += 1
                        waits = 0
                        time.sleep(1.0)
                        if target_cid in SCORING_CARD_IDS:
                            # Scoring cards in Headline open a Scoring Preview modal with a glowing target circle at (0.964, 0.420)!
                            f_sc = _capture_raw(hud_url)
                            if f_sc is not None and (_has_glowing_right_circle(f_sc) or has_modal_confirm_circle(f_sc)):
                                mx, my = find_modal_confirm_xy(f_sc)
                                print(f"[vs_ai] Confirming Headline Scoring preview -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Headline Scoring"})
                                time.sleep(1.5)
                        else:
                            time.sleep(1.0)
                        hl_confirmed = True
                        break
                    if target_cid in SCORING_CARD_IDS and (_has_glowing_right_circle(f_hl) or has_modal_confirm_circle(f_hl)):
                        mx, my = find_modal_confirm_xy(f_hl)
                        print(f"[vs_ai] Confirming direct Headline Scoring preview -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Headline Scoring Direct"})
                        _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                        steps += 1
                        waits = 0
                        time.sleep(1.8)
                        hl_confirmed = True
                        break
                    if _match_right_button(hl_right, "play_mode_ops_influence") is not None or _match_right_button(hl_right, "play_mode_event") is not None:
                        # Steam is ALREADY in ACTION_ROUND (not Headline) -> cancel card popup cleanly and re-sync live AR state!
                        print("[vs_ai] Detected ACTION_ROUND menu during shadow HEADLINE -> cancelling menu & re-syncing live AR state!", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview During Headline Offset"})
                        time.sleep(0.35)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Cancel AR Menu During Headline"})
                        time.sleep(0.45)
                        try:
                            import_live_steam_state(
                                hud_url,
                                engine_url,
                                override_phase="ACTION_ROUND",
                                override_player="US",
                                allow_turn_regression=True,
                            )
                        except Exception as exc:
                            print(f"[vs_ai] AR re-sync failed ({exc})", flush=True)
                        waits = 0
                        hl_ar_offset = True
                        break
                    # Card click may not have popped the right menu yet -> click card once more
                    _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Retry {prop['target_card_name']}"})
                    time.sleep(0.55)
                    f_hl = _capture_raw(hud_url)
                if not hl_confirmed and not hl_ar_offset:
                    if has_center_card_preview(frame) and (_has_glowing_right_circle(frame) or has_modal_confirm_circle(frame)):
                        print("[vs_ai] Blocking center preview + modal during Headline -> uncovering & confirming modal first", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Uncover Headline Modal"})
                        time.sleep(0.45)
                        mx, my = find_modal_confirm_xy(frame)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Confirm Headline Modal"})
                        time.sleep(1.0)
                    else:
                        if f_hl is not None and has_center_card_preview(f_hl):
                            print("[vs_ai] Headline card zoomed instead of opening menu -> closing preview (0.500, 0.450) & retrying", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Zoomed Headline Preview"})
                            time.sleep(0.45)
                        else:
                            print("[vs_ai] Headline confirm button did not appear -> NOT committing shadow Headline; retrying cleanly", flush=True)
                        waits += 1
                        time.sleep(0.6)
                continue
            if rcid == 0 and target_cid in SCORING_CARD_IDS and prop.get("phase") != "HEADLINE":
                # Match 26 T2 AR4 regression (mirror of 0f96e81): verify Playdek ACTUALLY opened the right-hand
                # 'Play <Region> Scoring' confirmation button BEFORE committing shadow, so a missed/swallowed click
                # on the hand card never advances shadow to USSR while Steam stays on 'AR X: US Play Your Action Round'!
                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["target_card_name"]})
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
                    still_in_hand = True
                    if f_sc_btn is not None:
                        chk_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(f_sc_btn, [0.06, 0.77, 0.94, 0.95])])
                        if chk_cards and target_cid not in {int(c["card_id"]) for c in chk_cards}:
                            still_in_hand = False
                    if still_in_hand:
                        print(
                            f"[vs_ai] US AR Scoring Card #{target_cid} click at ({cx:.3f},{cy:.3f}) did NOT open confirm button -> retrying without committing shadow!",
                            flush=True,
                        )
                        if f_sc_btn is not None and has_center_card_preview(f_sc_btn):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.880, "ny": 0.165, "label": "Close Zoomed AR Scoring Preview Safe"})
                        waits += 1
                        time.sleep(0.45)
                        continue
                sx_btn, sy_btn = (float(sc_hit[0]), float(sc_hit[1])) if sc_hit is not None else (0.879, 0.422)
                if sc_hit is not None:
                    print(f"[vs_ai] Confirming US AR Scoring Card #{target_cid} -> ({sx_btn:.3f}, {sy_btn:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": sx_btn, "ny": sy_btn, "label": "Play US Scoring Card"})
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                waits = 0
                time.sleep(1.15)
                f_sc = _capture_raw(hud_url)
                if f_sc is not None and (has_modal_confirm_circle(f_sc) or _has_glowing_right_circle(f_sc)):
                    mx, my = find_modal_confirm_xy(f_sc)
                    print(f"[vs_ai] Dismissing Own US Scoring Modal -> ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Dismiss Own US Scoring Modal"})
                    time.sleep(0.95)
                continue
            _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["target_card_name"]})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            if rcid != 0:
                # In-event card selection (Blockade discard, UN Intervention, Bear Trap/Quagmire discard, Ask Not, Tehran, etc.)
                # Restrict right-menu ROI to y<=0.65 & skip 'Do Not Discard' so bottom action banners are NEVER misclicked!
                time.sleep(0.55)
                f_ev = _capture_raw(hud_url)
                if f_ev is not None:
                    ev_right = [
                        it
                        for it in ocr_roi(perceptor, f_ev, [0.65, 0.22, 0.99, 0.65])
                        if "do not" not in it[0].lower() and "donot" not in re.sub(r"[^a-z]", "", it[0].lower())
                    ]
                    ev_btn = match_event_choice_button(ev_right, "event_confirm_card")
                    if ev_btn is not None:
                        print(f"[vs_ai] In-event card confirm -> clicking '{ev_btn[0]}' at {ev_btn[1]}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": ev_btn[1][0], "ny": ev_btn[1][1], "label": f"EventConfirm {ev_btn[0]}"})
                        time.sleep(0.8)
                    elif rcid != 108 and _has_glowing_right_circle(f_ev):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "EventConfirm Circle"})
                        time.sleep(0.8)
            else:
                time.sleep(0.25)
            continue

        if intent in ("play_mode", "op_mode"):
            # Grain Sales to Soviets (#67): the real stolen USSR card MUST be synced into shadow before
            # `/propose_action` so AlphaStruggle's own decision governs (Play Event/Ops/Space vs Return It)!
            # NEVER blindly click "Return It" if OCR failed to read the stolen card — retry & pause cleanly!
            if rcid == 67 and shadow.get("decision_type") == "SELECT_PLAY_MODE" and last_grain_sales_sync_key != ar_board_key:
                waits += 1
                print(
                    f"[vs_ai] Grain Sales (#67) stolen card unreadable -> refusing blind 'Return It' fallback (waits={waits})",
                    flush=True,
                )
                if waits >= 4:
                    print("[vs_ai] Pausing cleanly rather than blindly returning Grain Sales card.", flush=True)
                    break
                time.sleep(0.55)
                continue
            sem = prop.get("semantic_button", "")
            # HARD DEFCON-1 & CMC SUICIDE GUARD: before clicking CoupAttempt, always cross-check live top-bar DEFCON
            # and verify USSR's Cuban Missile Crisis (CMC_ACTIVE_USSR) is NOT active!
            if sem in ("play_mode_ops_coup", "op_mode_coup"):
                live_d_guard = detect_defcon_from_top_bar(frame)
                if live_d_guard is None and hud.get("defcon") is not None:
                    live_d_guard = int(hud["defcon"])
                if live_d_guard is not None and 2 <= int(live_d_guard) <= 5 and int(live_d_guard) != int(shadow.get("defcon", 5)):
                    print(
                        f"[vs_ai] Pre-Coup DEFCON guard caught drift (shadow={shadow.get('defcon')} vs Steam={live_d_guard}) -> syncing DEFCON & re-querying model!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_scalars", {"defcon": int(live_d_guard)})
                    waits = 0
                    continue
                if "CMC_ACTIVE_USSR" in (shadow.get("active_effects") or []):
                    safe_non_coup = _pick_legal(
                        engine_url,
                        lambda a: any(k in str(a.get("semantic_button", "")) for k in ("influence", "realign", "space", "event")),
                    )
                    if safe_non_coup is not None:
                        safe_sem = str(safe_non_coup.get("semantic_button", ""))
                        safe_btn = _match_right_button(right_items, safe_sem)
                        if safe_btn is not None:
                            print(
                                f"[vs_ai] Pre-Coup CMC guard blocked CoupAttempt under active CMC_ACTIVE_USSR -> redirecting to '{safe_btn[0]}' {safe_btn[1]}!",
                                flush=True,
                            )
                            _req(f"{hud_url}/api/click_norm", {"nx": safe_btn[1][0], "ny": safe_btn[1][1], "label": f"CMC Safe {safe_btn[0]}"})
                            _req(f"{engine_url}/commit_action", {"flat_action_id": safe_non_coup["flat_action_id"]})
                            steps += 1
                            waits = 0
                            time.sleep(0.55)
                            continue
            # For Grain Sales (#67) playing a stolen USSR event for Ops, Playdek sometimes shows a 2-step
            # "Conduct Operations First" menu before revealing "Place Influence / Coup Attempt / Realignment Rolls".
            if rcid == 67 and sem in ("play_mode_ops_influence", "play_mode_ops_coup", "play_mode_ops_realign"):
                ops_first_btn = _match_right_button(right_items, "play_mode_ops_first")
                exact_op_btn = _match_right_button(right_items, sem.replace("play_mode_ops_", "op_mode_"))
                if (
                    ops_first_btn is not None
                    and exact_op_btn is None
                    and "conductoperations" in re.sub(r"[^a-z]", "", ops_first_btn[0].lower())
                ):
                    print(
                        f"[vs_ai] Grain Sales (#67) opening stolen USSR card Ops submenu -> '{ops_first_btn[0]}' {ops_first_btn[1]}",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": ops_first_btn[1][0], "ny": ops_first_btn[1][1], "label": ops_first_btn[0]})
                    waits = 0
                    time.sleep(0.55)
                    continue
            btn = _match_right_button(right_items, sem)
            if (
                btn is None
                and rcid == 67
                and sem == "play_mode_event"
                and int(shadow.get("pending_op_card_id") or 0) in SCORING_CARD_IDS
            ):
                # Stolen Scoring card played as EVENT via Grain Sales -> match "Score <Region>" / "Play <Region> Scoring"
                btn = next(
                    (
                        (t, cxy)
                        for t, _, cxy in right_items
                        if float(cxy[0]) >= 0.76 and any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("scoring", "score", "play"))
                    ),
                    None,
                )
            if btn is None:
                # If a blocking wide or narrow result modal (e.g. Coup / Olympic Games / Summit / Scoring) is open, dismiss it first!
                if _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame):
                    rm_kind = classify_playdek_modal([t for t, _, _ in right_items])
                    if rm_kind is None:
                        c_items = ocr_roi(perceptor, frame, [0.20, 0.14, 0.85, 0.72])
                        rm_kind = classify_playdek_modal([t for t, _, _ in c_items])
                    if rm_kind is not None:
                        if has_center_card_preview(frame):
                            print(f"[vs_ai] Uncovering blocking modal '{rm_kind}' before US '{sem}' -> clicking (0.500, 0.450)", flush=True)
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover {rm_kind}"})
                            time.sleep(0.45)
                        mx, my = find_modal_confirm_xy(frame)
                        print(f"[vs_ai] Dismissing blocking modal '{rm_kind}' before US '{sem}' -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss {rm_kind}"})
                        waits = 0
                        time.sleep(0.85)
                        continue
                # If the card's right-side action menu IS ALREADY OPEN but shadow's chosen mode is 'play_mode_space'
                # (e.g. model picked USSR event #30 Decolonization intending to Space it, but US already used Space Race
                # this turn on Steam!), NEVER fall back to PlaceInfluence and trigger USSR's event! Cancel the uncommitted
                # card popup on Steam, roll back SelectCard in shadow with US Space marked exhausted, and let model re-pick!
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
                            f"[vs_ai] Requested 'play_mode_space' unavailable on Steam menu -> cancelling uncommitted card #{_ccid} & marking US Space exhausted for T{_cancel_res.get('turn')} so model re-picks!",
                            flush=True,
                        )
                        if has_center_card_preview(frame):
                            _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Cancel Unavailable Space Card Preview"})
                            time.sleep(0.45)
                        f_cchk = _capture_raw(hud_url)
                        if f_cchk is not None:
                            _r_chk = ocr_roi(perceptor, f_cchk, [0.64, 0.22, 0.99, 0.68])
                            if any(
                                _match_right_button(_r_chk, _m_sem) is not None
                                for _m_sem in ("play_mode_ops_influence", "play_mode_event", "play_mode_ops_realign", "play_mode_ops_coup")
                            ):
                                _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Close Card Action Menu"})
                                time.sleep(0.40)
                        waits = 0
                        continue
                # If the card's right-side action menu IS ALREADY OPEN but shadow's #1 mode (e.g. Coup at DEFCON 2)
                # is unavailable on Steam, pick strictly by AlphaStruggle's `top_candidates` probability ranking
                # (NEVER a hardcoded `Place Influence -> Space -> Event` heuristic order!).
                fb_hit: tuple[str, list[float]] | None = None
                chosen_aid: int | None = None
                try:
                    legal_acts = _req(f"{engine_url}/legal_actions").get("actions", [])
                except Exception:
                    legal_acts = []
                la_by_id = {int(la["flat_action_id"]): la for la in legal_acts}
                for cand in (prop.get("top_candidates") or []):
                    cand_aid = int(cand.get("action_id", -1))
                    la_c = la_by_id.get(cand_aid)
                    if la_c is None:
                        continue
                    cand_sem = str(la_c.get("semantic_button", ""))
                    if not cand_sem or cand_sem == sem:
                        continue
                    cand_btn = _match_right_button(right_items, cand_sem)
                    if cand_btn is not None:
                        fb_hit = (cand_btn[0], cand_btn[1])
                        chosen_aid = cand_aid
                        break
                if fb_hit is not None and chosen_aid is not None:
                    fb_text, fb_xy = fb_hit
                    print(
                        f"[vs_ai] Requested '{sem}' unavailable on Steam menu -> taking model's next-ranked legal mode '{fb_text}' {fb_xy} (aid={chosen_aid})",
                        flush=True,
                    )
                    _req(f"{hud_url}/api/click_norm", {"nx": fb_xy[0], "ny": fb_xy[1], "label": f"ModelNext {fb_text}"})
                    _req(f"{engine_url}/commit_action", {"flat_action_id": chosen_aid})
                    steps += 1
                    waits = 0
                    time.sleep(0.55)
                    continue
                if has_center_card_preview(frame):
                    print(f"[vs_ai] Closing zoomed card preview blocking US '{sem}' -> (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Card Preview"})
                    waits += 1
                    time.sleep(0.45)
                    continue
                hist = shadow.get("history") or []
                if re.search(r"place\s*\d+\s*influence", top_txt) or (
                    "placeinfluence" in top_flat and "selectuse" not in top_flat
                ):
                    # Preceding event map click (e.g. Junta Stage 0 'Place 2 Influence') never registered on Steam
                    # while shadow already advanced to SELECT_OP_MODE -> replay US's last PointNode country!
                    replay_cid = None
                    for rec_pm in reversed(hist[-6:]):
                        if rec_pm.get("side") == "US":
                            m_pn = re.search(r"PointNode #(\d+)", str(rec_pm.get("action_name", "")))
                            if m_pn and str(int(m_pn.group(1))) in countries:
                                replay_cid = str(int(m_pn.group(1)))
                                break
                    if replay_cid is not None:
                        dx_rp, dy_rp = detect_camera_offset(frame)
                        rx, ry = countries[replay_cid]
                        rx_adj = max(0.02, min(0.98, float(rx) + float(dx_rp)))
                        ry_adj = max(0.08, min(0.76, float(ry) + float(dy_rp)))
                        print(
                            f"[vs_ai] OpMode '{sem}' saw '{top_txt[:40]}' -> re-clicking prior PointNode #{replay_cid} ({rx_adj:.3f},{ry_adj:.3f})",
                            flush=True,
                        )
                        _req(
                            f"{hud_url}/api/click_norm",
                            {"nx": rx_adj, "ny": ry_adj, "label": f"Replay Missed PointNode #{replay_cid}"},
                        )
                        waits = 0
                        time.sleep(0.75)
                        continue
                reopened = False
                if waits < 3 and (hud.get("active_side") != "USSR" or "playyouraction" in top_flat):
                    # First close any genuine open Game Log popup sitting over the hand tray (e.g. tall "Lone Gunman" popup)
                    f_glc = _ensure_gamelog_popups_closed(hud_url, frame, reason="before_reopen_card")
                    if f_glc is not None:
                        frame = f_glc
                    for rec in reversed(hist[-6:]):
                        m = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                        if m and rec.get("side") == "US":
                            cid_need = int(m.group(1))
                            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])]
                            hit = next((c for c in _dedup_cards(raw_cards) if int(c["card_id"]) == cid_need), None)
                            if hit is not None:
                                cx, cy = float(hit["click_norm"][0]), min(float(hit["click_norm"][1]), 0.888)
                                print(f"[vs_ai] Reopening US card #{cid_need} ({hit['name']}) for '{sem}' -> ({cx:.3f},{cy:.3f})", flush=True)
                                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Reopen {hit['name']}"})
                                time.sleep(0.55)
                                reopened = True
                            break
                    if not reopened and (
                        any(k in top_flat for k in ("selectuse", "foroperations", "useforevent")) or "select use" in top_txt
                    ):
                        fx, fy = find_floating_event_card_xy(frame)
                        print(f"[vs_ai] Reopening floating event/ops card for '{sem}' -> ({fx:.3f},{fy:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": fx, "ny": fy, "label": "Reopen Floating Card"})
                        time.sleep(0.60)
                        reopened = True
                if reopened:
                    waits += 1
                    continue
                if (
                    intent == "op_mode"
                    and shadow.get("allow_early_stop")
                    and is_map_influence_prompt(top_txt)
                ):
                    # Optional event free Ops (e.g. #96 Tear Down This Wall) was already passed/resolved on
                    # Steam while Steam is now prompting the next map-influence step (e.g. #106 NORAD 'Place 1 Influence')!
                    done_rec = _commit_legal(
                        engine_url,
                        lambda a: a.get("ui_intent") == "confirm_done",
                        f"Skip Already-Passed Optional OpMode (pcid={shadow.get('pending_op_card_id')})",
                    )
                    if done_rec is not None:
                        waits = 0
                        continue
                if has_center_card_preview(frame) and waits < 6:
                    print(f"[vs_ai] Card preview covering '{sem}' menu -> dismissing (0.300, 0.500)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.300, "ny": 0.500, "label": f"Dismiss Preview Before {sem}"})
                    waits += 1
                    time.sleep(0.60)
                    continue
                waits += 1
                if waits == 4 and shadow.get("phase") in ("ACTION_ROUND", "HEADLINE"):
                    # Match 30 T7 AR1 regression: if US holds #49 Missile Envy and clicking ANOTHER card
                    # (e.g. #21 NATO) repeatedly opened a zoomed preview instead of PlayMode buttons, Playdek
                    # has locked all other cards because US is forced to play #49 Missile Envy! Re-import with
                    # `forced_card_id=49, forced_card_player="US"` so AlphaStruggle plays #49 cleanly.
                    _us_hand_pm = {int(c["id"]) for c in (shadow.get("us_hand") or [])}
                    _last_us_sel_cid = None
                    for _rec_pm in reversed((shadow.get("history") or [])[-4:]):
                        if _rec_pm.get("side") == "US":
                            _m_pm = re.search(r"SelectCard #(\d+)", str(_rec_pm.get("action_name", "")))
                            if _m_pm:
                                _last_us_sel_cid = int(_m_pm.group(1))
                                break
                    _force_me_cid = (
                        49
                        if (
                            shadow.get("phase") == "ACTION_ROUND"
                            and 49 in _us_hand_pm
                            and _last_us_sel_cid is not None
                            and _last_us_sel_cid != 49
                        )
                        else None
                    )
                    print(
                        f"[vs_ai] US Button '{sem}' missing for 4 polls (saw {[t for t, _, _ in right_items]}) -> self-healing via import_live_steam_state!"
                        + (" (forcing #49 Missile Envy)" if _force_me_cid else ""),
                        flush=True,
                    )
                    try:
                        import_live_steam_state(
                            hud_url,
                            engine_url,
                            forced_card_id=_force_me_cid,
                            forced_card_player="US" if _force_me_cid else None,
                        )
                    except Exception as exc:
                        print(f"[vs_ai] PlayMode live re-import failed ({exc})", flush=True)
                    time.sleep(0.55)
                    continue
                if waits >= 10:
                    # Match-25 T9 AR3 regression: if opponent forfeited/timed out while US was waiting on
                    # `SELECT_OP_MODE`, Playdek shows `GAME RESULTS:` (leaving `waits=576 >= 10`). Check
                    # screen state BEFORE aborting so multi-round `--games N` exits cleanly with code 0!
                    full_lines_pm = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
                    scr_pm = classify_playdek_screen(full_lines_pm)
                    if scr_pm in ("game_over", "offline_game_list", "online_menu"):
                        print(
                            f"[vs_ai] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                            f"VP={hud.get('vp', shadow['vp'])} | DEFCON={hud.get('defcon', shadow['defcon'])} | screen={scr_pm} | lines={full_lines_pm[:10]}",
                            flush=True,
                        )
                        game_completed = True
                        break
                    print(f"[vs_ai] US Button '{sem}' not visible (saw {[t for t, _, _ in right_items]}). Pausing.", flush=True)
                    break
                time.sleep(0.5)
                continue
            btext, bxy = btn
            print(f"[vs_ai] [US T{turn} AR{prop['ar']}] {prop['action_name']} -> '{btext}' {bxy}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": bxy[0], "ny": bxy[1], "label": btext})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.55)
            continue

        if intent in ("branch", "defcon", "region"):
            sem = prop.get("semantic_button", "")
            choice_items = ocr_roi(perceptor, frame, [0.16, 0.20, 0.98, 0.76])
            btn = match_event_choice_button(choice_items, sem, current_defcon=int(shadow.get("defcon", 5)))
            if btn is None:
                if intent == "region" and waits < 3:
                    # Chernobyl region list scrolls vertically (Middle East / South America sit below the fold) -> scroll down!
                    print(f"[vs_ai] Region choice '{sem}' not visible yet -> scrolling options list down (0.732, 0.625)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.732, "ny": 0.625, "label": "Scroll Region List Down"})
                    waits += 1
                    time.sleep(0.55)
                    continue
                if has_center_card_preview(frame) and waits < 6:
                    print(f"[vs_ai] Card preview covering '{sem}' menu -> dismissing (0.300, 0.500)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.300, "ny": 0.500, "label": f"Dismiss Preview Before {sem}"})
                    waits += 1
                    time.sleep(0.60)
                    continue
                waits += 1
                if waits >= 8:
                    full_lines_ec = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
                    scr_ec = classify_playdek_screen(full_lines_ec)
                    if scr_ec in ("game_over", "offline_game_list", "online_menu"):
                        print(
                            f"[vs_ai] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                            f"VP={hud.get('vp', shadow['vp'])} | DEFCON={hud.get('defcon', shadow['defcon'])} | screen={scr_ec} | lines={full_lines_ec[:10]}",
                            flush=True,
                        )
                        game_completed = True
                        break
                    print(f"[vs_ai] Event choice '{sem}' not found (saw {[t for t, _, _ in choice_items[:12]]}). Pausing.", flush=True)
                    break
                time.sleep(0.55)
                continue
            btext, bxy = btn
            print(f"[vs_ai] [US T{turn} AR{prop['ar']}] Event Choice {prop['action_name']} -> '{btext}' {bxy}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": bxy[0], "ny": bxy[1], "label": f"Choice: {btext}"})
            if intent == "defcon":
                # Playdek's 'SET DEFCON' (#46 How I Learned to Stop Worrying) dialog requires TWO confirmations
                # after highlighting the chosen digit: (1) inner modal checkmark (~0.878 at 16:10, ~0.954 at 4:3)
                # AND (2) outer glowing Commit checkmark at (0.964, 0.420)!
                time.sleep(0.45)
                h_d, w_d = frame.shape[:2]
                cx_d = round(0.5 + (0.954 - 0.5) * min(1.0, (4.0 / 3.0) / max(float(w_d) / float(h_d), 0.5)), 4)
                print(f"[vs_ai] Confirming SET DEFCON dialog checkmark -> ({cx_d:.3f}, 0.420)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": cx_d, "ny": 0.420, "label": f"Confirm SetDEFCON {btext}"})
                time.sleep(0.50)
                f_def = _capture_raw(hud_url)
                if f_def is not None and _has_glowing_right_circle(f_def):
                    print("[vs_ai] Confirming SET DEFCON outer glowing commit -> (0.964, 0.420)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.964, "ny": 0.420, "label": f"Commit SetDEFCON {btext}"})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.75)
            continue

        if intent == "confirm_done":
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
            if rcid == 108:
                done_kws = ("donotdiscar", "discard", "donot", "return", "done", "confirm", "continue", "finish")
            elif rcid == 77:
                done_kws = ("donotdiscar", "donot", "done", "decline", "skip", "pass", "cancel", "continue", "finish")
            elif rcid == 67:
                done_kws = ("returnit", "returncard", "return", "done", "decline", "skip", "pass")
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
            if done_hit is None and has_center_card_preview(frame) and rcid != 108:
                print("[vs_ai] Closing zoomed card preview before Confirm Done -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview Before Confirm Done"})
                time.sleep(0.50)
                f_new = _capture_raw(hud_url)
                if f_new is not None:
                    frame = f_new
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
            has_right_confirm = has_modal_confirm_circle(frame) or _has_glowing_right_circle(frame)
            has_bottom_btn = _has_colored_continue_btn(frame)
            # Mirror 2be358b (Match-18 T9 AR5): Playdek does NOT allow passing with 0 realignments spent
            # after choosing `Realignment Rolls` (`Attempt Realignment in N Countries` has no Pass button
            # and no confirm circle!). Pick a live glowing legal country instead of clicking empty (0.960, 0.420)!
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
                            f"[vs_ai] Playdek Realignment has no Pass button -> rolling on {pick_re['action_name']} ({nx_re:.3f},{ny_re:.3f}) instead of Confirm Done!",
                            flush=True,
                        )
                        _req(f"{hud_url}/api/click_norm", {"nx": nx_re, "ny": ny_re, "label": f"Force Realign {pick_re['action_name']}"})
                        _req(f"{engine_url}/commit_action", {"flat_action_id": pick_re["flat_action_id"]})
                        if p_re is not None:
                            pending_camera_restore = p_re
                        steps += 1
                        waits = 0
                        time.sleep(0.55)
                        continue
            if done_hit is None and not has_right_confirm and not has_bottom_btn and waits < 3:
                # Wait briefly for post-modal 'Continue' / 'End Realignment' button to slide in instead of
                # blindly clicking empty right edge (0.960, 0.420) and stranding remaining Realignment Ops!
                waits += 1
                time.sleep(0.45)
                continue
            if done_hit is not None:
                tx, ty = done_hit
            elif has_bottom_btn and not has_right_confirm:
                tx, ty = (0.936, 0.727)
            else:
                tx, ty = (0.960, 0.420)
            print(f"[vs_ai] [US T{turn} AR{prop['ar']}] Confirm Done -> ({tx:.3f},{ty:.3f}) | US win {float(prop.get('us_win_prob', 0.5))*100:.1f}%", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": tx, "ny": ty, "label": "Confirm Done"})
            # Match 172308 T9 AR5/AR6 regression: when US has 0 legal >=2-Op cards under Quagmire (#42),
            # Steam requires TWO clicks on the right checkmark: 1st = Skip Trap, 2nd = 'Commit Your Decision'!
            _is_zero_card_trap_pass = (
                rcid == 0
                and str(shadow.get("phase") or "").upper() == "ACTION_ROUND"
                and str(shadow.get("decision_type") or "").upper() == "SELECT_CARD"
                and "QUAGMIRE_ACTIVE" in {str(e).upper() for e in (shadow.get("active_effects") or [])}
            )
            if _is_zero_card_trap_pass:
                time.sleep(0.55)
                f_trap_done = _capture_raw(hud_url)
                if f_trap_done is not None:
                    top_td = re.sub(
                        r"[^a-z]",
                        "",
                        " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, f_trap_done, [0.22, 0.06, 0.78, 0.14])),
                    )
                    if "commit" in top_td or has_modal_confirm_circle(f_trap_done) or _has_glowing_right_circle(f_trap_done):
                        cx_td, cy_td = find_modal_confirm_xy(f_trap_done) if has_modal_confirm_circle(f_trap_done) else (0.960, 0.420)
                        print(f"[vs_ai] Quagmire zero-card PASS follow-up 'Commit Your Decision' -> ({cx_td:.3f}, {cy_td:.3f})", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": cx_td, "ny": cy_td, "label": "Commit Quagmire Skip"})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            if rcid == 77:
                needs_us_hand_resync = True
            steps += 1
            waits = 0
            time.sleep(0.55 if rcid == 67 else 0.35)
            continue

        print(f"[vs_ai] Unhandled US intent '{intent}' ({prop['action_name']}). Pausing.", flush=True)
        break

    print(f"[vs_ai] Finished ({steps} US actions executed, completed={game_completed}).", flush=True)
    return game_completed


def main() -> None:
    p = argparse.ArgumentParser(description="Play US (1573 Elo) vs Steam built-in USSR AI")
    p.add_argument("--hud-url", default="http://127.0.0.1:8770")
    p.add_argument("--engine-url", default="http://127.0.0.1:8771")
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--profile", type=str, default=None, help="Optional explicit steam_layout_*.json path")
    args = p.parse_args()
    try:
        completed = run_vs_steam_ai(args.hud_url, args.engine_url, max_steps=args.max_steps, profile_path=args.profile)
    except _ClientCrashedError as exc:
        print(f"[vs_ai] Client crashed/exited: {exc}", flush=True)
        sys.exit(3)
    except _WindowUnfocusedError as exc:
        print(f"[vs_ai] Pausing cleanly: {exc}", flush=True)
        sys.exit(2)
    if not completed:
        sys.exit(2)


if __name__ == "__main__":
    main()
