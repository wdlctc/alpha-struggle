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
    detect_camera_dy,
    detect_defcon_from_top_bar,
    extract_prompt_count,
    find_floating_event_card_xy,
    find_glowing_countries,
    find_modal_confirm_xy,
    get_event_candidate_countries,
    has_center_card_preview,
    has_modal_confirm_circle,
    is_map_influence_prompt,
    is_player_hand_tab_active,
    match_event_choice_button,
    ocr_roi,
    read_floating_event_card,
    read_top_hud,
)
from alpha_struggle.steam_bridge.shadow_sync import CARDS_BY_ID, COUNTRIES_BY_ID
from scripts.import_steam_state import import_live_steam_state
from scripts.auto_play_steam import (
    SCORING_CARD_IDS,
    _dedup_cards,
    _has_colored_continue_btn,
    _has_glowing_right_circle,
    _has_right_action_menu,
    _match_right_button,
)


def _req(url: str, body: dict[str, Any] | None = None, method: str = "POST") -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    last_exc: Exception | None = None
    for _attempt in range(6):
        try:
            r = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(r, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            time.sleep(1.2)
    assert last_exc is not None
    raise last_exc


def _capture_raw(hud_url: str) -> np.ndarray | None:
    _req(f"{hud_url}/api/capture")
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
        "se african states": 60,
        "seafricanstates": 60,
        "w african states": 51,
        "wafricanstates": 51,
        "saharan states": 50,
        "saharanstates": 50,
        "dominican rep": 73,
        "dominicanrep": 73,
        "spain portugal": 9,
        "spainportugal": 9,
        "laos cambodia": 35,
        "laoscambodia": 35,
    }
)


def match_country_name(raw_text: str) -> int | None:
    s = re.sub(r"[^a-z0-9\s]", " ", raw_text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    sflat = s.replace(" ", "")
    if not sflat:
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
    "che": 105,
    "nato": 21,
    "opec": 61,
    "fidel": 8,
    "suez": 28,
}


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
    if m[0] in SCORING_CARD_IDS and "scoring" not in text.lower():
        return None
    return m


def _sync_live_hud_scalars(engine_url: str, hud: dict[str, Any], shadow: dict[str, Any]) -> None:
    """Sync live Steam top-HUD VP and DEFCON into shadow engine whenever they diverge."""
    payload: dict[str, Any] = {}
    live_vp = hud.get("vp")
    live_defcon = hud.get("defcon")
    # Only sync non-terminal values (-19..19, DEFCON 2..5) so a misread digit never terminates the engine
    if live_vp is not None and -19 <= int(live_vp) <= 19 and int(live_vp) != int(shadow.get("vp", 0)):
        payload["vp"] = int(live_vp)
    if live_defcon is not None and 2 <= int(live_defcon) <= 5 and int(live_defcon) != int(shadow.get("defcon", 5)):
        payload["defcon"] = int(live_defcon)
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


def _sync_ussr_from_gamelog_lines(
    engine_url: str,
    lines: list[str],
    shadow: dict[str, Any],
    modal_card_id: int | None = None,
    modal_mode: str | None = None,
    modal_country_id: int | None = None,
    modal_die: int | None = None,
    modal_opp_die: int | None = None,
) -> bool:
    """Replay USSR's move into the C++20 shadow engine using parsed Game Log / Modal observations."""
    phase = shadow["phase"]
    joined = "\n".join(lines)
    low = joined.lower()
    us_hand_ids = {int(c["id"]) for c in shadow.get("us_hand", [])}

    # Case A: Headline Phase (only need USSR's Headline card!)
    if phase == "HEADLINE" and shadow["decision_type"] == "SELECT_CARD":
        us_hl_id = None
        for rec in reversed(shadow.get("history", [])[-4:]):
            m = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
            if m and rec.get("side") == "US":
                us_hl_id = int(m.group(1))
                break
        excluded = set(us_hand_ids)
        if us_hl_id is not None:
            excluded.add(us_hl_id)
        cid = modal_card_id if (modal_card_id is not None and modal_card_id not in excluded) else None
        if cid is None:
            for ln in lines:
                # Strip Playdek Game Log prefixes like "USSRHeadlinesNasser*" -> "Nasser*"
                ln_clean = re.sub(r"^(?:ussr|us)\s*headlines?\s*", "", ln.strip(), flags=re.IGNORECASE)
                if ln.strip().lower().startswith("usheadline") or ln.strip().lower().startswith("us headline"):
                    continue
                parts = re.split(r"[&+]", ln_clean)
                for part in parts:
                    m = _safe_match_card(part, min_score=0.76, excluded_ids=excluded)
                    if m is not None:
                        cid = m[0]
                        break
                if cid is not None:
                    break
        if cid is None:
            print(f"[vs_ai] Could not identify USSR Headline card from lines={lines}", flush=True)
            return False
        ens = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": cid})
        if not ens.get("ok", True):
            print(f"[vs_ai] Refused USSR Headline #{cid}: {ens}", flush=True)
            return False
        rec = _commit_legal(engine_url, lambda a: a.get("target_card_id") == cid, f"Headline #{cid}")
        return rec is not None

    # Case B: USSR Action Round / Event sub-steps
    summary = _req(f"{engine_url}/summary")
    if summary["decision_player"] == "USSR" and summary["decision_type"] == "SELECT_CARD":
        cid = modal_card_id if (modal_card_id is not None and modal_card_id not in us_hand_ids) else None
        if cid is None:
            for ln in lines:
                if "turn " in ln.lower() and ("ar" in ln.lower() or "headline" in ln.lower()):
                    continue
                m = _safe_match_card(ln, min_score=0.76, excluded_ids=us_hand_ids)
                if m is not None:
                    cid = m[0]
                    break
        if cid is None:
            print(f"[vs_ai] Could not identify USSR played card from lines={lines}", flush=True)
            return False
        ens = _req(f"{engine_url}/ensure_card_in_hand", {"side": "USSR", "card_id": cid})
        if not ens.get("ok", True):
            print(f"[vs_ai] Refused USSR SelectCard #{cid}: {ens}", flush=True)
            return False
        rec = _commit_legal(engine_url, lambda a: a.get("target_card_id") == cid, f"SelectCard #{cid}")
        if rec is None:
            print(f"[vs_ai] SelectCard #{cid} was not legal in shadow engine!", flush=True)
            return False

    # 2. Select Play Mode / Op Mode
    summary = _req(f"{engine_url}/summary")
    if summary["decision_player"] == "USSR" and summary["decision_type"] in ("SELECT_PLAY_MODE", "SELECT_OP_MODE", "CHOOSE_TIMING_BRANCH"):
        mode = modal_mode
        if mode is None:
            if "space race" in low:
                mode = "space"
            elif "coup" in low:
                mode = "coup"
            elif "realign" in low:
                mode = "realign"
            elif "place influence" in low or "ussr +" in low or "ussr+" in low.replace(" ", ""):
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
        wanted = sem_prefs.get(mode, ("play_mode_event",))
        rec = _commit_legal(engine_url, lambda a: a.get("semantic_button") in wanted, f"Mode={mode}")
        if rec is None:
            rec = _commit_legal(engine_url, lambda a: a.get("ui_intent") in ("play_mode", "op_mode"), f"FallbackMode({mode})")

    # 3. Point Node / Country placements or Coup/Realignment/War target
    country_ops: list[int] = []
    if modal_country_id is not None:
        country_ops.append(modal_country_id)
    else:
        for ln in lines:
            m = re.search(r"(?:ussr|us)\s*[+\-]\s*(\d+)\s*in\s*([A-Za-z0-9\.\s/\-]+?)(?:\s*\[|$)", ln, re.IGNORECASE)
            if m:
                cnt = int(m.group(1))
                cid = match_country_name(m.group(2))
                if cid is not None:
                    country_ops.extend([cid] * cnt)
            else:
                m2 = re.search(r"(?:coup|realignment|invades?|target:?)\s*(?:in\s*)?([A-Za-z0-9\.\s/\-]+?)(?:\s*[:\(\[]|$)", ln, re.IGNORECASE)
                if m2:
                    cid = match_country_name(m2.group(1))
                    if cid is not None:
                        country_ops.append(cid)

    for cid in country_ops:
        summary = _req(f"{engine_url}/summary")
        if summary["decision_player"] != "USSR" or summary["decision_type"] != "POINT_NODE":
            break
        _commit_legal(engine_url, lambda a, target=cid: a.get("target_country_id") == target, f"Country #{cid}")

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
    return summary["decision_player"] != "USSR" or summary.get("is_terminal", False)


def _fast_forward_shadow_ussr(engine_url: str, max_steps: int = 16) -> None:
    """Safely fast-forward residual shadow USSR micro-steps (including USSR-side die rolls) when Steam is already on US."""
    for _ in range(max_steps):
        sh = _req(f"{engine_url}/summary")
        if sh.get("is_terminal"):
            break
        w = sh.get("waiting_for_die")
        if w is not None:
            if w.get("roll_type") == "TURN_CLEANUP" or w.get("actor") in ("USSR", "NONE"):
                d2 = 3 if w.get("needs_two_dice") else 0
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": 3, "opp_die": d2})["record"]
                print(f"[vs_ai] Fast-forwarded USSR/Cleanup die -> {rec['action_name']}", flush=True)
                continue
            break
        if sh["decision_player"] != "USSR":
            break
        p_u = _req(f"{engine_url}/propose_action")["proposal"]
        if p_u is None or p_u["side"] != "USSR":
            break
        rec = _req(f"{engine_url}/commit_action", {"flat_action_id": p_u["flat_action_id"]})["record"]
        print(f"[vs_ai] Fast-forwarded shadow USSR -> {rec['action_name']}", flush=True)


def _read_latest_ussr_gamelog(hud_url: str, perceptor: ScreenPerceptor, frame: np.ndarray, turn: int, ar: int) -> list[str] | None:
    """Locate and open the exact USSR Game Log card for (turn, ar) at the bottom of the screen, OCR its body, then close it."""
    log_tabs = ocr_roi(perceptor, frame, [0.14, 0.945, 0.94, 0.995])
    target_xy: list[float] | None = None
    if ar > 0:
        wanted_ar = f"ussrar{ar}"
        for text, _sc, cxy in reversed(log_tabs):
            tl = re.sub(r"[^a-z0-9]", "", text.lower())
            if wanted_ar in tl:
                m_t = re.search(r"turn(\d+)", tl)
                if m_t and int(m_t.group(1)) != turn:
                    continue
                target_xy = cxy
                break
    else:
        for text, _sc, cxy in reversed(log_tabs):
            tl = re.sub(r"[^a-z0-9]", "", text.lower())
            if "headline" in tl:
                m_t = re.search(r"turn(\d+)", tl)
                if m_t and int(m_t.group(1)) != turn:
                    continue
                target_xy = cxy
                break
    if target_xy is None:
        return None

    _req(f"{hud_url}/api/click_norm", {"nx": target_xy[0], "ny": 0.972, "label": "Open USSR Game Log"})
    time.sleep(0.55)
    f_open = _capture_raw(hud_url)
    lines: list[str] = []
    if f_open is not None:
        h, w = f_open.shape[:2]
        x0 = max(0.05, target_xy[0] - 0.14)
        x1 = min(0.95, target_xy[0] + 0.14)
        popup_crop = f_open[int(0.76 * h) : int(0.92 * h), int(x0 * w) : int(x1 * w)]
        if popup_crop.size == 0 or float(cv2.cvtColor(popup_crop, cv2.COLOR_BGR2GRAY).mean()) > 68.0:
            return None
        boxes = ocr_roi(perceptor, f_open, [x0, 0.66, x1, 0.94])
        # Keep ONLY lines sitting on the dark Game Log background (filters out bright-white US hand cards peeking on edges!)
        dark_boxes: list[tuple[str, float, list[float]]] = []
        for t, sc, cxy in boxes:
            px, py = int(cxy[0] * w), int(cxy[1] * h)
            patch = f_open[max(0, py - 10) : min(h, py + 10), max(0, px - 18) : min(w, px + 18)]
            if patch.size > 0 and float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean()) <= 108.0:
                dark_boxes.append((t, sc, cxy))
        lines = [t for t, _, _ in dark_boxes]
        close_y = boxes[0][2][1] if boxes else 0.715
        _req(f"{hud_url}/api/click_norm", {"nx": target_xy[0], "ny": close_y, "label": "Close Game Log"})
        time.sleep(0.35)
        if len(lines) < 2:
            return None
    return lines


def _resolve_unexpected_floating_ops(
    hud_url: str,
    perceptor: ScreenPerceptor,
    countries: dict[str, list[float]],
    fx: float,
    fy: float,
) -> None:
    """Resolve an unexpected opponent-triggered floating card prompt (e.g. CIA Created* via Five Year Plan)."""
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

    floating = read_floating_event_card(perceptor, f0)
    event_cid = floating[0] if floating is not None else None
    event_name = floating[1] if floating is not None else "UnknownEvent"
    event_cands = get_event_candidate_countries(event_cid, countries)
    glow_cands = find_glowing_countries(f0, countries)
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
                _req(f"{hud_url}/api/click_norm", {"nx": done_hit[0], "ny": done_hit[1], "label": f"Done {event_name}"})
                time.sleep(0.8)
                return True
        if not is_map_influence_prompt(cur_top):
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
        cid_g = candidates[cand_idx]
        cam_dy = detect_camera_dy(f)
        gx, gy = countries[str(cid_g)]
        gy_adj = max(0.09, min(0.768, gy + cam_dy))
        cname = COUNTRIES_BY_ID.get(cid_g, {}).get("name", f"#{cid_g}")
        print(f"[vs_ai] Event {event_name} (rem={before_cnt}, dy={cam_dy:+.3f}) -> clicking #{cid_g} {cname} ({gx:.3f},{gy_adj:.3f})", flush=True)
        _req(f"{hud_url}/api/click_norm", {"nx": gx, "ny": gy_adj, "label": f"Event {event_name}: {cname}"})
        clicked_any = True
        time.sleep(0.35)

        # Check if remaining count decreased; for Marshall Plan / max-1-per-country events, always advance cand_idx!
        # Even for multi-point events, advancing across battlegrounds spreads influence cleanly and avoids loops.
        cand_idx += 1
    return clicked_any


def _resolve_unexpected_discard_prompt(hud_url: str, perceptor: ScreenPerceptor, frame: np.ndarray) -> bool:
    """Handle an unexpected US discard prompt (e.g. Blockade / Bear Trap / Quagmire) by picking a safe non-scoring card."""
    # Check if there's an explicit Decline / Forfeit / Continue button on the right first only if no cards to discard
    raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
    clean_cards = [c for c in _dedup_cards(raw_cards) if int(c["card_id"]) not in SCORING_CARD_IDS and int(c["card_id"]) != 6]
    if not clean_cards:
        # Click Decline / Continue / Glowing circle if no discardable card is available
        btn_items = ocr_roi(perceptor, frame, [0.66, 0.22, 0.99, 0.78])
        hit = next((cxy for t, _, cxy in btn_items if any(k in t.lower() for k in ("decline", "skip", "continue", "done", "cancel", "no"))), None)
        if hit is not None:
            _req(f"{hud_url}/api/click_norm", {"nx": hit[0], "ny": hit[1], "label": "Decline Discard"})
            time.sleep(0.85)
            return True
        if _has_glowing_right_circle(frame):
            _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Decline Discard Circle"})
            time.sleep(0.85)
            return True
        return False

    # Prefer discarding a 3+ Ops USSR/Neutral card (satisfies Blockade/Quagmire/Bear Trap), else first non-scoring card
    def _discard_rank(c: dict[str, Any]) -> tuple[int, int]:
        meta = CARDS_BY_ID.get(int(c["card_id"]), {})
        ops = int(meta.get("ops", 1))
        side_str = str(meta.get("side", "NEUTRAL")).upper()
        is_ussr = 1 if side_str == "USSR" else 0
        return (1 if ops >= 3 else 0, is_ussr)

    chosen = max(clean_cards, key=_discard_rank)
    cx, cy = float(chosen["click_norm"][0]), min(float(chosen["click_norm"][1]), 0.888)
    print(f"[vs_ai] Unexpected discard prompt -> discarding #{chosen['card_id']} ({chosen['name']})", flush=True)
    _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Discard {chosen['name']}"})
    time.sleep(0.55)
    f_after = _capture_raw(hud_url)
    if f_after is not None:
        r_items = ocr_roi(perceptor, f_after, [0.65, 0.22, 0.99, 0.75])
        btn = match_event_choice_button(r_items, "event_confirm_card")
        if btn is not None:
            _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Confirm {btn[0]}"})
            time.sleep(0.85)
        elif _has_glowing_right_circle(f_after):
            _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Confirm Discard Circle"})
            time.sleep(0.85)
    return True


def _resolve_unexpected_coup_or_realign(
    hud_url: str,
    perceptor: ScreenPerceptor,
    countries: dict[str, list[float]],
    initial_frame: np.ndarray | None = None,
    top_flat: str = "",
) -> bool:
    """Self-heal when Steam prompts 'Select Coup Country' / 'Select Realignment Country' / 'Select War Country'."""
    frame = initial_frame if initial_frame is not None else _capture_raw(hud_url)
    if frame is None:
        return False
    cam_dy = detect_camera_dy(frame)
    glow = find_glowing_countries(frame, countries)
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
        for cid in war_priority + stab2_glow + stab2_bgs + stab2_other + glow:
            if cid not in seen_w:
                seen_w.add(cid)
                cands.append(cid)
        max_tries = 12
    else:
        # Fallback battleground/common USSR targets if glow detection finds nothing
        fallback = [24, 25, 22, 29, 30, 36, 37, 71, 70, 10, 8, 7, 32, 33, 47, 55, 59, 75, 77]
        seen_c: set[int] = set()
        cands = []
        for cid in glow + fallback:
            if cid not in seen_c:
                seen_c.add(cid)
                cands.append(cid)
        max_tries = 10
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
        if "selectcoup" not in t2f and "selectrealign" not in t2f and "selectwar" not in t2f:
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
    return False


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
    tag = "mac" if sys.platform == "darwin" else "win"
    for cand in (ROOT / "configs" / f"steam_layout_{tag}.json", ROOT / "configs" / "steam_layout_win.json"):
        if cand.exists():
            with cand.open("r", encoding="utf-8") as f:
                return json.load(f)["countries"]
    raise FileNotFoundError("No calibrated steam_layout_*.json profile found")


def run_vs_steam_ai(hud_url: str, engine_url: str, max_steps: int = 800, profile_path: str | None = None) -> None:
    perceptor = ScreenPerceptor()
    _req(f"{hud_url}/api/dry_run", {"dry_run": False})

    countries: dict[str, list[float]] = _load_countries_profile(hud_url, profile_path)

    print(f"[vs_ai] Connected to HUD={hud_url} Engine={engine_url} — playing US (1573 Elo) vs Steam AI (USSR)!", flush=True)
    steps = 0
    waits = 0
    loop_idx = 0
    last_hud: dict[str, Any] = {}
    last_hud_key: tuple[int, int, str] = (-1, -1, "")
    last_read_log_key: tuple[int, int] | None = None

    while steps < max_steps:
        loop_idx += 1
        shadow = _req(f"{engine_url}/summary")
        frame = _capture_raw(hud_url)
        if frame is None:
            time.sleep(0.5)
            continue

        if shadow.get("is_terminal"):
            # Never trust a phantom shadow-only terminal state without verifying Steam is actually Game Over!
            full_lines = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
            scr_kind = classify_playdek_screen(full_lines)
            if scr_kind in ("game_over", "offline_game_list", "main_menu"):
                print(
                    f"[vs_ai] === GAME OVER (CONFIRMED ON STEAM) === {shadow.get('ending_reason')} | "
                    f"VP={shadow['vp']} | DEFCON={shadow['defcon']} | screen={scr_kind}",
                    flush=True,
                )
                break
            print(
                f"[vs_ai] Shadow hit phantom terminal ({shadow.get('ending_reason')}, VP={shadow['vp']}) while Steam is still {scr_kind} -> re-importing live Steam board!",
                flush=True,
            )
            try:
                import_live_steam_state(hud_url, engine_url)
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
        _sync_live_hud_scalars(engine_url, hud, shadow)

        # 0b. Ensure PLAYER HAND tab is selected (never accidentally scan/click cards in DISCARD or REMOVED!)
        if not is_player_hand_tab_active(frame):
            if has_center_card_preview(frame):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Discard Card Preview"})
                time.sleep(0.35)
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
                print(f"[vs_ai] Banner Continue -> clicking {cont_hit}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": cont_hit[0], "ny": cont_hit[1], "label": "Banner Continue"})
                waits = 0
                time.sleep(0.7)
                continue
            # Also handle Grain Sales ("Return It") and optional right-edge blue banners ("Done / Decline / Skip / Pass / End Turn")
            # Restrict x >= 0.87 so we never accidentally click Game Log tooltip text on the left side of this ROI!
            opt_hit = next(
                (
                    (t, cxy)
                    for t, _, cxy in cont_items
                    if float(cxy[0]) >= 0.87
                    and any(
                        k in re.sub(r"[^a-z]", "", t.lower())
                        for k in ("returnit", "returncard", "endturn", "decline", "nothanks")
                    )
                ),
                None,
            )
            if opt_hit is None and waits >= 2:
                opt_hit = next(
                    (
                        (t, cxy)
                        for t, _, cxy in cont_items
                        if float(cxy[0]) >= 0.87
                        and re.sub(r"[^a-z]", "", t.lower()) in ("done", "skip", "pass", "cancel", "no", "finish")
                    ),
                    None,
                )
            if opt_hit is not None:
                print(f"[vs_ai] Right-bottom action banner '{opt_hit[0]}' -> clicking {opt_hit[1]}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": opt_hit[1][0], "ny": opt_hit[1][1], "label": f"Banner {opt_hit[0]}"})
                waits = 0
                time.sleep(0.85)
                continue

        if (waits >= 3 and loop_idx % 3 == 0) or loop_idx % 12 == 0:
            full_lines = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
            scr_kind = classify_playdek_screen(full_lines)
            if scr_kind in ("game_over", "offline_game_list"):
                print(
                    f"[vs_ai] === STEAM GAME OVER DETECTED === T{shadow['turn']} AR{shadow['ar']} | "
                    f"VP={hud.get('vp', shadow['vp'])} | DEFCON={hud.get('defcon', shadow['defcon'])} | screen={scr_kind} | lines={full_lines[:10]}",
                    flush=True,
                )
                break

        # 2. Check Top status bar (widened ROI to catch full event instructions)
        top_items = ocr_roi(perceptor, frame, [0.24, 0.06, 0.76, 0.13])
        top_txt = " ".join(t.lower() for t, _, _ in top_items)
        top_flat = re.sub(r"[^a-z]", "", top_txt)

        if ("waiting" in top_txt or "waitingforopponent" in top_flat or "resolving" in top_txt) and not _has_glowing_right_circle(frame):
            waits += 1
            if waits >= 3 and waits % 3 == 0 and has_center_card_preview(frame):
                print("[vs_ai] Dismissing center opponent card preview -> clicking (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Dismiss Center Card"})
                time.sleep(0.85)
                continue
            if waits == 1 or waits % 8 == 0:
                print(f"[vs_ai] Waiting on Steam ('{top_txt}')...", flush=True)
            time.sleep(0.75)
            continue

        if "commit" in top_txt:
            print("[vs_ai] 'Commit Your Decision' -> clicking (0.960, 0.420)", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Commit Your Decision"})
            waits = 0
            time.sleep(0.8)
            continue

        # Self-heal if Steam is stuck on 'Select Coup / Realignment / War Country' while shadow moved past it
        if any(k in top_flat for k in ("selectcoup", "selectrealign", "attemptrealign", "selectwar")) and (
            shadow["decision_player"] != "US" or shadow["decision_type"] != "POINT_NODE" or shadow.get("waiting_for_die") is not None
        ):
            if _resolve_unexpected_coup_or_realign(hud_url, perceptor, countries, initial_frame=frame, top_flat=top_flat):
                waits = 0
                continue

        if any(k in top_flat for k in ("selectuse", "foroperations", "useforevent")) or "select use" in top_txt:
            if has_center_card_preview(frame):
                print("[vs_ai] Closing zoomed card preview before 'Select Use' floating card -> (0.500, 0.450)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Preview For Floating Card"})
                time.sleep(0.4)
                frame = _capture_raw(hud_url) or frame
            fx, fy = find_floating_event_card_xy(frame)
            if (
                hud.get("active_side") != "USSR"
                and shadow["decision_player"] == "US"
                and shadow["decision_type"] in ("SELECT_PLAY_MODE", "SELECT_OP_MODE", "CHOOSE_TIMING_BRANCH")
            ):
                cur_right_txt = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.76, 0.22, 0.99, 0.65]))
                if not any(k in cur_right_txt for k in ("influence", "coup", "realign", "space", "resolve")):
                    # If a Game Log tooltip popup is covering the floating card dock (e.g. from hovering bottom bar),
                    # click neutral empty ocean (0.12, 0.70) to dismiss the tooltip first!
                    if waits >= 1:
                        print("[vs_ai] Clearing possible Game Log tooltip covering floating card -> (0.120, 0.700)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.120, "ny": 0.700, "label": "Clear Tooltip"})
                        time.sleep(0.35)
                    print(f"[vs_ai] 'Select Use For Event/Ops Card' -> clicking floating card ({fx:.3f}, {fy:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": fx, "ny": fy, "label": "Open Floating Card"})
                    waits += 1
                    time.sleep(0.55)
                    continue
            else:
                # Opponent triggered a US free-Ops / Event prompt (e.g. USSR CIA Created*, Five Year Plan, Grain Sales, etc.)
                _resolve_unexpected_floating_ops(hud_url, perceptor, countries, fx, fy)
                waits = 0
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
                if m_kind == "view_hand":
                    # Remember revealed opponent cards (e.g. CIA Created* / Lone Gunman / Aldrich Ames)!
                    rev_cards = _dedup_cards([c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.08, 0.20, 0.92, 0.72])])
                    rev_ids = [int(c["card_id"]) for c in rev_cards if int(c["card_id"]) != 6]
                    if rev_ids:
                        _req(f"{engine_url}/sync_observed_hand", {"side": "USSR", "card_ids": rev_ids, "mark_known": True})
                        print(f"[vs_ai] Remembered USSR revealed hand ({len(rev_ids)} cards, mark_known=True): {[c['name'] for c in rev_cards if c['card_id'] != 6]}", flush=True)
                if m_kind in ("view_hand", "defcon_change", "turn_summary", "generic_summary", "scoring_result", "coup_result", "war_result", "realign_result", "space_result", "olympic_result", "summit_result", "trap_result"):
                    if has_center_card_preview(frame):
                        print(f"[vs_ai] Clearing center card preview covering modal '{m_kind}' -> clicking (0.500, 0.450)", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover {m_kind}"})
                        time.sleep(0.5)
                    mx, my = find_modal_confirm_xy(frame)
                    print(f"[vs_ai] Dismissing non-blocking modal '{m_kind}' -> clicking ({mx:.3f}, {my:.3f})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss {m_kind}"})
                    waits = 0
                    time.sleep(0.8)
                    continue

        # 3. Check if it is USSR's (Steam AI's) turn OR a USSR/TURN_CLEANUP die roll in our shadow engine!
        w_die = shadow.get("waiting_for_die")
        if w_die and (w_die.get("roll_type") == "TURN_CLEANUP" or w_die.get("actor") == "NONE"):
            rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": 1, "opp_die": 0})["record"]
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
            if _has_glowing_right_circle(frame) or waits >= 2:
                modal_items = ocr_roi(perceptor, frame, [0.10, 0.14, 0.92, 0.72])
                modal_lines = [t for t, _, _ in modal_items]
                modal_low = " ".join(t.lower() for t in modal_lines)
                modal_kind = classify_playdek_modal(modal_lines)

            if modal_kind in ("defcon_change", "view_hand", "turn_summary", "generic_summary"):
                print(f"[vs_ai] Dismissing USSR-side info modal '{modal_kind}' -> clicking (0.960, 0.420)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": f"Dismiss {modal_kind}"})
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
                    card_boxes = ocr_roi(perceptor, frame, [0.11, 0.31, 0.34, 0.50])
                    cm = _safe_match_card(" ".join(t for t, _, _ in card_boxes), min_score=0.65)
                    if cm:
                        modal_card_id = cm[0]
                    modal_mode = "space"
                    modal_die = count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                else:
                    card_boxes = ocr_roi(perceptor, frame, [0.11, 0.25, 0.35, 0.56])
                    cm = _safe_match_card(" ".join(t for t, _, _ in card_boxes), min_score=0.65)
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
                        modal_die, modal_opp_die = count_two_playdek_dice(frame)
                    elif modal_kind in ("olympic_result", "summit_result"):
                        modal_mode = "event"
                        modal_die, modal_opp_die = count_two_playdek_dice(frame)
                    else:
                        modal_mode = "event"
                        modal_die = count_playdek_die_pips(frame)

                    if modal_country_id is None:
                        mid_boxes = ocr_roi(perceptor, frame, [0.42, 0.25, 0.60, 0.36])
                        for t, _, _ in mid_boxes:
                            mc = match_country_name(t)
                            if mc is not None:
                                modal_country_id = mc
                                break

                # Never misattribute US's own just-played card modal (e.g. Captured Nazi Scientist Space Race, Korean War, etc.) to USSR!
                last_sel_side: str | None = None
                last_sel_cid: int | None = None
                for rec in reversed(shadow.get("history", [])[-5:]):
                    m_sel = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                    if m_sel:
                        last_sel_side = str(rec.get("side", ""))
                        last_sel_cid = int(m_sel.group(1))
                        break
                if last_sel_side == "US" and (
                    (modal_card_id is not None and modal_card_id == last_sel_cid)
                    or (modal_kind == "space_result" and hud.get("active_side") == "US")
                ):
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

                print(
                    f"[vs_ai] Observed USSR modal '{modal_kind}': card=#{modal_card_id}, country=#{modal_country_id}, die={modal_die}/{modal_opp_die}",
                    flush=True,
                )
                # Do NOT feed an AR >= 1 Coup/War/Realign/Space modal into shadow's HEADLINE phase!
                if (
                    shadow.get("phase") == "HEADLINE"
                    and modal_kind in ("coup_result", "realign_result", "space_result")
                    and (hud.get("ar") or 0) >= 1
                ):
                    print(f"[vs_ai] Shadow still in HEADLINE while Steam is AR{hud.get('ar')} -> advancing shadow past HEADLINE first", flush=True)
                    _fast_forward_shadow_ussr(engine_url)
                    shadow = _req(f"{engine_url}/summary")
                _sync_ussr_from_gamelog_lines(
                    engine_url,
                    modal_lines,
                    shadow,
                    modal_card_id=modal_card_id,
                    modal_mode=modal_mode,
                    modal_country_id=modal_country_id,
                    modal_die=modal_die,
                    modal_opp_die=modal_opp_die,
                )
                if has_center_card_preview(frame):
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": f"Uncover USSR {modal_kind}"})
                    time.sleep(0.5)
                mx, my = find_modal_confirm_xy(frame)
                _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": f"Dismiss USSR {modal_kind}"})
                waits = 0
                time.sleep(0.9)
                continue

            # Check if USSR's event actually interrupted US on Steam (e.g. Marshall Plan*, East European Unrest, Discard, Participate/Boycott, Wargames, Summit, Grain Sales)!
            if is_map_influence_prompt(top_txt):
                if _resolve_unexpected_map_prompt(hud_url, perceptor, countries, top_txt, initial_frame=frame):
                    waits = 0
                    continue
            if any(k in top_flat for k in ("discard", "reveal", "selectacardto", "chooseacard")):
                if _resolve_unexpected_discard_prompt(hud_url, perceptor, frame):
                    waits = 0
                    continue
            if any(k in modal_low for k in ("participate", "boycott")):
                btn = match_event_choice_button(modal_items, "olympic_participate")
                if btn is not None:
                    print(f"[vs_ai] USSR Olympic Games prompt -> clicking '{btn[0]}' at {btn[1]}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Olympic {btn[0]}"})
                    waits = 0
                    time.sleep(1.0)
                    continue
            if any(k in modal_low for k in ("end the game", "endgame")) and any(k in modal_low for k in ("continue", "decline")):
                cur_vp = int(hud["vp"]) if hud.get("vp") is not None else int(shadow.get("vp", 0))
                wg_key = "wargames_end" if cur_vp >= 7 else "wargames_continue"
                btn = match_event_choice_button(modal_items, wg_key)
                if btn is not None:
                    print(f"[vs_ai] Wargames choice (VP={cur_vp}) -> clicking '{btn[0]}' at {btn[1]}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Wargames {btn[0]}"})
                    waits = 0
                    time.sleep(1.0)
                    continue
            if any(k in modal_low for k in ("improve defcon", "degrade defcon", "no change")):
                cur_d = int(hud["defcon"]) if hud.get("defcon") is not None else int(shadow.get("defcon", 3))
                btn = match_event_choice_button(modal_items, f"defcon_{min(5, cur_d + 1)}", current_defcon=cur_d) or match_event_choice_button(modal_items, f"defcon_{cur_d}", current_defcon=cur_d)
                if btn is not None:
                    print(f"[vs_ai] Summit DEFCON choice -> clicking '{btn[0]}' at {btn[1]}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": btn[1][0], "ny": btn[1][1], "label": f"Summit {btn[0]}"})
                    waits = 0
                    time.sleep(1.0)
                    continue
            # Catch any unhandled US question prompt ("Play <Card>?", "Return It", etc.) during USSR/Headline wait
            if "?" in top_txt and waits >= 2:
                q_items = ocr_roi(perceptor, frame, [0.16, 0.20, 0.99, 0.78])
                q_btn = next(
                    (
                        (t, cxy)
                        for t, _, cxy in q_items
                        if "?" not in t and float(cxy[1]) >= 0.27
                        and any(k in re.sub(r"[^a-z]", "", t.lower()) for k in ("returnit", "decline", "no", "cancel", "continue", "done", "skip"))
                    ),
                    None,
                )
                if q_btn is not None:
                    print(f"[vs_ai] Question prompt '{top_txt}' -> clicking '{q_btn[0]}' at {q_btn[1]}", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": q_btn[1][0], "ny": q_btn[1][1], "label": f"Question {q_btn[0]}"})
                    waits = 0
                    time.sleep(0.9)
                    continue

            # No modal -> read USSR's Game Log entry for Steam's actual (turn, ar) AT MOST ONCE!
            live_turn = int(hud["turn"]) if hud.get("turn") else int(shadow["turn"])
            live_ar = int(hud["ar"]) if hud.get("ar") is not None else int(shadow["ar"])
            cur_log_key = (live_turn, live_ar)
            is_us_ready = any(k in top_flat for k in ("playyouraction", "selectacard", "chooseaheadline", "selectaheadline")) or (
                hud.get("active_side") == "US" and hud.get("ar") == shadow.get("ar") and hud.get("turn") == shadow.get("turn")
            )
            if last_read_log_key == cur_log_key:
                # We already opened & parsed this (turn, ar) Game Log — never repeatedly click the bottom Turn bar!
                print(f"[vs_ai] Already read Game Log for T{cur_log_key[0]} AR{cur_log_key[1]} -> fast-forwarding residual USSR steps", flush=True)
                _fast_forward_shadow_ussr(engine_url)
                waits = 0
                continue
            log_lines = _read_latest_ussr_gamelog(hud_url, perceptor, frame, cur_log_key[0], cur_log_key[1])
            if log_lines is None:
                if is_us_ready:
                    print(f"[vs_ai] Steam is already on US prompt ('{top_txt}') while shadow is on USSR -> fast-forwarding shadow USSR", flush=True)
                    _fast_forward_shadow_ussr(engine_url)
                    waits = 0
                    continue
                waits += 1
                if waits >= 3 and _has_glowing_right_circle(frame):
                    print("[vs_ai] USSR wait with glowing circle -> clicking (0.960, 0.420)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Dismiss USSR Wait Circle"})
                    waits = 0
                    time.sleep(0.85)
                    continue
                print(f"[vs_ai] Waiting for Steam AI to complete T{shadow['turn']} AR{shadow['ar']} (top='{top_txt}')...", flush=True)
                time.sleep(0.95)
                if waits >= 20:
                    print("[vs_ai] Timed out waiting for USSR Game Log tab. Stopping cleanly.", flush=True)
                    break
                continue

            last_read_log_key = cur_log_key
            print(f"[vs_ai] Read USSR Game Log (T{shadow['turn']} AR{shadow['ar']} {shadow['phase']}): {log_lines}", flush=True)
            ok = _sync_ussr_from_gamelog_lines(engine_url, log_lines, shadow)
            if ok:
                waits = 0
                time.sleep(0.35)
                continue
            _fast_forward_shadow_ussr(engine_url)
            waits = 0
            continue

        # 4. US Die Roll (Coup / Space / War / Realignment / Olympic / Summit / Trap)
        if shadow.get("waiting_for_die"):
            roll_info = shadow["waiting_for_die"]
            needs_two = bool(roll_info.get("needs_two_dice", False))

            # 4a. Fast 0.2ms Space Race path (no slow full-modal OCR over 45 lines of Space Race table text!)
            if roll_info.get("roll_type") == "SPACE_RACE":
                pip_val = count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                if pip_val is not None:
                    rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": pip_val, "opp_die": 0})["record"]
                    print(f"[vs_ai] US Space Race OpenCV die={pip_val} -> {rec['action_name']} (VP={rec['vp']})", flush=True)
                    mx, my = find_modal_confirm_xy(frame)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "US Space Continue"})
                    waits = 0
                    time.sleep(0.8)
                    continue
                if _has_glowing_right_circle(frame) or has_modal_confirm_circle(frame):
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

            # 4b. Fast 0.2ms single-die check for Coup / War / Trap (die face only appears in Result Summary, never in Preview!)
            if not needs_two:
                fast_pip = count_playdek_die_pips(frame)
                if fast_pip is not None:
                    rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(fast_pip), "opp_die": 0})["record"]
                    print(f"[vs_ai] US Fast OpenCV die={fast_pip} -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "US Die Continue"})
                    waits = 0
                    time.sleep(0.85)
                    continue

            # Only scan the compact right-hand die panel [0.58..0.92, 0.20..0.68] instead of the whole map!
            die_items = ocr_roi(perceptor, frame, [0.58, 0.20, 0.92, 0.68])
            die_texts = [t for t, _, _ in die_items]
            die_joined = " ".join(t.lower() for t in die_texts)
            die_flat = re.sub(r"[^a-z]", "", die_joined)

            if "resultpreview" in die_flat or "roll" in top_txt:
                print(f"[vs_ai] US Die Preview ({roll_info['roll_type']} {roll_info['target_country']}) -> Roll (0.960, 0.420)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Roll US Die"})
                waits = 0
                time.sleep(1.8)
                continue

            if any(k in die_flat for k in ("resultsummary", "success", "failed", "failure", "victory", "wins", "nochange", "escaped", "remains")):
                d1: int | None = None
                d2: int | None = None
                if needs_two:
                    d1, d2 = count_two_playdek_dice(frame)
                    if d1 is None or d2 is None:
                        parsed = parse_die_rolls_from_text(die_texts, needs_two_dice=True)
                        d1 = d1 or parsed.roller_die
                        d2 = d2 or parsed.opp_die
                    if d1 is None or d2 is None:
                        d1, d2 = (d1 or 4), (d2 or 3)
                else:
                    d1 = count_playdek_die_pips(frame)
                    if d1 is None:
                        parsed = parse_die_rolls_from_text(die_texts, needs_two_dice=False)
                        d1 = parsed.roller_die or (5 if "success" in die_joined or "victory" in die_joined else 2)
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": int(d1), "opp_die": int(d2 or 0)})["record"]
                print(f"[vs_ai] US Die={d1}/{d2 or 0} -> {rec['action_name']} (VP={rec['vp']}, DEFCON={rec['defcon']})", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "US Die Continue"})
                waits = 0
                time.sleep(0.85)
                continue

            # If Steam already moved past the die modal without showing it (e.g. fast auto-resolved event)
            if waits >= 3:
                d2_fb = 3 if needs_two else 0
                rec = _req(f"{engine_url}/commit_die_roll", {"roller_die": 3, "opp_die": d2_fb})["record"]
                print(f"[vs_ai] Die modal not shown after {waits} waits -> auto-committed fallback die ({rec['action_name']})", flush=True)
                waits = 0
                continue
            if _has_glowing_right_circle(frame):
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Roll/Dismiss Die Circle"})
                waits += 1
                time.sleep(1.4)
                continue
            waits += 1
            time.sleep(0.75)
            continue

        # 5. US Turn -> query 1573 Elo proposal and act!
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
                print("[vs_ai] Dismissing US Scoring modal -> clicking (0.960, 0.420)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Dismiss US Scoring"})
                waits = 0
                time.sleep(0.8)
                continue

        # Auto-sync US hand at start of any new turn
        if int(shadow.get("synced_turns", {}).get("US", 0)) < turn:
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
            clean_cards = _dedup_cards(raw_cards)
            dealt_ids = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]
            if len(dealt_ids) >= 6:
                _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": dealt_ids})
                print(f"[vs_ai] Auto-synced T{turn} US hand ({len(dealt_ids)} cards): {[c['name'] for c in clean_cards if c['card_id'] != 6]}", flush=True)
                prop = _req(f"{engine_url}/propose_action")["proposal"]
                if prop is None:
                    continue
                intent = prop["ui_intent"]
                rcid = int(prop.get("resolving_card_id", 0))

        # Drain phantom shadow-only US event sub-steps when Steam is clearly sitting on "Play Your Action Round" (card select)!
        # (e.g. shadow USSR fast-forwarded East European Unrest or Marshall Plan, creating phantom US PointNode/Branch/Discard steps.)
        if "playyouraction" in top_flat and (
            prop["ui_intent"] not in ("select_card",) or rcid != 0
        ):
            if waits < 2:
                waits += 1
                time.sleep(0.45)
                continue
            print(
                f"[vs_ai] Shadow-only phantom drain (Steam='Play Your Action Round'): {prop['action_name']} (rcid={rcid})",
                flush=True,
            )
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            continue

        # Execute US action by intent
        if intent == "country" and prop.get("target_country_id") is not None:
            # If Steam ALREADY moved past Headline (AR >= 1) while shadow is catching up on a pre-resolved Headline event
            # (e.g. Marshall Plan* resolved via _resolve_unexpected_map_prompt), commit in shadow only without clicking Steam!
            if prop.get("phase") == "HEADLINE" and ((hud.get("ar") or 0) >= 1 or "playyouraction" in top_flat):
                print(f"[vs_ai] Shadow-only Headline catch-up (Steam already AR{hud.get('ar')}): {prop['action_name']}", flush=True)
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                waits = 0
                continue
            if any(k in top_txt for k in ("commit", "waiting", "play your action")) or "playyouraction" in top_flat:
                waits += 1
                time.sleep(0.5)
                continue
            burst = 0
            cam_dy = detect_camera_dy(frame)
            prev_rem = int(shadow.get("remaining_steps", 0))
            while (
                prop is not None
                and prop["side"] == "US"
                and prop["ui_intent"] == "country"
                and prop.get("target_country_id") is not None
                and steps < max_steps
            ):
                cid = str(int(prop["target_country_id"]))
                nx, ny = countries[cid]
                ny_adj = max(0.09, min(0.768, ny + cam_dy))
                n_clicks = max(1, int(prop.get("click_count", 1)))
                print(
                    f"[vs_ai] [US T{turn} AR{prop['ar']}] {prop['action_name']} (x{n_clicks}, dy={cam_dy:+.3f}) -> ({nx:.3f},{ny_adj:.3f}) | US win {prop['us_win_prob']*100:.1f}%",
                    flush=True,
                )
                for _ in range(n_clicks):
                    _req(f"{hud_url}/api/click_norm", {"nx": nx, "ny": ny_adj, "label": prop["target_country_name"]})
                    if n_clicks > 1:
                        time.sleep(0.10)
                _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
                steps += 1
                burst += 1
                waits = 0
                sh_now = _req(f"{engine_url}/summary")
                cur_rem = int(sh_now.get("remaining_steps", 0))
                if sh_now.get("waiting_for_die") or sh_now.get("is_terminal") or sh_now["decision_player"] != "US":
                    break
                # Pause between Setup sub-phases (7 Western Europe -> Commit -> +2 US handicap)
                if sh_now.get("phase") == "SETUP" and cur_rem > prev_rem:
                    break
                prev_rem = cur_rem
                prop = _req(f"{engine_url}/propose_action")["proposal"]
                time.sleep(0.14 if int(prop.get("resolving_card_id", 0) if prop else 0) else 0.06)
            if burst > 0:
                time.sleep(0.65)
            continue

        if intent == "select_card" and prop.get("target_card_id") is not None:
            # Self-recovery when shadow expects normal AR SELECT_CARD (rcid==0) but Steam is prompting an event sub-step!
            if rcid == 0 and is_map_influence_prompt(top_txt):
                if _resolve_unexpected_map_prompt(hud_url, perceptor, countries, top_txt, initial_frame=frame):
                    waits = 0
                    continue
            if rcid == 0 and "discard" in top_txt:
                if _resolve_unexpected_discard_prompt(hud_url, perceptor, frame):
                    waits = 0
                    continue
            if not any(k in top_txt for k in ("play", "action", "headline", "select", "discard", "card", "choose", "return", "reveal")):
                waits += 1
                if waits >= 2 and (_has_glowing_right_circle(frame) or has_modal_confirm_circle(frame)):
                    mx, my = find_modal_confirm_xy(frame)
                    _req(f"{hud_url}/api/click_norm", {"nx": mx, "ny": my, "label": "Idle Auto-Continue"})
                    time.sleep(0.8)
                    continue
                time.sleep(0.55)
                if waits >= 16:
                    print(f"[vs_ai] Timed out waiting for US card prompt (top='{top_txt}'). Stopping.", flush=True)
                    break
                continue
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
            clean_cards = _dedup_cards(raw_cards)
            target_cid = int(prop["target_card_id"])
            hit = next((c for c in clean_cards if int(c["card_id"]) == target_cid), None)
            if hit is None:
                # Auto-resync US hand on card mismatch (e.g., after an unexpected discard event like Terrorism / Blockade)
                visible_ids = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]
                if rcid == 0 and len(visible_ids) >= 1 and waits == 0:
                    print(
                        f"[vs_ai] US Card #{target_cid} ({prop['target_card_name']}) missing from screen -> auto-resyncing hand ({len(visible_ids)} cards)!",
                        flush=True,
                    )
                    _req(f"{engine_url}/sync_observed_hand", {"side": "US", "card_ids": visible_ids})
                    waits += 1
                    time.sleep(0.3)
                    continue
                # Empty hand tray -> check for blue "Pass" banner (e.g. AR6 after UN Intervention + Blockade discard) or Turn-dealing animation!
                if len(clean_cards) == 0:
                    pass_items = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
                    pass_hit = next((cxy for t, _, cxy in pass_items if t.strip().lower() in ("pass", "end turn", "continue")), None)
                    if pass_hit is not None:
                        print(f"[vs_ai] Empty hand tray -> clicking right-bottom '{pass_items}' at {pass_hit}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": pass_hit[0], "ny": pass_hit[1], "label": "Empty-Hand Pass"})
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
            _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": prop["target_card_name"]})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            if rcid != 0:
                # In-event card selection (Blockade discard, UN Intervention, Bear Trap/Quagmire discard, Ask Not, etc.)
                time.sleep(0.55)
                f_ev = _capture_raw(hud_url)
                if f_ev is not None:
                    ev_right = ocr_roi(perceptor, f_ev, [0.65, 0.22, 0.99, 0.75])
                    ev_btn = match_event_choice_button(ev_right, "event_confirm_card")
                    if ev_btn is not None:
                        print(f"[vs_ai] In-event card confirm -> clicking '{ev_btn[0]}' at {ev_btn[1]}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": ev_btn[1][0], "ny": ev_btn[1][1], "label": f"EventConfirm {ev_btn[0]}"})
                        time.sleep(0.8)
                    elif _has_glowing_right_circle(f_ev):
                        _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "EventConfirm Circle"})
                        time.sleep(0.8)
            elif target_cid in SCORING_CARD_IDS and prop.get("phase") != "HEADLINE":
                time.sleep(0.55)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.850, "ny": 0.420, "label": "Play Scoring Card"})
                time.sleep(1.1)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Dismiss Own Scoring Modal"})
                time.sleep(0.9)
            elif prop.get("phase") == "HEADLINE":
                time.sleep(0.55)
                f_hl = _capture_raw(hud_url)
                hl_confirmed = False
                for _hl_try in range(2):
                    if f_hl is None:
                        break
                    hl_right = ocr_roi(perceptor, f_hl, [0.65, 0.22, 0.99, 0.65])
                    hl_btn = next((cxy for t, _, cxy in hl_right if t.strip().lower().startswith("headline")), None)
                    if hl_btn is not None:
                        _req(f"{hud_url}/api/click_norm", {"nx": hl_btn[0], "ny": hl_btn[1], "label": "Confirm Headline"})
                        time.sleep(2.0)
                        hl_confirmed = True
                        break
                    inf_btn = _match_right_button(hl_right, "play_mode_ops_influence")
                    if inf_btn is not None:
                        print(f"[vs_ai] Headline-vs-AR offset self-heal -> clicking '{inf_btn[0]}' at {inf_btn[1]}", flush=True)
                        _req(f"{hud_url}/api/click_norm", {"nx": inf_btn[1][0], "ny": inf_btn[1][1], "label": "AR Offset Self-Heal"})
                        time.sleep(0.6)
                        hl_confirmed = True
                        break
                    # Card click may not have popped the right menu yet -> click card once more
                    _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Retry {prop['target_card_name']}"})
                    time.sleep(0.55)
                    f_hl = _capture_raw(hud_url)
                if not hl_confirmed:
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.850, "ny": 0.420, "label": "Confirm Headline Fallback"})
                    time.sleep(2.0)
            else:
                time.sleep(0.45)
            continue

        if intent in ("play_mode", "op_mode"):
            sem = prop.get("semantic_button", "")
            btn = _match_right_button(right_items, sem)
            if btn is None:
                # If a blocking result modal (e.g. USSR Coup Result Summary) is covering the right panel, dismiss it first!
                rm_kind = classify_playdek_modal([t for t, _, _ in right_items])
                if rm_kind is not None and _has_glowing_right_circle(frame):
                    print(f"[vs_ai] Dismissing blocking modal '{rm_kind}' before US '{sem}' -> clicking (0.960, 0.420)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": f"Dismiss {rm_kind}"})
                    waits = 0
                    time.sleep(0.85)
                    continue
                if has_center_card_preview(frame):
                    print(f"[vs_ai] Closing zoomed card preview blocking US '{sem}' -> (0.500, 0.450)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.500, "ny": 0.450, "label": "Close Card Preview"})
                    waits += 1
                    time.sleep(0.45)
                    continue
                hist = shadow.get("history") or []
                reopened = False
                if waits < 2 and hud.get("active_side") != "USSR":
                    for rec in reversed(hist[-4:]):
                        m = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                        if m and rec.get("side") == "US":
                            cid_need = int(m.group(1))
                            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
                            hit = next((c for c in _dedup_cards(raw_cards) if int(c["card_id"]) == cid_need), None)
                            if hit is not None:
                                cx, cy = float(hit["click_norm"][0]), min(float(hit["click_norm"][1]), 0.888)
                                _req(f"{hud_url}/api/click_norm", {"nx": cx, "ny": cy, "label": f"Reopen {hit['name']}"})
                                time.sleep(0.45)
                                reopened = True
                            break
                if reopened:
                    waits += 1
                    continue
                waits += 1
                if waits >= 4:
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
                waits += 1
                if waits >= 4:
                    print(f"[vs_ai] Event choice '{sem}' not found (saw {[t for t, _, _ in choice_items[:12]]}). Pausing.", flush=True)
                    break
                time.sleep(0.55)
                continue
            btext, bxy = btn
            print(f"[vs_ai] [US T{turn} AR{prop['ar']}] Event Choice {prop['action_name']} -> '{btext}' {bxy}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": bxy[0], "ny": bxy[1], "label": f"Choice: {btext}"})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.75)
            continue

        if intent == "confirm_done":
            done_items = ocr_roi(perceptor, frame, [0.75, 0.65, 0.99, 0.79])
            done_hit = next(
                (cxy for t, _, cxy in done_items if any(k in t.lower() for k in ("done", "decline", "skip", "pass", "cancel", "continue"))),
                None,
            )
            tx, ty = done_hit if done_hit is not None else (0.960, 0.420)
            print(f"[vs_ai] [US T{turn} AR{prop['ar']}] Confirm Done -> ({tx:.3f},{ty:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": tx, "ny": ty, "label": "Confirm Done"})
            _req(f"{engine_url}/commit_action", {"flat_action_id": prop["flat_action_id"]})
            steps += 1
            waits = 0
            time.sleep(0.65)
            continue

        print(f"[vs_ai] Unhandled US intent '{intent}' ({prop['action_name']}). Pausing.", flush=True)
        break

    print(f"[vs_ai] Finished ({steps} US actions executed).", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Play US (1573 Elo) vs Steam built-in USSR AI")
    p.add_argument("--hud-url", default="http://127.0.0.1:8770")
    p.add_argument("--engine-url", default="http://127.0.0.1:8771")
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--profile", type=str, default=None, help="Optional explicit steam_layout_*.json path")
    args = p.parse_args()
    run_vs_steam_ai(args.hud_url, args.engine_url, max_steps=args.max_steps, profile_path=args.profile)


if __name__ == "__main__":
    main()
