#!/usr/bin/env python3
"""Autonomous Playdek Steam Twilight Struggle Pass & Play driver loop.

Talks directly to a running `scripts/steam_passplay.py` server (default http://127.0.0.1:8770),
recognizes all Playdek Steam UI chrome (Commit Your Decision, round/DEFCON Continue banners,
Pass & Play handoff curtains, Headline confirmation buttons, floating Event-First card prompts,
action-mode right-hand buttons, and deduplicated hand-tray cards), and drives continuous AI-vs-AI
self-play without manual intervention.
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

from alpha_struggle.steam_bridge.perception import ScreenPerceptor, match_card_title, parse_die_rolls_from_text
from alpha_struggle.steam_bridge.playdek_ui import (
    classify_playdek_modal,
    count_two_playdek_dice,
    find_floating_event_card_xy,
    match_event_choice_button,
)


def _req(base_url: str, path: str, body: dict[str, Any] | None = None, method: str = "POST") -> Any:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            print(f"[auto_play] HTTP retry {attempt + 1}/4 for {path}: {exc}", flush=True)
            time.sleep(1.5)
    assert last_exc is not None
    raise last_exc


def _get_raw_frame(base_url: str) -> np.ndarray | None:
    _req(base_url, "/api/capture")
    url = f"{base_url.rstrip('/')}/api/raw_frame.jpg"
    with urllib.request.urlopen(url, timeout=15) as resp:
        raw = resp.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _ocr_roi(perceptor: ScreenPerceptor, frame: np.ndarray, roi: list[float]) -> list[tuple[str, float, list[float]]]:
    boxes = perceptor.ocr_roi(frame, roi)
    return [(b.text.strip(), float(b.score), [round(float(b.center_norm[0]), 4), round(float(b.center_norm[1]), 4)]) for b in boxes]


def _count_playdek_die_pips(frame: np.ndarray, roi: tuple[float, float, float, float] = (0.730, 0.428, 0.810, 0.530)) -> int | None:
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


def _get_screen_side(frame: np.ndarray) -> str | None:
    """Fast ~0.05ms detection of active screen perspective ('US' = blue PLAYER HAND tab, 'USSR' = red)."""
    h, w = frame.shape[:2]
    tab = frame[int(0.785 * h) : int(0.815 * h), int(0.06 * w) : int(0.21 * w)]
    if tab.size == 0:
        return None
    b, _g, r = tab.mean(axis=(0, 1))
    if b > r + 25.0:
        return "US"
    if r > b + 25.0:
        return "USSR"
    return None


# Only countries off-screen even in the top-aligned full map need a subview toggle (currently none needed for Early War Europe/Asia/ME).
CAMERA_SUBVIEW_COUNTRIES: dict[int, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = {}


def _has_colored_continue_btn(frame: np.ndarray) -> bool:
    """Fast ~0.1ms pixel check for Playdek's bright crimson-red / royal-blue Continue/Done/Pass button at [0.86..0.98, 0.705..0.740].

    Specifically checks red/blue Hue ranges so Australia's orange/tan landmass (H≈20) never false-triggers!
    """
    h, w = frame.shape[:2]
    crop = frame[int(0.705 * h) : int(0.740 * h), int(0.86 * w) : int(0.98 * w)]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_blue = (H >= 96) & (H <= 128) & (S > 110) & (V > 90)
    is_red = ((H <= 8) | (H >= 168)) & (S > 120) & (V > 90)
    rb_frac = float((is_blue | is_red).mean())
    return rb_frac > 0.22


def _has_dark_handoff_bar(frame: np.ndarray) -> bool:
    """Fast ~0.1ms pixel check for the dark '(Click to continue)' bar at [0.32..0.68, 0.88..0.94]."""
    h, w = frame.shape[:2]
    crop = frame[int(0.88 * h) : int(0.94 * h), int(0.32 * w) : int(0.68 * w)]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Black banner with crisp white text: mostly very dark (<35) plus some bright white pixels (>200)
    dark_frac = float((gray < 35).mean())
    bright_frac = float((gray > 190).mean())
    return dark_frac > 0.55 and bright_frac > 0.03


def _has_glowing_right_circle(frame: np.ndarray) -> bool:
    """Fast ~0.1ms pixel check for the glowing Commit / Roll / Checkmark circle at (0.960, 0.420)."""
    h, w = frame.shape[:2]
    crop = frame[int(0.37 * h) : int(0.47 * h), int(0.92 * w) : int(0.99 * w)]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # White-gold glow halo around the circular action button.
    # Reject solid monochrome white card popups (e.g. an unclosed right-edge Red Scare/Purge effect
    # tooltip at [0.84..0.99, 0.23..0.58] where bright_frac > 0.65 and sat_frac < 0.08!).
    bright_frac = float((hsv[:, :, 2] > 215).mean())
    sat_frac = float((hsv[:, :, 1] > 70).mean())
    if bright_frac > 0.65 and sat_frac < 0.08:
        return False
    return bright_frac > 0.12


def _has_right_action_menu(frame: np.ndarray) -> bool:
    """Fast ~0.1ms OCR pre-filter for Playdek's right-hand panel at [0.72..0.98, 0.26..0.58].

    NOTE: Coarse pre-filter only (Asia/China red map pixels trigger saturation > 95 on a bare map).
    NEVER use this return value as proof that the right-side action menu is open; verify via OCR!
    """
    h, w = frame.shape[:2]
    crop = frame[int(0.26 * h) : int(0.58 * h), int(0.72 * w) : int(0.98 * w)]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Either saturated blue/red action bars OR the grey Result Summary panel
    return float((hsv[:, :, 1] > 95).mean()) > 0.18 or float((hsv[:, :, 2] < 120).mean()) > 0.45


SCORING_CARD_IDS = {1, 2, 3, 37, 38, 79, 81}  # Asia, Europe, ME, CA, SEA (#38), Africa, SA Scoring


def _dedup_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse multi-line OCR duplicates sharing the same horizontal card slot (|dx| < 0.04).

    When two candidates share a slot within 0.03 match_score (e.g. "THE CHINA CARD*" vs
    "NIXON PLAYS THE CHINA CARD*"), prefer the candidate covering more OCR text.
    """
    groups: list[list[dict[str, Any]]] = []
    for c in sorted(cards, key=lambda item: float(item["click_norm"][0])):
        cx = float(c["click_norm"][0])
        placed = False
        for grp in groups:
            grp_cx = sum(float(g["click_norm"][0]) for g in grp) / len(grp)
            if abs(cx - grp_cx) < 0.04:
                grp.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])

    best_by_slot: list[dict[str, Any]] = []
    for grp in groups:
        top_score = max(float(item["match_score"]) for item in grp)
        near_top = [item for item in grp if float(item["match_score"]) >= top_score - 0.03]
        winner = max(
            near_top,
            key=lambda item: (
                len(re.sub(r"[^a-z0-9]", "", str(item.get("ocr_text") or item.get("name") or "").lower())),
                float(item["match_score"]),
            ),
        )
        best_by_slot.append(winner)
    best_by_slot.sort(key=lambda item: float(item["click_norm"][0]))
    return best_by_slot


def _match_right_button(items: list[tuple[str, float, list[float]]], semantic_key: str) -> tuple[str, list[float]] | None:
    patterns: dict[str, tuple[str, ...]] = {
        "play_mode_event": ("resolve event first", "play event", "trigger event", "event"),
        "play_mode_event_first": ("resolve event first", "event first"),
        "play_mode_ops_first": ("place influence", "place lnfluence", "conduct operations", "ops first"),
        "play_mode_ops_influence": ("place influence", "place lnfluence", "lnfluence", "nfluence", "conduct operations", "operations"),
        "play_mode_ops_realign": ("realignment", "realign"),
        "play_mode_ops_coup": ("coup attempt", "coup"),
        "play_mode_space": ("space race", "space"),
        "op_mode_influence": ("place influence", "place lnfluence", "influence", "lnfluence", "nfluence", "conduct operations", "operations"),
        "op_mode_realign": ("realignment", "realign"),
        "op_mode_coup": ("coup attempt", "coup"),
        "play_mode_discard": ("discard",),
    }
    wanted = patterns.get(semantic_key, ())
    for kw in wanted:
        kw_flat = kw.replace(" ", "")
        for text, conf, cxy in items:
            if float(cxy[0]) < 0.76:
                continue
            tl = text.lower()
            tflat = re.sub(r"[^a-z0-9]", "", tl)
            if any(
                bad in tflat
                for bad in (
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
                    "add1",
                    "add2",
                    "add3",
                    "add4",
                )
            ):
                continue
            if kw in tl or kw_flat in tflat:
                return text, cxy
    return None


def _load_countries_profile(base_url: str, profile_path: str | None = None) -> dict[str, list[float]]:
    if profile_path:
        with Path(profile_path).open("r", encoding="utf-8") as f:
            return json.load(f)["countries"]
    try:
        st = _req(base_url, "/api/state", method="GET")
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


def run_autopilot(base_url: str, max_actions: int = 80, step_delay: float = 0.12, profile_path: str | None = None) -> None:
    perceptor = ScreenPerceptor()
    # Ensure armed mode
    _req(base_url, "/api/dry_run", {"dry_run": False})

    countries: dict[str, list[float]] = _load_countries_profile(base_url, profile_path)

    actions_taken = 0
    consecutive_waits = 0
    t_start = time.perf_counter()

    print(
        f"[auto_play] Connected to {base_url}, starting TURBO Playdek self-play (max_actions={max_actions}, step_delay={step_delay}s)...",
        flush=True,
    )

    while actions_taken < max_actions:
        state = _req(base_url, "/api/state", method="GET")
        shadow = state["shadow"]
        if shadow.get("is_terminal"):
            elapsed = time.perf_counter() - t_start
            print(
                f"[auto_play] GAME OVER: {shadow.get('ending_reason')} (VP={shadow.get('vp')}, DEFCON={shadow.get('defcon')}, {actions_taken} actions in {elapsed:.1f}s)",
                flush=True,
            )
            break

        frame = _get_raw_frame(base_url)
        if frame is None:
            print("[auto_play] Failed to capture frame, retrying...", flush=True)
            time.sleep(0.5)
            continue

        # 1. Fast pixel prefilter -> Pass & Play Handoff Curtain ("(Click to continue)")
        if _has_dark_handoff_bar(frame):
            handoff_items = _ocr_roi(perceptor, frame, [0.25, 0.85, 0.75, 0.97])
            handoff_txt = " ".join(t.lower() for t, _, _ in handoff_items)
            if "click to continue" in handoff_txt or "clicktocontinue" in handoff_txt.replace(" ", ""):
                print("[auto_play] Handoff curtain -> clicking center (0.50, 0.50)", flush=True)
                _req(base_url, "/api/click_norm", {"nx": 0.50, "ny": 0.50, "label": "Handoff Continue"})
                consecutive_waits = 0
                time.sleep(1.1)
                continue

        # 2. Check Right-Bottom "Continue" banner button (fast prefilter, plus unconditional check whenever waiting!)
        if _has_colored_continue_btn(frame) or consecutive_waits >= 1:
            cont_items = _ocr_roi(perceptor, frame, [0.82, 0.67, 0.99, 0.78])
            cont_hit = next((cxy for t, _, cxy in cont_items if "continue" in t.lower()), None)
            if cont_hit is not None:
                if shadow.get("waiting_for_die"):
                    roll_info = shadow["waiting_for_die"]
                    die_items = _ocr_roi(perceptor, frame, [0.18, 0.20, 0.82, 0.75])
                    die_texts = [t for t, _, _ in die_items]
                    reading = parse_die_rolls_from_text(die_texts, needs_two_dice=roll_info["needs_two_dice"])
                    if not reading.needs_human_assist and reading.roller_die is not None:
                        rec = _req(base_url, "/api/commit_die", {"roller_die": reading.roller_die, "opp_die": reading.opp_die or 0})
                        print(f"[auto_play] Auto-read die roll: {rec}", flush=True)
                    else:
                        print(f"[auto_play] Die roll popup detected ({roll_info}) OCR={die_texts} -> pausing", flush=True)
                        break
                print(f"[auto_play] Banner Continue -> clicking {cont_hit}", flush=True)
                _req(base_url, "/api/click_norm", {"nx": cont_hit[0], "ny": cont_hit[1], "label": "Banner Continue"})
                consecutive_waits = 0
                time.sleep(0.65)
                continue

        # 3. Check top status bar ("Commit Your Decision", "Waiting for Opponent", "Select Use For Event Card")
        top_items = _ocr_roi(perceptor, frame, [0.24, 0.06, 0.76, 0.13])
        top_txt = " ".join(t.lower() for t, _, _ in top_items)

        if "waiting for opponent" in top_txt or "resolving" in top_txt:
            consecutive_waits += 1
            time.sleep(0.45)
            if consecutive_waits > 20:
                print("[auto_play] Waited too long, stopping cleanly.", flush=True)
                break
            continue

        if "commit" in top_txt:
            print("[auto_play] 'Commit Your Decision' -> clicking (0.960, 0.420)", flush=True)
            _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Commit Your Decision"})
            consecutive_waits = 0
            time.sleep(0.75)
            continue

        if "select use" in top_txt or "selectuse" in top_txt.replace(" ", ""):
            fx, fy = find_floating_event_card_xy(frame)
            print(f"[auto_play] 'Select Use For Event/Ops Card' -> opening floating card ({fx:.3f}, {fy:.3f})", flush=True)
            _req(base_url, "/api/click_norm", {"nx": fx, "ny": fy, "label": "Open Floating Event Card"})
            consecutive_waits = 0
            time.sleep(0.45)
            continue

        # 4. Check right-side menu ONLY when needed (Headline confirm, Result/Scoring Summary modal, or play_mode/op_mode)
        prop = state.get("proposal")
        intent = prop["ui_intent"] if prop else ""
        right_items: list[tuple[str, float, list[float]]] = []
        is_clean_card_prompt = intent == "select_card" and int(prop.get("resolving_card_id", 0) if prop else 0) == 0 and any(k in top_txt for k in ("play your action", "select a card"))
        if intent in ("play_mode", "op_mode", "branch", "defcon", "region") or (not is_clean_card_prompt and (_has_glowing_right_circle(frame) or _has_right_action_menu(frame))):
            right_items = _ocr_roi(perceptor, frame, [0.65, 0.22, 0.99, 0.72])
            right_joined = " ".join(t.lower() for t, _, _ in right_items)
            hl_btn = next(((t, cxy) for t, _, cxy in right_items if t.strip().lower().startswith("headline")), None)
            if hl_btn is not None:
                print(f"[auto_play] Clicking Headline confirm '{hl_btn[0]}' at {hl_btn[1]}", flush=True)
                _req(base_url, "/api/click_norm", {"nx": hl_btn[1][0], "ny": hl_btn[1][1], "label": hl_btn[0]})
                consecutive_waits = 0
                time.sleep(2.6)
                continue

            if not shadow.get("waiting_for_die") and (
                classify_playdek_modal([t for t, _, _ in right_items]) is not None
                or "result summary" in right_joined
                or "resultsummary" in right_joined.replace(" ", "")
                or "summary" in right_joined
                or "total points" in right_joined
                or "totalpoints" in right_joined.replace(" ", "")
                or "success!" in right_joined
                or "failed!" in right_joined
                or "failure" in right_joined
                or "space shuttle" in right_joined
                or "space station" in right_joined
            ):
                mid_card = _ocr_roi(perceptor, frame, [0.35, 0.12, 0.65, 0.22])
                mid_card_txt = " ".join(t.lower() for t, _, _ in mid_card)
                # Don't treat the center scoring card inside SCORING REGION as a stray preview
                is_scoring_modal = "total points" in right_joined or "totalpoints" in right_joined.replace(" ", "")
                if not is_scoring_modal and any(k in mid_card_txt for k in ("early war", "mid war", "late war")):
                    print("[auto_play] Closing card preview over Summary -> clicking (0.50, 0.50)", flush=True)
                    _req(base_url, "/api/click_norm", {"nx": 0.50, "ny": 0.50, "label": "Close card preview"})
                    time.sleep(0.35)
                    continue
                print("[auto_play] Dismissing Summary / Scoring / Space / Event modal -> clicking (0.960, 0.420)", flush=True)
                _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Dismiss Summary/Scoring/Space Modal"})
                consecutive_waits = 0
                time.sleep(0.75)
                continue

        # 5. Check if shadow engine is waiting for a die roll (e.g. Coup / Space / Realignment / War / Turn Cleanup)
        if shadow.get("waiting_for_die"):
            roll_info = shadow["waiting_for_die"]
            if roll_info.get("roll_type") == "TURN_CLEANUP" or roll_info.get("actor") == "NONE":
                rec = _req(base_url, "/api/commit_die", {"roller_die": 1, "opp_die": 0})
                print(f"[auto_play] Auto-advanced end-of-turn cleanup -> {rec}", flush=True)
                consecutive_waits = 0
                time.sleep(0.5)
                continue
            die_items = _ocr_roi(perceptor, frame, [0.12, 0.14, 0.90, 0.72])
            die_texts = [t for t, _, _ in die_items]
            die_joined = " ".join(t.lower() for t in die_texts)

            # 5a. Space Race dialog: roll if preview circle is glowing, else read result die at (0.838..0.892, 0.585..0.656)
            if roll_info.get("roll_type") == "SPACE_RACE" or "space race" in die_joined:
                if "success" in die_joined or "failure" in die_joined or "failed" in die_joined:
                    pip_val = _count_playdek_die_pips(frame, roi=(0.838, 0.585, 0.892, 0.656))
                    if pip_val is not None:
                        rec = _req(base_url, "/api/commit_die", {"roller_die": pip_val, "opp_die": 0})
                        print(f"[auto_play] OpenCV Space Race die={pip_val} -> {rec['record']['action_name']} (VP={rec['record']['vp']})", flush=True)
                        _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Space Race Continue"})
                        consecutive_waits = 0
                        time.sleep(0.85)
                        continue
                if _has_glowing_right_circle(frame):
                    print("[auto_play] Space Race Die Preview -> clicking Roll (0.960, 0.420)", flush=True)
                    _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Roll Space Race Die"})
                    consecutive_waits = 0
                    time.sleep(1.8)
                    continue
                print("[auto_play] Waiting for Space Race die roll animation...", flush=True)
                time.sleep(0.7)
                continue

            if "result preview" in die_joined or "resultpreview" in die_joined.replace(" ", ""):
                print(f"[auto_play] Die Preview ({roll_info['roll_type']} {roll_info['target_country']}) -> Roll (0.960, 0.420)", flush=True)
                _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Roll Die"})
                consecutive_waits = 0
                time.sleep(1.8)
                continue

            if "result summary" in die_joined or "resultsummary" in die_joined.replace(" ", "") or "success" in die_joined or "failed" in die_joined or "failure" in die_joined:
                if roll_info["needs_two_dice"]:
                    d1, d2 = count_two_playdek_dice(frame)
                    if d1 is not None and d2 is not None:
                        rec = _req(base_url, "/api/commit_die", {"roller_die": d1, "opp_die": d2})
                        print(f"[auto_play] OpenCV 2-dice={d1}/{d2} -> {rec['record']['action_name']} (VP={rec['record']['vp']}, DEFCON={rec['record']['defcon']})", flush=True)
                        _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Die Result Continue"})
                        consecutive_waits = 0
                        time.sleep(0.85)
                        continue
                else:
                    pip_val = _count_playdek_die_pips(frame)
                    if pip_val is not None:
                        rec = _req(base_url, "/api/commit_die", {"roller_die": pip_val, "opp_die": 0})
                        print(f"[auto_play] OpenCV die={pip_val} -> {rec['record']['action_name']} (VP={rec['record']['vp']}, DEFCON={rec['record']['defcon']})", flush=True)
                        _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Die Result Continue"})
                        consecutive_waits = 0
                        time.sleep(0.85)
                        continue

            reading = parse_die_rolls_from_text(die_texts, needs_two_dice=roll_info["needs_two_dice"])
            if not reading.needs_human_assist and reading.roller_die is not None:
                rec = _req(base_url, "/api/commit_die", {"roller_die": reading.roller_die, "opp_die": reading.opp_die or 0})
                print(f"[auto_play] Text die roll -> {rec['record']['action_name']}", flush=True)
                _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Die Continue"})
                time.sleep(0.8)
                continue

            print(f"[auto_play] Waiting for Steam die roll ({roll_info}); OCR={die_texts[:10]}. Pausing.", flush=True)
            break

        if prop is None:
            print("[auto_play] No proposal available. Stopping.", flush=True)
            break

        side = prop["side"]
        turn = int(prop["turn"])

        # 6. STRICT SCREEN-SIDE LOCK: never click on USSR's red screen when shadow engine expects US (or vice versa)!
        # This eliminates 100% of cross-side desyncs on opponent-triggered events (e.g. East European Unrest, Blockade).
        screen_side = _get_screen_side(frame)
        if screen_side is not None and screen_side != side:
            if _has_glowing_right_circle(frame):
                print(f"[auto_play] Screen is {screen_side} while shadow expects {side} -> clicking glowing Commit/Checkmark (0.960, 0.420)", flush=True)
                _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": f"Commit {screen_side} before handoff to {side}"})
                consecutive_waits = 0
                time.sleep(0.9)
                continue
            consecutive_waits += 1
            print(f"[auto_play] Waiting for handoff from {screen_side} -> {side} (top='{top_txt}')...", flush=True)
            time.sleep(0.6)
            if consecutive_waits >= 16:
                print(f"[auto_play] Timed out waiting for handoff {screen_side} -> {side}. Stopping cleanly.", flush=True)
                break
            continue

        # 7. Sync hand automatically if a new turn started for `side`
        if int(shadow.get("synced_turns", {}).get(side, 0)) < turn:
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
            clean_cards = _dedup_cards(raw_cards)
            dealt_ids = [int(c["card_id"]) for c in clean_cards if int(c["card_id"]) != 6]
            if len(dealt_ids) >= 6:
                spec = ",".join(str(x) for x in dealt_ids)
                _req(base_url, "/api/sync_hand_manual", {"side": side, "spec": spec})
                print(f"[auto_play] Auto-synced T{turn} {side} hand ({len(dealt_ids)} cards)", flush=True)
                state = _req(base_url, "/api/state", method="GET")
                prop = state.get("proposal")
                if prop is None:
                    continue
                intent = prop["ui_intent"]

        # 8. Execute proposal by UI intent (with TURBO BURST for consecutive POINT_NODE country clicks!)
        if intent == "country" and prop.get("target_country_id") is not None:
            # Never click countries while a handoff/commit/wait banner is transitioning
            if any(k in top_txt for k in ("commit", "waiting", "play your action")):
                time.sleep(0.5)
                continue
            burst_count = 0
            while (
                prop is not None
                and prop.get("ui_intent") == "country"
                and prop.get("side") == side
                and prop.get("target_country_id") is not None
                and actions_taken < max_actions
            ):
                cid_int = int(prop["target_country_id"])
                if cid_int in CAMERA_SUBVIEW_COUNTRIES:
                    cam_in, sub_xy, cam_out = CAMERA_SUBVIEW_COUNTRIES[cid_int]
                    _req(base_url, "/api/click_norm", {"nx": cam_in[0], "ny": cam_in[1], "label": "Region Camera"})
                    time.sleep(0.5)
                    _req(base_url, "/api/click_norm", {"nx": sub_xy[0], "ny": sub_xy[1], "label": f"Country: {prop['target_country_name']}"})
                    time.sleep(0.35)
                    _req(base_url, "/api/click_norm", {"nx": cam_out[0], "ny": cam_out[1], "label": "Full Map Camera"})
                    time.sleep(0.5)
                else:
                    nx, ny = countries[str(cid_int)]
                    elapsed = time.perf_counter() - t_start
                    rate = (actions_taken + 1) / max(elapsed, 0.1) * 60.0
                    print(
                        f"[auto_play] [{side} T{turn} AR{prop['ar']}] {prop['action_name']} ({nx:.3f},{ny:.3f}) | US {prop['us_win_prob']*100:.1f}% | {rate:.1f} act/min",
                        flush=True,
                    )
                    _req(base_url, "/api/click_norm", {"nx": nx, "ny": ny, "label": f"Country: {prop['target_country_name']}"})
                _req(base_url, "/api/commit_manual")
                actions_taken += 1
                burst_count += 1
                consecutive_waits = 0
                # Immediately query next state WITHOUT capturing/OCRing between consecutive country placements!
                state = _req(base_url, "/api/state", method="GET")
                shadow = state["shadow"]
                if shadow.get("waiting_for_die") or shadow.get("is_terminal"):
                    break
                prop = state.get("proposal")
                if step_delay > 0:
                    time.sleep(step_delay)
            if burst_count > 0:
                # Give Playdek enough time to display 'Commit Your Decision' before next loop (crucial when side flips!)
                time.sleep(0.65)
            continue

        if intent == "select_card" and prop.get("target_card_id") is not None:
            if not any(k in top_txt for k in ("play", "action", "headline", "select", "discard", "card", "choose")):
                consecutive_waits += 1
                print(f"[auto_play] Waiting for card prompt (top='{top_txt}')...", flush=True)
                # Idle auto-continue fallback: if a glowing checkmark/continue sits at (0.960, 0.420), click it!
                if consecutive_waits >= 2 and _has_glowing_right_circle(frame):
                    print("[auto_play] Idle auto-continue -> clicking glowing circle (0.960, 0.420)", flush=True)
                    _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "Idle Auto-Continue"})
                    time.sleep(0.8)
                    continue
                time.sleep(0.55)
                if consecutive_waits >= 16:
                    print(f"[auto_play] Timed out waiting for card prompt (top='{top_txt}'). Stopping.", flush=True)
                    break
                continue
            raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
            clean_cards = _dedup_cards(raw_cards)
            target_cid = int(prop["target_card_id"])
            hit = next((c for c in clean_cards if int(c["card_id"]) == target_cid), None)
            if hit is None:
                print(f"[auto_play] Card #{target_cid} ({prop['target_card_name']}) not in hand! Saw: {[c['name'] for c in clean_cards]}", flush=True)
                consecutive_waits += 1
                if consecutive_waits >= 4:
                    break
                time.sleep(0.6)
                continue
            cx, cy = hit["click_norm"]
            # Clamp y <= 0.890 so Scoring Cards ("EUROPE SCORING" below "MAY NOT BE HELD") never hit the Game Log bar!
            cy = min(float(cy), 0.888)
            elapsed = time.perf_counter() - t_start
            rate = (actions_taken + 1) / max(elapsed, 0.1) * 60.0
            print(
                f"[auto_play] [{side} T{turn} AR{prop['ar']}] {prop['action_name']} ({cx:.3f},{cy:.3f}) | US {prop['us_win_prob']*100:.1f}% | {rate:.1f} act/min",
                flush=True,
            )
            _req(base_url, "/api/click_norm", {"nx": cx, "ny": cy, "label": f"Card: {prop['target_card_name']}"})
            _req(base_url, "/api/commit_manual")
            actions_taken += 1
            consecutive_waits = 0
            rcid = int(prop.get("resolving_card_id", 0))
            if rcid != 0:
                time.sleep(0.55)
                f_ev = _get_raw_frame(base_url)
                if f_ev is not None:
                    ev_right = _ocr_roi(perceptor, f_ev, [0.65, 0.22, 0.99, 0.75])
                    ev_btn = match_event_choice_button(ev_right, "event_confirm_card")
                    if ev_btn is not None:
                        print(f"[auto_play] In-event card confirm -> '{ev_btn[0]}' at {ev_btn[1]}", flush=True)
                        _req(base_url, "/api/click_norm", {"nx": ev_btn[1][0], "ny": ev_btn[1][1], "label": f"EventConfirm {ev_btn[0]}"})
                        time.sleep(0.8)
                    elif _has_glowing_right_circle(f_ev):
                        _req(base_url, "/api/click_norm", {"nx": 0.960, "ny": 0.420, "label": "EventConfirm Circle"})
                        time.sleep(0.8)
            # Scoring cards auto-resolve in ts_engine on SelectCard, but Playdek requires clicking the right-side "Play <Region> Scoring" button at (0.850, 0.420)!
            elif target_cid in SCORING_CARD_IDS and prop.get("phase") != "HEADLINE":
                time.sleep(0.55)
                print(f"[auto_play] Auto-confirming Scoring Card #{target_cid} at (0.850, 0.420)", flush=True)
                _req(base_url, "/api/click_norm", {"nx": 0.850, "ny": 0.420, "label": "Confirm Scoring Card"})
                time.sleep(0.9)
            else:
                time.sleep(0.45)
            continue

        if intent in ("play_mode", "op_mode"):
            sem = prop.get("semantic_button", "")
            btn = _match_right_button(right_items, sem)
            if btn is None:
                hist = shadow.get("history") or []
                reopened = False
                for rec in reversed(hist[-4:]):
                    m = re.search(r"SelectCard #(\d+)", str(rec.get("action_name", "")))
                    if m:
                        cid_need = int(m.group(1))
                        raw_cards = [c.to_dict() for c in perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])]
                        hit = next((c for c in _dedup_cards(raw_cards) if int(c["card_id"]) == cid_need), None)
                        if hit is not None:
                            cx, cy = float(hit["click_norm"][0]), min(float(hit["click_norm"][1]), 0.888)
                            print(f"[auto_play] Re-opening card #{cid_need} ({hit['name']}) for {sem}", flush=True)
                            _req(base_url, "/api/click_norm", {"nx": cx, "ny": cy, "label": f"Reopen Card {hit['name']}"})
                            time.sleep(0.45)
                            reopened = True
                        break
                if reopened:
                    consecutive_waits = 0
                    continue
                # If a zoomed card preview is open without right buttons (opened during a banner), close it by clicking center!
                mid_card = _ocr_roi(perceptor, frame, [0.35, 0.12, 0.65, 0.22])
                mid_card_txt = " ".join(t.lower() for t, _, _ in mid_card)
                if any(k in mid_card_txt for k in ("early war", "mid war", "late war")):
                    print("[auto_play] Closing stray card preview -> clicking center (0.50, 0.50)", flush=True)
                    _req(base_url, "/api/click_norm", {"nx": 0.50, "ny": 0.50, "label": "Close stray card preview"})
                    consecutive_waits = 0
                    time.sleep(0.6)
                    continue
                print(f"[auto_play] Button '{sem}' not visible (saw {[t for t, _, _ in right_items]}). Pausing.", flush=True)
                consecutive_waits += 1
                if consecutive_waits >= 4:
                    break
                time.sleep(0.5)
                continue
            btext, bxy = btn
            print(f"[auto_play] [{side} T{turn} AR{prop['ar']}] {prop['action_name']} -> '{btext}' {bxy}", flush=True)
            _req(base_url, "/api/click_norm", {"nx": bxy[0], "ny": bxy[1], "label": btext})
            _req(base_url, "/api/commit_manual")
            actions_taken += 1
            consecutive_waits = 0
            time.sleep(0.55)
            continue

        if intent in ("branch", "defcon", "region"):
            sem = prop.get("semantic_button", "")
            choice_items = _ocr_roi(perceptor, frame, [0.16, 0.20, 0.98, 0.76])
            btn = match_event_choice_button(choice_items, sem, current_defcon=int(shadow.get("defcon", 5)))
            if btn is None:
                consecutive_waits += 1
                if consecutive_waits >= 4:
                    print(f"[auto_play] Event choice '{sem}' not visible (saw {[t for t, _, _ in choice_items[:12]]}). Pausing.", flush=True)
                    break
                time.sleep(0.55)
                continue
            btext, bxy = btn
            print(f"[auto_play] [{side} T{turn} AR{prop['ar']}] Event Choice {prop['action_name']} -> '{btext}' {bxy}", flush=True)
            _req(base_url, "/api/click_norm", {"nx": bxy[0], "ny": bxy[1], "label": f"Choice: {btext}"})
            _req(base_url, "/api/commit_manual")
            actions_taken += 1
            consecutive_waits = 0
            time.sleep(0.75)
            continue

        if intent == "confirm_done":
            done_items = _ocr_roi(perceptor, frame, [0.75, 0.65, 0.99, 0.79])
            done_hit = next(
                (cxy for t, _, cxy in done_items if any(k in t.lower() for k in ("done", "decline", "skip", "pass", "cancel", "continue"))),
                None,
            )
            tx, ty = done_hit if done_hit is not None else (0.960, 0.420)
            print(f"[auto_play] [{side} T{turn} AR{prop['ar']}] Confirm Done -> ({tx:.3f},{ty:.3f})", flush=True)
            _req(base_url, "/api/click_norm", {"nx": tx, "ny": ty, "label": "Confirm Done"})
            _req(base_url, "/api/commit_manual")
            actions_taken += 1
            consecutive_waits = 0
            time.sleep(0.65)
            continue

        print(f"[auto_play] Unhandled UI intent '{intent}' for {prop['action_name']} (right={[t for t, _, _ in right_items]}). Pausing.", flush=True)
        break

    elapsed = time.perf_counter() - t_start
    print(f"[auto_play] Session finished ({actions_taken} actions in {elapsed:.1f}s, {actions_taken/max(elapsed,0.1)*60:.1f} act/min).", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Autonomous Playdek Steam TS Pass & Play loop")
    p.add_argument("--url", default="http://127.0.0.1:8770")
    p.add_argument("--max-actions", type=int, default=80)
    p.add_argument("--step-delay", type=float, default=0.7)
    p.add_argument("--profile", type=str, default=None, help="Optional explicit steam_layout_*.json path")
    args = p.parse_args()
    run_autopilot(args.url, max_actions=args.max_actions, step_delay=args.step_delay, profile_path=args.profile)


if __name__ == "__main__":
    main()
