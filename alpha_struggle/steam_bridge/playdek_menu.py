"""Playdek Steam Twilight Struggle Menu Navigation & Automated Game Lifecycle Controller.

Supports fully autonomous menu state detection & transitions on macOS & Windows:
- Detect current screen: `in_game`, `paused`, `forfeit_confirm`, `offline_game_list`,
  `create_game`, `main_menu`, `game_over`, or `unknown`.
- Exit current game cleanly via top-right Home button (0.980, 0.042) -> PAUSED -> FORFEIT GAME -> CONFIRM.
- Create & start a new Offline game via OFFLINE GAME LIST -> CREATE GAME -> START GAME.
- Wait for USSR AI Setup completion (`Place 7 Influence` + 8 US hand cards visible).
- Read USSR AI's 6 Eastern Europe Setup placements from the live Setup frame and sync `:8771` shadow engine.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alpha_struggle.steam_bridge.perception import ScreenPerceptor
from alpha_struggle.steam_bridge.playdek_ui import is_map_influence_prompt, ocr_roi
from alpha_struggle.steam_bridge.shadow_sync import COUNTRIES_BY_ID


# Canonical Eastern Europe Setup country IDs & USSR starting baseline before Setup
# Deluxe TS starts USSR with 3 East Germany (+ 1 Syria, 1 Iraq, 3 North Korea outside EE).
EE_SETUP_IDS: tuple[int, ...] = (5, 13, 14, 15, 16, 17, 18, 19, 20)
USSR_EE_BASELINE: dict[int, int] = {14: 3}  # East Germany starts at 3 USSR

# Canonical Western Europe Setup country IDs & US starting baseline before Setup
WE_SETUP_IDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
US_START_BASELINE: dict[int, int] = {
    0: 2,   # Canada
    1: 5,   # United Kingdom
    23: 1,  # Israel
    25: 1,  # Iran
    40: 1,  # Philippines
    41: 4,  # Australia
    44: 1,  # South Korea
    45: 1,  # Japan
    63: 1,  # South Africa
    70: 1,  # Panama
}


def _http_json(url: str, body: dict[str, Any] | None = None, method: str = "POST") -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else (b"" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _capture_raw(hud_url: str) -> np.ndarray | None:
    try:
        res = _http_json(f"{hud_url}/api/capture")
    except Exception:
        res = {"ok": False}
    if not res.get("ok"):
        try:
            from alpha_struggle.steam_bridge.window_io import find_twilight_window, focus_window

            win = find_twilight_window()
            if win is not None and focus_window(win):
                time.sleep(0.25)
                res = _http_json(f"{hud_url}/api/capture")
        except Exception:
            pass
    if not res.get("ok"):
        return None
    try:
        with urllib.request.urlopen(f"{hud_url}/api/raw_frame.jpg", timeout=15) as resp:
            raw = resp.read()
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def _click(hud_url: str, nx: float, ny: float, label: str) -> dict[str, Any]:
    return _http_json(f"{hud_url}/api/click_norm", {"nx": float(nx), "ny": float(ny), "label": label})


def _find_text_xy(
    items: list[tuple[str, float, list[float]]],
    keywords: tuple[str, ...],
) -> tuple[float, float] | None:
    for kw in keywords:
        kw_flat = re.sub(r"[^a-z0-9]", "", kw.lower())
        for text, _sc, cxy in items:
            tl = text.lower()
            tflat = re.sub(r"[^a-z0-9]", "", tl)
            if kw.lower() in tl or (kw_flat and kw_flat in tflat):
                return float(cxy[0]), float(cxy[1])
    return None


def classify_playdek_screen(lines: list[str]) -> str:
    """Classify the current Playdek screen from full-frame OCR lines."""
    joined = " ".join(t.lower() for t in lines)
    flat = re.sub(r"[^a-z0-9]", "", joined)
    if not flat:
        return "unknown"

    if (
        "networkconnectionlost" in flat
        or "connectionlost" in flat
        or ("warning" in flat and "network" in flat and "ok" in flat)
    ):
        return "network_lost"
    if "areyousure" in flat and "forfeit" in flat:
        return "forfeit_confirm"
    if "forfeitgame" in flat or ("paused" in flat and ("exitgame" in flat or "resumegame" in flat)):
        return "paused"
    if "startgame" in flat and ("standardgame" in flat or "influencehandicap" in flat or "offlinecreate" in flat):
        return "create_game"
    if (
        "onlinecreate" in flat
        or "invitefriend" in flat
        or "onlinegamelist" in flat
        or ("rating" in flat and "creategame" in flat and "offline" not in flat)
        or ("online" in flat and "creategame" in flat and "offline" not in flat)
    ):
        return "online_menu"
    if "creategame" in flat and "rating" not in flat and ("offlinegamelist" in flat or ("gamelist" in flat and "online" not in flat) or "tutorial" in flat):
        return "offline_game_list"
    if (
        "playoffline" in flat
        or ("playonline" in flat and ("settings" in flat or "playdeknewsletter" in flat or "playanofflinegame" in flat))
    ) and ("playonline" in flat or "options" in flat or "credits" in flat or "settings" in flat):
        return "main_menu"
    # Card preview text (e.g. Formosan Resolution*, Wargames, Red Scare) mentions "Final Scoring" / "Victory"
    # while still live in-game with PLAYER HAND / NEXT PROJECT / Game Log / Waiting for Opponent visible!
    has_live_hud = any(
        k in flat
        for k in (
            "playerhand",
            "nextproject",
            "gamelog",
            "waitingforopponent",
            "waitingfor",
            "place7influence",
            "place7lnfluence",
            "place6influence",
            "playyouraction",
        )
    ) or bool(re.search(r"ar[1-7](?:ussr|us)", flat))
    is_card_preview = (
        any(k in flat for k in ("earlywar", "midwar", "latewar"))
        and any(
            k in flat
            for k in (
                "influence",
                "opponentevent",
                "event",
                "coup",
                "spacerace",
                "playinfront",
                "battleground",
                "discardthiscard",
                "scoring",
                "maynotbeheld",
            )
        )
    ) or any(
        k in flat
        for k in (
            "removefromplayifused",
            "subtract1fromthedieroll",
            "shuttlediplomacy",
            "koreanwar",
            "arabisraeliwar",
            "indopakistaniwar",
            "iraniraqwar",
            "brushwar",
            "northkoreainvades",
            "olympicgames",
            "resolvingcard",
            "gains2vp",
            "summit",
        )
    )
    if not has_live_hud and not is_card_preview:
        if any(
            k in flat
            for k in (
                "usvictory",
                "ussrvictory",
                "uswins",
                "ussrwins",
                "winsby",
                "thermonuclear",
                "20victorypoints",
                "europecontrol",
                "gameover",
                "victory",
                "defeat",
            )
        ) or ("finalscoring" in flat and ("clickonaregion" in flat or "endofturn" in flat)):
            return "game_over"
    # Unambiguous Playdek end-of-game modals:
    # 1. "GAME RESULTS:", "You have Forfeited the Game!", "...vanquishes the forces of...", "The game was ended by..."
    # 2. Online post-game "PLAYER RATINGS" ("Previous Rating:", "New Rating:", "END GAME", "REMATCH")
    # MUST ALWAYS classify as game_over even if cards or top bar remain visible behind the dialog!
    if "waitingforopponent" not in flat and (
        ("gameresults" in flat and any(k in flat for k in ("vanquishes", "triumphs", "forfeited", "thegamewasendedby", "victory", "winner", "wins")))
        or ("playerratings" in flat and any(k in flat for k in ("endgame", "rematch", "previousrating", "newrating")))
        or ("previousrating" in flat and "newrating" in flat and ("endgame" in flat or "rematch" in flat))
        or "youhaveforfeitedthegame" in flat
        or "youropponenthasforfeitedthegame" in flat
        or "thegamewasendedby" in flat
    ):
        return "game_over"

    # Even if top bar remains visible behind an end-of-game banner (or Turn 10 Final Scoring summary modal),
    # require explicit terminal banner text without card preview or active waiting prompt.
    if (
        not is_card_preview
        and "waitingforopponent" not in flat
        and (
            any(
                k in flat
                for k in (
                    "gameresults",
                    "thegamewasendedby",
                    "usvictory",
                    "ussrvictory",
                    "uswins",
                    "ussrwins",
                    "thermonuclearwar",
                    "gameover",
                )
            )
            or ("finalscoring" in flat and ("clickonaregion" in flat or "endofturn" in flat))
        )
    ):
        return "game_over"
    if has_live_hud or is_card_preview:
        return "in_game"
    return "unknown"


def detect_playdek_screen(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
) -> tuple[str, list[tuple[str, float, list[float]]]]:
    """Run full-frame OCR and classify the current Playdek screen."""
    items = ocr_roi(perceptor, frame, [0.0, 0.0, 1.0, 1.0])
    screen = classify_playdek_screen([t for t, _, _ in items])
    return screen, items


def exit_current_game(
    hud_url: str,
    perceptor: ScreenPerceptor,
    forfeit: bool = True,
    max_steps: int = 12,
    log_fn: Any = print,
) -> bool:
    """Exit from an active Playdek game back to `offline_game_list` via the top-right Home button.

    When `forfeit=True`, uses FORFEIT GAME -> CONFIRM so the Offline Game List stays clean.
    When `forfeit=False`, uses EXIT GAME (saves the game in the list).
    """
    _http_json(f"{hud_url}/api/dry_run", {"dry_run": False})
    unknown_streak = 0
    for step in range(max_steps):
        frame = _capture_raw(hud_url)
        if frame is None:
            time.sleep(0.5)
            continue
        screen, items = detect_playdek_screen(perceptor, frame)
        log_fn(f"[menu:exit {step+1}/{max_steps}] screen={screen}")

        if screen in ("offline_game_list", "create_game", "main_menu"):
            return True

        if screen == "unknown":
            # NEVER blindly move or click the mouse when screen is unrecognized (e.g. loading splash,
            # transient fade, or occluded window). Wait briefly and abort if it persists!
            unknown_streak += 1
            if unknown_streak >= 4:
                log_fn("[menu:exit] Aborting exit_current_game: screen stayed 'unknown' (refusing blind clicks).")
                return False
            time.sleep(0.8)
            continue
        unknown_streak = 0

        if screen == "forfeit_confirm":
            xy = _find_text_xy(items, ("confirm",)) or (0.500, 0.690)
            _click(hud_url, xy[0], xy[1], "Forfeit CONFIRM")
            time.sleep(1.5)
            continue

        if screen == "paused":
            if forfeit:
                xy = _find_text_xy(items, ("forfeit game", "forfeit")) or (0.500, 0.520)
                _click(hud_url, xy[0], xy[1], "PAUSED -> FORFEIT GAME")
                time.sleep(0.75)
            else:
                xy = _find_text_xy(items, ("exit game", "exit")) or (0.500, 0.608)
                _click(hud_url, xy[0], xy[1], "PAUSED -> EXIT GAME")
                time.sleep(1.2)
            continue

        if screen == "game_over":
            xy = _find_text_xy(items, ("main menu", "continue", "done", "ok", "exit"))
            if xy is not None:
                _click(hud_url, xy[0], xy[1], "Game Over -> Continue/Done")
            elif step % 2 == 0:
                # Playdek's 'GAME RESULTS:' modal uses an icon-only orange checkmark circle on the right edge (0.878, 0.424)
                _click(hud_url, 0.878, 0.424, "Game Over -> Orange Checkmark")
            else:
                _click(hud_url, 0.980, 0.048, "Game Over -> Home Button")
            time.sleep(1.2)
            continue

        # In-game (or overlay modal): dismiss Continue banner, center card preview, or modal checkmark if blocking Home
        cont_xy = _find_text_xy([it for it in items if float(it[2][1]) >= 0.65], ("continue",))
        if cont_xy is not None:
            _click(hud_url, cont_xy[0], cont_xy[1], "Dismiss Banner Continue Before Home")
            time.sleep(0.75)
            continue
        if step >= 1:
            if step % 2 == 1:
                _click(hud_url, 0.500, 0.450, "Dismiss Blocking Overlay Before Home")
                time.sleep(0.45)
            else:
                _click(hud_url, 0.964, 0.420, "Dismiss Blocking Modal Before Home")
                time.sleep(0.45)
        _click(hud_url, 0.980, 0.042, "Top-Right Home Button")
        time.sleep(0.9)

    return False


def create_new_offline_game(
    hud_url: str,
    perceptor: ScreenPerceptor,
    wait_for_us_setup: bool = True,
    max_steps: int = 28,
    log_fn: Any = print,
    side: str = "US",
) -> bool:
    """Navigate from main_menu / offline_game_list / create_game into a newly dealt Offline game.

    `side`: `"US"` (default: human=US, AI=USSR) or `"USSR"` (human=USSR, AI=US).
    """
    side_u = str(side or "US").upper()
    _http_json(f"{hud_url}/api/dry_run", {"dry_run": False})
    started = False
    for step in range(max_steps):
        frame = _capture_raw(hud_url)
        if frame is None:
            time.sleep(0.8)
            continue
        screen, items = detect_playdek_screen(perceptor, frame)
        log_fn(f"[menu:create {step+1}/{max_steps}] screen={screen}")

        if screen == "main_menu":
            xy = _find_text_xy(items, ("play offline", "play an offline", "play of")) or (0.180, 0.710)
            _click(hud_url, xy[0], xy[1], "Main Menu -> PLAY OFFLINE")
            time.sleep(1.0)
            continue

        if screen == "online_menu":
            xy = _find_text_xy(items, ("back",)) or (0.179, 0.932)
            _click(hud_url, xy[0], xy[1], "Online Menu -> BACK")
            time.sleep(1.0)
            continue

        if screen == "offline_game_list":
            xy = _find_text_xy(items, ("create game",)) or (0.180, 0.710)
            _click(hud_url, xy[0], xy[1], "Offline List -> CREATE GAME")
            time.sleep(1.0)
            continue

        if screen == "create_game":
            # Close Choose Sides dropdown if accidentally open (covers middle area)
            if any("random sides" in t.lower() for t, _, _ in items):
                _click(hud_url, 0.616, 0.556, "Close Choose Sides Dropdown")
                time.sleep(0.45)
                continue
            # Ensure left (US) / right (USSR) Player vs AI badges match requested `side`!
            # Playdek forbids 2x AI Player simultaneously, so ALWAYS toggle the side becoming
            # Human (`Player`) FIRST (temporarily 2x Player), THEN toggle the other side to `AI Player`!
            # Scale badge x-coordinates around screen center so 16:9 (Win), 16:10 (Mac), and 4:3 all hit cleanly,
            # and prefer OCR-detected badge coordinates when visible!
            hh_cg, ww_cg = frame.shape[:2]
            aspect_cg = float(ww_cg) / float(max(1, hh_cg))
            # 16:9 reference centers: left=0.163, right=0.836; scale offset around x=0.5 for narrower aspect ratios
            dx_scale = min(1.33, (16.0 / 9.0) / max(1.2, aspect_cg))
            left_fallback_x = max(0.06, round(0.5 - (0.5 - 0.163) * dx_scale, 4))
            right_fallback_x = min(0.94, round(0.5 + (0.836 - 0.5) * dx_scale, 4))
            left_boxes = ocr_roi(perceptor, frame, [0.02, 0.54, 0.34, 0.65])
            right_boxes = ocr_roi(perceptor, frame, [0.66, 0.54, 0.98, 0.65])
            left_txt = " ".join(t.lower() for t, _, _ in left_boxes)
            right_txt = " ".join(t.lower() for t, _, _ in right_boxes)
            left_badge_xy = next(
                ((float(cxy[0]), max(0.49, float(cxy[1]) - 0.065)) for t, _, cxy in left_boxes if "player" in t.lower()),
                (left_fallback_x, 0.525),
            )
            right_badge_xy = next(
                ((float(cxy[0]), max(0.49, float(cxy[1]) - 0.065)) for t, _, cxy in right_boxes if "player" in t.lower()),
                (right_fallback_x, 0.525),
            )
            left_is_ai = "ai" in left_txt
            right_is_ai = "ai" in right_txt
            want_left_ai = side_u == "USSR"
            want_right_ai = side_u == "US"
            if left_is_ai != want_left_ai or right_is_ai != want_right_ai:
                if not want_left_ai and left_is_ai:
                    log_fn(f"[menu:create] Setting US -> Player (left='{left_txt}') @ {left_badge_xy}")
                    _click(hud_url, left_badge_xy[0], left_badge_xy[1], "Create Game -> US Human")
                    time.sleep(0.55)
                elif not want_right_ai and right_is_ai:
                    log_fn(f"[menu:create] Setting USSR -> Player (right='{right_txt}') @ {right_badge_xy}")
                    _click(hud_url, right_badge_xy[0], right_badge_xy[1], "Create Game -> USSR Human")
                    time.sleep(0.55)
                elif want_left_ai and not left_is_ai:
                    log_fn(f"[menu:create] Setting US -> AI Player (left='{left_txt}') @ {left_badge_xy}")
                    _click(hud_url, left_badge_xy[0], left_badge_xy[1], "Create Game -> US AI")
                    time.sleep(0.55)
                elif want_right_ai and not right_is_ai:
                    log_fn(f"[menu:create] Setting USSR -> AI Player (right='{right_txt}') @ {right_badge_xy}")
                    _click(hud_url, right_badge_xy[0], right_badge_xy[1], "Create Game -> USSR AI")
                    time.sleep(0.55)
                continue
            xy = _find_text_xy(items, ("start game",)) or (0.820, 0.930)
            _click(hud_url, xy[0], xy[1], "Create Game -> START GAME")
            started = True
            time.sleep(3.0)
            continue

        if screen == "in_game":
            if not wait_for_us_setup:
                return True
            top_items = ocr_roi(perceptor, frame, [0.24, 0.06, 0.76, 0.13])
            top_txt = " ".join(t.lower() for t, _, _ in top_items)
            cards = perceptor.detect_hand_cards(frame, [0.06, 0.81, 0.94, 0.95])
            log_fn(f"[menu:create] In game! top='{top_txt}', visible_cards={len(cards)}")
            if is_map_influence_prompt(top_txt) and len(cards) >= 7:
                return True
            time.sleep(1.0)
            continue

        if started:
            # Transition animation / card dealing in progress
            time.sleep(1.2)
            continue

        # Unexpected state (e.g. still paused) -> try exiting first
        if screen in ("paused", "forfeit_confirm", "game_over"):
            exit_current_game(hud_url, perceptor, forfeit=True, max_steps=6, log_fn=log_fn)
        else:
            time.sleep(0.8)

    return False


def _ocr_single_ussr_slot(perceptor: ScreenPerceptor, frame: np.ndarray, nx: float, ny: float) -> int:
    """Read USSR (right-half) influence digit inside a calibrated country box."""
    h, w = frame.shape[:2]
    # Playdek country box: US is left half [nx-0.018..nx], USSR is right half [nx..nx+0.022], y=[ny-0.022..ny+0.024]
    x0 = max(0, int((nx - 0.002) * w))
    x1 = min(w, int((nx + 0.024) * w))
    y0 = max(0, int((ny - 0.020) * h))
    y1 = min(h, int((ny + 0.024) * h))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return 0
    # Quick color check: USSR influence tile is either solid red/orange (controlled) or white box with red digit
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red_px = float((((hsv[:, :, 0] < 16) | (hsv[:, :, 0] > 164)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 90)).mean())
    if red_px < 0.04:
        return 0
    up = cv2.resize(crop, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    boxes = perceptor.ocr_roi(up, [0.0, 0.0, 1.0, 1.0])
    for b in boxes:
        m = re.search(r"(\d)", b.text.strip())
        if m:
            val = int(m.group(1))
            if 1 <= val <= 9:
                return val
    # Fallback: solid controlled tile with OCR miss -> likely 4 (EG/Pol) or 1 (non-controlled)
    return 1


def read_ussr_setup_from_frame(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    countries_xy: dict[str, list[float]],
) -> list[int]:
    """Read USSR AI's 6 Eastern Europe Setup placements from a fresh US Setup frame.

    Returns a list of 6 country IDs (with multiplicity) to commit into the shadow engine.
    Falls back to the standard Playdek AI opening `[14, 15, 15, 15, 15, 18]` (4 EG / 4 Pol / 1 Yugo)
    if OCR sum != 6.
    """
    placements: list[int] = []
    observed: dict[str, int] = {}
    for cid in EE_SETUP_IDS:
        xy = countries_xy.get(str(cid))
        if not xy:
            continue
        val = _ocr_single_ussr_slot(perceptor, frame, float(xy[0]), float(xy[1]))
        base = USSR_EE_BASELINE.get(cid, 0)
        added = max(0, val - base)
        if val > 0:
            observed[COUNTRIES_BY_ID[cid]["name"]] = val
        placements.extend([cid] * added)
    if len(placements) == 6:
        return placements
    # Standard Playdek USSR AI default (+1 East Germany, +4 Poland, +1 Yugoslavia)
    return [14, 15, 15, 15, 15, 18]


def _ocr_single_us_slot(perceptor: ScreenPerceptor, frame: np.ndarray, nx: float, ny: float) -> int:
    """Read US (left-half) influence digit inside a calibrated country box."""
    h, w = frame.shape[:2]
    x0 = max(0, int((nx - 0.024) * w))
    x1 = min(w, int((nx + 0.002) * w))
    y0 = max(0, int((ny - 0.020) * h))
    y1 = min(h, int((ny + 0.024) * h))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue_px = float(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 80)).mean())
    if blue_px < 0.04:
        return 0
    up = cv2.resize(crop, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    boxes = perceptor.ocr_roi(up, [0.0, 0.0, 1.0, 1.0])
    for b in boxes:
        m = re.search(r"(\d)", b.text.strip())
        if m:
            val = int(m.group(1))
            if 1 <= val <= 9:
                return val
    return 1


def read_us_setup_from_frame(
    perceptor: ScreenPerceptor,
    frame: np.ndarray,
    countries_xy: dict[str, list[float]],
) -> tuple[list[int], list[int]]:
    """Read US AI's 7 Western Europe + 2 Extra Influence Setup placements after USSR Setup completes.

    Returns `(we_placements_7, extra_placements_2)`. Falls back cleanly to standard 4 WG / 3 IT (+2 Iran)
    if OCR sums differ.
    """
    we_added: list[int] = []
    extra_candidates: list[int] = []
    scan_ids = sorted(set(WE_SETUP_IDS) | set(US_START_BASELINE.keys()))
    for cid in scan_ids:
        xy = countries_xy.get(str(cid))
        if not xy:
            continue
        val = _ocr_single_us_slot(perceptor, frame, float(xy[0]), float(xy[1]))
        base = US_START_BASELINE.get(cid, 0)
        added = max(0, val - base)
        if added <= 0:
            continue
        if cid in WE_SETUP_IDS:
            we_added.extend([cid] * added)
        else:
            extra_candidates.extend([cid] * added)
    # In Deluxe +2 US Setup, US places 7 in Western Europe and 2 extra anywhere US already has influence
    # (which may ALSO be in Western Europe, making len(we_added) == 8 or 9!).
    if len(we_added) + len(extra_candidates) == 9 and len(we_added) >= 7:
        extra_from_we = we_added[7:]
        return we_added[:7], (extra_from_we + extra_candidates)[:2]
    if len(we_added) == 7 and len(extra_candidates) == 0:
        return we_added, [25, 25]
    # Standard Playdek US AI fallback (+4 West Germany, +3 Italy, +2 Iran)
    return [7, 7, 7, 7, 10, 10, 10], [25, 25]


def sync_fresh_setup_to_shadow(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor,
    seed: int = 2026,
    log_fn: Any = print,
    side: str = "US",
) -> dict[str, Any]:
    """Reset `:8771` shadow engine for a fresh game.

    - `side="US"`: reads & commits USSR AI's 6 Setup placements so shadow is at SETUP US rem=7.
    - `side="USSR"`: resets shadow cleanly to SETUP USSR rem=6 (USSR places first!).
    """
    side_u = str(side or "US").upper()
    if side_u == "USSR":
        _http_json(f"{engine_url}/reset", {"seed": int(seed)})
        summary = _http_json(f"{engine_url}/summary")
        log_fn(
            f"[menu:sync] Reset shadow for USSR -> "
            f"{summary['phase']} {summary['decision_player']} (rem={summary['remaining_steps']})"
        )
        return summary

    frame = _capture_raw(hud_url)
    st = _http_json(f"{hud_url}/api/state", method="GET")
    prof_p = st.get("profile_path")
    countries_xy: dict[str, list[float]] = {}
    if prof_p and Path(prof_p).exists():
        with Path(prof_p).open("r", encoding="utf-8") as f:
            countries_xy = json.load(f).get("countries", {})

    # In Online 2-player self-play (US vs human/bot USSR), Steam shows 'Waiting for Player to decide...'
    # until USSR finishes placing its 6 Eastern Europe Setup points. Wait cleanly until US's 'Place 7 Influence'
    # prompt appears (clicking any Continue banner along the way) before reading USSR's 6 placements!
    wait_setup_polls = 0
    while frame is not None:
        top_s = " ".join(t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.05, 0.78, 0.14]))
        if "waiting" not in top_s and ("place" in top_s or "headline" in top_s):
            break
        if "waiting" not in top_s and wait_setup_polls == 0:
            break
        # Click bottom-right Continue banner if USSR just finished Setup
        bot_s = ocr_roi(perceptor, frame, [0.80, 0.67, 0.99, 0.78])
        cont_hit = next((cxy for t, _, cxy in bot_s if "continue" in t.lower()), None)
        if cont_hit is not None:
            log_fn(f"[menu:sync] Clicking Setup Continue banner {cont_hit}")
            _click(hud_url, float(cont_hit[0]), float(cont_hit[1]), "Setup Continue")
            time.sleep(0.8)
        else:
            if wait_setup_polls % 5 == 0:
                log_fn(f"[menu:sync] Waiting for USSR opponent to finish Setup ({top_s[:55]!r})...")
            time.sleep(1.0)
        wait_setup_polls += 1
        frame = _capture_raw(hud_url)

    placements = (
        read_ussr_setup_from_frame(perceptor, frame, countries_xy)
        if (frame is not None and countries_xy)
        else [14, 15, 15, 15, 15, 18]
    )
    _http_json(f"{engine_url}/reset", {"seed": int(seed)})
    for cid in placements:
        legal = _http_json(f"{engine_url}/legal_actions")["actions"]
        hit = next((a for a in legal if a.get("target_country_id") == cid), None)
        if hit is not None:
            _http_json(f"{engine_url}/commit_action", {"flat_action_id": hit["flat_action_id"]})
    summary = _http_json(f"{engine_url}/summary")
    names = [COUNTRIES_BY_ID[c]["name"] for c in placements]
    log_fn(
        f"[menu:sync] Reset shadow & committed USSR Setup {names} -> "
        f"{summary['phase']} {summary['decision_player']} (rem={summary['remaining_steps']})"
    )
    return summary


def ensure_twilight_running(hud_url: str, timeout_s: int = 35, log_fn: Any = print) -> bool:
    """Ensure Steam Twilight Struggle is running and capturable (auto-relaunch via Steam URI on macOS if crashed)."""
    if _capture_raw(hud_url) is not None:
        return True
    if platform.system() == "Darwin":
        log_fn("[menu:launch] Twilight Struggle not running -> relaunching via steam://rungameid/406290 ...")
        subprocess.run(["open", "steam://rungameid/406290"], check=False)
        for _ in range(timeout_s):
            time.sleep(1.0)
            if _capture_raw(hud_url) is not None:
                time.sleep(4.0)  # allow GMT splash -> Main Menu transition
                return True
    return False


def restart_fresh_game(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor | None = None,
    forfeit: bool = True,
    seed: int = 2026,
    log_fn: Any = print,
    side: str = "US",
) -> dict[str, Any]:
    """Full one-shot cycle: Ensure running -> Exit/Forfeit -> Create & Start new Offline game -> Sync Shadow Setup."""
    perc = perceptor or ScreenPerceptor()
    ensure_twilight_running(hud_url, log_fn=log_fn)
    ok_exit = exit_current_game(hud_url, perc, forfeit=forfeit, log_fn=log_fn)
    if not ok_exit:
        ensure_twilight_running(hud_url, log_fn=log_fn)
        ok_exit = exit_current_game(hud_url, perc, forfeit=forfeit, log_fn=log_fn)
    if not ok_exit:
        raise RuntimeError("Failed to exit current game to Offline Game List")
    ok_create = create_new_offline_game(hud_url, perc, wait_for_us_setup=True, log_fn=log_fn, side=side)
    if not ok_create:
        # Unity occasionally crashes on START GAME after repeated forfeits -> relaunch & create cleanly
        ensure_twilight_running(hud_url, log_fn=log_fn)
        ok_create = create_new_offline_game(hud_url, perc, wait_for_us_setup=True, log_fn=log_fn, side=side)
    if not ok_create:
        raise RuntimeError("Failed to create and enter new Offline game")
    return sync_fresh_setup_to_shadow(hud_url, engine_url, perc, seed=seed, log_fn=log_fn, side=side)


def accept_online_invite(
    hud_url: str,
    perceptor: ScreenPerceptor | None = None,
    opponent: str | None = None,
    wait_timeout_s: float = 600.0,
    log_fn: Any = print,
) -> bool:
    """Wait in Playdek's Online Lobby (`GAME LIST`), accept an incoming game invite (optionally
    filtered by `opponent`, e.g. `'sovietunion_robot'`), and enter the live Online Setup screen.

    Handles starting from `main_menu`, `game_over`, `online_menu` (`COMPLETED GAME LIST` or
    `GAME LIST`), or already `in_game`.
    """
    perc = perceptor or ScreenPerceptor()
    try:
        _http_json(f"{hud_url}/api/dry_run", {"dry_run": False})
    except Exception:
        pass
    opp_flat = re.sub(r"[^a-z0-9]", "", opponent.lower()) if opponent else ""
    deadline = time.time() + float(wait_timeout_s)
    empty_polls = 0
    unknown_polls = 0
    step = 0

    while time.time() < deadline:
        step += 1
        frame = _capture_raw(hud_url)
        if frame is None:
            time.sleep(1.0)
            continue

        items = ocr_roi(perc, frame, [0.02, 0.01, 0.99, 0.99])
        lines = [t for t, _, _ in items]
        scr = classify_playdek_screen(lines)
        joined_low = " ".join(t.lower() for t in lines)
        flat_all = re.sub(r"[^a-z0-9]", "", joined_low)

        if scr == "network_lost":
            ok_xy = _find_text_xy(items, ("ok",)) or (0.500, 0.610)
            log_fn(f"[menu:online] Dismissing 'Network Connection Lost' modal -> OK {ok_xy}")
            _click(hud_url, ok_xy[0], ok_xy[1], "Dismiss Network Connection Lost")
            time.sleep(1.5)
            continue

        if scr == "in_game":
            top_items = ocr_roi(perc, frame, [0.22, 0.05, 0.78, 0.14])
            top_txt = " ".join(t.lower() for t, _, _ in top_items)
            cards = perc.detect_hand_cards(frame, [0.06, 0.77, 0.94, 0.95])
            log_fn(f"[menu:online] Entered Online game! top={top_txt!r}, visible_cards={len(cards)}")
            if len(cards) >= 1 or any(
                k in top_txt
                for k in ("setup", "place", "waiting", "headline", "play", "action", "select", "commit", "discard", "coup", "realign")
            ):
                time.sleep(0.8)
                return True
            time.sleep(1.0)
            continue

        if scr == "main_menu":
            hit = _find_text_xy(items, ("play online", "online"))
            if hit is None:
                # Hover tooltip ("Log into your Playdek account...") can cover "NLINE" in "PLAY ONLINE",
                # causing OCR to read "PLAY O" -> fall back to fixed PLAY ONLINE button coordinates!
                hit = (0.190, 0.784)
            log_fn(f"[menu:online] Main Menu -> clicking PLAY ONLINE {hit}")
            _click(hud_url, hit[0], hit[1], "Play Online")
            time.sleep(1.5)
            continue

        if "onlinelogin" in flat_all or ("rememberpassword" in flat_all and "login" in flat_all):
            # Playdek ': ONLINE LOGIN :' screen after fresh client launch (saved email/password pre-filled)
            login_hit = next(
                (
                    (round(float(cxy[0]), 4), round(float(cxy[1]), 4))
                    for t, _, cxy in items
                    if t.strip().lower() == "login" and float(cxy[0]) >= 0.65 and float(cxy[1]) >= 0.85
                ),
                (0.820, 0.928),
            )
            log_fn(f"[menu:online] Online Login -> clicking LOGIN {login_hit}")
            _click(hud_url, login_hit[0], login_hit[1], "Online Login")
            time.sleep(2.0)
            continue

        if scr == "game_over":
            hit = _find_text_xy(items, ("end game", "done", "exit", "continue", "ok", "main menu", "back"))
            if hit:
                log_fn(f"[menu:online] Game Over -> clicking {hit}")
                _click(hud_url, hit[0], hit[1], "Dismiss Online Game Over")
            else:
                # Playdek's 'GAME RESULTS:' modal uses an icon-only checkmark circle on the right edge (0.878, 0.424)
                _click(hud_url, 0.878, 0.424, "Dismiss Online Game Over Checkmark")
            time.sleep(1.5)
            continue

        if scr == "paused":
            hit = _find_text_xy(items, ("exit game", "main menu", "quit", "back"))
            if hit:
                log_fn(f"[menu:online] Paused -> clicking {hit}")
                _click(hud_url, hit[0], hit[1], "Exit Paused Online Game")
            time.sleep(1.5)
            continue

        # Safety: if a 'withdraw from this game' confirmation dialog ever popped up, ALWAYS click CANCEL!
        if "withdraw" in flat_all and "cancel" in flat_all:
            c_hit = _find_text_xy(items, ("cancel",))
            if c_hit:
                log_fn(f"[menu:online] Dismissing accidental Withdraw confirmation -> CANCEL {c_hit}")
                _click(hud_url, c_hit[0], c_hit[1], "Cancel Withdraw Dialog")
                time.sleep(1.0)
                continue

        # Safety: if we ever landed on a public 'VIEW GAME:' preview for a non-target player -> click BACK!
        if "viewgame" in flat_all and "back" in flat_all and (opp_flat and opp_flat not in flat_all):
            b_hit = _find_text_xy(items, ("back",))
            if b_hit:
                log_fn(f"[menu:online] Exiting unrelated VIEW GAME screen -> BACK {b_hit}")
                _click(hud_url, b_hit[0], b_hit[1], "Back From Unrelated View Game")
                time.sleep(1.2)
                continue

        # Safety: if we ever landed on public 'FIND GAMES' screen instead of private Online Lobby -> click BACK!
        if "findgames" in flat_all and "back" in flat_all:
            b_hit = _find_text_xy(items, ("back",))
            if b_hit:
                log_fn(f"[menu:online] Exiting public FIND GAMES screen -> BACK {b_hit}")
                _click(hud_url, b_hit[0], b_hit[1], "Back From Find Games")
                time.sleep(1.2)
                continue

        # Handle Playdek's center modal: 'Do you want to accept the game invite?' -> CONFIRM!
        if ("acceptthegameinvite" in flat_all or ("accept" in flat_all and "invite" in flat_all and "confirm" in flat_all)):
            conf_hit = _find_text_xy(items, ("confirm", "accept", "yes"))
            if conf_hit and 0.30 <= conf_hit[0] <= 0.70:
                log_fn(f"[menu:online] Confirming 'Do you want to accept the game invite?' -> CONFIRM {conf_hit}")
                _click(hud_url, conf_hit[0], conf_hit[1], "Confirm Accept Game Invite")
                empty_polls = 0
                time.sleep(2.0)
                continue

        # Check explicit standalone ACCEPT / JOIN / YES button (never matching header text like '(#3447742) - ACCEPT INVITE'!)
        accept_btns = [
            (t, cxy)
            for t, _, cxy in items
            if re.sub(r"[^a-z]", "", t.lower()) in ("accept", "acceptgame", "join", "joingame", "play", "yes")
            and not (float(cxy[0]) < 0.35 and float(cxy[1]) > 0.58)  # skip left sidebar buttons (QUICK MATCH / FIND GAME)
        ]
        if accept_btns:
            pick_acc = accept_btns[0]
            if opp_flat:
                opp_ys = [
                    float(cxy[1])
                    for t, _, cxy in items
                    if opp_flat in re.sub(r"[^a-z0-9]", "", t.lower())
                ]
                if not opp_ys:
                    # NEVER click JOIN GAME / ACCEPT for an unrelated public player when opponent filter is set!
                    accept_btns = []
                else:
                    pick_acc = min(accept_btns, key=lambda b: min(abs(float(b[1][1]) - oy) for oy in opp_ys))
        if accept_btns:
            log_fn(f"[menu:online] Clicking '{pick_acc[0]}' at {pick_acc[1]} to accept Online invite!")
            _click(hud_url, float(pick_acc[1][0]), float(pick_acc[1][1]), f"Accept Invite ({pick_acc[0]})")
            empty_polls = 0
            time.sleep(1.8)
            continue

        if scr == "unknown" and "gamelist" not in flat_all and "noactivegames" not in flat_all:
            unknown_polls += 1
            if unknown_polls >= 12:
                log_fn("[menu:online] Playdek stuck on blank 'unknown' screen for 12 polls -> aborting lobby wait for client relaunch!")
                return False
            time.sleep(1.0)
            continue
        unknown_polls = 0

        # On Online Lobby (`online_menu`), verify we are on Active `GAME LIST` (not `COMPLETED GAME LIST`)
        right_hdr = " ".join(t.lower() for t, _, _ in ocr_roi(perc, frame, [0.44, 0.00, 0.99, 0.09]))
        if "completed" in right_hdr:
            log_fn("[menu:online] Currently on COMPLETED GAME LIST -> switching to Active GAME LIST (0.178, 0.531)")
            _click(hud_url, 0.178, 0.531, "Switch To Active Game List")
            time.sleep(1.0)
            continue

        # Scan right-hand Active `GAME LIST` for an incoming invite or active game card
        right_items = [
            (t, sc, cxy)
            for t, sc, cxy in items
            if float(cxy[0]) >= 0.44 and 0.08 <= float(cxy[1]) <= 0.94
        ]
        right_flat = re.sub(r"[^a-z0-9]", "", " ".join(t.lower() for t, _, _ in right_items))
        if "noactivegames" in right_flat or not right_items:
            empty_polls += 1
            if empty_polls == 1 or empty_polls % 10 == 0:
                log_fn(
                    f"[menu:online] Waiting in Online GAME LIST for invite"
                    + (f" from {opponent!r}" if opponent else "")
                    + f" (poll #{empty_polls})..."
                )
            # Periodically toggle Completed -> Active tab every 15 polls to force Playdek to refresh list
            if empty_polls % 15 == 0:
                _click(hud_url, 0.087, 0.531, "Refresh Toggle Completed")
                time.sleep(0.55)
                _click(hud_url, 0.178, 0.531, "Refresh Toggle Active")
                time.sleep(0.85)
            else:
                time.sleep(1.5)
            continue

        # Found active/invited game card(s) in right-hand GAME LIST!
        # Click the SAFE card body center (x=0.70, avoiding the far-right red [X] withdraw button at x~0.968!).
        target_row_xy: tuple[float, float] | None = None
        if opp_flat:
            for t, _, cxy in right_items:
                if opp_flat in re.sub(r"[^a-z0-9]", "", t.lower()):
                    # Opponent name sits near the bottom strip of the card -> shift up 0.045 into card body center!
                    target_row_xy = (0.70, max(0.12, float(cxy[1]) - 0.045))
                    break
        if target_row_xy is None and not opp_flat:
            for t, _, cxy in right_items:
                tf = re.sub(r"[^a-z0-9#]", "", t.lower())
                if "acceptinvite" in tf or re.search(r"#\d{4,}", tf):
                    # Header bar sits at top of card -> shift down 0.095 into card body center!
                    target_row_xy = (0.70, min(0.90, float(cxy[1]) + 0.095))
                    break
                if any(k in tf for k in ("invite", "yourturn", "waiting", "setup", "active", "newgame", "pending")):
                    target_row_xy = (0.70, float(cxy[1]))
                    break
            if target_row_xy is None:
                top_item = min(right_items, key=lambda it: float(it[2][1]))
                target_row_xy = (0.70, min(0.90, float(top_item[2][1]) + 0.05))

        if target_row_xy is not None:
            log_fn(f"[menu:online] Clicking Online game/invite row at ({target_row_xy[0]:.3f}, {target_row_xy[1]:.3f}) (screen={scr})")
            _click(hud_url, target_row_xy[0], target_row_xy[1], "Open Online Invite/Game Row")
            empty_polls = 0
            time.sleep(1.6)
            continue

        time.sleep(1.5)

    log_fn(f"[menu:online] Timed out after {wait_timeout_s:.0f}s waiting for Online invite.")
    return False


def join_online_invite_and_sync(
    hud_url: str,
    engine_url: str,
    perceptor: ScreenPerceptor | None = None,
    side: str = "US",
    opponent: str | None = None,
    wait_timeout_s: float = 600.0,
    seed: int = 2026,
    log_fn: Any = print,
    on_game_entered: Any = None,
) -> dict[str, Any]:
    """Wait for & accept an Online invite, enter the game, optionally trigger `on_game_entered()`,
    and sync Setup into `:8771` shadow engine."""
    perc = perceptor or ScreenPerceptor()
    ensure_twilight_running(hud_url, log_fn=log_fn)
    ok = accept_online_invite(hud_url, perc, opponent=opponent, wait_timeout_s=wait_timeout_s, log_fn=log_fn)
    if not ok:
        raise RuntimeError("Timed out waiting to accept Online game invite")
    if callable(on_game_entered):
        on_game_entered()
    return sync_fresh_setup_to_shadow(hud_url, engine_url, perc, seed=seed, log_fn=log_fn, side=side)
