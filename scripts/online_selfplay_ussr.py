#!/usr/bin/env python3
"""End-to-end Online Self-Play runner (USSR): invite a friend (e.g. `american bot`),
enter the match once accepted, record H.264 MP4 video, and play USSR via AlphaStruggle!

Usage:
    python scripts/online_selfplay_ussr.py --friend "american bot" --record
    python scripts/online_selfplay_ussr.py --skip-invite --record  # already on Create Game / Setup
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.perception import ScreenPerceptor
from alpha_struggle.steam_bridge.playdek_ui import ocr_roi
from scripts.play_ussr_vs_steam_ai import run_ussr_vs_steam_ai
from scripts.play_vs_steam_ai import _capture_raw, _req
from scripts.record_steam_match import SteamWindowRecorder


def _flat(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


@contextmanager
def _windows_keep_awake():
    """Prevent Windows idle display-sleep / auto-lock during an active recorded self-play match."""
    enabled = False
    if sys.platform == "win32":
        try:
            # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001) | ES_DISPLAY_REQUIRED (0x00000002)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
            enabled = True
        except Exception:
            pass
    try:
        yield
    finally:
        if enabled:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


def invite_friend_and_create_online_game(
    hud_url: str,
    perceptor: ScreenPerceptor,
    friend_name: str = "american bot",
    my_side: str = "USSR",
) -> bool:
    """Navigate to Online Create Game, select `my_side`, drag-invite `friend_name`, and click CREATE GAME."""
    want_side = my_side.upper()
    friend_flat = _flat(friend_name)
    _req(f"{hud_url}/api/dry_run", {"dry_run": False})

    for step in range(12):
        frame = _capture_raw(hud_url)
        if frame is None:
            time.sleep(0.8)
            continue
        items = ocr_roi(perceptor, frame, [0.02, 0.01, 0.98, 0.98])
        all_flat = _flat(" ".join(t for t, _, _ in items))

        # 0. Already in-game Setup? Done!
        if "place6influence" in all_flat or "place7influence" in all_flat:
            print("[online_invite] Already in Turn 1 Setup!", flush=True)
            return True

        # 1. Dismiss Game Results / Player Ratings modals if leftover from previous match
        #    Playdek Online shows GAME RESULTS (checkmark at 0.840/0.878) followed by PLAYER RATINGS (END GAME / REMATCH).
        if "playerratings" in all_flat or ("previousrating" in all_flat and "endgame" in all_flat):
            eg_xy = next((cxy for t, _, cxy in items if "endgame" in _flat(t)), None)
            if eg_xy is not None:
                print(f"[online_invite] Dismissing previous PLAYER RATINGS modal -> END GAME {eg_xy}", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": float(eg_xy[0]), "ny": float(eg_xy[1]), "label": "End Game Player Ratings"})
                time.sleep(2.0)
                continue
        if "gameresults" in all_flat:
            fh, fw = frame.shape[:2]
            gx, gy = (0.840, 0.422) if (fw / max(1, fh)) >= 1.70 else (0.878, 0.424)
            print(f"[online_invite] Dismissing previous GAME RESULTS modal -> ({gx:.3f}, {gy:.3f})", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": gx, "ny": gy, "label": "Dismiss Game Results"})
            time.sleep(2.0)
            continue

        # 2. Main Menu -> click PLAY ONLINE
        if "playonline" in all_flat and "playoffline" in all_flat:
            btn = next((cxy for t, _, cxy in items if "playonline" in _flat(t)), [0.160, 0.780])
            print(f"[online_invite] Main Menu -> clicking PLAY ONLINE {btn}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": float(btn[0]), "ny": float(btn[1]), "label": "Play Online"})
            time.sleep(1.8)
            continue

        # 2B. Playdek ONLINE LOGIN screen (credentials pre-filled with Remember Password) -> click LOGIN
        if "onlinelogin" in all_flat and "rememberpassword" in all_flat:
            login_btn = next(
                (cxy for t, _, cxy in items if _flat(t) == "login" and float(cxy[0]) >= 0.65 and float(cxy[1]) >= 0.85),
                [0.840, 0.930],
            )
            print(f"[online_invite] Online Login screen -> clicking LOGIN {login_btn}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": float(login_btn[0]), "ny": float(login_btn[1]), "label": "Playdek Online Login"})
            time.sleep(2.5)
            continue

        # 3. Online Create Game screen -> select side, invite friend, click CREATE GAME!
        if "onlinecreategame" in all_flat or ("creategame" in all_flat and "choosesides" in all_flat):
            # 3A. Ensure our side is selected (USSR = right bear slot, US = left eagle slot)
            left_slot = _flat(" ".join(t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.56, 0.28, 0.65])))
            right_slot = _flat(" ".join(t for t, _, _ in ocr_roi(perceptor, frame, [0.72, 0.56, 0.95, 0.65])))
            if want_side == "USSR" and "open" in right_slot:
                print("[online_invite] Switching our side to USSR (right bear slot) -> (0.835, 0.390)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.835, "ny": 0.390, "label": "Select USSR Side"})
                time.sleep(0.8)
                continue
            if want_side == "US" and "open" in left_slot:
                print("[online_invite] Switching our side to US (left eagle slot) -> (0.165, 0.390)", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.165, "ny": 0.390, "label": "Select US Side"})
                time.sleep(0.8)
                continue

            # 3B. Check if friend is already invited (`CLEAR INVITE` visible or friend name in opponent slot)
            opp_slot = left_slot if want_side == "USSR" else right_slot
            already_invited = "clearinvite" in all_flat or (friend_flat and friend_flat in opp_slot)
            if not already_invited:
                # Open Friends drawer if not open yet
                if "dragaprofiletab" not in all_flat and "friends" not in all_flat:
                    print("[online_invite] Clicking INVITE FRIEND -> (0.838, 0.858)", flush=True)
                    _req(f"{hud_url}/api/click_norm", {"nx": 0.838, "ny": 0.858, "label": "Invite Friend"})
                    time.sleep(1.0)
                    frame = _capture_raw(hud_url)
                    if frame is None:
                        continue
                # Find friend row inside center Friends list `[0.36, 0.09, 0.64, 0.88]`
                friend_items = ocr_roi(perceptor, frame, [0.36, 0.09, 0.64, 0.88])
                hit_xy = next(
                    (cxy for t, _, cxy in friend_items if friend_flat in _flat(t)),
                    None,
                )
                if hit_xy is None:
                    # Fallback: match by first word of friend_name (e.g. "american")
                    tok0 = _flat(friend_name.split()[0]) if friend_name.split() else ""
                    hit_xy = next((cxy for t, _, cxy in friend_items if tok0 and tok0 in _flat(t)), None)
                if hit_xy is None:
                    print(f"[online_invite] Friend '{friend_name}' not found in Friends list ({[t for t, _, _ in friend_items]})", flush=True)
                    time.sleep(1.0)
                    continue
                dst_x, dst_y = (0.165, 0.450) if want_side == "USSR" else (0.835, 0.450)
                print(
                    f"[online_invite] Dragging '{friend_name}' ({hit_xy[0]:.3f}, {hit_xy[1]:.3f}) -> opponent slot ({dst_x:.3f}, {dst_y:.3f})",
                    flush=True,
                )
                _req(
                    f"{hud_url}/api/drag_norm",
                    {
                        "src_nx": float(hit_xy[0]),
                        "src_ny": float(hit_xy[1]),
                        "dst_nx": dst_x,
                        "dst_ny": dst_y,
                        "label": f"Invite {friend_name}",
                        "duration": 0.55,
                    },
                )
                time.sleep(0.9)
                continue

            # 3C. Friend is invited & sides are set -> click CREATE GAME (left half x=0.770 avoids Steam overlay toast!)
            #     and verify we actually left ONLINE CREATE GAME onto GAME LIST!
            for cx_create in (0.770, 0.790, 0.820):
                print(
                    f"[online_invite] Invited '{friend_name}' as opponent -> clicking CREATE GAME ({cx_create:.3f}, 0.930)",
                    flush=True,
                )
                _req(f"{hud_url}/api/click_norm", {"nx": cx_create, "ny": 0.930, "label": "Create Online Game"})
                time.sleep(2.2)
                f_chk = _capture_raw(hud_url)
                if f_chk is not None:
                    chk_flat = _flat(" ".join(t for t, _, _ in ocr_roi(perceptor, f_chk, [0.02, 0.01, 0.60, 0.12])))
                    if "onlinecreategame" not in chk_flat:
                        return True
            return True

        # 4. Online Game List -> click CREATE GAME (make sure Active Games tab is shown or click CREATE GAME directly)
        if "gamelist" in all_flat and "creategame" in all_flat:
            # First check if a Setup/Waiting match against `friend_name` is already open in the active list!
            right_list = ocr_roi(perceptor, frame, [0.45, 0.10, 0.98, 0.92])
            right_flat = _flat(" ".join(t for t, _, _ in right_list))
            if friend_flat in right_flat and "completedgamelist" not in all_flat and "gamecompleted" not in right_flat:
                print(f"[online_invite] Found existing active/waiting match with '{friend_name}' -> skipping duplicate create!", flush=True)
                return True
            btn = next((cxy for t, _, cxy in items if "creategame" in _flat(t)), [0.160, 0.780])
            print(f"[online_invite] Online Game List -> clicking CREATE GAME {btn}", flush=True)
            _req(f"{hud_url}/api/click_norm", {"nx": float(btn[0]), "ny": float(btn[1]), "label": "Online Create Game"})
            time.sleep(1.3)
            continue

        time.sleep(0.9)

    print("[online_invite] Could not complete Online Create Game flow within 12 steps.", flush=True)
    return False


def wait_and_enter_online_match(
    hud_url: str,
    perceptor: ScreenPerceptor,
    friend_name: str = "american bot",
    timeout_s: float = 300.0,
) -> bool:
    """Wait on Online Game List until `friend_name` accepts the invite (`Setup`), then enter the match."""
    friend_flat = _flat(friend_name)
    deadline = time.time() + float(timeout_s)
    last_log = 0.0

    while time.time() < deadline:
        frame = _capture_raw(hud_url)
        if frame is None:
            time.sleep(1.0)
            continue
        top_items = ocr_roi(perceptor, frame, [0.22, 0.06, 0.78, 0.14])
        top_flat = _flat(" ".join(t for t, _, _ in top_items))
        if "place6influence" in top_flat or "place7influence" in top_flat or "headline" in top_flat:
            print("[online_invite] Inside match board (Setup/Headline)!", flush=True)
            return True

        # Check Online Game List rows on the right panel
        list_items = ocr_roi(perceptor, frame, [0.45, 0.02, 0.98, 0.92])
        list_flat = _flat(" ".join(t for t, _, _ in list_items))
        if "completedgamelist" in list_flat:
            _req(f"{hud_url}/api/click_norm", {"nx": 0.160, "ny": 0.530, "label": "Switch to Active Game List"})
            time.sleep(1.0)
            continue

        friend_box = next((cxy for t, _, cxy in list_items if friend_flat in _flat(t)), None)
        if friend_box is not None:
            # Check the header strip right above the friend row for 'Setup' / 'Turn' vs 'WAITING FOR PLAYER'
            ry = float(friend_box[1])
            hdr_items = ocr_roi(perceptor, frame, [0.45, max(0.05, ry - 0.10), 0.95, ry + 0.02])
            hdr_flat = _flat(" ".join(t for t, _, _ in hdr_items))
            if "waitingforplayer" not in hdr_flat and ("setup" in hdr_flat or "turn" in hdr_flat or "00:" in " ".join(t for t, _, _ in hdr_items)):
                click_y = min(0.90, ry + 0.03)
                print(f"[online_invite] '{friend_name}' accepted! Entering match at (0.700, {click_y:.3f})...", flush=True)
                _req(f"{hud_url}/api/click_norm", {"nx": 0.700, "ny": click_y, "label": f"Enter Match vs {friend_name}"})
                time.sleep(4.0)
                return True
            if time.time() - last_log >= 10.0:
                print(f"[online_invite] Waiting for '{friend_name}' to accept invite (hdr={hdr_flat[:50]!r})...", flush=True)
                last_log = time.time()
        else:
            if time.time() - last_log >= 10.0:
                print(f"[online_invite] Waiting on Game List for match with '{friend_name}'...", flush=True)
                last_log = time.time()
        time.sleep(1.5)

    print(f"[online_invite] Timed out after {timeout_s:.0f}s waiting for '{friend_name}' to join.", flush=True)
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Invite friend, record MP4, and play Online USSR self-play")
    p.add_argument("--hud-url", default="http://127.0.0.1:8770")
    p.add_argument("--engine-url", default="http://127.0.0.1:8771")
    p.add_argument("--friend", default="american bot", help="Playdek friend username to invite")
    p.add_argument("--profile", default=str(ROOT / "configs" / "steam_layout_win_16_9.json"))
    p.add_argument("--skip-invite", action="store_true", help="Skip creating invite (already waiting or in Setup)")
    p.add_argument("--record", action=argparse.BooleanOptionalAction, default=True, help="Record match video to MP4")
    p.add_argument("--fps", type=float, default=10.0, help="Recording frame rate (default 10 fps)")
    p.add_argument("--video-out", type=str, default=None, help="Explicit output .mp4 path")
    p.add_argument("--wait-timeout", type=float, default=300.0, help="Seconds to wait for friend to accept invite")
    p.add_argument("--max-steps", type=int, default=1000)
    args = p.parse_args()

    perceptor = ScreenPerceptor()
    if not args.skip_invite:
        if not invite_friend_and_create_online_game(args.hud_url, perceptor, friend_name=args.friend, my_side="USSR"):
            raise SystemExit(2)

    if not wait_and_enter_online_match(args.hud_url, perceptor, friend_name=args.friend, timeout_s=args.wait_timeout):
        raise SystemExit(3)

    _req(f"{args.engine_url}/reset", {})
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = Path(args.video_out) if args.video_out else (ROOT / "recordings" / f"online_match_ussr_{ts}.mp4")

    recorder: SteamWindowRecorder | None = None
    if args.record:
        recorder = SteamWindowRecorder(video_path, fps=args.fps, hud_url=args.hud_url).start()
        print(f"[online_selfplay] Video recording started -> {video_path} ({args.fps} fps)", flush=True)

    completed = False
    with _windows_keep_awake():
        try:
            completed = run_ussr_vs_steam_ai(
                args.hud_url,
                args.engine_url,
                max_steps=args.max_steps,
                profile_path=args.profile,
            )
            # Capture 2.5 seconds of the final Game Over Victory screen before stopping video!
            if recorder is not None:
                time.sleep(2.5)
        finally:
            if recorder is not None:
                stats = recorder.stop()
                print(f"[online_selfplay] Video saved -> {stats}", flush=True)

    raise SystemExit(0 if completed else 1)


if __name__ == "__main__":
    main()
