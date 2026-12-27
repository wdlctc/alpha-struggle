#!/usr/bin/env python3
"""One-click cross-platform launcher for AlphaStruggle (US) vs Steam Twilight Struggle AI (USSR).

Automatically ensures both local daemons are running:
  1. :8771  `scripts/shadow_engine_server.py` (C++20 shadow engine + AlphaStruggle policy/value net)
  2. :8770  `scripts/steam_passplay.py`       (Steam window capture & click bridge)
then synchronizes the Steam board according to `--mode` and launches `scripts/play_vs_steam_ai.py`.

Usage (macOS & Windows):
  # 1. Smart auto mode (default): NEVER exits an already-open game, and auto-launches Steam TS if closed!
  #    - If Twilight Struggle is closed -> launches Steam App 406290, waits for Main Menu & starts playing
  #    - If you already opened a game on Setup -> syncs USSR Setup & plays
  #    - If you already opened a mid-game (Offline or Online) -> imports live board & plays
  #    - If Steam is at Main Menu / Game List / Game Over -> starts a fresh Offline game
  .venv/bin/python scripts/launch_steam_ai.py

  # 2. Explicit cold startup from closed app (launch Steam TS -> wait for splash/Main Menu -> start & play):
  .venv/bin/python scripts/launch_steam_ai.py --mode startup

  # 3. Explicitly force-exit any current game and create a brand-new Offline game:
  .venv/bin/python scripts/launch_steam_ai.py --mode new

  # 4. Explicitly import an already-open mid-game (Offline or Online):
  .venv/bin/python scripts/launch_steam_ai.py --mode resume

  # 5. Play N consecutive games automatically and save logs:
  .venv/bin/python scripts/launch_steam_ai.py --mode startup --games 5 --log logs/steam_session.log
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_CANDIDATE_CHECKPOINTS = (
    ROOT / "runs" / "h100_v7" / "best.pt",
    ROOT / "runs" / "h100_v6" / "best.pt",
    ROOT / "runs" / "h100_v3" / "best.pt",
    ROOT / "runs" / "h100_v3" / "swa_wide_u19000_u22000.pt",
    ROOT / "runs" / "h100_v3" / "swa_u14600_u16000.pt",
)
DEFAULT_FALLBACK_HF_CHECKPOINT = "hf:e9_20b_1636"
DEFAULT_CHECKPOINT: str | Path = next((p for p in _CANDIDATE_CHECKPOINTS if p.exists()), DEFAULT_FALLBACK_HF_CHECKPOINT)


def _http_probe(url: str, method: str = "GET", timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        data = b"{}" if method == "POST" else None
        headers = {"Content-Type": "application/json"} if method == "POST" else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _wait_ready(url: str, label: str, method: str = "GET", timeout_s: float = 45.0, proc: subprocess.Popen | None = None) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{label} exited prematurely with code {proc.returncode}")
        res = _http_probe(url, method=method, timeout=2.0)
        if res is not None:
            return res
        time.sleep(0.5)
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {label} ({url})")


def _default_device() -> str:
    if sys.platform == "darwin":
        return "mps"
    return "auto"


def _ensure_daemons(
    py_exe: str,
    checkpoint: str,
    device: str,
    engine_host: str,
    engine_port: int,
    hud_host: str,
    hud_port: int,
    mcts: bool,
    profile: str | None,
    restart_daemons: bool,
) -> tuple[list[subprocess.Popen], str, str]:
    engine_url = f"http://{engine_host}:{engine_port}"
    hud_url = f"http://{hud_host}:{hud_port}"
    spawned: list[subprocess.Popen] = []

    engine_meta = None if restart_daemons else _http_probe(f"{engine_url}/summary", method="POST")
    if engine_meta is not None:
        print(
            f"[launch] Reusing running shadow engine at {engine_url} "
            f"(model={engine_meta.get('model_label')}, device={engine_meta.get('device')})",
            flush=True,
        )
    else:
        ckpt_path = Path(checkpoint)
        if not checkpoint.startswith("hf:") and not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\n"
                f"Pass --checkpoint <path-to-.pt> (e.g. runs/h100_v3/swa_u14600_u16000.pt)."
            )
        cmd_eng = [
            py_exe,
            str(ROOT / "scripts" / "shadow_engine_server.py"),
            "--checkpoint",
            str(checkpoint),
            "--device",
            device,
            "--host",
            engine_host,
            "--port",
            str(engine_port),
        ]
        if mcts:
            cmd_eng.append("--mcts")
        print(f"[launch] Starting shadow engine ({engine_url}, device={device})...", flush=True)
        p_eng = subprocess.Popen(cmd_eng, cwd=str(ROOT))
        spawned.append(p_eng)
        engine_meta = _wait_ready(f"{engine_url}/summary", "shadow_engine_server", method="POST", timeout_s=60.0, proc=p_eng)
        print(
            f"[launch] Shadow engine ready: {engine_meta.get('model_label')} on {engine_meta.get('device')}",
            flush=True,
        )

    hud_meta = None if restart_daemons else _http_probe(f"{hud_url}/api/state", method="GET")
    if hud_meta is not None:
        print(f"[launch] Reusing running Steam bridge HUD at {hud_url}", flush=True)
    else:
        cmd_hud = [
            py_exe,
            str(ROOT / "scripts" / "steam_passplay.py"),
            "--engine-url",
            engine_url,
            "--host",
            hud_host,
            "--port",
            str(hud_port),
        ]
        if profile:
            cmd_hud.extend(["--profile", profile])
        print(f"[launch] Starting Steam HUD bridge ({hud_url})...", flush=True)
        p_hud = subprocess.Popen(cmd_hud, cwd=str(ROOT))
        spawned.append(p_hud)
        _wait_ready(f"{hud_url}/api/state", "steam_passplay", method="GET", timeout_s=30.0, proc=p_hud)
        print(f"[launch] Steam HUD bridge ready at {hud_url}", flush=True)

    return spawned, engine_url, hud_url


def _ensure_game_ready(hud_url: str, allow_launch: bool = True, boot_timeout_s: float = 120.0) -> str:
    """Ensure Twilight Struggle is open, past Playdek's splash/loading screen, and return classified screen name."""
    from alpha_struggle.steam_bridge.perception import ScreenPerceptor
    from alpha_struggle.steam_bridge.playdek_menu import _capture_raw, classify_playdek_screen
    from alpha_struggle.steam_bridge.playdek_ui import ocr_roi
    from alpha_struggle.steam_bridge.window_io import find_twilight_window, focus_window, launch_twilight_struggle

    win = find_twilight_window()
    freshly_launched = False
    if win is None:
        if not allow_launch:
            raise RuntimeError(
                "Twilight Struggle window is not open! Launch Twilight Struggle on Steam first (or omit --no-launch-game)."
            )
        win = launch_twilight_struggle(timeout_s=75.0, retry_interval_s=20.0)
        if win is None:
            raise TimeoutError("Timed out after 75s waiting for Twilight Struggle window to appear after Steam launch.")
        freshly_launched = True

    focus_window(win)
    # Give a freshly launched Playdek Unity/Metal window ~4s to finish initializing its GPU surface
    # before the first CGWindowListCreateImage capture (prevents 25s macOS WindowServer stalls!).
    time.sleep(4.0 if freshly_launched else 0.25)

    perceptor = ScreenPerceptor()
    deadline = time.time() + (float(boot_timeout_s) if freshly_launched else 6.0)
    last_scr = "unknown"
    while time.time() < deadline:
        focus_window(win)
        frame = _capture_raw(hud_url)
        if frame is not None:
            full_lines = [t for t, _, _ in ocr_roi(perceptor, frame, [0.05, 0.05, 0.95, 0.95])]
            scr = classify_playdek_screen(full_lines)
            last_scr = scr
            if scr != "unknown":
                if freshly_launched:
                    print(f"[launch] Playdek finished startup -> screen='{scr}'", flush=True)
                return scr
            if freshly_launched:
                print("[launch] Waiting for Playdek splash/loading screen to reach Main Menu...", flush=True)
        time.sleep(1.5 if freshly_launched else 0.5)
    return last_scr


def _detect_auto_mode(hud_url: str, allow_launch: bool = True, prefer_new: bool = False) -> str:
    """Inspect the live Steam screen (cold-launching Steam TS if closed) and pick the safest non-destructive mode.

    NEVER exits an already-open game:
      - closed app (with allow_launch=True) -> launches Steam App 406290, waits for Main Menu -> 'new'
      - in_game + Setup screen -> 'setup'
      - in_game (mid-game / Headline / AR / Online) -> 'resume'
      - main_menu / offline_game_list / create_game / game_over -> 'new'
    """
    from alpha_struggle.steam_bridge.perception import ScreenPerceptor
    from alpha_struggle.steam_bridge.playdek_menu import _capture_raw
    from alpha_struggle.steam_bridge.playdek_ui import ocr_roi

    scr = _ensure_game_ready(hud_url, allow_launch=allow_launch)
    if scr in ("main_menu", "offline_game_list", "online_menu", "create_game", "game_over"):
        print(f"[launch] Mode=auto detected screen='{scr}' -> starting fresh Offline game (mode=new)", flush=True)
        return "new"
    perceptor = ScreenPerceptor()
    frame = _capture_raw(hud_url)
    if frame is None:
        if prefer_new:
            print("[launch] Mode=startup could not capture live frame yet -> using mode=new (fresh game)", flush=True)
            return "new"
        print("[launch] Mode=auto could not capture live frame -> falling back to mode=resume (non-destructive)", flush=True)
        return "resume"
    top_lines = [t.lower() for t, _, _ in ocr_roi(perceptor, frame, [0.22, 0.01, 0.78, 0.14])]
    top_flat = "".join(ch for ch in " ".join(top_lines) if ch.isalnum())
    if "setup" in top_flat or "place7influence" in top_flat or "place7lnfluence" in top_flat:
        print("[launch] Mode=auto detected live Setup screen -> syncing Setup without exiting (mode=setup)", flush=True)
        return "setup"
    print(f"[launch] Mode=auto detected active game (screen='{scr}') -> importing live board without exiting (mode=resume)", flush=True)
    return "resume"


def _dismiss_ts_crash_dialog_macos() -> bool:
    """Safely dismiss ONLY macOS's benign '"TwilightStruggle" quit unexpectedly' crash reporter popup
    so auto-relaunch after a Playdek Unity crash can refocus the new TwilightStruggle window.

    Strictly verifies via OCR that the UserNotificationCenter dialog explicitly mentions
    'TwilightStruggle' AND '意外退出' / 'quit unexpectedly' before clicking '忽略' / 'Ignore' —
    NEVER touches any macOS permission, security, or unrelated system dialog!
    """
    if sys.platform != "darwin":
        return False
    try:
        import Quartz
        import mss
        import numpy as np
        import pyautogui
        from alpha_struggle.steam_bridge.perception import ScreenPerceptor

        wins = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        target_bounds = None
        for w in wins or []:
            if str(w.get("kCGWindowOwnerName") or "") == "UserNotificationCenter":
                b = w.get("kCGWindowBounds") or {}
                bw, bh = int(b.get("Width", 0)), int(b.get("Height", 0))
                if bw >= 120 and bh >= 60:
                    target_bounds = (int(b.get("X", 0)), int(b.get("Y", 0)), bw, bh)
                    break
        if target_bounds is None:
            return False
        bx, by, bw, bh = target_bounds
        with mss.MSS() as sct:
            raw = np.array(sct.grab({"left": bx, "top": by, "width": bw, "height": bh}))[:, :, :3]
        ih, iw = raw.shape[:2]
        scale_x = float(bw) / max(1.0, float(iw))
        scale_y = float(bh) / max(1.0, float(ih))
        res, _ = ScreenPerceptor()._get_ocr()(raw)
        if not res:
            return False
        full_flat = "".join(ch for ch in "".join(str(r[1]) for r in res).lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
        if "twilightstruggle" not in full_flat or not any(
            k in full_flat for k in ("意外退出", "quitunexpectedly", "unexpectedly")
        ):
            return False
        for item in res:
            txt = str(item[1]).strip().lower()
            if txt in ("忽略", "ignore") or "忽略" in txt or "ignore" in txt:
                pts = item[0]
                cx_px = sum(float(pt[0]) for pt in pts) / max(1, len(pts))
                cy_px = sum(float(pt[1]) for pt in pts) / max(1, len(pts))
                sx = int(round(bx + cx_px * scale_x))
                sy = int(round(by + cy_px * scale_y))
                print(
                    f"[launch] Dismissing macOS 'TwilightStruggle quit unexpectedly' crash dialog -> clicking '{item[1]}' at ({sx}, {sy})",
                    flush=True,
                )
                pyautogui.moveTo(sx, sy, duration=0.05)
                pyautogui.mouseDown(x=sx, y=sy, button="left")
                time.sleep(0.06)
                pyautogui.mouseUp(x=sx, y=sy, button="left")
                time.sleep(0.5)
                return True
    except Exception:
        pass
    return False


def _sync_before_play(
    mode: str,
    py_exe: str,
    hud_url: str,
    engine_url: str,
    allow_launch: bool = True,
    side: str = "US",
    opponent: str | None = None,
    on_game_entered: Any = None,
) -> None:
    side_u = str(side or "US").upper()
    _dismiss_ts_crash_dialog_macos()
    if mode in ("auto", "startup"):
        mode = _detect_auto_mode(
            hud_url,
            allow_launch=True if mode == "startup" else allow_launch,
            prefer_new=(mode == "startup"),
        )
    elif allow_launch:
        _ensure_game_ready(hud_url, allow_launch=True)
    if mode == "attach":
        print("[launch] Mode=attach -> skipping Setup/Board sync, attaching directly to shadow state.", flush=True)
        return
    if mode == "resume":
        print(f"[launch] Mode=resume (side={side_u}) -> importing live Steam board state...", flush=True)
        subprocess.run(
            [
                py_exe,
                str(ROOT / "scripts" / "import_steam_state.py"),
                "--hud-url",
                hud_url,
                "--engine-url",
                engine_url,
                "--side",
                side_u,
            ],
            cwd=str(ROOT),
            check=True,
        )
        return

    from alpha_struggle.steam_bridge.perception import ScreenPerceptor
    from alpha_struggle.steam_bridge.playdek_menu import (
        join_online_invite_and_sync,
        restart_fresh_game,
        sync_fresh_setup_to_shadow,
    )

    perceptor = ScreenPerceptor()
    if mode == "new":
        print(f"[launch] Mode=new (side={side_u}) -> creating fresh Offline game & syncing Setup...", flush=True)
        res = restart_fresh_game(hud_url, engine_url, perceptor, side=side_u)
        print(f"[launch] Fresh game ready: phase={res.get('phase') if isinstance(res, dict) else res}", flush=True)
    elif mode == "online_accept":
        print(
            f"[launch] Mode=online_accept (side={side_u}, opponent={opponent or 'any'}) -> waiting to accept Online invite & sync Setup...",
            flush=True,
        )
        res = join_online_invite_and_sync(
            hud_url,
            engine_url,
            perceptor,
            side=side_u,
            opponent=opponent,
            on_game_entered=on_game_entered,
        )
        print(
            f"[launch] Online invite accepted & Setup synced: phase={res.get('phase')}, "
            f"player={res.get('decision_player')}, remaining={res.get('remaining_steps')}",
            flush=True,
        )
    elif mode == "setup":
        print(f"[launch] Mode=setup (side={side_u}) -> syncing Setup from current Steam Setup screen...", flush=True)
        res = sync_fresh_setup_to_shadow(hud_url, engine_url, perceptor, side=side_u)
        print(
            f"[launch] Setup synced: phase={res.get('phase')}, player={res.get('decision_player')}, "
            f"remaining={res.get('remaining_steps')}",
            flush=True,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _run_driver(
    py_exe: str,
    hud_url: str,
    engine_url: str,
    max_steps: int,
    profile: str | None,
    log_path: Path | None,
    side: str = "US",
) -> int:
    side_u = str(side or "US").upper()
    driver_script = "play_ussr_vs_steam_ai.py" if side_u == "USSR" else "play_vs_steam_ai.py"
    cmd = [
        py_exe,
        "-u",
        str(ROOT / "scripts" / driver_script),
        "--hud-url",
        hud_url,
        "--engine-url",
        engine_url,
        "--max-steps",
        str(max_steps),
    ]
    if profile:
        cmd.extend(["--profile", profile])

    if log_path is None:
        return subprocess.run(cmd, cwd=str(ROOT)).returncode

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait(timeout=5)
            raise
        return proc.wait()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="One-click launcher for AlphaStruggle (US) vs Steam Twilight Struggle AI (USSR).",
    )
    p.add_argument(
        "--mode",
        choices=("auto", "startup", "setup", "resume", "attach", "new", "online_accept"),
        default="auto",
        help="auto: smart default (auto-launches Steam TS if closed; keeps open games; creates new game from menu); "
        "startup: explicit cold-start from closed Steam app (AppID 406290) -> Main Menu -> play; "
        "setup: sync current Steam Setup screen; resume: import open mid-game (Offline/Online); "
        "attach: directly resume existing shadow state; new: force-exit current game & create new Offline game; "
        "online_accept: wait in Online GAME LIST, accept incoming invite, and sync Setup.",
    )
    p.add_argument(
        "--opponent",
        type=str,
        default=None,
        help="Optional opponent username filter for --mode online_accept (e.g. sovietunion_robot).",
    )
    p.add_argument(
        "--side",
        choices=("US", "USSR", "us", "ussr"),
        default="US",
        help="Side played by AlphaStruggle AI against Steam built-in AI (default: US).",
    )
    p.add_argument(
        "--no-launch-game",
        action="store_true",
        help="Do not auto-launch Steam Twilight Struggle if the game window is closed.",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to local .pt checkpoint or hf:<rung_id> (default: runs/h100_v3/swa_u14600_u16000.pt).",
    )
    p.add_argument(
        "--device",
        type=str,
        default=_default_device(),
        help="Torch device for shadow engine (default: mps on macOS, auto on Windows/Linux).",
    )
    p.add_argument("--mcts", action="store_true", help="Enable IS-MCTS inside shadow_engine_server.")
    p.add_argument("--max-steps", type=int, default=1000, help="Max US actions per game (default: 1000).")
    p.add_argument("--games", type=int, default=1, help="Number of consecutive games to play (default: 1).")
    p.add_argument(
        "--max-crash-recoveries",
        type=int,
        default=8,
        help="Auto-relaunch Steam TS and restart the game when Playdek's client crashes (exit_code=3); set 0 to disable (default: 8).",
    )
    p.add_argument("--engine-host", default="127.0.0.1")
    p.add_argument("--engine-port", type=int, default=8771)
    p.add_argument("--hud-host", default="127.0.0.1")
    p.add_argument("--hud-port", type=int, default=8770)
    p.add_argument("--profile", type=str, default=None, help="Optional explicit configs/steam_layout_*.json path.")
    p.add_argument("--log", type=str, default=None, help="Optional file path to tee live driver logs (default: auto logs/steam_ai_<timestamp>.log).")
    p.add_argument("--no-log", action="store_true", help="Disable automatic file logging under logs/.")
    p.add_argument("--keep-daemons", action="store_true", help="Leave newly spawned :8771/:8770 daemons running after exit.")
    p.add_argument(
        "--record",
        action="store_true",
        help="Automatically record each game (starting right after invite acceptance / Setup sync) to an H.264 MP4.",
    )
    p.add_argument("--record-fps", type=float, default=5.0, help="Recording framerate for --record (default: 5.0 fps).")
    p.add_argument(
        "--record-dir",
        type=str,
        default=str(ROOT / "recordings"),
        help="Output directory for --record MP4 videos (default: recordings/).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    from alpha_struggle.steam_bridge.window_io import prevent_windows_sleep, select_default_layout_profile

    args = build_parser().parse_args(argv)
    prevent_windows_sleep(True)
    if args.profile is None:
        auto_prof = select_default_layout_profile(ROOT)
        if auto_prof.exists():
            args.profile = str(auto_prof)
    py_exe = sys.executable
    if args.no_log:
        log_path = None
    elif args.log:
        log_path = Path(args.log).expanduser()
    else:
        ts_tag = time.strftime("%Y%m%d_%H%M%S")
        log_path = ROOT / "logs" / f"steam_ai_{ts_tag}.log"
        print(f"[launch] Auto-saving game log to {log_path}", flush=True)
    spawned: list[subprocess.Popen] = []

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt("SIGTERM")

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        prev_sigterm = None

    try:
        spawned, engine_url, hud_url = _ensure_daemons(
            py_exe=py_exe,
            checkpoint=args.checkpoint,
            device=args.device,
            engine_host=args.engine_host,
            engine_port=args.engine_port,
            hud_host=args.hud_host,
            hud_port=args.hud_port,
            mcts=args.mcts,
            profile=args.profile,
            restart_daemons=False,
        )

        target_games = max(1, int(args.games))
        crash_recoveries = 0
        game_idx = 1
        force_startup_next = False
        while game_idx <= target_games:
            cur_mode = (
                "online_accept"
                if args.mode == "online_accept"
                else (
                    "startup"
                    if force_startup_next
                    else (args.mode if game_idx == 1 else "new")
                )
            )
            force_startup_next = False
            if target_games > 1 or crash_recoveries > 0:
                print(f"\n[launch] ========== Game {game_idx}/{target_games} (mode={cur_mode}) ==========", flush=True)
            recorder = None
            recorder_started = False

            def _ensure_recorder_started() -> None:
                nonlocal recorder, recorder_started
                if not args.record or recorder_started:
                    return
                from alpha_struggle.steam_bridge.video_recorder import SteamGameRecorder

                rec_ts = time.strftime("%Y%m%d_%H%M%S")
                rec_path = Path(args.record_dir).expanduser() / f"game_{args.side.upper()}_g{game_idx}_{rec_ts}.mp4"
                recorder = SteamGameRecorder(rec_path, fps=args.record_fps, hud_url=hud_url)
                recorder.start()
                recorder_started = True

            try:
                try:
                    _sync_before_play(
                        cur_mode,
                        py_exe,
                        hud_url,
                        engine_url,
                        allow_launch=not args.no_launch_game,
                        side=args.side.upper(),
                        opponent=args.opponent,
                        on_game_entered=_ensure_recorder_started if args.record else None,
                    )
                except Exception as sync_exc:
                    if args.mode == "online_accept" and "timed out waiting to accept online game invite" in str(sync_exc).lower():
                        print(
                            f"[launch] Online invite still not arrived ({sync_exc}) -> continuing to wait in Online GAME LIST...",
                            flush=True,
                        )
                        time.sleep(3.0)
                        continue
                    if not args.no_launch_game and crash_recoveries < max(0, int(args.max_crash_recoveries)):
                        crash_recoveries += 1
                        print(
                            f"[launch] Startup/menu sync failed ({sync_exc}, recovery {crash_recoveries}/{args.max_crash_recoveries}) -> "
                            f"retrying Game {game_idx}/{target_games} in 6s...",
                            flush=True,
                        )
                        time.sleep(6.0)
                        _dismiss_ts_crash_dialog_macos()
                        force_startup_next = True
                        continue
                    raise
                _ensure_recorder_started()
                cur_log_path = (
                    log_path.with_name(f"{log_path.stem}_g{game_idx}{log_path.suffix}")
                    if (log_path is not None and target_games > 1)
                    else log_path
                )
                rc = _run_driver(
                    py_exe,
                    hud_url,
                    engine_url,
                    args.max_steps,
                    args.profile,
                    cur_log_path,
                    side=args.side.upper(),
                )
            finally:
                if recorder is not None:
                    recorder.stop()
            print(f"[launch] Game {game_idx}/{target_games} finished (exit_code={rc}).", flush=True)
            if rc == 0:
                game_idx += 1
                continue
            if rc == 3 and not args.no_launch_game and crash_recoveries < max(0, int(args.max_crash_recoveries)):
                crash_recoveries += 1
                print(
                    f"[launch] Playdek client crashed (exit_code=3, recovery {crash_recoveries}/{args.max_crash_recoveries}) -> "
                    f"waiting 6s for Steam cloud sync, then auto-relaunching & restarting Game {game_idx}/{target_games}...",
                    flush=True,
                )
                time.sleep(6.0)
                _dismiss_ts_crash_dialog_macos()
                force_startup_next = True
                continue
            return rc
        return 0
    except KeyboardInterrupt:
        print("\n[launch] Interrupted (SIGINT/SIGTERM). Finalizing video & stopping cleanly.", flush=True)
        return 130
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        if spawned and not args.keep_daemons:
            print(f"[launch] Stopping {len(spawned)} spawned background service(s)...", flush=True)
            for proc in reversed(spawned):
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=4)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass


if __name__ == "__main__":
    raise SystemExit(main())
