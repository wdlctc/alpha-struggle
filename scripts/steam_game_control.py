#!/usr/bin/env python3
"""CLI for Playdek Steam Twilight Struggle automated menu navigation (Exit / Create / Restart / Sync Setup).

Examples:
    # Exit current game (Forfeit) back to Offline Game List
    .venv/bin/python scripts/steam_game_control.py --action exit

    # Create & start a new Offline US vs AI game and wait for US Setup
    .venv/bin/python scripts/steam_game_control.py --action create

    # Full cycle: Exit/Forfeit -> Create & Start -> Wait for Setup -> Sync :8771 Shadow Engine
    .venv/bin/python scripts/steam_game_control.py --action restart
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.perception import ScreenPerceptor
from alpha_struggle.steam_bridge.playdek_menu import (
    create_new_offline_game,
    exit_current_game,
    restart_fresh_game,
    sync_fresh_setup_to_shadow,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Playdek Steam Twilight Struggle menu lifecycle controller")
    p.add_argument("--action", choices=("exit", "create", "restart", "sync-setup"), required=True)
    p.add_argument("--hud-url", default="http://127.0.0.1:8770")
    p.add_argument("--engine-url", default="http://127.0.0.1:8771")
    p.add_argument("--keep-save", action="store_true", help="Use EXIT GAME instead of FORFEIT GAME")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    perc = ScreenPerceptor()
    if args.action == "exit":
        ok = exit_current_game(args.hud_url, perc, forfeit=not args.keep_save)
        sys.exit(0 if ok else 1)
    elif args.action == "create":
        ok = create_new_offline_game(args.hud_url, perc, wait_for_us_setup=True)
        if ok:
            sync_fresh_setup_to_shadow(args.hud_url, args.engine_url, perc, seed=args.seed)
        sys.exit(0 if ok else 1)
    elif args.action == "sync-setup":
        sync_fresh_setup_to_shadow(args.hud_url, args.engine_url, perc, seed=args.seed)
    elif args.action == "restart":
        restart_fresh_game(
            args.hud_url,
            args.engine_url,
            perceptor=perc,
            forfeit=not args.keep_save,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
