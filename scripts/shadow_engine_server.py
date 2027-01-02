#!/usr/bin/env python3
"""Lightweight HTTP JSON server hosting `ShadowEngineBridge` (C++20 ts_engine + PyTorch).

Useful on Windows where `ts_engine` runs in WSL2 Ubuntu while `scripts/steam_passplay.py`
runs natively on Windows for Steam screen capture (`mss`), OCR (`RapidOCR`), and mouse actuation.

Usage (inside WSL2):
    ~/.venvs/alpha-struggle/bin/python scripts/shadow_engine_server.py \
        --checkpoint hf:e81_b6_1573 --host 127.0.0.1 --port 8771
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.steam_bridge.shadow_sync import ShadowEngineBridge


def make_handler(bridge: ShadowEngineBridge, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def _send_json(self, obj: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/health"):
                with lock:
                    self._send_json({"ok": True, "summary": bridge.summary()})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            data = self._read_json()
            try:
                with lock:
                    if parsed.path == "/reset":
                        bridge.reset(seed=int(data.get("seed", 2026)))
                        self._send_json({"ok": True, "synced_turns": dict(bridge.synced_turns)})
                    elif parsed.path == "/waiting_for_die_roll":
                        self._send_json({"roll_info": bridge.waiting_for_die_roll()})
                    elif parsed.path == "/sync_observed_hand":
                        res = bridge.sync_observed_hand(
                            str(data["side"]),
                            list(data.get("card_ids", [])),
                            mark_known=bool(data.get("mark_known", False)),
                            preserve_min_size=bool(data.get("preserve_min_size", False)),
                        )
                        self._send_json({"result": res, "synced_turns": dict(bridge.synced_turns)})
                    elif parsed.path == "/propose_action":
                        prop = bridge.propose_action()
                        self._send_json({"proposal": prop.to_dict() if prop is not None else None})
                    elif parsed.path == "/commit_action":
                        rec = bridge.commit_action(int(data["flat_action_id"]))
                        self._send_json({"record": rec})
                    elif parsed.path == "/commit_die_roll":
                        rec = bridge.commit_die_roll(int(data["roller_die"]), int(data.get("opp_die", 0)))
                        self._send_json({"record": rec})
                    elif parsed.path == "/ensure_card_in_hand":
                        res = bridge.ensure_card_in_hand(
                            str(data["side"]),
                            int(data["card_id"]),
                            force_from_opp=bool(data.get("force_from_opp", False)),
                        )
                        self._send_json(res)
                    elif parsed.path == "/legal_actions":
                        self._send_json({"actions": bridge.legal_actions()})
                    elif parsed.path == "/sync_scalars":
                        res = bridge.sync_scalars(
                            vp=data.get("vp"),
                            defcon=data.get("defcon"),
                            us_mil_ops=data.get("us_mil_ops"),
                            ussr_mil_ops=data.get("ussr_mil_ops"),
                            us_space=data.get("us_space"),
                            ussr_space=data.get("ussr_space"),
                        )
                        self._send_json(res)
                    elif parsed.path == "/sync_board_countries":
                        res = bridge.sync_board_countries(
                            countries_map=data.get("countries") or {},
                            china_card_holder=data.get("china_card_holder"),
                            china_card_playable=data.get("china_card_playable"),
                        )
                        self._send_json(res)
                    elif parsed.path == "/sync_peeked_cards":
                        res = bridge.sync_peeked_cards(list(data.get("card_ids") or []))
                        self._send_json(res)
                    elif parsed.path == "/sync_grain_sales_card":
                        res = bridge.sync_grain_sales_card(int(data["card_id"]))
                        self._send_json(res)
                    elif parsed.path == "/sync_reshuffle":
                        res = bridge.sync_reshuffle()
                        self._send_json(res)
                    elif parsed.path == "/cancel_unavailable_space":
                        res = bridge.cancel_unavailable_space()
                        self._send_json(res)
                    elif parsed.path == "/sync_active_effects":
                        res = bridge.sync_active_effects(
                            active_card_ids=list(data.get("active_card_ids") or []),
                            purge_us=data.get("purge_us"),
                            purge_ussr=data.get("purge_ussr"),
                            cmc_us=data.get("cmc_us"),
                            cmc_ussr=data.get("cmc_ussr"),
                            clear_missing=bool(data.get("clear_missing", True)),
                            clear_flags=list(data.get("clear_flags") or []),
                        )
                        self._send_json(res)
                    elif parsed.path == "/import_board_state":
                        res = bridge.import_board_state(data)
                        self._send_json(res)
                    elif parsed.path == "/save_checkpoint":
                        p_out = data.get("path") or (str(bridge.autosave_path) if bridge.autosave_path else str(ROOT / "cache" / "shadow_checkpoint.json"))
                        self._send_json(bridge.save_checkpoint(p_out))
                    elif parsed.path == "/load_checkpoint":
                        p_in = data.get("path") or (str(bridge.autosave_path) if bridge.autosave_path else str(ROOT / "cache" / "shadow_checkpoint.json"))
                        self._send_json(bridge.load_checkpoint(p_in))
                    elif parsed.path == "/summary":
                        self._send_json(bridge.summary())
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="ShadowEngineBridge HTTP RPC server")
    p.add_argument("--checkpoint", type=str, required=True, help="Local .pt checkpoint or hf:<rung_id> (e.g. hf:e81_b6_1573)")
    p.add_argument("--obs-features", type=int, default=4)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8771)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--mcts", action="store_true")
    p.add_argument(
        "--state-file",
        type=str,
        default=str(ROOT / "cache" / "shadow_checkpoint.json"),
        help="Auto-save/auto-resume mid-game ts_engine checkpoint JSON (pass empty string to disable)",
    )
    args = p.parse_args()

    bridge = ShadowEngineBridge(
        checkpoint_path=args.checkpoint,
        obs_features=args.obs_features,
        device=args.device,
        use_mcts=args.mcts,
        autosave_path=args.state_file or None,
    )
    lock = threading.Lock()
    # Use single-threaded HTTPServer (NOT ThreadingHTTPServer): every handler already serializes on `lock`,
    # and spawning a fresh OS thread per HTTP request into PyTorch CPU (Intel MKL / oneDNN) leaks ~80 MB of
    # per-thread scratchpad commit memory per call on Windows (>50 GB over 6 games -> OOM ArrayMemoryError)!
    class _SingleThreadEngineServer(HTTPServer):
        allow_reuse_address = True

    server = _SingleThreadEngineServer((args.host, args.port), make_handler(bridge, lock))
    print(
        f"[shadow_engine_server] Serving {bridge.model_label} at http://{args.host}:{args.port} (device={bridge.device})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
