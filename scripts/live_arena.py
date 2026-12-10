#!/usr/bin/env python3
"""AlphaStruggle Live Visual Self-Play Broadcast Arena.

Runs real-time visual AI-vs-AI matches on the C++20 Deluxe Twilight Struggle engine
with AlphaStruggle v2 (plus optional IS-MCTS and DeepStruggle HF ladder champions),
serving a Cold War Command Center SVG World Map + live policy probabilities + critic
win-rate chart over HTTP on localhost.

Usage:
    .venv/bin/python scripts/live_arena.py --checkpoint runs/h100_v2/latest.pt --port 8765
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.ema import ModelEMA
from alpha_struggle.engine_loader import DEEPSTRUGGLE_ROOT, ensure_deepstruggle_on_path, load_ts_engine
from alpha_struggle.features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from alpha_struggle.ladder import DEFAULT_CACHE_DIR, LADDER_CATALOG, DeepStruggleLadderOpponent
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.search import InformationSetTreeSearch, SearchConfig

ts = load_ts_engine()
ensure_deepstruggle_on_path()
from bindings.action_encoder import ActionEncoder  # type: ignore[import-not-found]


def load_rules_static() -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    rules_dir = DEEPSTRUGGLE_ROOT / "rules"
    with (rules_dir / "map.json").open("r", encoding="utf-8") as f:
        map_data = json.load(f)
    with (rules_dir / "cards.json").open("r", encoding="utf-8") as f:
        cards_list = json.load(f)
    cards_by_id = {int(c["id"]): c for c in cards_list}
    return map_data, cards_by_id


MAP_DATA, CARDS_BY_ID = load_rules_static()


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ArenaController:
    """Thread-safe game engine + multi-agent controller for live visual self-play."""

    def __init__(
        self,
        checkpoint_path: str,
        obs_features: int = 4,
        device: torch.device | str = "cpu",
    ):
        self.lock = threading.Lock()
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self.obs_features = int(obs_features)

        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        mcfg = ModelConfig(**payload["model_cfg"])
        self.alpha_model = AlphaStruggleNet(mcfg).to(self.device)
        self.alpha_model.load_state_dict(payload["model"], strict=True)
        if "ema" in payload:
            ema = ModelEMA(self.alpha_model)
            ema.load_state_dict(payload["ema"])
            ema.copy_to(self.alpha_model)
        self.alpha_model.eval()
        self.alpha_meta = {
            "update": int(payload.get("update_count", 0)),
            "decisions": int(payload.get("total_decisions", 0)),
            "version": "v3 Side-Split" if mcfg.side_split else "v2",
        }

        self._ladder_cache: dict[str, DeepStruggleLadderOpponent] = {}
        self._searchers: dict[str, InformationSetTreeSearch] = {}

        # Match state
        self.us_agent = "alpha_v2"
        self.ussr_agent = "alpha_v2"
        self.seed = 2026
        self.state = ts.GameState()
        self.step_count = 0
        self.playing = True
        self.step_delay = 0.55
        self.history: list[dict[str, Any]] = []
        self.win_prob_curve: list[dict[str, Any]] = []
        self.last_top_candidates: list[dict[str, Any]] = []
        self.last_changed_countries: list[int] = []
        self.last_action_desc = "Game initialized"
        self.last_actor_side = ""

        self.reset_game(seed=self.seed, us_agent=self.us_agent, ussr_agent=self.ussr_agent)

        # Background stepper thread
        self._stop = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def available_agents(self) -> list[dict[str, str]]:
        ver = self.alpha_meta.get("version", "v2")
        agents = [
            {"id": "alpha_v2", "label": f"AlphaStruggle {ver} (u={self.alpha_meta['update']}, Greedy)"},
            {"id": "alpha_v2_mcts", "label": f"AlphaStruggle {ver} (IS-MCTS 16 sims)"},
            {"id": "heuristic", "label": "HeuristicBot (Rule)"},
            {"id": "strategic", "label": "StrategicBot (Rule)"},
        ]
        # Add locally cached DeepStruggle HF ladder champions
        for rid in ("e8_50m", "e8_100m", "e8_300m", "e8_1b", "e8_13b_1539", "e81_b6_1573", "e9_20b_1636"):
            rung = LADDER_CATALOG[rid]
            assert rung.hf_path is not None
            local_f = DEFAULT_CACHE_DIR / rung.hf_path.replace("/", "__")
            if local_f.exists():
                agents.append({"id": f"hf:{rid}", "label": rung.label})
        return agents

    def _get_ladder_opp(self, rung_id: str) -> DeepStruggleLadderOpponent:
        if rung_id not in self._ladder_cache:
            rung = LADDER_CATALOG[rung_id]
            assert rung.hf_path is not None
            local_f = DEFAULT_CACHE_DIR / rung.hf_path.replace("/", "__")
            self._ladder_cache[rung_id] = DeepStruggleLadderOpponent(local_f, rung.label, self.device)
        return self._ladder_cache[rung_id]

    def _get_searcher(self, key: str) -> InformationSetTreeSearch:
        if key not in self._searchers:
            scfg = SearchConfig(
                num_simulations=16,
                max_root_candidates=4,
                beta=0.06,
                obs_features=self.obs_features,
                seed=777,
            )
            self._searchers[key] = InformationSetTreeSearch(self.alpha_model, cfg=scfg, device=self.device)
        return self._searchers[key]

    def reset_game(
        self,
        seed: int | None = None,
        us_agent: str | None = None,
        ussr_agent: str | None = None,
    ) -> None:
        with self.lock:
            if seed is not None:
                self.seed = int(seed)
            if us_agent is not None:
                self.us_agent = us_agent
            if ussr_agent is not None:
                self.ussr_agent = ussr_agent
            self.state = ts.GameState()
            ts.Engine.init_game(self.state, self.seed)
            while not ts.Engine.is_terminal(self.state) and self.state.ctx().decision_player == ts.Player.NONE:
                if not ts.Engine.auto_advance_step(self.state):
                    break
            self.step_count = 0
            self.history = []
            self.win_prob_curve = [{"step": 0, "turn": int(self.state.turn), "us_win_prob": 0.5, "vp": int(self.state.victory_points)}]
            self.last_top_candidates = []
            self.last_changed_countries = []
            self.last_action_desc = f"New match started (Seed #{self.seed})"
            self.last_actor_side = ""

    def _snapshot_influences(self) -> list[tuple[int, int]]:
        out = []
        for i in range(84):
            c = self.state.get_country(i)
            out.append((int(c.us_influence), int(c.ussr_influence)))
        return out

    @torch.no_grad()
    def _eval_alpha(self, player: Any) -> tuple[np.ndarray, np.ndarray, float]:
        obs_np = np.asarray(
            ts.extract_observation_features(self.state, player, self.obs_features),
            dtype=np.float32,
        )[:BASE_OBS_SIZE]
        mask_np = np.asarray(ts.Engine.get_flat_action_mask(self.state, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        out = self.alpha_model(obs_t, action_mask=mask_t, opp_true_hand=None)
        probs = F.softmax(out["logits"].float(), dim=-1).squeeze(0).cpu().numpy()
        val = float(out["value"].float().item())
        return probs, mask_np, val

    def step_once(self) -> bool:
        with self.lock:
            if ts.Engine.is_terminal(self.state):
                self.playing = False
                return False

            dec_p = self.state.ctx().decision_player
            if dec_p == ts.Player.NONE:
                ts.Engine.auto_advance_step(self.state)
                return True

            is_us = dec_p == ts.Player.US
            side_str = "US" if is_us else "USSR"
            agent_id = self.us_agent if is_us else self.ussr_agent

            prev_inf = self._snapshot_influences()

            # Always query AlphaStruggle's critic & policy for live broadcast telemetry
            alpha_probs, alpha_mask, alpha_val = self._eval_alpha(dec_p)
            us_val = alpha_val if is_us else -alpha_val
            us_win_prob = float(np.clip(0.5 * (us_val + 1.0), 0.01, 0.99))

            # Select actual move according to seated agent (compute names BEFORE stepping!)
            if agent_id == "alpha_v2":
                legal = np.flatnonzero(alpha_mask > 0)
                chosen_flat = int(legal[np.argmax(alpha_probs[legal])])
                probs_for_hud = alpha_probs
                mask_for_hud = alpha_mask
                act_name = ActionEncoder.get_action_name(self.state, chosen_flat)
                do_step = lambda: ts.Engine.step_flat(self.state, chosen_flat, auto_advance=True)
            elif agent_id == "alpha_v2_mcts":
                searcher = self._get_searcher(side_str)
                chosen_flat = int(searcher.select_action(self.state))
                probs_for_hud = alpha_probs
                mask_for_hud = alpha_mask
                act_name = ActionEncoder.get_action_name(self.state, chosen_flat)
                do_step = lambda: ts.Engine.step_flat(self.state, chosen_flat, auto_advance=True)
            elif agent_id.startswith("hf:"):
                rid = agent_id.split(":", 1)[1]
                opp = self._get_ladder_opp(rid)
                obs_np = np.asarray(ts.extract_observation_features(self.state, dec_p, opp.obs_features), dtype=np.float32)
                mask_np = np.asarray(ts.Engine.get_flat_action_mask(self.state, False, opp.macro_influence), dtype=np.uint8)
                chosen_flat = int(opp.act_batch(obs_np[None, :], mask_np[None, :], greedy=True)[0])
                probs_for_hud = alpha_probs
                mask_for_hud = alpha_mask
                act_name = ActionEncoder.get_action_name(self.state, chosen_flat)
                do_step = lambda: ts.Engine.step_flat(self.state, chosen_flat, auto_advance=True, macro_influence=opp.macro_influence)
            else:
                from alpha_struggle.eval import _make_baseline_bot, _select_bot_micro_action
                bot = _make_baseline_bot(agent_id, side_str)
                ma = _select_bot_micro_action(ts, bot, self.state)
                chosen_flat = int(ts.encode_micro_action(self.state, ma))
                probs_for_hud = alpha_probs
                mask_for_hud = alpha_mask
                act_name = ActionEncoder.get_action_name(self.state, chosen_flat)
                do_step = lambda: ts.Engine.step(self.state, ma, auto_advance=True)

            # Build Top-5 candidate readout BEFORE stepping state so names match current decision
            legal_h = np.flatnonzero(mask_for_hud > 0)
            top_idx = legal_h[np.argsort(-probs_for_hud[legal_h])[:5]]
            self.last_top_candidates = [
                {
                    "action_id": int(a),
                    "name": ActionEncoder.get_action_name(self.state, int(a)),
                    "prob": round(float(probs_for_hud[int(a)]), 4),
                    "chosen": int(a) == chosen_flat,
                }
                for a in top_idx
            ]

            do_step()

            new_inf = self._snapshot_influences()
            self.last_changed_countries = [i for i in range(84) if new_inf[i] != prev_inf[i]]
            self.step_count += 1
            self.last_actor_side = side_str
            self.last_action_desc = f"[{side_str} | {agent_id}] {act_name}"
            self.history.append(
                {
                    "step": self.step_count,
                    "turn": int(self.state.turn),
                    "ar": int(self.state.action_round),
                    "side": side_str,
                    "agent": agent_id,
                    "desc": act_name,
                    "vp": int(self.state.victory_points),
                    "defcon": int(self.state.defcon),
                    "us_win_prob": round(us_win_prob, 3),
                }
            )
            if len(self.history) > 120:
                self.history = self.history[-120:]

            self.win_prob_curve.append(
                {
                    "step": self.step_count,
                    "turn": int(self.state.turn),
                    "us_win_prob": round(us_win_prob, 3),
                    "vp": int(self.state.victory_points),
                }
            )
            if len(self.win_prob_curve) > 400:
                self.win_prob_curve = self.win_prob_curve[-400:]
            return True

    def _run_loop(self) -> None:
        while not self._stop:
            if self.playing:
                try:
                    progressed = self.step_once()
                except Exception:
                    traceback.print_exc()
                    self.playing = False
                    progressed = False
                if not progressed:
                    time.sleep(0.25)
                else:
                    time.sleep(max(0.05, self.step_delay))
            else:
                time.sleep(0.1)

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            st = self.state
            ctx = st.ctx()
            countries = []
            for i in range(84):
                c = st.get_country(i)
                info = ts.MapData.get_country_info(i)
                stab = int(info["stability"])
                us_i = int(c.us_influence)
                ussr_i = int(c.ussr_influence)
                ctrl = "US" if us_i >= ussr_i + stab else ("USSR" if ussr_i >= us_i + stab else "NONE")
                countries.append(
                    {
                        "id": i,
                        "us": us_i,
                        "ussr": ussr_i,
                        "ctrl": ctrl,
                    }
                )

            us_hand = []
            ussr_hand = []
            active_cards = []
            for cid in range(1, 111):
                loc = st.get_card_location(cid)
                cmeta = CARDS_BY_ID.get(cid, {})
                card_obj = {
                    "id": cid,
                    "name": cmeta.get("name", f"Card #{cid}"),
                    "ops": int(cmeta.get("ops", 0)),
                    "side": cmeta.get("side", "neutral"),
                    "is_scoring": "may not be held" in str(cmeta.get("description", "")).lower(),
                }
                if loc in (ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.HAND_US_KNOWN):
                    us_hand.append(card_obj)
                elif loc in (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN):
                    ussr_hand.append(card_obj)
                if cid in (int(ctx.resolving_card), int(ctx.pending_op_card)):
                    active_cards.append(card_obj)

            is_term = bool(ts.Engine.is_terminal(st))
            ending_reason = str(ts.game_ending_reason(st)) if is_term else ""
            util = float(ts.Engine.get_terminal_utility(st)) if is_term else 0.0
            winner = "US" if util > 0 else ("USSR" if util < 0 else ("DRAW" if is_term else ""))

            return {
                "seed": self.seed,
                "step": self.step_count,
                "playing": self.playing,
                "speed": self.step_delay,
                "us_agent": self.us_agent,
                "ussr_agent": self.ussr_agent,
                "agents": self.available_agents(),
                "turn": int(st.turn),
                "ar": int(st.action_round),
                "phase": str(st.current_phase).split(".")[-1],
                "decision_player": "US" if ctx.decision_player == ts.Player.US else ("USSR" if ctx.decision_player == ts.Player.USSR else "NONE"),
                "decision_type": str(ctx.decision_type).split(".")[-1],
                "vp": int(st.victory_points),
                "defcon": int(st.defcon),
                "us_mil_ops": int(st.us_mil_ops),
                "ussr_mil_ops": int(st.ussr_mil_ops),
                "us_space": int(st.us_space_track),
                "ussr_space": int(st.ussr_space_track),
                "china_holder": "US" if st.china_card_holder == ts.Player.US else "USSR",
                "china_playable": bool(st.china_card_playable),
                "is_terminal": is_term,
                "winner": winner,
                "ending_reason": ending_reason,
                "countries": countries,
                "changed_countries": self.last_changed_countries,
                "us_hand": us_hand,
                "ussr_hand": ussr_hand,
                "active_cards": active_cards,
                "top_candidates": self.last_top_candidates,
                "last_action": self.last_action_desc,
                "last_actor": self.last_actor_side,
                "history": self.history[-28:],
                "win_prob_curve": self.win_prob_curve,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AlphaStruggle — Live Visual Self-Play Arena</title>
<style>
  :root {
    --bg: #0a0f1c;
    --panel: #111827;
    --panel2: #162033;
    --border: #24324a;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --us: #3b82f6;
    --us-bg: #1d4ed8;
    --ussr: #ef4444;
    --ussr-bg: #b91c1c;
    --gold: #f59e0b;
    --green: #10b981;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  header {
    background: linear-gradient(90deg, #0f172a 0%, #1e1b4b 50%, #1f1116 100%);
    border-bottom: 1px solid var(--border);
    padding: 8px 14px;
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand { font-weight: 800; font-size: 15px; letter-spacing: 0.4px; display: flex; align-items: center; gap: 8px; }
  .badge-live {
    background: #dc2626; color: #fff; font-size: 10px; font-weight: 700;
    padding: 2px 6px; border-radius: 999px; letter-spacing: 0.8px;
    animation: pulse 1.6s infinite;
  }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.45; } }
  .controls { display: flex; align-items: center; gap: 6px; margin-left: auto; flex-wrap: wrap; }
  button, select, input {
    background: #1e293b; color: var(--text); border: 1px solid #334155;
    border-radius: 6px; padding: 5px 9px; font-size: 12px; cursor: pointer;
  }
  button:hover { background: #334155; }
  button.primary { background: #2563eb; border-color: #3b82f6; font-weight: 600; }
  button.primary:hover { background: #1d4ed8; }
  .hud-strip {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 6px 14px;
    display: flex;
    align-items: center;
    gap: 16px;
    font-size: 12px;
    flex-wrap: wrap;
  }
  .metric { display: flex; align-items: center; gap: 6px; }
  .metric .lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  .metric .val { font-weight: 700; font-size: 13px; }
  .defcon-pill {
    padding: 2px 8px; border-radius: 5px; font-weight: 800; font-size: 12px;
  }
  .defcon-5, .defcon-4 { background: #065f46; color: #a7f3d0; }
  .defcon-3 { background: #92400e; color: #fde68a; }
  .defcon-2 { background: #991b1b; color: #fecaca; box-shadow: 0 0 10px rgba(239,68,68,0.7); }
  .defcon-1 { background: #dc2626; color: #fff; }
  .vp-bar-wrap { width: 170px; height: 10px; background: #1e293b; border-radius: 999px; position: relative; overflow: hidden; border: 1px solid #334155; }
  .vp-bar-mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #94a3b8; }
  .vp-bar-fill { position: absolute; top: 0; bottom: 0; transition: all 0.25s; }
  .main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 370px;
    min-height: 0;
  }
  .board-wrap {
    position: relative;
    background: radial-gradient(circle at 45% 40%, #111c33 0%, #070b14 100%);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  #map-svg { width: 100%; height: 100%; flex: 1; display: block; }
  .action-banner {
    background: rgba(15, 23, 42, 0.92);
    border-top: 1px solid var(--border);
    padding: 7px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
  }
  .sidebar {
    background: var(--panel);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow-y: auto;
    padding: 10px;
    gap: 10px;
  }
  .card-box {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .card-box h3 {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between;
  }
  .cand-row { margin-bottom: 5px; font-size: 12px; }
  .cand-top { display: flex; justify-content: space-between; margin-bottom: 2px; }
  .cand-bar-bg { height: 6px; background: #0f172a; border-radius: 4px; overflow: hidden; }
  .cand-bar { height: 100%; background: #38bdf8; border-radius: 4px; transition: width 0.2s; }
  .cand-row.chosen .cand-bar { background: #10b981; }
  .cand-row.chosen .cand-top { color: #6ee7b7; font-weight: 700; }
  .hand-grid { display: flex; flex-wrap: wrap; gap: 4px; }
  .card-chip {
    font-size: 11px; padding: 3px 6px; border-radius: 5px; border: 1px solid #334155;
    background: #1e293b; display: inline-flex; align-items: center; gap: 4px;
  }
  .card-chip.us { border-color: #3b82f6; background: rgba(37, 99, 235, 0.22); }
  .card-chip.ussr { border-color: #ef4444; background: rgba(220, 38, 38, 0.22); }
  .card-chip.neutral { border-color: #94a3b8; background: rgba(148, 163, 184, 0.16); }
  .card-chip.scoring { border-color: #f59e0b; background: rgba(245, 158, 11, 0.22); }
  .card-chip.active { box-shadow: 0 0 8px #f59e0b; border-width: 2px; font-weight: 700; }
  .ops-dot {
    font-weight: 800; font-size: 10px; background: rgba(0,0,0,0.45);
    padding: 0 4px; border-radius: 3px;
  }
  .log-list { max-height: 185px; overflow-y: auto; font-size: 11px; display: flex; flex-direction: column; gap: 3px; }
  .log-item { padding: 3px 5px; border-radius: 4px; background: rgba(15, 23, 42, 0.55); display: flex; gap: 6px; }
  .log-item .side-US { color: #60a5fa; font-weight: 700; min-width: 34px; }
  .log-item .side-USSR { color: #f87171; font-weight: 700; min-width: 34px; }
  .winner-banner {
    background: linear-gradient(90deg, #92400e, #b45309);
    color: #fff; font-weight: 800; padding: 6px 12px; border-radius: 6px;
    font-size: 13px; text-align: center;
  }
  @keyframes flashStroke {
    0% { stroke: #fde047; stroke-width: 3.5; }
    100% { stroke: #fde047; stroke-width: 1.8; }
  }
  .country-flash rect.box { animation: flashStroke 0.8s ease-out infinite alternate; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge-live" id="live-badge">LIVE</span>
    AlphaStruggle — Deluxe Self-Play Broadcast
  </div>
  <div class="controls">
    <label style="font-size:11px;color:#93c5fd">US:</label>
    <select id="us-select"></select>
    <label style="font-size:11px;color:#fca5a5">USSR:</label>
    <select id="ussr-select"></select>
    <input id="seed-input" type="number" value="2026" style="width:74px" title="Game Seed" />
    <button class="primary" onclick="newMatch()">New Match</button>
    <button id="play-btn" onclick="togglePlay()">Pause</button>
    <button onclick="stepOnce()">Step</button>
    <select id="speed-select" onchange="setSpeed(this.value)">
      <option value="0.15">Fast (0.15s)</option>
      <option value="0.45" selected>Normal (0.45s)</option>
      <option value="0.9">Slow (0.9s)</option>
      <option value="1.6">Broadcast (1.6s)</option>
    </select>
  </div>
</header>

<div class="hud-strip">
  <div class="metric"><span class="lbl">Turn</span><span class="val" id="h-turn">1</span></div>
  <div class="metric"><span class="lbl">AR</span><span class="val" id="h-ar">0</span></div>
  <div class="metric"><span class="lbl">Phase</span><span class="val" id="h-phase">SETUP</span></div>
  <div class="metric">
    <span class="lbl">DEFCON</span>
    <span class="defcon-pill defcon-5" id="h-defcon">5</span>
  </div>
  <div class="metric">
    <span class="lbl">VP</span>
    <span class="val" id="h-vp">0</span>
    <div class="vp-bar-wrap"><div class="vp-bar-fill" id="vp-fill"></div><div class="vp-bar-mid"></div></div>
  </div>
  <div class="metric"><span class="lbl">MilOps</span><span class="val" id="h-mil">US 0 / USSR 0</span></div>
  <div class="metric"><span class="lbl">Space</span><span class="val" id="h-space">US 0 / USSR 0</span></div>
  <div class="metric"><span class="lbl">China</span><span class="val" id="h-china">USSR</span></div>
  <div class="metric" style="margin-left:auto"><span class="lbl">Step</span><span class="val" id="h-step">0</span></div>
</div>

<div class="main">
  <div class="board-wrap">
    <svg id="map-svg" viewBox="0 0 1000 620" preserveAspectRatio="xMidYMid meet"></svg>
    <div class="action-banner">
      <div id="last-action" style="font-weight:600">Initializing...</div>
      <div id="turn-to-act" style="font-size:12px;color:#94a3b8"></div>
    </div>
  </div>
  <div class="sidebar">
    <div id="winner-box" class="winner-banner" style="display:none"></div>

    <div class="card-box">
      <h3><span>Critic Win Probability (US vs USSR)</span><span id="win-prob-lbl">50.0% US</span></h3>
      <svg id="win-chart" viewBox="0 0 340 76" style="width:100%;height:76px;display:block;background:#0b1220;border-radius:6px"></svg>
    </div>

    <div class="card-box">
      <h3><span>AlphaStruggle Top-5 Candidate Policy</span><span id="dec-type-lbl"></span></h3>
      <div id="cand-list"></div>
    </div>

    <div class="card-box">
      <h3><span style="color:#60a5fa">US Hand</span><span id="us-hand-cnt">0</span></h3>
      <div class="hand-grid" id="us-hand"></div>
    </div>

    <div class="card-box">
      <h3><span style="color:#f87171">USSR Hand</span><span id="ussr-hand-cnt">0</span></h3>
      <div class="hand-grid" id="ussr-hand"></div>
    </div>

    <div class="card-box" style="flex:1;min-height:130px">
      <h3><span>Play-by-Play Feed</span><span id="seed-lbl"></span></h3>
      <div class="log-list" id="log-list"></div>
    </div>
  </div>
</div>

<script>
const REGION_COLORS = {
  "Europe": "#475569",
  "Middle East": "#0e7490",
  "Asia": "#c2410c",
  "Southeast Asia": "#7c2d12",
  "Africa": "#a16207",
  "Central America": "#15803d",
  "South America": "#065f46"
};
const SHORT_NAMES = {
  "United Kingdom": "UK",
  "West Germany": "W. Ger",
  "East Germany": "E. Ger",
  "Czechoslovakia": "Czech",
  "West African States": "W. Afr",
  "SE African States": "SE Afr",
  "Dominican Rep": "Dom. R.",
  "Spain/Portugal": "Spain/P",
  "Laos/Cambodia": "Laos/C",
  "Saharan States": "Sahara",
  "Saudi Arabia": "Saudi",
  "South Africa": "S. Afr",
  "South Korea": "S. Korea",
  "North Korea": "N. Korea",
  "Gulf States": "Gulf St."
};

let MAP_META = null;
let AGENTS_POPULATED = false;

async function initMap() {
  const resp = await fetch("/api/map");
  MAP_META = await resp.json();
  const svg = document.getElementById("map-svg");
  const ns = "http://www.w3.org/2000/svg";
  const byName = {};
  MAP_META.countries.forEach(c => { byName[c.name] = c; });

  // Draw borders
  const edgeG = document.createElementNS(ns, "g");
  edgeG.setAttribute("stroke", "#2a3b57");
  edgeG.setAttribute("stroke-width", "1.1");
  edgeG.setAttribute("opacity", "0.72");
  const seen = new Set();
  MAP_META.countries.forEach(c => {
    (c.neighbours || []).forEach(nb => {
      const other = byName[nb];
      if (!other) return;
      const key = c.id < other.id ? `${c.id}-${other.id}` : `${other.id}-${c.id}`;
      if (seen.has(key)) return;
      seen.add(key);
      // Skip wrap-around lines across the Pacific if too wide
      if (Math.abs(c.pos[0] - other.pos[0]) > 500) return;
      const line = document.createElementNS(ns, "line");
      line.setAttribute("x1", c.pos[0]);
      line.setAttribute("y1", c.pos[1]);
      line.setAttribute("x2", other.pos[0]);
      line.setAttribute("y2", other.pos[1]);
      edgeG.appendChild(line);
    });
  });
  svg.appendChild(edgeG);

  // Superpower anchors
  const spData = [
    { name: "USA", x: 75, y: 155, fill: "#1d4ed8", stroke: "#60a5fa" },
    { name: "USSR", x: 645, y: 55, fill: "#b91c1c", stroke: "#f87171" }
  ];
  spData.forEach(sp => {
    const g = document.createElementNS(ns, "g");
    const r = document.createElementNS(ns, "rect");
    r.setAttribute("x", sp.x - 24); r.setAttribute("y", sp.y - 12);
    r.setAttribute("width", 48); r.setAttribute("height", 24);
    r.setAttribute("rx", 4); r.setAttribute("fill", sp.fill);
    r.setAttribute("stroke", sp.stroke); r.setAttribute("stroke-width", "1.5");
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", sp.x); t.setAttribute("y", sp.y + 4);
    t.setAttribute("text-anchor", "middle"); t.setAttribute("fill", "#fff");
    t.setAttribute("font-size", "9"); t.setAttribute("font-weight", "800");
    t.textContent = sp.name;
    g.appendChild(r); g.appendChild(t);
    svg.appendChild(g);
  });

  // Draw 84 countries
  const nodeG = document.createElementNS(ns, "g");
  MAP_META.countries.forEach(c => {
    const [x, y] = c.pos;
    const w = 38, h = 22;
    const g = document.createElementNS(ns, "g");
    g.setAttribute("id", `c-${c.id}`);
    g.setAttribute("transform", `translate(${x - w/2}, ${y - h/2})`);

    const regKey = (c.subregions || []).includes("Southeast Asia") ? "Southeast Asia" : c.region;
    const bandColor = REGION_COLORS[regKey] || "#475569";

    const box = document.createElementNS(ns, "rect");
    box.setAttribute("class", "box");
    box.setAttribute("width", w); box.setAttribute("height", h);
    box.setAttribute("rx", 2.5);
    box.setAttribute("fill", "#111827");
    box.setAttribute("stroke", c.battleground ? "#a855f7" : "#475569");
    box.setAttribute("stroke-width", c.battleground ? "1.6" : "0.9");
    g.appendChild(box);

    const band = document.createElementNS(ns, "rect");
    band.setAttribute("width", w); band.setAttribute("height", 7.5);
    band.setAttribute("rx", 2);
    band.setAttribute("fill", c.battleground ? "#7e22ce" : bandColor);
    g.appendChild(band);

    const stabBox = document.createElementNS(ns, "rect");
    stabBox.setAttribute("x", w - 7.5); stabBox.setAttribute("y", 0);
    stabBox.setAttribute("width", 7.5); stabBox.setAttribute("height", 7.5);
    stabBox.setAttribute("fill", "#0f172a");
    g.appendChild(stabBox);

    const stabTxt = document.createElementNS(ns, "text");
    stabTxt.setAttribute("x", w - 3.7); stabTxt.setAttribute("y", 5.6);
    stabTxt.setAttribute("text-anchor", "middle"); stabTxt.setAttribute("fill", "#fde68a");
    stabTxt.setAttribute("font-size", "5.5"); stabTxt.setAttribute("font-weight", "800");
    stabTxt.textContent = c.stability;
    g.appendChild(stabTxt);

    const nameTxt = document.createElementNS(ns, "text");
    nameTxt.setAttribute("x", 1.8); nameTxt.setAttribute("y", 5.6);
    nameTxt.setAttribute("fill", "#f8fafc");
    nameTxt.setAttribute("font-size", "4.6"); nameTxt.setAttribute("font-weight", "700");
    const label = SHORT_NAMES[c.name] || (c.name.length > 9 ? c.name.slice(0, 8) + "." : c.name);
    nameTxt.textContent = label;
    g.appendChild(nameTxt);

    // US box (left) & USSR box (right)
    const usRect = document.createElementNS(ns, "rect");
    usRect.setAttribute("class", "us-bg");
    usRect.setAttribute("x", 1.5); usRect.setAttribute("y", 9);
    usRect.setAttribute("width", 16.5); usRect.setAttribute("height", 11.5);
    usRect.setAttribute("rx", 1.5); usRect.setAttribute("fill", "#0f172a");
    g.appendChild(usRect);

    const usTxt = document.createElementNS(ns, "text");
    usTxt.setAttribute("class", "us-txt");
    usTxt.setAttribute("x", 9.8); usTxt.setAttribute("y", 17.5);
    usTxt.setAttribute("text-anchor", "middle"); usTxt.setAttribute("fill", "#60a5fa");
    usTxt.setAttribute("font-size", "8.2"); usTxt.setAttribute("font-weight", "800");
    g.appendChild(usTxt);

    const urRect = document.createElementNS(ns, "rect");
    urRect.setAttribute("class", "ur-bg");
    urRect.setAttribute("x", 20); urRect.setAttribute("y", 9);
    urRect.setAttribute("width", 16.5); urRect.setAttribute("height", 11.5);
    urRect.setAttribute("rx", 1.5); urRect.setAttribute("fill", "#0f172a");
    g.appendChild(urRect);

    const urTxt = document.createElementNS(ns, "text");
    urTxt.setAttribute("class", "ur-txt");
    urTxt.setAttribute("x", 28.2); urTxt.setAttribute("y", 17.5);
    urTxt.setAttribute("text-anchor", "middle"); urTxt.setAttribute("fill", "#f87171");
    urTxt.setAttribute("font-size", "8.2"); urTxt.setAttribute("font-weight", "800");
    g.appendChild(urTxt);

    const title = document.createElementNS(ns, "title");
    title.textContent = `${c.name} (Stab ${c.stability}${c.battleground ? ", Battleground" : ""})`;
    g.appendChild(title);
    nodeG.appendChild(g);
  });
  svg.appendChild(nodeG);
}

function renderWinChart(curve) {
  const svg = document.getElementById("win-chart");
  const W = 340, H = 76;
  const ns = "http://www.w3.org/2000/svg";
  svg.innerHTML = "";
  const mid = document.createElementNS(ns, "line");
  mid.setAttribute("x1", 0); mid.setAttribute("x2", W);
  mid.setAttribute("y1", H/2); mid.setAttribute("y2", H/2);
  mid.setAttribute("stroke", "#334155"); mid.setAttribute("stroke-dasharray", "3,3");
  svg.appendChild(mid);

  if (!curve || curve.length < 2) return;
  const pts = curve.map((pt, idx) => {
    const x = (idx / Math.max(curve.length - 1, 1)) * (W - 8) + 4;
    const y = (1 - pt.us_win_prob) * (H - 12) + 6;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const poly = document.createElementNS(ns, "polyline");
  poly.setAttribute("fill", "none");
  poly.setAttribute("stroke", "#38bdf8");
  poly.setAttribute("stroke-width", "2");
  poly.setAttribute("points", pts);
  svg.appendChild(poly);

  const last = curve[curve.length - 1];
  document.getElementById("win-prob-lbl").textContent =
    `${(last.us_win_prob * 100).toFixed(1)}% US / ${((1 - last.us_win_prob) * 100).toFixed(1)}% USSR`;
}

function renderHand(elId, cntId, cards, activeIds) {
  document.getElementById(cntId).textContent = `${cards.length} cards`;
  const el = document.getElementById(elId);
  el.innerHTML = cards.map(c => {
    const cls = [
      "card-chip",
      c.is_scoring ? "scoring" : c.side,
      activeIds.has(c.id) ? "active" : ""
    ].join(" ");
    return `<span class="${cls}"><span class="ops-dot">${c.ops}</span>${c.name}</span>`;
  }).join("");
}

function updateUI(s) {
  if (!AGENTS_POPULATED && s.agents) {
    AGENTS_POPULATED = true;
    const usSel = document.getElementById("us-select");
    const urSel = document.getElementById("ussr-select");
    s.agents.forEach(a => {
      usSel.add(new Option(a.label, a.id));
      urSel.add(new Option(a.label, a.id));
    });
    usSel.value = s.us_agent;
    urSel.value = s.ussr_agent;
  }

  document.getElementById("h-turn").textContent = s.turn;
  document.getElementById("h-ar").textContent = s.ar;
  document.getElementById("h-phase").textContent = s.phase;
  document.getElementById("h-step").textContent = s.step;
  document.getElementById("h-mil").textContent = `US ${s.us_mil_ops} / USSR ${s.ussr_mil_ops}`;
  document.getElementById("h-space").textContent = `US ${s.us_space} / USSR ${s.ussr_space}`;
  document.getElementById("h-china").textContent = `${s.china_holder}${s.china_playable ? " (Up)" : " (Down)"}`;
  document.getElementById("seed-lbl").textContent = `Seed #${s.seed}`;

  const dEl = document.getElementById("h-defcon");
  dEl.textContent = s.defcon;
  dEl.className = `defcon-pill defcon-${s.defcon}`;

  const vp = s.vp;
  document.getElementById("h-vp").textContent = vp > 0 ? `+${vp} US` : (vp < 0 ? `${vp} USSR` : "0");
  const fill = document.getElementById("vp-fill");
  const pct = Math.min(50, Math.abs(vp) / 20 * 50);
  if (vp >= 0) {
    fill.style.left = "50%"; fill.style.width = `${pct}%`; fill.style.background = "#3b82f6";
  } else {
    fill.style.left = `${50 - pct}%`; fill.style.width = `${pct}%`; fill.style.background = "#ef4444";
  }

  document.getElementById("play-btn").textContent = s.playing ? "Pause" : "Play";
  document.getElementById("live-badge").textContent = s.playing ? "LIVE" : "PAUSED";
  document.getElementById("last-action").textContent = s.last_action;
  document.getElementById("turn-to-act").textContent = s.is_terminal
    ? `GAME OVER — ${s.winner} WINS (${s.ending_reason})`
    : `Next: ${s.decision_player} · ${s.decision_type}`;

  const wBox = document.getElementById("winner-box");
  if (s.is_terminal) {
    wBox.style.display = "block";
    wBox.textContent = `🏆 ${s.winner} VICTORY — ${s.ending_reason} (Turn ${s.turn}, VP ${s.vp})`;
  } else {
    wBox.style.display = "none";
  }

  // Update 84 countries
  const changed = new Set(s.changed_countries || []);
  s.countries.forEach(c => {
    const g = document.getElementById(`c-${c.id}`);
    if (!g) return;
    if (changed.has(c.id)) g.classList.add("country-flash");
    else g.classList.remove("country-flash");

    const usBg = g.querySelector(".us-bg");
    const usTxt = g.querySelector(".us-txt");
    const urBg = g.querySelector(".ur-bg");
    const urTxt = g.querySelector(".ur-txt");

    usTxt.textContent = c.us > 0 ? c.us : "";
    urTxt.textContent = c.ussr > 0 ? c.ussr : "";
    usBg.setAttribute("fill", c.ctrl === "US" ? "#2563eb" : (c.us > 0 ? "#172554" : "#0b1220"));
    usTxt.setAttribute("fill", c.ctrl === "US" ? "#ffffff" : "#60a5fa");
    urBg.setAttribute("fill", c.ctrl === "USSR" ? "#dc2626" : (c.ussr > 0 ? "#450a0a" : "#0b1220"));
    urTxt.setAttribute("fill", c.ctrl === "USSR" ? "#ffffff" : "#f87171");
  });

  // Update candidate bars
  document.getElementById("dec-type-lbl").textContent = s.last_actor || "";
  document.getElementById("cand-list").innerHTML = (s.top_candidates || []).map(c => `
    <div class="cand-row ${c.chosen ? 'chosen' : ''}">
      <div class="cand-top"><span>${c.name}</span><span>${(c.prob*100).toFixed(1)}%</span></div>
      <div class="cand-bar-bg"><div class="cand-bar" style="width:${(c.prob*100).toFixed(1)}%"></div></div>
    </div>
  `).join("");

  const activeIds = new Set((s.active_cards || []).map(x => x.id));
  renderHand("us-hand", "us-hand-cnt", s.us_hand || [], activeIds);
  renderHand("ussr-hand", "ussr-hand-cnt", s.ussr_hand || [], activeIds);
  renderWinChart(s.win_prob_curve);

  const logEl = document.getElementById("log-list");
  logEl.innerHTML = (s.history || []).slice().reverse().map(h => `
    <div class="log-item">
      <span style="color:#64748b">T${h.turn}.${h.ar}</span>
      <span class="side-${h.side}">${h.side}</span>
      <span>${h.desc}</span>
    </div>
  `).join("");
}

async function poll() {
  try {
    const r = await fetch("/api/state");
    const s = await r.json();
    updateUI(s);
  } catch (e) {}
}

async function togglePlay() {
  await fetch("/api/toggle", { method: "POST" });
  poll();
}
async function stepOnce() {
  await fetch("/api/step", { method: "POST" });
  poll();
}
async function setSpeed(v) {
  await fetch(`/api/speed?delay=${encodeURIComponent(v)}`, { method: "POST" });
}
async function newMatch() {
  const us = document.getElementById("us-select").value;
  const ussr = document.getElementById("ussr-select").value;
  const seed = document.getElementById("seed-input").value || Math.floor(Math.random()*100000);
  await fetch(`/api/new?seed=${encodeURIComponent(seed)}&us=${encodeURIComponent(us)}&ussr=${encodeURIComponent(ussr)}`, { method: "POST" });
  poll();
}

initMap().then(() => {
  poll();
  setInterval(poll, 300);
});
</script>
</body>
</html>
"""


def make_handler(ctrl: ArenaController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/map":
                self._send_json(MAP_DATA)
            elif parsed.path == "/api/state":
                self._send_json(ctrl.get_snapshot())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/api/toggle":
                with ctrl.lock:
                    ctrl.playing = not ctrl.playing
                self._send_json({"playing": ctrl.playing})
            elif parsed.path == "/api/step":
                with ctrl.lock:
                    ctrl.playing = False
                ctrl.step_once()
                self._send_json({"ok": True})
            elif parsed.path == "/api/speed":
                delay = float(qs.get("delay", ["0.45"])[0])
                with ctrl.lock:
                    ctrl.step_delay = max(0.05, min(5.0, delay))
                self._send_json({"delay": ctrl.step_delay})
            elif parsed.path == "/api/new":
                seed = int(qs.get("seed", [str(int(time.time()) % 100000)])[0])
                us = qs.get("us", [ctrl.us_agent])[0]
                ussr = qs.get("ussr", [ctrl.ussr_agent])[0]
                ctrl.reset_game(seed=seed, us_agent=us, ussr_agent=ussr)
                with ctrl.lock:
                    ctrl.playing = True
                self._send_json({"ok": True, "seed": seed})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaStruggle Live Visual Self-Play Arena")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--obs-features", type=int, default=4)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    dev = _resolve_device(args.device)
    ctrl = ArenaController(args.checkpoint, obs_features=args.obs_features, device=dev)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(f"[live_arena] Serving AlphaStruggle Live Self-Play Arena at http://{args.host}:{args.port} (device={dev})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
