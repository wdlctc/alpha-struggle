"""Exact C++20 ts_engine shadow-state synchronizer for external Steam Pass & Play matches.

Why a shadow engine?
In local Pass & Play, our AlphaStruggle v2 model chooses EVERY move for BOTH US and USSR.
The only external stochasticity injected by Steam's local client is:
  1. Dealt hands (at Turn 1 setup & Turn 2..10 refills — observed directly via hand-tray OCR).
  2. Die rolls (Coup / Realignment / Space / War / Trap — observed via die/log OCR or 1-click fallback).

Synchronizing these two external signals into our C++20 `ts_engine.GameState` preserves 100%
exact internal state (all 84 countries, discard/removed piles, ongoing event flags, pending stacks)
so AlphaStruggle v2 receives a noise-free 3,824-dim observation at every single decision.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from alpha_struggle.ema import ModelEMA
from alpha_struggle.engine_loader import DEEPSTRUGGLE_ROOT, ensure_deepstruggle_on_path, load_ts_engine
from alpha_struggle.features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.search import InformationSetTreeSearch, SearchConfig

ts = load_ts_engine()
ensure_deepstruggle_on_path()
from bindings.action_encoder import ActionEncoder  # type: ignore[import-not-found]


def load_card_catalog() -> dict[int, dict[str, Any]]:
    with (DEEPSTRUGGLE_ROOT / "rules" / "cards.json").open("r", encoding="utf-8") as f:
        cards = json.load(f)
    return {int(c["id"]): c for c in cards}


def load_country_catalog() -> dict[int, dict[str, Any]]:
    with (DEEPSTRUGGLE_ROOT / "rules" / "map.json").open("r", encoding="utf-8") as f:
        m = json.load(f)
    return {int(c["id"]): c for c in m["countries"]}


CARDS_BY_ID = load_card_catalog()
COUNTRIES_BY_ID = load_country_catalog()


@dataclass
class ProposedAction:
    flat_action_id: int
    action_name: str
    side: str  # "US" | "USSR"
    decision_type: str
    phase: str
    turn: int
    ar: int
    ui_intent: str  # "select_card" | "play_mode" | "op_mode" | "country" | "confirm_done" | "branch" | "region" | "defcon" | "roll_die"
    target_card_id: int | None = None
    target_card_name: str = ""
    target_country_id: int | None = None
    target_country_name: str = ""
    semantic_button: str = ""
    us_win_prob: float = 0.5
    top_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_ui_intent(state: Any, flat_id: int) -> dict[str, Any]:
    """Decode a flat action index into an explicit UI click intent for the Steam client."""
    ma = ts.decode_flat_action(state, int(flat_id))
    dt = ma.decision_type
    dt_name = str(dt).split(".")[-1]

    is_done = bool(ma.is_confirm_done()) if callable(ma.is_confirm_done) else bool(ma.is_confirm_done)
    if is_done or flat_id == int(ts.FLAT_CONFIRM_DONE):
        return {"ui_intent": "confirm_done", "semantic_button": "confirm_done"}

    if dt == ts.DecisionType.SELECT_CARD:
        cid = int(ma.primary_id)
        cname = CARDS_BY_ID.get(cid, {}).get("name", f"Card #{cid}")
        return {
            "ui_intent": "select_card",
            "target_card_id": cid,
            "target_card_name": cname,
        }

    if dt == ts.DecisionType.SELECT_PLAY_MODE:
        res_idx = int(ma.primary_id)
        res_map = {
            int(ts.Resolution.EVENT): "play_mode_event",
            int(ts.Resolution.SPACE): "play_mode_space",
            int(ts.Resolution.OPS_INFLUENCE): "play_mode_ops_influence",
            int(ts.Resolution.OPS_COUP): "play_mode_ops_coup",
            int(ts.Resolution.OPS_REALIGN): "play_mode_ops_realign",
        }
        return {
            "ui_intent": "play_mode",
            "semantic_button": res_map.get(res_idx, f"play_mode_{res_idx}"),
        }

    if dt == ts.DecisionType.SELECT_OP_MODE:
        op_idx = int(ma.primary_id)
        op_map = {
            int(ts.OpMode.INFLUENCE): "op_mode_influence",
            int(ts.OpMode.COUP): "op_mode_coup",
            int(ts.OpMode.REALIGN): "op_mode_realign",
        }
        return {
            "ui_intent": "op_mode",
            "semantic_button": op_map.get(op_idx, f"op_mode_{op_idx}"),
        }

    if dt == ts.DecisionType.CHOOSE_TIMING_BRANCH:
        tb_idx = int(ma.primary_id)
        tb_map = {
            int(ts.TimingBranch.OPS_FIRST): "play_mode_ops_first",
            int(ts.TimingBranch.EVENT_FIRST): "play_mode_event_first",
        }
        return {
            "ui_intent": "play_mode",
            "semantic_button": tb_map.get(tb_idx, f"branch_{tb_idx}"),
        }

    if dt == ts.DecisionType.POINT_NODE:
        nid = int(ma.primary_id)
        nname = COUNTRIES_BY_ID.get(nid, {}).get("name", f"Country #{nid}")
        return {
            "ui_intent": "country",
            "target_country_id": nid,
            "target_country_name": nname,
        }

    if dt == ts.DecisionType.CHOOSE_BRANCH:
        return {
            "ui_intent": "branch",
            "semantic_button": f"branch_{int(ma.primary_id)}",
        }

    if dt == ts.DecisionType.ROLL_DIE:
        return {"ui_intent": "roll_die", "semantic_button": "roll_die"}

    # Fallback: check flat slot ranges for region / defcon
    if flat_id >= int(ts.FLAT_DEFCON_VALUE) and flat_id < int(ts.FLAT_DEFCON_VALUE) + 5:
        dval = int(flat_id - int(ts.FLAT_DEFCON_VALUE)) + 1
        return {"ui_intent": "defcon", "semantic_button": f"defcon_{dval}"}

    if flat_id >= int(ts.FLAT_REGION) and flat_id < int(ts.FLAT_REGION) + 7:
        r_names = ["europe", "asia", "middle_east", "central_america", "south_america", "africa", "southeast_asia"]
        ridx = int(flat_id - int(ts.FLAT_REGION))
        rname = r_names[ridx] if 0 <= ridx < len(r_names) else f"region_{ridx}"
        return {"ui_intent": "region", "semantic_button": f"region_{rname}"}

    return {"ui_intent": dt_name.lower(), "semantic_button": dt_name.lower()}


class ShadowEngineBridge:
    """Maintains an exact C++20 ts_engine shadow state synchronized to an external Steam Pass & Play game."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        obs_features: int = 4,
        device: str = "auto",
        use_mcts: bool = False,
        mcts_sims: int = 16,
    ):
        self.checkpoint_path = str(checkpoint_path)
        self.obs_features = int(obs_features)
        self.use_mcts = bool(use_mcts)
        self.mcts_sims = int(mcts_sims)

        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        mcfg = ModelConfig(**payload["model_cfg"])
        self.model = AlphaStruggleNet(mcfg).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        if "ema" in payload:
            ema = ModelEMA(self.model)
            ema.load_state_dict(payload["ema"])
            ema.copy_to(self.model)
        self.model.eval()
        self.model_update = int(payload.get("update_count", 0))

        self._searcher: InformationSetTreeSearch | None = None
        self.state = ts.GameState()
        self.step_count = 0
        self.history: list[dict[str, Any]] = []
        self.synced_turns: dict[str, int] = {"US": 0, "USSR": 0}
        self.reset(seed=2026)

    def _get_searcher(self) -> InformationSetTreeSearch:
        if self._searcher is None:
            scfg = SearchConfig(
                num_simulations=self.mcts_sims,
                max_root_candidates=4,
                beta=0.06,
                obs_features=self.obs_features,
                seed=777,
            )
            self._searcher = InformationSetTreeSearch(self.model, cfg=scfg, device=self.device)
        return self._searcher

    def reset(self, seed: int = 2026) -> None:
        self.state = ts.GameState()
        ts.Engine.init_game(self.state, int(seed))
        self.advance_deterministic()
        self.step_count = 0
        self.history = []
        self.synced_turns = {"US": 0, "USSR": 0}

    def advance_deterministic(self) -> None:
        """Advance engine through deterministic automatic phases, STOPPING at any ROLL_DIE or player decision."""
        guard = 0
        while not ts.Engine.is_terminal(self.state) and guard < 128:
            ctx = self.state.ctx()
            if ctx.decision_player != ts.Player.NONE:
                break
            if ctx.decision_type == ts.DecisionType.ROLL_DIE:
                # Pause so external Steam die roll can be observed and injected!
                break
            if not ts.Engine.auto_advance_step(self.state):
                break
            guard += 1

    def waiting_for_die_roll(self) -> dict[str, Any] | None:
        """Return die-roll prompt info if the shadow engine is paused waiting for an external Steam die roll."""
        if ts.Engine.is_terminal(self.state):
            return None
        ctx = self.state.ctx()
        if ctx.decision_player == ts.Player.NONE and ctx.decision_type == ts.DecisionType.ROLL_DIE:
            rtype = str(ctx.pending_roll_type).split(".")[-1]
            needs_two = ctx.pending_roll_type in (
                ts.RollType.REALIGNMENT,
                ts.RollType.SUMMIT,
                ts.RollType.OLYMPIC_GAMES,
            )
            actor = "US" if ctx.roll_actor == ts.Player.US else ("USSR" if ctx.roll_actor == ts.Player.USSR else "NONE")
            target_id = int(ctx.roll_target)
            target_name = COUNTRIES_BY_ID.get(target_id, {}).get("name", "") if 0 <= target_id < 84 else ""
            return {
                "roll_type": rtype,
                "actor": actor,
                "target_country": target_name,
                "needs_two_dice": bool(needs_two),
            }
        return None

    def get_hand_ids(self, side: str) -> list[int]:
        locs = (
            (ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.HAND_US_KNOWN)
            if side == "US"
            else (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN)
        )
        return [cid for cid in range(1, 111) if self.state.get_card_location(cid) in locs]

    def sync_observed_hand(self, side: str, observed_card_ids: list[int]) -> dict[str, Any]:
        """Reconcile the shadow engine's hand for `side` to match the exact cards observed on Steam's screen.

        Any card currently in `side`'s shadow hand that is NOT in `observed_card_ids` is returned to
        DRAW_DECK; any card in `observed_card_ids` not yet in `side`'s shadow hand is moved from
        DRAW_DECK (or opponent's unknown hand during Turn 1 setup before opponent's hand is synced)
        into `side`'s hand.
        """
        side = side.upper()
        if side not in ("US", "USSR"):
            raise ValueError(f"Invalid side: {side}")
        target_loc = ts.CardLocation.HAND_US_UNKNOWN if side == "US" else ts.CardLocation.HAND_USSR_UNKNOWN
        known_loc = ts.CardLocation.HAND_US_KNOWN if side == "US" else ts.CardLocation.HAND_USSR_KNOWN
        opp_unknown = ts.CardLocation.HAND_USSR_UNKNOWN if side == "US" else ts.CardLocation.HAND_US_UNKNOWN

        obs_set = {int(c) for c in observed_card_ids if 1 <= int(c) <= 110}
        cur_hand = set(self.get_hand_ids(side))

        removed_from_hand = sorted(cur_hand - obs_set)
        added_to_hand = sorted(obs_set - cur_hand)

        # Return stale cards in shadow hand back to draw deck
        for cid in removed_from_hand:
            self.state.set_card_location(cid, ts.CardLocation.DRAW_DECK)

        # Move newly observed cards into target hand (swapping from opponent unknown hand if needed)
        swapped_from_opp: list[int] = []
        for cid in added_to_hand:
            prev_loc = self.state.get_card_location(cid)
            if prev_loc == opp_unknown:
                swapped_from_opp.append(cid)
            if prev_loc != known_loc:
                self.state.set_card_location(cid, target_loc)

        # If we took cards from opponent's unknown hand (e.g., Turn 1 initial deal before syncing opponent),
        # replenish opponent's unknown hand count from draw deck so hand counts remain legal.
        if swapped_from_opp:
            deck_candidates = [
                c
                for c in range(1, 111)
                if self.state.get_card_location(c) == ts.CardLocation.DRAW_DECK and c not in obs_set
            ]
            for idx, _ in enumerate(swapped_from_opp):
                if idx < len(deck_candidates):
                    self.state.set_card_location(deck_candidates[idx], opp_unknown)

        self.synced_turns[side] = int(self.state.turn)
        return {
            "side": side,
            "turn": int(self.state.turn),
            "hand_size": len(self.get_hand_ids(side)),
            "added": [CARDS_BY_ID[c]["name"] for c in added_to_hand],
            "removed": [CARDS_BY_ID[c]["name"] for c in removed_from_hand],
            "swapped_from_opp": [CARDS_BY_ID[c]["name"] for c in swapped_from_opp],
        }

    def queue_forced_deal(self, side: str, next_cards: list[int]) -> None:
        """Queue exact cards for the next deal refill using ts_engine's native `set_forced_deal`."""
        player = ts.Player.US if side.upper() == "US" else ts.Player.USSR
        self.state.set_forced_deal(player, [int(c) for c in next_cards])

    @torch.no_grad()
    def propose_action(self) -> ProposedAction | None:
        """Query AlphaStruggle v2 for the next decision in the synchronized shadow state."""
        self.advance_deterministic()
        if ts.Engine.is_terminal(self.state):
            return None
        if self.waiting_for_die_roll() is not None:
            return None

        ctx = self.state.ctx()
        dec_p = ctx.decision_player
        if dec_p == ts.Player.NONE:
            return None

        is_us = dec_p == ts.Player.US
        side_str = "US" if is_us else "USSR"

        obs_np = np.asarray(
            ts.extract_observation_features(self.state, dec_p, self.obs_features),
            dtype=np.float32,
        )[:BASE_OBS_SIZE]
        mask_np = np.asarray(
            ts.Engine.get_flat_action_mask(self.state, False, False),
            dtype=np.uint8,
        )[:BASE_ACTION_SIZE]

        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        out = self.model(obs_t, action_mask=mask_t, opp_true_hand=None)
        probs = F.softmax(out["logits"].float(), dim=-1).squeeze(0).cpu().numpy()
        val = float(out["value"].float().item())
        us_val = val if is_us else -val
        us_win_prob = float(np.clip(0.5 * (us_val + 1.0), 0.01, 0.99))

        legal = np.flatnonzero(mask_np > 0)
        if len(legal) == 0:
            return None

        if self.use_mcts and len(legal) > 1:
            chosen_flat = int(self._get_searcher().select_action(self.state))
        else:
            chosen_flat = int(legal[np.argmax(probs[legal])])

        act_name = ActionEncoder.get_action_name(self.state, chosen_flat)
        top_idx = legal[np.argsort(-probs[legal])[:5]]
        top_cands = [
            {
                "action_id": int(a),
                "name": ActionEncoder.get_action_name(self.state, int(a)),
                "prob": round(float(probs[int(a)]), 4),
                "chosen": int(a) == chosen_flat,
            }
            for a in top_idx
        ]

        decoded = _decode_ui_intent(self.state, chosen_flat)
        return ProposedAction(
            flat_action_id=chosen_flat,
            action_name=act_name,
            side=side_str,
            decision_type=str(ctx.decision_type).split(".")[-1],
            phase=str(self.state.current_phase).split(".")[-1],
            turn=int(self.state.turn),
            ar=int(self.state.action_round),
            ui_intent=decoded["ui_intent"],
            target_card_id=decoded.get("target_card_id"),
            target_card_name=decoded.get("target_card_name", ""),
            target_country_id=decoded.get("target_country_id"),
            target_country_name=decoded.get("target_country_name", ""),
            semantic_button=decoded.get("semantic_button", ""),
            us_win_prob=round(us_win_prob, 4),
            top_candidates=top_cands,
        )

    def commit_action(self, flat_action_id: int) -> dict[str, Any]:
        """Commit an executed action into the shadow engine, stopping before any die roll."""
        ctx = self.state.ctx()
        side = "US" if ctx.decision_player == ts.Player.US else "USSR"
        act_name = ActionEncoder.get_action_name(self.state, int(flat_action_id))
        ts.Engine.step_flat(self.state, int(flat_action_id), auto_advance=False)
        self.advance_deterministic()
        self.step_count += 1
        rec = {
            "step": self.step_count,
            "turn": int(self.state.turn),
            "ar": int(self.state.action_round),
            "side": side,
            "action_id": int(flat_action_id),
            "action_name": act_name,
            "vp": int(self.state.victory_points),
            "defcon": int(self.state.defcon),
        }
        self.history.append(rec)
        return rec

    def commit_die_roll(self, roller_die: int, opp_die: int = 0) -> dict[str, Any]:
        """Inject an observed Steam die roll (1..6, plus optional opponent die 1..6) into the shadow engine."""
        roll_info = self.waiting_for_die_roll()
        if roll_info is None:
            raise RuntimeError("Shadow engine is not currently waiting for a die roll")
        a = int(roller_die)
        b = int(opp_die)
        if not (1 <= a <= 6):
            raise ValueError(f"roller_die must be in 1..6, got {a}")
        if roll_info["needs_two_dice"] and not (1 <= b <= 6):
            raise ValueError(f"opp_die must be in 1..6 for {roll_info['roll_type']}, got {b}")

        ma = ts.MicroAction(ts.DecisionType.ROLL_DIE, a, b, 0)
        ts.Engine.step(self.state, ma, auto_advance=False)
        self.advance_deterministic()
        rec = {
            "step": self.step_count,
            "turn": int(self.state.turn),
            "ar": int(self.state.action_round),
            "side": "DIE",
            "action_name": f"Roll {roll_info['roll_type']}: {a}" + (f" vs {b}" if b else ""),
            "vp": int(self.state.victory_points),
            "defcon": int(self.state.defcon),
        }
        self.history.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        st = self.state
        ctx = st.ctx()
        is_term = bool(ts.Engine.is_terminal(st))
        return {
            "model_update": self.model_update,
            "device": str(self.device),
            "use_mcts": self.use_mcts,
            "step": self.step_count,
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
            "us_hand": [{"id": c, "name": CARDS_BY_ID[c]["name"]} for c in self.get_hand_ids("US")],
            "ussr_hand": [{"id": c, "name": CARDS_BY_ID[c]["name"]} for c in self.get_hand_ids("USSR")],
            "synced_turns": dict(self.synced_turns),
            "waiting_for_die": self.waiting_for_die_roll(),
            "is_terminal": is_term,
            "ending_reason": str(ts.game_ending_reason(st)) if is_term else "",
            "history": self.history[-20:],
        }
