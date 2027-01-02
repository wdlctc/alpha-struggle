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
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from alpha_struggle.engine_loader import DEEPSTRUGGLE_ROOT, ensure_deepstruggle_on_path, load_ts_engine

_TS_MOD: Any | None = None
_ACTION_ENCODER: Any | None = None


def _get_ts() -> Any:
    global _TS_MOD, _ACTION_ENCODER
    if _TS_MOD is None:
        _TS_MOD = load_ts_engine()
        ensure_deepstruggle_on_path()
        from bindings.action_encoder import ActionEncoder  # type: ignore[import-not-found]

        _ACTION_ENCODER = ActionEncoder
    return _TS_MOD


def _get_action_encoder() -> Any:
    _get_ts()
    return _ACTION_ENCODER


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
    resolving_card_id: int = 0
    resolving_card_name: str = ""
    pending_op_card_id: int = 0
    pending_op_card_name: str = ""
    allow_early_stop: bool = False
    click_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_ui_intent(state: Any, flat_id: int) -> dict[str, Any]:
    """Decode a flat action index into an explicit UI click intent for the Steam client."""
    ts = _get_ts()
    ctx = state.ctx()
    fid = int(flat_id)

    # P42 macro influence ("place in country C until control"): compute exact number of 1-point clicks needed!
    macro_off = int(getattr(ts, "FLAT_MACRO_NODE", 220))
    if fid >= macro_off and fid < macro_off + 84:
        nid = fid - macro_off
        nname = COUNTRIES_BY_ID.get(nid, {}).get("name", f"Country #{nid}")
        c_before = state.get_country(nid)
        clicks = 1
        try:
            probe = state.clone()
            ts.Engine.step_flat(probe, fid, auto_advance=False, macro_influence=True)
            c_after = probe.get_country(nid)
            delta = abs(int(c_after.us_influence) - int(c_before.us_influence)) + abs(
                int(c_after.ussr_influence) - int(c_before.ussr_influence)
            )
            clicks = max(1, delta)
        except Exception:
            clicks = 1
        return {
            "ui_intent": "country",
            "target_country_id": nid,
            "target_country_name": nname,
            "click_count": clicks,
        }

    # Check first-class DEFCON and REGION flat slots BEFORE generic CHOOSE_BRANCH!
    defcon_off = int(ts.FLAT_DEFCON_VALUE)
    if defcon_off <= fid < defcon_off + 5:
        dval = (fid - defcon_off) + 1
        return {"ui_intent": "defcon", "semantic_button": f"defcon_{dval}"}

    region_off = int(ts.FLAT_REGION)
    if region_off <= fid < region_off + 6:
        # Must match ts::Region order: Europe, Asia, Middle East, Africa, Central America, South America
        r_names = ["europe", "asia", "middle_east", "africa", "central_america", "south_america"]
        ridx = fid - region_off
        rname = r_names[ridx] if 0 <= ridx < len(r_names) else f"region_{ridx}"
        return {"ui_intent": "region", "semantic_button": f"region_{rname}"}

    ma = ts.decode_flat_action(state, fid)
    dt = ma.decision_type
    dt_name = str(dt).split(".")[-1]

    is_done = bool(ma.is_confirm_done()) if callable(ma.is_confirm_done) else bool(ma.is_confirm_done)
    if is_done or fid == int(ts.FLAT_CONFIRM_DONE):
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
            "click_count": 1,
        }

    if dt == ts.DecisionType.CHOOSE_BRANCH:
        bid = int(ma.primary_id)
        rcard = int(ctx.resolving_card)
        sem = f"branch_{bid}"
        if rcard == 20:  # Olympic Games
            sem = "olympic_participate" if bid == 0 else "olympic_boycott"
        elif rcard == 16:  # Warsaw Pact Formed
            sem = "warsaw_remove" if bid == 0 else "warsaw_add"
        elif rcard == 100:  # Wargames
            sem = "wargames_end" if bid == 0 else "wargames_continue"
        return {
            "ui_intent": "branch",
            "semantic_button": sem,
        }

    if dt == ts.DecisionType.ROLL_DIE:
        return {"ui_intent": "roll_die", "semantic_button": "roll_die"}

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
        autosave_path: str | Path | None = None,
    ):
        import torch

        ts = _get_ts()
        self.checkpoint_path = str(checkpoint_path)
        self.autosave_path: Path | None = Path(autosave_path) if autosave_path is not None else None
        self.obs_features = int(obs_features)
        self.use_mcts = bool(use_mcts)
        self.mcts_sims = int(mcts_sims)
        self.backend_kind = "alpha_struggle"
        self.model_label = str(checkpoint_path)
        self.macro_influence = False

        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self._ladder_opp: Any | None = None
        self.model: Any | None = None
        self.model_update = 0

        if self.checkpoint_path.startswith("hf:"):
            from alpha_struggle.ladder import LADDER_CATALOG, DeepStruggleLadderOpponent, download_hf_checkpoint

            rid = self.checkpoint_path.split(":", 1)[1]
            if rid not in LADDER_CATALOG or LADDER_CATALOG[rid].hf_path is None:
                raise ValueError(f"Unknown HF ladder checkpoint id: {rid}")
            rung = LADDER_CATALOG[rid]
            assert rung.hf_path is not None
            local_ckpt = download_hf_checkpoint(rung.hf_path)
            opp = DeepStruggleLadderOpponent(local_ckpt, rung.label, self.device)
            self._ladder_opp = opp
            self.obs_features = int(opp.obs_features)
            self.macro_influence = bool(opp.macro_influence)
            self.backend_kind = "deepstruggle_ladder"
            self.model_label = rung.label
        else:
            payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            if isinstance(payload, dict) and "model_cfg" in payload and "model" in payload:
                from alpha_struggle.ema import ModelEMA
                from alpha_struggle.model import AlphaStruggleNet, ModelConfig

                mcfg = ModelConfig(**payload["model_cfg"])
                self.model = AlphaStruggleNet(mcfg).to(self.device)
                self.model.load_state_dict(payload["model"], strict=True)
                if "ema" in payload:
                    ema = ModelEMA(self.model)
                    ema.load_state_dict(payload["ema"])
                    ema.copy_to(self.model)
                self.model.eval()
                self.model_update = int(payload.get("update_count", 0))
                self.model_label = f"AlphaStruggle (u={self.model_update})"
            else:
                from alpha_struggle.ladder import DeepStruggleLadderOpponent

                opp = DeepStruggleLadderOpponent(Path(self.checkpoint_path), Path(self.checkpoint_path).name, self.device)
                self._ladder_opp = opp
                self.obs_features = int(opp.obs_features)
                self.macro_influence = bool(opp.macro_influence)
                self.backend_kind = "deepstruggle_ladder"
                self.model_label = Path(self.checkpoint_path).name

        self._searcher: Any | None = None
        self._card_tracker: Any | None = None
        if self.model is not None and getattr(self.model.cfg, "use_card_belief", False):
            from alpha_struggle.card_tracker import PublicCardBeliefTracker
            self._card_tracker = PublicCardBeliefTracker(1)
        self.state = ts.GameState()
        self.step_count = 0
        self.history: list[dict[str, Any]] = []
        self.synced_turns: dict[str, int] = {"US": 0, "USSR": 0}
        self._space_attempts_by_turn: dict[tuple[int, str], int] = {}
        self._pre_select_card_snapshot: dict[str, Any] | None = None
        self._pre_select_card_id: int | None = None
        if self.autosave_path is not None and self.autosave_path.exists():
            try:
                self.load_checkpoint(self.autosave_path)
            except Exception:
                self.reset(seed=2026)
        else:
            self.reset(seed=2026)

    def _autosave(self) -> None:
        if self.autosave_path is not None:
            try:
                self.save_checkpoint(self.autosave_path)
            except Exception:
                pass

    def save_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Persist exact mid-game ts_engine GameState (including ctx_stack) to disk for crash-resume."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "state": self.state.to_save_dict(),
            "step_count": int(self.step_count),
            "synced_turns": dict(self.synced_turns),
            "history": self.history[-60:],
            "space_attempts_by_turn": {
                f"{t}:{s}": int(n) for (t, s), n in getattr(self, "_space_attempts_by_turn", {}).items()
            },
        }
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(out)
        return {"ok": True, "path": str(out), "turn": int(self.state.turn), "ar": int(self.state.action_round), "step": self.step_count}

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Restore exact mid-game ts_engine GameState from a previously saved checkpoint JSON."""
        ts = _get_ts()
        inp = Path(path)
        payload = json.loads(inp.read_text(encoding="utf-8"))
        self.state = ts.state_from_save_dict(payload["state"])
        self.step_count = int(payload.get("step_count", 0))
        self.synced_turns = dict(payload.get("synced_turns", {"US": 0, "USSR": 0}))
        self.history = list(payload.get("history", []))
        self._space_attempts_by_turn = {}
        for k_sp, v_sp in (payload.get("space_attempts_by_turn") or {}).items():
            if ":" in str(k_sp):
                t_s, side_s = str(k_sp).split(":", 1)
                self._space_attempts_by_turn[(int(t_s), side_s.upper())] = int(v_sp)
        self._pre_select_card_snapshot = None
        self._pre_select_card_id = None
        return {"ok": True, "path": str(inp), "summary": self.summary()}

    def sync_board_countries(
        self,
        countries_map: dict[str, Any],
        china_card_holder: str | None = None,
        china_card_playable: bool | None = None,
    ) -> dict[str, Any]:
        """Overwrite all observed country influence counts in place WITHOUT resetting deck/flags/Space/MilOps."""
        ts = _get_ts()
        cur = self.state.to_save_dict()
        us_arr = cur.get("us_influence") or [0] * 84
        ussr_arr = cur.get("ussr_influence") or [0] * 84
        changed = 0
        for cid_k, pair in (countries_map or {}).items():
            cid = int(cid_k)
            if 0 <= cid < 84 and isinstance(pair, (list, tuple)) and len(pair) == 2:
                u_new = max(0, int(pair[0]))
                r_new = max(0, int(pair[1]))
                if int(us_arr[cid]) != u_new or int(ussr_arr[cid]) != r_new:
                    self.state.set_country(cid, u_new, r_new)
                    changed += 1
        if china_card_holder is not None:
            self.state.china_card_holder = ts.Player.US if str(china_card_holder).upper() == "US" else ts.Player.USSR
        if china_card_playable is not None:
            self.state.china_card_playable = 1 if bool(china_card_playable) else 0
        if changed:
            self._autosave()
        return {"ok": True, "changed_countries": changed}

    def import_board_state(self, data: dict[str, Any]) -> dict[str, Any]:
        """Construct a live mid-game ts_engine.GameState directly from observed Steam board state.

        Enables instant crash-recovery or mid-game takeover from any Steam screenshot without
        needing to replay prior turns from Turn 1 Setup.
        """
        ts = _get_ts()
        st = ts.GameState()
        ts.Engine.init_game(st, int(data.get("seed", 2026)))

        turn = max(1, min(10, int(data.get("turn", 1))))
        ar = max(0, min(8, int(data.get("ar", 1))))
        phase_str = str(data.get("phase", "ACTION_ROUND")).upper()
        player_str = str(data.get("decision_player", "US")).upper()
        phase_enum = getattr(ts.Phase, phase_str, ts.Phase.ACTION_ROUND)
        player_enum = ts.Player.US if player_str == "US" else ts.Player.USSR

        # Make Mid/Late War deck cards available in DRAW_DECK when importing Turn 4+ / Turn 8+
        for cid, meta in CARDS_BY_ID.items():
            if cid == 6:
                continue
            age = str(meta.get("age", meta.get("era", ""))).lower()
            if (turn >= 4 and ("mid" in age)) or (turn >= 8 and ("late" in age)):
                if st.get_card_location(cid) == ts.CardLocation.UNAVAILABLE:
                    st.set_card_location(cid, ts.CardLocation.DRAW_DECK)

        # Optionally preserve prior turn-local & permanent state (Space Track, permanent EffectBits,
        # discard/removed piles, same-turn MilOps/Space attempts, and existing 84 countries when a
        # darkening modal like Quagmire hides the map so OCR sees <8 countries!).
        prev_st = getattr(self, "state", None)
        preserve_any = bool(data.get("preserve_existing", True)) and prev_st is not None and int(prev_st.turn) <= turn
        preserve_prev = preserve_any and int(prev_st.turn) == turn

        # Apply all observed country influence values {cid: [us_inf, ussr_inf]}
        countries_map = data.get("countries") or {}
        pop_in_payload = sum(
            1
            for pair in countries_map.values()
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and (int(pair[0]) > 0 or int(pair[1]) > 0)
        )
        if pop_in_payload >= 8:
            for cid_k, pair in countries_map.items():
                cid = int(cid_k)
                if 0 <= cid < 84 and isinstance(pair, (list, tuple)) and len(pair) == 2:
                    st.set_country(cid, max(0, int(pair[0])), max(0, int(pair[1])))
        elif prev_st is not None:
            prev_d = prev_st.to_save_dict()
            prev_us = prev_d.get("us_influence") or []
            prev_ussr = prev_d.get("ussr_influence") or []
            for cid in range(min(84, len(prev_us), len(prev_ussr))):
                st.set_country(cid, max(0, int(prev_us[cid])), max(0, int(prev_ussr[cid])))
        else:
            for cid_k, pair in countries_map.items():
                cid = int(cid_k)
                if 0 <= cid < 84 and isinstance(pair, (list, tuple)) and len(pair) == 2:
                    st.set_country(cid, max(0, int(pair[0])), max(0, int(pair[1])))

        # Apply scalars (Space Track persists across turns; MilOps persists within the same turn)
        st.turn = turn
        st.action_round = ar
        st.current_phase = phase_enum
        st.phasing_player = player_enum
        # Natural ACTION_ROUND states always have headline_stage == 3 (DONE); leaving it 0 corrupts obs features!
        st.headline_stage = 3 if phase_str == "ACTION_ROUND" else 0
        st.victory_points = max(-19, min(19, int(data.get("vp", 0))))
        st.defcon = max(2, min(5, int(data.get("defcon", 5))))
        st.us_mil_ops = max(0, min(5, int(data["us_mil_ops"]) if "us_mil_ops" in data and data["us_mil_ops"] is not None else (int(prev_st.us_mil_ops) if preserve_prev else 0)))
        st.ussr_mil_ops = max(0, min(5, int(data["ussr_mil_ops"]) if "ussr_mil_ops" in data and data["ussr_mil_ops"] is not None else (int(prev_st.ussr_mil_ops) if preserve_prev else 0)))
        st.us_space_track = max(0, min(8, int(data["us_space"]) if "us_space" in data and data["us_space"] is not None else (int(prev_st.us_space_track) if preserve_any else 0)))
        st.ussr_space_track = max(0, min(8, int(data["ussr_space"]) if "ussr_space" in data and data["ussr_space"] is not None else (int(prev_st.ussr_space_track) if preserve_any else 0)))

        cc_holder = str(data.get("china_card_holder", "USSR")).upper()
        st.china_card_holder = ts.Player.US if cc_holder == "US" else ts.Player.USSR
        st.china_card_playable = 1 if bool(data.get("china_card_playable", True)) else 0

        # Apply persistent effect flags (keep all flags within same turn; across turn boundary keep permanent flags & clear turn-local ones)
        if preserve_prev and not data.get("flags"):
            st.persistent_effects = int(prev_st.persistent_effects)
        elif preserve_any and not data.get("flags"):
            st.persistent_effects = int(prev_st.persistent_effects)
            eb = ts.EffectBits
            for turn_local_name in (
                "CONTAINMENT_ACTIVE",
                "VIETNAM_REVOLTS_ACTIVE",
                "NUCLEAR_SUBS_ACTIVE",
                "SALT_ACTIVE",
                "BREZHNEV_DOCTRINE_ACTIVE",
                "U2_INCIDENT_ACTIVE",
                "NORTH_SEA_OIL_ACTIVE",
                "IRAN_CONTRA_ACTIVE",
                "CHERNOBYL_ACTIVE",
                "YURI_AND_SAMANTHA_ACTIVE",
                "PURGE_US_ACTIVE",
                "PURGE_USSR_ACTIVE",
                "SPACE_US_ATTEMPT_1",
                "SPACE_US_ATTEMPT_2",
                "SPACE_USSR_ATTEMPT_1",
                "SPACE_USSR_ATTEMPT_2",
                "CMC_ACTIVE_US",
                "CMC_ACTIVE_USSR",
                "DEATH_SQUADS_US",
                "DEATH_SQUADS_USSR",
            ):
                bit = getattr(eb, turn_local_name, None)
                if bit is not None and st.has_flag(bit):
                    st.clear_flag(bit)
        else:
            st.persistent_effects = 0
        for fname in data.get("flags", []):
            bit = getattr(ts.EffectBits, str(fname), None)
            if bit is not None:
                st.set_flag(int(bit))

        # Preserve per-turn Space Race attempt counts even across premature TURN_CLEANUP turn-regression
        # imports (e.g. shadow briefly jumped T1->T2 clearing SPACE_US_ATTEMPT_1 before re-importing T1 AR6!).
        sp_map = getattr(self, "_space_attempts_by_turn", {})
        for side_s, pl_enum, data_key in (
            ("US", ts.Player.US, "us_space_used"),
            ("USSR", ts.Player.USSR, "ussr_space_used"),
        ):
            recorded = int(sp_map.get((turn, side_s), 0))
            if data.get(data_key) is not None:
                recorded = max(recorded, int(data[data_key]))
            if recorded == 0:
                hist_sp = sum(
                    1
                    for rec in getattr(self, "history", [])
                    if int(rec.get("turn", 0)) == turn
                    and rec.get("side") == side_s
                    and "Resolution: SPACE" in str(rec.get("action_name", ""))
                )
                recorded = max(recorded, hist_sp)
            if recorded > int(st.get_space_turns_used(pl_enum)):
                st.set_space_turns_used(pl_enum, min(2, recorded))

        # Apply discard & removed piles (preserve prior discard/removed history on re-import so Star Wars / SALT / deck tracking stay accurate!)
        # CRITICAL: Check `is None` (NOT truthiness!) so an explicit empty `discard_pile=[]` observed after a
        # deck *RESHUFFLE* is honored as 0 cards instead of re-copying stale pre-reshuffle cards from `prev_st`!
        explicit_discard = data.get("discard_pile")
        explicit_removed = data.get("removed_pile")
        obs_us_set = {int(c) for c in (data.get("us_hand") or []) if int(c) != 6}
        obs_ussr_set = {int(c) for c in (data.get("ussr_hand") or []) if int(c) != 6}
        obs_any_hand = obs_us_set | obs_ussr_set
        # Preserve pile history even across a 1-turn rollback re-import (`prev_st.turn == turn + 1`)!
        preserve_piles = (
            bool(data.get("preserve_existing", True))
            and prev_st is not None
            and int(prev_st.turn) <= turn + 1
        )
        if preserve_piles and explicit_removed is None:
            for cid in range(1, 111):
                if cid == 6 or cid in obs_any_hand:
                    continue
                if prev_st.get_card_location(cid) == ts.CardLocation.REMOVED_FROM_GAME:
                    st.set_card_location(cid, ts.CardLocation.REMOVED_FROM_GAME)
        if preserve_piles and explicit_discard is None:
            # If ANY card currently in the observed live hand was in `prev_st`'s DISCARD_PILE, Steam just
            # performed a deck *RESHUFFLE* — do NOT copy stale pre-reshuffle DISCARD_PILE cards into `st`!
            reshuffled_on_import = any(
                prev_st.get_card_location(cid) == ts.CardLocation.DISCARD_PILE for cid in obs_any_hand
            )
            if not reshuffled_on_import:
                for cid in range(1, 111):
                    if cid == 6 or cid in obs_any_hand:
                        continue
                    if (
                        prev_st.get_card_location(cid) == ts.CardLocation.DISCARD_PILE
                        and st.get_card_location(cid) != ts.CardLocation.REMOVED_FROM_GAME
                    ):
                        st.set_card_location(cid, ts.CardLocation.DISCARD_PILE)
        if explicit_removed is not None:
            for cid in explicit_removed:
                cid_i = int(cid)
                if 1 <= cid_i <= 110 and cid_i != 6 and cid_i not in obs_any_hand:
                    st.set_card_location(cid_i, ts.CardLocation.REMOVED_FROM_GAME)
        if explicit_discard is not None:
            for cid in explicit_discard:
                cid_i = int(cid)
                if (
                    1 <= cid_i <= 110
                    and cid_i != 6
                    and cid_i not in obs_any_hand
                    and st.get_card_location(cid_i) != ts.CardLocation.REMOVED_FROM_GAME
                ):
                    st.set_card_location(cid_i, ts.CardLocation.DISCARD_PILE)

        # Position decision context cleanly at SELECT_CARD for `decision_player`
        ctx = st.ctx()
        ctx.decision_player = player_enum
        ctx.decision_type = ts.DecisionType.SELECT_CARD
        ctx.resolving_card = 0
        ctx.pending_op_card = 0
        ctx.pending_ops_value = 0
        ctx.remaining_steps = 0
        ctx.allow_early_stop = 0
        ctx.event_stage = 0

        # Preserve or apply forced card play (e.g. #49 Missile Envy forced AR1 play)
        fc_id_in = data.get("forced_card_id")
        fc_pl_in = data.get("forced_card_player")
        if fc_id_in is not None and int(fc_id_in) > 0:
            st.forced_card_id = int(fc_id_in)
            st.forced_card_player = ts.Player.USSR if str(fc_pl_in or "").upper() == "USSR" else ts.Player.US
        elif preserve_any and int(getattr(prev_st, "forced_card_id", 0) or 0) > 0:
            prev_fc = int(prev_st.forced_card_id)
            prev_fp = prev_st.forced_card_player
            want_locs = (
                (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN)
                if prev_fp == ts.Player.USSR
                else (ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.HAND_US_KNOWN)
            )
            if st.get_card_location(prev_fc) in want_locs:
                st.forced_card_id = prev_fc
                st.forced_card_player = prev_fp

        self.state = st
        self.step_count = int(data.get("step_count", 0))
        self.history = [{"step": 0, "turn": turn, "ar": ar, "side": "IMPORT", "action_name": f"Imported Steam T{turn} AR{ar}", "vp": int(st.victory_points), "defcon": int(st.defcon)}]
        self.synced_turns = {"US": 0, "USSR": 0}
        self._pre_select_card_snapshot = None
        self._pre_select_card_id = None

        if "us_hand" in data and data["us_hand"] is not None:
            us_hand_clean = [int(c) for c in data["us_hand"] if int(c) != 6]
            # Honor an explicit empty US hand (`[]`) during ACTION_ROUND (e.g. AR6/AR7 after Blockade / UN Intervention
            # discards US's last card, leaving only CONFIRM_DONE / PASS!). Only skip `[]` during HEADLINE (mid-deal).
            if us_hand_clean or phase_str != "HEADLINE":
                self.sync_observed_hand("US", us_hand_clean)
        elif data.get("ussr_hand") is not None:
            # Playing as USSR: synthesize realistic non-scoring hidden US hand
            base_deal = 8 if turn <= 3 else 9
            if phase_str == "HEADLINE":
                inferred_n = base_deal
            else:
                played_ar = max(0, ar - 1) if player_str == "US" else max(0, ar - 1)
                inferred_n = max(1, base_deal - played_ar)
            raw_uscnt = data.get("us_hand_count")
            want_us = max(1, min(9, int(raw_uscnt))) if (raw_uscnt is not None and int(raw_uscnt) > 0) else max(1, min(9, inferred_n))
            _scoring_ids = {1, 2, 3, 37, 38, 79, 81}
            cur_us = self.get_hand_ids("US")
            for sc_id in list(cur_us):
                if sc_id in _scoring_ids:
                    st.set_card_location(sc_id, ts.CardLocation.DRAW_DECK)
                    cur_us.remove(sc_id)
            while len(cur_us) > want_us:
                st.set_card_location(cur_us.pop(), ts.CardLocation.DRAW_DECK)
            if len(cur_us) < want_us:
                ordered_cids = [c for c in range(1, 111) if c != 6 and c not in _scoring_ids] + [
                    c for c in (1, 2, 3, 37, 38, 79, 81)
                ]
                for src_loc in (ts.CardLocation.DRAW_DECK, ts.CardLocation.DISCARD_PILE):
                    for c in ordered_cids:
                        if c in obs_any_hand:
                            continue
                        if st.get_card_location(c) == src_loc:
                            st.set_card_location(c, ts.CardLocation.HAND_US_UNKNOWN)
                            cur_us.append(c)
                            if len(cur_us) >= want_us:
                                break
                    if len(cur_us) >= want_us:
                        break
        if "ussr_hand" in data and data["ussr_hand"] is not None:
            ussr_hand_clean = [int(c) for c in data["ussr_hand"] if int(c) != 6]
            if ussr_hand_clean or phase_str != "HEADLINE":
                self.sync_observed_hand("USSR", ussr_hand_clean, mark_known=bool(data.get("ussr_hand_known", False)))
        else:
            # Always guarantee USSR has a full, realistic hand after import (preserving prior discard/removed piles
            # above can otherwise wipe init_game()'s dealt Early War cards from HAND_USSR_UNKNOWN and leave USSR
            # with 0-2 cards, causing ts_engine to auto-skip USSR for the rest of the turn!).
            base_deal = 8 if turn <= 3 else 9
            if phase_str == "HEADLINE":
                inferred_n = base_deal
            else:
                played_ar = max(0, ar - 1) if player_str == "USSR" else max(0, ar)
                inferred_n = max(1, base_deal - played_ar)
            raw_ucnt = data.get("ussr_hand_count")
            if raw_ucnt is not None and int(raw_ucnt) > 0:
                want_n = max(1, min(9, int(raw_ucnt)))
            else:
                want_n = max(1, min(9, inferred_n))
            _scoring_ids = {1, 2, 3, 37, 38, 79, 81}
            cur_u = self.get_hand_ids("USSR")
            # Evict scoring cards from USSR's synthesized hidden hand back to DRAW_DECK so end-of-turn
            # cleanup NEVER triggers a bogus "held scoring card" phantom terminal on Turn 1/4/7!
            for sc_id in list(cur_u):
                if sc_id in _scoring_ids:
                    st.set_card_location(sc_id, ts.CardLocation.DRAW_DECK)
                    cur_u.remove(sc_id)
            while len(cur_u) > want_n:
                st.set_card_location(cur_u.pop(), ts.CardLocation.DRAW_DECK)
            if len(cur_u) < want_n:
                ordered_cids = [c for c in range(1, 111) if c != 6 and c not in _scoring_ids] + [
                    c for c in (1, 2, 3, 37, 38, 79, 81)
                ]
                for src_loc in (ts.CardLocation.DRAW_DECK, ts.CardLocation.DISCARD_PILE):
                    for c in ordered_cids:
                        if c in obs_us_set:
                            continue
                        if st.get_card_location(c) == src_loc:
                            st.set_card_location(c, ts.CardLocation.HAND_USSR_UNKNOWN)
                            cur_u.append(c)
                            if len(cur_u) >= want_n:
                                break
                    if len(cur_u) >= want_n:
                        break

        self._autosave()
        return {"ok": True, "summary": self.summary(), "legal_count": len(self.legal_actions())}

    def _get_searcher(self) -> Any:
        if self._searcher is None:
            from alpha_struggle.search import InformationSetTreeSearch, SearchConfig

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
        ts = _get_ts()
        self.state = ts.GameState()
        ts.Engine.init_game(self.state, int(seed))
        self.advance_deterministic()
        self.step_count = 0
        self.history = []
        self.synced_turns = {"US": 0, "USSR": 0}
        self._space_attempts_by_turn = {}
        self._pre_select_card_snapshot = None
        self._pre_select_card_id = None
        if getattr(self, "_card_tracker", None) is not None:
            self._card_tracker.reset_all()
        self._autosave()

    def advance_deterministic(self) -> None:
        """Advance engine through deterministic automatic phases, STOPPING at any ROLL_DIE or player decision."""
        ts = _get_ts()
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
        ts = _get_ts()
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
        ts = _get_ts()
        locs = (
            (ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.HAND_US_KNOWN)
            if side == "US"
            else (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN)
        )
        return [cid for cid in range(1, 111) if self.state.get_card_location(cid) in locs]

    def sync_observed_hand(
        self,
        side: str,
        observed_card_ids: list[int],
        mark_known: bool = False,
        preserve_min_size: bool = False,
    ) -> dict[str, Any]:
        """Reconcile the shadow engine's hand for `side` to match the exact cards observed on Steam's screen.

        Any card currently in `side`'s shadow hand that is NOT in `observed_card_ids` is returned to
        DRAW_DECK; any card in `observed_card_ids` not yet in `side`'s shadow hand is moved from
        DRAW_DECK (or opponent's hand) into `side`'s hand. When `mark_known=True` (e.g. CIA Created* /
        Lone Gunman reveal), marks `side`'s hand public via `ts.reveal_hand`. When `preserve_min_size=True`
        (used for partial scrolled opponent hand reveals), NEVER shrinks `side`'s hand below its current
        size: keeps enough non-overlapping existing cards as UNKNOWN so USSR never runs out of cards early.
        """
        ts = _get_ts()
        side = side.upper()
        if side not in ("US", "USSR"):
            raise ValueError(f"Invalid side: {side}")
        target_loc = ts.CardLocation.HAND_US_UNKNOWN if side == "US" else ts.CardLocation.HAND_USSR_UNKNOWN
        known_loc = ts.CardLocation.HAND_US_KNOWN if side == "US" else ts.CardLocation.HAND_USSR_KNOWN
        opp_unknown = ts.CardLocation.HAND_USSR_UNKNOWN if side == "US" else ts.CardLocation.HAND_US_UNKNOWN
        opp_known = ts.CardLocation.HAND_USSR_KNOWN if side == "US" else ts.CardLocation.HAND_US_KNOWN
        opp_locs = (opp_unknown, opp_known)

        obs_set = {int(c) for c in observed_card_ids if 1 <= int(c) <= 110}
        cur_hand = set(self.get_hand_ids(side))

        removed_from_hand = sorted(cur_hand - obs_set)
        added_to_hand = sorted(obs_set - cur_hand)

        # Deck *RESHUFFLE* detector: at the start of a new Turn (HEADLINE, turn >= 2), if ANY newly dealt
        # hand card was sitting in shadow's DISCARD_PILE, Steam definitely just reshuffled the discard pile
        # back into the draw deck! Clear ALL remaining shadow DISCARD_PILE cards back into DRAW_DECK so the
        # model knows the discard pile is actually empty (prevents headlining SALT/Star Wars into an empty pile!).
        reshuffled_discard_cleared = 0
        if (
            not mark_known
            and not preserve_min_size
            and int(self.state.turn) >= 2
            and self.state.current_phase == ts.Phase.HEADLINE
            and int(self.state.action_round) == 0
        ):
            reshuffled_hits = [
                cid for cid in added_to_hand if self.state.get_card_location(cid) == ts.CardLocation.DISCARD_PILE
            ]
            if reshuffled_hits:
                for cid_d in range(1, 111):
                    if cid_d == 6:
                        continue
                    if self.state.get_card_location(cid_d) == ts.CardLocation.DISCARD_PILE:
                        self.state.set_card_location(cid_d, ts.CardLocation.DRAW_DECK)
                        reshuffled_discard_cleared += 1
                print(
                    f"[shadow_sync] Detected deck *RESHUFFLE* on T{int(self.state.turn)} "
                    f"(re-dealt from discard: {reshuffled_hits}) -> cleared {reshuffled_discard_cleared} DISCARD_PILE cards back to DRAW_DECK!",
                    flush=True,
                )

        # If preserve_min_size=True and observed cards are fewer than current hand (e.g. scrolled CIA Created*
        # Game Log missed 1-2 cards), keep enough existing non-scoring cards as UNKNOWN so hand size never shrinks!
        keep_unknown: list[int] = []
        if preserve_min_size and len(obs_set) < len(cur_hand):
            shortfall = len(cur_hand) - len(obs_set)
            scoring_ids_p = {k for k, v in CARDS_BY_ID.items() if int(v.get("ops", -1)) == 0}
            rem_sorted = sorted(removed_from_hand, key=lambda c: (1 if c in scoring_ids_p else 0, c))
            keep_unknown = rem_sorted[:shortfall]
            keep_set = set(keep_unknown)
            removed_from_hand = [c for c in removed_from_hand if c not in keep_set]

        # Return stale cards in shadow hand back to draw deck
        for cid in removed_from_hand:
            self.state.set_card_location(cid, ts.CardLocation.DRAW_DECK)
        for cid in keep_unknown:
            self.state.set_card_location(cid, target_loc)

        # Move newly observed cards into target hand (swapping from opponent hand — BOTH unknown and
        # known, e.g. after T3 discard reshuffle or CIA Created reveal — so opponent hand size NEVER shrinks!)
        swapped_from_opp: list[int] = []
        for cid in added_to_hand:
            prev_loc = self.state.get_card_location(cid)
            if prev_loc in opp_locs:
                swapped_from_opp.append(cid)
            if prev_loc != known_loc:
                self.state.set_card_location(cid, known_loc if mark_known else target_loc)

        # If we took cards from opponent's hand, replenish opponent's unknown hand count from DRAW_DECK
        # (preferring non-scoring cards first, falling back to DISCARD_PILE if DRAW_DECK is exhausted)
        # so opponent's hand count never shrinks and causes ts_engine to skip opponent ARs.
        if swapped_from_opp:
            scoring_ids = {k for k, v in CARDS_BY_ID.items() if int(v.get("ops", -1)) == 0}
            deck_candidates = [
                c
                for c in range(1, 111)
                if c != 6
                and c not in obs_set
                and self.state.get_card_location(c) == ts.CardLocation.DRAW_DECK
            ]
            deck_candidates.sort(key=lambda c: 1 if c in scoring_ids else 0)
            if len(deck_candidates) < len(swapped_from_opp):
                disc_candidates = [
                    c
                    for c in range(1, 111)
                    if c != 6
                    and c not in obs_set
                    and self.state.get_card_location(c) == ts.CardLocation.DISCARD_PILE
                ]
                disc_candidates.sort(key=lambda c: 1 if c in scoring_ids else 0)
                deck_candidates.extend(disc_candidates)
            for idx, _ in enumerate(swapped_from_opp):
                if idx < len(deck_candidates):
                    self.state.set_card_location(deck_candidates[idx], opp_unknown)

        if mark_known:
            player_enum = ts.Player.US if side == "US" else ts.Player.USSR
            ts.reveal_hand(self.state, player_enum)

        self.synced_turns[side] = int(self.state.turn)
        self._autosave()
        return {
            "side": side,
            "turn": int(self.state.turn),
            "hand_size": len(self.get_hand_ids(side)),
            "mark_known": bool(mark_known),
            "reshuffled_discard_cleared": reshuffled_discard_cleared,
            "added": [CARDS_BY_ID[c]["name"] for c in added_to_hand],
            "removed": [CARDS_BY_ID[c]["name"] for c in removed_from_hand],
            "swapped_from_opp": [CARDS_BY_ID[c]["name"] for c in swapped_from_opp],
        }

    def ensure_card_in_hand(self, side: str, card_id: int, force_from_opp: bool = False) -> dict[str, Any]:
        """Ensure `card_id` is in `side`'s hand (used when replaying an external AI opponent's card play).

        By default never steals a card that is currently in the opponent's known/observed hand (every TS
        card is unique!). When `force_from_opp=True` (used ONLY when an authoritative Playdek Game Log
        confirms `side` actually played `card_id`, e.g. after a drifted draw/discard put a phantom copy
        into `opp_side`'s shadow hand), cleanly replaces that stale slot in `opp_side`'s hand from
        DRAW_DECK before moving `card_id` into `side`'s hand.
        Also evicts excess unknown/guessed scoring cards when `side` actually plays a non-scoring card
        (including The China Card #6) on late ARs so guessed scoring cards never block legal observed plays.
        """
        ts = _get_ts()
        side = side.upper()
        opp_side = "USSR" if side == "US" else "US"
        cid = int(card_id)
        target_loc = ts.CardLocation.HAND_US_UNKNOWN if side == "US" else ts.CardLocation.HAND_USSR_UNKNOWN
        known_loc = ts.CardLocation.HAND_US_KNOWN if side == "US" else ts.CardLocation.HAND_USSR_KNOWN
        opp_target_loc = ts.CardLocation.HAND_USSR_UNKNOWN if side == "US" else ts.CardLocation.HAND_US_UNKNOWN
        hand_locs = (target_loc, known_loc)
        scoring_ids = {k for k, v in CARDS_BY_ID.items() if int(v.get("ops", -1)) == 0}

        def _evict_excess_unknown_scoring() -> list[int]:
            if cid in scoring_ids:
                return []
            max_ar = 6 if int(self.state.turn) <= 3 else 7
            rem_ars = max(1, max_ar - int(self.state.action_round) + 1)
            cur = self.get_hand_ids(side)
            cur_scoring = [c for c in cur if c in scoring_ids]
            if len(cur_scoring) < rem_ars:
                return []
            # Prefer evicting UNKNOWN scoring cards first, then KNOWN scoring cards (e.g. guessed hand revealed by CIA Created)
            cur_scoring.sort(key=lambda c: 0 if self.state.get_card_location(c) == target_loc else 1)
            # Pull non-scoring replacement from DRAW_DECK first (era-legal), falling back to DISCARD_PILE if deck is empty
            repl_pool = [
                k
                for k in sorted(CARDS_BY_ID.keys())
                if k != 6
                and k != cid
                and k not in scoring_ids
                and self.state.get_card_location(k) == ts.CardLocation.DRAW_DECK
            ]
            repl_source = ts.CardLocation.DRAW_DECK
            if not repl_pool:
                repl_pool = [
                    k
                    for k in sorted(CARDS_BY_ID.keys())
                    if k != 6
                    and k != cid
                    and k not in scoring_ids
                    and self.state.get_card_location(k) == ts.CardLocation.DISCARD_PILE
                ]
                repl_source = ts.CardLocation.DISCARD_PILE
            evicted: list[int] = []
            for sc in cur_scoring:
                if len(cur_scoring) - len(evicted) < rem_ars:
                    break
                sc_loc = self.state.get_card_location(sc)
                if sc_loc not in hand_locs:
                    continue
                if not repl_pool:
                    break
                repl = repl_pool.pop(0)
                self.state.set_card_location(sc, repl_source)
                self.state.set_card_location(repl, sc_loc)
                evicted.append(sc)
            return evicted

        if cid == 6:
            # The China Card is tracked separately via china_card_holder / face-up state
            evicted = _evict_excess_unknown_scoring()
            return {"ok": True, "card_id": 6, "note": "china_card", "evicted_scoring": evicted}
        cur_hand = self.get_hand_ids(side)
        if cid in cur_hand:
            evicted = _evict_excess_unknown_scoring()
            return {"ok": True, "card_id": cid, "already_in_hand": True, "evicted_scoring": evicted}
        pulled_from_opp = False
        if cid in self.get_hand_ids(opp_side):
            if not force_from_opp:
                return {"ok": False, "card_id": cid, "error": f"card_in_{opp_side.lower()}_hand"}
            # Replace the stale phantom card in opp_side's hand with an era-legal non-scoring card
            # from DRAW_DECK (falling back to DISCARD_PILE if DRAW_DECK is temporarily empty)
            opp_repl = next(
                (
                    k
                    for k in sorted(CARDS_BY_ID.keys())
                    if k != 6
                    and k != cid
                    and k not in scoring_ids
                    and self.state.get_card_location(k) == ts.CardLocation.DRAW_DECK
                ),
                None,
            )
            if opp_repl is None:
                opp_repl = next(
                    (
                        k
                        for k in sorted(CARDS_BY_ID.keys())
                        if k != 6
                        and k != cid
                        and k not in scoring_ids
                        and self.state.get_card_location(k) == ts.CardLocation.DISCARD_PILE
                    ),
                    None,
                )
            if opp_repl is not None:
                self.state.set_card_location(opp_repl, opp_target_loc)
            pulled_from_opp = True
        # Swap out one card from `side`'s hand back to DRAW_DECK so hand count stays exact;
        # prefer UNKNOWN cards first (and scoring cards when playing a non-scoring card), falling back to KNOWN
        # (e.g. when CIA Created revealed shadow's un-synced random USSR hand) so hand size never bloats.
        swapped_out = None
        swap_candidates = [c for c in cur_hand if c != cid and self.state.get_card_location(c) in hand_locs]
        swap_candidates.sort(
            key=lambda c: (
                0 if self.state.get_card_location(c) == target_loc else 1,
                0 if (cid not in scoring_ids and c in scoring_ids) else 1,
            )
        )
        if swap_candidates:
            swapped_out = swap_candidates[0]
            self.state.set_card_location(swapped_out, ts.CardLocation.DRAW_DECK)
        self.state.set_card_location(cid, target_loc)
        evicted = _evict_excess_unknown_scoring()
        return {
            "ok": True,
            "card_id": cid,
            "swapped_out": swapped_out,
            "evicted_scoring": evicted,
            "pulled_from_opp": pulled_from_opp,
        }

    def sync_peeked_cards(self, observed_card_ids: list[int]) -> dict[str, Any]:
        """Replace shadow's PEEKED_TEMP cards (e.g. Our Man in Tehran #108 top-5 Draw Deck peek) with the
        exact cards revealed on Steam so AlphaStruggle evaluates & discards the real revealed deck cards!"""
        ts = _get_ts()
        obs_clean: list[int] = []
        seen: set[int] = set()
        us_hand = set(self.get_hand_ids("US"))
        for raw in observed_card_ids:
            cid = int(raw)
            if cid in (6, 108) or cid not in CARDS_BY_ID or cid in seen or cid in us_hand:
                continue
            seen.add(cid)
            obs_clean.append(cid)
            if len(obs_clean) >= 5:
                break
        if not obs_clean:
            return {"ok": False, "error": "no_valid_peeked_cards"}

        obs_set = set(obs_clean)
        prev_peeked = [c for c in range(1, 111) if self.state.get_card_location(c) == ts.CardLocation.PEEKED_TEMP]
        # Return shadow's simulated PEEKED_TEMP cards not in Steam's real peek back to DRAW_DECK
        returned_to_deck: list[int] = []
        for c in prev_peeked:
            if c not in obs_set:
                self.state.set_card_location(c, ts.CardLocation.DRAW_DECK)
                returned_to_deck.append(c)

        # Move each observed Steam peek card into PEEKED_TEMP; if it was in USSR's guessed hand, swap in a DRAW_DECK card
        ussr_hand_locs = (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN)
        swapped_from_ussr: list[int] = []
        for cid in obs_clean:
            cur_loc = self.state.get_card_location(cid)
            if cur_loc in ussr_hand_locs:
                repl = next(
                    (
                        k
                        for k in returned_to_deck + list(range(1, 111))
                        if k != 6
                        and k not in obs_set
                        and self.state.get_card_location(k) == ts.CardLocation.DRAW_DECK
                    ),
                    None,
                )
                if repl is not None:
                    self.state.set_card_location(repl, cur_loc)
                swapped_from_ussr.append(cid)
            self.state.set_card_location(cid, ts.CardLocation.PEEKED_TEMP)

        self._autosave()
        return {
            "ok": True,
            "peeked": [CARDS_BY_ID[c]["name"] for c in obs_clean],
            "peeked_ids": obs_clean,
            "returned_to_deck": returned_to_deck,
            "swapped_from_ussr": swapped_from_ussr,
        }

    def sync_grain_sales_card(self, card_id: int) -> dict[str, Any]:
        """Replace shadow's randomly drawn Grain Sales to Soviets (#67) stolen card (`ctx.pending_op_card`)
        with the exact real USSR hand card revealed on Steam, so AlphaStruggle evaluates the REAL stolen
        card and decides itself whether to play it (Event / Ops / Space) or Return It (`CONFIRM_DONE`)!
        """
        ts = _get_ts()
        self.advance_deterministic()
        ctx = self.state.ctx()
        if (
            ctx.decision_player != ts.Player.US
            or int(ctx.resolving_card) != 67
            or ctx.decision_type != ts.DecisionType.SELECT_PLAY_MODE
        ):
            return {
                "ok": False,
                "error": "not_in_grain_sales_decision",
                "resolving_card_id": int(ctx.resolving_card),
                "decision_type": str(ctx.decision_type).split(".")[-1],
            }
        cid = int(card_id)
        if cid in (6, 67) or cid not in CARDS_BY_ID:
            return {"ok": False, "error": "invalid_card_id", "card_id": cid}
        old_pcid = int(ctx.pending_op_card)
        us_other_hand = {c for c in self.get_hand_ids("US") if c != old_pcid}
        if cid in us_other_hand:
            return {"ok": False, "error": "card_in_us_hand", "card_id": cid}
        if cid == old_pcid:
            self.state.set_card_location(cid, ts.CardLocation.HAND_US_KNOWN)
            return {
                "ok": True,
                "already_synced": True,
                "card_id": cid,
                "card_name": CARDS_BY_ID[cid]["name"],
            }

        prev_loc = self.state.get_card_location(cid)
        ussr_hand_locs = (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN)
        if old_pcid > 0 and old_pcid in CARDS_BY_ID:
            if prev_loc in ussr_hand_locs:
                # Exact 1-for-1 swap inside USSR's hand: put simulated draw back into USSR's hand
                self.state.set_card_location(old_pcid, prev_loc)
            elif prev_loc in (ts.CardLocation.DRAW_DECK, ts.CardLocation.DISCARD_PILE, ts.CardLocation.REMOVED_FROM_GAME):
                # Real stolen card wasn't in shadow's guessed USSR hand -> return simulated draw to prev_loc
                # so USSR's hand size stays completely invariant!
                self.state.set_card_location(old_pcid, prev_loc)
            else:
                self.state.set_card_location(old_pcid, ts.CardLocation.DRAW_DECK)

        self.state.set_card_location(cid, ts.CardLocation.HAND_US_KNOWN)
        ctx.pending_op_card = cid
        self._autosave()
        return {
            "ok": True,
            "previous_card_id": old_pcid,
            "card_id": cid,
            "card_name": CARDS_BY_ID[cid]["name"],
        }

    def legal_actions(self) -> list[dict[str, Any]]:
        """Return all currently legal flat actions with decoded UI intent and human-readable names."""
        ts = _get_ts()
        ActionEncoder = _get_action_encoder()
        self.advance_deterministic()
        if ts.Engine.is_terminal(self.state) or self.waiting_for_die_roll() is not None:
            return []
        mask_np = np.asarray(
            ts.Engine.get_flat_action_mask(self.state, False, self.macro_influence),
            dtype=np.uint8,
        )
        legal = np.flatnonzero(mask_np > 0)
        out: list[dict[str, Any]] = []
        for a in legal:
            aid = int(a)
            dec = _decode_ui_intent(self.state, aid)
            dec["flat_action_id"] = aid
            dec["action_name"] = ActionEncoder.get_action_name(self.state, aid)
            out.append(dec)
        return out

    def queue_forced_deal(self, side: str, next_cards: list[int]) -> None:
        """Queue exact cards for the next deal refill using ts_engine's native `set_forced_deal`."""
        ts = _get_ts()
        player = ts.Player.US if side.upper() == "US" else ts.Player.USSR
        self.state.set_forced_deal(player, [int(c) for c in next_cards])

    def _scan_headline_lethal_risk(self, us_act: int) -> tuple[float, list[str]]:
        """Pure C++ ts_engine exact 1-card and joint 2-card Headline lethal-counter scanner.

        Detects ANY live card (or pair of cards) in USSR's revealed Headline (Space Box 4),
        known hand, or unseen draw/hand pool that causes an immediate terminal US loss
        (e.g. DEFCON 1 suicide from Duck and Cover vs WWBY, or Missile Envy vs WWBY/CMC + Duck and Cover)
        without hardcoding a single card ID.
        """
        ts = _get_ts()
        st = self.state
        base_snap = st.to_save_dict()
        known_opp = [c for c in range(1, 111) if st.get_card_location(c) == ts.CardLocation.HAND_USSR_KNOWN]
        unk_opp = [c for c in range(1, 111) if st.get_card_location(c) == ts.CardLocation.HAND_USSR_UNKNOWN]
        unseen_pool = [
            c
            for c in range(1, 111)
            if st.get_card_location(c) in (ts.CardLocation.DRAW_DECK, ts.CardLocation.HAND_USSR_UNKNOWN)
        ]
        n_unk = len(unk_opp)
        n_pool = len(unseen_pool)

        def _advance_det(s: Any, max_steps: int = 12) -> None:
            for _ in range(max_steps):
                if ts.Engine.is_terminal(s):
                    return
                c = s.ctx()
                if c.decision_player == ts.Player.NONE:
                    if c.decision_type == ts.DecisionType.ROLL_DIE:
                        ts.Engine.step(s, ts.MicroAction(ts.DecisionType.ROLL_DIE, 3, 3, 0), auto_advance=False)
                    else:
                        ts.Engine.step(s, ts.MicroAction(), auto_advance=False)
                else:
                    return

        revealed_opp = int(st.headline_ussr_card)
        candidates_opp = [c for c in (known_opp + unseen_pool) if c != 6]

        # Space Box 4: USSR's Headline card is ALREADY revealed & committed in `st`!
        if revealed_opp > 0:
            s = ts.state_from_save_dict(base_snap)
            if not ts.Engine.try_step_flat(s, us_act, auto_advance=False, macro_influence=False):
                return 0.0, []
            _advance_det(s, 14)
            if ts.Engine.is_terminal(s) and int(s.victory_points) <= -20:
                return 1.0, [f"revealed #{revealed_opp} ({CARDS_BY_ID.get(revealed_opp, {}).get('name', '?')})"]
            if int(s.defcon) == 2 and int(st.defcon) >= 3:
                hits_sb4: list[tuple[float, str]] = []
                for c2 in candidates_opp:
                    if c2 == revealed_opp:
                        continue
                    s2 = ts.state_from_save_dict(base_snap)
                    for cc in range(1, 111):
                        if cc != 6 and s2.get_card_location(cc) in (
                            ts.CardLocation.HAND_USSR_UNKNOWN,
                            ts.CardLocation.HAND_USSR_KNOWN,
                        ):
                            s2.set_card_location(cc, ts.CardLocation.DRAW_DECK)
                    s2.set_card_location(c2, ts.CardLocation.HAND_USSR_UNKNOWN)
                    if not ts.Engine.try_step_flat(s2, us_act, auto_advance=False, macro_influence=False):
                        continue
                    _advance_det(s2, 14)
                    if ts.Engine.is_terminal(s2) and int(s2.victory_points) <= -20:
                        p2 = 1.0 if c2 in known_opp else (n_unk / max(1, n_pool))
                        hits_sb4.append(
                            (p2, f"revealed #{revealed_opp}+#{c2} ({CARDS_BY_ID.get(c2, {}).get('name', '?')})")
                        )
                surv = 1.0
                for p, _ in hits_sb4:
                    surv *= 1.0 - min(1.0, max(0.0, p))
                return 1.0 - surv, [d for _, d in hits_sb4]
            return 0.0, []

        if not candidates_opp:
            return 0.0, []

        lethal_hits: list[tuple[float, str]] = []
        defcon_droppers: list[tuple[int, bool]] = []

        # Pass 1: exact 1-card lethal counters + detect cards that drop DEFCON to 2 during Headline
        for c_opp in candidates_opp:
            s = ts.state_from_save_dict(base_snap)
            is_known = c_opp in known_opp
            if not is_known:
                if c_opp not in unk_opp and unk_opp:
                    s.set_card_location(unk_opp[0], ts.CardLocation.DRAW_DECK)
                s.set_card_location(c_opp, ts.CardLocation.HAND_USSR_UNKNOWN)
            if not ts.Engine.try_step_flat(s, us_act, auto_advance=False, macro_influence=False):
                continue
            _advance_det(s, 6)
            if ts.Engine.is_terminal(s):
                continue
            c_ctx = s.ctx()
            if c_ctx.decision_player == ts.Player.USSR and c_ctx.decision_type == ts.DecisionType.SELECT_CARD:
                if not ts.Engine.try_step_flat(s, c_opp - 1, auto_advance=False, macro_influence=False):
                    continue
            _advance_det(s, 12)
            if ts.Engine.is_terminal(s) and int(s.victory_points) <= -20:
                p = 1.0 if is_known else (n_unk / max(1, n_pool))
                lethal_hits.append((p, f"1-card #{c_opp} ({CARDS_BY_ID.get(c_opp, {}).get('name', '?')})"))
                continue
            if int(s.defcon) == 2 and int(st.defcon) >= 3:
                defcon_droppers.append((c_opp, is_known))

        # Pass 2: joint 2-card lethal counters (e.g. Missile Envy pulling Duck and Cover after WWBY/CMC)
        for c_opp, is_k1 in defcon_droppers:
            for c2 in candidates_opp:
                if c2 == c_opp:
                    continue
                s2 = ts.state_from_save_dict(base_snap)
                for cc in range(1, 111):
                    if cc != 6 and s2.get_card_location(cc) in (
                        ts.CardLocation.HAND_USSR_UNKNOWN,
                        ts.CardLocation.HAND_USSR_KNOWN,
                    ):
                        s2.set_card_location(cc, ts.CardLocation.DRAW_DECK)
                s2.set_card_location(c_opp, ts.CardLocation.HAND_USSR_UNKNOWN)
                s2.set_card_location(c2, ts.CardLocation.HAND_USSR_UNKNOWN)
                if not ts.Engine.try_step_flat(s2, us_act, auto_advance=False, macro_influence=False):
                    continue
                _advance_det(s2, 6)
                if not ts.Engine.is_terminal(s2):
                    c_ctx2 = s2.ctx()
                    if c_ctx2.decision_player == ts.Player.USSR and c_ctx2.decision_type == ts.DecisionType.SELECT_CARD:
                        if not ts.Engine.try_step_flat(s2, c_opp - 1, auto_advance=False, macro_influence=False):
                            continue
                _advance_det(s2, 12)
                if ts.Engine.is_terminal(s2) and int(s2.victory_points) <= -20:
                    is_k2 = c2 in known_opp
                    if is_k1 and is_k2:
                        p2 = 1.0
                    elif is_k1 or is_k2:
                        p2 = n_unk / max(1, n_pool)
                    else:
                        p2 = (n_unk / max(1, n_pool)) * (max(0, n_unk - 1) / max(1, n_pool - 1))
                    lethal_hits.append(
                        (
                            p2,
                            f"joint #{c_opp}+#{c2} ({CARDS_BY_ID.get(c_opp, {}).get('name', '?')}+{CARDS_BY_ID.get(c2, {}).get('name', '?')})",
                        )
                    )

        surv = 1.0
        for p, _ in lethal_hits:
            surv *= 1.0 - min(1.0, max(0.0, p))
        return 1.0 - surv, [d for _, d in lethal_hits]

    def _guard_headline_lethal_risk(
        self,
        legal: np.ndarray,
        chosen_flat: int,
        raw_logits: np.ndarray,
        probs: np.ndarray,
        min_risk_threshold: float = 0.03,
    ) -> int:
        """If v7's top US Headline has an engine-proven lethal counter (`P_lethal >= 3%`),
        switch to v7's highest-logit safe (non-opponent-aligned, `P_lethal == 0%`) Headline."""
        p_chosen, hits_chosen = self._scan_headline_lethal_risk(chosen_flat)
        if p_chosen < min_risk_threshold:
            return chosen_flat

        safe_preferred: list[tuple[float, int]] = []
        safe_any: list[tuple[float, int]] = []
        for a in legal:
            aid = int(a)
            if aid == chosen_flat:
                continue
            p_a, _ = self._scan_headline_lethal_risk(aid)
            if p_a < min(p_chosen * 0.25, min_risk_threshold):
                cid = aid + 1
                side = str((CARDS_BY_ID.get(cid) or {}).get("side", "")).upper()
                logit_a = float(raw_logits[aid])
                safe_any.append((logit_a, aid))
                if side != "USSR" or float(probs[aid]) >= 0.05:
                    safe_preferred.append((logit_a, aid))

        pool = safe_preferred or safe_any
        if not pool:
            return chosen_flat
        pool.sort(reverse=True)
        best_safe = int(pool[0][1])
        old_name = CARDS_BY_ID.get(chosen_flat + 1, {}).get("name", f"#{chosen_flat + 1}")
        new_name = CARDS_BY_ID.get(best_safe + 1, {}).get("name", f"#{best_safe + 1}")
        print(
            f"[shadow_sync] Headline lethal-risk guard (T{int(self.state.turn)} DEFCON={int(self.state.defcon)}): "
            f"#{chosen_flat + 1} ({old_name}) P_lethal={p_chosen * 100:.1f}% {hits_chosen[:3]} "
            f"-> switching to v7 highest-logit safe Headline #{best_safe + 1} ({new_name})!",
            flush=True,
        )
        return best_safe

    def propose_action(self) -> ProposedAction | None:
        """Query the configured model for the next decision in the synchronized shadow state."""
        import torch
        import torch.nn.functional as F
        from alpha_struggle.features import BASE_ACTION_SIZE, BASE_OBS_SIZE

        ts = _get_ts()
        ActionEncoder = _get_action_encoder()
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

        with torch.no_grad():
            if self._ladder_opp is not None:
                opp = self._ladder_opp
                obs_np = np.asarray(
                    ts.extract_observation_features(self.state, dec_p, opp.obs_features),
                    dtype=np.float32,
                )[: opp.obs_width]
                mask_np = np.asarray(
                    ts.Engine.get_flat_action_mask(self.state, False, opp.macro_influence),
                    dtype=np.uint8,
                )
                obs_t = torch.from_numpy(np.ascontiguousarray(obs_np)).unsqueeze(0).to(self.device)
                mask_t = torch.from_numpy(np.ascontiguousarray(mask_np)).unsqueeze(0).to(self.device)
                masked_logits, v_win, _v_vp = opp.model(obs_t, mask_t)
                probs = F.softmax(masked_logits.float(), dim=-1).squeeze(0).cpu().numpy()
                val = float(v_win.float().item())
            else:
                assert self.model is not None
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
                belief_t = None
                if getattr(self, "_card_tracker", None) is not None:
                    b_np = self._card_tracker.update_and_get(obs_np[None, :])
                    belief_t = torch.from_numpy(b_np).to(self.device)
                out = self.model(obs_t, action_mask=mask_t, opp_true_hand=None, card_belief=belief_t)
                probs = F.softmax(out["logits"].float(), dim=-1).squeeze(0).cpu().numpy()
                val = float(out["value"].float().item())

        us_val = val if is_us else -val
        us_win_prob = float(np.clip(0.5 * (us_val + 1.0), 0.01, 0.99))

        legal = np.flatnonzero(mask_np > 0)
        if len(legal) == 0:
            return None

        if self.use_mcts and self.model is not None and len(legal) > 1:
            chosen_flat = int(self._get_searcher().select_action(self.state))
        else:
            chosen_flat = int(legal[np.argmax(probs[legal])])
            # Pure ts_engine Headline lethal-risk search (ZERO hardcoded card IDs):
            # When playing US HEADLINE SELECT_CARD without full MCTS, verify whether `chosen_flat`
            # has an engine-proven immediate DEFCON-1 / terminal loss counter in USSR's revealed
            # Headline (Space Box 4) or live known/unseen pool (e.g. Duck and Cover vs live WWBY,
            # or Missile Envy vs live WWBY/CMC + Duck and Cover). If so, re-rank safe Headlines
            # strictly by v7's own neural logits!
            if (
                self.model is not None
                and is_us
                and len(legal) > 1
                and self.state.current_phase == ts.Phase.HEADLINE
                and ctx.decision_type == ts.DecisionType.SELECT_CARD
                and int(ctx.resolving_card) == 0
            ):
                chosen_flat = self._guard_headline_lethal_risk(
                    legal=legal,
                    chosen_flat=chosen_flat,
                    raw_logits=out["logits"].float().squeeze(0).cpu().numpy(),
                    probs=probs,
                )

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
        rcid = int(ctx.resolving_card)
        pcid = int(ctx.pending_op_card)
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
            resolving_card_id=rcid,
            resolving_card_name=CARDS_BY_ID.get(rcid, {}).get("name", "") if rcid else "",
            pending_op_card_id=pcid,
            pending_op_card_name=CARDS_BY_ID.get(pcid, {}).get("name", "") if pcid else "",
            allow_early_stop=bool(ctx.allow_early_stop),
            click_count=int(decoded.get("click_count", 1)),
        )

    def commit_action(self, flat_action_id: int) -> dict[str, Any]:
        """Commit an executed action into the shadow engine, stopping before any die roll."""
        ts = _get_ts()
        ActionEncoder = _get_action_encoder()
        ctx = self.state.ctx()
        side = "US" if ctx.decision_player == ts.Player.US else "USSR"
        turn_before = int(self.state.turn)
        act_name = ActionEncoder.get_action_name(self.state, int(flat_action_id))
        # Snapshot uncommitted ACTION_ROUND SelectCard (US or USSR) so we can cleanly roll back & mark Space exhausted
        # if Steam's right-side action menu reveals Space Race is unavailable for the selected card!
        if (
            ctx.decision_player in (ts.Player.US, ts.Player.USSR)
            and ctx.decision_type == ts.DecisionType.SELECT_CARD
            and int(ctx.resolving_card) == 0
            and self.state.current_phase == ts.Phase.ACTION_ROUND
        ):
            self._pre_select_card_snapshot = self.state.to_save_dict()
            dec_pre = _decode_ui_intent(self.state, int(flat_action_id))
            self._pre_select_card_id = dec_pre.get("target_card_id")
        else:
            self._pre_select_card_snapshot = None
            self._pre_select_card_id = None
        ts.Engine.step_flat(self.state, int(flat_action_id), auto_advance=False, macro_influence=self.macro_influence)
        self.advance_deterministic()
        sp_map = getattr(self, "_space_attempts_by_turn", None)
        if sp_map is None:
            sp_map = {}
            self._space_attempts_by_turn = sp_map
        if "Resolution: SPACE" in act_name:
            sp_map[(turn_before, side)] = min(2, int(sp_map.get((turn_before, side), 0)) + 1)
        for s_name, pl_e in (("US", ts.Player.US), ("USSR", ts.Player.USSR)):
            cur_u = int(self.state.get_space_turns_used(pl_e))
            if cur_u > 0 and int(self.state.turn) == turn_before:
                sp_map[(turn_before, s_name)] = max(int(sp_map.get((turn_before, s_name), 0)), cur_u)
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
        self._autosave()
        return rec

    def cancel_unavailable_space(self) -> dict[str, Any]:
        """Roll back an uncommitted US or USSR ACTION_ROUND SelectCard when Steam's menu lacks Space Race,
        mark that side's Space Race attempts exhausted for this turn, and let the policy re-pick a legal card."""
        ts = _get_ts()
        snap = getattr(self, "_pre_select_card_snapshot", None)
        ctx = self.state.ctx()
        actor = ctx.decision_player
        if (
            snap is None
            or actor not in (ts.Player.US, ts.Player.USSR)
            or ctx.decision_type != ts.DecisionType.SELECT_PLAY_MODE
            or int(ctx.resolving_card) != 0
            or self.state.current_phase != ts.Phase.ACTION_ROUND
        ):
            return {"ok": False, "error": "cannot_cancel_select_card"}
        actor_str = "US" if actor == ts.Player.US else "USSR"
        cancelled_cid = getattr(self, "_pre_select_card_id", None)
        self.state = ts.state_from_save_dict(snap)
        self.state.set_space_turns_used(actor, 2)
        sp_map = getattr(self, "_space_attempts_by_turn", None)
        if sp_map is None:
            sp_map = {}
            self._space_attempts_by_turn = sp_map
        sp_map[(int(self.state.turn), actor_str)] = 2
        self._pre_select_card_snapshot = None
        self._pre_select_card_id = None
        if self.history and "SelectCard" in str(self.history[-1].get("action_name", "")):
            self.history.pop()
            self.step_count = max(0, self.step_count - 1)
        self._autosave()
        return {
            "ok": True,
            "side": actor_str,
            "cancelled_card_id": cancelled_cid,
            "turn": int(self.state.turn),
            "ar": int(self.state.action_round),
            "summary": self.summary(),
        }

    def commit_die_roll(self, roller_die: int, opp_die: int = 0) -> dict[str, Any]:
        """Inject an observed Steam die roll (1..6, plus optional opponent die 1..6) into the shadow engine."""
        ts = _get_ts()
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
        self._autosave()
        return rec

    def sync_scalars(
        self,
        vp: int | None = None,
        defcon: int | None = None,
        us_mil_ops: int | None = None,
        ussr_mil_ops: int | None = None,
        us_space: int | None = None,
        ussr_space: int | None = None,
    ) -> dict[str, Any]:
        """Reconcile live board scalars (VP, DEFCON, MilOps, Space) from Steam's top HUD.

        Prevents small Game-Log replay drifts from accumulating into false early VP>=20 / DEFCON=1 endings.
        """
        st = self.state
        before = {
            "vp": int(st.victory_points),
            "defcon": int(st.defcon),
            "us_mil_ops": int(st.us_mil_ops),
            "ussr_mil_ops": int(st.ussr_mil_ops),
            "us_space": int(st.us_space_track),
            "ussr_space": int(st.ussr_space_track),
        }
        changed: dict[str, Any] = {}
        if vp is not None:
            v = max(-20, min(20, int(vp)))
            if int(st.victory_points) != v:
                st.victory_points = v
                changed["vp"] = (before["vp"], v)
        if defcon is not None:
            d = max(1, min(5, int(defcon)))
            if int(st.defcon) != d:
                st.defcon = d
                changed["defcon"] = (before["defcon"], d)
        if us_mil_ops is not None:
            m = max(0, min(5, int(us_mil_ops)))
            if int(st.us_mil_ops) != m:
                st.us_mil_ops = m
                changed["us_mil_ops"] = (before["us_mil_ops"], m)
        if ussr_mil_ops is not None:
            m = max(0, min(5, int(ussr_mil_ops)))
            if int(st.ussr_mil_ops) != m:
                st.ussr_mil_ops = m
                changed["ussr_mil_ops"] = (before["ussr_mil_ops"], m)
        if us_space is not None:
            sp = max(0, min(8, int(us_space)))
            if int(st.us_space_track) != sp:
                st.us_space_track = sp
                changed["us_space"] = (before["us_space"], sp)
        if ussr_space is not None:
            sp = max(0, min(8, int(ussr_space)))
            if int(st.ussr_space_track) != sp:
                st.ussr_space_track = sp
                changed["ussr_space"] = (before["ussr_space"], sp)
        if changed:
            self._autosave()
        return {"ok": True, "changed": changed, "vp": int(st.victory_points), "defcon": int(st.defcon)}

    # Unambiguous mapping from Twilight Struggle card_id -> tuple of ts_engine.EffectBits attribute names
    _CARD_ID_TO_EFFECT_FLAGS: dict[int, tuple[str, ...]] = {
        9: ("VIETNAM_REVOLTS_ACTIVE",),
        16: ("WARSAW_PACT_PLAYED",),
        17: ("NATO_CANCELED_FRANCE",),
        21: ("NATO_ACTIVE",),
        23: ("MARSHALL_PLAN_PLAYED",),
        25: ("CONTAINMENT_ACTIVE",),
        27: ("US_JAPAN_PACT_ACTIVE",),
        35: ("FORMOSAN_RESOLUTION_ACTIVE",),
        41: ("NUCLEAR_SUBS_ACTIVE",),
        42: ("QUAGMIRE_ACTIVE",),
        43: ("SALT_ACTIVE",),
        44: ("BEAR_TRAP_ACTIVE",),
        50: ("WE_WILL_BURY_YOU_PENDING",),
        51: ("BREZHNEV_DOCTRINE_ACTIVE",),
        55: ("WILLY_BRANDT_PLAYED", "NATO_CANCELED_WEST_GERMANY"),
        59: ("FLOWER_POWER_ACTIVE",),
        60: ("U2_INCIDENT_ACTIVE",),
        65: ("CAMP_DAVID_PLAYED",),
        68: ("JOHN_PAUL_II_PLAYED",),
        73: ("SHUTTLE_DIPLOMACY_ACTIVE",),
        82: ("IRANIAN_HOSTAGE_CRISIS_PLAY",),
        83: ("IRON_LADY_PLAYED",),
        # North Sea Oil (#86): Row-0 icon stays visible all game for permanent OPEC lock (`NORTH_SEA_OIL_PLAYED`),
        # while the 8th AR (`NORTH_SEA_OIL_ACTIVE`) is strictly turn-local (set by ts_engine on Event & cleared at EOT).
        86: ("NORTH_SEA_OIL_PLAYED",),
        87: ("THE_REFORMER_PLAYED",),
        93: ("IRAN_CONTRA_ACTIVE",),
        94: ("CHERNOBYL_ACTIVE",),
        96: ("TEAR_DOWN_THIS_WALL_PLAYED",),
        97: ("EVIL_EMPIRE_PLAYED",),
        98: ("ALDRICH_AMES_ACTIVE",),
        106: ("NORAD_ACTIVE",),
        109: ("YURI_AND_SAMANTHA_ACTIVE",),
        110: ("AWACS_PLAYED",),
    }

    # Turn-long / removable effect flags that should be cleared when their icon disappears from Steam's active tray
    _CLEARABLE_ICON_FLAGS: tuple[str, ...] = (
        "CONTAINMENT_ACTIVE",
        "VIETNAM_REVOLTS_ACTIVE",
        "FORMOSAN_RESOLUTION_ACTIVE",
        "NUCLEAR_SUBS_ACTIVE",
        "QUAGMIRE_ACTIVE",
        "SALT_ACTIVE",
        "BEAR_TRAP_ACTIVE",
        "WE_WILL_BURY_YOU_PENDING",
        "BREZHNEV_DOCTRINE_ACTIVE",
        "FLOWER_POWER_ACTIVE",
        "U2_INCIDENT_ACTIVE",
        "SHUTTLE_DIPLOMACY_ACTIVE",
        "IRAN_CONTRA_ACTIVE",
        "CHERNOBYL_ACTIVE",
        "ALDRICH_AMES_ACTIVE",
        "YURI_AND_SAMANTHA_ACTIVE",
    )

    def sync_active_effects(
        self,
        active_card_ids: list[int],
        purge_us: bool | None = None,
        purge_ussr: bool | None = None,
        cmc_us: bool | None = None,
        cmc_ussr: bool | None = None,
        clear_missing: bool = True,
        clear_flags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Synchronize live Steam active-effect icons directly into ts_engine EffectBits."""
        ts = _get_ts()
        st = self.state
        eb = ts.EffectBits
        wanted_flags: set[str] = set()
        for cid in active_card_ids:
            for fname in self._CARD_ID_TO_EFFECT_FLAGS.get(int(cid), ()):
                wanted_flags.add(fname)

        added: list[str] = []
        cleared: list[str] = []

        for fname in sorted(wanted_flags):
            bit = getattr(eb, fname, None)
            if bit is not None and not st.has_flag(bit):
                st.set_flag(bit)
                added.append(fname)

        for fname in clear_flags or []:
            bit = getattr(eb, str(fname), None)
            if bit is not None and st.has_flag(bit):
                st.clear_flag(bit)
                cleared.append(str(fname))

        for flag_name, flag_val in (
            ("PURGE_US_ACTIVE", purge_us),
            ("PURGE_USSR_ACTIVE", purge_ussr),
            ("CMC_ACTIVE_US", cmc_us),
            ("CMC_ACTIVE_USSR", cmc_ussr),
        ):
            if flag_val is not None:
                bit = getattr(eb, flag_name, None)
                if bit is not None:
                    if flag_val and not st.has_flag(bit):
                        st.set_flag(bit)
                        added.append(flag_name)
                    elif not flag_val and st.has_flag(bit):
                        st.clear_flag(bit)
                        cleared.append(flag_name)

        if clear_missing:
            cids_set = {int(c) for c in active_card_ids}
            for fname in self._CLEARABLE_ICON_FLAGS:
                if fname not in wanted_flags:
                    bit = getattr(eb, fname, None)
                    if bit is not None and st.has_flag(bit):
                        st.clear_flag(bit)
                        cleared.append(fname)
            if 31 not in cids_set:
                for fname in ("PURGE_US_ACTIVE", "PURGE_USSR_ACTIVE"):
                    bit = getattr(eb, fname, None)
                    if bit is not None and st.has_flag(bit):
                        st.clear_flag(bit)
                        cleared.append(fname)
            if 40 not in cids_set:
                for fname in ("CMC_ACTIVE_US", "CMC_ACTIVE_USSR"):
                    bit = getattr(eb, fname, None)
                    if bit is not None and st.has_flag(bit):
                        st.clear_flag(bit)
                        cleared.append(fname)

        if added or cleared:
            self._autosave()

        active_now = [
            fname
            for fname in sorted(
                {f for fs in self._CARD_ID_TO_EFFECT_FLAGS.values() for f in fs}
                | {"PURGE_US_ACTIVE", "PURGE_USSR_ACTIVE", "CMC_ACTIVE_US", "CMC_ACTIVE_USSR", "DEATH_SQUADS_US", "DEATH_SQUADS_USSR"}
            )
            if getattr(eb, fname, None) is not None and st.has_flag(getattr(eb, fname))
        ]
        return {"ok": True, "added": added, "cleared": cleared, "active_effects": active_now}

    def summary(self) -> dict[str, Any]:
        ts = _get_ts()
        st = self.state
        ctx = st.ctx()
        is_term = bool(ts.Engine.is_terminal(st))
        rcid = int(ctx.resolving_card)
        pcid = int(ctx.pending_op_card)
        eb = ts.EffectBits
        active_effects = [
            fname
            for fname in sorted(
                {f for fs in self._CARD_ID_TO_EFFECT_FLAGS.values() for f in fs}
                | {"PURGE_US_ACTIVE", "PURGE_USSR_ACTIVE", "CMC_ACTIVE_US", "CMC_ACTIVE_USSR", "DEATH_SQUADS_US", "DEATH_SQUADS_USSR"}
            )
            if getattr(eb, fname, None) is not None and st.has_flag(getattr(eb, fname))
        ]
        cur_d = st.to_save_dict()
        us_arr = cur_d.get("us_influence") or []
        ussr_arr = cur_d.get("ussr_influence") or []
        non_zero_countries = {
            str(cid): [int(us_arr[cid]), int(ussr_arr[cid])]
            for cid in range(min(84, len(us_arr), len(ussr_arr)))
            if int(us_arr[cid]) > 0 or int(ussr_arr[cid]) > 0
        }
        return {
            "model_update": self.model_update,
            "model_label": self.model_label,
            "backend_kind": self.backend_kind,
            "device": str(self.device),
            "use_mcts": self.use_mcts,
            "step": self.step_count,
            "turn": int(st.turn),
            "ar": int(st.action_round),
            "phase": str(st.current_phase).split(".")[-1],
            "decision_player": "US" if ctx.decision_player == ts.Player.US else ("USSR" if ctx.decision_player == ts.Player.USSR else "NONE"),
            "decision_type": str(ctx.decision_type).split(".")[-1],
            "resolving_card_id": rcid,
            "resolving_card_name": CARDS_BY_ID.get(rcid, {}).get("name", "") if rcid else "",
            "pending_op_card_id": pcid,
            "pending_op_card_name": CARDS_BY_ID.get(pcid, {}).get("name", "") if pcid else "",
            "remaining_steps": int(ctx.remaining_steps),
            "allow_early_stop": bool(ctx.allow_early_stop),
            "event_stage": int(ctx.event_stage),
            "vp": int(st.victory_points),
            "defcon": int(st.defcon),
            "us_mil_ops": int(st.us_mil_ops),
            "ussr_mil_ops": int(st.ussr_mil_ops),
            "us_space": int(st.us_space_track),
            "ussr_space": int(st.ussr_space_track),
            "active_effects": active_effects,
            "countries": non_zero_countries,
            "us_hand": [{"id": c, "name": CARDS_BY_ID[c]["name"]} for c in self.get_hand_ids("US")],
            "ussr_hand": [{"id": c, "name": CARDS_BY_ID[c]["name"]} for c in self.get_hand_ids("USSR")],
            "synced_turns": dict(self.synced_turns),
            "waiting_for_die": self.waiting_for_die_roll(),
            "is_terminal": is_term,
            "ending_reason": str(ts.game_ending_reason(st)) if is_term else "",
            "history": self.history[-20:],
        }


class RemoteShadowEngineBridge:
    """HTTP client proxy to a `ShadowEngineBridge` running in WSL2 or another local process."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        info = self.summary()
        self.device = f"remote({info.get('device', 'cpu')})"
        self.synced_turns: dict[str, int] = dict(info.get("synced_turns", {"US": 0, "USSR": 0}))

    def _post(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(self, seed: int = 2026) -> None:
        res = self._post("/reset", {"seed": int(seed)})
        self.synced_turns = dict(res.get("synced_turns", {"US": 0, "USSR": 0}))

    def waiting_for_die_roll(self) -> dict[str, Any] | None:
        return self._post("/waiting_for_die_roll").get("roll_info")

    def sync_observed_hand(self, side: str, observed_card_ids: list[int]) -> dict[str, Any]:
        res = self._post("/sync_observed_hand", {"side": side, "card_ids": [int(c) for c in observed_card_ids]})
        if "synced_turns" in res:
            self.synced_turns = dict(res["synced_turns"])
        return res["result"]

    def propose_action(self) -> ProposedAction | None:
        data = self._post("/propose_action").get("proposal")
        if data is None:
            return None
        return ProposedAction(**data)

    def commit_action(self, flat_action_id: int) -> dict[str, Any]:
        return self._post("/commit_action", {"flat_action_id": int(flat_action_id)})["record"]

    def commit_die_roll(self, roller_die: int, opp_die: int = 0) -> dict[str, Any]:
        return self._post("/commit_die_roll", {"roller_die": int(roller_die), "opp_die": int(opp_die)})["record"]

    def sync_scalars(self, **kwargs: Any) -> dict[str, Any]:
        return self._post("/sync_scalars", kwargs)

    def summary(self) -> dict[str, Any]:
        res = self._post("/summary")
        if "synced_turns" in res:
            self.synced_turns = dict(res["synced_turns"])
        return res
