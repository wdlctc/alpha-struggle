"""Vectorized Twilight Struggle self-play + PFSP rollout collector wrapping C++20 `VectorizedBatchRunner`."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .card_tracker import PublicCardBeliefTracker
from .engine_loader import load_ts_engine
from .features import (
    BASE_ACTION_SIZE,
    BASE_OBS_SIZE,
    GLOBAL_SLICE,
    OBS_FEAT_OWN_KNOWN,
    compute_decision_is_ar_start,
    get_obs_width,
)
from .model import AlphaStruggleNet
from .pfsp import PFSPOpponentPool, PoolEntry
from .practice import SavedStatePracticePool
from .scenarios import build_late_war_scenario_state

PLAYER_US = 1
PLAYER_USSR = -1


@dataclass
class _OpenTrajectory:
    """In-flight decision sequence for a single `(env_idx, side)` seat."""

    obs: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    opp_hands: list[np.ndarray] = field(default_factory=list)
    card_belief: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    logps: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    is_macro: list[bool] = field(default_factory=list)
    is_ar_start: list[bool] = field(default_factory=list)

    def append(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        opp_hand: np.ndarray,
        action: int,
        logp: float,
        value: float,
        is_macro: bool,
        card_belief: np.ndarray | None = None,
        is_ar_start: bool = False,
    ) -> None:
        self.obs.append(obs)
        self.masks.append(mask)
        self.opp_hands.append(opp_hand)
        if card_belief is not None:
            self.card_belief.append(card_belief)
        self.actions.append(action)
        self.logps.append(logp)
        self.values.append(value)
        self.is_macro.append(is_macro)
        self.is_ar_start.append(is_ar_start)

    def __len__(self) -> int:
        return len(self.actions)

    def clear(self) -> None:
        self.obs.clear()
        self.masks.clear()
        self.opp_hands.clear()
        self.card_belief.clear()
        self.actions.clear()
        self.logps.clear()
        self.values.clear()
        self.is_macro.clear()
        self.is_ar_start.clear()


@dataclass
class RolloutBatch:
    """Flat batch of finalized decisions ready for PPO training."""

    obs: torch.Tensor            # (M, obs_width) float32 (3824 for v1-v7, 4003 for v8 full)
    masks: torch.Tensor          # (M, 220) uint8
    opp_hands: torch.Tensor      # (M, 110) uint8
    actions: torch.Tensor        # (M,) int64
    old_logps: torch.Tensor      # (M,) float32
    old_values: torch.Tensor     # (M,) float32
    advantages: torch.Tensor     # (M,) float32
    returns: torch.Tensor        # (M,) float32
    is_macro: torch.Tensor       # (M,) bool
    stats: dict[str, Any]
    card_belief: torch.Tensor | None = None  # Optional (M, 110, 4) float16 public card belief


def _compute_gae(
    values: list[float],
    terminal_reward: float,
    bootstrap_value: float,
    is_terminal: bool,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    is_macro: list[bool] | None = None,
    two_timescale: bool = False,
    macro_lambda: float = 0.95,
    cut_micro_at_macro: bool = True,
    is_ar_start: list[bool] | None = None,
    smdp_ar_aligned: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-player GAE over one trajectory segment.

    When `two_timescale=True` (AlphaDefect Equations 3-5):
      - Micro / intra-boundary decisions run step-level GAE (`gae_lambda`), optionally
        cut and bootstrapped at the next SMDP Macro boundary (`cut_micro_at_macro=True`).
      - Macro SMDP boundary decisions run SMDP GAE along the boundary subsequence only,
        so credit decays by `macro_lambda` ONCE per strategic decision instead of once
        per micro influence placement click.
      - When `smdp_ar_aligned=True` (Tier 1D) and `is_ar_start` is provided, SMDP
        boundaries align strictly to Action-Round starts (`SELECT_CARD`) so a 3-step
        `CARD -> PLAY_MODE -> OP_MODE` play decays macro credit by `macro_lambda^1`
        instead of `macro_lambda^3`, while `PLAY_MODE`/`OP_MODE` stay in the intra-AR
        step chain cut at the next `SELECT_CARD`.
    """
    T = len(values)
    vals = np.asarray(values, dtype=np.float32)
    adv = np.zeros(T, dtype=np.float32)

    smdp_flags = is_ar_start if (smdp_ar_aligned and is_ar_start is not None) else is_macro
    if not two_timescale or smdp_flags is None:
        next_val = 0.0 if is_terminal else float(bootstrap_value)
        gae = 0.0
        for t in range(T - 1, -1, -1):
            r_t = float(terminal_reward) if (is_terminal and t == T - 1) else 0.0
            v_t = float(vals[t])
            delta = r_t + gamma * next_val - v_t
            gae = delta + gamma * gae_lambda * gae
            adv[t] = gae
            next_val = v_t
        return adv, adv + vals

    # 1. Micro / intra-AR step-level GAE (Eq. 3), optionally cut at next SMDP Macro boundary
    next_val = 0.0 if is_terminal else float(bootstrap_value)
    gae = 0.0
    for t in range(T - 1, -1, -1):
        r_t = float(terminal_reward) if (is_terminal and t == T - 1) else 0.0
        v_t = float(vals[t])
        # Cut step chain at a subsequent SMDP boundary (bootstrap from that boundary's value)
        if cut_micro_at_macro and t < T - 1 and smdp_flags[t + 1] and not smdp_flags[t]:
            gae = 0.0
        delta = r_t + gamma * next_val - v_t
        gae = delta + gamma * gae_lambda * gae
        adv[t] = gae
        next_val = v_t

    # 2. Macro SMDP GAE (Eqs. 4-5) along SMDP boundary indices tau_0 < tau_1 < ... < tau_K
    macro_idx = [t for t, m in enumerate(smdp_flags) if m]
    if macro_idx:
        next_m_val = 0.0 if is_terminal else float(bootstrap_value)
        m_gae = 0.0
        K = len(macro_idx)
        for k in range(K - 1, -1, -1):
            tau = macro_idx[k]
            # All rewards between tau_k and tau_{k+1} (here terminal reward lives at T-1 >= tau_{K-1})
            r_k = float(terminal_reward) if (is_terminal and k == K - 1) else 0.0
            v_tau = float(vals[tau])
            delta_m = r_k + gamma * next_m_val - v_tau
            m_gae = delta_m + gamma * macro_lambda * m_gae
            adv[tau] = m_gae
            next_m_val = v_tau

    return adv, adv + vals


class VectorizedSelfPlayCollector:
    """Drives `N` parallel C++20 Twilight Struggle environments for Asymmetric PPO + PFSP.

    Each environment runs in one of three modes:
      - `seat == 0`: Pure self-play (both US and USSR use the learner; both trajectories train)
      - `seat == +1`: Learner plays US vs PFSP historical opponent as USSR
      - `seat == -1`: Learner plays USSR vs PFSP historical opponent as US
    """

    def __init__(
        self,
        num_envs: int = 64,
        base_seed: int = 42,
        self_play_ratio: float = 0.5,
        obs_features: int = 0,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        two_timescale_gae: bool = False,
        macro_lambda: float = 0.95,
        cut_micro_at_macro: bool = True,
        smdp_ar_aligned: bool = False,
        practice_ratio: float = 0.0,
        practice_pool: SavedStatePracticePool | None = None,
        late_war_scenario_ratio: float = 0.0,
        late_war_scenario_jitter: float = 0.5,
        use_privileged_critic: bool = True,
        use_card_belief: bool = False,
        feature_version: int = 1,
        pfsp_per_game_pin: bool = False,
        pfsp_active_slots: int = 4,
        pfsp_opp_temp: float = 1.0,
        device: torch.device | str = "cpu",
        amp_dtype: torch.dtype | None = None,
    ):
        self.ts = load_ts_engine()
        self.num_envs = int(num_envs)
        self.obs_features = int(obs_features)
        self.obs_width = get_obs_width(self.obs_features)
        self.feature_version = int(feature_version)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.two_timescale_gae = bool(two_timescale_gae)
        self.macro_lambda = float(macro_lambda)
        self.cut_micro_at_macro = bool(cut_micro_at_macro)
        self.smdp_ar_aligned = bool(smdp_ar_aligned)
        self.practice_ratio = float(practice_ratio)
        self.practice_pool = practice_pool
        self.late_war_scenario_ratio = float(late_war_scenario_ratio)
        self.late_war_scenario_jitter = float(late_war_scenario_jitter)
        self.use_privileged_critic = bool(use_privileged_critic)
        self.use_card_belief = bool(use_card_belief)
        self.pfsp_per_game_pin = bool(pfsp_per_game_pin)
        self.pfsp_active_slots = max(1, int(pfsp_active_slots))
        self.pfsp_opp_temp = float(pfsp_opp_temp)
        self.card_tracker: PublicCardBeliefTracker | None = (
            PublicCardBeliefTracker(
                self.num_envs,
                tracker_version=2 if self.feature_version >= 2 else 1,
                own_known=bool(self.obs_features & OBS_FEAT_OWN_KNOWN),
            )
            if self.use_card_belief
            else None
        )
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.rng = np.random.default_rng(base_seed)

        self.runner = self.ts.VectorizedBatchRunner(self.num_envs, int(base_seed))
        if obs_features:
            feats = [int(obs_features)] * self.num_envs
            self.runner.set_obs_features(feats, feats)

        # Allocate self-play vs PFSP seats
        n_sp = int(round(self.num_envs * self_play_ratio))
        self.env_seat = np.zeros(self.num_envs, dtype=np.int8)
        for i in range(n_sp, self.num_envs):
            self.env_seat[i] = PLAYER_US if ((i - n_sp) % 2 == 0) else PLAYER_USSR

        # Mark which self-play envs act as Saved-State Practice envs (AlphaDefect Section 2.3)
        n_practice = int(round(n_sp * self.practice_ratio)) if (self.practice_pool is not None and self.practice_ratio > 0.0) else 0
        self.is_practice_env = np.zeros(self.num_envs, dtype=bool)
        if n_practice > 0:
            self.is_practice_env[:n_practice] = True

        # Mark disjoint self-play envs starting in the Official Turn-8 Late War Scenario
        n_lw = int(round(n_sp * self.late_war_scenario_ratio)) if self.late_war_scenario_ratio > 0.0 else 0
        n_lw = min(n_lw, max(0, n_sp - n_practice))
        self.is_late_war_scenario_env = np.zeros(self.num_envs, dtype=bool)
        if n_lw > 0:
            self.is_late_war_scenario_env[n_practice : n_practice + n_lw] = True
            for ei in range(n_practice, n_practice + n_lw):
                self._reset_late_war_scenario(ei)
            # BUG-1 defensive refresh (on top of C++ set_state refresh_single)
            self.runner.refresh_all()

        # Preallocated buffers for privileged opponent hand extraction
        self._choices_buf = np.zeros(self.num_envs, dtype=np.uint8)
        self._opp_hands_buf = np.zeros((self.num_envs, 110), dtype=np.uint8)

        # Open per-(env, side) trajectories
        self._trajs: dict[tuple[int, int], _OpenTrajectory] = {
            (i, side): _OpenTrajectory()
            for i in range(self.num_envs)
            for side in (PLAYER_US, PLAYER_USSR)
        }

        # Legacy single-slot PFSP opponent snapshot (used when pfsp_per_game_pin=False)
        self._opp_entry: PoolEntry | None = None
        self._opp_net: AlphaStruggleNet | None = None

        # Tier 1A / BUG-6: Per-game pinned, seat-aware PFSP multi-slot opponent bank
        k_slots = self.pfsp_active_slots
        self._opp_slots: list[AlphaStruggleNet] = []
        self._opp_slot_entries: list[PoolEntry | None] = [None] * k_slots
        self._opp_slot_refcounts = np.zeros(k_slots, dtype=np.int32)
        self._opp_slot_draining = np.zeros(k_slots, dtype=bool)
        self._opp_slot_age = np.zeros(k_slots, dtype=np.int32)
        self._opp_slot_games_assigned = np.zeros(k_slots, dtype=np.int32)
        if k_slots >= 2:
            k_us = k_slots // 2
            self._opp_slot_target_seat = np.array(
                [PLAYER_US] * k_us + [PLAYER_USSR] * (k_slots - k_us),
                dtype=np.int8,
            )
        else:
            self._opp_slot_target_seat = np.zeros(1, dtype=np.int8)
        self._env_opp_slot = np.full(self.num_envs, -1, dtype=np.int32)
        self._env_opp_entry_id = np.full(self.num_envs, -1, dtype=np.int64)
        self._env_in_game = np.zeros(self.num_envs, dtype=bool)
        self._pfsp_slot_reloads = 0

    def _reset_late_war_scenario(self, env_idx: int) -> None:
        use_jitter = bool(self.rng.random() < self.late_war_scenario_jitter)
        lw_state = build_late_war_scenario_state(
            self.ts, self.rng, jitter=use_jitter, obs_features=self.obs_features
        )
        self.runner.set_state(env_idx, lw_state)

    def _ensure_opp_net(self, learner: Any) -> AlphaStruggleNet:
        if self._opp_net is None:
            raw = getattr(learner, "_orig_mod", learner)
            self._opp_net = AlphaStruggleNet(cfg=raw.cfg).to(self.device)
            self._opp_net.eval()
        return self._opp_net

    def _ensure_opp_slots(self, learner: Any) -> None:
        if len(self._opp_slots) == self.pfsp_active_slots:
            return
        raw = getattr(learner, "_orig_mod", learner)
        while len(self._opp_slots) < self.pfsp_active_slots:
            net = AlphaStruggleNet(cfg=raw.cfg).to(self.device)
            net.eval()
            self._opp_slots.append(net)

    def _slots_for_seat(self, seat: int) -> list[int]:
        if self.pfsp_active_slots == 1:
            return [0]
        return [s for s in range(self.pfsp_active_slots) if int(self._opp_slot_target_seat[s]) == int(seat)]

    def _load_slot_entry(self, slot: int, entry: PoolEntry) -> None:
        prev = self._opp_slot_entries[slot]
        if prev is None or prev.entry_id != entry.entry_id:
            self._opp_slots[slot].load_state_dict(entry.state_dict, strict=True)
            self._opp_slots[slot].eval()
            self._pfsp_slot_reloads += 1
        self._opp_slot_entries[slot] = entry
        self._opp_slot_draining[slot] = False
        self._opp_slot_age[slot] = 0
        self._opp_slot_games_assigned[slot] = 0

    def _assign_env_opp_slot(self, env_idx: int, pool: PFSPOpponentPool | None) -> None:
        seat = int(self.env_seat[env_idx])
        if seat == 0 or pool is None or len(pool) == 0 or not self._opp_slots:
            return
        slots_g = self._slots_for_seat(seat)
        active = [
            s for s in slots_g
            if self._opp_slot_entries[s] is not None and not bool(self._opp_slot_draining[s])
        ]
        if not active:
            if len(slots_g) >= 2:
                active = [s for s in slots_g if self._opp_slot_entries[s] is not None]
            if not active:
                return
        min_rc = min(int(self._opp_slot_refcounts[s]) for s in active)
        least_loaded = [s for s in active if int(self._opp_slot_refcounts[s]) == min_rc]
        chosen_s = (
            least_loaded[0]
            if len(least_loaded) == 1
            else int(least_loaded[int(self.rng.integers(0, len(least_loaded)))])
        )
        entry = self._opp_slot_entries[chosen_s]
        assert entry is not None
        self._env_opp_slot[env_idx] = chosen_s
        self._env_opp_entry_id[env_idx] = int(entry.entry_id)
        self._opp_slot_refcounts[chosen_s] += 1
        self._opp_slot_games_assigned[chosen_s] += 1

    def _release_env_opp_slot(self, env_idx: int, pool: PFSPOpponentPool | None) -> None:
        s = int(self._env_opp_slot[env_idx])
        self._env_opp_slot[env_idx] = -1
        self._env_opp_entry_id[env_idx] = -1
        if s < 0:
            return
        self._opp_slot_refcounts[s] = max(0, int(self._opp_slot_refcounts[s]) - 1)
        if (
            int(self._opp_slot_refcounts[s]) == 0
            and bool(self._opp_slot_draining[s])
            and pool is not None
            and len(pool) > 0
        ):
            target_seat = int(self._opp_slot_target_seat[s])
            entry = pool.sample_for_seat(target_seat)
            if entry is not None:
                self._load_slot_entry(s, entry)

    def _prepare_pfsp_slots(
        self,
        learner: AlphaStruggleNet,
        pool: PFSPOpponentPool | None,
    ) -> None:
        """Refresh idle PFSP slots, schedule draining rotation, and pin fresh unstarted PFSP envs."""
        if pool is None or len(pool) == 0 or not np.any(self.env_seat != 0):
            return
        self._ensure_opp_slots(learner)

        # 1. Age loaded slots and refresh any slot currently holding ZERO in-flight games
        for s in range(self.pfsp_active_slots):
            if self._opp_slot_entries[s] is not None:
                self._opp_slot_age[s] += 1
            if int(self._opp_slot_refcounts[s]) == 0:
                target_seat = int(self._opp_slot_target_seat[s])
                entry = pool.sample_for_seat(target_seat)
                if entry is not None:
                    self._load_slot_entry(s, entry)

        # 2. Smooth draining rotation so multi-game slots continuously cycle in fresh seat-PFSP snapshots
        #    without EVER hot-swapping an in-flight game mid-episode.
        if len(pool) > 1:
            seat_groups = (PLAYER_US, PLAYER_USSR) if self.pfsp_active_slots >= 2 else (0,)
            for seat_g in seat_groups:
                slots_g = self._slots_for_seat(seat_g)
                if len(slots_g) >= 2:
                    if not any(bool(self._opp_slot_draining[s]) for s in slots_g):
                        busy = [s for s in slots_g if int(self._opp_slot_refcounts[s]) > 0]
                        if busy:
                            s_old = max(
                                busy,
                                key=lambda s: (int(self._opp_slot_age[s]), int(self._opp_slot_games_assigned[s])),
                            )
                            if int(self._opp_slot_age[s_old]) >= 2:
                                self._opp_slot_draining[s_old] = True
                elif len(slots_g) == 1:
                    s0 = slots_g[0]
                    if int(self._opp_slot_refcounts[s0]) > 0 and int(self._opp_slot_age[s0]) >= 8:
                        self._opp_slot_draining[s0] = True

        # 3. Pin any PFSP env starting a fresh game (never mid-game)
        for ei in range(self.num_envs):
            if self.env_seat[ei] != 0 and int(self._env_opp_slot[ei]) < 0 and not bool(self._env_in_game[ei]):
                self._assign_env_opp_slot(ei, pool)

    def _sample_rollout_opponent(
        self,
        learner: AlphaStruggleNet,
        pool: PFSPOpponentPool | None,
    ) -> PoolEntry | None:
        if pool is None or len(pool) == 0 or not np.any(self.env_seat != 0):
            self._opp_entry = None
            return None
        entry = pool.sample()
        if entry is None:
            self._opp_entry = None
            return None
        opp_net = self._ensure_opp_net(learner)
        opp_net.load_state_dict(entry.state_dict, strict=True)
        opp_net.eval()
        self._opp_entry = entry
        return entry

    @torch.inference_mode()
    def _infer_learner(
        self,
        learner: AlphaStruggleNet,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        opp_hand_np: np.ndarray | None,
        temperature: float = 1.0,
        belief_np: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        o_arr = (
            obs_np
            if (obs_np.shape[1] == self.obs_width and obs_np.flags.c_contiguous)
            else np.ascontiguousarray(obs_np[:, :self.obs_width])
        )
        m_arr = mask_np if (mask_np.shape[1] == BASE_ACTION_SIZE and mask_np.flags.c_contiguous) else np.ascontiguousarray(mask_np[:, :BASE_ACTION_SIZE])
        obs_t = torch.from_numpy(o_arr).to(self.device, non_blocking=True)
        mask_t = torch.from_numpy(m_arr).to(self.device, non_blocking=True)
        priv_t = (
            torch.from_numpy(opp_hand_np if opp_hand_np.flags.c_contiguous else np.ascontiguousarray(opp_hand_np)).to(self.device, non_blocking=True)
            if (self.use_privileged_critic and opp_hand_np is not None)
            else None
        )
        belief_t = (
            torch.from_numpy(belief_np if belief_np.flags.c_contiguous else np.ascontiguousarray(belief_np)).to(self.device, dtype=torch.float32, non_blocking=True)
            if belief_np is not None
            else None
        )
        use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=use_amp):
            out = learner(obs_t, action_mask=mask_t, opp_true_hand=priv_t, card_belief=belief_t)
        logits = out["logits"].float() / max(temperature, 1e-6)
        dist = torch.distributions.Categorical(logits=logits)
        acts = dist.sample()
        logps = dist.log_prob(acts)
        vals = out["value"].float()
        is_macro = out["is_macro"]
        return (
            acts.cpu().numpy(),
            logps.cpu().numpy(),
            vals.cpu().numpy(),
            is_macro.cpu().numpy(),
        )

    @torch.inference_mode()
    def _infer_opponent(
        self,
        opp_net: AlphaStruggleNet,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        temperature: float = 1.0,
        belief_np: np.ndarray | None = None,
    ) -> np.ndarray:
        o_arr = (
            obs_np
            if (obs_np.shape[1] == self.obs_width and obs_np.flags.c_contiguous)
            else np.ascontiguousarray(obs_np[:, :self.obs_width])
        )
        m_arr = mask_np if (mask_np.shape[1] == BASE_ACTION_SIZE and mask_np.flags.c_contiguous) else np.ascontiguousarray(mask_np[:, :BASE_ACTION_SIZE])
        obs_t = torch.from_numpy(o_arr).to(self.device, non_blocking=True)
        mask_t = torch.from_numpy(m_arr).to(self.device, non_blocking=True)
        belief_t = (
            torch.from_numpy(belief_np if belief_np.flags.c_contiguous else np.ascontiguousarray(belief_np)).to(self.device, dtype=torch.float32, non_blocking=True)
            if belief_np is not None
            else None
        )
        use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=use_amp):
            out = opp_net(obs_t, action_mask=mask_t, opp_true_hand=None, card_belief=belief_t)
        logits = out["logits"].float() / max(temperature, 1e-6)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.sample().cpu().numpy()

    def collect(
        self,
        learner: AlphaStruggleNet,
        target_decisions: int,
        pool: PFSPOpponentPool | None = None,
        temperature: float = 1.0,
    ) -> RolloutBatch:
        """Collect at least `target_decisions` learner decisions and return a finalized `RolloutBatch`."""
        was_training = learner.training
        learner.eval()

        opp_temp = float(temperature) * float(self.pfsp_opp_temp)
        opp_entry: PoolEntry | None = None
        has_opp = False
        if self.pfsp_per_game_pin:
            self._prepare_pfsp_slots(learner, pool)
        else:
            opp_entry = self._sample_rollout_opponent(learner, pool)
            has_opp = opp_entry is not None and self._opp_net is not None

        # Accumulators for finalized trajectory segments
        fin_obs: list[np.ndarray] = []
        fin_masks: list[np.ndarray] = []
        fin_opp_hands: list[np.ndarray] = []
        fin_beliefs: list[np.ndarray] = []
        fin_actions: list[np.ndarray] = []
        fin_logps: list[np.ndarray] = []
        fin_values: list[np.ndarray] = []
        fin_advs: list[np.ndarray] = []
        fin_rets: list[np.ndarray] = []
        fin_macro: list[np.ndarray] = []

        collected = 0
        games_finished = 0
        us_wins = 0
        ussr_wins = 0
        pfsp_games = 0
        pfsp_wins = 0.0
        pfsp_us_games = 0
        pfsp_us_wins = 0.0
        pfsp_ussr_games = 0
        pfsp_ussr_wins = 0.0
        end_turns: list[int] = []
        ending_reasons: Counter[str] = Counter()

        def flush_traj(traj: _OpenTrajectory, term_reward: float, bootstrap: float, is_term: bool) -> None:
            if len(traj) == 0:
                return
            adv, ret = _compute_gae(
                traj.values,
                terminal_reward=term_reward,
                bootstrap_value=bootstrap,
                is_terminal=is_term,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                is_macro=traj.is_macro,
                two_timescale=self.two_timescale_gae,
                macro_lambda=self.macro_lambda,
                cut_micro_at_macro=self.cut_micro_at_macro,
                is_ar_start=traj.is_ar_start if self.smdp_ar_aligned else None,
                smdp_ar_aligned=self.smdp_ar_aligned,
            )
            fin_obs.append(np.stack(traj.obs, axis=0))
            fin_masks.append(np.stack(traj.masks, axis=0))
            fin_opp_hands.append(np.stack(traj.opp_hands, axis=0))
            if self.card_tracker is not None and traj.card_belief:
                fin_beliefs.append(np.stack(traj.card_belief, axis=0))
            fin_actions.append(np.asarray(traj.actions, dtype=np.int64))
            fin_logps.append(np.asarray(traj.logps, dtype=np.float32))
            fin_values.append(np.asarray(traj.values, dtype=np.float32))
            fin_advs.append(adv)
            fin_rets.append(ret)
            fin_macro.append(np.asarray(traj.is_macro, dtype=bool))
            traj.clear()

        practice_resets = 0
        late_war_scenario_resets = 0

        while collected < target_decisions:
            obs = self.runner.get_observations()       # (N, obs_width) view
            masks = self.runner.get_action_masks()     # (N, 304) view
            players, _turns, _vps, _terms, _utils = self.runner.get_env_scalars()
            self.runner.get_opponent_targets_into(self._choices_buf, self._opp_hands_buf)
            belief_all = self.card_tracker.update_and_get(obs) if self.card_tracker is not None else None

            # Partition envs into learner-decided vs PFSP-opponent-decided
            if self.pfsp_per_game_pin:
                is_pinned_pfsp = self._env_opp_slot >= 0
                is_learner_turn = (~is_pinned_pfsp) | (self.env_seat == players)
            elif has_opp:
                is_learner_turn = (self.env_seat == 0) | (self.env_seat == players)
            else:
                is_learner_turn = np.ones(self.num_envs, dtype=bool)

            learner_idx = np.flatnonzero(is_learner_turn)
            opp_idx = np.flatnonzero(~is_learner_turn)

            actions_all = np.zeros(self.num_envs, dtype=np.int64)

            if learner_idx.size > 0:
                if learner_idx.size == self.num_envs:
                    l_obs = np.array(obs[:, :self.obs_width], copy=True, order="C")
                    l_masks = np.array(masks[:, :BASE_ACTION_SIZE], copy=True, order="C")
                    l_opp_h = self._opp_hands_buf.copy()
                    l_belief = belief_all if belief_all is not None else None
                else:
                    l_obs = obs[learner_idx, :self.obs_width].copy()
                    l_masks = masks[learner_idx, :BASE_ACTION_SIZE].copy()
                    l_opp_h = self._opp_hands_buf[learner_idx].copy()
                    l_belief = belief_all[learner_idx] if belief_all is not None else None
                l_belief_fp16 = l_belief.astype(np.float16) if l_belief is not None else None
                l_ar_start = (
                    compute_decision_is_ar_start(torch.from_numpy(l_obs[:, GLOBAL_SLICE])).numpy()
                    if self.smdp_ar_aligned
                    else None
                )

                l_acts, l_logps, l_vals, l_macro = self._infer_learner(
                    learner, l_obs, l_masks, l_opp_h, temperature=temperature, belief_np=l_belief
                )
                actions_all[learner_idx] = l_acts

                for k, env_i in enumerate(learner_idx):
                    ei = int(env_i)
                    side = int(players[ei])
                    if side not in (PLAYER_US, PLAYER_USSR):
                        continue
                    is_m = bool(l_macro[k])
                    v_est = float(l_vals[k])
                    # Capture critical full-game Mid/Late-War & DEFCON-2/hand-crisis states into practice pool
                    # (lazy fast path avoids >95% of C++ get_state() deep copies)
                    if (
                        self.practice_pool is not None
                        and not self.is_practice_env[ei]
                        and not self.is_late_war_scenario_env[ei]
                        and is_m
                    ):
                        self.practice_pool.maybe_capture_lazy(
                            lambda _ei=ei: self.runner.get_state(_ei),
                            value_est=v_est,
                            is_macro=True,
                            turn=int(_turns[ei]),
                            vp=int(_vps[ei]),
                            belief_snap_fn=(
                                (lambda _ei=ei: self.card_tracker.clone_env(_ei))
                                if self.card_tracker is not None
                                else None
                            ),
                        )
                    self._trajs[(ei, side)].append(
                        obs=l_obs[k],
                        mask=l_masks[k],
                        opp_hand=l_opp_h[k],
                        action=int(l_acts[k]),
                        logp=float(l_logps[k]),
                        value=v_est,
                        is_macro=is_m,
                        card_belief=l_belief_fp16[k] if l_belief_fp16 is not None else None,
                        is_ar_start=bool(l_ar_start[k]) if l_ar_start is not None else False,
                    )
                    collected += 1

            if opp_idx.size > 0:
                if self.pfsp_per_game_pin:
                    opp_slots_for_idx = self._env_opp_slot[opp_idx]
                    for s in range(len(self._opp_slots)):
                        sub_mask = opp_slots_for_idx == s
                        if not np.any(sub_mask):
                            continue
                        sub_idx = opp_idx[sub_mask]
                        actions_all[sub_idx] = self._infer_opponent(
                            self._opp_slots[s],
                            obs[sub_idx, :self.obs_width],
                            masks[sub_idx, :BASE_ACTION_SIZE],
                            temperature=opp_temp,
                            belief_np=belief_all[sub_idx] if belief_all is not None else None,
                        )
                elif self._opp_net is not None:
                    o_acts = self._infer_opponent(
                        self._opp_net,
                        obs[opp_idx, :self.obs_width],
                        masks[opp_idx, :BASE_ACTION_SIZE],
                        temperature=opp_temp,
                        belief_np=belief_all[opp_idx] if belief_all is not None else None,
                    )
                    actions_all[opp_idx] = o_acts

            # Step all N C++ engines in parallel
            self.runner.step_flat_all(actions_all.tolist(), auto_advance=True)
            self._env_in_game[:] = True
            _p2, turns2, _vps2, terms2, utils2 = self.runner.get_env_scalars()

            term_indices = np.flatnonzero(terms2)
            did_set_state = False
            for env_i in term_indices:
                ei = int(env_i)
                util = float(utils2[ei])  # +1 US win, -1 USSR win, 0 draw
                games_finished += 1
                end_turns.append(int(turns2[ei]))
                if util > 0.0:
                    us_wins += 1
                elif util < 0.0:
                    ussr_wins += 1

                try:
                    reason = str(self.ts.game_ending_reason(self.runner.get_state(ei)))
                    ending_reasons[reason] += 1
                except Exception:
                    pass

                seat = int(self.env_seat[ei])
                if self.pfsp_per_game_pin:
                    pinned_slot = int(self._env_opp_slot[ei])
                    pinned_eid = int(self._env_opp_entry_id[ei])
                    if seat == 0 or pinned_slot < 0:
                        flush_traj(self._trajs[(ei, PLAYER_US)], util, 0.0, True)
                        flush_traj(self._trajs[(ei, PLAYER_USSR)], -util, 0.0, True)
                    else:
                        learner_ret = float(seat) * util
                        flush_traj(self._trajs[(ei, seat)], learner_ret, 0.0, True)
                        self._trajs[(ei, -seat)].clear()
                        won_score = 1.0 if learner_ret > 0 else (0.0 if learner_ret < 0 else 0.5)
                        if pool is not None and pinned_eid >= 0:
                            pool.record_result(pinned_eid, won_score, seat=seat)
                        pfsp_games += 1
                        pfsp_wins += won_score
                        if seat == PLAYER_US:
                            pfsp_us_games += 1
                            pfsp_us_wins += won_score
                        elif seat == PLAYER_USSR:
                            pfsp_ussr_games += 1
                            pfsp_ussr_wins += won_score
                        self._release_env_opp_slot(ei, pool)
                elif seat == 0 or not has_opp:
                    flush_traj(self._trajs[(ei, PLAYER_US)], util, 0.0, True)
                    flush_traj(self._trajs[(ei, PLAYER_USSR)], -util, 0.0, True)
                else:
                    learner_ret = float(seat) * util
                    flush_traj(self._trajs[(ei, seat)], learner_ret, 0.0, True)
                    self._trajs[(ei, -seat)].clear()
                    if pool is not None and opp_entry is not None:
                        won_score = 1.0 if learner_ret > 0 else (0.0 if learner_ret < 0 else 0.5)
                        pool.record_result(opp_entry.entry_id, won_score, seat=seat)
                        pfsp_games += 1
                        pfsp_wins += won_score
                        if seat == PLAYER_US:
                            pfsp_us_games += 1
                            pfsp_us_wins += won_score
                        elif seat == PLAYER_USSR:
                            pfsp_ussr_games += 1
                            pfsp_ussr_wins += won_score

                if self.is_late_war_scenario_env[ei]:
                    self._reset_late_war_scenario(ei)
                    did_set_state = True
                    if self.card_tracker is not None:
                        self.card_tracker.reset_env(ei)
                    late_war_scenario_resets += 1
                elif (
                    self.is_practice_env[ei]
                    and self.practice_pool is not None
                    and self.practice_pool.is_ready()
                ):
                    sampled = self.practice_pool.sample_with_belief(
                        self.ts,
                        reshuffle_opp_hand=False,
                        obs_features=self.obs_features,
                    )
                    if sampled is not None:
                        fresh_state, _cat, b_snap = sampled
                        self.runner.set_state(ei, fresh_state)
                        did_set_state = True
                        if self.card_tracker is not None:
                            if b_snap is not None:
                                self.card_tracker.restore_env(ei, b_snap)
                            else:
                                self.card_tracker.reset_env(ei)
                        practice_resets += 1
                    else:
                        self.runner.reset_game(ei, int(self.rng.integers(1, 2**31 - 1)))
                        if self.card_tracker is not None:
                            self.card_tracker.reset_env(ei)
                else:
                    self.runner.reset_game(ei, int(self.rng.integers(1, 2**31 - 1)))
                    if self.card_tracker is not None:
                        self.card_tracker.reset_env(ei)

                self._env_in_game[ei] = False
                if self.pfsp_per_game_pin and seat != 0 and pool is not None and len(pool) > 0:
                    self._assign_env_opp_slot(ei, pool)

            # BUG-1 defensive refresh whenever set_state was used on any terminated env
            if did_set_state:
                self.runner.refresh_all()

        # Bootstrap any remaining in-flight trajectories (AlphaDefect segment streaming)
        open_envs = [
            i for i in range(self.num_envs)
            if len(self._trajs[(i, PLAYER_US)]) > 0 or len(self._trajs[(i, PLAYER_USSR)]) > 0
        ]
        if open_envs:
            obs = self.runner.get_observations()
            masks = self.runner.get_action_masks()
            players, _turns, _vps, _terms, _utils = self.runner.get_env_scalars()
            self.runner.get_opponent_targets_into(self._choices_buf, self._opp_hands_buf)
            idx_arr = np.asarray(open_envs, dtype=np.int64)
            boot_belief = None
            if self.card_tracker is not None:
                boot_belief = self.card_tracker.update_and_get(obs[idx_arr], env_indices=idx_arr)
            _a, _lp, boot_vals, _m = self._infer_learner(
                learner,
                obs[idx_arr, :self.obs_width].copy(),
                masks[idx_arr, :BASE_ACTION_SIZE].copy(),
                self._opp_hands_buf[idx_arr].copy(),
                temperature=1.0,
                belief_np=boot_belief,
            )
            for k, ei in enumerate(open_envs):
                cur_p = int(players[ei])
                v_cur = float(boot_vals[k])
                for side in (PLAYER_US, PLAYER_USSR):
                    traj = self._trajs[(ei, side)]
                    if len(traj) > 0:
                        # Zero-sum identity: V_side(s) = +V_cur(s) if side == cur_p else -V_cur(s)
                        b_val = v_cur if side == cur_p else -v_cur
                        flush_traj(traj, 0.0, b_val, False)

        if was_training:
            learner.train()

        stats = {
            "collected_decisions": int(collected),
            "games_finished": int(games_finished),
            "us_win_rate": float(us_wins / max(games_finished, 1)),
            "ussr_win_rate": float(ussr_wins / max(games_finished, 1)),
            "mean_end_turn": float(np.mean(end_turns)) if end_turns else 0.0,
            "pfsp_games": int(pfsp_games),
            "pfsp_win_rate": float(pfsp_wins / max(pfsp_games, 1)) if pfsp_games > 0 else float("nan"),
            "practice_resets": int(practice_resets),
            "late_war_scenario_resets": int(late_war_scenario_resets),
            "ending_reasons": dict(ending_reasons),
        }
        if self.pfsp_per_game_pin:
            stats["pfsp_us_games"] = int(pfsp_us_games)
            stats["pfsp_us_win_rate"] = float(pfsp_us_wins / max(pfsp_us_games, 1)) if pfsp_us_games > 0 else float("nan")
            stats["pfsp_ussr_games"] = int(pfsp_ussr_games)
            stats["pfsp_ussr_win_rate"] = float(pfsp_ussr_wins / max(pfsp_ussr_games, 1)) if pfsp_ussr_games > 0 else float("nan")
            stats["pfsp_slot_reloads"] = int(self._pfsp_slot_reloads)

        return RolloutBatch(
            obs=torch.from_numpy(np.concatenate(fin_obs, axis=0)),
            masks=torch.from_numpy(np.concatenate(fin_masks, axis=0)),
            opp_hands=torch.from_numpy(np.concatenate(fin_opp_hands, axis=0)),
            actions=torch.from_numpy(np.concatenate(fin_actions, axis=0)),
            old_logps=torch.from_numpy(np.concatenate(fin_logps, axis=0)),
            old_values=torch.from_numpy(np.concatenate(fin_values, axis=0)),
            advantages=torch.from_numpy(np.concatenate(fin_advs, axis=0)),
            returns=torch.from_numpy(np.concatenate(fin_rets, axis=0)),
            is_macro=torch.from_numpy(np.concatenate(fin_macro, axis=0)),
            stats=stats,
            card_belief=(
                torch.from_numpy(np.concatenate(fin_beliefs, axis=0))
                if fin_beliefs
                else None
            ),
        )
