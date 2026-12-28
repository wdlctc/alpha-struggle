"""AlphaDefect-style Test-Time Information-Set Tree Search (IS-MCTS) for Twilight Struggle.

Directly implements AlphaDefect Section 2.4 & Appendix A.2 with AlphaStruggle v8 upgrades:
  - Strictly public information (no-SL): resamples opponent's unobserved cards from
    `{opp_unknown_hand ∪ DRAW_DECK}` (clearing unrevealed Stage-0 headlines and preserving
    Space-4 revealed headlines under `obs_features & HEADLINE_REVEAL`, BUG-3) and reseeds
    `rng_state` on every simulation, querying the network with `opp_true_hand=None`.
  - Belief- and NN-guided determinization (Tier 2A): weights Plackett-Luce / Gumbel-top-k
    determinization by `w * sigmoid(opp_hand_logits / T) + (1 - w) * p_opp_bayes` when
    the model exposes `opp_hand_logits`, falling back cleanly to `p_opp_bayes` / uniform.
  - Per-branch `PublicCardBeliefTracker` cloning and step-wise advancement (BUG-4) so
    `use_card_belief=True` models stay 100% in-distribution across every tree node.
  - Triggered only on uncertain multi-candidate decisions (`num_legal > 1` and
    `max_prob < skip_prob_threshold`, default `0.90`).
  - Root Sequential Halving over up to `max_root_candidates` (4) actions with probability
    `>= min_prior_prob` (0.02), using **common random numbers** (identical sampled hidden
    worlds across compared candidates within each round) and finalists-only final
    selection (`for cand in remaining:`, BUG-11).
  - True SO-ISMCTS (Cowling et al., 2012): collision-free public board/track/flag/context
    state keys that omit private opponent `SELECT_CARD` masks, track per-action
    `avail_visits`, lazily populate priors for newly seen opponent cards, and skip
    redundant NN forward passes on already-expanded internal nodes (BUG-12, BUG-13).
  - Batched GPU tree expansion (`batched=True`): runs active `(world, candidate)` branches
    in lockstep by depth ply, gathering leaf evaluations into a single batched forward pass.
  - Regularized policy improvement at the root:
      `argmax_a [ log π(a) + Q(a) / β ]`
    over surviving finalists with `visits >= min_visits`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .card_tracker import CHINA_CARD_IDX, PublicCardBeliefTracker, SideBeliefSnapshot
from .engine_loader import load_ts_engine
from .features import (
    BASE_ACTION_SIZE,
    BASE_OBS_SIZE,
    CARD_FEAT_DIM,
    CARD_SLICE,
    GLOBAL_SLICE,
    OBS_FEAT_OWN_KNOWN,
    SLOT_ACTIVE_CARD,
    SLOT_DECK_OR_HIDDEN,
    SLOT_KNOWN_OPP_HAND,
    SLOT_MY_HAND,
    get_obs_width,
)
from .model import AlphaStruggleNet
from .practice import _has_space4_reveal, resample_hidden_state


@dataclass
class SearchConfig:
    num_simulations: int = 32
    max_root_candidates: int = 4
    min_prior_prob: float = 0.02
    skip_prob_threshold: float = 0.90
    beta: float = 0.16
    min_visits: int = 2
    max_depth: int = 16
    c_puct: float = 1.25
    fpu_reduction: float = 0.25
    auto_step_prob_threshold: float = 0.85
    max_auto_chain: int = 4
    obs_features: int = 0
    reshuffle_opp_hand: bool = True
    seed: int = 12345
    use_neural_determinization: bool = True
    neural_det_weight: float = 0.7
    neural_det_temp: float = 1.0
    use_det_privileged_critic: bool = True
    simultaneous_headline_crn: bool = True
    batched: bool = True
    use_card_belief: bool | None = None


@dataclass
class _TreeNode:
    player: int  # +1 US, -1 USSR
    prior: dict[int, float] = field(default_factory=dict)
    visits: dict[int, int] = field(default_factory=dict)
    avail_visits: dict[int, int] = field(default_factory=dict)
    value_sum: dict[int, float] = field(default_factory=dict)
    virtual_visits: dict[int, int] = field(default_factory=dict)
    total_visits: int = 0

    def q_value(self, action: int, default: float = 0.0) -> float:
        n = self.visits.get(action, 0)
        return (self.value_sum[action] / n) if n > 0 else default


@dataclass
class _SimBranch:
    branch_id: int
    cand: int
    state: Any
    path: list[tuple[_TreeNode, int]]
    parent_key: tuple[Any, ...]
    world_id: int = 0
    depth: int = 0
    auto_chain: int = 0
    done: bool = False
    leaf_value_for_root: float = 0.0


def _board_influence_key(state: Any) -> tuple[int, ...]:
    """Exact compact signature of all 84 countries' US & USSR influences (public info)."""
    out: list[int] = []
    get_c = state.get_country
    for cid in range(84):
        c = get_c(cid)
        out.append((int(c.us_influence) << 8) | int(c.ussr_influence))
    return tuple(out)


def _public_state_key(
    ts: Any,
    state: Any,
    mask: np.ndarray,
    root_player: int | None = None,
) -> tuple[Any, ...]:
    """Collision-free public info-set signature for SO-ISMCTS node merging (BUG-13).

    Includes full public board influences, tracks, persistent effect flags, and decision
    context so distinct post-die-roll board states NEVER collide, while omitting
    `mask.tobytes()` on opponent `SELECT_CARD` nodes (`decision_player != root_player` and
    `decision_type == SELECT_CARD`) so opponent determinized hands merge into one
    SO-ISMCTS information-set node.
    """
    ctx = state.ctx()
    dec_p = int(ctx.decision_player)
    dec_t = ctx.decision_type
    is_opp_select_card = (
        root_player is not None
        and dec_p != int(root_player)
        and dec_t == ts.DecisionType.SELECT_CARD
    )
    mask_key = b"" if is_opp_select_card else mask.tobytes()
    return (
        int(state.turn),
        int(state.action_round),
        int(state.current_phase),
        int(state.headline_stage),
        int(state.defcon),
        int(state.victory_points),
        int(state.phasing_player),
        dec_p,
        int(dec_t),
        int(ctx.op_mode),
        int(ctx.event_stage),
        int(ctx.pending_ops_value),
        int(ctx.remaining_steps),
        int(ctx.resolving_card),
        int(ctx.pending_op_card),
        int(state.us_mil_ops),
        int(state.ussr_mil_ops),
        int(state.us_space_track),
        int(state.ussr_space_track),
        int(state.china_card_holder),
        int(state.china_card_playable),
        int(state.persistent_effects),
        _board_influence_key(state),
        mask_key,
    )


def _strip_opp_side_snapshot(snap: SideBeliefSnapshot, root_is_us: bool) -> SideBeliefSnapshot:
    """Return a copy of `snap` with the opponent's private tracking slot wiped (zero leakage)."""
    s_opp = 1 if root_is_us else 0
    initialized = snap.initialized.copy()
    prev_turn = snap.prev_turn.copy()
    prev_hidden = snap.prev_hidden.copy()
    prev_discard = snap.prev_discard.copy()
    prev_not_in_game = snap.prev_not_in_game.copy()
    prev_opp_unk = snap.prev_opp_unk.copy()
    p_opp = snap.p_opp.copy()
    fresh_reshuffle = snap.fresh_reshuffle.copy()
    new_era_arrival = snap.new_era_arrival.copy()
    unseen_turns = snap.unseen_turns.copy()
    prev_removed = (
        snap.prev_removed.copy()
        if hasattr(snap, "prev_removed") and snap.prev_removed is not None
        else np.zeros_like(prev_discard)
    )

    initialized[s_opp] = False
    prev_turn[s_opp] = 0
    prev_hidden[s_opp, :] = False
    prev_discard[s_opp, :] = False
    prev_removed[s_opp, :] = False
    prev_not_in_game[s_opp, :] = False
    prev_opp_unk[s_opp] = 0
    p_opp[s_opp, :] = 0.0
    fresh_reshuffle[s_opp, :] = False
    new_era_arrival[s_opp, :] = False
    unseen_turns[s_opp, :] = 0

    return SideBeliefSnapshot(
        initialized=initialized,
        prev_turn=prev_turn,
        prev_hidden=prev_hidden,
        prev_discard=prev_discard,
        prev_not_in_game=prev_not_in_game,
        prev_opp_unk=prev_opp_unk,
        p_opp=p_opp,
        fresh_reshuffle=fresh_reshuffle,
        new_era_arrival=new_era_arrival,
        unseen_turns=unseen_turns,
        prev_removed=prev_removed,
    )


class InformationSetTreeSearch:
    """AlphaDefect-style closed-loop SO-ISMCTS with Sequential Halving and batched GPU evaluation."""

    def __init__(
        self,
        model: AlphaStruggleNet,
        cfg: SearchConfig | None = None,
        device: torch.device | str = "cpu",
    ):
        self.ts = load_ts_engine()
        self.model = model
        self.cfg = cfg or SearchConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(self.cfg.seed)

        # Resolve obs_features, obs_width, and card-belief tracker configuration defensively
        model_obs_feat = int(getattr(getattr(model, "cfg", None), "obs_features", 0))
        self.obs_features = int(self.cfg.obs_features) if int(self.cfg.obs_features) != 0 else model_obs_feat
        self.obs_width = get_obs_width(self.obs_features)

        if self.cfg.use_card_belief is None:
            self.use_card_belief = bool(getattr(getattr(model, "cfg", None), "use_card_belief", False))
        else:
            self.use_card_belief = bool(self.cfg.use_card_belief)

        self.tracker_version = 2 if int(getattr(getattr(model, "cfg", None), "feature_version", 1)) >= 2 else 1
        self.own_known = bool(self.obs_features & OBS_FEAT_OWN_KNOWN)
        self._model_uses_priv_critic = bool(getattr(getattr(model, "cfg", None), "use_privileged_critic", False))
        self._det_priv_enabled = bool(self.cfg.use_det_privileged_critic) and self._model_uses_priv_critic

        # Stats for diagnostics & verification
        self.total_queries = 0
        self.searched_queries = 0
        self.changed_greedy = 0
        self.nn_evals = 0
        self.nn_batches = 0
        self.internal_skips = 0

    def _extract_det_opp_hand(self, state: Any, dec_player: Any) -> np.ndarray:
        """Extract determinized opponent hand from a resampled public simulation world (zero leakage)."""
        arr = np.zeros(110, dtype=np.float32)
        if dec_player == self.ts.Player.US:
            loc_u = self.ts.CardLocation.HAND_USSR_UNKNOWN
            loc_k = self.ts.CardLocation.HAND_USSR_KNOWN
        else:
            loc_u = self.ts.CardLocation.HAND_US_UNKNOWN
            loc_k = self.ts.CardLocation.HAND_US_KNOWN
        get_loc = state.get_card_location
        for cid in range(1, 111):
            loc = get_loc(cid)
            if loc == loc_u or loc == loc_k:
                arr[cid - 1] = 1.0
        return arr

    def _is_simultaneous_opp_headline(self, state: Any, dec_player: Any, root_player: int) -> bool:
        """True when `dec_player` is opponent picking a simultaneous unseen Stage-0 Headline."""
        if not self.cfg.simultaneous_headline_crn:
            return False
        if int(dec_player) == int(root_player):
            return False
        if state.current_phase != self.ts.Phase.HEADLINE or int(state.headline_stage) != 0:
            return False
        if state.ctx().decision_type != self.ts.DecisionType.SELECT_CARD:
            return False
        # If opponent legally has Space-4 reveal, they ARE allowed to see our headline and react!
        if bool(self.obs_features & int(getattr(self.ts, "OBS_FEATURE_HEADLINE_REVEAL", 4))):
            if _has_space4_reveal(self.ts, state, dec_player):
                return False
        return True

    def _sample_simultaneous_hl_action(
        self,
        world_id: int,
        legal: np.ndarray,
        probs: np.ndarray,
        world_hl_cache: dict[int, int],
    ) -> int:
        """Sample ONE shared opponent headline per CRN world_id independent of root candidate."""
        cached = world_hl_cache.get(world_id)
        if cached is not None and cached in legal:
            return cached
        p = np.maximum(probs[legal].astype(np.float64), 0.0)
        s = float(p.sum())
        if s <= 0.0:
            act = int(legal[0])
        else:
            p = p / s
            # Deterministic per-world sampler so identical world_id always picks the same opp headline
            w_rng = np.random.default_rng((int(self.cfg.seed) * 1000003 + int(world_id) * 9176 + 17) & 0x7FFFFFFF)
            act = int(w_rng.choice(legal, p=p))
        world_hl_cache[world_id] = act
        return act

    def _model_input_dtype(self) -> torch.dtype:
        try:
            p_dtype = next(self.model.parameters()).dtype
            if p_dtype in (torch.float16, torch.bfloat16):
                return p_dtype
        except StopIteration:
            pass
        return torch.float32

    def _extract_obs(self, state: Any, player: Any) -> np.ndarray:
        return np.asarray(
            self.ts.extract_observation_features(state, player, self.obs_features),
            dtype=np.float32,
        )[: self.obs_width]

    def _extract_mask(self, state: Any) -> np.ndarray:
        return np.asarray(
            self.ts.Engine.get_flat_action_mask(state, False, False),
            dtype=np.uint8,
        )[:BASE_ACTION_SIZE]

    @torch.no_grad()
    def _eval_batch(
        self,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        belief_np: np.ndarray | None = None,
        opp_hand_np: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Single batched GPU/CPU forward pass (`opp_hand_np` is strictly None at root, optional determinized hand in tree)."""
        bsz = int(obs_np.shape[0])
        self.nn_evals += bsz
        self.nn_batches += 1

        in_dtype = self._model_input_dtype()
        obs_t = torch.from_numpy(np.ascontiguousarray(obs_np)).to(device=self.device, dtype=in_dtype)
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_np)).to(device=self.device)
        belief_t = (
            torch.from_numpy(np.ascontiguousarray(belief_np)).to(device=self.device, dtype=in_dtype)
            if belief_np is not None
            else None
        )
        opp_t = (
            torch.from_numpy(np.ascontiguousarray(opp_hand_np)).to(device=self.device, dtype=in_dtype)
            if opp_hand_np is not None
            else None
        )
        out = self.model(obs_t, action_mask=mask_t, opp_true_hand=opp_t, card_belief=belief_t)
        probs = F.softmax(out["logits"].float(), dim=-1).cpu().numpy()
        vals = out["value"].float().cpu().numpy().reshape(-1)
        opp_logits = out["opp_hand_logits"].float().cpu().numpy() if "opp_hand_logits" in out else None
        return probs, vals, opp_logits

    @torch.no_grad()
    def _eval_state(
        self,
        state: Any,
        card_belief: np.ndarray | None = None,
        obs_np: np.ndarray | None = None,
        mask_np: np.ndarray | None = None,
        use_det_priv: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Single-state forward pass (kept backward compatible for callers/tests)."""
        player = state.ctx().decision_player
        obs_arr = obs_np if obs_np is not None else self._extract_obs(state, player)
        mask_arr = mask_np if mask_np is not None else self._extract_mask(state)
        b_batch = None
        if card_belief is not None:
            b_arr = np.asarray(card_belief, dtype=np.float32)
            b_batch = b_arr[None, ...] if b_arr.ndim == 2 else b_arr
        oh_batch = (
            self._extract_det_opp_hand(state, player)[None, :]
            if (use_det_priv and self._det_priv_enabled)
            else None
        )
        probs_b, vals_b, _ = self._eval_batch(
            obs_arr[None, :], mask_arr[None, :], belief_np=b_batch, opp_hand_np=oh_batch
        )
        return probs_b[0], mask_arr, float(vals_b[0])

    def _prepare_root_belief(
        self,
        root_obs: np.ndarray,
        root_is_us: bool,
        belief_snap: SideBeliefSnapshot | None,
        root_belief: np.ndarray | None,
    ) -> tuple[np.ndarray | None, SideBeliefSnapshot | None]:
        """Return `(root_belief (110, 4) | None, clean_root_snap | None)` for root & branch trackers."""
        if not self.use_card_belief:
            return None, None

        if root_belief is not None:
            rb = np.asarray(root_belief, dtype=np.float32)
            if rb.ndim == 3:
                rb = rb[0]
            if belief_snap is not None:
                return rb, _strip_opp_side_snapshot(belief_snap, root_is_us=root_is_us)
            # Build a clean snapshot initialized at root so simulated branches advance consistently
            tr = PublicCardBeliefTracker(1, tracker_version=self.tracker_version, own_known=self.own_known)
            tr.update_and_get(root_obs[None, :])
            s_root = 0 if root_is_us else 1
            hidden_mask = root_obs[:BASE_OBS_SIZE][CARD_SLICE].reshape(110, CARD_FEAT_DIM)[:, SLOT_DECK_OR_HIDDEN] > 0.5
            tr.p_opp[0, s_root, :] = 0.0
            tr.p_opp[0, s_root, hidden_mask] = np.clip(rb[hidden_mask, 0], 0.0, 1.0)
            return rb, _strip_opp_side_snapshot(tr.clone_env(0), root_is_us=root_is_us)

        tr = PublicCardBeliefTracker(1, tracker_version=self.tracker_version, own_known=self.own_known)
        if belief_snap is not None:
            tr.restore_env(0, _strip_opp_side_snapshot(belief_snap, root_is_us=root_is_us))
        rb = tr.update_and_get(root_obs[None, :])[0]
        return rb, _strip_opp_side_snapshot(tr.clone_env(0), root_is_us=root_is_us)

    def _compute_det_card_probs(
        self,
        opp_hand_logits: np.ndarray | None,
        root_belief: np.ndarray | None,
        root_obs: np.ndarray,
    ) -> np.ndarray | None:
        """Compute `(110,)` Plackett-Luce determinization weights from neural opp-hand head + Bayesian belief."""
        if not self.cfg.use_neural_determinization:
            return None

        p_bayes: np.ndarray | None = None
        if root_belief is not None:
            p_bayes = np.clip(np.asarray(root_belief[:, 0], dtype=np.float64), 1e-4, 1.0 - 1e-4)

        if opp_hand_logits is not None:
            temp = max(float(self.cfg.neural_det_temp), 1e-4)
            logits = np.clip(np.asarray(opp_hand_logits, dtype=np.float64) / temp, -30.0, 30.0)
            p_neural = 1.0 / (1.0 + np.exp(-logits))
            w = float(np.clip(self.cfg.neural_det_weight, 0.0, 1.0))
            if p_bayes is not None:
                p_mix = w * p_neural + (1.0 - w) * p_bayes
            else:
                # Calibrate uniform fallback scale to actual n_opp_unk / n_hidden at root
                base = root_obs[:BASE_OBS_SIZE]
                cards = base[CARD_SLICE].reshape(110, CARD_FEAT_DIM)
                glob = base[GLOBAL_SLICE]
                hidden = cards[:, SLOT_DECK_OR_HIDDEN] > 0.5
                n_h = int(hidden.sum())
                opp_tot = int(np.rint(glob[70] * 10.0))
                known_opp = cards[:, SLOT_KNOWN_OPP_HAND] > 0.5
                if self.own_known or self.tracker_version >= 2:
                    known_opp = known_opp & (~(cards[:, SLOT_MY_HAND] > 0.5))
                in_headline = int(np.rint(glob[9] * 6.0)) == 1
                hl_stage = int(np.rint(glob[72 + 19] * 3.0))
                if in_headline and hl_stage == 1:
                    act_vals = cards[:, SLOT_ACTIVE_CARD]
                    is_hl_committed_opp = known_opp & (
                        ((act_vals > 0.2) & (act_vals < 0.45)) | (act_vals > 0.85)
                    )
                    known_opp = known_opp & (~is_hl_committed_opp)
                kn_non_china = int(known_opp.sum()) - int(known_opp[CHINA_CARD_IDX])
                n_unk = max(0, opp_tot - kn_non_china)
                u_val = float(np.clip(n_unk / max(n_h, 1), 1e-4, 1.0 - 1e-4)) if n_h > 0 else 0.25
                p_mix = w * p_neural + (1.0 - w) * u_val
            return np.clip(p_mix, 1e-4, 1.0 - 1e-4).astype(np.float32)

        if p_bayes is not None:
            return p_bayes.astype(np.float32)
        return None

    def _select_child_action(
        self,
        node: _TreeNode,
        legal_actions: np.ndarray,
        add_virtual: bool = False,
    ) -> int:
        """SO-ISMCTS PUCT child selection with per-action availability counts and normalized Q."""
        # Increment availability counts for every legal action at this visit (Cowling et al., 2012)
        for a_np in legal_actions:
            a = int(a_np)
            node.avail_visits[a] = node.avail_visits.get(a, 0) + 1

        # Fixed win-probability scaling Q in [-1, 1] -> [0, 1] with KataGo/AlphaZero FPU reduction.
        # Avoids min-max 100x noise amplification when visited Q values are close and prevents
        # exploring low-prior catastrophic children (e.g. DEFCON suicide) that pollute root Q.
        visited_qs = [node.q_value(int(a)) for a in legal_actions if node.visits.get(int(a), 0) > 0]
        base_q = float(np.mean(visited_qs)) if visited_qs else 0.0
        fpu_q = max(-1.0, base_q - float(self.cfg.fpu_reduction))

        # Renormalize cached priors across currently legal actions (handles merged opponent hands)
        raw_priors = [max(node.prior.get(int(a), 1e-4), 1e-6) for a in legal_actions]
        p_sum = sum(raw_priors)
        if p_sum <= 0.0:
            p_sum = 1.0

        best_a = int(legal_actions[0])
        best_score = -1e18
        for a_np, raw_p in zip(legal_actions, raw_priors):
            a = int(a_np)
            n_a = node.visits.get(a, 0)
            virt_a = node.virtual_visits.get(a, 0)
            avail_a = max(node.avail_visits.get(a, 1), 1)
            p_a = raw_p / p_sum
            q_raw = node.q_value(a, default=fpu_q)
            q_norm = min(1.0, max(0.0, 0.5 * (q_raw + 1.0)))
            if virt_a > 0:
                q_norm = (q_norm * max(n_a, 1)) / float(max(n_a, 1) + virt_a)
            score = q_norm + self.cfg.c_puct * p_a * math.sqrt(avail_a) / (1.0 + n_a + virt_a)
            if score > best_score:
                best_score = score
                best_a = a

        if add_virtual:
            node.virtual_visits[best_a] = node.virtual_visits.get(best_a, 0) + 1
        return best_a

    @staticmethod
    def _backprop_branch(
        br: _SimBranch,
        root_player: int,
        release_virtual: bool = False,
    ) -> None:
        v_root = br.leaf_value_for_root
        for node, act in reversed(br.path):
            if release_virtual:
                cur_v = node.virtual_visits.get(act, 0)
                if cur_v > 0:
                    node.virtual_visits[act] = cur_v - 1
            v_node = v_root if node.player == root_player else -v_root
            node.visits[act] = node.visits.get(act, 0) + 1
            node.value_sum[act] = node.value_sum.get(act, 0.0) + v_node
            node.total_visits += 1

    def _simulate_from_root_action(
        self,
        world_state: Any,
        root_action: int,
        root_player: int,
        nodes: dict[tuple[Any, ...], _TreeNode],
        root_snap: SideBeliefSnapshot | None = None,
        world_id: int = 0,
        world_hl_cache: dict[int, int] | None = None,
    ) -> float:
        """Sequential single-branch simulation (used when `batched=False`)."""
        st = world_state.clone()
        self.ts.Engine.step_flat(st, int(root_action), auto_advance=True)
        hl_cache = world_hl_cache if world_hl_cache is not None else {}

        branch_tracker: PublicCardBeliefTracker | None = None
        if self.use_card_belief:
            branch_tracker = PublicCardBeliefTracker(
                1, tracker_version=self.tracker_version, own_known=self.own_known
            )
            if root_snap is not None:
                branch_tracker.restore_env(0, root_snap)

        br = _SimBranch(
            branch_id=0,
            cand=int(root_action),
            state=st,
            path=[],
            parent_key=("root", int(root_action)),
            world_id=int(world_id),
            depth=0,
            auto_chain=0,
        )

        while True:
            if self.ts.Engine.is_terminal(st):
                util = float(self.ts.Engine.get_terminal_utility(st))
                br.leaf_value_for_root = util if root_player == int(self.ts.Player.US) else -util
                break

            dec_player = st.ctx().decision_player
            if dec_player == self.ts.Player.NONE:
                if not self.ts.Engine.auto_advance_step(st):
                    break
                continue

            cur_p = int(dec_player)
            mask = self._extract_mask(st)
            legal = np.flatnonzero(mask > 0)

            obs_np: np.ndarray | None = None
            belief_np: np.ndarray | None = None
            if branch_tracker is not None:
                obs_np = self._extract_obs(st, dec_player)
                belief_np = branch_tracker.update_and_get(obs_np[None, :])[0]

            # Simultaneous unseen Stage-0 Headline: sample ONE opponent headline per CRN world_id
            # independent of root candidate so opponent cannot counter-pick (e.g. Defectors).
            if legal.size > 0 and self._is_simultaneous_opp_headline(st, dec_player, root_player):
                if br.world_id in hl_cache and hl_cache[br.world_id] in legal:
                    act = hl_cache[br.world_id]
                else:
                    probs, _mask, _v = self._eval_state(
                        st, card_belief=belief_np, obs_np=obs_np, mask_np=mask, use_det_priv=True
                    )
                    act = self._sample_simultaneous_hl_action(br.world_id, legal, probs, hl_cache)
                self.ts.Engine.step_flat(st, act, auto_advance=True)
                br.depth += 1
                continue

            node_key = (br.parent_key, _public_state_key(self.ts, st, mask, root_player=root_player))

            if br.depth >= self.cfg.max_depth or legal.size == 0:
                _probs, _mask, val_cur = self._eval_state(
                    st, card_belief=belief_np, obs_np=obs_np, mask_np=mask, use_det_priv=True
                )
                br.leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                break

            node = nodes.get(node_key)
            if node is None:
                probs, _mask, val_cur = self._eval_state(
                    st, card_belief=belief_np, obs_np=obs_np, mask_np=mask, use_det_priv=True
                )
                node = _TreeNode(
                    player=cur_p,
                    prior={int(a): float(probs[int(a)]) for a in legal},
                )
                nodes[node_key] = node
                best_a = int(legal[np.argmax(probs[legal])])
                if (
                    br.auto_chain < int(self.cfg.max_auto_chain)
                    and br.depth + 1 < int(self.cfg.max_depth)
                    and (legal.size == 1 or float(probs[best_a]) >= float(self.cfg.auto_step_prob_threshold))
                ):
                    node.avail_visits[best_a] = node.avail_visits.get(best_a, 0) + 1
                    br.path.append((node, best_a))
                    br.parent_key = (node_key, best_a)
                    self.ts.Engine.step_flat(st, best_a, auto_advance=True)
                    br.depth += 1
                    br.auto_chain += 1
                    continue
                br.leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                break

            # Internal hit: skip NN forward unless a merged opponent node sees a brand-new legal action
            if legal.size == 1:
                self.internal_skips += 1
                act = int(legal[0])
                node.avail_visits[act] = node.avail_visits.get(act, 0) + 1
            else:
                missing = [int(a) for a in legal if int(a) not in node.prior]
                if missing:
                    probs, _mask, _val_cur = self._eval_state(
                        st, card_belief=belief_np, obs_np=obs_np, mask_np=mask, use_det_priv=True
                    )
                    for a in missing:
                        node.prior[a] = float(probs[a])
                else:
                    self.internal_skips += 1
                act = self._select_child_action(node, legal, add_virtual=False)

            br.path.append((node, act))
            br.parent_key = (node_key, act)
            self.ts.Engine.step_flat(st, act, auto_advance=True)
            br.depth += 1

        self._backprop_branch(br, root_player=root_player, release_virtual=False)
        return br.leaf_value_for_root

    def _run_wave_batched(
        self,
        wave_worlds: list[tuple[int, Any]],
        remaining: list[int],
        root_player: int,
        nodes: dict[tuple[Any, ...], _TreeNode],
        root_snap: SideBeliefSnapshot | None,
        use_virtual: bool,
        world_hl_cache: dict[int, int] | None = None,
    ) -> list[tuple[int, float]]:
        """Run all `(world, candidate)` branches in `wave_worlds x remaining` in lockstep by depth ply."""
        hl_cache = world_hl_cache if world_hl_cache is not None else {}
        branches: list[_SimBranch] = []
        bid = 0
        for wid, w in wave_worlds:
            for cand in remaining:
                st = w.clone()
                self.ts.Engine.step_flat(st, int(cand), auto_advance=True)
                branches.append(
                    _SimBranch(
                        branch_id=bid,
                        cand=int(cand),
                        state=st,
                        path=[],
                        parent_key=("root", int(cand)),
                        world_id=int(wid),
                        depth=0,
                        auto_chain=0,
                    )
                )
                bid += 1

        m_total = len(branches)
        branch_tracker: PublicCardBeliefTracker | None = None
        if self.use_card_belief and m_total > 0:
            branch_tracker = PublicCardBeliefTracker(
                m_total, tracker_version=self.tracker_version, own_known=self.own_known
            )
            if root_snap is not None:
                for i in range(m_total):
                    branch_tracker.restore_env(i, root_snap)

        active: list[_SimBranch] = list(branches)

        while active:
            # 1. Auto-advance and resolve terminal branches
            still_active: list[_SimBranch] = []
            for br in active:
                st = br.state
                while not self.ts.Engine.is_terminal(st) and st.ctx().decision_player == self.ts.Player.NONE:
                    if not self.ts.Engine.auto_advance_step(st):
                        break
                if self.ts.Engine.is_terminal(st):
                    util = float(self.ts.Engine.get_terminal_utility(st))
                    br.leaf_value_for_root = util if root_player == int(self.ts.Player.US) else -util
                    br.done = True
                    self._backprop_branch(br, root_player=root_player, release_virtual=use_virtual)
                elif st.ctx().decision_player == self.ts.Player.NONE:
                    br.leaf_value_for_root = 0.0
                    br.done = True
                    self._backprop_branch(br, root_player=root_player, release_virtual=use_virtual)
                else:
                    still_active.append(br)

            if not still_active:
                break

            # 2. Extract masks (and advance per-branch belief trackers if enabled)
            n_act = len(still_active)
            dec_players = [br.state.ctx().decision_player for br in still_active]
            masks = [self._extract_mask(br.state) for br in still_active]
            legals = [np.flatnonzero(m > 0) for m in masks]

            obs_list: list[np.ndarray | None] = [None] * n_act
            belief_batch: np.ndarray | None = None
            if branch_tracker is not None:
                obs_arr = np.empty((n_act, self.obs_width), dtype=np.float32)
                env_ids = np.empty(n_act, dtype=np.int64)
                for idx, (br, dp) in enumerate(zip(still_active, dec_players)):
                    o = self._extract_obs(br.state, dp)
                    obs_arr[idx] = o
                    obs_list[idx] = o
                    env_ids[idx] = br.branch_id
                belief_batch = branch_tracker.update_and_get(obs_arr, env_indices=env_ids)

            # 3. Classify into NN-needing leaves/lazy-priors/sim-hl vs zero-NN fast internal hits
            # Each NN item tuple: (kind, local_idx, node_key, node_or_none)
            # kind in {"cutoff", "expand", "lazy_prior", "sim_hl"}
            nn_items: list[tuple[str, int, tuple[Any, ...], _TreeNode | None]] = []
            fast_internals: list[tuple[int, tuple[Any, ...], _TreeNode]] = []
            fast_sim_hl: list[tuple[int, int]] = []

            for idx, (br, dp, mask, legal) in enumerate(zip(still_active, dec_players, masks, legals)):
                if legal.size > 0 and self._is_simultaneous_opp_headline(br.state, dp, root_player):
                    cached = hl_cache.get(br.world_id)
                    if cached is not None and cached in legal:
                        fast_sim_hl.append((idx, cached))
                    else:
                        nn_items.append(("sim_hl", idx, (), None))
                    continue

                node_key = (br.parent_key, _public_state_key(self.ts, br.state, mask, root_player=root_player))
                if br.depth >= self.cfg.max_depth or legal.size == 0:
                    nn_items.append(("cutoff", idx, node_key, None))
                    continue

                node = nodes.get(node_key)
                if node is None:
                    nn_items.append(("expand", idx, node_key, None))
                    continue

                if legal.size == 1:
                    fast_internals.append((idx, node_key, node))
                elif any(int(a) not in node.prior for a in legal):
                    nn_items.append(("lazy_prior", idx, node_key, node))
                else:
                    fast_internals.append((idx, node_key, node))

            next_active: list[_SimBranch] = []

            for idx, cached_act in fast_sim_hl:
                br = still_active[idx]
                self.ts.Engine.step_flat(br.state, cached_act, auto_advance=True)
                br.depth += 1
                next_active.append(br)

            # 4. Run ONE batched GPU/CPU forward pass for all NN-requiring branches at this ply
            if nn_items:
                k_nn = len(nn_items)
                nn_obs = np.empty((k_nn, self.obs_width), dtype=np.float32)
                nn_masks = np.empty((k_nn, BASE_ACTION_SIZE), dtype=np.uint8)
                nn_beliefs = (
                    np.empty((k_nn, 110, belief_batch.shape[2]), dtype=np.float32)
                    if belief_batch is not None
                    else None
                )
                nn_opp_hands = (
                    np.empty((k_nn, 110), dtype=np.float32)
                    if self._det_priv_enabled
                    else None
                )
                for row_i, (_kind, idx, _nk, _nd) in enumerate(nn_items):
                    o = obs_list[idx]
                    if o is None:
                        o = self._extract_obs(still_active[idx].state, dec_players[idx])
                    nn_obs[row_i] = o
                    nn_masks[row_i] = masks[idx]
                    if nn_beliefs is not None and belief_batch is not None:
                        nn_beliefs[row_i] = belief_batch[idx]
                    if nn_opp_hands is not None:
                        nn_opp_hands[row_i] = self._extract_det_opp_hand(
                            still_active[idx].state, dec_players[idx]
                        )

                probs_b, vals_b, _ = self._eval_batch(
                    nn_obs, nn_masks, belief_np=nn_beliefs, opp_hand_np=nn_opp_hands
                )

                for row_i, (kind, idx, node_key, node_opt) in enumerate(nn_items):
                    br = still_active[idx]
                    cur_p = int(dec_players[idx])
                    legal = legals[idx]
                    probs = probs_b[row_i]
                    val_cur = float(vals_b[row_i])

                    if kind == "sim_hl":
                        act = self._sample_simultaneous_hl_action(br.world_id, legal, probs, hl_cache)
                        self.ts.Engine.step_flat(br.state, act, auto_advance=True)
                        br.depth += 1
                        next_active.append(br)
                    elif kind == "cutoff":
                        br.leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                        br.done = True
                        self._backprop_branch(br, root_player=root_player, release_virtual=use_virtual)
                    elif kind == "expand":
                        existing = nodes.get(node_key)
                        if existing is None:
                            node_created = _TreeNode(
                                player=cur_p,
                                prior={int(a): float(probs[int(a)]) for a in legal},
                            )
                            nodes[node_key] = node_created
                        else:
                            node_created = existing
                            for a in legal:
                                ai = int(a)
                                if ai not in existing.prior:
                                    existing.prior[ai] = float(probs[ai])
                        best_a = int(legal[np.argmax(probs[legal])])
                        if (
                            br.auto_chain < int(self.cfg.max_auto_chain)
                            and br.depth + 1 < int(self.cfg.max_depth)
                            and (legal.size == 1 or float(probs[best_a]) >= float(self.cfg.auto_step_prob_threshold))
                        ):
                            node_created.avail_visits[best_a] = node_created.avail_visits.get(best_a, 0) + 1
                            if use_virtual:
                                node_created.virtual_visits[best_a] = node_created.virtual_visits.get(best_a, 0) + 1
                            br.path.append((node_created, best_a))
                            br.parent_key = (node_key, best_a)
                            self.ts.Engine.step_flat(br.state, best_a, auto_advance=True)
                            br.depth += 1
                            br.auto_chain += 1
                            next_active.append(br)
                        else:
                            br.leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                            br.done = True
                            self._backprop_branch(br, root_player=root_player, release_virtual=use_virtual)
                    else:
                        # lazy_prior: populate newly observed opponent cards and continue descending
                        assert node_opt is not None
                        for a in legal:
                            ai = int(a)
                            if ai not in node_opt.prior:
                                node_opt.prior[ai] = float(probs[ai])
                        act = self._select_child_action(node_opt, legal, add_virtual=use_virtual)
                        br.path.append((node_opt, act))
                        br.parent_key = (node_key, act)
                        self.ts.Engine.step_flat(br.state, act, auto_advance=True)
                        br.depth += 1
                        next_active.append(br)

            # 5. Step all zero-NN fast internal hits
            for idx, node_key, node in fast_internals:
                br = still_active[idx]
                legal = legals[idx]
                self.internal_skips += 1
                if legal.size == 1:
                    act = int(legal[0])
                    node.avail_visits[act] = node.avail_visits.get(act, 0) + 1
                    if use_virtual:
                        node.virtual_visits[act] = node.virtual_visits.get(act, 0) + 1
                else:
                    act = self._select_child_action(node, legal, add_virtual=use_virtual)
                br.path.append((node, act))
                br.parent_key = (node_key, act)
                self.ts.Engine.step_flat(br.state, act, auto_advance=True)
                br.depth += 1
                next_active.append(br)

            active = next_active

        return [(br.cand, br.leaf_value_for_root) for br in branches]

    def select_action(
        self,
        state: Any,
        belief_snap: SideBeliefSnapshot | None = None,
        root_belief: np.ndarray | None = None,
    ) -> int:
        """Select action for `state` using blueprint policy + SO-ISMCTS when uncertain."""
        self.total_queries += 1
        was_training = self.model.training
        self.model.eval()

        root_player_enum = state.ctx().decision_player
        root_player = int(root_player_enum)
        root_is_us = root_player == int(self.ts.Player.US)

        root_obs = self._extract_obs(state, root_player_enum)
        mask = self._extract_mask(state)
        legal = np.flatnonzero(mask > 0)
        if legal.size == 0:
            if was_training:
                self.model.train()
            return 0
        if legal.size == 1:
            if was_training:
                self.model.train()
            return int(legal[0])

        eff_root_belief, clean_root_snap = self._prepare_root_belief(
            root_obs=root_obs,
            root_is_us=root_is_us,
            belief_snap=belief_snap,
            root_belief=root_belief,
        )
        b_batch = eff_root_belief[None, ...] if eff_root_belief is not None else None
        probs_b, _vals_b, opp_logits_b = self._eval_batch(root_obs[None, :], mask[None, :], belief_np=b_batch)
        probs = probs_b[0]
        opp_logits = opp_logits_b[0] if opp_logits_b is not None else None

        greedy_action = int(legal[np.argmax(probs[legal])])
        max_prob = float(probs[greedy_action])

        # AlphaDefect gate: only search when policy is uncertain (< 0.90)
        if max_prob >= self.cfg.skip_prob_threshold or self.cfg.num_simulations <= 0:
            if was_training:
                self.model.train()
            return greedy_action

        # Select up to max_root_candidates (4) candidates above min_prior_prob (0.02)
        sorted_legal = legal[np.argsort(-probs[legal])]
        candidates = [
            int(a) for a in sorted_legal[: self.cfg.max_root_candidates]
            if float(probs[int(a)]) >= self.cfg.min_prior_prob
        ]
        if greedy_action not in candidates:
            candidates.insert(0, greedy_action)
        if len(candidates) <= 1:
            if was_training:
                self.model.train()
            return greedy_action

        self.searched_queries += 1
        nodes: dict[tuple[Any, ...], _TreeNode] = {}
        root_visits: dict[int, int] = {a: 0 for a in candidates}
        root_val_sum: dict[int, float] = {a: 0.0 for a in candidates}

        det_card_probs = self._compute_det_card_probs(opp_logits, eff_root_belief, root_obs)

        # Two-round Sequential Halving with Common Random Numbers (AlphaDefect Appendix A.2)
        remaining = list(candidates)
        budget_left = int(self.cfg.num_simulations)
        n_rounds = 2 if len(remaining) > 2 else 1
        next_world_id = 0
        world_hl_cache: dict[int, int] = {}

        for r_idx in range(n_rounds):
            if budget_left <= 0 or not remaining:
                break
            round_budget = budget_left if r_idx == n_rounds - 1 else (budget_left // 2)
            sims_per_cand = max(1, round_budget // len(remaining))

            # Sample `sims_per_cand` hidden worlds SHARED by all candidates in this round (CRN)
            # BUG-3 fix + Tier 2A: forward obs_features and neural/Bayesian card_probs
            worlds: list[tuple[int, Any]] = []
            for _ in range(sims_per_cand):
                w = resample_hidden_state(
                    self.ts,
                    state,
                    perspective=root_player_enum,
                    rng=self.rng,
                    reshuffle_opp_hand=self.cfg.reshuffle_opp_hand,
                    obs_features=self.obs_features,
                    card_probs=det_card_probs,
                    temperature=1.0,
                )
                worlds.append((next_world_id, w))
                next_world_id += 1

            if self.cfg.batched:
                # Warm top 2 plies 1 world at a time on Round 0 (batch size = len(remaining)),
                # then batch multiple worlds per wave (target batch ~8) using virtual visits!
                w_pos = 0
                if r_idx == 0:
                    warmup_n = min(len(worlds), 2)
                    while w_pos < warmup_n:
                        results = self._run_wave_batched(
                            wave_worlds=[worlds[w_pos]],
                            remaining=remaining,
                            root_player=root_player,
                            nodes=nodes,
                            root_snap=clean_root_snap,
                            use_virtual=False,
                            world_hl_cache=world_hl_cache,
                        )
                        for cand, v in results:
                            root_visits[cand] += 1
                            root_val_sum[cand] += v
                            budget_left -= 1
                        w_pos += 1

                wave_worlds_sz = max(1, min(4, 8 // max(len(remaining), 1)))
                while w_pos < len(worlds):
                    chunk = worlds[w_pos : w_pos + wave_worlds_sz]
                    results = self._run_wave_batched(
                        wave_worlds=chunk,
                        remaining=remaining,
                        root_player=root_player,
                        nodes=nodes,
                        root_snap=clean_root_snap,
                        use_virtual=(len(chunk) > 1),
                        world_hl_cache=world_hl_cache,
                    )
                    for cand, v in results:
                        root_visits[cand] += 1
                        root_val_sum[cand] += v
                        budget_left -= 1
                    w_pos += len(chunk)
            else:
                for wid, w in worlds:
                    for cand in remaining:
                        v = self._simulate_from_root_action(
                            w,
                            cand,
                            root_player,
                            nodes,
                            root_snap=clean_root_snap,
                            world_id=wid,
                            world_hl_cache=world_hl_cache,
                        )
                        root_visits[cand] += 1
                        root_val_sum[cand] += v
                        budget_left -= 1

            # Halve candidates by regularized score: log pi(a) + Q(a) / beta
            if r_idx < n_rounds - 1 and len(remaining) > 2:
                scored = []
                for cand in remaining:
                    q = root_val_sum[cand] / max(root_visits[cand], 1)
                    reg = math.log(max(float(probs[cand]), 1e-8)) + q / self.cfg.beta
                    scored.append((reg, cand))
                scored.sort(reverse=True)
                keep_k = max(2, len(remaining) // 2)
                remaining = [c for _, c in scored[:keep_k]]
                if greedy_action not in remaining:
                    remaining[-1] = greedy_action

        # Final regularized policy improvement: argmax_a [ log pi(a) + Q(a) / beta ]
        # BUG-11 fix: iterate strictly over surviving finalists in `remaining`, NEVER `candidates`!
        best_action = greedy_action
        best_score = -1e18
        for cand in remaining:
            if root_visits[cand] < self.cfg.min_visits:
                continue
            q = root_val_sum[cand] / root_visits[cand]
            score = math.log(max(float(probs[cand]), 1e-8)) + q / self.cfg.beta
            if score > best_score:
                best_score = score
                best_action = cand

        if best_action != greedy_action:
            self.changed_greedy += 1
        if was_training:
            self.model.train()
        return best_action
