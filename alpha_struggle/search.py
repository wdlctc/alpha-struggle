"""AlphaDefect-style Test-Time Information-Set Tree Search (IS-MCTS) for Twilight Struggle.

Directly implements AlphaDefect Section 2.4 & Appendix A.2:
  - Strictly public information (no-SL): resamples opponent's unobserved cards from
    `{opp_unknown_hand ∪ DRAW_DECK}` and reseeds `rng_state` on every simulation, and queries
    the network with `opp_true_hand=None` (privileged inputs zeroed out).
  - Triggered only on uncertain multi-candidate decisions (`num_legal > 1` and
    `max_prob < skip_prob_threshold`, default `0.90`).
  - Root Sequential Halving over up to `max_root_candidates` (4) actions with probability
    `>= min_prior_prob` (0.02), using **common random numbers** (identical sampled hidden
    worlds across compared candidates within each round) to crush Monte Carlo variance!
  - Closed-loop information-set tree keyed by `(parent, action, public_state_key)` with
    Gumbel-style child selection (`log π(a) + c_visit * Q_norm(a)`) and zero-sum sign
    flipping across US/USSR turns.
  - Regularized policy improvement at the root:
      `argmax_a [ log π(a) + Q(a) / β ]`
    over candidates with `visits >= min_visits`, keeping the greedy blueprint choice `g`
    unless `Q(a) - Q(g) > β * log(π(g) / π(a))`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .engine_loader import load_ts_engine
from .features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from .model import AlphaStruggleNet
from .practice import resample_hidden_state


@dataclass
class SearchConfig:
    num_simulations: int = 32
    max_root_candidates: int = 4
    min_prior_prob: float = 0.02
    skip_prob_threshold: float = 0.90
    beta: float = 0.06
    min_visits: int = 2
    max_depth: int = 16
    c_puct: float = 1.25
    obs_features: int = 0
    reshuffle_opp_hand: bool = True
    seed: int = 12345


@dataclass
class _TreeNode:
    player: int  # +1 US, -1 USSR
    prior: dict[int, float] = field(default_factory=dict)
    visits: dict[int, int] = field(default_factory=dict)
    value_sum: dict[int, float] = field(default_factory=dict)
    total_visits: int = 0

    def q_value(self, action: int, default: float = 0.0) -> float:
        n = self.visits.get(action, 0)
        return (self.value_sum[action] / n) if n > 0 else default


def _public_state_key(ts: Any, state: Any, mask: np.ndarray) -> tuple[Any, ...]:
    """Hashable public state signature for merging deterministic transitions into one info-set node."""
    ctx = state.ctx()
    return (
        int(state.turn),
        int(state.action_round),
        int(state.current_phase),
        int(state.defcon),
        int(state.victory_points),
        int(ctx.decision_player),
        int(ctx.decision_type),
        int(ctx.pending_ops_value),
        int(ctx.remaining_steps),
        mask.tobytes(),
    )


class InformationSetTreeSearch:
    """AlphaDefect-style closed-loop Information-Set Tree Search with Sequential Halving."""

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

        # Stats for diagnostics
        self.total_queries = 0
        self.searched_queries = 0
        self.changed_greedy = 0

    @torch.no_grad()
    def _eval_state(self, state: Any) -> tuple[np.ndarray, np.ndarray, float]:
        """Single forward pass with strictly public observation (`opp_true_hand=None`)."""
        player = state.ctx().decision_player
        obs_np = np.asarray(
            self.ts.extract_observation_features(state, player, int(self.cfg.obs_features)),
            dtype=np.float32,
        )[:BASE_OBS_SIZE]
        mask_np = np.asarray(
            self.ts.Engine.get_flat_action_mask(state, False, False),
            dtype=np.uint8,
        )[:BASE_ACTION_SIZE]
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        out = self.model(obs_t, action_mask=mask_t, opp_true_hand=None)
        probs = F.softmax(out["logits"].float(), dim=-1).squeeze(0).cpu().numpy()
        val = float(out["value"].float().item())
        return probs, mask_np, val

    def _select_child_action(self, node: _TreeNode, legal_actions: np.ndarray) -> int:
        """Gumbel-style / PUCT regularized child selection within an information-set node."""
        sqrt_n = math.sqrt(node.total_visits + 1.0)
        # Normalize known Q values to [0, 1] inside the node (AlphaDefect Appendix A.2)
        visited_qs = [node.q_value(int(a)) for a in legal_actions if node.visits.get(int(a), 0) > 0]
        if visited_qs:
            q_min, q_max = min(visited_qs), max(visited_qs)
            span = max(q_max - q_min, 1e-4)
            default_q = float(np.mean(visited_qs))
        else:
            q_min, span, default_q = -1.0, 2.0, 0.0

        best_a = int(legal_actions[0])
        best_score = -1e18
        for a_np in legal_actions:
            a = int(a_np)
            n_a = node.visits.get(a, 0)
            p_a = node.prior.get(a, 1e-4)
            q_raw = node.q_value(a, default=default_q)
            q_norm = (q_raw - q_min) / span if visited_qs else 0.5
            score = q_norm + self.cfg.c_puct * p_a * sqrt_n / (1.0 + n_a)
            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    def _simulate_from_root_action(
        self,
        world_state: Any,
        root_action: int,
        root_player: int,
        nodes: dict[tuple[Any, ...], _TreeNode],
    ) -> float:
        """Play `root_action` in `world_state`, descend info-set tree until leaf/terminal, backprop value."""
        st = world_state.clone()
        self.ts.Engine.step_flat(st, int(root_action), auto_advance=True)

        path: list[tuple[_TreeNode, int]] = []
        parent_key: tuple[Any, ...] = ("root", int(root_action))
        depth = 0
        leaf_value_for_root = 0.0

        while True:
            if self.ts.Engine.is_terminal(st):
                util = float(self.ts.Engine.get_terminal_utility(st))
                leaf_value_for_root = util if root_player == int(self.ts.Player.US) else -util
                break

            dec_player = st.ctx().decision_player
            if dec_player == self.ts.Player.NONE:
                if not self.ts.Engine.auto_advance_step(st):
                    break
                continue

            cur_p = int(dec_player)
            probs, mask, val_cur = self._eval_state(st)
            if depth >= self.cfg.max_depth:
                leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                break

            node_key = (parent_key, _public_state_key(self.ts, st, mask))
            node = nodes.get(node_key)
            if node is None:
                # Expand new information-set node and evaluate leaf with network value head
                legal = np.flatnonzero(mask > 0)
                node = _TreeNode(
                    player=cur_p,
                    prior={int(a): float(probs[int(a)]) for a in legal},
                )
                nodes[node_key] = node
                leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                break

            legal = np.flatnonzero(mask > 0)
            if legal.size == 0:
                leaf_value_for_root = val_cur if cur_p == root_player else -val_cur
                break
            act = int(legal[0]) if legal.size == 1 else self._select_child_action(node, legal)
            path.append((node, act))
            parent_key = (node_key, act)
            self.ts.Engine.step_flat(st, act, auto_advance=True)
            depth += 1

        # Backpropagate zero-sum value up the visited path
        for node, act in reversed(path):
            v_node = leaf_value_for_root if node.player == root_player else -leaf_value_for_root
            node.visits[act] = node.visits.get(act, 0) + 1
            node.value_sum[act] = node.value_sum.get(act, 0.0) + v_node
            node.total_visits += 1

        return leaf_value_for_root

    def select_action(self, state: Any) -> int:
        """Select action for `state` using blueprint policy + IS-MCTS when uncertain."""
        self.total_queries += 1
        was_training = self.model.training
        self.model.eval()

        probs, mask, _root_val = self._eval_state(state)
        legal = np.flatnonzero(mask > 0)
        if legal.size == 1:
            if was_training:
                self.model.train()
            return int(legal[0])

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
        root_player_enum = state.ctx().decision_player
        root_player = int(root_player_enum)
        nodes: dict[tuple[Any, ...], _TreeNode] = {}

        root_visits: dict[int, int] = {a: 0 for a in candidates}
        root_val_sum: dict[int, float] = {a: 0.0 for a in candidates}

        # Two-round Sequential Halving with Common Random Numbers (AlphaDefect Appendix A.2)
        remaining = list(candidates)
        budget_left = int(self.cfg.num_simulations)
        n_rounds = 2 if len(remaining) > 2 else 1

        for r_idx in range(n_rounds):
            if budget_left <= 0 or not remaining:
                break
            round_budget = budget_left if r_idx == n_rounds - 1 else (budget_left // 2)
            sims_per_cand = max(1, round_budget // len(remaining))

            # Sample `sims_per_cand` hidden worlds SHARED by all candidates in this round (CRN)
            worlds = [
                resample_hidden_state(
                    self.ts,
                    state,
                    perspective=root_player_enum,
                    rng=self.rng,
                    reshuffle_opp_hand=self.cfg.reshuffle_opp_hand,
                )
                for _ in range(sims_per_cand)
            ]

            for w in worlds:
                for cand in remaining:
                    v = self._simulate_from_root_action(w, cand, root_player, nodes)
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
        best_action = greedy_action
        best_score = -1e18
        for cand in candidates:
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
