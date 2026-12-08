"""Prioritized Fictitious Self-Play (PFSP) historical opponent pool for 2-player Twilight Struggle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class PoolEntry:
    entry_id: int
    update_step: int
    state_dict: dict[str, torch.Tensor]
    wins_against: float = 0.0
    games_against: float = 0.0

    @property
    def learner_win_rate(self) -> float:
        # Bayesian smoothed win rate (Beta(1, 1) prior -> 0.5 initially)
        return (self.wins_against + 1.0) / (self.games_against + 2.0)


class PFSPOpponentPool:
    """Maintains a bounded pool of past checkpoints and samples opponents via AlphaStar PFSP.

    Opponents against whom the current learner has a lower win rate receive higher sampling
    probability proportional to `(1 - p_win)^pfsp_power + eps`, preventing cyclic forgetting
    in asymmetric 2-player zero-sum self-play.
    """

    def __init__(
        self,
        max_size: int = 32,
        pfsp_power: float = 2.0,
        uniform_mix: float = 0.05,
        keep_initial_anchor: bool = False,
        seed: int = 42,
    ):
        self.max_size = int(max_size)
        self.pfsp_power = float(pfsp_power)
        self.uniform_mix = float(uniform_mix)
        self.keep_initial_anchor = bool(keep_initial_anchor)
        self.rng = np.random.default_rng(seed)
        self.entries: list[PoolEntry] = []
        self._next_id = 0

    def __len__(self) -> int:
        return len(self.entries)

    @staticmethod
    def _cpu_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    def add_checkpoint(self, state_dict: dict[str, torch.Tensor], update_step: int) -> int:
        """Add a CPU snapshot of policy weights to the pool, evicting the oldest entry when full."""
        eid = self._next_id
        self._next_id += 1
        entry = PoolEntry(
            entry_id=eid,
            update_step=int(update_step),
            state_dict=self._cpu_state_dict(state_dict),
        )
        self.entries.append(entry)
        if len(self.entries) > self.max_size:
            evict_idx = 1 if (self.keep_initial_anchor and len(self.entries) > 1) else 0
            del self.entries[evict_idx]
        return eid

    def sample(self) -> PoolEntry | None:
        if not self.entries:
            return None
        if len(self.entries) == 1:
            return self.entries[0]

        n = len(self.entries)
        if self.rng.random() < self.uniform_mix:
            idx = int(self.rng.integers(0, n))
            return self.entries[idx]

        weights = np.array(
            [(1.0 - e.learner_win_rate) ** self.pfsp_power + 1e-3 for e in self.entries],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        idx = int(self.rng.choice(n, p=probs))
        return self.entries[idx]

    def record_result(self, entry_id: int, learner_won: float) -> None:
        """Record outcome (`1.0` win, `0.5` draw, `0.0` loss) for learner against `entry_id`."""
        for e in self.entries:
            if e.entry_id == entry_id:
                # Exponential decay so win rates track current learner strength
                e.wins_against = 0.98 * e.wins_against + float(learner_won)
                e.games_against = 0.98 * e.games_against + 1.0
                return

    def summary(self) -> dict[str, Any]:
        if not self.entries:
            return {"pool_size": 0}
        wrs = [e.learner_win_rate for e in self.entries]
        return {
            "pool_size": len(self.entries),
            "min_wr": float(min(wrs)),
            "mean_wr": float(np.mean(wrs)),
            "max_wr": float(max(wrs)),
        }
