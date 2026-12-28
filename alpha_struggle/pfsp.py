"""Prioritized Fictitious Self-Play (PFSP) historical opponent pool for 2-player Twilight Struggle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class PoolEntry:
    entry_id: int
    update_step: int
    state_dict: dict[str, torch.Tensor]
    wins_against: float = 0.0
    games_against: float = 0.0
    wins_as_us: float = 0.0
    games_as_us: float = 0.0
    wins_as_ussr: float = 0.0
    games_as_ussr: float = 0.0
    # Unsynced per-rank deltas accumulated since the last `sync_ddp()` call
    d_wins_us: float = 0.0
    d_games_us: float = 0.0
    d_wins_ussr: float = 0.0
    d_games_ussr: float = 0.0
    _d_wins_other: float = 0.0
    _d_games_other: float = 0.0
    # Last DDP-synced baselines so global deltas apply identically across ranks without double-counting
    _synced_wins_against: float = 0.0
    _synced_games_against: float = 0.0
    _synced_wins_as_us: float = 0.0
    _synced_games_as_us: float = 0.0
    _synced_wins_as_ussr: float = 0.0
    _synced_games_as_ussr: float = 0.0

    @property
    def learner_win_rate(self) -> float:
        # Bayesian smoothed win rate (Beta(1, 1) prior -> 0.5 initially)
        return (self.wins_against + 1.0) / (self.games_against + 2.0)

    @property
    def learner_win_rate_us(self) -> float:
        # Bayesian smoothed US-seat win rate (learner plays US vs historical USSR)
        return (self.wins_as_us + 1.0) / (self.games_as_us + 2.0)

    @property
    def learner_win_rate_ussr(self) -> float:
        # Bayesian smoothed USSR-seat win rate (learner plays USSR vs historical US)
        return (self.wins_as_ussr + 1.0) / (self.games_as_ussr + 2.0)


class PFSPOpponentPool:
    """Maintains a bounded pool of past checkpoints and samples opponents via AlphaStar PFSP.

    Opponents against whom the current learner has a lower win rate receive higher sampling
    probability proportional to `(1 - p_win)^pfsp_power + eps`, preventing cyclic forgetting
    in asymmetric 2-player zero-sum self-play. When `seat_aware=True`, maintains separate
    US-seat (`seat=+1`) and USSR-seat (`seat=-1`) win rates so each tower prioritizes
    historical opponents that specifically exploit that seat.
    """

    EMA_DECAY = 0.98

    def __init__(
        self,
        max_size: int = 32,
        pfsp_power: float = 2.0,
        uniform_mix: float = 0.05,
        keep_initial_anchor: bool = False,
        seed: int = 42,
        seat_aware: bool = False,
    ):
        self.max_size = int(max_size)
        self.pfsp_power = float(pfsp_power)
        self.uniform_mix = float(uniform_mix)
        self.keep_initial_anchor = bool(keep_initial_anchor)
        self.seat_aware = bool(seat_aware)
        self.rng = np.random.default_rng(seed)
        self.entries: list[PoolEntry] = []
        self._next_id = 0

    def __len__(self) -> int:
        return len(self.entries)

    @staticmethod
    def _cpu_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    @classmethod
    def _apply_ema_batch(
        cls,
        prev_wins: float,
        prev_games: float,
        add_wins: float,
        add_games: float,
    ) -> tuple[float, float]:
        if add_games <= 0.0:
            return prev_wins, prev_games
        decay = cls.EMA_DECAY
        factor = decay ** add_games
        eff_n = (1.0 - factor) / (1.0 - decay)
        mean_win = add_wins / add_games
        return prev_wins * factor + mean_win * eff_n, prev_games * factor + eff_n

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

    def sample_for_seat(self, seat: int = 0) -> PoolEntry | None:
        """Sample an opponent conditioned on which seat (`+1` US, `-1` USSR) the learner plays."""
        if not self.seat_aware or seat == 0:
            return self.sample()
        if not self.entries:
            return None
        if len(self.entries) == 1:
            return self.entries[0]

        n = len(self.entries)
        if self.rng.random() < self.uniform_mix:
            idx = int(self.rng.integers(0, n))
            return self.entries[idx]

        if seat == 1:
            wrs = [e.learner_win_rate_us for e in self.entries]
        elif seat == -1:
            wrs = [e.learner_win_rate_ussr for e in self.entries]
        else:
            return self.sample()

        weights = np.array(
            [(1.0 - wr) ** self.pfsp_power + 1e-3 for wr in wrs],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        idx = int(self.rng.choice(n, p=probs))
        return self.entries[idx]

    def record_result(self, entry_id: int, learner_won: float, seat: int = 0) -> None:
        """Record outcome (`1.0` win, `0.5` draw, `0.0` loss) for learner against `entry_id`.

        When `seat` is `+1` (US) or `-1` (USSR), updates both overall and seat-specific EMA
        counters (`0.98` decay) and accumulates unsynced deltas for optional `sync_ddp()`.
        """
        w = float(learner_won)
        decay = self.EMA_DECAY
        for e in self.entries:
            if e.entry_id == entry_id:
                # Exponential decay so win rates track current learner strength
                e.wins_against = decay * e.wins_against + w
                e.games_against = decay * e.games_against + 1.0
                if seat == 1:
                    e.wins_as_us = decay * e.wins_as_us + w
                    e.games_as_us = decay * e.games_as_us + 1.0
                    e.d_wins_us += w
                    e.d_games_us += 1.0
                elif seat == -1:
                    e.wins_as_ussr = decay * e.wins_as_ussr + w
                    e.games_as_ussr = decay * e.games_as_ussr + 1.0
                    e.d_wins_ussr += w
                    e.d_games_ussr += 1.0
                else:
                    e._d_wins_other += w
                    e._d_games_other += 1.0
                return

    def sync_ddp(self, device: torch.device | str) -> None:
        """All-reduce pending per-entry win/game deltas across DDP ranks and update identically."""
        if not self.entries or not (dist.is_available() and dist.is_initialized()):
            return
        rows = [
            [
                e.d_wins_us,
                e.d_games_us,
                e.d_wins_ussr,
                e.d_games_ussr,
                e._d_wins_other,
                e._d_games_other,
            ]
            for e in self.entries
        ]
        buf = torch.tensor(rows, dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        synced_rows = buf.cpu().tolist()
        for e, (g_wu, g_gu, g_wr, g_gr, g_wo, g_go) in zip(self.entries, synced_rows):
            e.wins_as_us, e.games_as_us = self._apply_ema_batch(
                e._synced_wins_as_us, e._synced_games_as_us, g_wu, g_gu
            )
            e.wins_as_ussr, e.games_as_ussr = self._apply_ema_batch(
                e._synced_wins_as_ussr, e._synced_games_as_ussr, g_wr, g_gr
            )
            e.wins_against, e.games_against = self._apply_ema_batch(
                e._synced_wins_against,
                e._synced_games_against,
                g_wu + g_wr + g_wo,
                g_gu + g_gr + g_go,
            )
            e._synced_wins_as_us = e.wins_as_us
            e._synced_games_as_us = e.games_as_us
            e._synced_wins_as_ussr = e.wins_as_ussr
            e._synced_games_as_ussr = e.games_as_ussr
            e._synced_wins_against = e.wins_against
            e._synced_games_against = e.games_against
            e.d_wins_us = 0.0
            e.d_games_us = 0.0
            e.d_wins_ussr = 0.0
            e.d_games_ussr = 0.0
            e._d_wins_other = 0.0
            e._d_games_other = 0.0

    def summary(self) -> dict[str, Any]:
        if not self.entries:
            return {"pool_size": 0}
        wrs = [e.learner_win_rate for e in self.entries]
        out: dict[str, Any] = {
            "pool_size": len(self.entries),
            "min_wr": float(min(wrs)),
            "mean_wr": float(np.mean(wrs)),
            "max_wr": float(max(wrs)),
        }
        if self.seat_aware:
            wrs_us = [e.learner_win_rate_us for e in self.entries]
            wrs_ussr = [e.learner_win_rate_ussr for e in self.entries]
            out["min_wr_us"] = float(min(wrs_us))
            out["mean_wr_us"] = float(np.mean(wrs_us))
            out["min_wr_ussr"] = float(min(wrs_ussr))
            out["mean_wr_ussr"] = float(np.mean(wrs_ussr))
        return out
