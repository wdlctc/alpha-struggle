"""AlphaDefect-style Saved-State Practice Curriculum for Twilight Struggle.

Mirrors AlphaDefect (arXiv:2611.31076v2, Section 2.3 & Appendix B.1):
  - Captures real `GameState` snapshots reached during full self-play games at critical
    strategic moments (Mid-War Turn 4-7, Late-War Turn 8-10, and DEFCON-2 tense positions).
  - Samples starting states for practice environments weighted by AlphaDefect's uncertainty
    priority `[p * (1 - p)]^3`, where `p = 0.5 * (v + 1)` is the critic's estimated win
    probability, concentrating experience on tense undecided late-game positions rather than
    already-decided blowouts.
  - Reseeds `rng_state` (and optionally reshuffles unknown hands with draw deck) so each
    practice replay experiences fresh dice rolls and future card deals.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SavedPosition:
    state: Any               # ts.GameState clone
    value_est: float         # Critic value estimate in [-1, 1] at capture time
    turn: int
    defcon: int
    vp: int
    category: str            # "mid_war", "late_war", or "defcon2_crisis"
    belief_snap: Any = None  # Optional SideBeliefSnapshot of public card tracker
    history_snap: Any = None # Optional TurnHistoryEnvSnapshot of public within-turn history


def resample_hidden_state(
    ts: Any,
    state: Any,
    perspective: Any,
    rng: np.random.Generator,
    reshuffle_opp_hand: bool = True,
) -> Any:
    """Return a deep clone of `state` with fresh RNG seed and resampled opponent hidden hand.

    Strictly preserves ALL public information visible to `perspective`:
      - My hand (`HAND_US_*` or `HAND_USSR_*`)
      - Known opponent hand (`HAND_*_KNOWN`)
      - Discard, Removed, Ongoing, Peeked, Unavailable, Committed Headlines
      - Board influences, tracks, flags, decision context

    Only swaps cards within the unobserved pool `{opp_unknown_hand ∪ DRAW_DECK}` and
    reseeds `clone.rng_state` for fresh future draws and dice rolls.
    """
    clone = state.clone()
    # Reseed C++ xoshiro/PRNG state cleanly with non-zero 64-bit integer
    clone.rng_state = int(rng.integers(1, 2**63 - 1, dtype=np.int64))

    if not reshuffle_opp_hand or perspective == ts.Player.NONE:
        return clone

    opp_unknown_loc = (
        ts.CardLocation.HAND_USSR_UNKNOWN
        if perspective == ts.Player.US
        else ts.CardLocation.HAND_US_UNKNOWN
    )
    draw_loc = ts.CardLocation.DRAW_DECK

    opp_unk_cards: list[int] = []
    draw_cards: list[int] = []
    for cid in range(1, 111):
        loc = clone.get_card_location(cid)
        if loc == opp_unknown_loc:
            opp_unk_cards.append(cid)
        elif loc == draw_loc:
            draw_cards.append(cid)

    n_opp = len(opp_unk_cards)
    if n_opp > 0 and len(draw_cards) > 0:
        pool = np.array(opp_unk_cards + draw_cards, dtype=np.int32)
        rng.shuffle(pool)
        for cid in pool[:n_opp]:
            clone.set_card_location(int(cid), opp_unknown_loc)
        for cid in pool[n_opp:]:
            clone.set_card_location(int(cid), draw_loc)

    return clone


class SavedStatePracticePool:
    """Bounded category-stratified pool of saved Twilight Struggle positions for practice episodes."""

    CATEGORIES = ("mid_war", "late_war", "defcon2_crisis")

    def __init__(
        self,
        capacity_per_category: int = 256,
        min_ready_size: int = 32,
        uncertainty_power: float = 3.0,
        uniform_mix: float = 0.1,
        category_weights: tuple[float, float, float] = (0.35, 0.35, 0.30),
        seed: int = 42,
    ):
        self.capacity = int(capacity_per_category)
        self.min_ready_size = int(min_ready_size)
        self.uncertainty_power = float(uncertainty_power)
        self.uniform_mix = float(uniform_mix)
        w = np.asarray(category_weights, dtype=np.float64)
        self.category_weights = w / w.sum()
        self.rng = np.random.default_rng(seed)
        self.pools: dict[str, deque[SavedPosition]] = {
            c: deque(maxlen=self.capacity) for c in self.CATEGORIES
        }

    def total_size(self) -> int:
        return sum(len(q) for q in self.pools.values())

    def is_ready(self) -> bool:
        return self.total_size() >= self.min_ready_size

    def maybe_capture(
        self,
        state: Any,
        value_est: float,
        is_macro: bool,
        capture_prob: float = 0.15,
        belief_snap: Any = None,
        history_snap: Any = None,
    ) -> str | None:
        """Optionally snapshot `state` if it is a critical Mid/Late-War or DEFCON-2 macro position."""
        if not is_macro or self.rng.random() > capture_prob:
            return None
        return self._capture_checked(state, value_est, belief_snap=belief_snap, history_snap=history_snap)

    def maybe_capture_lazy(
        self,
        state_fn: Any,
        value_est: float,
        is_macro: bool,
        turn: int,
        vp: int,
        capture_prob: float = 0.15,
        belief_snap_fn: Any = None,
        history_snap_fn: Any = None,
    ) -> str | None:
        """Zero-copy fast path: checks probability, turn, and VP BEFORE invoking C++ `get_state()`."""
        if not is_macro or self.rng.random() > capture_prob:
            return None
        if abs(vp) >= 16 or turn < 2:
            return None
        snap = belief_snap_fn() if belief_snap_fn is not None else None
        h_snap = history_snap_fn() if history_snap_fn is not None else None
        return self._capture_checked(state_fn(), value_est, belief_snap=snap, history_snap=h_snap)

    def _capture_checked(
        self,
        state: Any,
        value_est: float,
        belief_snap: Any = None,
        history_snap: Any = None,
    ) -> str | None:
        turn = int(state.turn)
        defcon = int(state.defcon)
        vp = int(state.victory_points)
        if abs(vp) >= 16:
            # Skip nearly-finished blowouts
            return None

        cat: str | None = None
        if turn >= 8:
            cat = "late_war"
        elif defcon == 2 and turn >= 2 and abs(vp) <= 12:
            cat = "defcon2_crisis"
        elif 4 <= turn <= 7:
            cat = "mid_war"

        if cat is None:
            return None

        self.pools[cat].append(
            SavedPosition(
                state=state.clone(),
                value_est=float(np.clip(value_est, -1.0, 1.0)),
                turn=turn,
                defcon=defcon,
                vp=vp,
                category=cat,
                belief_snap=belief_snap,
                history_snap=history_snap,
            )
        )
        return cat

    def sample_with_state_trackers(
        self, ts: Any, reshuffle_opp_hand: bool = False
    ) -> tuple[Any, str, Any, Any] | None:
        """Sample a saved state along with optional public belief & within-turn history snapshots."""
        available = [i for i, c in enumerate(self.CATEGORIES) if len(self.pools[c]) > 0]
        if not available:
            return None

        cat_probs = self.category_weights[available]
        cat_probs = cat_probs / cat_probs.sum()
        cat_idx = int(self.rng.choice(available, p=cat_probs))
        cat = self.CATEGORIES[cat_idx]
        items = list(self.pools[cat])
        n = len(items)

        if n == 1 or self.rng.random() < self.uniform_mix:
            chosen = items[int(self.rng.integers(0, n))]
        else:
            vals = np.array([it.value_est for it in items], dtype=np.float64)
            p = np.clip(0.5 * (vals + 1.0), 0.05, 0.95)
            # AlphaDefect Appendix B.1: [p * (1 - p)]^3 uncertainty prioritization
            weights = np.power(p * (1.0 - p), self.uncertainty_power) + 1e-6
            probs = weights / weights.sum()
            chosen = items[int(self.rng.choice(n, p=probs))]

        dec_p = chosen.state.ctx().decision_player
        fresh = resample_hidden_state(
            ts,
            chosen.state,
            perspective=dec_p,
            rng=self.rng,
            reshuffle_opp_hand=reshuffle_opp_hand,
        )
        return fresh, cat, chosen.belief_snap, chosen.history_snap

    def sample_with_belief(self, ts: Any, reshuffle_opp_hand: bool = False) -> tuple[Any, str, Any] | None:
        """Sample a saved state (and its optional public belief snapshot) weighted by `[p*(1-p)]^3`."""
        res = self.sample_with_state_trackers(ts, reshuffle_opp_hand=reshuffle_opp_hand)
        if res is None:
            return None
        return res[0], res[1], res[2]

    def sample(self, ts: Any, reshuffle_opp_hand: bool = False) -> tuple[Any, str] | None:
        """Sample a saved state weighted by `[p*(1-p)]^3`, cloned and reseeded for fresh randomness."""
        res = self.sample_with_belief(ts, reshuffle_opp_hand=reshuffle_opp_hand)
        if res is None:
            return None
        return res[0], res[1]

    def summary(self) -> dict[str, int]:
        return {f"saved_{c}": len(self.pools[c]) for c in self.CATEGORIES}
