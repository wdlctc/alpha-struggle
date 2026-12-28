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

from .content_table import SCORING_CARD_TO_REGION

SCORING_CARD_IDS: frozenset[int] = frozenset(SCORING_CARD_TO_REGION.keys())
# Lethal DEFCON-2 suicide trap cards when held in hand by the acting side (1-indexed card IDs):
# opponent-side mandatory/indirect DEFCON traps plus Neutral #49 Missile Envy.
LETHAL_DEFCON2_FOR_US: frozenset[int] = frozenset({49, 50, 62, 91})
LETHAL_DEFCON2_FOR_USSR: frozenset[int] = frozenset({4, 5, 26, 49, 67, 85, 89})


@dataclass
class SavedPosition:
    state: Any               # ts.GameState clone
    value_est: float         # Critic value estimate in [-1, 1] at capture time
    turn: int
    defcon: int
    vp: int
    category: str            # "mid_war", "late_war", "defcon2_crisis", or "hand_crisis"
    belief_snap: Any = None  # Optional SideBeliefSnapshot of public card tracker


def _has_space4_reveal(ts: Any, state: Any, perspective: Any) -> bool:
    """Return True iff `perspective` solely holds Space Race Box 4 (Man in Earth Orbit)."""
    if perspective == ts.Player.US:
        return int(state.us_space_track) >= 4 and int(state.ussr_space_track) < 4
    if perspective == ts.Player.USSR:
        return int(state.ussr_space_track) >= 4 and int(state.us_space_track) < 4
    return False


def resample_hidden_state(
    ts: Any,
    state: Any,
    perspective: Any,
    rng: np.random.Generator,
    reshuffle_opp_hand: bool = True,
    obs_features: int = 0,
    card_probs: Any | None = None,
    temperature: float = 1.0,
) -> Any:
    """Return a deep clone of `state` with fresh RNG seed and leak-free resampled hidden state.

    Matches C++ `ts::rollout::determinize` (`rollout_batch.cpp:107-151`):
      - Clears forced-deal queues so resampled worlds draw from the determinized deck cleanly.
      - During `Phase.HEADLINE` with `headline_stage == 0`:
          * If opposing headline is NOT Space-4 revealed under `obs_features & HEADLINE_REVEAL`,
            clears `headline_us_card` / `headline_ussr_card` so the world re-asks the opponent to
            choose a headline from the resampled hand (zero leakage, zero phantom card).
          * If Space-4 revealed, keeps the revealed headline committed AND excludes it from the
            opponent unknown hand / draw deck shuffle pool so it remains in the opponent's hand.
      - Strictly preserves ALL public information visible to `perspective`:
          * My hand (`HAND_US_*` or `HAND_USSR_*`)
          * Known opponent hand (`HAND_*_KNOWN`) and Space-4 revealed headline
          * Discard, Removed, Ongoing, Peeked, Unavailable, Committed Headlines (stage >= 1)
          * Board influences, tracks, flags, decision context
      - Swaps cards strictly within `{opp_unknown_hand ∪ DRAW_DECK}` (excluding any Space-4
        revealed headline). When `card_probs` (`shape (110,)`) is provided, samples `n_opp`
        cards without replacement via temperature-scaled Gumbel-top-k (Plackett-Luce) weighted
        by `card_probs`.
    """
    clone = state.clone()
    # Reseed C++ xoshiro/PRNG state cleanly with non-zero 64-bit integer
    clone.rng_state = int(rng.integers(1, 2**63 - 1, dtype=np.int64))

    # Clear forced-deal queues if exposed on GameState (mirrors C++ forget_unseen)
    if hasattr(clone, "set_forced_deal"):
        clone.set_forced_deal(ts.Player.US, [])
        clone.set_forced_deal(ts.Player.USSR, [])

    if perspective == ts.Player.NONE:
        return clone

    # Zero-leakage Headline Phase Stage 0 handling (mirrors C++ forget_unseen + determinize)
    headline_reveal_bit = int(getattr(ts, "OBS_FEATURE_HEADLINE_REVEAL", 4))
    keep_revealed = bool(int(obs_features) & headline_reveal_bit)
    revealed_cid = 0
    if clone.current_phase == ts.Phase.HEADLINE and int(clone.headline_stage) == 0:
        if keep_revealed and _has_space4_reveal(ts, clone, perspective):
            opp_h = (
                int(clone.headline_ussr_card)
                if perspective == ts.Player.US
                else int(clone.headline_us_card)
            )
            if opp_h > 0:
                revealed_cid = opp_h
        else:
            if perspective == ts.Player.USSR and int(clone.headline_us_card) != 0:
                clone.headline_us_card = 0
            elif perspective == ts.Player.US and int(clone.headline_ussr_card) != 0:
                clone.headline_ussr_card = 0

    if not reshuffle_opp_hand:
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
        if loc == opp_unknown_loc and cid != revealed_cid:
            opp_unk_cards.append(cid)
        elif loc == draw_loc:
            draw_cards.append(cid)

    n_opp = len(opp_unk_cards)
    if n_opp > 0 and len(draw_cards) > 0:
        # Canonical sorted card-ID order ensures bit-exact invariance to real hidden card placement
        pool = np.array(sorted(opp_unk_cards + draw_cards), dtype=np.int32)
        if card_probs is not None:
            if hasattr(card_probs, "detach"):
                probs_arr = card_probs.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
            else:
                probs_arr = np.asarray(card_probs, dtype=np.float64).reshape(-1)
            if probs_arr.shape[0] != 110:
                raise ValueError(f"card_probs must have shape (110,), got {probs_arr.shape}")
            p_pool = np.nan_to_num(probs_arr[pool - 1], nan=0.5, posinf=1.0 - 1e-4, neginf=1e-4)
            p_pool = np.clip(p_pool, 1e-4, 1.0 - 1e-4)
            temp = max(float(temperature), 1e-4)
            log_w = np.log(p_pool) / temp
            # Gumbel-top-k: exact Plackett-Luce weighted sampling without replacement
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=pool.shape[0])
            gumbel = -np.log(-np.log(u))
            order = np.argsort(-(log_w + gumbel))
            selected_opp = pool[order[:n_opp]]
            selected_draw = pool[order[n_opp:]]
        else:
            rng.shuffle(pool)
            selected_opp = pool[:n_opp]
            selected_draw = pool[n_opp:]

        for cid in selected_opp:
            clone.set_card_location(int(cid), opp_unknown_loc)
        for cid in selected_draw:
            clone.set_card_location(int(cid), draw_loc)

    return clone


class SavedStatePracticePool:
    """Bounded category-stratified pool of saved Twilight Struggle positions for practice episodes."""

    CATEGORIES = ("mid_war", "late_war", "defcon2_crisis")
    CATEGORIES_V2 = ("mid_war", "late_war", "hand_crisis")

    def __init__(
        self,
        capacity_per_category: int = 256,
        min_ready_size: int = 32,
        uncertainty_power: float = 3.0,
        uniform_mix: float = 0.1,
        category_weights: tuple[float, float, float] | None = None,
        seed: int = 42,
        practice_v2: bool = False,
    ):
        self.capacity = int(capacity_per_category)
        self.min_ready_size = int(min_ready_size)
        self.uncertainty_power = float(uncertainty_power)
        self.uniform_mix = float(uniform_mix)
        self.practice_v2 = bool(practice_v2)
        self.categories = self.CATEGORIES_V2 if self.practice_v2 else self.CATEGORIES
        if category_weights is None:
            default_weights = (0.40, 0.35, 0.25) if self.practice_v2 else (0.35, 0.35, 0.30)
            w = np.asarray(default_weights, dtype=np.float64)
        else:
            w = np.asarray(category_weights, dtype=np.float64)
        self.category_weights = w / w.sum()
        self.rng = np.random.default_rng(seed)
        self.pools: dict[str, deque[SavedPosition]] = {
            c: deque(maxlen=self.capacity) for c in self.categories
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
    ) -> str | None:
        """Optionally snapshot `state` if it is a critical Mid/Late-War or crisis macro position."""
        if not is_macro or self.rng.random() > capture_prob:
            return None
        return self._capture_checked(state, value_est, belief_snap=belief_snap)

    def maybe_capture_lazy(
        self,
        state_fn: Any,
        value_est: float,
        is_macro: bool,
        turn: int,
        vp: int,
        capture_prob: float = 0.15,
        belief_snap_fn: Any = None,
    ) -> str | None:
        """Zero-copy fast path: checks probability, turn, and VP BEFORE invoking C++ `get_state()`."""
        if not is_macro or self.rng.random() > capture_prob:
            return None
        if abs(vp) >= 16 or turn < 2:
            return None
        snap = belief_snap_fn() if belief_snap_fn is not None else None
        return self._capture_checked(state_fn(), value_est, belief_snap=snap)

    @staticmethod
    def _is_hand_crisis(state: Any, turn: int, defcon: int, vp: int) -> bool:
        """Return True for proactive AR1-AR4 hand-management crises (>=2 scoring or DEFCON-2 trap)."""
        if turn < 2 or abs(vp) > 14 or int(state.action_round) > 4:
            return False
        dec_p = int(state.ctx().decision_player)
        if dec_p == 0:
            dec_p = int(state.phasing_player)
        if dec_p == 1:  # Player.US
            hand_locs = (2, 3)  # HAND_US_UNKNOWN, HAND_US_KNOWN
            lethal_cards = LETHAL_DEFCON2_FOR_US
        elif dec_p == -1:  # Player.USSR
            hand_locs = (4, 5)  # HAND_USSR_UNKNOWN, HAND_USSR_KNOWN
            lethal_cards = LETHAL_DEFCON2_FOR_USSR
        else:
            return False

        n_scoring = sum(1 for cid in SCORING_CARD_IDS if int(state.get_card_location(cid)) in hand_locs)
        if n_scoring >= 2:
            return True
        if defcon <= 2 and any(int(state.get_card_location(cid)) in hand_locs for cid in lethal_cards):
            return True
        return False

    def _capture_checked(self, state: Any, value_est: float, belief_snap: Any = None) -> str | None:
        turn = int(state.turn)
        defcon = int(state.defcon)
        vp = int(state.victory_points)
        if abs(vp) >= 16:
            # Skip nearly-finished blowouts
            return None

        cat: str | None = None
        if self.practice_v2:
            if self._is_hand_crisis(state, turn, defcon, vp):
                cat = "hand_crisis"
            elif turn >= 8:
                cat = "late_war"
            elif 4 <= turn <= 7:
                cat = "mid_war"
        else:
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
            )
        )
        return cat

    def sample_with_belief(
        self,
        ts: Any,
        reshuffle_opp_hand: bool = False,
        obs_features: int = 0,
    ) -> tuple[Any, str, Any] | None:
        """Sample a saved state (and its optional public belief snapshot) weighted by `[p*(1-p)]^3`."""
        available = [i for i, c in enumerate(self.categories) if len(self.pools[c]) > 0]
        if not available:
            return None

        cat_probs = self.category_weights[available]
        cat_probs = cat_probs / cat_probs.sum()
        cat_idx = int(self.rng.choice(available, p=cat_probs))
        cat = self.categories[cat_idx]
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
            obs_features=obs_features,
        )
        return fresh, cat, chosen.belief_snap

    def sample(
        self,
        ts: Any,
        reshuffle_opp_hand: bool = False,
        obs_features: int = 0,
    ) -> tuple[Any, str] | None:
        """Sample a saved state weighted by `[p*(1-p)]^3`, cloned and reseeded for fresh randomness."""
        res = self.sample_with_belief(
            ts,
            reshuffle_opp_hand=reshuffle_opp_hand,
            obs_features=obs_features,
        )
        if res is None:
            return None
        return res[0], res[1]

    def summary(self) -> dict[str, int]:
        return {f"saved_{c}": len(self.pools[c]) for c in self.categories}
