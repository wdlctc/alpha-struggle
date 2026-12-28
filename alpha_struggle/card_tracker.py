"""Exact public-information Bayesian card-counting & era/reshuffle belief tracker for Twilight Struggle.

Important engine rule (verified in `external/DeepStruggle/engine/src/state_machine.cpp`):
  - Whenever the draw deck empties and triggers `reshuffle_discard_into_draw`, the engine
    ALREADY calls `reveal_both_hands(state)` before reshuffling — promoting all pre-reshuffle
    hand cards into `SLOT_KNOWN_OPPONENT_HAND` (`KNOWN_OPPONENT_HAND = 1`).
  - Therefore, immediately after a reshuffle, every remaining card in `SLOT_DECK_OR_HIDDEN`
    is drawn uniformly from the freshly reshuffled discard pile (`unseen_turns = 0`,
    `fresh_reshuffle = 1`, uniform `p_opp = n_opp_unk / n_hidden`).
  - Conversely, across NON-reshuffle turn transitions — especially Turn 4 (Mid War added) and
    Turn 8 (Late War added), as well as Turns 2, 5, 6, 9, 10 — the engine does NOT reveal hands.
    Cards already in `DECK_OR_HIDDEN` from the prior turn have strictly higher Bayesian posterior
    probability of being held by the opponent than newly added era cards, and cards surviving
    multiple turns in `DECK_OR_HIDDEN` accumulate held-card suspicion.

Computes a strictly public `(B, 110, 4)` belief tensor per decision from each side's own
sequence of public `obs` vectors (ZERO cross-side or hidden leakage):
  Ch 0 — `p_opp_bayes` in [0, 1]: exact public Bayesian posterior P(card in opp hand)
  Ch 1 — `unseen_turns_norm` in [0, 1]: min(consecutive unseen turns, 5) / 5.0
  Ch 2 — `is_fresh_reshuffle` in {0, 1}: 1.0 iff hidden card was reshuffled from DISCARD in the latest reshuffle
  Ch 3 — `is_new_era_arrival` in {0, 1}: 1.0 iff hidden card entered the deck in the most recent era addition (Turn 4/8)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import (
    BASE_OBS_SIZE,
    CARD_FEAT_DIM,
    CARD_SLICE,
    GLOBAL_SLICE,
    SLOT_ACTIVE_CARD,
    SLOT_DECK_OR_HIDDEN,
    SLOT_DISCARD,
    SLOT_KNOWN_OPP_HAND,
    SLOT_MY_HAND,
    SLOT_NOT_IN_GAME,
    SLOT_ONGOING,
    SLOT_REMOVED,
)

NUM_CARDS = 110
CARD_BELIEF_DIM = 4
CHINA_CARD_IDX = 5    # Card ID 6 (0-indexed = 5); tracked separately from opp_hand_cnt in engine
SALT_CARD_IDX = 42    # Card ID 43 SALT Negotiations (0-indexed = 42); retrieves 1 card from discard
TEHRAN_CARD_IDX = 107 # Card ID 108 Our Man in Tehran (0-indexed = 107); asymmetric USSR-only reveal on reshuffle


def _renormalize_masked(p: np.ndarray, mask: np.ndarray, target: float) -> None:
    """In-place rescale `p[mask]` to sum to `target` with `[0, 1]` clipping and slack redistribution."""
    if not mask.any():
        return
    if target <= 1e-6:
        p[mask] = 0.0
        return
    n_m = int(mask.sum())
    cur_sum = float(p[mask].sum())
    if cur_sum > 1e-6:
        p[mask] = np.clip(p[mask] * (target / cur_sum), 0.0, 1.0)
    else:
        p[mask] = min(1.0, target / float(n_m))
    # Repair any residual mass lost to clipping at 1.0
    for _ in range(4):
        cur_sum = float(p[mask].sum())
        diff = target - cur_sum
        if diff <= 1e-4:
            break
        slack = np.maximum(0.0, 1.0 - p[mask])
        ss = float(slack.sum())
        if ss <= 1e-6:
            break
        p[mask] = np.clip(p[mask] + slack * (diff / ss), 0.0, 1.0)


@dataclass
class SideBeliefSnapshot:
    """Serializable per-env snapshot of BOTH sides' public belief states (for Saved-State Practice)."""

    initialized: np.ndarray        # (2,) bool
    prev_turn: np.ndarray          # (2,) int16
    prev_hidden: np.ndarray        # (2, 110) bool
    prev_discard: np.ndarray       # (2, 110) bool
    prev_not_in_game: np.ndarray   # (2, 110) bool
    prev_opp_unk: np.ndarray       # (2,) int16
    p_opp: np.ndarray              # (2, 110) float32
    fresh_reshuffle: np.ndarray    # (2, 110) bool
    new_era_arrival: np.ndarray    # (2, 110) bool
    unseen_turns: np.ndarray       # (2, 110) int16
    prev_removed: np.ndarray = field(
        default_factory=lambda: np.zeros((2, NUM_CARDS), dtype=bool)
    )


class PublicCardBeliefTracker:
    """Vectorized per-(env, side) public Bayesian card-counting & reshuffle belief tracker.

    Args:
        num_envs: Number of parallel environments tracked.
        tracker_version:
            - `1` (default, v7 backward compatibility): exact legacy behavior when `own_known=False`.
            - `>= 2` (v8): fixes BUG-7 (fresh_reshuffle turn clear), BUG-8 (HEADLINE_COMMITTED
              double-subtraction), BUG-9 (turn-boundary opponent-play deduction & symmetric upward/
              downward renormalization), BUG-14 (Tehran asymmetric reshuffle & lowered reshuffle
              threshold), and enforces `OWN_KNOWN` safety.
        own_known: If True, filters `SLOT_KNOWN_OPP_HAND` by `~SLOT_MY_HAND` (always active when
            `tracker_version >= 2`).
    """

    def __init__(self, num_envs: int, tracker_version: int = 1, own_known: bool = False):
        self.num_envs = int(num_envs)
        self.tracker_version = int(tracker_version)
        self.own_known = bool(own_known)
        n = self.num_envs
        self.initialized = np.zeros((n, 2), dtype=bool)
        self.prev_turn = np.zeros((n, 2), dtype=np.int16)
        self.prev_hidden = np.zeros((n, 2, NUM_CARDS), dtype=bool)
        self.prev_discard = np.zeros((n, 2, NUM_CARDS), dtype=bool)
        self.prev_removed = np.zeros((n, 2, NUM_CARDS), dtype=bool)
        self.prev_not_in_game = np.zeros((n, 2, NUM_CARDS), dtype=bool)
        self.prev_opp_unk = np.zeros((n, 2), dtype=np.int16)
        self.p_opp = np.zeros((n, 2, NUM_CARDS), dtype=np.float32)
        self.fresh_reshuffle = np.zeros((n, 2, NUM_CARDS), dtype=bool)
        self.new_era_arrival = np.zeros((n, 2, NUM_CARDS), dtype=bool)
        self.unseen_turns = np.zeros((n, 2, NUM_CARDS), dtype=np.int16)

    def reset_env(self, env_idx: int) -> None:
        i = int(env_idx)
        self.initialized[i, :] = False
        self.prev_turn[i, :] = 0
        self.prev_hidden[i, :, :] = False
        self.prev_discard[i, :, :] = False
        self.prev_removed[i, :, :] = False
        self.prev_not_in_game[i, :, :] = False
        self.prev_opp_unk[i, :] = 0
        self.p_opp[i, :, :] = 0.0
        self.fresh_reshuffle[i, :, :] = False
        self.new_era_arrival[i, :, :] = False
        self.unseen_turns[i, :, :] = 0

    def reset_all(self) -> None:
        self.initialized.fill(False)
        self.prev_turn.fill(0)
        self.prev_hidden.fill(False)
        self.prev_discard.fill(False)
        self.prev_removed.fill(False)
        self.prev_not_in_game.fill(False)
        self.prev_opp_unk.fill(0)
        self.p_opp.fill(0.0)
        self.fresh_reshuffle.fill(False)
        self.new_era_arrival.fill(False)
        self.unseen_turns.fill(0)

    def clone_env(self, env_idx: int) -> SideBeliefSnapshot:
        i = int(env_idx)
        return SideBeliefSnapshot(
            initialized=self.initialized[i].copy(),
            prev_turn=self.prev_turn[i].copy(),
            prev_hidden=self.prev_hidden[i].copy(),
            prev_discard=self.prev_discard[i].copy(),
            prev_not_in_game=self.prev_not_in_game[i].copy(),
            prev_opp_unk=self.prev_opp_unk[i].copy(),
            p_opp=self.p_opp[i].copy(),
            fresh_reshuffle=self.fresh_reshuffle[i].copy(),
            new_era_arrival=self.new_era_arrival[i].copy(),
            unseen_turns=self.unseen_turns[i].copy(),
            prev_removed=self.prev_removed[i].copy(),
        )

    def restore_env(self, env_idx: int, snap: SideBeliefSnapshot) -> None:
        i = int(env_idx)
        self.initialized[i] = snap.initialized
        self.prev_turn[i] = snap.prev_turn
        self.prev_hidden[i] = snap.prev_hidden
        self.prev_discard[i] = snap.prev_discard
        self.prev_not_in_game[i] = snap.prev_not_in_game
        self.prev_opp_unk[i] = snap.prev_opp_unk
        self.p_opp[i] = snap.p_opp
        self.fresh_reshuffle[i] = snap.fresh_reshuffle
        self.new_era_arrival[i] = snap.new_era_arrival
        self.unseen_turns[i] = snap.unseen_turns
        if hasattr(snap, "prev_removed") and snap.prev_removed is not None:
            self.prev_removed[i] = snap.prev_removed
        else:
            self.prev_removed[i].fill(False)

    def update_and_get(
        self,
        obs_batch: np.ndarray,
        env_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update public belief state for each row in `obs_batch` and return `(B, 110, 4)` float32."""
        B = obs_batch.shape[0]
        if B == 0:
            return np.zeros((0, NUM_CARDS, CARD_BELIEF_DIM), dtype=np.float32)

        if env_indices is None:
            env_idx_arr = np.arange(B, dtype=np.int64)
        else:
            env_idx_arr = np.asarray(env_indices, dtype=np.int64)

        base = obs_batch[:, :BASE_OBS_SIZE]
        cards = base[:, CARD_SLICE].reshape(B, NUM_CARDS, CARD_FEAT_DIM)
        glob = base[:, GLOBAL_SLICE]

        is_us = glob[:, 61] > 0.5
        turns = np.rint(glob[:, 6] * 10.0).astype(np.int16)
        opp_hand_total = np.rint(glob[:, 70] * 10.0).astype(np.int16)

        v2 = self.tracker_version >= 2
        filter_own_known = v2 or self.own_known

        hidden_all = cards[:, :, SLOT_DECK_OR_HIDDEN] > 0.5
        my_hand_all = cards[:, :, SLOT_MY_HAND] > 0.5
        known_opp_all = cards[:, :, SLOT_KNOWN_OPP_HAND] > 0.5
        if filter_own_known:
            # OWN_KNOWN safety: own publicly-revealed cards carry both MY_HAND and KNOWN_OPP_HAND
            known_opp_all = known_opp_all & (~my_hand_all)
        discard_all = cards[:, :, SLOT_DISCARD] > 0.5
        removed_all = cards[:, :, SLOT_REMOVED] > 0.5
        ongoing_all = cards[:, :, SLOT_ONGOING] > 0.5
        not_in_game_all = cards[:, :, SLOT_NOT_IN_GAME] > 0.5
        active_all = cards[:, :, SLOT_ACTIVE_CARD]

        if v2:
            # BUG-8: Exclude opponent's HEADLINE_COMMITTED card during Headline Stage 1 resolution.
            # In observation.cpp:226-241, HEADLINE_COMMITTED is NOT counted in opp_hand_cnt (glob[:,70]*10),
            # yet observation.cpp:329-345 writes KNOWN_OPPONENT_HAND=1 and ACTIVE_CARD=ACTIVE_NEXT (0.3)
            # (or ACTIVE_NOW=1.0 if pre-relocation). Preserve Space-4 HEADLINE_REVEAL at headline_stage==0
            # (still in HAND_* and counted in opp_hand_cnt) and suspended Missile Envy already handed into
            # HAND_opp_KNOWN (ACTIVE_SUSPENDED=0.6, counted in opp_hand_cnt).
            in_headline = np.rint(glob[:, 9] * 6.0).astype(np.int16) == 1
            hl_stage = np.rint(glob[:, 72 + 19] * 3.0).astype(np.int16)
            is_hl_committed_opp = (
                (in_headline & (hl_stage == 1))[:, None]
                & known_opp_all
                & (((active_all > 0.2) & (active_all < 0.45)) | (active_all > 0.85))
            )
            known_opp_in_hand = known_opp_all & (~is_hl_committed_opp)
        else:
            known_opp_in_hand = known_opp_all

        known_opp_non_china = (
            known_opp_in_hand.sum(axis=1).astype(np.int16)
            - known_opp_in_hand[:, CHINA_CARD_IDX].astype(np.int16)
        )
        n_opp_unk_all = np.maximum(0, opp_hand_total - known_opp_non_china)

        china_mask = np.zeros(NUM_CARDS, dtype=bool)
        china_mask[CHINA_CARD_IDX] = True

        # Vectorized fast path: skip Python scalar loop for the ~80-85% of micro/within-turn rows
        # where card zones, turn, and n_opp_unk are completely unchanged (100% bit-exact no-op).
        # Only engage fast path when env indices in this call are unique (always true in env/eval/ladder).
        sides_arr = np.where(is_us, 0, 1).astype(np.int64)
        unique_envs = (env_indices is None) or (B <= 1) or (np.unique(env_idx_arr).size == B)
        if unique_envs:
            init_cur = self.initialized[env_idx_arr, sides_arr]
            pt_cur = self.prev_turn[env_idx_arr, sides_arr]
            pu_cur = self.prev_opp_unk[env_idx_arr, sides_arr]
            ph_cur = self.prev_hidden[env_idx_arr, sides_arr]
            pd_cur = self.prev_discard[env_idx_arr, sides_arr]
            pr_cur = self.prev_removed[env_idx_arr, sides_arr]
            pn_cur = self.prev_not_in_game[env_idx_arr, sides_arr]
            unchanged = (
                init_cur
                & (turns == pt_cur)
                & (n_opp_unk_all == pu_cur)
                & np.all(hidden_all == ph_cur, axis=1)
                & np.all(discard_all == pd_cur, axis=1)
                & np.all(removed_all == pr_cur, axis=1)
                & np.all(not_in_game_all == pn_cur, axis=1)
            )
            dirty_indices = np.flatnonzero(~unchanged)
        else:
            dirty_indices = np.arange(B, dtype=np.int64)

        for k_np in dirty_indices:
            k = int(k_np)
            ei = int(env_idx_arr[k])
            s = int(sides_arr[k])

            cur_h = hidden_all[k]
            cur_my = my_hand_all[k]
            cur_kn = known_opp_in_hand[k]
            cur_d = discard_all[k]
            cur_rem = removed_all[k]
            cur_ong = ongoing_all[k]
            cur_nig = not_in_game_all[k]
            cur_act = active_all[k]
            turn = int(turns[k])
            n_unk = int(n_opp_unk_all[k])
            n_h = int(cur_h.sum())

            if not self.initialized[ei, s] or turn < int(self.prev_turn[ei, s]):
                self.initialized[ei, s] = True
                self.fresh_reshuffle[ei, s, :] = False
                self.new_era_arrival[ei, s, :] = False
                self.unseen_turns[ei, s, :] = 0
                p = np.zeros(NUM_CARDS, dtype=np.float32)
                if n_h > 0 and n_unk > 0:
                    p[cur_h] = min(1.0, float(n_unk) / float(n_h))
                self.p_opp[ei, s] = p
            else:
                prev_h = self.prev_hidden[ei, s]
                prev_d = self.prev_discard[ei, s]
                prev_rem = self.prev_removed[ei, s]
                prev_nig = self.prev_not_in_game[ei, s]
                prev_turn = int(self.prev_turn[ei, s])
                prev_unk = int(self.prev_opp_unk[ei, s])

                not_h = ~cur_h
                self.fresh_reshuffle[ei, s, not_h] = False
                self.new_era_arrival[ei, s, not_h] = False
                self.unseen_turns[ei, s, not_h] = 0
                p = self.p_opp[ei, s].copy()
                p[not_h] = 0.0

                # Detect public reshuffle (discard pile flushed back into draw deck).
                moved_from_discard = prev_d & (~cur_d) & (cur_h | cur_my)
                n_moved_d = int(moved_from_discard.sum())
                prev_d_cnt = int(prev_d.sum())
                cur_d_cnt = int(cur_d.sum())
                if v2:
                    # BUG-14: lower threshold so <3-card and Tehran peek-discard reshuffles are detected,
                    # while avoiding false triggers when #43 SALT Negotiations retrieves the sole discard card.
                    salt_just_played = (
                        (cur_act[SALT_CARD_IDX] > 0.1)
                        or (bool(cur_d[SALT_CARD_IDX]) and not bool(prev_d[SALT_CARD_IDX]))
                        or (bool(cur_rem[SALT_CARD_IDX]) and not bool(prev_rem[SALT_CARD_IDX]))
                    )
                    reshuffled = (n_moved_d >= 2) or (
                        n_moved_d >= 1 and cur_d_cnt == 0 and prev_d_cnt >= 1 and not salt_just_played
                    )
                else:
                    reshuffled = (n_moved_d >= 3) and (cur_d_cnt <= prev_d_cnt - 3)

                if reshuffled:
                    tehran_asymmetric = False
                    if v2 and (turn == prev_turn) and (not bool(is_us[k])):
                        # BUG-14: mid-turn #108 Our Man in Tehran reshuffle reveals ONLY USSR's hand
                        # (mid_war.cpp:657-661); US's hand was NOT revealed and US did not draw from discard.
                        tehran_triggered = (
                            (cur_act[TEHRAN_CARD_IDX] > 0.1)
                            or (bool(cur_d[TEHRAN_CARD_IDX]) and not bool(prev_d[TEHRAN_CARD_IDX]))
                            or (bool(cur_rem[TEHRAN_CARD_IDX]) and not bool(prev_rem[TEHRAN_CARD_IDX]))
                        )
                        if tehran_triggered:
                            tehran_asymmetric = True

                    if tehran_asymmetric:
                        moved_h = moved_from_discard & cur_h
                        self.fresh_reshuffle[ei, s, :] = False
                        self.fresh_reshuffle[ei, s, moved_h] = True
                        self.new_era_arrival[ei, s, :] = False
                        self.unseen_turns[ei, s, moved_h] = 0
                        p[moved_from_discard] = 0.0
                        if n_h == 0 or n_unk == 0:
                            p.fill(0.0)
                        else:
                            survived_h = prev_h & cur_h
                            if survived_h.any():
                                p[~survived_h] = 0.0
                                _renormalize_masked(p, survived_h, float(n_unk))
                            else:
                                p.fill(0.0)
                                p[cur_h] = min(1.0, float(n_unk) / float(n_h))
                    else:
                        # Standard symmetric reshuffle (deal_cards_to_hands or Ask Not calls reveal_both_hands;
                        # or Tehran from US perspective where USSR's hand was revealed so n_unk == 0).
                        self.fresh_reshuffle[ei, s, :] = False
                        self.fresh_reshuffle[ei, s, cur_h] = True
                        self.new_era_arrival[ei, s, :] = False
                        self.unseen_turns[ei, s, cur_h] = 0
                        p.fill(0.0)
                        if n_h > 0 and n_unk > 0:
                            p[cur_h] = min(1.0, float(n_unk) / float(n_h))
                else:
                    # Detect Turn 4 (Mid War) / Turn 8 (Late War) new era card arrivals
                    arrived_era = prev_nig & cur_h
                    if arrived_era.any():
                        self.new_era_arrival[ei, s, :] = False
                        self.new_era_arrival[ei, s, arrived_era] = True
                        self.unseen_turns[ei, s, arrived_era] = 0

                    if turn > prev_turn:
                        survived_h = prev_h & cur_h
                        self.unseen_turns[ei, s, survived_h] += 1
                        if v2:
                            # BUG-7: unconditionally clear stale fresh_reshuffle after turn boundary
                            self.fresh_reshuffle[ei, s, :] = False
                        if not arrived_era.any():
                            self.new_era_arrival[ei, s, :] = False

                    if n_h == 0 or n_unk == 0:
                        p.fill(0.0)
                    elif turn > prev_turn or n_unk > prev_unk:
                        # Non-reshuffle deal (e.g. Turn 2, Turn 4 Mid War, Turn 5, Turn 6, Turn 8 Late War, Turn 9, Turn 10):
                        # Cards already in prev_hidden carry held-card probability from the prior turn,
                        # whereas brand-new era cards (not in prev_hidden) have 0 held probability and
                        # only receive probability from newly dealt cards!
                        survived = prev_h & cur_h
                        new_in_h = cur_h & (~prev_h)
                        p[new_in_h] = 0.0

                        if v2:
                            # BUG-9: Deduct opponent unknown cards publicly played/discarded/revealed
                            # since our last observation (especially US AR6/AR7 from USSR perspective),
                            # and symmetrically renormalize p[survived] BOTH UP (when our own newly
                            # dealt cards eliminate prev_h candidates) AND DOWN to exact held_target!
                            played_unk = int((prev_h & (cur_d | cur_rem | cur_ong) & (~china_mask)).sum())
                            revealed_unk = int((prev_h & cur_kn & (~china_mask)).sum())
                            held_target = float(max(0, min(prev_unk - played_unk - revealed_unk, n_unk)))
                            if held_target <= 1e-6 or not survived.any():
                                p[survived] = 0.0
                            else:
                                _renormalize_masked(p, survived, held_target)
                        else:
                            held_target = float(min(prev_unk, n_unk))
                            s_sum = float(p[survived].sum()) if survived.any() else 0.0
                            if s_sum > held_target and s_sum > 1e-6:
                                p[survived] *= held_target / s_sum

                        # Now distribute newly dealt unknown cards over draw-deck mass (1 - p_held)
                        cur_mass = float(p[cur_h].sum())
                        delta_draw = float(n_unk) - cur_mass
                        if delta_draw > 1e-6:
                            deck_w = np.maximum(0.0, 1.0 - p[cur_h])
                            w_sum = float(deck_w.sum())
                            if w_sum > 1e-6:
                                p[cur_h] = np.clip(p[cur_h] + deck_w * (delta_draw / w_sum), 0.0, 1.0)
                        elif delta_draw < -1e-6 and cur_mass > 1e-6:
                            p[cur_h] = np.clip(p[cur_h] * (float(n_unk) / cur_mass), 0.0, 1.0)
                    else:
                        # Within-turn step: renormalize surviving hidden probabilities to sum to exact n_unk
                        if v2:
                            _renormalize_masked(p, cur_h, float(n_unk))
                        else:
                            cur_sum = float(p[cur_h].sum())
                            if cur_sum > 1e-6:
                                p[cur_h] = np.clip(p[cur_h] * (float(n_unk) / cur_sum), 0.0, 1.0)
                            else:
                                p[cur_h] = min(1.0, float(n_unk) / float(n_h))
                            # Repair any tiny residual from clipping at 1.0
                            cur_sum = float(p[cur_h].sum())
                            diff = float(n_unk) - cur_sum
                            if diff > 1e-3:
                                slack = np.maximum(0.0, 1.0 - p[cur_h])
                                ss = float(slack.sum())
                                if ss > 1e-6:
                                    p[cur_h] = np.clip(p[cur_h] + slack * (diff / ss), 0.0, 1.0)

                self.p_opp[ei, s] = p

            self.prev_turn[ei, s] = turn
            self.prev_hidden[ei, s] = cur_h
            self.prev_discard[ei, s] = cur_d
            self.prev_removed[ei, s] = cur_rem
            self.prev_not_in_game[ei, s] = cur_nig
            self.prev_opp_unk[ei, s] = n_unk

        # Vectorized output assembly for all B rows at once (exact 4 public belief channels)
        out = np.empty((B, NUM_CARDS, CARD_BELIEF_DIM), dtype=np.float32)
        p_out = self.p_opp[env_idx_arr, sides_arr].copy()
        p_out[known_opp_in_hand] = 1.0
        out[:, :, 0] = p_out
        out[:, :, 1] = np.minimum(self.unseen_turns[env_idx_arr, sides_arr].astype(np.float32), 5.0) * 0.2
        out[:, :, 2] = self.fresh_reshuffle[env_idx_arr, sides_arr].astype(np.float32)
        out[:, :, 3] = self.new_era_arrival[env_idx_arr, sides_arr].astype(np.float32)

        return out
