"""Strictly-public within-turn Headline & Action-Round Move History Tracker for AlphaStruggle v9.

Tracks up to `TURN_HISTORY_SLOTS = 18` structured public events strictly within the CURRENT turn:
  - Slot 0: Current turn's US Headline (strictly hidden from USSR until publicly revealed)
  - Slot 1: Current turn's USSR Headline (strictly hidden from US until publicly revealed)
  - Slots 2..17: Up to 16 sequential Action Round Macro moves within the current turn
                 (covers Early War 12 ARs, Mid/Late War 14 ARs, and North Sea Oil 15 ARs)

Key invariants:
  1. Zero cross-turn memory: ALL 18 slots are cleared to zero immediately on every turn change.
  2. Zero hidden-information leakage: maintains independent per-(env, side) public state derived
     strictly from public v2.3 observations (`obs[:, :3824]`). Secret opponent headlines at
     `headline_stage == 0` are never recorded for the opponent seat.
  3. Snapshot/restore parity: `clone_env(i)` / `restore_env(i, snap)` allow `SavedStatePracticePool`
     to preserve exact within-turn history across mid/late-game practice resets.
  4. Compact representation: `(B, 18, 11)` float32 output (all discrete IDs in `[0, 110]` are
     exact in float16 for compact `RolloutBatch` storage at ~396 bytes/decision).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .content_table import (
    NUM_CARDS,
    NUM_COUNTRIES,
    NUM_REGIONS,
    REGION_PRIMARY_SCORING_CARD_IDX,
    build_static_content_tables,
)
from .features import (
    BASE_OBS_SIZE,
    BOARD_FEAT_DIM,
    BOARD_SLICE,
    CARD_FEAT_DIM,
    CARD_SLICE,
    GLOBAL_SLICE,
    SLOT_ACTIVE_CARD,
    SLOT_DISCARD,
    SLOT_MY_HAND,
    SLOT_NOT_IN_GAME,
    SLOT_ONGOING,
    SLOT_REMOVED,
)

# 2 fixed Headline slots (0=US HL, 1=USSR HL) + 16 sequential AR slots (2..17)
TURN_HISTORY_HEADLINE_SLOTS = 2
TURN_HISTORY_AR_SLOTS = 16
TURN_HISTORY_SLOTS = TURN_HISTORY_HEADLINE_SLOTS + TURN_HISTORY_AR_SLOTS  # 18
TURN_HISTORY_DIM = 11

# Sentinel indices for unknown/absent discrete entities
HIST_UNKNOWN_CARD = NUM_CARDS          # 110
HIST_NONE_COUNTRY = NUM_COUNTRIES      # 84
HIST_NONE_REGION = NUM_REGIONS         # 6

# Play-mode enum (7 classes: 0..6)
HIST_MODE_UNKNOWN = 0
HIST_MODE_EVENT = 1
HIST_MODE_INFLUENCE = 2
HIST_MODE_COUP = 3
HIST_MODE_REALIGN = 4
HIST_MODE_SPACE = 5
HIST_MODE_SCORING = 6
HIST_NUM_MODES = 7

# Phase enum values matching engine/include/ts/types.hpp
_PHASE_SETUP = 0
_PHASE_HEADLINE = 1
_PHASE_ACTION_ROUND = 2
_PHASE_INTERRUPT = 3
_PHASE_DISCARD = 4

# Precomputed country->region and scoring-card->region maps
_STATIC_TABLES = build_static_content_tables()
_COUNTRY_REGION = np.asarray(_STATIC_TABLES.country_region, dtype=np.int16)
_CARD_IS_SCORING = np.asarray(_STATIC_TABLES.card_is_scoring, dtype=bool)
_SCORING_CARD_TO_REGION: dict[int, int] = {
    int(cid): int(r) for r, cid in enumerate(REGION_PRIMARY_SCORING_CARD_IDX)
}
# Southeast Asia Scoring (#37, 0-based index 36) maps to Asia (region 1)
_SCORING_CARD_TO_REGION.setdefault(36, 1)


@dataclass
class TurnHistoryEnvSnapshot:
    """Deep snapshot of both US and USSR public within-turn history states for one environment."""

    initialized: np.ndarray       # (2,) bool
    cur_turn: np.ndarray          # (2,) int16
    slots: np.ndarray             # (2, 18, 11) float32 (stored in US-centric actor/vp/swing; converted on read)
    ar_write_ptr: np.ndarray      # (2,) int16 (next AR slot in 0..15)
    cur_ar_slot: np.ndarray       # (2,) int16 (-1 if none active, else 2..17)
    cur_ar_key: np.ndarray        # (2, 2) int16 ((ar_num, actor_is_us))
    prev_phase: np.ndarray        # (2,) int16
    prev_ar: np.ndarray           # (2,) int16
    prev_hl_stage: np.ndarray     # (2,) int16
    prev_us_vp: np.ndarray        # (2,) float32
    prev_defcon: np.ndarray       # (2,) float32
    prev_us_space: np.ndarray     # (2,) float32
    prev_ussr_space: np.ndarray   # (2,) float32
    prev_us_mil: np.ndarray       # (2,) float32
    prev_ussr_mil: np.ndarray     # (2,) float32
    prev_us_inf: np.ndarray       # (2, 84) float32
    prev_ussr_inf: np.ndarray     # (2, 84) float32
    prev_pub_played: np.ndarray   # (2, 110) bool (discard | removed | ongoing)
    prev_my_hand: np.ndarray      # (2, 110) bool
    prev_not_in_game: np.ndarray  # (2, 110) bool
    prev_active: np.ndarray       # (2, 110) bool
    prev_op_mode: np.ndarray      # (2, 3) float32
    hl_pending_cards: np.ndarray  # (2, 2) int16 (recorded card_id for US HL [0] and USSR HL [1], -1=none)
    hl_start_set: np.ndarray      # (2, 2) bool
    hl_start_us_vp: np.ndarray    # (2, 2) float32
    hl_start_defcon: np.ndarray   # (2, 2) float32
    hl_start_us_inf: np.ndarray   # (2, 2, 84) float32
    hl_start_ussr_inf: np.ndarray # (2, 2, 84) float32
    ar_start_us_vp: np.ndarray    # (2,) float32
    ar_start_defcon: np.ndarray   # (2,) float32
    ar_start_us_inf: np.ndarray   # (2, 84) float32
    ar_start_ussr_inf: np.ndarray # (2, 84) float32


class TurnHistoryTracker:
    """Per-(env, side) strictly-public within-turn Headline & Action-Round history tracker.

    Internal slots are stored in canonical US-centric coordinates (`actor_is_us`, `us_vp`, `us_inf`)
    per `(env, side)` perspective (each seat tracks ONLY what it has publicly observed), and
    oriented to the querying seat's perspective (`actor_is_me`, self-centric `delta_vp` &
    `inf_net_swing`) upon output.
    """

    def __init__(self, num_envs: int):
        self.num_envs = int(num_envs)
        N = self.num_envs
        self.initialized = np.zeros((N, 2), dtype=bool)
        self.cur_turn = np.zeros((N, 2), dtype=np.int16)
        self.slots = np.zeros((N, 2, TURN_HISTORY_SLOTS, TURN_HISTORY_DIM), dtype=np.float32)
        self.ar_write_ptr = np.zeros((N, 2), dtype=np.int16)
        self.cur_ar_slot = np.full((N, 2), -1, dtype=np.int16)
        self.cur_ar_key = np.full((N, 2, 2), -1, dtype=np.int16)

        self.prev_phase = np.zeros((N, 2), dtype=np.int16)
        self.prev_ar = np.zeros((N, 2), dtype=np.int16)
        self.prev_hl_stage = np.zeros((N, 2), dtype=np.int16)
        self.prev_us_vp = np.zeros((N, 2), dtype=np.float32)
        self.prev_defcon = np.full((N, 2), 5.0, dtype=np.float32)
        self.prev_us_space = np.zeros((N, 2), dtype=np.float32)
        self.prev_ussr_space = np.zeros((N, 2), dtype=np.float32)
        self.prev_us_mil = np.zeros((N, 2), dtype=np.float32)
        self.prev_ussr_mil = np.zeros((N, 2), dtype=np.float32)
        self.prev_us_inf = np.zeros((N, 2, NUM_COUNTRIES), dtype=np.float32)
        self.prev_ussr_inf = np.zeros((N, 2, NUM_COUNTRIES), dtype=np.float32)
        self.prev_pub_played = np.zeros((N, 2, NUM_CARDS), dtype=bool)
        self.prev_my_hand = np.zeros((N, 2, NUM_CARDS), dtype=bool)
        self.prev_not_in_game = np.zeros((N, 2, NUM_CARDS), dtype=bool)
        self.prev_active = np.zeros((N, 2, NUM_CARDS), dtype=bool)
        self.prev_op_mode = np.zeros((N, 2, 3), dtype=np.float32)
        self.hl_pending_cards = np.full((N, 2, 2), -1, dtype=np.int16)
        self.hl_start_set = np.zeros((N, 2, 2), dtype=bool)
        self.hl_start_us_vp = np.zeros((N, 2, 2), dtype=np.float32)
        self.hl_start_defcon = np.full((N, 2, 2), 5.0, dtype=np.float32)
        self.hl_start_us_inf = np.zeros((N, 2, 2, NUM_COUNTRIES), dtype=np.float32)
        self.hl_start_ussr_inf = np.zeros((N, 2, 2, NUM_COUNTRIES), dtype=np.float32)

        self.ar_start_us_vp = np.zeros((N, 2), dtype=np.float32)
        self.ar_start_defcon = np.full((N, 2), 5.0, dtype=np.float32)
        self.ar_start_us_inf = np.zeros((N, 2, NUM_COUNTRIES), dtype=np.float32)
        self.ar_start_ussr_inf = np.zeros((N, 2, NUM_COUNTRIES), dtype=np.float32)

    def _clear_turn_slots(self, ei: int, s: int) -> None:
        """Clear all 18 within-turn slots (strictly zero cross-turn memory)."""
        self.slots[ei, s].fill(0.0)
        # Initialize discrete sentinel IDs on empty slots for safe embedding lookups
        self.slots[ei, s, :, 4] = float(HIST_UNKNOWN_CARD)
        self.slots[ei, s, :, 5] = float(HIST_MODE_UNKNOWN)
        self.slots[ei, s, :, 6] = float(HIST_NONE_COUNTRY)
        self.slots[ei, s, :, 7] = float(HIST_NONE_REGION)
        self.ar_write_ptr[ei, s] = 0
        self.cur_ar_slot[ei, s] = -1
        self.cur_ar_key[ei, s, :] = -1
        self.hl_pending_cards[ei, s, :] = -1
        self.hl_start_set[ei, s, :] = False

    def reset_env(self, env_idx: int) -> None:
        ei = int(env_idx)
        self.initialized[ei, :] = False
        self.cur_turn[ei, :] = 0
        for s in (0, 1):
            self._clear_turn_slots(ei, s)
        self.prev_phase[ei, :] = 0
        self.prev_ar[ei, :] = 0
        self.prev_hl_stage[ei, :] = 0
        self.prev_us_vp[ei, :] = 0.0
        self.prev_defcon[ei, :] = 5.0
        self.prev_us_space[ei, :] = 0.0
        self.prev_ussr_space[ei, :] = 0.0
        self.prev_us_mil[ei, :] = 0.0
        self.prev_ussr_mil[ei, :] = 0.0
        self.prev_us_inf[ei, :, :] = 0.0
        self.prev_ussr_inf[ei, :, :] = 0.0
        self.prev_pub_played[ei, :, :] = False
        self.prev_my_hand[ei, :, :] = False
        self.prev_not_in_game[ei, :, :] = False
        self.prev_active[ei, :, :] = False
        self.prev_op_mode[ei, :, :] = 0.0
        self.hl_start_set[ei, :, :] = False
        self.hl_start_us_vp[ei, :, :] = 0.0
        self.hl_start_defcon[ei, :, :] = 5.0
        self.hl_start_us_inf[ei, :, :, :] = 0.0
        self.hl_start_ussr_inf[ei, :, :, :] = 0.0
        self.ar_start_us_vp[ei, :] = 0.0
        self.ar_start_defcon[ei, :] = 5.0
        self.ar_start_us_inf[ei, :, :] = 0.0
        self.ar_start_ussr_inf[ei, :, :] = 0.0

    def clone_env(self, env_idx: int) -> TurnHistoryEnvSnapshot:
        ei = int(env_idx)
        return TurnHistoryEnvSnapshot(
            initialized=self.initialized[ei].copy(),
            cur_turn=self.cur_turn[ei].copy(),
            slots=self.slots[ei].copy(),
            ar_write_ptr=self.ar_write_ptr[ei].copy(),
            cur_ar_slot=self.cur_ar_slot[ei].copy(),
            cur_ar_key=self.cur_ar_key[ei].copy(),
            prev_phase=self.prev_phase[ei].copy(),
            prev_ar=self.prev_ar[ei].copy(),
            prev_hl_stage=self.prev_hl_stage[ei].copy(),
            prev_us_vp=self.prev_us_vp[ei].copy(),
            prev_defcon=self.prev_defcon[ei].copy(),
            prev_us_space=self.prev_us_space[ei].copy(),
            prev_ussr_space=self.prev_ussr_space[ei].copy(),
            prev_us_mil=self.prev_us_mil[ei].copy(),
            prev_ussr_mil=self.prev_ussr_mil[ei].copy(),
            prev_us_inf=self.prev_us_inf[ei].copy(),
            prev_ussr_inf=self.prev_ussr_inf[ei].copy(),
            prev_pub_played=self.prev_pub_played[ei].copy(),
            prev_my_hand=self.prev_my_hand[ei].copy(),
            prev_not_in_game=self.prev_not_in_game[ei].copy(),
            prev_active=self.prev_active[ei].copy(),
            prev_op_mode=self.prev_op_mode[ei].copy(),
            hl_pending_cards=self.hl_pending_cards[ei].copy(),
            hl_start_set=self.hl_start_set[ei].copy(),
            hl_start_us_vp=self.hl_start_us_vp[ei].copy(),
            hl_start_defcon=self.hl_start_defcon[ei].copy(),
            hl_start_us_inf=self.hl_start_us_inf[ei].copy(),
            hl_start_ussr_inf=self.hl_start_ussr_inf[ei].copy(),
            ar_start_us_vp=self.ar_start_us_vp[ei].copy(),
            ar_start_defcon=self.ar_start_defcon[ei].copy(),
            ar_start_us_inf=self.ar_start_us_inf[ei].copy(),
            ar_start_ussr_inf=self.ar_start_ussr_inf[ei].copy(),
        )

    def restore_env(self, env_idx: int, snap: TurnHistoryEnvSnapshot) -> None:
        ei = int(env_idx)
        self.initialized[ei] = snap.initialized
        self.cur_turn[ei] = snap.cur_turn
        self.slots[ei] = snap.slots
        self.ar_write_ptr[ei] = snap.ar_write_ptr
        self.cur_ar_slot[ei] = snap.cur_ar_slot
        self.cur_ar_key[ei] = snap.cur_ar_key
        self.prev_phase[ei] = snap.prev_phase
        self.prev_ar[ei] = snap.prev_ar
        self.prev_hl_stage[ei] = snap.prev_hl_stage
        self.prev_us_vp[ei] = snap.prev_us_vp
        self.prev_defcon[ei] = snap.prev_defcon
        self.prev_us_space[ei] = snap.prev_us_space
        self.prev_ussr_space[ei] = snap.prev_ussr_space
        self.prev_us_mil[ei] = snap.prev_us_mil
        self.prev_ussr_mil[ei] = snap.prev_ussr_mil
        self.prev_us_inf[ei] = snap.prev_us_inf
        self.prev_ussr_inf[ei] = snap.prev_ussr_inf
        self.prev_pub_played[ei] = snap.prev_pub_played
        self.prev_my_hand[ei] = snap.prev_my_hand
        self.prev_not_in_game[ei] = snap.prev_not_in_game
        self.prev_active[ei] = snap.prev_active
        self.prev_op_mode[ei] = snap.prev_op_mode
        self.hl_pending_cards[ei] = snap.hl_pending_cards
        self.hl_start_set[ei] = snap.hl_start_set
        self.hl_start_us_vp[ei] = snap.hl_start_us_vp
        self.hl_start_defcon[ei] = snap.hl_start_defcon
        self.hl_start_us_inf[ei] = snap.hl_start_us_inf
        self.hl_start_ussr_inf[ei] = snap.hl_start_ussr_inf
        self.ar_start_us_vp[ei] = snap.ar_start_us_vp
        self.ar_start_defcon[ei] = snap.ar_start_defcon
        self.ar_start_us_inf[ei] = snap.ar_start_us_inf
        self.ar_start_ussr_inf[ei] = snap.ar_start_ussr_inf

    @staticmethod
    def _write_headline_slot(
        slots_row: np.ndarray,
        actor_is_us: bool,
        card_id: int,
        dvp_us: float,
        ddef: float,
        d_us_inf: np.ndarray,
        d_ussr_inf: np.ndarray,
    ) -> None:
        idx = 0 if actor_is_us else 1
        mode = HIST_MODE_SCORING if (0 <= card_id < NUM_CARDS and _CARD_IS_SCORING[card_id]) else HIST_MODE_EVENT
        abs_delta = np.abs(d_us_inf) + np.abs(d_ussr_inf)
        if abs_delta.max() > 0.25:
            p_country = int(np.argmax(abs_delta))
            p_region = int(_COUNTRY_REGION[p_country])
        else:
            p_country = HIST_NONE_COUNTRY
            p_region = _SCORING_CARD_TO_REGION.get(card_id, HIST_NONE_REGION)

        net_swing_us = float(np.sum(d_us_inf - d_ussr_inf))
        slots_row[idx, 0] = 1.0
        slots_row[idx, 1] = 1.0 if actor_is_us else 0.0
        slots_row[idx, 2] = 1.0  # is_headline
        slots_row[idx, 3] = 0.0  # ar_num
        slots_row[idx, 4] = float(card_id if 0 <= card_id < NUM_CARDS else HIST_UNKNOWN_CARD)
        slots_row[idx, 5] = float(mode)
        slots_row[idx, 6] = float(p_country)
        slots_row[idx, 7] = float(p_region)
        slots_row[idx, 8] = float(np.clip(dvp_us / 10.0, -2.0, 2.0))
        slots_row[idx, 9] = float(np.clip(ddef / 5.0, -1.0, 1.0))
        slots_row[idx, 10] = float(np.clip(net_swing_us / 10.0, -2.0, 2.0))

    @staticmethod
    def _infer_play_mode(
        card_id: int,
        op_mode_oh: np.ndarray | None,
        space_delta: float,
        mil_delta: float,
        ddef: float,
        abs_inf_sum: float,
    ) -> int:
        if 0 <= card_id < NUM_CARDS and _CARD_IS_SCORING[card_id]:
            return HIST_MODE_SCORING
        if space_delta > 0.5:
            return HIST_MODE_SPACE
        if op_mode_oh is not None:
            if op_mode_oh[0] > 0.5:
                return HIST_MODE_INFLUENCE
            if op_mode_oh[1] > 0.5:
                return HIST_MODE_COUP
            if op_mode_oh[2] > 0.5:
                return HIST_MODE_REALIGN
        if mil_delta > 0.5 or ddef < -0.5:
            return HIST_MODE_COUP
        if abs_inf_sum > 0.5:
            return HIST_MODE_INFLUENCE
        if 0 <= card_id < NUM_CARDS:
            return HIST_MODE_EVENT
        return HIST_MODE_UNKNOWN

    def _append_ar_slot(
        self,
        ei: int,
        s: int,
        actor_is_us: bool,
        ar_num: int,
        card_id: int,
        mode: int,
        dvp_us: float,
        ddef: float,
        d_us_inf: np.ndarray,
        d_ussr_inf: np.ndarray,
    ) -> int:
        ptr = int(self.ar_write_ptr[ei, s])
        if ptr >= TURN_HISTORY_AR_SLOTS:
            # Extremely rare safeguard (>16 ARs in one turn): overwrite final slot
            slot_idx = TURN_HISTORY_SLOTS - 1
        else:
            slot_idx = TURN_HISTORY_HEADLINE_SLOTS + ptr
            self.ar_write_ptr[ei, s] = ptr + 1

        abs_delta = np.abs(d_us_inf) + np.abs(d_ussr_inf)
        if abs_delta.max() > 0.25:
            p_country = int(np.argmax(abs_delta))
            p_region = int(_COUNTRY_REGION[p_country])
        else:
            p_country = HIST_NONE_COUNTRY
            p_region = _SCORING_CARD_TO_REGION.get(card_id, HIST_NONE_REGION)

        net_swing_us = float(np.sum(d_us_inf - d_ussr_inf))
        row = self.slots[ei, s, slot_idx]
        row[0] = 1.0
        row[1] = 1.0 if actor_is_us else 0.0
        row[2] = 0.0  # is_headline
        row[3] = float(max(0, min(8, ar_num)))
        row[4] = float(card_id if 0 <= card_id < NUM_CARDS else HIST_UNKNOWN_CARD)
        row[5] = float(mode)
        row[6] = float(p_country)
        row[7] = float(p_region)
        row[8] = float(np.clip(dvp_us / 10.0, -2.0, 2.0))
        row[9] = float(np.clip(ddef / 5.0, -1.0, 1.0))
        row[10] = float(np.clip(net_swing_us / 10.0, -2.0, 2.0))
        return slot_idx

    def _update_existing_ar_slot(
        self,
        ei: int,
        s: int,
        slot_idx: int,
        card_id: int,
        mode: int,
        dvp_us: float,
        ddef: float,
        d_us_inf: np.ndarray,
        d_ussr_inf: np.ndarray,
    ) -> None:
        row = self.slots[ei, s, slot_idx]
        if 0 <= card_id < NUM_CARDS and int(row[4]) == HIST_UNKNOWN_CARD:
            row[4] = float(card_id)
        if mode != HIST_MODE_UNKNOWN and (int(row[5]) in (HIST_MODE_UNKNOWN, HIST_MODE_EVENT) or mode == HIST_MODE_SCORING):
            row[5] = float(mode)
        abs_delta = np.abs(d_us_inf) + np.abs(d_ussr_inf)
        if abs_delta.max() > 0.25:
            p_country = int(np.argmax(abs_delta))
            row[6] = float(p_country)
            row[7] = float(_COUNTRY_REGION[p_country])
        elif int(row[7]) == HIST_NONE_REGION and 0 <= card_id < NUM_CARDS:
            row[7] = float(_SCORING_CARD_TO_REGION.get(card_id, HIST_NONE_REGION))
        net_swing_us = float(np.sum(d_us_inf - d_ussr_inf))
        row[8] = float(np.clip(dvp_us / 10.0, -2.0, 2.0))
        row[9] = float(np.clip(ddef / 5.0, -1.0, 1.0))
        row[10] = float(np.clip(net_swing_us / 10.0, -2.0, 2.0))

    def update_and_get(
        self,
        obs_batch: np.ndarray,
        env_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update within-turn public history from `obs_batch` and return `(B, 18, 11)` float32."""
        B = obs_batch.shape[0]
        if B == 0:
            return np.zeros((0, TURN_HISTORY_SLOTS, TURN_HISTORY_DIM), dtype=np.float32)

        env_idx_arr = (
            np.arange(B, dtype=np.int64)
            if env_indices is None
            else np.asarray(env_indices, dtype=np.int64)
        )

        base = obs_batch[:, :BASE_OBS_SIZE]
        board = base[:, BOARD_SLICE].reshape(B, NUM_COUNTRIES, BOARD_FEAT_DIM)
        cards = base[:, CARD_SLICE].reshape(B, NUM_CARDS, CARD_FEAT_DIM)
        glob = base[:, GLOBAL_SLICE]

        is_us = glob[:, 61] > 0.5
        sides_arr = np.where(is_us, 0, 1).astype(np.int64)

        turns = np.rint(glob[:, 6] * 10.0).astype(np.int16)
        ars = np.rint(glob[:, 7] * 8.0).astype(np.int16)
        phases = np.rint(glob[:, 9] * 6.0).astype(np.int16)
        hl_stages = np.rint(glob[:, 91] * 3.0).astype(np.int16)
        hl_first_mine = glob[:, 92] > 0.5
        hl_second_mine = glob[:, 93] > 0.5
        phasing_is_me = glob[:, 8] > 0.0
        phasing_is_us = is_us == phasing_is_me

        my_vp = glob[:, 0] * 20.0
        us_vp = np.where(is_us, my_vp, -my_vp).astype(np.float32)
        defcon = (glob[:, 1] * 5.0).astype(np.float32)
        my_mil = glob[:, 2] * 5.0
        opp_mil = glob[:, 3] * 5.0
        us_mil = np.where(is_us, my_mil, opp_mil).astype(np.float32)
        ussr_mil = np.where(is_us, opp_mil, my_mil).astype(np.float32)
        my_space = glob[:, 4] * 8.0
        opp_space = glob[:, 5] * 8.0
        us_space = np.where(is_us, my_space, opp_space).astype(np.float32)
        ussr_space = np.where(is_us, opp_space, my_space).astype(np.float32)

        my_inf = board[:, :, 0] * 10.0
        opp_inf = board[:, :, 1] * 10.0
        us_inf = np.where(is_us[:, None], my_inf, opp_inf).astype(np.float32)
        ussr_inf = np.where(is_us[:, None], opp_inf, my_inf).astype(np.float32)

        pub_played_all = (
            (cards[:, :, SLOT_DISCARD] > 0.5)
            | (cards[:, :, SLOT_REMOVED] > 0.5)
            | (cards[:, :, SLOT_ONGOING] > 0.5)
        )
        my_hand_all = cards[:, :, SLOT_MY_HAND] > 0.5
        not_in_game_all = cards[:, :, SLOT_NOT_IN_GAME] > 0.5
        active_all = cards[:, :, SLOT_ACTIVE_CARD] > 0.5
        op_mode_all = glob[:, 80:83]

        for k in range(B):
            ei = int(env_idx_arr[k])
            s = int(sides_arr[k])
            me_is_us = s == 0

            t = int(turns[k])
            ar = int(ars[k])
            ph = int(phases[k])
            hls = int(hl_stages[k])
            p_is_us = bool(phasing_is_us[k])

            cur_vp = float(us_vp[k])
            cur_def = float(defcon[k])
            cur_us_sp = float(us_space[k])
            cur_su_sp = float(ussr_space[k])
            cur_us_mil = float(us_mil[k])
            cur_su_mil = float(ussr_mil[k])
            cur_us_i = us_inf[k]
            cur_su_i = ussr_inf[k]
            cur_pub = pub_played_all[k]
            cur_hand = my_hand_all[k]
            cur_nig = not_in_game_all[k]
            cur_act = np.flatnonzero(active_all[k])

            # Reset on first sight or ANY turn change (strictly NO cross-turn memory!)
            if (not self.initialized[ei, s]) or (t != int(self.cur_turn[ei, s])):
                self.initialized[ei, s] = True
                self.cur_turn[ei, s] = t
                self._clear_turn_slots(ei, s)
                self.prev_phase[ei, s] = ph
                self.prev_ar[ei, s] = ar
                self.prev_hl_stage[ei, s] = hls
                self.prev_us_vp[ei, s] = cur_vp
                self.prev_defcon[ei, s] = cur_def
                self.prev_us_space[ei, s] = cur_us_sp
                self.prev_ussr_space[ei, s] = cur_su_sp
                self.prev_us_mil[ei, s] = cur_us_mil
                self.prev_ussr_mil[ei, s] = cur_su_mil
                self.prev_us_inf[ei, s] = cur_us_i
                self.prev_ussr_inf[ei, s] = cur_su_i
                self.prev_pub_played[ei, s] = cur_pub
                self.prev_my_hand[ei, s] = cur_hand
                self.prev_not_in_game[ei, s] = cur_nig
                self.prev_active[ei, s] = active_all[k]
                self.prev_op_mode[ei, s] = op_mode_all[k]
                # Even on first step of a resumed/new turn, record publicly revealed headlines if stage >= 1
                if ph == _PHASE_HEADLINE and hls >= 1 and cur_act.size == 1:
                    owner_is_us = (
                        (me_is_us if bool(hl_first_mine[k]) else not me_is_us)
                        if hls == 1
                        else (me_is_us if bool(hl_second_mine[k]) else not me_is_us)
                    )
                    cid = int(cur_act[0])
                    h_idx = 0 if owner_is_us else 1
                    self.hl_pending_cards[ei, s, h_idx] = cid
                    self.hl_start_set[ei, s, h_idx] = True
                    self.hl_start_us_vp[ei, s, h_idx] = cur_vp
                    self.hl_start_defcon[ei, s, h_idx] = cur_def
                    self.hl_start_us_inf[ei, s, h_idx] = cur_us_i
                    self.hl_start_ussr_inf[ei, s, h_idx] = cur_su_i
                    self._write_headline_slot(
                        self.slots[ei, s],
                        owner_is_us,
                        cid,
                        0.0,
                        0.0,
                        np.zeros(NUM_COUNTRIES, dtype=np.float32),
                        np.zeros(NUM_COUNTRIES, dtype=np.float32),
                    )
                continue

            # Exact idempotency guard: if the public observation did not change at all since last call
            # (e.g. rollout bootstrap followed by next collect() step), preserve exact slot state.
            cur_act_bool = active_all[k]
            cur_opm = op_mode_all[k]
            if (
                ph == int(self.prev_phase[ei, s])
                and ar == int(self.prev_ar[ei, s])
                and hls == int(self.prev_hl_stage[ei, s])
                and cur_vp == float(self.prev_us_vp[ei, s])
                and cur_def == float(self.prev_defcon[ei, s])
                and cur_us_sp == float(self.prev_us_space[ei, s])
                and cur_su_sp == float(self.prev_ussr_space[ei, s])
                and cur_us_mil == float(self.prev_us_mil[ei, s])
                and cur_su_mil == float(self.prev_ussr_mil[ei, s])
                and np.array_equal(cur_act_bool, self.prev_active[ei, s])
                and np.array_equal(cur_pub, self.prev_pub_played[ei, s])
                and np.array_equal(cur_hand, self.prev_my_hand[ei, s])
                and np.array_equal(cur_opm, self.prev_op_mode[ei, s])
                and np.array_equal(cur_us_i, self.prev_us_inf[ei, s])
                and np.array_equal(cur_su_i, self.prev_ussr_inf[ei, s])
            ):
                continue

            # Same turn: compute public deltas since this seat's last observed step
            p_ph = int(self.prev_phase[ei, s])
            p_hls = int(self.prev_hl_stage[ei, s])
            dvp_us = cur_vp - float(self.prev_us_vp[ei, s])
            ddef = cur_def - float(self.prev_defcon[ei, s])
            d_us_sp = cur_us_sp - float(self.prev_us_space[ei, s])
            d_su_sp = cur_su_sp - float(self.prev_ussr_space[ei, s])
            d_us_mil = cur_us_mil - float(self.prev_us_mil[ei, s])
            d_su_mil = cur_su_mil - float(self.prev_ussr_mil[ei, s])
            d_us_i = cur_us_i - self.prev_us_inf[ei, s]
            d_su_i = cur_su_i - self.prev_ussr_inf[ei, s]

            newly_pub = np.flatnonzero(cur_pub & (~self.prev_pub_played[ei, s]))
            left_my_hand = self.prev_my_hand[ei, s] & (~cur_hand)

            # ---- 1. HEADLINE TRACKING (Slots 0 & 1) ----
            # Strictly public: ONLY record headlines when headline_stage >= 1 or after leaving HEADLINE phase
            if ph == _PHASE_HEADLINE and hls >= 1:
                if cur_act.size == 1:
                    cid = int(cur_act[0])
                    owner_is_us = (
                        (me_is_us if bool(hl_first_mine[k]) else not me_is_us)
                        if hls == 1
                        else (me_is_us if bool(hl_second_mine[k]) else not me_is_us)
                    )
                    h_idx = 0 if owner_is_us else 1
                    if not self.hl_start_set[ei, s, h_idx]:
                        self.hl_start_set[ei, s, h_idx] = True
                        self.hl_start_us_vp[ei, s, h_idx] = float(self.prev_us_vp[ei, s])
                        self.hl_start_defcon[ei, s, h_idx] = float(self.prev_defcon[ei, s])
                        self.hl_start_us_inf[ei, s, h_idx] = self.prev_us_inf[ei, s]
                        self.hl_start_ussr_inf[ei, s, h_idx] = self.prev_ussr_inf[ei, s]
                    self.hl_pending_cards[ei, s, h_idx] = cid
                    self._write_headline_slot(
                        self.slots[ei, s],
                        owner_is_us,
                        cid,
                        cur_vp - float(self.hl_start_us_vp[ei, s, h_idx]),
                        cur_def - float(self.hl_start_defcon[ei, s, h_idx]),
                        cur_us_i - self.hl_start_us_inf[ei, s, h_idx],
                        cur_su_i - self.hl_start_ussr_inf[ei, s, h_idx],
                    )
                elif cur_act.size == 2:
                    # Both headlines publicly revealed together (obs_features=4 at headline_stage=1)
                    c0, c1 = int(cur_act[0]), int(cur_act[1])
                    if left_my_hand[c0] and not left_my_hand[c1]:
                        my_c, opp_c = c0, c1
                    elif left_my_hand[c1] and not left_my_hand[c0]:
                        my_c, opp_c = c1, c0
                    else:
                        # Neither unambiguously left hand just now; assign by first/second slot order
                        first_is_us = me_is_us if bool(hl_first_mine[k]) else not me_is_us
                        my_c = c0 if (first_is_us == me_is_us) else c1
                        opp_c = c1 if my_c == c0 else c0
                    us_c = my_c if me_is_us else opp_c
                    su_c = opp_c if me_is_us else my_c
                    self.hl_pending_cards[ei, s, 0] = us_c
                    self.hl_pending_cards[ei, s, 1] = su_c
                    for h_idx, h_is_us, h_cid in ((0, True, us_c), (1, False, su_c)):
                        if not self.hl_start_set[ei, s, h_idx]:
                            self.hl_start_set[ei, s, h_idx] = True
                            self.hl_start_us_vp[ei, s, h_idx] = float(self.prev_us_vp[ei, s])
                            self.hl_start_defcon[ei, s, h_idx] = float(self.prev_defcon[ei, s])
                            self.hl_start_us_inf[ei, s, h_idx] = self.prev_us_inf[ei, s]
                            self.hl_start_ussr_inf[ei, s, h_idx] = self.prev_ussr_inf[ei, s]
                        self._write_headline_slot(
                            self.slots[ei, s],
                            h_is_us,
                            h_cid,
                            cur_vp - float(self.hl_start_us_vp[ei, s, h_idx]),
                            cur_def - float(self.hl_start_defcon[ei, s, h_idx]),
                            cur_us_i - self.hl_start_us_inf[ei, s, h_idx],
                            cur_su_i - self.hl_start_ussr_inf[ei, s, h_idx],
                        )

            # Catch auto-resolved headlines when transitioning out of HEADLINE into ACTION_ROUND
            if p_ph == _PHASE_HEADLINE and ph != _PHASE_HEADLINE and newly_pub.size > 0:
                for cid_np in newly_pub:
                    cid = int(cid_np)
                    if cid == int(self.hl_pending_cards[ei, s, 0]) or cid == int(self.hl_pending_cards[ei, s, 1]):
                        owner_is_us = cid == int(self.hl_pending_cards[ei, s, 0])
                        h_idx = 0 if owner_is_us else 1
                        if self.hl_start_set[ei, s, h_idx]:
                            h_dvp = cur_vp - float(self.hl_start_us_vp[ei, s, h_idx])
                            h_ddef = cur_def - float(self.hl_start_defcon[ei, s, h_idx])
                            h_dus = cur_us_i - self.hl_start_us_inf[ei, s, h_idx]
                            h_dsu = cur_su_i - self.hl_start_ussr_inf[ei, s, h_idx]
                        else:
                            h_dvp, h_ddef, h_dus, h_dsu = dvp_us, ddef, d_us_i, d_su_i
                        self._write_headline_slot(
                            self.slots[ei, s], owner_is_us, cid, h_dvp, h_ddef, h_dus, h_dsu
                        )
                        continue
                    # Determine headline owner from whether it left my_hand
                    if left_my_hand[cid]:
                        owner_is_us = me_is_us
                    elif self.slots[ei, s, 0 if me_is_us else 1, 0] > 0.5:
                        owner_is_us = not me_is_us
                    elif self.slots[ei, s, 1 if me_is_us else 0, 0] > 0.5:
                        owner_is_us = me_is_us
                    else:
                        owner_is_us = not me_is_us
                    h_idx = 0 if owner_is_us else 1
                    if self.slots[ei, s, h_idx, 0] < 0.5:
                        self.hl_pending_cards[ei, s, h_idx] = cid
                        self._write_headline_slot(
                            self.slots[ei, s], owner_is_us, cid, dvp_us, ddef, d_us_i, d_su_i
                        )

            # ---- 2. ACTION ROUND MACRO MOVE TRACKING (Slots 2..17) ----
            if ph in (_PHASE_ACTION_ROUND, _PHASE_INTERRUPT) and ar >= 1:
                cur_slot = int(self.cur_ar_slot[ei, s])
                cur_key_ar = int(self.cur_ar_key[ei, s, 0])
                cur_key_us = int(self.cur_ar_key[ei, s, 1])

                # Did the opponent complete an AR between our last step and now?
                # Detect by: we were previously in ACTION_ROUND (or HEADLINE -> US AR1 where USSR went first!)
                # and an opponent move happened since our last observation.
                opp_is_us = not me_is_us
                opp_acted_in_between = False
                opp_ar_num = ar
                if p_ph == _PHASE_HEADLINE and ph == _PHASE_ACTION_ROUND and ar == 1 and p_is_us and me_is_us:
                    # USSR always acts first in AR1; US seeing AR1 for first time means USSR AR1 just finished!
                    opp_acted_in_between = True
                    opp_ar_num = 1
                elif (
                    p_ph in (_PHASE_ACTION_ROUND, _PHASE_INTERRUPT)
                    and p_is_us == me_is_us
                    and (
                        ar > int(self.prev_ar[ei, s])
                        or (cur_key_ar >= 1 and cur_key_us == (1 if me_is_us else 0) and ar != cur_key_ar)
                        or (cur_key_ar >= 1 and cur_key_us != (1 if p_is_us else 0))
                    )
                ):
                    # We advanced to a new AR of our own -> opponent's intervening AR finished!
                    opp_acted_in_between = True
                    opp_ar_num = ar if me_is_us else max(1, ar - 1)

                if opp_acted_in_between:
                    # First finalize our previous AR slot if still open and we haven't closed it
                    # Pick opponent's played card: newly public card that did NOT leave my hand and wasn't a headline
                    opp_card = HIST_UNKNOWN_CARD
                    for cid_np in newly_pub:
                        cid = int(cid_np)
                        if (
                            cid != int(self.hl_pending_cards[ei, s, 0])
                            and cid != int(self.hl_pending_cards[ei, s, 1])
                            and not left_my_hand[cid]
                        ):
                            opp_card = cid
                            break
                    opp_sp_d = d_us_sp if opp_is_us else d_su_sp
                    opp_mil_d = d_us_mil if opp_is_us else d_su_mil
                    abs_inf_sum = float(np.abs(d_us_i).sum() + np.abs(d_su_i).sum())
                    opp_mode = self._infer_play_mode(
                        opp_card, None, opp_sp_d, opp_mil_d, ddef, abs_inf_sum
                    )
                    # Record opponent's completed AR only if something publicly happened (card/board/vp/defcon/space)
                    if (
                        opp_card != HIST_UNKNOWN_CARD
                        or abs_inf_sum > 0.25
                        or abs(dvp_us) > 0.25
                        or abs(ddef) > 0.25
                        or opp_sp_d > 0.5
                    ):
                        self._append_ar_slot(
                            ei, s, opp_is_us, opp_ar_num, opp_card, opp_mode, dvp_us, ddef, d_us_i, d_su_i
                        )
                        self.cur_ar_slot[ei, s] = -1
                        self.cur_ar_key[ei, s, :] = -1
                        cur_slot = -1
                        cur_key_ar = -1
                        cur_key_us = -1

                # Now track the CURRENT active AR (phasing_is_us, ar)
                active_cid = int(cur_act[0]) if cur_act.size >= 1 else HIST_UNKNOWN_CARD
                if active_cid == HIST_UNKNOWN_CARD and newly_pub.size > 0 and p_is_us == me_is_us:
                    for cid_np in newly_pub:
                        cid = int(cid_np)
                        if left_my_hand[cid]:
                            active_cid = cid
                            break

                want_key_us = 1 if p_is_us else 0
                if cur_slot < 0 or cur_key_ar != ar or cur_key_us != want_key_us:
                    # Starting a new AR slot — only allocate once a card is chosen or action begins
                    self.ar_start_us_vp[ei, s] = cur_vp
                    self.ar_start_defcon[ei, s] = cur_def
                    self.ar_start_us_inf[ei, s] = cur_us_i
                    self.ar_start_ussr_inf[ei, s] = cur_su_i
                    if active_cid != HIST_UNKNOWN_CARD:
                        mode = self._infer_play_mode(
                            active_cid,
                            op_mode_all[k],
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        )
                        new_slot = self._append_ar_slot(
                            ei,
                            s,
                            p_is_us,
                            ar,
                            active_cid,
                            mode,
                            0.0,
                            0.0,
                            np.zeros(NUM_COUNTRIES, dtype=np.float32),
                            np.zeros(NUM_COUNTRIES, dtype=np.float32),
                        )
                        self.cur_ar_slot[ei, s] = new_slot
                        self.cur_ar_key[ei, s, 0] = ar
                        self.cur_ar_key[ei, s, 1] = want_key_us
                else:
                    # Ongoing same AR: update cumulative deltas & mode from AR start
                    ar_dvp = cur_vp - float(self.ar_start_us_vp[ei, s])
                    ar_ddef = cur_def - float(self.ar_start_defcon[ei, s])
                    ar_d_us = cur_us_i - self.ar_start_us_inf[ei, s]
                    ar_d_su = cur_su_i - self.ar_start_ussr_inf[ei, s]
                    sp_d = d_us_sp if p_is_us else d_su_sp
                    mil_d = d_us_mil if p_is_us else d_su_mil
                    abs_inf_sum = float(np.abs(ar_d_us).sum() + np.abs(ar_d_su).sum())
                    mode = self._infer_play_mode(
                        active_cid, op_mode_all[k], sp_d, mil_d, ar_ddef, abs_inf_sum
                    )
                    self._update_existing_ar_slot(
                        ei, s, cur_slot, active_cid, mode, ar_dvp, ar_ddef, ar_d_us, ar_d_su
                    )

            # Save previous public observation snapshot for this seat
            self.prev_phase[ei, s] = ph
            self.prev_ar[ei, s] = ar
            self.prev_hl_stage[ei, s] = hls
            self.prev_us_vp[ei, s] = cur_vp
            self.prev_defcon[ei, s] = cur_def
            self.prev_us_space[ei, s] = cur_us_sp
            self.prev_ussr_space[ei, s] = cur_su_sp
            self.prev_us_mil[ei, s] = cur_us_mil
            self.prev_ussr_mil[ei, s] = cur_su_mil
            self.prev_us_inf[ei, s] = cur_us_i
            self.prev_ussr_inf[ei, s] = cur_su_i
            self.prev_pub_played[ei, s] = cur_pub
            self.prev_my_hand[ei, s] = cur_hand
            self.prev_not_in_game[ei, s] = cur_nig
            self.prev_active[ei, s] = cur_act_bool
            self.prev_op_mode[ei, s] = cur_opm

        # Vectorized self-centric output projection:
        # For US rows (s=0), canonical US-centric features are already self-centric.
        # For USSR rows (s=1), flip actor_is_me (1 - actor_is_us), delta_vp, and inf_net_swing.
        out = self.slots[env_idx_arr, sides_arr].copy()  # (B, 18, 11)
        ussr_rows = ~is_us
        if np.any(ussr_rows):
            valid_m = out[ussr_rows, :, 0] > 0.5
            actor_u = out[ussr_rows, :, 1]
            out[ussr_rows, :, 1] = np.where(valid_m, 1.0 - actor_u, 0.0)
            out[ussr_rows, :, 8] = -out[ussr_rows, :, 8]
            out[ussr_rows, :, 10] = -out[ussr_rows, :, 10]
        return out
