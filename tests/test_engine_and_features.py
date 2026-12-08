"""Unit tests for C++20 engine integration, static content tables, and engine-computed consequences."""

from __future__ import annotations

import numpy as np
import torch

from alpha_struggle.content_table import (
    NUM_CARDS,
    NUM_COUNTRIES,
    NUM_REGIONS,
    REGION_PRIMARY_SCORING_CARD_IDX,
    build_static_content_tables,
)
from alpha_struggle.engine_loader import load_ts_engine
from alpha_struggle.features import (
    BASE_ACTION_SIZE,
    BASE_OBS_SIZE,
    COUNTRY_CONSEQ_DIM,
    REGION_FEAT_DIM,
    compute_country_consequences,
    compute_region_features,
    select_attended_cards,
    split_raw_obs,
)


def test_static_content_tables_integrity() -> None:
    tables = build_static_content_tables()
    assert tables.country_table.shape == (NUM_COUNTRIES, 20)
    assert tables.card_table.shape == (NUM_CARDS, 31)
    assert np.isfinite(tables.country_table).all()
    assert np.isfinite(tables.card_table).all()
    assert np.array_equal(tables.adjacency, tables.adjacency.T)
    assert tables.country_region.min() == 0
    assert tables.country_region.max() == NUM_REGIONS - 1
    # 7 scoring cards in Deluxe Twilight Struggle (6 regions + SE Asia)
    assert int(tables.card_is_scoring.sum()) == 7


def test_engine_and_vectorized_obs_shapes() -> None:
    ts = load_ts_engine()
    runner = ts.VectorizedBatchRunner(8, 42)
    obs = runner.get_observations()
    masks = runner.get_action_masks()
    assert obs.shape == (8, BASE_OBS_SIZE)
    assert masks.shape[0] == 8 and masks.shape[1] >= BASE_ACTION_SIZE

    choices = np.zeros(8, dtype=np.uint8)
    opp_hands = np.zeros((8, NUM_CARDS), dtype=np.uint8)
    runner.get_opponent_targets_into(choices, opp_hands)
    # Initial deal gives each player 8 cards
    assert np.all(opp_hands.sum(axis=1) == 8)


def test_country_consequences_exact_2x_enemy_control_cost() -> None:
    tables = build_static_content_tables()
    board = torch.zeros(1, NUM_COUNTRIES, 26)
    cards = torch.zeros(1, NUM_CARDS, 14)
    glob = torch.zeros(1, 100)

    # Country 0: stability=2, my_inf=0, opp_inf=3 -> opponent controls (3 >= 0 + 2).
    # Breaking opp control takes 2 influence (2 * 2 = 4 Ops) -> opp=3, my=2.
    # Reaching my control takes 3 more influence (3 * 1 = 3 Ops) -> opp=3, my=5.
    # Total Ops to flip = 7 Ops (raw deficit = 5, opp_excess = 3 - 0 - 2 + 1 = 2 -> 5 + 2 = 7).
    board[0, 0, 0] = 0.0 / 10.0  # my_inf = 0
    board[0, 0, 1] = 3.0 / 10.0  # opp_inf = 3
    board[0, 0, 3] = 2.0 / 5.0   # stab = 2
    board[0, 0, 6] = 1.0         # opp_ctrl = 1
    board[0, 0, 19] = 1.0        # can_my_place = 1
    board[0, 0, 21] = 1.0        # can_my_coup = 1
    glob[0, 72 + 12] = 3.0 / 5.0 # pending_ops = 3

    conseq = compute_country_consequences(
        board,
        cards,
        glob,
        torch.from_numpy(tables.country_region),
        torch.from_numpy(REGION_PRIMARY_SCORING_CARD_IDX.copy()),
    )
    assert conseq.shape == (1, NUM_COUNTRIES, COUNTRY_CONSEQ_DIM)
    assert abs(conseq[0, 0, 0].item() - 0.7) < 1e-5, f"Expected 7/10=0.7 Ops to flip, got {conseq[0, 0, 0].item()}"
    # Coup with 3 Ops on stab=2 (threshold 4): faces {2,3,4,5,6} succeed -> 5/6
    assert abs(conseq[0, 0, 5].item() - (5.0 / 6.0)) < 1e-5


def test_region_features_and_salient_card_selection() -> None:
    ts = load_ts_engine()
    tables = build_static_content_tables()
    runner = ts.VectorizedBatchRunner(4, 99)
    obs = torch.from_numpy(runner.get_observations()[:, :BASE_OBS_SIZE].copy())
    masks = torch.from_numpy(runner.get_action_masks()[:, :BASE_ACTION_SIZE].copy())

    board, cards, glob = split_raw_obs(obs)
    reg_mask = torch.zeros(NUM_REGIONS, NUM_COUNTRIES)
    for c, r in enumerate(tables.country_region.tolist()):
        reg_mask[r, c] = 1.0
    reg_feats = compute_region_features(
        board, cards, glob, reg_mask, torch.from_numpy(REGION_PRIMARY_SCORING_CARD_IDX.copy())
    )
    assert reg_feats.shape == (4, NUM_REGIONS, REGION_FEAT_DIM)
    assert torch.isfinite(reg_feats).all()

    # Force a bunch of legal card actions and verify ALL appear in selected attended cards
    fake_mask = masks.clone()
    fake_mask[0, :110] = 0
    legal_test_ids = [0, 5, 17, 42, 99, 109]
    fake_mask[0, legal_test_ids] = 1
    sal_idx, sal_valid = select_attended_cards(cards, fake_mask, max_cards=24)
    chosen = set(sal_idx[0, sal_valid[0]].tolist())
    for cid in legal_test_ids:
        assert cid in chosen
