"""Tests for the Official GMT Twilight Struggle Deluxe Late War Scenario (Turn 8)."""

from __future__ import annotations

import numpy as np
import torch

from alpha_struggle.engine_loader import load_ts_engine
from alpha_struggle.env import VectorizedSelfPlayCollector
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.practice import SavedStatePracticePool
from alpha_struggle.scenarios import (
    LATE_WAR_EFFECT_BITS,
    LATE_WAR_REMOVED_CARDS,
    build_late_war_scenario_state,
)


def test_late_war_scenario_official_setup_and_100_full_games() -> None:
    """Verify exact GMT Turn-8 setup and play 100 full Turn 8->10 games with zero engine errors."""
    ts = load_ts_engine()
    rng = np.random.default_rng(123)

    # 1. Exact official setup checks (jitter=False)
    st = build_late_war_scenario_state(ts, rng, jitter=False)
    assert int(st.turn) == 8
    assert int(st.defcon) == 4
    assert int(st.victory_points) == -7
    assert int(st.us_space_track) == 6
    assert int(st.ussr_space_track) == 3
    assert st.china_card_holder == ts.Player.USSR
    assert int(st.china_card_playable) == 1
    assert st.current_phase == ts.Phase.HEADLINE
    # US has Space Box 4 (Man in Earth Orbit), USSR does not -> USSR reveals Headline first
    assert st.ctx().decision_player == ts.Player.USSR
    assert st.ctx().decision_type == ts.DecisionType.SELECT_CARD

    for bit in LATE_WAR_EFFECT_BITS:
        assert st.has_flag(bit)

    us_hand = sum(1 for c in range(1, 111) if st.get_card_location(c) == ts.CardLocation.HAND_US_UNKNOWN)
    ussr_hand = sum(1 for c in range(1, 111) if st.get_card_location(c) == ts.CardLocation.HAND_USSR_UNKNOWN)
    removed = sum(1 for c in range(1, 111) if st.get_card_location(c) == ts.CardLocation.REMOVED_FROM_GAME)
    draw = sum(1 for c in range(1, 111) if st.get_card_location(c) == ts.CardLocation.DRAW_DECK)
    assert us_hand == 9 and ussr_hand == 9
    assert removed == len(LATE_WAR_REMOVED_CARDS) == 45
    assert draw == 110 - 1 - 45 - 18  # 46 cards remaining in draw deck
    # Official exceptions kept in deck or hands (NOT removed)
    for kept in (44, 64, 65, 68):
        assert st.get_card_location(kept) != ts.CardLocation.REMOVED_FROM_GAME

    # 2. Play 100 full randomized Late War Scenario games (50 exact + 50 jitter) to terminal
    end_turns = []
    for g in range(100):
        s = build_late_war_scenario_state(ts, rng, jitter=(g >= 50))
        steps = 0
        while not ts.Engine.is_terminal(s):
            mask = np.asarray(ts.Engine.get_flat_action_mask(s))[:220]
            legal = np.flatnonzero(mask > 0)
            assert len(legal) > 0, f"Empty legal actions in Late War game {g} at step {steps}"
            act = int(legal[int(rng.integers(0, len(legal)))])
            ts.Engine.step_flat(s, act, True)
            steps += 1
            assert steps < 2000, f"Late War game {g} exceeded 2000 steps"
        end_turns.append(int(s.turn))
        assert 8 <= int(s.turn) <= 11  # Turn 11 = completed Turn 10 -> Final Scoring
    assert max(end_turns) >= 10


def test_collector_late_war_scenario_integration_and_obs_features() -> None:
    """Verify VectorizedSelfPlayCollector runs Late War Scenario envs cleanly alongside Saved-State Practice."""
    pool = SavedStatePracticePool(capacity_per_category=32, seed=7)
    # Confirm default Saved-State weights remain completely unchanged
    assert np.allclose(pool.category_weights, [0.35, 0.35, 0.30])

    collector = VectorizedSelfPlayCollector(
        num_envs=8,
        base_seed=99,
        self_play_ratio=1.0,
        obs_features=4,
        two_timescale_gae=True,
        practice_ratio=0.25,
        practice_pool=pool,
        late_war_scenario_ratio=0.50,
        late_war_scenario_jitter=0.50,
        device="cpu",
    )
    assert int(collector.is_practice_env.sum()) == 2
    assert int(collector.is_late_war_scenario_env.sum()) == 4
    assert not np.any(collector.is_practice_env & collector.is_late_war_scenario_env)

    # Verify Turn 8 initialized cleanly on Late War Scenario envs and observations are finite
    for ei in np.flatnonzero(collector.is_late_war_scenario_env):
        st = collector.runner.get_state(int(ei))
        assert int(st.turn) == 8
    obs0 = collector.runner.get_observations()
    assert np.isfinite(obs0).all()

    cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=16,
        hl_bins=32, side_split=True, use_card_defcon_features=True, use_card_event_status=True,
    )
    net = AlphaStruggleNet(cfg)
    batch = collector.collect(net, target_decisions=1800)
    assert batch.obs.shape[0] >= 1800
    assert batch.stats["games_finished"] > 0
    assert batch.stats["late_war_scenario_resets"] > 0
