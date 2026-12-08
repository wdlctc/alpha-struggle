"""Unit tests for Phase 2: Two-Timescale SMDP GAE, Saved-State Practice, and IS-MCTS."""

from __future__ import annotations

import numpy as np
import torch

from alpha_struggle.engine_loader import load_ts_engine
from alpha_struggle.env import _compute_gae
from alpha_struggle.eval import evaluate_against_opponent
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.practice import SavedPosition, SavedStatePracticePool, resample_hidden_state
from alpha_struggle.search import InformationSetTreeSearch, SearchConfig


def test_two_timescale_smdp_gae_exact_math() -> None:
    """Verify Macro SMDP GAE decays once per Macro step while Micro cuts at next Macro."""
    # Trajectory: Macro(0) -> Micro(1) -> Micro(2) -> Macro(3) -> Micro(4) -> Terminal (+1.0)
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    is_macro = [True, False, False, True, False]
    adv, rets = _compute_gae(
        values=values,
        terminal_reward=1.0,
        bootstrap_value=0.0,
        is_terminal=True,
        gamma=1.0,
        gae_lambda=0.9,
        is_macro=is_macro,
        two_timescale=True,
        macro_lambda=0.8,
        cut_micro_at_macro=True,
    )
    # Macro indices: tau_0 = 0 (v=0.1), tau_1 = 3 (v=0.4), terminal R_1 = 1.0
    # delta_m1 = 1.0 + 0 - 0.4 = 0.6 -> A_m1 = 0.6
    # delta_m0 = 0.0 + 0.4 - 0.1 = 0.3 -> A_m0 = 0.3 + 0.8 * 0.6 = 0.78
    assert abs(float(adv[3]) - 0.6) < 1e-5
    assert abs(float(adv[0]) - 0.78) < 1e-5

    # Micro(2) is immediately before Macro(3), so its GAE cuts at Macro(3):
    # delta_2 = 0 + v[3] - v[2] = 0.4 - 0.3 = 0.1 -> A_2 = 0.1
    assert abs(float(adv[2]) - 0.1) < 1e-5
    # Micro(1) flows into Micro(2): delta_1 = 0.3 - 0.2 = 0.1 -> A_1 = 0.1 + 0.9 * 0.1 = 0.19
    assert abs(float(adv[1]) - 0.19) < 1e-5
    # Micro(4) terminates: delta_4 = 1.0 - 0.5 = 0.5 -> A_4 = 0.5
    assert abs(float(adv[4]) - 0.5) < 1e-5
    assert np.allclose(rets, adv + np.asarray(values, dtype=np.float32))


def test_resample_hidden_state_preserves_public_observation_exactly() -> None:
    """Resampling hidden opponent hand + RNG MUST leave public observation bit-for-bit identical."""
    ts = load_ts_engine()
    st = ts.GameState()
    ts.Engine.init_game(st, 2026)
    while not ts.Engine.is_terminal(st) and st.ctx().decision_player == ts.Player.NONE:
        ts.Engine.auto_advance_step(st)

    perspective = st.ctx().decision_player
    orig_obs = np.asarray(ts.extract_observation_features(st, perspective, 0), dtype=np.float32)

    rng = np.random.default_rng(77)
    changed_rng = 0
    changed_opp_hand = 0
    orig_opp_loc = (
        ts.CardLocation.HAND_USSR_UNKNOWN
        if perspective == ts.Player.US
        else ts.CardLocation.HAND_US_UNKNOWN
    )
    orig_opp_cards = {c for c in range(1, 111) if st.get_card_location(c) == orig_opp_loc}

    for _ in range(10):
        clone = resample_hidden_state(ts, st, perspective, rng, reshuffle_opp_hand=True)
        clone_obs = np.asarray(ts.extract_observation_features(clone, perspective, 0), dtype=np.float32)
        assert np.array_equal(orig_obs, clone_obs), "Public observation drifted after hidden-state resampling!"
        if clone.rng_state != st.rng_state:
            changed_rng += 1
        new_opp_cards = {c for c in range(1, 111) if clone.get_card_location(c) == orig_opp_loc}
        assert len(new_opp_cards) == len(orig_opp_cards)
        if new_opp_cards != orig_opp_cards:
            changed_opp_hand += 1

    assert changed_rng == 10
    assert changed_opp_hand > 0


def test_saved_state_practice_pool_uncertainty_prioritization() -> None:
    """Pool weighted by [p(1-p)]^3 must strongly prefer 50/50 positions over decided blowouts."""
    ts = load_ts_engine()
    st = ts.GameState()
    ts.Engine.init_game(st, 11)
    while not ts.Engine.is_terminal(st) and st.ctx().decision_player == ts.Player.NONE:
        ts.Engine.auto_advance_step(st)

    pool = SavedStatePracticePool(capacity_per_category=16, min_ready_size=2, uniform_mix=0.0, seed=0)
    # Add one uncertain position (v=0.0, turn=5) and one blowout position (v=0.95, turn=6)
    st_uncertain = st.clone()
    st_uncertain.victory_points = 0
    st_blowout = st.clone()
    st_blowout.victory_points = 15
    pool.pools["mid_war"].append(SavedPosition(st_uncertain, value_est=0.0, turn=5, defcon=3, vp=0, category="mid_war"))
    pool.pools["mid_war"].append(SavedPosition(st_blowout, value_est=0.95, turn=6, defcon=3, vp=15, category="mid_war"))

    uncertain_draws = 0
    for _ in range(100):
        sampled = pool.sample(ts)
        assert sampled is not None
        fresh, cat = sampled
        assert cat == "mid_war"
        if fresh.victory_points == 0:
            uncertain_draws += 1
    assert uncertain_draws >= 95


def test_is_mcts_search_end_to_end() -> None:
    """Verify IS-MCTS returns legal actions and completes full games cleanly."""
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=24, hl_bins=32)
    model = AlphaStruggleNet(cfg)
    model.eval()

    scfg = SearchConfig(num_simulations=8, max_root_candidates=3, max_depth=4, skip_prob_threshold=0.99, seed=7)
    searcher = InformationSetTreeSearch(model, cfg=scfg, device="cpu")
    ts = load_ts_engine()
    st = ts.GameState()
    ts.Engine.init_game(st, 42)
    while not ts.Engine.is_terminal(st) and st.ctx().decision_player == ts.Player.NONE:
        ts.Engine.auto_advance_step(st)

    act = searcher.select_action(st)
    mask = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)
    assert mask[act] == 1
    assert searcher.searched_queries == 1

    # Also test evaluate_against_opponent with search_cfg enabled
    res = evaluate_against_opponent(
        model,
        opponent="random",
        num_seed_pairs=1,
        seed_offset=950_000,
        device="cpu",
        search_cfg=SearchConfig(num_simulations=4, max_depth=3, skip_prob_threshold=0.95),
    )
    assert res.games == 2
    assert "IS-MCTS" in res.opponent
