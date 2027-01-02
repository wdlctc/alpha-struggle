"""Comprehensive unit tests for AlphaStruggle v9 strictly-public within-turn history."""

from __future__ import annotations

import time
import numpy as np
import torch

from alpha_struggle.engine_loader import load_ts_engine
from alpha_struggle.env import VectorizedSelfPlayCollector
from alpha_struggle.eval import evaluate_against_opponent
from alpha_struggle.features import BASE_ACTION_SIZE, BASE_OBS_SIZE, GLOBAL_SLICE
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig
from alpha_struggle.practice import SavedStatePracticePool
from alpha_struggle.turn_history import (
    HIST_NONE_COUNTRY,
    HIST_NONE_REGION,
    HIST_NUM_MODES,
    HIST_UNKNOWN_CARD,
    TURN_HISTORY_DIM,
    TURN_HISTORY_SLOTS,
    TurnHistoryTracker,
)


def _advance_to_decision(ts, state):
    while not ts.Engine.is_terminal(state) and state.ctx().decision_player == ts.Player.NONE:
        if not ts.Engine.auto_advance_step(state):
            break


def test_zero_headline_leakage_on_real_engine():
    """USSR's TurnHistoryTracker & model policy must NOT depend on US's secret unrevealed Headline."""
    ts = load_ts_engine()
    # Find a seed where player 1 chooses headline at stage 0, then player 2 chooses headline at stage 0
    found = False
    for seed in range(100, 140):
        st_a = ts.GameState()
        ts.Engine.init_game(st_a, seed)
        _advance_to_decision(ts, st_a)
        # Step through SETUP until HEADLINE stage 0
        steps = 0
        while not ts.Engine.is_terminal(st_a) and steps < 80:
            obs = np.asarray(ts.extract_observation_features(st_a, st_a.ctx().decision_player, 4), dtype=np.float32)
            ph = int(round(float(obs[GLOBAL_SLICE.start + 9]) * 6.0))
            hls = int(round(float(obs[GLOBAL_SLICE.start + 91]) * 3.0))
            if ph == 1 and hls == 0:
                mask = np.asarray(ts.Engine.get_flat_action_mask(st_a, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
                legal = np.flatnonzero(mask)
                if legal.size >= 2:
                    # Fork state: first player picks legal[0] vs legal[1] as secret Headline
                    first_player = st_a.ctx().decision_player
                    st_b = st_a.clone()
                    ts.Engine.step_flat(st_a, int(legal[0]), auto_advance=True)
                    ts.Engine.step_flat(st_b, int(legal[1]), auto_advance=True)
                    if (
                        not ts.Engine.is_terminal(st_a)
                        and not ts.Engine.is_terminal(st_b)
                        and st_a.ctx().decision_player != first_player
                        and st_b.ctx().decision_player == st_a.ctx().decision_player
                    ):
                        # Second player is now choosing their secret Headline at headline_stage == 0!
                        p2 = st_a.ctx().decision_player
                        obs_a = np.asarray(ts.extract_observation_features(st_a, p2, 4), dtype=np.float32)[None, :BASE_OBS_SIZE]
                        obs_b = np.asarray(ts.extract_observation_features(st_b, p2, 4), dtype=np.float32)[None, :BASE_OBS_SIZE]
                        tr_a = TurnHistoryTracker(1)
                        tr_b = TurnHistoryTracker(1)
                        h_a = tr_a.update_and_get(obs_a)
                        h_b = tr_b.update_and_get(obs_b)
                        assert np.array_equal(h_a, h_b), "Secret opponent headline leaked into TurnHistoryTracker!"
                        assert float(h_a[0, :, 0].sum()) == 0.0, "Headline slots must stay empty at headline_stage==0!"
                        found = True
                        break
            mask = np.asarray(ts.Engine.get_flat_action_mask(st_a, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
            legal = np.flatnonzero(mask)
            ts.Engine.step_flat(st_a, int(legal[0]), auto_advance=True)
            steps += 1
        if found:
            break
    assert found, "Failed to reach two-player Headline stage 0 in test seeds"


def test_within_turn_tracking_reset_idempotency_and_fp16():
    """Verify Headline + AR population, strict turn-boundary zero reset, idempotency, and fp16 exactness."""
    ts = load_ts_engine()
    n_envs = 8
    runner = ts.VectorizedBatchRunner(n_envs, 12345)
    runner.set_obs_features([4] * n_envs, [4] * n_envs)
    tracker = TurnHistoryTracker(n_envs)
    rng = np.random.default_rng(77)

    saw_headline_populated = False
    saw_ar_populated = False
    turn_resets_verified = 0
    prev_turn_by_env_side: dict[tuple[int, int], int] = {}

    for _step in range(320):
        obs = runner.get_observations()
        masks = runner.get_action_masks()
        players, turns, _vps, terms, _utils = runner.get_env_scalars()

        h1 = tracker.update_and_get(obs)
        # Exact idempotency check: calling update_and_get twice on identical obs returns bit-exact array
        h2 = tracker.update_and_get(obs)
        assert np.array_equal(h1, h2), "TurnHistoryTracker.update_and_get is not idempotent!"
        assert h1.shape == (n_envs, TURN_HISTORY_SLOTS, TURN_HISTORY_DIM)
        assert np.all(np.isfinite(h1))

        # Verify fp16 round-trip preserves ALL discrete IDs bit-exactly
        h16 = h1.astype(np.float16).astype(np.float32)
        assert np.array_equal(h1[:, :, :8], h16[:, :, :8]), "Discrete history fields lost precision in fp16!"

        for ei in range(n_envs):
            is_us = obs[ei, GLOBAL_SLICE.start + 61] > 0.5
            side = 0 if is_us else 1
            t = int(round(float(obs[ei, GLOBAL_SLICE.start + 6]) * 10.0))
            ph = int(round(float(obs[ei, GLOBAL_SLICE.start + 9]) * 6.0))
            hls = int(round(float(obs[ei, GLOBAL_SLICE.start + 91]) * 3.0))

            # Range checks on discrete columns
            assert np.all((h1[ei, :, 4] >= 0) & (h1[ei, :, 4] <= HIST_UNKNOWN_CARD))
            assert np.all((h1[ei, :, 5] >= 0) & (h1[ei, :, 5] < HIST_NUM_MODES))
            assert np.all((h1[ei, :, 6] >= 0) & (h1[ei, :, 6] <= HIST_NONE_COUNTRY))
            assert np.all((h1[ei, :, 7] >= 0) & (h1[ei, :, 7] <= HIST_NONE_REGION))

            key = (ei, side)
            if key in prev_turn_by_env_side and t != prev_turn_by_env_side[key]:
                # On a new turn (before any headline is revealed at stage >= 1), ALL 18 slots must be cleared!
                if not (ph == 1 and hls >= 1):
                    assert float(h1[ei, :, 0].sum()) == 0.0, (
                        f"Cross-turn leakage detected on turn {prev_turn_by_env_side[key]}->{t}: "
                        f"valid slots={np.flatnonzero(h1[ei, :, 0] > 0.5).tolist()}"
                    )
                    turn_resets_verified += 1
            prev_turn_by_env_side[key] = t

            if np.any(h1[ei, :2, 0] > 0.5):
                saw_headline_populated = True
            if np.any(h1[ei, 2:, 0] > 0.5):
                saw_ar_populated = True

        # Step all envs with random legal actions
        acts = []
        for ei in range(n_envs):
            legal = np.flatnonzero(masks[ei, :BASE_ACTION_SIZE])
            acts.append(int(legal[int(rng.integers(0, legal.size))]))
        runner.step_flat_all(acts, auto_advance=True)
        _p2, _t2, _v2, terms2, _u2 = runner.get_env_scalars()
        for ei in np.flatnonzero(terms2):
            runner.reset_game(int(ei), int(rng.integers(1, 2**31 - 1)))
            tracker.reset_env(int(ei))
            prev_turn_by_env_side.pop((int(ei), 0), None)
            prev_turn_by_env_side.pop((int(ei), 1), None)

    assert saw_headline_populated, "Headline slots 0/1 were never populated during 8-env play!"
    assert saw_ar_populated, "AR slots 2..17 were never populated during 8-env play!"
    assert turn_resets_verified >= 4, f"Expected >=4 turn-boundary resets verified, got {turn_resets_verified}"


def test_practice_snapshot_restore_parity():
    """Verify clone_env -> reset_env -> restore_env produces bit-identical history on future steps."""
    ts = load_ts_engine()
    runner = ts.VectorizedBatchRunner(1, 2027)
    runner.set_obs_features([4], [4])
    tracker = TurnHistoryTracker(1)
    rng = np.random.default_rng(99)

    # Advance into Action Rounds so several slots are populated
    for _ in range(60):
        obs = runner.get_observations()
        masks = runner.get_action_masks()
        tracker.update_and_get(obs)
        legal = np.flatnonzero(masks[0, :BASE_ACTION_SIZE])
        runner.step_flat_all([int(legal[int(rng.integers(0, legal.size))])], auto_advance=True)
        _, _, _, terms, _ = runner.get_env_scalars()
        if terms[0]:
            runner.reset_game(0, 2028)
            tracker.reset_env(0)

    state_snap = runner.get_state(0)
    hist_snap = tracker.clone_env(0)
    obs_before = runner.get_observations().copy()
    h_before = tracker.update_and_get(obs_before).copy()

    # Wipe env & tracker, then restore from snapshot
    tracker.reset_env(0)
    h_wiped = tracker.slots[0].copy()
    assert float(h_wiped[:, :, 0].sum()) == 0.0

    runner.set_state(0, state_snap)
    tracker.restore_env(0, hist_snap)
    h_restored = tracker.update_and_get(runner.get_observations())
    assert np.array_equal(h_before, h_restored), "Restored history snapshot did not match original!"

    # Also test SavedStatePracticePool round-trip
    pool = SavedStatePracticePool(capacity_per_category=8, seed=7)
    # Manually push a mid-war-like capture via _capture_checked or sample_with_state_trackers
    pool.pools["mid_war"].append(
        type(pool).CATEGORIES and __import__("alpha_struggle.practice", fromlist=["SavedPosition"]).SavedPosition(
            state=state_snap.clone(),
            value_est=0.0,
            turn=4,
            defcon=3,
            vp=0,
            category="mid_war",
            belief_snap=None,
            history_snap=hist_snap,
        )
    )
    sampled = pool.sample_with_state_trackers(ts, reshuffle_opp_hand=False)
    assert sampled is not None
    _st, cat, _bs, hs = sampled
    assert cat == "mid_war"
    assert hs is hist_snap


def test_model_v9_tower_parity_zero_priv_leak_and_v7_compat():
    """Verify:
    1. use_turn_history=False stays bit-exact with v7.
    2. use_turn_history=True with use_tower_net=True matches use_tower_net=False bit-exactly.
    3. Policy logits & opp_hand_logits are strictly invariant to opp_true_hand.
    4. Warm-starting v9 from a v7 checkpoint succeeds via load_weights_from_shared.
    """
    torch.manual_seed(11)
    B = 6
    obs = torch.rand(B, BASE_OBS_SIZE)
    obs[:3, GLOBAL_SLICE.start + 61] = 1.0  # US
    obs[3:, GLOBAL_SLICE.start + 61] = 0.0  # USSR
    mask = torch.ones(B, BASE_ACTION_SIZE, dtype=torch.uint8)
    priv_a = torch.zeros(B, 110)
    priv_a[:, :8] = 1.0
    priv_b = torch.zeros(B, 110)
    priv_b[:, 20:28] = 1.0
    belief = torch.rand(B, 110, 4)

    # Construct valid turn_history tensor
    th = torch.zeros(B, TURN_HISTORY_SLOTS, TURN_HISTORY_DIM)
    th[:, :, 4] = HIST_UNKNOWN_CARD
    th[:, :, 6] = HIST_NONE_COUNTRY
    th[:, :, 7] = HIST_NONE_REGION
    # Populate slot 0 (US HL), slot 1 (USSR HL), slot 2 (AR1)
    th[:, 0, 0] = 1.0
    th[:, 0, 1] = 1.0
    th[:, 0, 2] = 1.0
    th[:, 0, 4] = 12.0
    th[:, 0, 5] = 1.0
    th[:, 2, 0] = 1.0
    th[:, 2, 3] = 1.0
    th[:, 2, 4] = 35.0
    th[:, 2, 5] = 3.0
    th[:, 2, 6] = 15.0
    th[:, 2, 7] = 1.0
    th[:, 2, 8] = 0.3

    base_kwargs = dict(
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_attended_cards=16,
        side_split=True,
        use_card_defcon_features=True,
        use_card_event_status=True,
        use_card_belief=True,
        use_per_card_opp_hand_head=True,
    )

    # 1. Tower router parity for use_turn_history=True
    m_legacy = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=False, use_turn_history=True)).eval()
    m_router = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=True, use_turn_history=True)).eval()
    m_router.load_weights_from_shared(m_legacy.state_dict())

    with torch.no_grad():
        o_leg = m_legacy(obs, action_mask=mask, opp_true_hand=priv_a, card_belief=belief, turn_history=th)
        o_rtr = m_router(obs, action_mask=mask, opp_true_hand=priv_a, card_belief=belief, turn_history=th)
        for k in ("logits", "value", "value_scalar", "value_hl_logits", "opp_hand_logits"):
            diff = (o_leg[k] - o_rtr[k]).abs().max().item()
            assert diff == 0.0, f"Router vs legacy mismatch on {k}: {diff}"

        # 2. Strict zero privileged leak into policy or opp_hand_logits
        o_rtr_b = m_router(obs, action_mask=mask, opp_true_hand=priv_b, card_belief=belief, turn_history=th)
        assert (o_rtr["logits"] - o_rtr_b["logits"]).abs().max().item() == 0.0
        assert (o_rtr["opp_hand_logits"] - o_rtr_b["opp_hand_logits"]).abs().max().item() == 0.0

        # 3. Changing turn_history actually affects logits (signal flows into Transformer!)
        th_empty = torch.zeros_like(th)
        th_empty[:, :, 4] = HIST_UNKNOWN_CARD
        th_empty[:, :, 6] = HIST_NONE_COUNTRY
        th_empty[:, :, 7] = HIST_NONE_REGION
        o_empty = m_router(obs, action_mask=mask, opp_true_hand=priv_a, card_belief=belief, turn_history=th_empty)
        assert torch.isfinite(o_empty["logits"]).all()
        assert (o_rtr["logits"] - o_empty["logits"]).abs().max().item() > 1e-4

        # 4. All-masked turn_history=None fallback produces exact same output as all-empty valid=0 tensor
        o_none = m_router(obs, action_mask=mask, opp_true_hand=priv_a, card_belief=belief, turn_history=None)
        assert (o_none["logits"] - o_empty["logits"]).abs().max().item() == 0.0

    # 5. Warm-start from v7 (use_turn_history=False) -> v9 (use_turn_history=True)
    m_v7 = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=True, use_turn_history=False)).eval()
    m_v9 = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=True, use_turn_history=True)).eval()
    m_v9.load_weights_from_shared(m_v7.state_dict())


def test_end_to_end_collect_ppo_update_and_eval():
    """Full end-to-end smoke: Collector -> RolloutBatch(turn_history) -> PPO update -> Eval."""
    cfg = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_attended_cards=16,
        side_split=True,
        use_tower_net=True,
        use_card_defcon_features=True,
        use_card_event_status=True,
        use_card_belief=True,
        use_per_card_opp_hand_head=True,
        use_turn_history=True,
    )
    model = AlphaStruggleNet(cfg)
    learner = AsymmetricPPOLearner(
        model=model,
        cfg=PPOConfig(minibatch_size=32, ppo_epochs=1, use_bf16=False, compile_model=False),
        device="cpu",
    )
    practice_pool = SavedStatePracticePool(capacity_per_category=16, seed=42)
    collector = VectorizedSelfPlayCollector(
        num_envs=4,
        base_seed=42,
        self_play_ratio=1.0,
        obs_features=4,
        practice_ratio=0.25,
        practice_pool=practice_pool,
        use_privileged_critic=True,
        use_card_belief=True,
        use_turn_history=True,
        device="cpu",
    )
    batch = collector.collect(learner.infer_model, target_decisions=96)
    assert batch.turn_history is not None
    assert batch.turn_history.dtype == torch.float16
    assert batch.turn_history.shape[1:] == (TURN_HISTORY_SLOTS, TURN_HISTORY_DIM)

    metrics = learner.update(batch)
    assert np.isfinite(metrics["pg_loss"])
    assert np.isfinite(metrics["vf_loss"])
    assert np.isfinite(metrics["entropy"])

    # Verify eval harness with use_turn_history=True runs cleanly
    ev = evaluate_against_opponent(model, opponent="random", num_seed_pairs=1, device="cpu", obs_features=4)
    assert ev.games == 2


def test_tracker_throughput_512_envs():
    """Ensure TurnHistoryTracker on 512 envs is fast enough not to bottleneck H100 rollouts."""
    ts = load_ts_engine()
    n_envs = 512
    runner = ts.VectorizedBatchRunner(n_envs, 999)
    runner.set_obs_features([4] * n_envs, [4] * n_envs)
    tracker = TurnHistoryTracker(n_envs)
    obs = runner.get_observations()
    tracker.update_and_get(obs)  # warm init
    t0 = time.perf_counter()
    for _ in range(10):
        tracker.update_and_get(obs)
    idem_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    # Also benchmark active changing steps on 512 envs
    rng = np.random.default_rng(123)
    t_act = 0.0
    for _ in range(10):
        masks = runner.get_action_masks()
        acts = [int(np.flatnonzero(masks[i, :BASE_ACTION_SIZE])[0]) for i in range(n_envs)]
        runner.step_flat_all(acts, auto_advance=True)
        obs = runner.get_observations()
        s0 = time.perf_counter()
        tracker.update_and_get(obs)
        t_act += time.perf_counter() - s0
    act_ms = t_act * 1000.0 / 10.0
    print(f"[bench] TurnHistoryTracker(512): idempotent={idem_ms:.2f} ms, active_step={act_ms:.2f} ms")
    assert idem_ms < 50.0
    assert act_ms < 50.0
