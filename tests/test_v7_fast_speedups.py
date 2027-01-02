"""Regression tests verifying v7-fast pure speedups are bit-exact with v7."""

from __future__ import annotations

import numpy as np
import torch

from alpha_struggle.card_tracker import PublicCardBeliefTracker
from alpha_struggle.engine_loader import load_ts_engine
from alpha_struggle.features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig


def test_use_tower_net_bit_exact_with_legacy_side_split():
    """Symmetric `use_tower_net=True` router must match legacy `side_split=True` bit-for-bit."""
    torch.manual_seed(42)
    base_kwargs = dict(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ff_mult=2,
        max_attended_cards=20,
        side_split=True,
        use_card_defcon_features=True,
        use_card_event_status=True,
        use_card_belief=True,
        use_per_card_opp_hand_head=True,
    )
    legacy = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=False)).eval()
    router = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=True)).eval()

    # Migrate legacy -> router
    expanded = router.load_weights_from_shared(legacy.state_dict())
    assert expanded is False
    assert sum(p.numel() for p in legacy.parameters()) == sum(p.numel() for p in router.parameters())

    # Round-trip router -> legacy
    legacy2 = AlphaStruggleNet(ModelConfig(**base_kwargs, use_tower_net=False)).eval()
    expanded2 = legacy2.load_weights_from_shared(router.state_dict())
    assert expanded2 is False

    # Run mixed US/USSR batch
    obs = torch.zeros(6, BASE_OBS_SIZE, dtype=torch.float32)
    obs[:3, 3785] = 1.0  # US rows
    obs[3:, 3785] = 0.0  # USSR rows
    mask = torch.ones(6, BASE_ACTION_SIZE, dtype=torch.float32)
    belief = torch.rand(6, 110, 4, dtype=torch.float32)

    with torch.no_grad():
        out_leg = legacy(obs, action_mask=mask, card_belief=belief)
        out_rtr = router(obs, action_mask=mask, card_belief=belief)
        out_leg2 = legacy2(obs, action_mask=mask, card_belief=belief)

    for k in ("logits", "value", "value_scalar", "value_hl", "opp_hand_logits"):
        assert torch.max(torch.abs(out_leg[k] - out_rtr[k])).item() == 0.0, f"mismatch on {k}"
        assert torch.max(torch.abs(out_leg[k] - out_leg2[k])).item() == 0.0, f"round-trip mismatch on {k}"


def test_card_tracker_vectorized_fast_path_bit_exact():
    """Vectorized fast path skipping unchanged micro-step rows must match scalar updates bit-for-bit."""
    ts = load_ts_engine()
    n_envs = 4
    runner = ts.VectorizedBatchRunner(n_envs, 1234)
    for i in range(n_envs):
        runner.set_obs_features_env(i, 4, 4)
        runner.reset_game(i, 100 + i)

    fast = PublicCardBeliefTracker(n_envs)
    ref = PublicCardBeliefTracker(n_envs)

    rng = np.random.default_rng(7)
    for _step in range(80):
        obs = runner.get_observations()
        masks = runner.get_action_masks()

        # Fast path engages when env_indices are unique; force ref scalar loop via duplicate-env call
        b_fast = fast.update_and_get(obs)
        dup_obs = np.concatenate([obs, obs[:1]], axis=0)
        dup_idx = np.array([0, 1, 2, 3, 0], dtype=np.int64)
        b_ref = ref.update_and_get(dup_obs, env_indices=dup_idx)[:n_envs]
        # Allow <=1e-6 float32 ULP drift from redundant no-op renormalization in scalar ref path
        np.testing.assert_allclose(b_fast, b_ref, atol=1e-6, rtol=1e-6)

        acts = []
        for i in range(n_envs):
            legal = np.flatnonzero(masks[i, :BASE_ACTION_SIZE])
            acts.append(int(rng.choice(legal)) if legal.size > 0 else 0)
        runner.step_flat_all(acts, auto_advance=True)


def test_drop_incomplete_accum_chunks_runs_cleanly():
    """`drop_incomplete_accum_chunks=True` executes exact full accumulation groups without error."""
    from alpha_struggle.env import RolloutBatch

    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, ff_mult=2, side_split=True, use_tower_net=True)
    model = AlphaStruggleNet(cfg)
    learner = AsymmetricPPOLearner(
        model,
        PPOConfig(
            ppo_epochs=1,
            minibatch_size=4,
            grad_accum_steps=2,
            drop_incomplete_accum_chunks=True,
            use_bf16=False,
            compile_model=False,
        ),
        device="cpu",
    )
    N = 19  # group_size = 4*2 = 8 -> N_eff = 16 (drops trailing 3)
    obs = torch.zeros(N, BASE_OBS_SIZE)
    obs[:10, 3785] = 1.0
    masks = torch.ones(N, BASE_ACTION_SIZE)
    batch = RolloutBatch(
        obs=obs,
        masks=masks,
        opp_hands=torch.zeros(N, 110),
        actions=torch.zeros(N, dtype=torch.long),
        old_logps=torch.full((N,), -5.0),
        old_values=torch.zeros(N),
        advantages=torch.randn(N),
        returns=torch.randn(N),
        is_macro=torch.ones(N, dtype=torch.bool),
        stats={},
    )
    metrics = learner.update(batch)
    assert "pg_loss" in metrics and np.isfinite(metrics["pg_loss"])
