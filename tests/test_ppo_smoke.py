"""End-to-end smoke test: Rollout -> Asymmetric PPO + Muon + EMA -> PFSP -> Checkpoint -> HeuristicBot Eval."""

from __future__ import annotations

from pathlib import Path

import torch

from alpha_struggle.env import VectorizedSelfPlayCollector
from alpha_struggle.eval import evaluate_against_opponent
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.pfsp import PFSPOpponentPool
from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig


def test_end_to_end_training_and_heuristic_eval(tmp_path: Path) -> None:
    torch.manual_seed(0)
    mcfg = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ff_mult=2,
        max_attended_cards=24,
        hl_bins=32,
    )
    pcfg = PPOConfig(
        ppo_epochs=2,
        minibatch_size=128,
        use_muon=True,
        use_bf16=False,
    )
    model = AlphaStruggleNet(mcfg)
    learner = AsymmetricPPOLearner(model, pcfg, device="cpu")
    collector = VectorizedSelfPlayCollector(
        num_envs=8,
        base_seed=101,
        self_play_ratio=0.5,
        device="cpu",
    )
    pool = PFSPOpponentPool(max_size=4, seed=101)
    pool.add_checkpoint(learner.raw_model.state_dict(), update_step=0)

    for step in range(2):
        batch = collector.collect(learner.raw_model, target_decisions=256, pool=pool)
        assert batch.actions.shape[0] >= 256
        assert batch.obs.shape[1] == 3824
        assert batch.opp_hands.shape[1] == 110
        metrics = learner.update(batch)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
        if step == 0:
            pool.add_checkpoint(learner.raw_model.state_dict(), update_step=learner.update_count)

    # Save & reload checkpoint
    ckpt = tmp_path / "test_ckpt.pt"
    learner.save_checkpoint(str(ckpt))
    learner2 = AsymmetricPPOLearner(AlphaStruggleNet(mcfg), pcfg, device="cpu")
    learner2.load_checkpoint(str(ckpt))
    assert learner2.update_count == 2

    # Evaluate against DeepStruggle HeuristicBot on 1 paired seed (2 games: US + USSR)
    with learner2.ema.apply_to(learner2.raw_model):
        ev = evaluate_against_opponent(
            learner2.raw_model,
            opponent="heuristic",
            num_seed_pairs=1,
            seed_offset=910_000,
            device="cpu",
            greedy=True,
        )
    assert ev.games == 2
    assert 0.0 <= ev.win_rate <= 1.0
    assert ev.mean_end_turn >= 1.0
