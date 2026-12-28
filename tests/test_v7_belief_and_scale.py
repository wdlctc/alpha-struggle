"""Unit & integration tests for AlphaStruggle v7: PublicCardBeliefTracker, per-card opp-hand head,
scaled 37M architecture, entropy annealing, and full PPO + Saved-State Practice belief plumbing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from alpha_struggle.card_tracker import CARD_BELIEF_DIM, PublicCardBeliefTracker
from alpha_struggle.env import VectorizedSelfPlayCollector
from alpha_struggle.features import BASE_OBS_SIZE, CARD_FEAT_DIM, CARD_SLICE, GLOBAL_SLICE, SLOT_DECK_OR_HIDDEN, SLOT_DISCARD, SLOT_KNOWN_OPP_HAND, SLOT_NOT_IN_GAME
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig
from alpha_struggle.practice import SavedStatePracticePool


def _make_obs(
    turn: int,
    is_us: bool,
    opp_hand_cnt: int,
    hidden_ids: list[int],
    discard_ids: list[int] | None = None,
    known_opp_ids: list[int] | None = None,
    not_in_game_ids: list[int] | None = None,
) -> np.ndarray:
    obs = np.zeros((1, BASE_OBS_SIZE), dtype=np.float32)
    cards = obs[:, CARD_SLICE].reshape(1, 110, CARD_FEAT_DIM)
    for c in hidden_ids:
        cards[0, c, SLOT_DECK_OR_HIDDEN] = 1.0
    for c in (discard_ids or []):
        cards[0, c, SLOT_DISCARD] = 1.0
    for c in (known_opp_ids or []):
        cards[0, c, SLOT_KNOWN_OPP_HAND] = 1.0
    for c in (not_in_game_ids or []):
        cards[0, c, SLOT_NOT_IN_GAME] = 1.0
    glob = obs[:, GLOBAL_SLICE]
    glob[0, 6] = turn / 10.0
    glob[0, 61] = 1.0 if is_us else 0.0
    glob[0, 70] = opp_hand_cnt / 10.0
    return obs


def test_public_card_tracker_era_transition_and_reshuffle():
    tr = PublicCardBeliefTracker(1)

    # Turn 3 end: 10 old hidden cards, opp has 2 unknown held cards; 20 cards in NOT_IN_GAME (Mid War)
    old_h = list(range(10, 20))
    mid_cards = list(range(40, 60))
    o1 = _make_obs(turn=3, is_us=True, opp_hand_cnt=2, hidden_ids=old_h, not_in_game_ids=mid_cards)
    b1 = tr.update_and_get(o1)
    assert b1.shape == (1, 110, CARD_BELIEF_DIM)
    assert np.isclose(b1[0, old_h, 0].sum(), 2.0, atol=1e-4)

    # Turn 4 Mid War deal (NO reshuffle): 20 new Mid War cards enter hidden, opp hand grows 2 -> 9
    o2 = _make_obs(turn=4, is_us=True, opp_hand_cnt=9, hidden_ids=old_h + mid_cards)
    b2 = tr.update_and_get(o2)
    assert np.isclose(b2[0, old_h + mid_cards, 0].sum(), 9.0, atol=1e-3)
    # Old surviving cards MUST have strictly higher posterior than newly arrived Mid War cards!
    p_old = float(b2[0, old_h[0], 0])
    p_new = float(b2[0, mid_cards[0], 0])
    assert p_old > p_new + 0.10, f"Expected p_old ({p_old}) > p_new ({p_new})"
    assert b2[0, mid_cards[0], 3] == 1.0  # is_new_era_arrival
    assert b2[0, old_h[0], 1] > 0.0       # unseen_turns incremented

    # Reshuffle transition: 10 cards in discard flush back into hidden; C++ reveals old hand into KNOWN_OPP_HAND
    disc = list(range(70, 80))
    o3 = _make_obs(turn=6, is_us=True, opp_hand_cnt=2, hidden_ids=old_h[:4], discard_ids=disc)
    _ = tr.update_and_get(o3)
    o4 = _make_obs(turn=7, is_us=True, opp_hand_cnt=9, hidden_ids=disc, known_opp_ids=old_h[:4])
    b4 = tr.update_and_get(o4)
    # Known opp cards get p=1.0; freshly reshuffled cards get uniform (9-4)/10 = 0.5 and fresh_reshuffle=1
    assert np.allclose(b4[0, old_h[:4], 0], 1.0)
    assert np.allclose(b4[0, disc, 0], 0.5, atol=1e-4)
    assert np.allclose(b4[0, disc, 2], 1.0)


def test_v7_model_per_card_opp_hand_and_scaled_config():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "cluster_7gpu_v7_scaled.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    mcfg = ModelConfig(**raw["model"])
    net = AlphaStruggleNet(mcfg)
    total_params = sum(p.numel() for p in net.parameters())
    assert total_params > 30_000_000, f"Expected >30M scaled v7 params, got {total_params:,}"

    # Fast small-width smoke test with all v7 flags enabled
    small_cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=24,
        side_split=True, use_card_defcon_features=True, use_card_event_status=True,
        use_card_belief=True, use_per_card_opp_hand_head=True,
    )
    m = AlphaStruggleNet(small_cfg)
    obs = torch.rand(4, BASE_OBS_SIZE)
    obs[:, GLOBAL_SLICE.start + 61] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    mask = torch.ones(4, 220, dtype=torch.uint8)
    opp_h = torch.zeros(4, 110, dtype=torch.uint8)
    belief = torch.rand(4, 110, CARD_BELIEF_DIM)
    out = m(obs, action_mask=mask, opp_true_hand=opp_h, card_belief=belief)
    assert out["logits"].shape == (4, 220)
    assert out["opp_hand_logits"].shape == (4, 110)
    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["opp_hand_logits"]).all()


def test_v7_collector_and_ppo_smoke_with_belief_and_entropy_anneal():
    mcfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=20,
        side_split=True, use_card_defcon_features=True, use_card_event_status=True,
        use_card_belief=True, use_per_card_opp_hand_head=True,
    )
    pcfg = PPOConfig(
        minibatch_size=32, ppo_epochs=1, use_bf16=False,
        ent_coef_macro=0.025, ent_coef_micro=0.008,
        ent_anneal_start_update=0, ent_anneal_end_update=2, ent_min_scale=0.4,
    )
    model = AlphaStruggleNet(mcfg)
    learner = AsymmetricPPOLearner(model, pcfg, device="cpu")
    pool_p = SavedStatePracticePool(capacity_per_category=16, min_ready_size=2, seed=42)
    col = VectorizedSelfPlayCollector(
        num_envs=4, base_seed=42, self_play_ratio=1.0, obs_features=4,
        two_timescale_gae=True, practice_ratio=0.25, practice_pool=pool_p,
        use_privileged_critic=True, use_card_belief=True, device="cpu",
    )
    batch = col.collect(learner.infer_model, target_decisions=64)
    assert batch.card_belief is not None
    assert batch.card_belief.shape == (batch.actions.shape[0], 110, CARD_BELIEF_DIM)
    metrics = learner.update(batch)
    assert np.isfinite(metrics["aux_loss"])
    assert np.isfinite(metrics["pg_loss"])
