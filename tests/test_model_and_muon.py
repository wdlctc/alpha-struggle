"""Unit tests for AlphaStruggleNet (Entity Transformer, Asymmetric Critic, Muon, EMA)."""

from __future__ import annotations

import numpy as np
import torch

from alpha_struggle.ema import ModelEMA
from alpha_struggle.engine_loader import load_ts_engine
from alpha_struggle.features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.muon import HybridMuonAdam, newton_schulz_orthogonalize


def _sample_real_batch(batch_size: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ts = load_ts_engine()
    runner = ts.VectorizedBatchRunner(batch_size, 7)
    obs = torch.from_numpy(runner.get_observations()[:, :BASE_OBS_SIZE].copy())
    masks = torch.from_numpy(runner.get_action_masks()[:, :BASE_ACTION_SIZE].copy())
    choices = np.zeros(batch_size, dtype=np.uint8)
    opp_hands = np.zeros((batch_size, 110), dtype=np.uint8)
    runner.get_opponent_targets_into(choices, opp_hands)
    return obs, masks, torch.from_numpy(opp_hands)


def test_asymmetric_critic_strict_zero_leakage_to_policy() -> None:
    """Policy logits MUST be bit-for-bit invariant to privileged opponent hand inputs."""
    obs, masks, opp_h1 = _sample_real_batch(4)
    opp_h2 = torch.zeros_like(opp_h1)
    opp_h2[:, :10] = 1

    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ff_mult=2, priv_dropout=0.0)
    net = AlphaStruggleNet(cfg)
    net.eval()

    with torch.no_grad():
        out_none = net(obs, action_mask=masks, opp_true_hand=None)
        out_h1 = net(obs, action_mask=masks, opp_true_hand=opp_h1)
        out_h2 = net(obs, action_mask=masks, opp_true_hand=opp_h2)

    assert torch.equal(out_none["logits"], out_h1["logits"])
    assert torch.equal(out_h1["logits"], out_h2["logits"])

    # Verify zero gradient from policy logits into any priv_* parameter
    net.train()
    net.zero_grad()
    out = net(obs, action_mask=masks, opp_true_hand=opp_h1)
    legal_logits = out["logits"].masked_fill(masks <= 0, 0.0)
    legal_logits.sum().backward()
    for name, p in net.named_parameters():
        if name.startswith("priv_"):
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak into {name}!"


def test_legal_masking_and_recycling_and_ablations() -> None:
    obs, masks, opp_h = _sample_real_batch(4)

    for kwargs in (
        {"recycle": True},
        {"use_consequences": False},
        {"use_entity_identities": False},
        {"separate_macro_micro": False, "use_hl_gauss": False},
    ):
        cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ff_mult=2, **kwargs)
        net = AlphaStruggleNet(cfg)
        out = net(obs, action_mask=masks, opp_true_hand=opp_h)
        assert out["logits"].shape == (4, BASE_ACTION_SIZE)
        assert out["value"].shape == (4,)
        assert torch.isfinite(out["value"]).all()
        # Masked actions must have -1e9 logit
        illegal = masks == 0
        assert torch.all(out["logits"][illegal] <= -1e8)
        # Backward must succeed cleanly
        loss = out["logits"].masked_fill(illegal, 0.0).mean() + out["value"].mean()
        loss.backward()


def test_muon_newton_schulz_and_hybrid_optimizer_and_ema() -> None:
    g = torch.randn(3, 64, 64)
    orth = newton_schulz_orthogonalize(g, steps=5)
    # Check singular values are compressed tightly near 1 (quintic NS maps bulk to ~0.7-1.15)
    sv = torch.linalg.svdvals(orth)
    assert float(sv.median().item()) > 0.7 and float(sv.max().item()) < 1.3

    obs, masks, opp_h = _sample_real_batch(4)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ff_mult=2)
    net = AlphaStruggleNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, use_muon=True)
    ema = ModelEMA(net, decay=0.9)

    total_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert opt.muon_param_count > 0
    assert opt.adam_param_count > 0
    assert opt.muon_param_count + opt.adam_param_count == total_trainable

    before = net.encoder.layers[0].linear1.weight.detach().clone()
    out = net(obs, action_mask=masks, opp_true_hand=opp_h)
    loss = out["logits"].masked_fill(masks == 0, 0.0).mean() + out["value"].pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    after = net.encoder.layers[0].linear1.weight.detach().clone()
    assert not torch.allclose(before, after)

    ema.update(net)
    with ema.apply_to(net):
        ema_w = net.encoder.layers[0].linear1.weight.detach().clone()
        assert not torch.allclose(ema_w, after)
    # Restored after context manager
    assert torch.allclose(net.encoder.layers[0].linear1.weight.detach(), after)


def test_side_split_warm_start_isolation_and_muon() -> None:
    """Verify v3 US/USSR side_split: exact 2x params, bit-exact warm-start, strict gradient isolation, and Muon."""
    obs, masks, opp_h = _sample_real_batch(4)
    # Force a mixed batch: rows 0, 2 -> US (global[61] == 1.0); rows 1, 3 -> USSR (global[61] == 0.0)
    obs = obs.clone()
    obs[0, 3724 + 61] = 1.0
    obs[1, 3724 + 61] = 0.0
    obs[2, 3724 + 61] = 1.0
    obs[3, 3724 + 61] = 0.0

    base_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ff_mult=2, side_split=False)
    split_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ff_mult=2, side_split=True)
    shared = AlphaStruggleNet(base_cfg).eval()
    split = AlphaStruggleNet(split_cfg).eval()

    n_shared = sum(p.numel() for p in shared.parameters())
    n_split = sum(p.numel() for p in split.parameters())
    assert n_split == 2 * n_shared

    # 1. Warm-start shared -> side_split must produce identical outputs on mixed US+USSR batch
    expanded = split.load_weights_from_shared(shared.state_dict())
    assert expanded is True
    with torch.no_grad():
        out_shared = shared(obs, action_mask=masks, opp_true_hand=opp_h)
        out_split = split(obs, action_mask=masks, opp_true_hand=opp_h)
    assert torch.allclose(out_shared["logits"], out_split["logits"], atol=1e-5)
    assert torch.allclose(out_shared["value"], out_split["value"], atol=1e-5)

    # 2. Strict Asymmetric Critic zero-leakage still holds on side_split
    opp_h_alt = torch.ones_like(opp_h) - opp_h
    with torch.no_grad():
        out_a = split(obs, action_mask=masks, opp_true_hand=opp_h)
        out_b = split(obs, action_mask=masks, opp_true_hand=opp_h_alt)
    assert torch.equal(out_a["logits"], out_b["logits"])

    # 3. Strict gradient isolation: US-only loss must produce 0 grad on USSR tower (and still touch for DDP)
    split.train()
    split.zero_grad()
    us_only_obs = obs[[0, 2]]
    us_only_masks = masks[[0, 2]]
    out_us = split(us_only_obs, action_mask=us_only_masks, opp_true_hand=opp_h[[0, 2]])
    loss_us = out_us["logits"].masked_fill(us_only_masks == 0, 0.0).mean() + out_us["value_scalar"].mean()
    loss_us.backward()
    us_grad_norm = sum(
        p.grad.abs().sum().item()
        for n, p in split.named_parameters()
        if not n.startswith("ussr_net.") and p.grad is not None
    )
    ussr_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in split.ussr_net.parameters()
        if p.grad is not None
    )
    assert us_grad_norm > 0.0
    assert ussr_grad_norm == 0.0
    # Every USSR param must still have a (zero) grad tensor for DDP allreduce safety
    assert all(p.grad is not None for p in split.ussr_net.parameters())

    # 4. Muon + AdamW cleanly covers 100% of trainable params across BOTH US & USSR towers
    opt = HybridMuonAdam(split, adam_lr=1e-3, muon_lr=1e-3, use_muon=True)
    assert opt.muon_param_count + opt.adam_param_count == n_split
    opt.zero_grad()
    out_mix = split(obs, action_mask=masks, opp_true_hand=opp_h)
    (out_mix["logits"].masked_fill(masks == 0, 0.0).mean() + out_mix["value"].pow(2).mean()).backward()
    opt.step()
