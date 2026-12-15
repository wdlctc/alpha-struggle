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


def test_card_defcon_features_semantics_and_dynamics():
    """Verify 4-dim focused DEFCON-suicide card state (mandatory -1 + indirect traps + DEFCON<=2 dynamics)."""
    from alpha_struggle.content_table import build_static_content_tables
    from alpha_struggle.features import CARD_DEFCON_FEAT_DIM, compute_card_defcon_features

    tables = build_static_content_tables()
    static = torch.from_numpy(tables.card_defcon_static)
    card_ops = torch.from_numpy(tables.card_ops)
    card_side = torch.from_numpy(tables.card_side)

    # Static sanity checks (0-indexed = card_id - 1): ONLY mandatory -1 and classic indirect traps
    assert static.shape == (110, 2)
    assert int(static[:, 0].sum().item()) == 3   # #4, #50, #89
    assert int(static[:, 1].sum().item()) == 7   # #5, #26, #49, #62, #67, #85, #91
    for cid in (4, 50, 89):
        assert static[cid - 1, 0] == 1.0 and static[cid - 1, 1] == 0.0
    for cid in (5, 26, 49, 62, 67, 85, 91):
        assert static[cid - 1, 0] == 0.0 and static[cid - 1, 1] == 1.0
    # Non-target DEFCON cards (e.g. SALT #43, NTB #34, Olympic #20, Junta #47) must be 0
    for cid in (20, 34, 40, 43, 45, 46, 47, 57, 90, 96, 107):
        assert static[cid - 1].sum().item() == 0.0

    # Dynamic DEFCON=2 vs DEFCON=3, US vs USSR perspective checks
    glob = torch.zeros(3, 100, dtype=torch.float32)
    glob[0, 1] = 2.0 / 5.0
    glob[0, 61] = 0.0  # USSR @ DEFCON 2
    glob[1, 1] = 2.0 / 5.0
    glob[1, 61] = 1.0  # US @ DEFCON 2
    glob[2, 1] = 3.0 / 5.0
    glob[2, 61] = 0.0  # USSR @ DEFCON 3

    feat = compute_card_defcon_features(glob, static, card_ops, card_side)
    assert feat.shape == (3, 110, CARD_DEFCON_FEAT_DIM)

    # Row 0 (USSR @ DEFCON 2):
    # - CIA Created (#26, US) & Grain Sales (#67, US): lethal_to_me=1, trap_for_opp=0
    for cid in (5, 26, 67, 85):
        assert feat[0, cid - 1, 2] == 1.0 and feat[0, cid - 1, 3] == 0.0
    # - Lone Gunman (#62, USSR) & Ortega (#91, USSR): lethal_to_me=0, trap_for_opp=1
    for cid in (62, 91):
        assert feat[0, cid - 1, 2] == 0.0 and feat[0, cid - 1, 3] == 1.0
    # - We Will Bury You (#50, USSR): mandatory drop -> lethal_to_me=1, trap_for_opp=1
    assert feat[0, 50 - 1, 2] == 1.0 and feat[0, 50 - 1, 3] == 1.0

    # Row 1 (US @ DEFCON 2):
    # - Lone Gunman (#62, USSR) & Ortega (#91, USSR): lethal_to_me=1, trap_for_opp=0
    for cid in (62, 91):
        assert feat[1, cid - 1, 2] == 1.0 and feat[1, cid - 1, 3] == 0.0
    # - Grain Sales (#67, US) & CIA Created (#26, US): lethal_to_me=0, trap_for_opp=1
    for cid in (5, 26, 67, 85):
        assert feat[1, cid - 1, 2] == 0.0 and feat[1, cid - 1, 3] == 1.0
    # - Duck & Cover (#4, US) & KAL-007 (#89, US): mandatory drop -> lethal_to_me=1, trap_for_opp=1
    for cid in (4, 89):
        assert feat[1, cid - 1, 2] == 1.0 and feat[1, cid - 1, 3] == 1.0

    # Row 2 (USSR @ DEFCON 3): all DEFCON<=2 dynamic flags must be 0
    assert feat[2, :, 2:].sum().item() == 0.0


def test_v4_defcon_warm_start_zero_leakage_and_grads():
    """Verify bit-exact v3->v4 warm-start, zero Actor leakage, and gradient flow into DEFCON projections."""
    torch.manual_seed(11)
    v3_cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=16,
        hl_bins=32, priv_dropout=0.0, side_split=True, use_card_defcon_features=False,
    )
    v4_cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=16,
        hl_bins=32, priv_dropout=0.0, side_split=True, use_card_defcon_features=True,
    )
    v3 = AlphaStruggleNet(v3_cfg)
    v4 = AlphaStruggleNet(v4_cfg)

    # 1. Warm-start v4 from v3 state_dict -> zero-init DEFCON projections guarantee bit-exact parity at step 0
    expanded = v4.load_weights_from_shared(v3.state_dict())
    assert expanded is False
    v3.eval()
    v4.eval()

    obs, masks, opp_h = _sample_real_batch(4)
    obs[:, 3724 + 1] = 2.0 / 5.0  # Force DEFCON=2 so dynamic DEFCON features are active
    obs[0, 3724 + 61] = 1.0
    obs[1, 3724 + 61] = 0.0
    obs[2, 3724 + 61] = 1.0
    obs[3, 3724 + 61] = 0.0

    with torch.no_grad():
        o3 = v3(obs, action_mask=masks, opp_true_hand=opp_h)
        o4 = v4(obs, action_mask=masks, opp_true_hand=opp_h)
    assert torch.allclose(o3["logits"], o4["logits"], atol=1e-6)
    assert torch.allclose(o3["value"], o4["value"], atol=1e-6)

    # 2. Strict zero Actor leakage even after card_defcon_proj and priv_defcon_proj are non-zero
    with torch.no_grad():
        v4.card_defcon_proj.weight.normal_(0.0, 0.1)
        v4.priv_defcon_proj.weight.normal_(0.0, 0.1)
        v4.ussr_net.card_defcon_proj.weight.normal_(0.0, 0.1)
        v4.ussr_net.priv_defcon_proj.weight.normal_(0.0, 0.1)
    opp_h_alt = torch.ones_like(opp_h) - opp_h
    with torch.no_grad():
        oa = v4(obs, action_mask=masks, opp_true_hand=opp_h)
        ob = v4(obs, action_mask=masks, opp_true_hand=opp_h_alt)
    assert torch.equal(oa["logits"], ob["logits"])

    # 3. Gradients flow cleanly into both US and USSR card_defcon_proj & priv_defcon_proj, and HybridMuonAdam covers all params
    v4.train()
    opt = HybridMuonAdam(v4, adam_lr=1e-3, muon_lr=1e-3, use_muon=True)
    assert opt.muon_param_count + opt.adam_param_count == sum(p.numel() for p in v4.parameters())
    opt.zero_grad()
    out = v4(obs, action_mask=masks, opp_true_hand=opp_h)
    loss = out["logits"].masked_fill(masks == 0, 0.0).mean() + out["value"].pow(2).mean()
    loss.backward()
    for mod in (v4, v4.ussr_net):
        assert mod.card_defcon_proj.weight.grad is not None
        assert mod.card_defcon_proj.weight.grad.abs().sum().item() > 0.0
        assert mod.priv_defcon_proj.weight.grad is not None
    opt.step()


def test_card_event_status_cancellations_preconditions_and_v5_model():
    """Verify exact C++ engine cancellation, prerequisite, safe-for-Ops, and bonus rules + v5 model."""
    from alpha_struggle.content_table import build_static_content_tables
    from alpha_struggle.features import CARD_EVENT_STATUS_DIM, SLOT_MY_HAND, compute_card_event_status

    tables = build_static_content_tables()
    card_side = torch.from_numpy(tables.card_side)
    card_is_scoring = torch.from_numpy(tables.card_is_scoring)

    # Row 0: US @ Early War Turn 3 AR, nothing canceled/played, tied space, DEFCON=3, no ME/UK/BG lead
    # Row 1: US @ Late War Turn 9 AR, Camp David + Iron Lady + AWACS + North Sea Oil + Tear Down + Evil Empire +
    #        Marshall + JP2 + Reformer + NATO + IHC played, US leads Space/BGs, controls UK+SK+Iran+Canada, DEFCON=2,
    #        holds a USSR non-scoring card (#7) -> UN Intervention unlocked!
    board = torch.zeros(2, 84, 26, dtype=torch.float32)
    cards = torch.zeros(2, 110, 14, dtype=torch.float32)
    glob = torch.zeros(2, 100, dtype=torch.float32)

    # Row 0
    glob[0, 1] = 3.0 / 5.0
    glob[0, 6] = 3.0 / 10.0
    glob[0, 8] = 1.0          # phasing = US
    glob[0, 9] = 2.0 / 6.0    # ACTION_ROUND
    glob[0, 61] = 1.0         # I_AM_US

    # Row 1
    glob[1, 1] = 2.0 / 5.0    # DEFCON = 2
    glob[1, 4] = 3.0 / 8.0    # US space = 3
    glob[1, 5] = 1.0 / 8.0    # USSR space = 1 -> US leads space (Star Wars OK, One Small Step blocked)
    glob[1, 6] = 9.0 / 10.0   # Turn 9 -> Late War (Cambridge Five canceled)
    glob[1, 8] = -1.0         # phasing = USSR (Defectors not blocked)
    glob[1, 9] = 2.0 / 6.0    # ACTION_ROUND
    glob[1, 61] = 1.0         # I_AM_US
    for bit in (0, 3, 24, 25, 26, 28, 30, 32, 35, 36, 38):
        glob[1, 12 + bit] = 1.0
    board[1, [0, 1, 25, 44], 5] = 1.0   # US controls Canada, UK, Iran (ME BG), South Korea
    board[1, 25, 4] = 1.0               # Iran is BG -> US leads BGs (1 > 0)
    cards[1, 7 - 1, SLOT_MY_HAND] = 1.0 # US holds #7 (USSR non-scoring) -> UN Intervention OK

    st = compute_card_event_status(board, cards, glob, card_side, card_is_scoring)
    assert st.shape == (2, 110, CARD_EVENT_STATUS_DIM)

    # Row 0 checks: preconditions blocked & nothing canceled except China Card (#6)
    assert st[0, 6 - 1, 0] == 1.0
    for cid in (7, 13, 55, 56, 59, 61, 104):
        assert st[0, cid - 1, 0] == 0.0 and st[0, cid - 1, 2] == 0.0
    for cid in (21, 32, 48, 80, 85, 100, 101, 103, 105, 108):
        assert st[0, cid - 1, 1] == 1.0  # blocked

    # Row 1 checks: all 7 USSR/LateWar events canceled -> opp_event_safe_for_ops=1 for all USSR canceled cards!
    for cid in (7, 13, 55, 56, 59, 61, 104):
        assert st[1, cid - 1, 0] == 1.0
        assert st[1, cid - 1, 2] == 1.0  # all 7 are USSR-associated -> safe free Ops for US!
    # Preconditions now SATISFIED on Row 1 (except One Small Step #80 since US leads space)
    for cid in (21, 32, 48, 85, 100, 101, 103, 105, 108):
        assert st[1, cid - 1, 1] == 0.0 and st[1, cid - 1, 3] == 1.0
    assert st[1, 80 - 1, 1] == 1.0 and st[1, 80 - 1, 3] == 0.0
    # Conditional bonuses live on Row 1
    for cid in (89, 90, 92, 105, 106):
        assert st[1, cid - 1, 3] == 1.0

    # End-to-end v5 model check (both DEFCON + event_status enabled, side_split=True, zero leakage, full grads)
    torch.manual_seed(17)
    v5_cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=16,
        hl_bins=32, priv_dropout=0.0, side_split=True,
        use_card_defcon_features=True, use_card_event_status=True,
    )
    v5 = AlphaStruggleNet(v5_cfg)
    with torch.no_grad():
        for mod in (v5, v5.ussr_net):
            mod.card_event_status_proj.weight.normal_(0.0, 0.1)
            mod.priv_event_status_proj.weight.normal_(0.0, 0.1)

    obs, masks, opp_h = _sample_real_batch(4)
    obs[0, 3724 + 61] = 1.0
    obs[1, 3724 + 61] = 0.0
    obs[2, 3724 + 61] = 1.0
    obs[3, 3724 + 61] = 0.0
    v5.eval()
    with torch.no_grad():
        oa = v5(obs, action_mask=masks, opp_true_hand=opp_h)
        ob = v5(obs, action_mask=masks, opp_true_hand=torch.ones_like(opp_h) - opp_h)
    assert torch.equal(oa["logits"], ob["logits"])

    v5.train()
    opt = HybridMuonAdam(v5, adam_lr=1e-3, muon_lr=1e-3, use_muon=True)
    assert opt.muon_param_count + opt.adam_param_count == sum(p.numel() for p in v5.parameters())
    opt.zero_grad()
    out = v5(obs, action_mask=masks, opp_true_hand=opp_h)
    (out["logits"].masked_fill(masks == 0, 0.0).mean() + out["value"].pow(2).mean()).backward()
    for mod in (v5, v5.ussr_net):
        assert mod.card_event_status_proj.weight.grad is not None
        assert mod.card_event_status_proj.weight.grad.abs().sum().item() > 0.0
        assert mod.priv_event_status_proj.weight.grad is not None
    opt.step()
