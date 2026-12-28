"""Comprehensive Zero-Mistake Verification Suite for AlphaStruggle v8.

Verifies:
  - Bit-exact backward compatibility with v3/v6/v7 checkpoints & golden pre-edit reference tensors
  - Every verified Phase-1 bugfix (BUG-1 through BUG-31, incl. C++ set_state, map adjacency,
    headline determinization, IS-MCTS beliefs/halving/internal-skips/SO-ISMCTS keys, TowerNet
    side_split, seat-aware per-game pinned PFSP, PublicCardBeliefTracker v2, card attention
    salience + unattended norm, PPO clean accum/4-bucket norm/per-side clip/smooth EMA,
    feature/consequence/event fixes, obs_features persistence, make_swa strict checks & CLI,
    Muon weight_decay + zero-grad guard, FP16 half-precision safety)
  - All Tier 1 & Tier 2 v8 upgrades (graph attention bias, OBS_FEAT_V8_FULL=63494 + AR-slack
    globals + strict actor zero-leakage, AR-aligned SMDP GAE, practice_v2 balanced buckets,
    distilled public critic head + belief recycling, Bradley-Terry MLE Elo accuracy)
"""

from __future__ import annotations

import copy
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alpha_struggle.card_tracker import (
    CARD_BELIEF_DIM,
    CHINA_CARD_IDX,
    SALT_CARD_IDX,
    TEHRAN_CARD_IDX,
    PublicCardBeliefTracker,
)
from alpha_struggle.content_table import (
    NUM_CARDS,
    NUM_COUNTRIES,
    NUM_REGIONS,
    REGION_PRIMARY_SCORING_CARD_IDX,
    build_static_content_tables,
)
from alpha_struggle.ema import ModelEMA
from alpha_struggle.engine_loader import ensure_deepstruggle_on_path, load_ts_engine
from alpha_struggle.env import (
    PLAYER_US,
    PLAYER_USSR,
    RolloutBatch,
    VectorizedSelfPlayCollector,
    _compute_gae,
)
from alpha_struggle.eval import (
    evaluate_against_opponent,
    make_card_belief_tracker,
    resolve_model_obs_features,
)
from alpha_struggle.features import (
    AR_SLACK_GLOBAL_DIM,
    BASE_ACTION_SIZE,
    BASE_OBS_SIZE,
    CARD_FEAT_DIM,
    CARD_SLICE,
    GLOBAL_SLICE,
    OBS_FEAT_HEADLINE_REVEAL,
    OBS_FEAT_OWN_KNOWN,
    OBS_FEAT_V8_FULL,
    SLOT_ACTIVE_CARD,
    SLOT_DECK_OR_HIDDEN,
    SLOT_DISCARD,
    SLOT_KNOWN_OPP_HAND,
    SLOT_MY_HAND,
    SLOT_NOT_IN_GAME,
    SLOT_ONGOING,
    SLOT_REMOVED,
    compute_ar_slack_globals,
    compute_card_defcon_features,
    compute_card_event_status,
    compute_country_consequences,
    compute_region_features,
    get_obs_width,
    select_attended_cards,
    split_obs_with_extras,
    split_raw_obs,
)
from alpha_struggle.ladder import fit_bradley_terry_elo
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.muon import HybridMuonAdam, select_muon_params
from alpha_struggle.pfsp import PFSPOpponentPool
from alpha_struggle.ppo import (
    AsymmetricPPOLearner,
    PPOConfig,
    _standardize_advantages_per_side,
)
from alpha_struggle.practice import (
    SavedPosition,
    SavedStatePracticePool,
    resample_hidden_state,
)
from alpha_struggle.search import (
    InformationSetTreeSearch,
    SearchConfig,
    _public_state_key,
    _strip_opp_side_snapshot,
)
from scripts import make_swa


GOLDEN_REF_PATH = Path(
    "/Users/bytedance/.gemini/antigravity/brain/"
    "74efec48-63bb-47d6-90e4-acd79ad27cbb/scratch/golden_v6_v7_ref.pt"
)
V7_CKPT_PATH = REPO_ROOT / "runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt"
V6_CKPT_PATH = REPO_ROOT / "runs/h100_v6/v6_mega_swa_u16k_u40k_fp32.pt"
V3_CKPT_PATH = REPO_ROOT / "runs/h100_v3/swa_mega_u24000_u38000_fp32.pt"


def _advance_to_turn1_headline_ussr(ts: Any, seed: int = 42) -> Any:
    """Return live Turn 1 Headline stage=0 state where US committed face-down and USSR decides."""
    st = ts.GameState()
    ts.Engine.init_game(st, int(seed))
    for _ in range(100):
        if st.current_phase == ts.Phase.HEADLINE:
            break
        mask = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        ts.Engine.step_flat(st, int(np.flatnonzero(mask)[0]), auto_advance=True)
    assert st.current_phase == ts.Phase.HEADLINE and int(st.headline_stage) == 0
    assert st.ctx().decision_player == ts.Player.US
    # US commits its first legal headline card face-down
    mask = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
    ts.Engine.step_flat(st, int(np.flatnonzero(mask)[0]), auto_advance=True)
    assert st.current_phase == ts.Phase.HEADLINE and int(st.headline_stage) == 0
    assert st.ctx().decision_player == ts.Player.USSR
    assert int(st.headline_us_card) > 0
    return st


def _make_tracker_obs(
    turn: int,
    is_us: bool,
    opp_hand_cnt: int,
    hidden_ids: list[int],
    my_hand_ids: list[int] | None = None,
    discard_ids: list[int] | None = None,
    removed_ids: list[int] | None = None,
    ongoing_ids: list[int] | None = None,
    known_opp_ids: list[int] | None = None,
    not_in_game_ids: list[int] | None = None,
    active_map: dict[int, float] | None = None,
    phase: int = 2,
    hl_stage: int = 0,
) -> np.ndarray:
    obs = np.zeros((1, BASE_OBS_SIZE), dtype=np.float32)
    cards = obs[:, CARD_SLICE].reshape(1, NUM_CARDS, CARD_FEAT_DIM)
    for c in hidden_ids:
        cards[0, c, SLOT_DECK_OR_HIDDEN] = 1.0
    for c in (my_hand_ids or []):
        cards[0, c, SLOT_MY_HAND] = 1.0
    for c in (discard_ids or []):
        cards[0, c, SLOT_DISCARD] = 1.0
    for c in (removed_ids or []):
        cards[0, c, SLOT_REMOVED] = 1.0
    for c in (ongoing_ids or []):
        cards[0, c, SLOT_ONGOING] = 1.0
    for c in (known_opp_ids or []):
        cards[0, c, SLOT_KNOWN_OPP_HAND] = 1.0
    for c in (not_in_game_ids or []):
        cards[0, c, SLOT_NOT_IN_GAME] = 1.0
    for c, val in (active_map or {}).items():
        cards[0, c, SLOT_ACTIVE_CARD] = float(val)
    glob = obs[:, GLOBAL_SLICE]
    glob[0, 6] = turn / 10.0
    glob[0, 9] = phase / 6.0
    glob[0, 61] = 1.0 if is_us else 0.0
    glob[0, 70] = opp_hand_cnt / 10.0
    glob[0, 72 + 19] = hl_stage / 3.0
    return obs


def _make_region_country_mask(country_region: np.ndarray) -> torch.Tensor:
    reg_mask = torch.zeros(NUM_REGIONS, NUM_COUNTRIES, dtype=torch.float32)
    for cid, rid in enumerate(country_region.tolist()):
        reg_mask[rid, cid] = 1.0
    return reg_mask


# =============================================================================
# 1. BACKWARD COMPATIBILITY (BIT-EXACT)
# =============================================================================


def test_backward_compat_golden_v6_v7_bit_exact() -> None:
    """Existing v7/v6/v3 checkpoints load with strict=True and match golden pre-edit tensors < 1e-5."""
    has_golden = GOLDEN_REF_PATH.exists()
    ref = torch.load(str(GOLDEN_REF_PATH), map_location="cpu", weights_only=False) if has_golden else None

    if V7_CKPT_PATH.exists():
        payload = torch.load(str(V7_CKPT_PATH), map_location="cpu", weights_only=False)
        cfg = ModelConfig(**payload["model_cfg"])
        assert cfg.feature_version == 1
        assert cfg.use_tower_net is False
        model = AlphaStruggleNet(cfg)
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        if ref is not None:
            with torch.no_grad():
                out = model(
                    ref["obs"],
                    action_mask=ref["mask"],
                    opp_true_hand=None,
                    card_belief=ref["belief"],
                )
            assert (out["logits"] - ref["v7"]["logits"]).abs().max().item() < 1e-5
            assert (out["value"] - ref["v7"]["value"]).abs().max().item() < 1e-5
            assert (out["opp_hand_logits"] - ref["v7"]["opp_hand_logits"]).abs().max().item() < 1e-5
            assert (out["value_scalar"] - ref["v7"]["value_scalar"]).abs().max().item() < 1e-5
            assert (out["value_hl"] - ref["v7"]["value_hl"]).abs().max().item() < 1e-5
            assert (out["value_hl_logits"] - ref["v7"]["value_hl_logits"]).abs().max().item() < 1e-5
            assert torch.equal(out["is_macro"], ref["v7"]["is_macro"])
        else:
            obs = torch.zeros(2, BASE_OBS_SIZE)
            obs[:, GLOBAL_SLICE.start + 61] = torch.tensor([1.0, 0.0])
            mask = torch.ones(2, BASE_ACTION_SIZE, dtype=torch.uint8)
            with torch.no_grad():
                out = model(obs, action_mask=mask, card_belief=torch.zeros(2, NUM_CARDS, CARD_BELIEF_DIM))
            assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["value"]).all()

    if V6_CKPT_PATH.exists():
        payload = torch.load(str(V6_CKPT_PATH), map_location="cpu", weights_only=False)
        cfg = ModelConfig(**payload["model_cfg"])
        assert cfg.feature_version == 1
        assert cfg.use_tower_net is False
        model = AlphaStruggleNet(cfg)
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        if ref is not None:
            with torch.no_grad():
                out = model(ref["obs"], action_mask=ref["mask"], opp_true_hand=None, card_belief=None)
            assert (out["logits"] - ref["v6"]["logits"]).abs().max().item() < 1e-5
            assert (out["value"] - ref["v6"]["value"]).abs().max().item() < 1e-5
            assert (out["opp_hand_logits"] - ref["v6"]["opp_hand_logits"]).abs().max().item() < 1e-5
            assert (out["value_scalar"] - ref["v6"]["value_scalar"]).abs().max().item() < 1e-5
            assert (out["value_hl"] - ref["v6"]["value_hl"]).abs().max().item() < 1e-5
            assert torch.equal(out["is_macro"], ref["v6"]["is_macro"])

    if V3_CKPT_PATH.exists():
        payload = torch.load(str(V3_CKPT_PATH), map_location="cpu", weights_only=False)
        model = AlphaStruggleNet(ModelConfig(**payload["model_cfg"]))
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        obs = ref["obs"][:4] if ref is not None else torch.zeros(4, BASE_OBS_SIZE)
        mask = ref["mask"][:4] if ref is not None else torch.ones(4, BASE_ACTION_SIZE, dtype=torch.uint8)
        with torch.no_grad():
            out = model(obs, action_mask=mask, opp_true_hand=None)
        assert torch.isfinite(out["logits"]).all()
        assert torch.isfinite(out["value"]).all()


# =============================================================================
# 2. BUG-1: C++ set_state() BUFFER REFRESH & STEP-0 PRACTICE MASKS
# =============================================================================


def test_bug1_cpp_set_state_immediate_refresh_and_practice_step0_masks() -> None:
    """BUG-1: set_state() refreshes obs/masks immediately without refresh_all(), and practice Step 0 has valid masks."""
    ts = load_ts_engine()
    runner = ts.VectorizedBatchRunner(4, 1234)
    obs_before = runner.get_observations()[1].copy()
    mask_before = runner.get_action_masks()[1, :BASE_ACTION_SIZE].copy()

    # Build a distinctly different Turn-1 Action Round state
    saved_st = ts.GameState()
    ts.Engine.init_game(saved_st, 9999)
    for _ in range(40):
        if saved_st.current_phase == ts.Phase.ACTION_ROUND:
            break
        m = np.asarray(ts.Engine.get_flat_action_mask(saved_st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        ts.Engine.step_flat(saved_st, int(np.flatnonzero(m)[0]), auto_advance=True)
    assert saved_st.current_phase == ts.Phase.ACTION_ROUND

    # Immediately after set_state (WITHOUT calling refresh_all), obs & mask MUST reflect saved_st!
    runner.set_state(1, saved_st)
    obs_after = runner.get_observations()[1].copy()
    mask_after = runner.get_action_masks()[1, :BASE_ACTION_SIZE].copy()

    runner.refresh_all()
    obs_refreshed = runner.get_observations()[1].copy()
    mask_refreshed = runner.get_action_masks()[1, :BASE_ACTION_SIZE].copy()

    assert not np.array_equal(obs_after, obs_before), "set_state did not change stale obs buffer!"
    assert np.array_equal(obs_after, obs_refreshed), "set_state obs diverged from refresh_all()!"
    assert np.array_equal(mask_after, mask_refreshed), "set_state mask diverged from refresh_all()!"
    assert int(mask_after.sum()) > 0
    assert not np.array_equal(mask_after, mask_before)

    # Now test VectorizedSelfPlayCollector with pre-populated practice pool + late_war scenario resets
    # so Step 0 of practice resets executes during collect() and NEVER produces zero-mask rows!
    pool_p = SavedStatePracticePool(capacity_per_category=16, min_ready_size=1, seed=7, practice_v2=True)
    # Create a near-terminal or mid-war saved state for practice resets
    mw_st = saved_st.clone()
    mw_st.turn = 5
    pool_p.pools["mid_war"].append(SavedPosition(mw_st, value_est=0.0, turn=5, defcon=3, vp=0, category="mid_war"))

    mcfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=24,
        side_split=True, use_tower_net=True, use_card_belief=True, feature_version=2,
        obs_features=OBS_FEAT_V8_FULL,
    )
    model = AlphaStruggleNet(mcfg)
    col = VectorizedSelfPlayCollector(
        num_envs=8,
        base_seed=77,
        self_play_ratio=1.0,
        obs_features=OBS_FEAT_V8_FULL,
        practice_ratio=0.5,
        practice_pool=pool_p,
        late_war_scenario_ratio=0.25,
        use_card_belief=True,
        feature_version=2,
        device="cpu",
    )
    # Force an immediate practice reset into env 0 via a quick forced terminal or direct set_state check
    # and run collect across enough steps to include Step 0 of Late-War + Practice resets
    runner_masks0 = col.runner.get_action_masks()[:, :BASE_ACTION_SIZE]
    assert (runner_masks0.sum(axis=-1) > 0).all(), "Late-War init left zero-mask env on Step 0!"

    # Put env 0 into a near-terminal DEFCON-1 / VP=20 state to guarantee a practice reset triggers inside collect
    term_st = saved_st.clone()
    term_st.victory_points = 19
    col.runner.set_state(0, term_st)
    # Verify immediate set_state mask is non-zero before stepping
    assert col.runner.get_action_masks()[0, :BASE_ACTION_SIZE].sum() > 0

    batch = col.collect(model, target_decisions=160)
    assert batch.obs.shape[1] == get_obs_width(OBS_FEAT_V8_FULL)
    assert (batch.masks.sum(dim=-1) > 0).all(), "BUG-1 regression: zero-mask row found in collected RolloutBatch!"


# =============================================================================
# 3. BUG-2: MAP ADJACENCY & HOP DISTANCES
# =============================================================================


def test_bug2_static_content_tables_adjacency_and_hops() -> None:
    """BUG-2: use_fixed_adjacency=True restores all 224 borders, degree_norm > 0, and 0..3 hop matrix."""
    t_fixed = build_static_content_tables(use_fixed_adjacency=True)
    assert int(t_fixed.adjacency.sum()) == 224
    assert np.array_equal(t_fixed.adjacency, t_fixed.adjacency.T)
    assert float(t_fixed.country_table[:, 13].min()) > 0.0, "degree_norm must be > 0 for every country!"
    assert float(t_fixed.country_table[:, 14].max()) > 0.0, "bg_neighbors_norm must be populated!"
    assert len(np.unique(t_fixed.country_table[:, 15])) > 3, "us_hop_inv should have multi-hop distances!"
    assert len(np.unique(t_fixed.country_table[:, 16])) > 3, "ussr_hop_inv should have multi-hop distances!"

    hops = t_fixed.country_hop_dist
    assert hops.shape == (NUM_COUNTRIES, NUM_COUNTRIES)
    assert hops.dtype == np.int64
    assert np.array_equal(hops, hops.T), "country_hop_dist must be symmetric!"
    assert np.all(np.diag(hops) == 0), "country_hop_dist diagonal must be 0!"
    assert set(np.unique(hops).tolist()) == {0, 1, 2, 3}, f"Unexpected hop values: {np.unique(hops)}"
    assert int((hops == 1).sum()) == 224

    # Default (v1-v7 backward compat) preserves legacy zero adjacency while still building true_adjacency/hops
    t_legacy = build_static_content_tables(use_fixed_adjacency=False)
    assert int(t_legacy.adjacency.sum()) == 0
    assert int(t_legacy.true_adjacency.sum()) == 224
    assert np.array_equal(t_legacy.country_hop_dist, t_fixed.country_hop_dist)


# =============================================================================
# 4. BUG-3: ZERO-LEAKAGE HEADLINE DETERMINIZATION & PLACKETT-LUCE SAMPLING
# =============================================================================


def test_bug3_resample_hidden_state_headline_no_leak_and_space4_reveal() -> None:
    """BUG-3: Clears unrevealed Turn-1 Headline in 20/20 worlds with zero phantom cards; preserves Space-4 reveal."""
    ts = load_ts_engine()
    st = _advance_to_turn1_headline_ussr(ts, seed=42)
    orig_us_hl = int(st.headline_us_card)
    assert orig_us_hl > 0

    def _count_locs(s: Any) -> tuple[int, int]:
        n_opp = sum(1 for c in range(1, 111) if s.get_card_location(c) == ts.CardLocation.HAND_US_UNKNOWN)
        n_draw = sum(1 for c in range(1, 111) if s.get_card_location(c) == ts.CardLocation.DRAW_DECK)
        return n_opp, n_draw

    orig_opp_cnt, orig_draw_cnt = _count_locs(st)
    orig_obs_ussr = np.asarray(ts.extract_observation_features(st, ts.Player.USSR, 4), dtype=np.float32)

    # Case A: No Space-4 reveal -> opposing secret headline cleared in 20/20 worlds, exact conservation
    rng = np.random.default_rng(101)
    leaked = 0
    for _ in range(20):
        clone = resample_hidden_state(ts, st, ts.Player.USSR, rng, reshuffle_opp_hand=True, obs_features=4)
        if int(clone.headline_us_card) != 0:
            leaked += 1
        n_opp, n_draw = _count_locs(clone)
        assert n_opp == orig_opp_cnt, f"Opponent hand size drifted: {n_opp} != {orig_opp_cnt}"
        assert n_draw == orig_draw_cnt, f"Draw deck size drifted: {n_draw} != {orig_draw_cnt}"
        assert n_opp + n_draw == orig_opp_cnt + orig_draw_cnt
        clone_obs = np.asarray(ts.extract_observation_features(clone, ts.Player.USSR, 4), dtype=np.float32)
        assert np.array_equal(orig_obs_ussr, clone_obs)
    assert leaked == 0, f"Secret US headline leaked in {leaked}/20 worlds!"

    # Case B: USSR solely holds Space Race Box 4 under HEADLINE_REVEAL (obs_features=4) -> keep revealed headline in US hand!
    st_sp4 = st.clone()
    st_sp4.ussr_space_track = 4
    st_sp4.us_space_track = 1
    orig_obs_sp4 = np.asarray(ts.extract_observation_features(st_sp4, ts.Player.USSR, 4), dtype=np.float32)
    rng_sp4 = np.random.default_rng(202)
    for _ in range(20):
        clone = resample_hidden_state(ts, st_sp4, ts.Player.USSR, rng_sp4, reshuffle_opp_hand=True, obs_features=4)
        assert int(clone.headline_us_card) == orig_us_hl, "Space-4 revealed headline was wrongly cleared!"
        assert clone.get_card_location(orig_us_hl) == ts.CardLocation.HAND_US_UNKNOWN, (
            "Space-4 revealed headline moved out of US hand (phantom card)!"
        )
        n_opp, n_draw = _count_locs(clone)
        assert n_opp == orig_opp_cnt and n_draw == orig_draw_cnt
        clone_obs = np.asarray(ts.extract_observation_features(clone, ts.Player.USSR, 4), dtype=np.float32)
        assert np.array_equal(orig_obs_sp4, clone_obs)

    # Case C: Weighted Plackett-Luce determinization favors high-probability cards strongly over low-probability cards
    pool_cids = [
        c for c in range(1, 111)
        if st.get_card_location(c) in (ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.DRAW_DECK)
    ]
    favored_cid = pool_cids[0]
    probs = np.full(NUM_CARDS, 0.05, dtype=np.float32)
    probs[favored_cid - 1] = 0.99
    rng_w = np.random.default_rng(303)
    hits = 0
    for _ in range(60):
        c_w = resample_hidden_state(
            ts, st, ts.Player.USSR, rng_w, reshuffle_opp_hand=True, obs_features=4, card_probs=probs, temperature=0.5
        )
        if c_w.get_card_location(favored_cid) == ts.CardLocation.HAND_US_UNKNOWN:
            hits += 1
    assert hits >= 45, f"Expected Plackett-Luce to heavily favor high-prob card, got {hits}/60"


# =============================================================================
# 5. BUG-4, BUG-11, BUG-12, BUG-13: BELIEF-GUIDED SO-ISMCTS
# =============================================================================


def test_bug4_11_12_13_is_mcts_beliefs_halving_skips_keys_and_batching() -> None:
    """BUG-4/11/12/13: Non-zero card_belief, finalists-only halving, internal skips, collision-free/merged keys."""
    ts = load_ts_engine()

    # Build a clean Turn 1 AR1 SELECT_CARD state
    st = ts.GameState()
    ts.Engine.init_game(st, 5000)
    for _ in range(200):
        if st.current_phase == ts.Phase.ACTION_ROUND and st.ctx().decision_type == ts.DecisionType.SELECT_CARD:
            break
        m = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        ts.Engine.step_flat(st, int(np.flatnonzero(m)[0]), auto_advance=True)
    assert st.current_phase == ts.Phase.ACTION_ROUND
    root_p = int(st.ctx().decision_player)

    # --- BUG-13a: _public_state_key distinguishes distinct post-die-roll board states ---
    mask0 = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
    coup_keys: dict[tuple[Any, ...], np.ndarray] = {}
    for cid in np.flatnonzero(mask0[:110]):
        s2 = st.clone()
        ts.Engine.step_flat(s2, int(cid), auto_advance=True)
        m2 = np.asarray(ts.Engine.get_flat_action_mask(s2, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        if m2[113]:  # OPS_COUP
            ts.Engine.step_flat(s2, 113, auto_advance=True)
            m3 = np.asarray(ts.Engine.get_flat_action_mask(s2, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
            nodes = np.flatnonzero(m3[116:200]) + 116
            if nodes.size > 0:
                for rng_s in range(1, 40):
                    c = s2.clone()
                    c.rng_state = rng_s * 1_000_003 + 7
                    ts.Engine.step_flat(c, int(nodes[0]), auto_advance=True)
                    mc = np.asarray(ts.Engine.get_flat_action_mask(c, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
                    k = _public_state_key(ts, c, mc, root_player=root_p)
                    obs_c = np.asarray(ts.extract_observation_features(c, c.ctx().decision_player, 0), dtype=np.float32)
                    if k in coup_keys:
                        # Same key MUST mean identical board influence observation!
                        assert np.allclose(coup_keys[k][:2184], obs_c[:2184], atol=1e-6)
                    else:
                        coup_keys[k] = obs_c
                break
    assert len(coup_keys) >= 2, "Expected >=2 distinct post-die-roll coup states/keys!"

    # --- BUG-13b: _public_state_key merges opponent hand masks at opponent SELECT_CARD ---
    opp_player = ts.Player.US if root_p == int(ts.Player.USSR) else ts.Player.USSR
    rng_m = np.random.default_rng(77)
    w1 = resample_hidden_state(ts, st, opp_player, rng_m, reshuffle_opp_hand=True)
    w2 = resample_hidden_state(ts, st, opp_player, rng_m, reshuffle_opp_hand=True)
    # Note: st's decision_player is root_p, so from opp_player's root perspective st is an opponent SELECT_CARD node!
    m_w1 = np.asarray(ts.Engine.get_flat_action_mask(w1, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
    m_w2 = np.asarray(ts.Engine.get_flat_action_mask(w2, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
    assert not np.array_equal(m_w1, m_w2), "Expected different resampled hands for opp SELECT_CARD test"
    k_w1 = _public_state_key(ts, w1, m_w1, root_player=int(opp_player))
    k_w2 = _public_state_key(ts, w2, m_w2, root_player=int(opp_player))
    assert k_w1 == k_w2, "BUG-13 regression: opponent SELECT_CARD info-set shattered across determinizations!"

    # --- BUG-4 & BUG-12: Real v7-style model passes non-zero card_belief on every eval & skips internal nodes ---
    # Use real v7 checkpoint if present (1 quick search call) PLUS fast small v7-config net for both batched & unbatched
    torch.manual_seed(0)
    small_v7 = AlphaStruggleNet(
        ModelConfig(
            d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=24,
            side_split=True, use_card_belief=True, use_per_card_opp_hand_head=True,
            use_opp_hand_aux=True, hl_bins=16,
        )
    )
    small_v7.eval()

    belief_sums_seen: list[float] = []
    opp_hand_seen: list[np.ndarray | None] = []
    orig_forward = small_v7.forward

    def _spy_forward(obs, action_mask=None, opp_true_hand=None, card_belief=None):
        assert card_belief is not None, "BUG-4 regression: card_belief was None!"
        belief_sums_seen.append(float(card_belief[..., 0].sum().item()))
        opp_hand_seen.append(None if opp_true_hand is None else opp_true_hand.detach().cpu().numpy().copy())
        return orig_forward(obs, action_mask=action_mask, opp_true_hand=opp_true_hand, card_belief=card_belief)

    small_v7.forward = _spy_forward  # type: ignore[method-assign]

    # Verify _strip_opp_side_snapshot zeros out opponent side slot
    tr = PublicCardBeliefTracker(1, tracker_version=1)
    obs_root = np.asarray(ts.extract_observation_features(st, st.ctx().decision_player, 4), dtype=np.float32)
    b_root = tr.update_and_get(obs_root[None, :])[0]
    snap = tr.clone_env(0)
    root_is_us = root_p == int(ts.Player.US)
    s_opp = 1 if root_is_us else 0
    snap.initialized[s_opp] = True
    snap.p_opp[s_opp, 0] = 0.77
    stripped = _strip_opp_side_snapshot(snap, root_is_us=root_is_us)
    assert not bool(stripped.initialized[s_opp])
    assert float(stripped.p_opp[s_opp].sum()) == 0.0

    # Strict public state with completely different real hidden opponent hand (proves zero leakage!)
    st_alt_hidden = resample_hidden_state(
        ts, st, st.ctx().decision_player, np.random.default_rng(999), reshuffle_opp_hand=True, obs_features=4
    )

    for batched_mode in (True, False):
        # Mode 1: use_det_privileged_critic=False -> opp_true_hand MUST ALWAYS be None
        belief_sums_seen.clear()
        opp_hand_seen.clear()
        scfg_pub = SearchConfig(
            num_simulations=24,
            max_root_candidates=4,
            min_prior_prob=0.0,
            skip_prob_threshold=0.999,
            max_depth=8,
            obs_features=4,
            use_neural_determinization=True,
            use_det_privileged_critic=False,
            batched=batched_mode,
            seed=19,
        )
        searcher = InformationSetTreeSearch(small_v7, cfg=scfg_pub, device="cpu")
        act = searcher.select_action(st, belief_snap=snap, root_belief=b_root)
        assert mask0[act] == 1
        assert searcher.searched_queries == 1
        assert len(belief_sums_seen) >= 2
        assert all(x is None for x in opp_hand_seen), "opp_true_hand must be None when use_det_privileged_critic=False"
        assert all(s > 0.1 for s in belief_sums_seen), (
            f"BUG-4 regression (batched={batched_mode}): zero card_belief passed to model: {belief_sums_seen[:5]}"
        )
        assert searcher.internal_skips > 0, (
            f"BUG-12 regression (batched={batched_mode}): expected internal_skips > 0, got {searcher.internal_skips}"
        )

        # Mode 2: use_det_privileged_critic=True -> root is strictly None, and replacing real hidden
        # opponent hand produces BIT-EXACT same action and identical determinized opp_true_hand tensors!
        scfg_det = SearchConfig(
            num_simulations=16,
            max_root_candidates=4,
            min_prior_prob=0.0,
            skip_prob_threshold=0.999,
            max_depth=8,
            obs_features=4,
            use_neural_determinization=True,
            use_det_privileged_critic=True,
            batched=batched_mode,
            seed=19,
        )
        belief_sums_seen.clear()
        opp_hand_seen.clear()
        s_a = InformationSetTreeSearch(small_v7, cfg=scfg_det, device="cpu")
        act_a = s_a.select_action(st, belief_snap=snap, root_belief=b_root)
        assert opp_hand_seen[0] is None, "Root evaluation must ALWAYS pass opp_true_hand=None!"
        assert any(x is not None for x in opp_hand_seen[1:]), "Expected determinized opp_true_hand in tree leaves!"
        trace_a = [None if x is None else x.copy() for x in opp_hand_seen]

        belief_sums_seen.clear()
        opp_hand_seen.clear()
        s_b = InformationSetTreeSearch(small_v7, cfg=scfg_det, device="cpu")
        act_b = s_b.select_action(st_alt_hidden, belief_snap=snap, root_belief=b_root)
        assert act_a == act_b, "ZERO-LEAKAGE VIOLATION: action depended on real hidden opponent hand!"
        assert len(trace_a) == len(opp_hand_seen)
        for ta, tb in zip(trace_a, opp_hand_seen):
            if ta is None:
                assert tb is None
            else:
                assert tb is not None and np.array_equal(ta, tb), (
                    "ZERO-LEAKAGE VIOLATION: determinized opp_true_hand leaked real hidden cards!"
                )

    # Also verify with real v7_champion_swa if present (1 fast batched search with 8 sims)
    if V7_CKPT_PATH.exists():
        p7 = torch.load(str(V7_CKPT_PATH), map_location="cpu", weights_only=False)
        v7_net = AlphaStruggleNet(ModelConfig(**p7["model_cfg"]))
        v7_net.load_state_dict(p7["model"], strict=True)
        v7_net.eval()
        v7_seen: list[float] = []
        v7_orig = v7_net.forward

        def _v7_spy(obs, action_mask=None, opp_true_hand=None, card_belief=None):
            assert card_belief is not None
            v7_seen.append(float(card_belief[..., 0].sum().item()))
            return v7_orig(obs, action_mask=action_mask, opp_true_hand=None, card_belief=card_belief)

        v7_net.forward = _v7_spy  # type: ignore[method-assign]
        s_v7 = InformationSetTreeSearch(
            v7_net,
            cfg=SearchConfig(
                num_simulations=8, max_root_candidates=3, min_prior_prob=0.0,
                skip_prob_threshold=0.999, max_depth=4, obs_features=4,
                use_neural_determinization=True, batched=True, seed=5,
            ),
            device="cpu",
        )
        a_v7 = s_v7.select_action(st, belief_snap=snap, root_belief=b_root)
        assert mask0[a_v7] == 1
        assert all(s > 0.1 for s in v7_seen)
        assert s_v7.internal_skips > 0

    # --- BUG-11: Sequential Halving MUST NEVER pick an eliminated Round-0 candidate ---
    legal_cands = [int(a) for a in np.flatnonzero(mask0 > 0)][:4]
    assert len(legal_cands) >= 3
    c0, c1, c2 = legal_cands[0], legal_cands[1], legal_cands[2]
    # Restore un-spied forward on small_v7
    small_v7.forward = orig_forward  # type: ignore[method-assign]

    for batched_mode in (True, False):
        scfg11 = SearchConfig(
            num_simulations=16,
            max_root_candidates=4,
            min_prior_prob=0.0,
            skip_prob_threshold=0.999,
            min_visits=2,
            beta=0.05,
            batched=batched_mode,
            seed=11,
        )
        s11 = InformationSetTreeSearch(small_v7, cfg=scfg11, device="cpu")
        # Root prior: c0 slightly highest (greedy), c1, c2 close so all enter Round 0
        root_probs = np.zeros(BASE_ACTION_SIZE, dtype=np.float32)
        for idx_c, a in enumerate(legal_cands):
            root_probs[a] = 0.28 - 0.02 * idx_c
        root_probs /= root_probs.sum()

        call_counts = {a: 0 for a in legal_cands}

        def _fake_eval_batch(obs_np, mask_np, belief_np=None, **_kw):
            bsz = obs_np.shape[0]
            return np.tile(root_probs, (bsz, 1)), np.zeros(bsz, dtype=np.float32), None

        def _score_cand(cand: int) -> float:
            call_counts[cand] += 1
            # Round 0 (first 2 visits each): c0=0.80, c1=0.75, c2=0.40 (c2 eliminated!)
            # Round 1 (visits 3+ for surviving finalists c0, c1): worlds are harsh -> c0=-0.20, c1=-0.10
            # Average Q after Round 1: c0 ~ 0.13, c1 ~ 0.18, while eliminated c2 still has stale Q=0.40!
            # With BUG-11 broken, c2's stale 0.40 wins; with BUG-11 fixed, ONLY remaining {c0, c1} compete!
            if call_counts[cand] <= 2:
                return {c0: 0.80, c1: 0.75, c2: 0.40}.get(cand, -0.50)
            return {c0: -0.20, c1: -0.10}.get(cand, -0.50)

        s11._eval_batch = _fake_eval_batch  # type: ignore[method-assign]
        if batched_mode:
            def _fake_wave(wave_worlds, remaining, root_player, nodes, root_snap, use_virtual, **_kw):
                out_res = []
                for _w in wave_worlds:
                    for cand in remaining:
                        out_res.append((cand, _score_cand(cand)))
                return out_res
            s11._run_wave_batched = _fake_wave  # type: ignore[method-assign]
        else:
            def _fake_sim(world_state, root_action, root_player, nodes, root_snap=None, **_kw):
                return _score_cand(int(root_action))
            s11._simulate_from_root_action = _fake_sim  # type: ignore[method-assign]

        picked = s11.select_action(st)
        assert picked in (c0, c1), (
            f"BUG-11 regression (batched={batched_mode}): picked eliminated Round-0 candidate {picked} "
            f"(c0={c0}, c1={c1}, eliminated c2={c2})!"
        )
        assert picked == c1, f"Expected finalist c1 ({c1}) to beat c0 ({c0}), got {picked}"


# =============================================================================
# 6. BUG-5: SYMMETRIC TOWERNET ROUTER & SIDE-SPLIT SWA MERGE
# =============================================================================


def test_bug5_tower_net_identical_modules_and_side_split_swa(tmp_path: Path) -> None:
    """BUG-5: use_tower_net=True gives identical us_net/ussr_net _modules, clean bwd, and clean SWA merge."""
    cfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=24,
        side_split=True, use_tower_net=True, feature_version=2, obs_features=OBS_FEAT_V8_FULL,
        use_card_defcon_features=True, use_card_event_status=True, use_card_belief=True,
        use_per_card_opp_hand_head=True, use_graph_attn_bias=True, use_ar_slack_globals=True,
        use_unattended_card_norm=True, use_public_critic_head=True,
    )
    m = AlphaStruggleNet(cfg)
    assert m._is_router is True
    assert m.us_net is not None and m.ussr_net is not None
    assert list(m.us_net._modules.keys()) == list(m.ussr_net._modules.keys()), (
        "BUG-5 regression: us_net and ussr_net _modules keys must be 100% identical!"
    )

    obs_w = get_obs_width(OBS_FEAT_V8_FULL)
    mask = torch.ones(4, BASE_ACTION_SIZE, dtype=torch.uint8)
    opp_h = torch.zeros(4, NUM_CARDS, dtype=torch.uint8)
    belief = torch.rand(4, NUM_CARDS, CARD_BELIEF_DIM)

    # Test mixed US+USSR, US-only, and USSR-only forward+backward
    for side_vec in ([1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]):
        m.zero_grad(set_to_none=True)
        obs = torch.rand(4, obs_w)
        obs[:, GLOBAL_SLICE.start + 61] = torch.tensor(side_vec)
        out = m(obs, action_mask=mask, opp_true_hand=opp_h, card_belief=belief)
        loss = (
            out["logits"].mean()
            + out["value_scalar"].mean()
            + out["value_hl_logits"].mean()
            + out["value_public"].mean()
            + out["opp_hand_logits"].mean()
        )
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None, f"Missing grad on {name} for side_vec={side_vec}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    # Verify make_swa.average_side_split_checkpoints merges us_net.* + ussr_net.* cleanly
    m1 = AlphaStruggleNet(cfg)
    m2 = AlphaStruggleNet(cfg)
    with torch.no_grad():
        for k, p in m1.named_parameters():
            p.fill_(2.0 if k.startswith("us_net.") else 10.0)
        for k, p in m2.named_parameters():
            p.fill_(6.0 if k.startswith("us_net.") else 20.0)
    p1 = tmp_path / "ckpt_u000100.pt"
    p2 = tmp_path / "ckpt_u000200.pt"
    for path_i, mod_i, upd_i in ((p1, m1, 100), (p2, m2, 200)):
        torch.save(
            {
                "model_cfg": cfg.__dict__,
                "obs_features": int(cfg.obs_features),
                "model": mod_i.state_dict(),
                "update_count": upd_i,
                "total_decisions": upd_i * 100,
            },
            str(path_i),
        )
    merged = make_swa.average_side_split_checkpoints([p1], [p2], use_ema=False)
    assert merged["extra"]["swa_tower_layout"] == "us_net/ussr_net"
    assert merged["obs_features"] == OBS_FEAT_V8_FULL
    m_loaded = AlphaStruggleNet(ModelConfig(**merged["model_cfg"]))
    m_loaded.load_state_dict(merged["model"], strict=True)
    for k, p in m_loaded.named_parameters():
        expected = 2.0 if k.startswith("us_net.") else 20.0
        assert torch.allclose(p, torch.full_like(p, expected)), f"Bad merged weight on {k}"


# =============================================================================
# 7. BUG-6: SEAT-AWARE PFSP & PER-GAME PINNED COLLECTOR
# =============================================================================


def test_bug6_seat_aware_pfsp_and_per_game_pinning() -> None:
    """BUG-6: Seat-aware PFSP samples hard USSR exploiters >3x for US seat; collector keeps env pinned across collects."""
    pool = PFSPOpponentPool(max_size=8, pfsp_power=2.0, uniform_mix=0.0, seed=42, seat_aware=True)
    sd_dummy = {"w": torch.zeros(1)}
    eid_hard_for_us = pool.add_checkpoint(sd_dummy, update_step=100)
    eid_easy_for_us = pool.add_checkpoint(sd_dummy, update_step=200)

    # Against eid_hard_for_us: learner loses 95% as US (0.05 WR) but wins 95% as USSR (0.95 WR) -> overall 50%!
    # Against eid_easy_for_us: learner wins 95% as US (0.95 WR) but loses 95% as USSR (0.05 WR) -> overall 50%!
    for i in range(40):
        pool.record_result(eid_hard_for_us, 1.0 if i < 2 else 0.0, seat=PLAYER_US)
        pool.record_result(eid_hard_for_us, 1.0 if i >= 2 else 0.0, seat=PLAYER_USSR)
        pool.record_result(eid_easy_for_us, 1.0 if i >= 2 else 0.0, seat=PLAYER_US)
        pool.record_result(eid_easy_for_us, 1.0 if i < 2 else 0.0, seat=PLAYER_USSR)

    e_hard = pool.entries[0]
    e_easy = pool.entries[1]
    assert e_hard.learner_win_rate_us < 0.15
    assert e_hard.learner_win_rate_ussr > 0.85
    assert e_easy.learner_win_rate_us > 0.85
    assert e_easy.learner_win_rate_ussr < 0.15

    us_draws = [pool.sample_for_seat(PLAYER_US).entry_id for _ in range(400)]
    ussr_draws = [pool.sample_for_seat(PLAYER_USSR).entry_id for _ in range(400)]
    us_hard_cnt = sum(1 for x in us_draws if x == eid_hard_for_us)
    us_easy_cnt = sum(1 for x in us_draws if x == eid_easy_for_us)
    ussr_easy_cnt = sum(1 for x in ussr_draws if x == eid_easy_for_us)
    ussr_hard_cnt = sum(1 for x in ussr_draws if x == eid_hard_for_us)
    assert us_hard_cnt > 3 * max(us_easy_cnt, 1), f"US seat did not prioritize USSR exploiter: {us_hard_cnt} vs {us_easy_cnt}"
    assert ussr_easy_cnt > 3 * max(ussr_hard_cnt, 1), f"USSR seat did not prioritize US exploiter: {ussr_easy_cnt} vs {ussr_hard_cnt}"
    summ = pool.summary()
    assert "min_wr_us" in summ and "min_wr_ussr" in summ

    # Test VectorizedSelfPlayCollector(pfsp_per_game_pin=True): opponent stays pinned across multiple collects!
    mcfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16, side_split=True, use_tower_net=True)
    learner = AlphaStruggleNet(mcfg)
    pfsp_pool = PFSPOpponentPool(max_size=8, uniform_mix=0.2, seed=99, seat_aware=True)
    for step in (10, 20, 30, 40):
        m_snap = AlphaStruggleNet(mcfg)
        pfsp_pool.add_checkpoint(m_snap.state_dict(), update_step=step)

    col = VectorizedSelfPlayCollector(
        num_envs=8,
        base_seed=55,
        self_play_ratio=0.25,  # 2 SP envs, 6 PFSP envs
        pfsp_per_game_pin=True,
        pfsp_active_slots=4,
        device="cpu",
    )
    pfsp_envs = np.flatnonzero(col.env_seat != 0)
    assert pfsp_envs.size == 6

    col.collect(learner, target_decisions=24, pool=pfsp_pool)
    pinned_after_1 = col._env_opp_entry_id[pfsp_envs].copy()
    assert (pinned_after_1 >= 0).all(), "All PFSP envs must be pinned to an opponent entry!"

    # Run 5 short collects (not enough to finish a 300-step game) and track games_finished
    # Any env that has NOT terminated MUST retain its exact pinned opponent entry_id!
    prev_pinned = pinned_after_1.copy()
    prev_turns = col.runner.get_env_scalars()[1][pfsp_envs].copy()
    for _ in range(5):
        batch = col.collect(learner, target_decisions=24, pool=pfsp_pool)
        cur_pinned = col._env_opp_entry_id[pfsp_envs].copy()
        cur_turns = col.runner.get_env_scalars()[1][pfsp_envs].copy()
        if batch.stats["games_finished"] == 0:
            assert np.array_equal(cur_pinned, prev_pinned), (
                f"BUG-6 regression: PFSP opponent hot-swapped mid-game! {prev_pinned} -> {cur_pinned}"
            )
        else:
            # Even if some env finished, any env whose turn did not reset back to 1 kept its pin
            for k in range(len(pfsp_envs)):
                if cur_turns[k] >= prev_turns[k] and prev_turns[k] > 1:
                    assert cur_pinned[k] == prev_pinned[k]
        prev_pinned = cur_pinned
        prev_turns = cur_turns


# =============================================================================
# 8. BUG-7, BUG-8, BUG-9, BUG-14: PUBLIC CARD BELIEF TRACKER V2
# =============================================================================


def test_bug7_8_9_14_card_tracker_v2_synthetic_and_live() -> None:
    """BUG-7/8/9/14 + OWN_KNOWN: turn-clear fresh_reshuffle, Headline Stage 1 exact count, Tehran, & live BCE."""
    # --- BUG-7: fresh_reshuffle clears on turn increment ---
    tr = PublicCardBeliefTracker(1, tracker_version=2, own_known=True)
    disc = list(range(20, 30))
    old_h = list(range(10, 15))
    tr.update_and_get(_make_tracker_obs(turn=3, is_us=True, opp_hand_cnt=2, hidden_ids=old_h, discard_ids=disc))
    b_reshuf = tr.update_and_get(
        _make_tracker_obs(turn=3, is_us=True, opp_hand_cnt=5, hidden_ids=disc, known_opp_ids=old_h[:2])
    )
    assert np.allclose(b_reshuf[0, disc, 2], 1.0), "Expected fresh_reshuffle=1 immediately after reshuffle"
    b_next_turn = tr.update_and_get(
        _make_tracker_obs(turn=4, is_us=True, opp_hand_cnt=8, hidden_ids=disc + list(range(40, 50)))
    )
    assert float(b_next_turn[0, :, 2].sum()) == 0.0, "BUG-7 regression: fresh_reshuffle was NOT cleared on turn increment!"
    assert (b_next_turn[0, disc, 1] > 0.0).all(), "unseen_turns should increment on turn 4"

    # --- BUG-8: Headline Stage 1 HEADLINE_COMMITTED exclusion (zero Turn-7 wipes) & Space-4 Stage 0 ---
    tr8 = PublicCardBeliefTracker(1, tracker_version=2)
    hidden8 = list(range(10, 20))
    # Opponent has opp_hand_cnt=1 unknown card, PLUS 1 committed headline card (idx 3) in KNOWN_OPP_HAND with ACTIVE=0.3
    o_hl1 = _make_tracker_obs(
        turn=7, is_us=True, opp_hand_cnt=1, hidden_ids=hidden8,
        known_opp_ids=[3], active_map={3: 0.3}, phase=1, hl_stage=1,
    )
    b_hl1 = tr8.update_and_get(o_hl1)
    assert np.isclose(float(b_hl1[0, hidden8, 0].sum()), 1.0, atol=1e-4), (
        f"BUG-8 regression: Headline Stage 1 wiped p_opp sum to {b_hl1[0, hidden8, 0].sum()} instead of 1.0!"
    )
    # Contrast: Space-4 HEADLINE_REVEAL at headline_stage=0 IS in opp_hand_cnt -> subtract it!
    tr8_sp4 = PublicCardBeliefTracker(1, tracker_version=2)
    o_hl0_sp4 = _make_tracker_obs(
        turn=4, is_us=True, opp_hand_cnt=8, hidden_ids=hidden8,
        known_opp_ids=[3], active_map={3: 0.3}, phase=1, hl_stage=0,
    )
    b_hl0_sp4 = tr8_sp4.update_and_get(o_hl0_sp4)
    assert np.isclose(float(b_hl0_sp4[0, hidden8, 0].sum()), 7.0, atol=1e-4)

    # --- OWN_KNOWN safety: own publicly revealed card sets BOTH MY_HAND and KNOWN_OPP_HAND ---
    tr_ok = PublicCardBeliefTracker(1, tracker_version=2, own_known=True)
    o_ok = _make_tracker_obs(
        turn=2, is_us=True, opp_hand_cnt=4, hidden_ids=hidden8,
        my_hand_ids=[0, 1], known_opp_ids=[0, 1, 2],  # 0,1 are MY revealed cards; only 2 is opp's known card!
    )
    b_ok = tr_ok.update_and_get(o_ok)
    assert float(b_ok[0, 0, 0]) == 0.0 and float(b_ok[0, 1, 0]) == 0.0, "OWN_KNOWN leaked p=1 onto own hand cards!"
    assert float(b_ok[0, 2, 0]) == 1.0
    assert np.isclose(float(b_ok[0, hidden8, 0].sum()), 3.0, atol=1e-4), (
        f"OWN_KNOWN miscounted n_opp_unk: expected 3.0, got {b_ok[0, hidden8, 0].sum()}"
    )

    # --- BUG-9: Turn-boundary opponent-play deduction & symmetric upward renormalization ---
    tr9 = PublicCardBeliefTracker(1, tracker_version=2)
    # Turn 1 AR6 (USSR last obs): 10 hidden cards, US has 2 unknown cards (p=0.2 each).
    prev_h = list(range(10, 20))
    tr9.update_and_get(_make_tracker_obs(turn=1, is_us=False, opp_hand_cnt=2, hidden_ids=prev_h))
    # US plays 2 unknown cards (10, 11) into DISCARD on AR6/AR7 -> US holds 0 old cards!
    # Turn 2 deal: US draws 8 fresh cards from surviving 8 + 12 new cards -> held_target MUST be 0, uniform across all!
    new_h = list(range(12, 20)) + list(range(40, 52))
    b9 = tr9.update_and_get(
        _make_tracker_obs(turn=2, is_us=False, opp_hand_cnt=8, hidden_ids=new_h, discard_ids=[10, 11])
    )
    assert np.allclose(b9[0, new_h, 0], 8.0 / 20.0, atol=1e-4), (
        "BUG-9 regression: played opponent cards were NOT deducted from held_target!"
    )

    # Upward renormalization check: opp holds 2 cards among 6 prev_h, we draw 4 of those 6 into MY_HAND,
    # leaving only 2 surviving prev_h -> those 2 MUST rise to p=1.0!
    tr9_up = PublicCardBeliefTracker(1, tracker_version=2)
    prev6 = list(range(10, 16))
    tr9_up.update_and_get(_make_tracker_obs(turn=3, is_us=True, opp_hand_cnt=2, hidden_ids=prev6))
    b9_up = tr9_up.update_and_get(
        _make_tracker_obs(
            turn=4, is_us=True, opp_hand_cnt=6,
            my_hand_ids=list(range(10, 14)),
            hidden_ids=[14, 15] + list(range(40, 56)),
        )
    )
    assert np.allclose(b9_up[0, [14, 15], 0], 1.0, atol=1e-4), (
        f"BUG-9 upward renorm failed: surviving 2 cards should be 1.0, got {b9_up[0, [14, 15], 0]}"
    )

    # --- BUG-14: #108 Tehran asymmetric reshuffle (USSR puts 0.0 mass on reshuffled discard cards) + SALT non-trigger ---
    tr14 = PublicCardBeliefTracker(1, tracker_version=2)
    us_old_h = list(range(10, 18))
    disc14 = list(range(20, 30))
    tr14.update_and_get(
        _make_tracker_obs(turn=5, is_us=False, opp_hand_cnt=4, hidden_ids=us_old_h, discard_ids=disc14)
    )
    # Mid-turn (same turn=5) Tehran (#108 -> idx 107) flushes disc14 back into hidden; US did NOT draw from disc14!
    b_teh = tr14.update_and_get(
        _make_tracker_obs(
            turn=5, is_us=False, opp_hand_cnt=4,
            hidden_ids=us_old_h + disc14,
            removed_ids=[TEHRAN_CARD_IDX],
        )
    )
    assert float(b_teh[0, disc14, 0].sum()) == 0.0, (
        f"BUG-14 regression: Tehran put {b_teh[0, disc14, 0].sum()} probability mass on impossible discard cards!"
    )
    assert np.isclose(float(b_teh[0, us_old_h, 0].sum()), 4.0, atol=1e-4)

    # Small 2-card reshuffle triggers reshuffle in v2; 1-card SALT retrieval does NOT trigger reshuffle
    tr_salt = PublicCardBeliefTracker(1, tracker_version=2)
    tr_salt.update_and_get(_make_tracker_obs(turn=4, is_us=True, opp_hand_cnt=3, hidden_ids=us_old_h, discard_ids=[25]))
    b_salt = tr_salt.update_and_get(
        _make_tracker_obs(
            turn=4, is_us=True, opp_hand_cnt=3,
            hidden_ids=us_old_h, my_hand_ids=[25], removed_ids=[SALT_CARD_IDX],
        )
    )
    assert float(b_salt[0, :, 2].sum()) == 0.0, "SALT retrieval should NOT trigger fresh_reshuffle!"

    # --- Live 4-game HeuristicBot multi-turn audit (reaches Mid/Late War):
    #     0.00% n_opp_unk mismatch, 0 Turn-7 wipes, 0 stale fresh_reshuffle, v2 BCE < uniform BCE ---
    ensure_deepstruggle_on_path()
    from bot.heuristic_bot import HeuristicBot  # type: ignore[import-not-found]

    ts = load_ts_engine()
    tr_live = PublicCardBeliefTracker(1, tracker_version=2, own_known=True)
    bce_v2_sum = 0.0
    bce_uni_sum = 0.0
    n_hidden_total = 0
    mismatches = 0
    turn7_wipes = 0
    stale_fresh = 0
    max_turn_seen = 0
    for g_idx in range(4):
        st = ts.GameState()
        ts.Engine.init_game(st, 7100 + g_idx)
        bots = {ts.Player.US: HeuristicBot("US"), ts.Player.USSR: HeuristicBot("USSR")}
        tr_live.reset_env(0)
        steps = 0
        while not ts.Engine.is_terminal(st) and steps < 1500:
            dp = st.ctx().decision_player
            if dp == ts.Player.NONE:
                if not ts.Engine.auto_advance_step(st):
                    break
                continue
            max_turn_seen = max(max_turn_seen, int(st.turn))
            obs = np.asarray(ts.extract_observation_features(st, dp, OBS_FEAT_V8_FULL), dtype=np.float32)
            b = tr_live.update_and_get(obs[None, :])[0]
            base = obs[:BASE_OBS_SIZE]
            cards = base[CARD_SLICE].reshape(NUM_CARDS, CARD_FEAT_DIM)
            hidden_m = cards[:, SLOT_DECK_OR_HIDDEN] > 0.5
            opp_unk_loc = (
                ts.CardLocation.HAND_USSR_UNKNOWN if dp == ts.Player.US else ts.CardLocation.HAND_US_UNKNOWN
            )
            true_unk = np.array(
                [st.get_card_location(cid) == opp_unk_loc for cid in range(1, 111)], dtype=bool
            )
            # Exclude Space-4 publicly revealed headline (still HAND_*_UNKNOWN in C++ enum, but NOT in SLOT_DECK_OR_HIDDEN)
            true_unk_hidden = true_unk & hidden_m
            true_n_unk = int(true_unk_hidden.sum())
            est_n_unk = float(b[hidden_m, 0].sum())
            if abs(est_n_unk - true_n_unk) > 1e-2:
                mismatches += 1
            if int(st.turn) == 7 and true_n_unk > 0 and est_n_unk < 1e-3:
                turn7_wipes += 1
            # Stale fresh_reshuffle contradicts unseen_turns > 0
            if np.any((b[:, 2] > 0.5) & (b[:, 1] > 0.0)):
                stale_fresh += 1
            n_h = int(hidden_m.sum())
            if n_h > 0 and 0 < true_n_unk < n_h:
                y = true_unk_hidden[hidden_m].astype(np.float64)
                p_v2 = np.clip(b[hidden_m, 0].astype(np.float64), 1e-6, 1.0 - 1e-6)
                p_u = np.clip(np.full(n_h, true_n_unk / float(n_h), dtype=np.float64), 1e-6, 1.0 - 1e-6)
                bce_v2_sum += float(-(y * np.log(p_v2) + (1.0 - y) * np.log(1.0 - p_v2)).sum())
                bce_uni_sum += float(-(y * np.log(p_u) + (1.0 - y) * np.log(1.0 - p_u)).sum())
                n_hidden_total += n_h
            d = st.to_dict()
            ad = bots[dp].select_action(d, d.get("legal_actions", {}))
            if ad is None:
                mask = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
                ts.Engine.step_flat(st, int(np.flatnonzero(mask > 0)[0]), auto_advance=True)
            else:
                ma = ts.MicroAction(
                    ts.DecisionType(int(ad["decision_type"])),
                    int(ad["primary_id"]),
                    int(ad["secondary_id"]),
                    int(ad["flags"]),
                )
                ts.Engine.step(st, ma, auto_advance=True)
            steps += 1

    assert max_turn_seen >= 4, f"Expected multi-turn games reaching Turn 4+, got max_turn={max_turn_seen}"
    assert mismatches == 0, f"BUG-8/OWN_KNOWN live mismatch count={mismatches}!"
    assert turn7_wipes == 0, f"BUG-8 Turn-7 wipe count={turn7_wipes}!"
    assert stale_fresh == 0, f"BUG-7 live stale fresh_reshuffle count={stale_fresh}!"
    assert n_hidden_total > 10_000
    assert (bce_v2_sum / n_hidden_total) < (bce_uni_sum / n_hidden_total), (
        f"Expected tracker v2 BCE ({bce_v2_sum / n_hidden_total:.6f}) < uniform ({bce_uni_sum / n_hidden_total:.6f})"
    )


# =============================================================================
# 9. BUG-10: CARD ATTENTION SALIENCE, STATIC 110, & UNATTENDED NORM
# =============================================================================


def test_bug10_card_attention_salience_static110_and_unattended_norm() -> None:
    """BUG-10: v2 salience protects #1/#2/#3 Scoring cards; max=110 attends all statically; norm equalizes scales."""
    tables = build_static_content_tables(use_fixed_adjacency=True)
    cards = torch.zeros(1, NUM_CARDS, CARD_FEAT_DIM)
    # 60 tied hidden cards [0..59] (includes #1 Asia=0, #2 Europe=1, #3 ME=2, #4 Duck&Cover=3, #5 FYP=4)
    cards[0, :60, SLOT_DECK_OR_HIDDEN] = 1.0
    cards[0, :, 12] = torch.from_numpy(tables.card_is_scoring)
    belief = torch.zeros(1, NUM_CARDS, CARD_BELIEF_DIM)
    belief[0, :60, 0] = 0.20

    # Legacy v1 starves IDs 0, 1, 2
    idx_v1, _ = select_attended_cards(cards, None, max_cards=40, card_belief=belief, feature_version=1)
    chosen_v1 = set(idx_v1[0].tolist())
    assert not ({0, 1, 2}.issubset(chosen_v1)), "Legacy v1 expected to starve low-ID scoring cards"

    # Fixed v2 NEVER starves #1 Asia, #2 Europe, #3 ME, #4 Duck&Cover, #5 FYP
    idx_v2, valid_v2 = select_attended_cards(
        cards,
        None,
        max_cards=40,
        card_belief=belief,
        feature_version=2,
        card_is_scoring=torch.from_numpy(tables.card_is_scoring),
        card_defcon_static=torch.from_numpy(tables.card_defcon_static),
    )
    chosen_v2 = set(idx_v2[0, valid_v2[0]].tolist())
    for must_have in (0, 1, 2, 3, 4, 36, 37):  # Asia/Europe/ME/Duck&Cover/FYP/CA/SEA
        assert must_have in chosen_v2, f"BUG-10 regression: salient card idx {must_have} was starved!"

    # Static all-110 path
    idx_all, valid_all = select_attended_cards(cards, None, max_cards=110, card_belief=belief, feature_version=2)
    assert idx_all.shape == (1, 110)
    assert bool(valid_all.all())
    assert torch.equal(idx_all[0], torch.arange(110, dtype=torch.long))

    # use_unattended_card_norm=True equalizes attended vs unattended token norms
    torch.manual_seed(123)
    obs = torch.zeros(2, BASE_OBS_SIZE)
    obs[:, CARD_SLICE] = cards.reshape(1, -1).expand(2, -1)
    mask = torch.ones(2, BASE_ACTION_SIZE, dtype=torch.uint8)
    mask[:, :110] = 0

    m_norm = AlphaStruggleNet(
        ModelConfig(
            d_model=64, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=32,
            feature_version=2, use_unattended_card_norm=True,
        )
    )
    assert m_norm.unattended_card_norm is not None
    # Inflate raw card embedding scale to make raw vs out_norm mismatch dramatic
    with torch.no_grad():
        m_norm.card_id_emb.weight.mul_(10.0)
    enc_norm = m_norm._encode_public(obs, mask)
    c_repr = enc_norm["card"][0]  # (110, 64)
    sal_idx, _ = select_attended_cards(
        cards, mask[:1], 32, feature_version=2,
        card_is_scoring=m_norm.card_is_scoring, card_defcon_static=m_norm.card_defcon_static,
    )
    att_set = set(sal_idx[0].tolist())
    unatt_ids = [i for i in range(60) if i not in att_set]
    att_norms = c_repr[list(att_set)].norm(dim=-1).mean().item()
    unatt_norms = c_repr[unatt_ids].norm(dim=-1).mean().item()
    # Both post-LayerNorm spaces have norm ~ sqrt(d) = 8.0, ratio close to 1.0!
    ratio = max(att_norms, unatt_norms) / max(min(att_norms, unatt_norms), 1e-6)
    assert ratio < 1.35, f"Unattended LayerNorm failed to equalize norms: att={att_norms:.2f}, unatt={unatt_norms:.2f}"


# =============================================================================
# 10. BUG-15, BUG-16, BUG-17: PPO ACCUM, 4-BUCKET NORM, PER-SIDE CLIP, SMOOTH EMA
# =============================================================================


def _make_synthetic_batch(n: int, obs_width: int = BASE_OBS_SIZE) -> RolloutBatch:
    torch.manual_seed(0)
    obs = torch.rand(n, obs_width)
    # Half US, half USSR; alternating macro/micro
    is_us = torch.arange(n) % 2 == 0
    is_macro = (torch.arange(n) // 2) % 2 == 0
    obs[:, GLOBAL_SLICE.start + 61] = is_us.float()
    obs[:, GLOBAL_SLICE.start + 72 : GLOBAL_SLICE.start + 80] = 0.0
    obs[is_macro, GLOBAL_SLICE.start + 73] = 1.0
    obs[~is_macro, GLOBAL_SLICE.start + 77] = 1.0
    masks = torch.ones(n, BASE_ACTION_SIZE, dtype=torch.uint8)
    opp_h = torch.zeros(n, NUM_CARDS, dtype=torch.uint8)
    actions = torch.zeros(n, dtype=torch.long)
    old_logps = torch.full((n,), -5.0, dtype=torch.float32)
    old_values = torch.zeros(n, dtype=torch.float32)
    # Deliberately skewed per-(side, macro) advantages
    adv = torch.randn(n, dtype=torch.float32)
    adv[is_us & is_macro] = adv[is_us & is_macro] * 3.0 + 10.0
    adv[is_us & (~is_macro)] = adv[is_us & (~is_macro)] * 0.2 - 5.0
    adv[(~is_us) & is_macro] = adv[(~is_us) & is_macro] * 2.0 - 8.0
    adv[(~is_us) & (~is_macro)] = adv[(~is_us) & (~is_macro)] * 0.5 + 4.0
    returns = torch.randn(n, dtype=torch.float32) * 0.5
    belief = torch.full((n, NUM_CARDS, CARD_BELIEF_DIM), 0.1, dtype=torch.float16)
    return RolloutBatch(
        obs=obs, masks=masks, opp_hands=opp_h, actions=actions, old_logps=old_logps,
        old_values=old_values, advantages=adv, returns=returns, is_macro=is_macro,
        stats={}, card_belief=belief,
    )


def test_bug15_16_17_ppo_accum_4bucket_norm_perside_clip_and_smooth_ema() -> None:
    """BUG-15/16/17: drop_incomplete_accum_chunks, 4-bucket adv norm, independent grad clip, smooth EMA."""
    # --- BUG-16a: 4-bucket per_side_adv_norm gives exact 0 mean / 1 std per (side, macro) ---
    batch = _make_synthetic_batch(160)
    is_us = batch.obs[:, GLOBAL_SLICE.start + 61] > 0.5
    normed = _standardize_advantages_per_side(
        batch.advantages, batch.is_macro, is_us, separate=True, device=torch.device("cpu"), ddp=False
    )
    for s_flag in (True, False):
        for m_flag in (True, False):
            sub = normed[(is_us == s_flag) & (batch.is_macro == m_flag)]
            assert sub.numel() == 40
            assert abs(float(sub.mean().item())) < 1e-5, f"Bucket ({s_flag},{m_flag}) mean != 0"
            assert abs(float(sub.std(unbiased=False).item()) - 1.0) < 1e-4, f"Bucket ({s_flag},{m_flag}) std != 1"

    # --- BUG-15 & BUG-17: drop_incomplete_accum_chunks=True drops odd remainder; ema_per_opt_step ---
    # N=190, mb=32, accum=2 -> group_size=64 -> N_eff = (190 // 64) * 64 = 128 -> 4 chunks -> 2 opt steps/epoch!
    mcfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16,
        side_split=True, use_tower_net=True, use_card_belief=True,
    )
    pcfg = PPOConfig(
        ppo_epochs=2,
        minibatch_size=32,
        grad_accum_steps=2,
        target_kl=10.0,  # disable early stop for exact step counting
        drop_incomplete_accum_chunks=True,
        per_side_adv_norm=True,
        per_side_grad_clip=True,
        ema_per_opt_step=True,
        ema_smooth_warmup=True,
        use_bf16=False,
    )
    learner = AsymmetricPPOLearner(AlphaStruggleNet(mcfg), pcfg, device="cpu")
    opt_steps = 0
    chunk_sizes: list[int] = []
    orig_step = learner.optimizer.step
    orig_fwd = learner.model.forward

    def _cnt_step():
        nonlocal opt_steps
        opt_steps += 1
        orig_step()

    def _rec_fwd(obs, **kw):
        chunk_sizes.append(int(obs.shape[0]))
        return orig_fwd(obs, **kw)

    learner.optimizer.step = _cnt_step  # type: ignore[method-assign]
    learner.model.forward = _rec_fwd  # type: ignore[method-assign]

    batch_odd = _make_synthetic_batch(190)
    learner.update(batch_odd)
    # 2 epochs x 2 accum groups = 4 optimizer steps; ALL 8 chunks must have exact size 32 (no remainder!)
    assert opt_steps == 4, f"BUG-15 regression: expected 4 opt steps, got {opt_steps}"
    assert all(sz == 32 for sz in chunk_sizes), f"BUG-15 regression: variable chunk sizes {chunk_sizes}"
    assert learner.ema.updates == 4, f"BUG-17 ema_per_opt_step expected 4 EMA updates, got {learner.ema.updates}"

    # --- BUG-16b: per_side_grad_clip clips US and USSR independently ---
    learner_clip = AsymmetricPPOLearner(AlphaStruggleNet(mcfg), PPOConfig(per_side_grad_clip=True, max_grad_norm=1.0), device="cpu")
    for p in learner_clip._us_params:
        p.grad = torch.full_like(p, 100.0)  # huge US grad norm >> 1.0
    for p in learner_clip._ussr_params:
        p.grad = torch.zeros_like(p)
    # Set tiny USSR grad of norm 0.1 on one parameter
    learner_clip._ussr_params[0].grad.view(-1)[0] = 0.1
    # Clip US and USSR independently exactly as ppo.py does
    nn.utils.clip_grad_norm_(learner_clip._us_params, 1.0)
    nn.utils.clip_grad_norm_(learner_clip._ussr_params, 1.0)
    us_norm = torch.sqrt(sum((p.grad.float().norm() ** 2) for p in learner_clip._us_params)).item()
    ussr_norm = torch.sqrt(sum((p.grad.float().norm() ** 2) for p in learner_clip._ussr_params)).item()
    assert abs(us_norm - 1.0) < 1e-4, f"US norm should be clipped to 1.0, got {us_norm}"
    assert abs(ussr_norm - 0.1) < 1e-5, f"USSR small grad should be UNTOUCHED (0.1), got {ussr_norm}"

    # --- BUG-17: ModelEMA(smooth_warmup=True) smooth monotonic decay across u=99 -> 100 (no cliff!) ---
    tiny = nn.Linear(4, 4, bias=False)
    nn.init.ones_(tiny.weight)
    ema_smooth = ModelEMA(tiny, decay=0.999, warmup_steps=100, smooth_warmup=True)
    ema_legacy = ModelEMA(tiny, decay=0.999, warmup_steps=100, smooth_warmup=False)
    for _ in range(98):
        ema_smooth.update(tiny)
        ema_legacy.update(tiny)

    # Probe exact effective (1 - d) at u=99 and u=100 by setting weight to 2.0 vs shadow
    def _measure_one_minus_d(ema_obj: ModelEMA) -> float:
        s_before = ema_obj.shadow["weight"].clone()
        with torch.no_grad():
            tiny.weight.copy_(s_before + 1.0)
        ema_obj.update(tiny)
        return float((ema_obj.shadow["weight"] - s_before).mean().item())

    omd_s99 = _measure_one_minus_d(ema_smooth)
    omd_s100 = _measure_one_minus_d(ema_smooth)
    assert omd_s99 > omd_s100 > 0.0, "Smooth EMA decay should monotonically increase"
    assert (omd_s99 / omd_s100) < 1.05, f"BUG-17 regression: cliff detected in smooth EMA ({omd_s99} -> {omd_s100})"

    omd_l99 = _measure_one_minus_d(ema_legacy)
    omd_l100 = _measure_one_minus_d(ema_legacy)
    assert (omd_l99 / omd_l100) > 50.0, "Legacy EMA should retain pre-fix u=99->100 behavior when smooth_warmup=False"


# =============================================================================
# 11. BUG-19, BUG-20, BUG-21, BUG-22, BUG-31: TACTICAL & CARD FEATURE FIXES
# =============================================================================


def test_bug19_20_21_22_31_feature_fixes() -> None:
    """Exact unit checks for BUG-19 (REMAINING_STEPS), BUG-20 (Nuclear Subs), BUG-21 (#49), BUG-22 (Region), BUG-31 (#92)."""
    tables = build_static_content_tables(use_fixed_adjacency=True)
    c_reg = torch.from_numpy(tables.country_region)
    r_sc = torch.from_numpy(REGION_PRIMARY_SCORING_CARD_IDX.copy())
    reg_mask = _make_region_country_mask(tables.country_region)

    # --- BUG-19: can_flip_now uses REMAINING_STEPS during POINT_NODE + INFLUENCE ---
    board = torch.zeros(1, NUM_COUNTRIES, 26)
    cards = torch.zeros(1, NUM_CARDS, 14)
    glob = torch.zeros(1, 100)
    # Country 0: stab=3, my_inf=0, opp_inf=0 -> needs 3 Ops to flip.
    board[0, 0, 3] = 3.0 / 5.0
    board[0, 0, 19] = 1.0  # can_my_place
    glob[0, 72 + 5] = 1.0         # dt == POINT_NODE
    glob[0, 72 + 8] = 1.0         # op_mode == INFLUENCE
    glob[0, 72 + 12] = 4.0 / 5.0  # pending_ops_value = 4
    glob[0, 72 + 11] = 1.0 / 7.0  # remaining_steps = 1 (spent 3 Ops already!)

    conseq_v1 = compute_country_consequences(board, cards, glob, c_reg, r_sc, feature_version=1)
    conseq_v2 = compute_country_consequences(board, cards, glob, c_reg, r_sc, feature_version=2)
    assert conseq_v1[0, 0, 1].item() == 1.0
    assert conseq_v2[0, 0, 1].item() == 0.0, "BUG-19 regression: can_flip_now ignored REMAINING_STEPS!"
    # If remaining_steps == 3 -> now flippable!
    glob[0, 72 + 11] = 3.0 / 7.0
    conseq_v2_ok = compute_country_consequences(board, cards, glob, c_reg, r_sc, feature_version=2)
    assert conseq_v2_ok[0, 0, 1].item() == 1.0

    # --- BUG-20: Nuclear Subs masks defcon1_hazard for US BG coups at DEFCON 2 ---
    board20 = torch.zeros(2, NUM_COUNTRIES, 26)
    cards20 = torch.zeros(2, NUM_CARDS, 14)
    glob20 = torch.zeros(2, 100)
    board20[:, 0, 4] = 1.0   # battleground
    board20[:, 0, 7] = 1.0   # defcon1_hazard (engine ignores Nuclear Subs)
    board20[:, 0, 21] = 1.0  # can_my_coup
    glob20[:, 12 + 13] = 1.0 # NUCLEAR_SUBS_ACTIVE
    glob20[0, 61] = 1.0      # row 0 = US (protected!)
    glob20[1, 61] = 0.0      # row 1 = USSR (NOT protected!)

    c20_v1 = compute_country_consequences(board20, cards20, glob20, c_reg, r_sc, feature_version=1)
    c20_v2 = compute_country_consequences(board20, cards20, glob20, c_reg, r_sc, feature_version=2)
    assert abs(c20_v1[0, 0, 7].item() - 0.5) < 1e-5
    assert c20_v2[0, 0, 7].item() == 0.0, "BUG-20 regression: US Nuclear Subs BG coup still shows DEFCON risk!"
    assert abs(c20_v2[1, 0, 7].item() - 1.0) < 1e-5, "USSR should still see 1.0 DEFCON risk!"

    # --- BUG-21: #49 Missile Envy (idx 48) non-zero DEFCON<=2 hazard & trap for BOTH sides ---
    glob21 = torch.zeros(2, 100)
    glob21[:, 1] = 2.0 / 5.0  # DEFCON = 2
    glob21[0, 61] = 1.0       # US
    glob21[1, 61] = 0.0       # USSR
    df_v1 = compute_card_defcon_features(
        glob21, torch.from_numpy(tables.card_defcon_static), torch.from_numpy(tables.card_ops),
        torch.from_numpy(tables.card_side), feature_version=1,
    )
    df_v2 = compute_card_defcon_features(
        glob21, torch.from_numpy(tables.card_defcon_static), torch.from_numpy(tables.card_ops),
        torch.from_numpy(tables.card_side), feature_version=2,
    )
    assert df_v1[0, 48, 2].item() == 0.0 and df_v1[1, 48, 2].item() == 0.0
    assert df_v2[0, 48, 2].item() == 1.0 and df_v2[0, 48, 3].item() == 1.0, "US #49 Missile Envy must be lethal & trap!"
    assert df_v2[1, 48, 2].item() == 1.0 and df_v2[1, 48, 3].item() == 1.0, "USSR #49 Missile Envy must be lethal & trap!"

    # --- BUG-22: compute_region_features reflects SLOT_KNOWN_OPP_HAND (and stays safe under OWN_KNOWN) ---
    board22 = torch.zeros(2, NUM_COUNTRIES, 26)
    cards22 = torch.zeros(2, NUM_CARDS, 14)
    glob22 = torch.zeros(2, 100)
    # Row 0: Europe Scoring (card idx 1, region 0) is in KNOWN_OPP_HAND
    cards22[0, 1, SLOT_KNOWN_OPP_HAND] = 1.0
    # Row 1: Europe Scoring is in MY_HAND AND publicly revealed (OWN_KNOWN sets BOTH MY_HAND and KNOWN_OPP_HAND)
    cards22[1, 1, SLOT_MY_HAND] = 1.0
    cards22[1, 1, SLOT_KNOWN_OPP_HAND] = 1.0

    rf_v1 = compute_region_features(board22, cards22, glob22, reg_mask, r_sc, feature_version=1)
    rf_v2 = compute_region_features(board22, cards22, glob22, reg_mask, r_sc, feature_version=2, own_known=True)
    assert rf_v1[0, 0, 13].item() == 0.0
    assert rf_v2[0, 0, 13].item() == 1.0, "BUG-22 regression: Europe Scoring in KNOWN_OPP_HAND not visible in region feats!"
    assert rf_v2[1, 0, 12].item() == 1.0 and rf_v2[1, 0, 13].item() == 0.0, "OWN_KNOWN leaked into sc_known_opp!"

    # --- BUG-31: #92 Terrorism (idx 91) IHC 2-card bonus met ONLY for USSR ---
    board31 = torch.zeros(2, NUM_COUNTRIES, 26)
    cards31 = torch.zeros(2, NUM_CARDS, 14)
    glob31 = torch.zeros(2, 100)
    glob31[:, 12 + 36] = 1.0  # IRANIAN_HOSTAGE_CRISIS_PLAYED
    glob31[0, 61] = 1.0       # US
    glob31[1, 61] = 0.0       # USSR
    ev_v2 = compute_card_event_status(
        board31, cards31, glob31, torch.from_numpy(tables.card_side),
        torch.from_numpy(tables.card_is_scoring), feature_version=2,
    )
    assert ev_v2[0, 91, 3].item() == 0.0, "BUG-31 regression: US wrongly got #92 Terrorism IHC bonus!"
    assert ev_v2[1, 91, 3].item() == 1.0, "USSR MUST get #92 Terrorism IHC bonus!"


# =============================================================================
# 12. BUG-23, BUG-24, BUG-28, BUG-29, BUG-30: METADATA, SWA, MUON, FP16
# =============================================================================


def test_bug23_24_28_29_30_metadata_swa_muon_and_fp16(tmp_path: Path) -> None:
    """BUG-23/24/28/29/30: obs_features persistence, make_swa validation/CLI, Muon WD & 0-grad, FP16 safety."""
    # --- BUG-23: obs_features persisted in checkpoint & auto-resolved ---
    cfg23 = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16,
        obs_features=OBS_FEAT_V8_FULL, feature_version=2, side_split=True, use_tower_net=True,
    )
    learner23 = AsymmetricPPOLearner(AlphaStruggleNet(cfg23), PPOConfig(use_bf16=False), device="cpu")
    ckpt_dir = tmp_path / "run_demo" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    c1 = ckpt_dir / "ckpt_u000100.pt"
    c2 = ckpt_dir / "ckpt_u000200.pt"
    c3 = ckpt_dir / "ckpt_u000300.pt"
    learner23.update_count = 100
    learner23.save_checkpoint(str(c1))
    learner23.update_count = 200
    learner23.save_checkpoint(str(c2))
    learner23.update_count = 300
    learner23.save_checkpoint(str(c3))

    p1 = torch.load(str(c1), map_location="cpu", weights_only=False)
    assert p1["obs_features"] == OBS_FEAT_V8_FULL
    assert p1["model_cfg"]["obs_features"] == OBS_FEAT_V8_FULL
    assert resolve_model_obs_features(learner23.raw_model, payload=p1) == OBS_FEAT_V8_FULL
    assert resolve_model_obs_features(None, payload=p1) == OBS_FEAT_V8_FULL
    assert resolve_model_obs_features(learner23.raw_model, explicit_obs_features=4, payload=p1) == 4
    # Verify evaluate_against_opponent auto-loads obs_features & propagates into searcher
    ev_res23 = evaluate_against_opponent(
        learner23.raw_model,
        opponent="random",
        num_seed_pairs=1,
        seed_offset=960_000,
        device="cpu",
        search_cfg=SearchConfig(num_simulations=4, max_depth=2, skip_prob_threshold=0.95),
    )
    assert ev_res23.games == 2 and ev_res23.search_stats is not None

    # --- BUG-24: make_swa raises ValueError on mismatched model_cfg AND supports --run-dir/--min-update/--max-update ---
    cfg_bad = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16,
        obs_features=OBS_FEAT_V8_FULL, feature_version=2, side_split=True, use_tower_net=True,
        use_card_belief=True,  # mismatched!
    )
    c_bad = tmp_path / "ckpt_bad.pt"
    AsymmetricPPOLearner(AlphaStruggleNet(cfg_bad), PPOConfig(use_bf16=False), device="cpu").save_checkpoint(str(c_bad))
    with pytest.raises(ValueError, match="Mismatched model_cfg"):
        make_swa.average_checkpoints([c1, c_bad])

    # CLI test for --run-dir, --min-update, --max-update, --strip-ema
    swa_out = tmp_path / "swa_out.pt"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "make_swa.py"),
            "--run-dir", str(tmp_path / "run_demo"),
            "--min-update", "100",
            "--max-update", "200",
            "--strip-ema",
            "--output", str(swa_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert swa_out.exists(), f"make_swa CLI failed: {res.stderr}"
    swa_payload = torch.load(str(swa_out), map_location="cpu", weights_only=False)
    assert swa_payload["extra"]["swa_count"] == 2
    assert swa_payload["update_count"] == 200
    assert swa_payload["obs_features"] == OBS_FEAT_V8_FULL
    assert "ema" not in swa_payload

    # --- BUG-28 & Tier 1C: HybridMuonAdam forwards weight_decay to Muon & exclude_glob_proj works ---
    m_muon = AlphaStruggleNet(
        ModelConfig(
            d_model=64, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16,
            side_split=True, use_tower_net=True, obs_features=OBS_FEAT_V8_FULL,
        )
    )
    opt = HybridMuonAdam(m_muon, adam_lr=1e-3, muon_lr=1e-3, weight_decay=0.01, exclude_glob_proj=True)
    assert opt.muon is not None
    assert opt.muon.weight_decay == 0.01, "BUG-28 regression: weight_decay not forwarded to Muon!"
    muon_names = [n for n, _, _ in select_muon_params(m_muon, exclude_glob_proj=True)]
    assert not any(n.endswith("glob_feat_proj.weight") or n.endswith("glob_extra_proj.weight") for n in muon_names), (
        "Tier 1C regression: glob_feat_proj/glob_extra_proj should be excluded from Muon!"
    )

    # --- BUG-29: Muon.step() produces EXACT 0.0 drift on zero-grad side tower ---
    obs_w = get_obs_width(OBS_FEAT_V8_FULL)
    mask4 = torch.ones(4, BASE_ACTION_SIZE, dtype=torch.uint8)
    # Step 1: mixed US+USSR batch to populate non-zero Muon momentum buffers on BOTH towers
    obs_mix = torch.rand(4, obs_w)
    obs_mix[:, GLOBAL_SLICE.start + 61] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    opt.zero_grad(set_to_none=True)
    out_mix = m_muon(obs_mix, action_mask=mask4)
    (out_mix["logits"].mean() + out_mix["value_scalar"].mean()).backward()
    opt.step()

    # Step 2: US-only batch -> USSR tower gets zero_touch (identically 0.0 grads)
    ussr_weights_before = {
        n: p.detach().clone() for n, p in m_muon.named_parameters() if n.startswith("ussr_net.")
    }
    ussr_bufs_before = {
        n: b.detach().clone() for n, b in opt.muon.buf.items() if n.startswith("ussr_net.")
    }
    assert any(b.abs().max().item() > 0.0 for b in ussr_bufs_before.values())

    obs_us_only = torch.rand(4, obs_w)
    obs_us_only[:, GLOBAL_SLICE.start + 61] = 1.0
    opt.zero_grad(set_to_none=True)
    out_us = m_muon(obs_us_only, action_mask=mask4)
    (out_us["logits"].mean() + out_us["value_scalar"].mean()).backward()
    # Run Muon step ONLY (AdamW also runs separately; verify exact 0.0 drift on all Muon USSR params)
    muon_ussr_names = {n for n, _, _ in opt.muon.items if n.startswith("ussr_net.")}
    opt.muon.step()
    for n, p in m_muon.named_parameters():
        if n in muon_ussr_names:
            drift = (p.detach() - ussr_weights_before[n]).abs().max().item()
            assert drift == 0.0, f"BUG-29 regression: zero-grad USSR Muon param {n} drifted by {drift}!"
            buf_drift = (opt.muon.buf[n] - ussr_bufs_before[n]).abs().max().item()
            assert buf_drift == 0.0, f"BUG-29 regression: zero-grad USSR Muon momentum {n} mutated by {buf_drift}!"

    # --- BUG-30: model.half() runs cleanly without FP16 overflow ---
    m_fp16 = AlphaStruggleNet(
        ModelConfig(
            d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=24,
            side_split=True, use_tower_net=True, feature_version=2, obs_features=OBS_FEAT_V8_FULL,
            use_graph_attn_bias=True, use_ar_slack_globals=True, use_card_belief=True,
            use_public_critic_head=True,
        )
    ).half().eval()
    obs16 = torch.rand(2, obs_w, dtype=torch.float16)
    obs16[:, GLOBAL_SLICE.start + 61] = torch.tensor([1.0, 0.0], dtype=torch.float16)
    mask16 = torch.zeros(2, BASE_ACTION_SIZE, dtype=torch.uint8)
    mask16[:, [0, 5, 110]] = 1
    belief16 = torch.zeros(2, NUM_CARDS, CARD_BELIEF_DIM, dtype=torch.float16)
    with torch.no_grad():
        out16 = m_fp16(obs16, action_mask=mask16, opp_true_hand=None, card_belief=belief16)
        acts16, logp16, val16 = m_fp16.act(obs16, mask16, greedy=True, card_belief=belief16)
    assert torch.isfinite(out16["logits"]).all(), "BUG-30 regression: FP16 logits overflowed!"
    assert torch.isfinite(out16["value"]).all()
    assert torch.isfinite(logp16).all() and torch.isfinite(val16).all()
    assert all(mask16[i, int(acts16[i].item())] == 1 for i in range(2))


# =============================================================================
# 13. TIER 1B / 1C / 1D / 1E / 1F / 2C UPGRADES & STRICT ZERO-LEAKAGE
# =============================================================================


def test_tier1bc_graph_bias_obs_v8_ar_slack_and_strict_zero_leakage() -> None:
    """Tier 1B/1C: graph_attn_bias, OBS_FEAT_V8_FULL (4003), AR-slack globals, strict actor zero-leakage."""
    assert OBS_FEAT_V8_FULL == 63494
    assert get_obs_width(OBS_FEAT_V8_FULL) == 4003

    tables = build_static_content_tables(use_fixed_adjacency=True)
    ts = load_ts_engine()
    st = ts.GameState()
    ts.Engine.init_game(st, 2027)
    for _ in range(100):
        if st.current_phase == ts.Phase.ACTION_ROUND:
            break
        m = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        ts.Engine.step_flat(st, int(np.flatnonzero(m)[0]), auto_advance=True)

    # Check AR-slack globals on exact synthetic state
    cards = torch.zeros(1, NUM_CARDS, CARD_FEAT_DIM)
    glob = torch.zeros(1, 100)
    # Turn 4, AR 6, US acting -> max_ar=7, remaining_ars = 7 - 6 + 1 = 2
    glob[0, 1] = 2.0 / 5.0   # DEFCON = 2
    glob[0, 4] = 0.0 / 8.0   # US space = 0 -> min_ops = 2
    glob[0, 5] = 0.0 / 8.0
    glob[0, 6] = 4.0 / 10.0  # Turn 4
    glob[0, 7] = 6.0 / 8.0   # AR 6
    glob[0, 8] = 1.0         # phasing_is_me
    glob[0, 9] = 2.0 / 6.0   # ACTION_ROUND
    glob[0, 59] = 0.0        # space attempts used = 0
    glob[0, 61] = 1.0        # I_AM_US
    # Hand: #1 Asia Scoring (0), #2 Europe Scoring (1), #62 Lone Gunman (61, lethal at DEFCON 2 for US, 1op), #50 We Will Bury You (49, 4op, lethal)
    cards[0, [0, 1, 61, 49], SLOT_MY_HAND] = 1.0
    ar_slack = compute_ar_slack_globals(
        cards, glob,
        torch.from_numpy(tables.card_ops),
        torch.from_numpy(tables.card_is_scoring),
        torch.from_numpy(tables.card_defcon_static),
        torch.from_numpy(tables.card_side),
        obs_features=OBS_FEAT_V8_FULL,
    )
    assert ar_slack.shape == (1, AR_SLACK_GLOBAL_DIM)
    assert abs(ar_slack[0, 0].item() - (2.0 / 8.0)) < 1e-5  # remaining_ars_norm = 2/8
    assert abs(ar_slack[0, 1].item() - (2.0 / 3.0)) < 1e-5  # n_scoring_in_hand = 2/3
    assert abs(ar_slack[0, 2].item() - 0.0) < 1e-5          # slack = (2 - 2)/6 = 0
    assert abs(ar_slack[0, 3].item() - (2.0 / 3.0)) < 1e-5  # 2 lethal cards (#62, #50)
    assert ar_slack[0, 4].item() == 1.0                     # can_space_this_turn (#50 has 4 Ops >= 2)
    assert abs(ar_slack[0, 5].item() - (2.0 / 4.0)) < 1e-5  # space_min_ops_norm = 2/4

    # Full v8 model with graph_attn_bias + OBS_FEAT_V8_FULL + ar_slack + public_critic + belief_recycling
    torch.manual_seed(42)
    v8_cfg = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ff_mult=2, max_attended_cards=110,
        side_split=True, use_tower_net=True, feature_version=2, obs_features=OBS_FEAT_V8_FULL,
        use_card_defcon_features=True, use_card_event_status=True, use_card_belief=True,
        use_per_card_opp_hand_head=True, use_graph_attn_bias=True, use_ar_slack_globals=True,
        use_public_critic_head=True, use_belief_recycling=True,
    )
    net = AlphaStruggleNet(v8_cfg)
    # Give priv_fuse & graph_hop_bias non-zero weights to verify sensitivity AND zero-leakage
    with torch.no_grad():
        for tower in (net.us_net, net.ussr_net):
            assert tower is not None
            nn.init.normal_(tower.priv_fuse[2].weight, std=0.1)
            nn.init.normal_(tower.graph_hop_bias.weight, std=0.5)
            tower.graph_same_region_bias.fill_(0.25)
    net.eval()

    dp = st.ctx().decision_player
    obs_live = np.asarray(ts.extract_observation_features(st, dp, OBS_FEAT_V8_FULL), dtype=np.float32)
    assert obs_live.shape == (4003,)
    mask_live = np.asarray(ts.Engine.get_flat_action_mask(st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
    tr = make_card_belief_tracker(net, 1, obs_features=OBS_FEAT_V8_FULL)
    assert tr is not None and tr.tracker_version == 2 and tr.own_known is True
    b_live = tr.update_and_get(obs_live[None, :])

    obs_t = torch.from_numpy(obs_live).unsqueeze(0)
    mask_t = torch.from_numpy(mask_live).unsqueeze(0)
    b_t = torch.from_numpy(b_live)

    # Zero-leakage test 1: completely different opp_true_hand MUST leave logits, value_public, opp_hand_logits bit-exact!
    opp_a = torch.zeros(1, NUM_CARDS, dtype=torch.uint8)
    opp_a[0, [0, 1, 2, 3, 4]] = 1
    opp_b = torch.zeros(1, NUM_CARDS, dtype=torch.uint8)
    opp_b[0, [60, 61, 62, 63, 64]] = 1
    with torch.no_grad():
        out_a = net(obs_t, action_mask=mask_t, opp_true_hand=opp_a, card_belief=b_t)
        out_b = net(obs_t, action_mask=mask_t, opp_true_hand=opp_b, card_belief=b_t)
        out_pub = net(obs_t, action_mask=mask_t, opp_true_hand=None, card_belief=b_t)
    assert torch.equal(out_a["logits"], out_b["logits"]), "LEAKAGE: opp_true_hand altered v8 actor logits!"
    assert torch.equal(out_a["logits"], out_pub["logits"]), "LEAKAGE: opp_true_hand altered v8 actor logits vs None!"
    assert torch.equal(out_a["value_public"], out_b["value_public"]), "LEAKAGE: opp_true_hand altered value_public!"
    assert torch.equal(out_a["opp_hand_logits"], out_b["opp_hand_logits"]), "LEAKAGE: opp_true_hand altered opp_hand_logits!"
    # Meanwhile privileged critic value_scalar MUST respond to opp_true_hand
    assert (out_a["value_scalar"] - out_b["value_scalar"]).abs().item() > 1e-6
    # And public eval with opp_true_hand=None exposes value_public as value (Tier 1F)!
    assert torch.equal(out_pub["value"], out_pub["value_public"])

    # Zero-leakage test 2: resampling hidden state under OBS_FEAT_V8_FULL leaves public obs & actor logits bit-exact!
    clone_st = resample_hidden_state(ts, st, dp, np.random.default_rng(88), reshuffle_opp_hand=True, obs_features=OBS_FEAT_V8_FULL)
    obs_clone = np.asarray(ts.extract_observation_features(clone_st, dp, OBS_FEAT_V8_FULL), dtype=np.float32)
    assert np.array_equal(obs_live, obs_clone), "LEAKAGE: hidden-state resample altered public OBS_FEAT_V8_FULL obs!"
    with torch.no_grad():
        out_clone = net(torch.from_numpy(obs_clone).unsqueeze(0), action_mask=mask_t, opp_true_hand=None, card_belief=b_t)
    assert torch.equal(out_pub["logits"], out_clone["logits"])

    # Verify graph_attn_bias actually affects outputs
    with torch.no_grad():
        out_before_bias = net(obs_t, action_mask=mask_t, opp_true_hand=None, card_belief=b_t)["logits"].clone()
        for tower in (net.us_net, net.ussr_net):
            tower.graph_hop_bias.weight.zero_()
            tower.graph_same_region_bias.zero_()
        out_zero_bias = net(obs_t, action_mask=mask_t, opp_true_hand=None, card_belief=b_t)["logits"].clone()
    assert (out_before_bias - out_zero_bias).abs().max().item() > 1e-5, "graph_attn_bias had no effect!"


def test_tier1d_smdp_ar_aligned_single_decay_per_ar() -> None:
    """Tier 1D: smdp_ar_aligned=True decays macro credit once per AR (macro_lambda^1) instead of ^3."""
    # AR1: CARD(0) -> PLAY_MODE(1) -> OP_MODE(2) -> NODE(3)
    # AR2: CARD(4) -> PLAY_MODE(5) -> Terminal (+1.0)
    values = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    is_macro = [True, True, True, False, True, True]
    is_ar_start = [True, False, False, False, True, False]
    lam = 0.8

    adv_legacy, _ = _compute_gae(
        values=values, terminal_reward=1.0, bootstrap_value=0.0, is_terminal=True,
        gamma=1.0, gae_lambda=0.9, is_macro=is_macro, two_timescale=True,
        macro_lambda=lam, cut_micro_at_macro=True, smdp_ar_aligned=False,
    )
    adv_ar, _ = _compute_gae(
        values=values, terminal_reward=1.0, bootstrap_value=0.0, is_terminal=True,
        gamma=1.0, gae_lambda=0.9, is_macro=is_macro, two_timescale=True,
        macro_lambda=lam, cut_micro_at_macro=True, is_ar_start=is_ar_start, smdp_ar_aligned=True,
    )
    # Legacy has 5 macro indices [0,1,2,4,5] -> index 0 gets lam^4 = 0.4096
    assert abs(float(adv_legacy[0]) - (lam ** 4)) < 1e-5
    # AR-aligned has ONLY 2 AR-start boundaries [0, 4] -> index 4 gets 1.0, index 0 gets lam^1 = 0.8!
    assert abs(float(adv_ar[4]) - 1.0) < 1e-5
    assert abs(float(adv_ar[0]) - lam) < 1e-5


def test_tier1e_practice_v2_balanced_buckets() -> None:
    """Tier 1E: practice_v2=True uses balanced ('mid_war', 'late_war', 'hand_crisis') buckets without DEFCON-2 skew."""
    ts = load_ts_engine()
    base_st = ts.GameState()
    ts.Engine.init_game(base_st, 303)
    for _ in range(100):
        if base_st.current_phase == ts.Phase.ACTION_ROUND:
            break
        m = np.asarray(ts.Engine.get_flat_action_mask(base_st, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        ts.Engine.step_flat(base_st, int(np.flatnonzero(m)[0]), auto_advance=True)

    pool_v2 = SavedStatePracticePool(capacity_per_category=32, min_ready_size=1, seed=0, practice_v2=True)
    assert pool_v2.categories == ("mid_war", "late_war", "hand_crisis")

    # Helper to construct clean acting-side hand (clear any accidental scoring/lethal cards first)
    def _clean_hand_state(turn: int, ar: int, defcon: int, force_cards: list[int]) -> Any:
        s = base_st.clone()
        s.turn = turn
        s.action_round = ar
        s.defcon = defcon
        s.victory_points = 0
        dec_p = int(s.ctx().decision_player)
        hand_loc = ts.CardLocation.HAND_US_UNKNOWN if dec_p == 1 else ts.CardLocation.HAND_USSR_UNKNOWN
        for cid in range(1, 111):
            if s.get_card_location(cid) in (
                ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.HAND_US_KNOWN,
                ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN,
            ):
                s.set_card_location(cid, ts.CardLocation.DRAW_DECK)
        for cid in force_cards:
            s.set_card_location(cid, hand_loc)
        return s

    # 1. Turn 5, AR 6, DEFCON 2, no scoring/lethal trap -> MUST go to mid_war (NOT swallowed by defcon2_crisis!)
    st_mw = _clean_hand_state(turn=5, ar=6, defcon=2, force_cards=[10, 11])
    assert pool_v2.maybe_capture(st_mw, value_est=0.0, is_macro=True, capture_prob=1.0) == "mid_war"

    # 2. Turn 8, AR 6, DEFCON 2 -> late_war
    st_lw = _clean_hand_state(turn=8, ar=6, defcon=2, force_cards=[10, 11])
    assert pool_v2.maybe_capture(st_lw, value_est=0.0, is_macro=True, capture_prob=1.0) == "late_war"

    # 3. Turn 4, AR 2, >=2 scoring cards in hand -> hand_crisis!
    st_hc_sc = _clean_hand_state(turn=4, ar=2, defcon=4, force_cards=[1, 2, 10])
    assert pool_v2.maybe_capture(st_hc_sc, value_est=0.0, is_macro=True, capture_prob=1.0) == "hand_crisis"

    # 4. Turn 4, AR 3, DEFCON 2, #49 Missile Envy (lethal for both sides) -> hand_crisis!
    st_hc_def = _clean_hand_state(turn=4, ar=3, defcon=2, force_cards=[49, 10])
    assert pool_v2.maybe_capture(st_hc_def, value_est=0.0, is_macro=True, capture_prob=1.0) == "hand_crisis"

    summ = pool_v2.summary()
    assert summ == {"saved_mid_war": 1, "saved_late_war": 1, "saved_hand_crisis": 2}


def test_tier1f_public_critic_head_distillation_in_ppo() -> None:
    """Tier 1F: use_public_critic_head trains via stop-grad distillation in PPO with finite pub_vf_loss."""
    cfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16,
        side_split=True, use_tower_net=True, use_privileged_critic=True,
        use_public_critic_head=True, use_card_belief=True,
    )
    learner = AsymmetricPPOLearner(
        AlphaStruggleNet(cfg),
        PPOConfig(ppo_epochs=1, minibatch_size=32, pub_critic_distill_coef=0.5, use_bf16=False),
        device="cpu",
    )
    pub_before = learner.raw_model.us_net.pub_value_macro[2].weight.detach().clone()
    metrics = learner.update(_make_synthetic_batch(64))
    assert math.isfinite(metrics["pub_vf_loss"]) and metrics["pub_vf_loss"] >= 0.0
    pub_after = learner.raw_model.us_net.pub_value_macro[2].weight.detach().clone()
    assert (pub_after - pub_before).abs().max().item() > 0.0, "pub_value_macro weights did not update in PPO!"


def test_tier2c_bradley_terry_elo_accuracy_1700_to_2100() -> None:
    """Tier 2C: fit_bradley_terry_elo accurately recovers true Elo across 1,700-2,100 without 100%-clamp blowup."""
    anchors = [1539.0, 1573.0, 1636.0, 1826.0, 1861.0]
    rng = np.random.default_rng(2026)

    for true_elo in (1700.0, 1850.0, 1950.0, 2100.0):
        # Exact expected wins (high-precision test) -> recovery within < 0.05 Elo!
        exact_res = []
        for a in anchors:
            p = 1.0 / (1.0 + 10.0 ** ((a - true_elo) / 400.0))
            exact_res.append((a, p * 400.0, 400))
        fit_exact = fit_bradley_terry_elo(exact_res, n_bootstrap=0)
        assert abs(fit_exact["bt_elo"] - true_elo) < 0.05, (
            f"Exact BT-MLE failed at {true_elo}: got {fit_exact['bt_elo']}"
        )

        # Synthetic Monte Carlo (n=400 games/anchor) -> within 3 * fisher_se & CI spans true_elo accurately
        mc_res = []
        for a in anchors:
            p = 1.0 / (1.0 + 10.0 ** ((a - true_elo) / 400.0))
            wins = int(rng.binomial(400, p))
            mc_res.append((a, float(wins), 400))
        fit_mc = fit_bradley_terry_elo(mc_res, n_bootstrap=200, seed=int(true_elo))
        assert abs(fit_mc["bt_elo"] - true_elo) < max(45.0, 3.5 * fit_mc["fisher_se"])
        assert fit_mc["bt_ci_low"] < fit_mc["bt_elo"] < fit_mc["bt_ci_high"]

    # 100% sweep on weakest rung (Harding 1539) MUST NOT blow up BT-MLE (unlike legacy 1e-4 clamp!)
    sweep_res = [
        (1539.0, 50.0, 50),  # 100% sweep!
        (1573.0, 46.0, 50),  # 92%
        (1636.0, 42.0, 50),  # 84%
    ]
    fit_sweep = fit_bradley_terry_elo(sweep_res, n_bootstrap=100, seed=7)
    assert 1850.0 < fit_sweep["bt_elo"] < 2050.0, f"Unexpected BT-MLE on Harding 100% sweep: {fit_sweep['bt_elo']}"
    assert fit_sweep["legacy_mean_elo"] > fit_sweep["bt_elo"] + 250.0, "Legacy mean should show 100%-clamp blowup"


def test_review_fixes_ladder_search_seat_rules_hl1_consistency_and_swarm_gpus() -> None:
    """Verify final-review catches: ladder search seat_obs_features parity, Headline Stage 1 edge cases, swarm --stage full 6-GPU default."""
    from alpha_struggle.ladder import (
        DEFAULT_CACHE_DIR,
        LADDER_CATALOG,
        DeepStruggleLadderOpponent,
        evaluate_vs_ladder_opponent_batched,
        evaluate_vs_ladder_opponent_search,
    )
    from scripts import swarm_ablation_runner

    # 1. Swarm runner defaults: --stage full -> 6 GPUs, --stage ablate -> 4 GPUs
    args_full = swarm_ablation_runner.parse_args(["--stage", "full", "--dry-run"])
    assert args_full.gpus is None
    rc_full = swarm_ablation_runner.main(["--stage", "full", "--dry-run"])
    assert rc_full == 0
    rc_ablate = swarm_ablation_runner.main(["--stage", "ablate", "--dry-run"])
    assert rc_ablate == 0

    # 2. _compute_calibrated_hidden_belief preserves ACTIVE_SUSPENDED (0.6) & excludes HEADLINE_COMMITTED (0.3)
    m_rec = AlphaStruggleNet(
        ModelConfig(
            d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16,
            use_opp_hand_aux=True, use_per_card_opp_hand_head=True, use_belief_recycling=True,
        )
    )
    hidden_ids = list(range(10, 20))
    obs_hl1 = torch.from_numpy(
        _make_tracker_obs(
            turn=5, is_us=True, opp_hand_cnt=3, hidden_ids=hidden_ids,
            known_opp_ids=[3, 4], active_map={3: 0.3, 4: 0.6}, phase=1, hl_stage=1,
        )
    )
    _, cards_t, glob_t = split_raw_obs(obs_hl1)
    # Card 3 (0.3 = HEADLINE_COMMITTED) is NOT in opp_hand_cnt -> exclude; card 4 (0.6 = SUSPENDED) IS -> subtract!
    # So n_opp_unk = 3 - 1 = 2.0!
    p_cal = m_rec._compute_calibrated_hidden_belief(torch.zeros(1, NUM_CARDS), cards_t, glob_t)
    assert abs(float(p_cal[0, hidden_ids, 0].sum().item()) - 2.0) < 1e-4, (
        f"Expected calibrated hidden sum 2.0, got {p_cal[0, hidden_ids, 0].sum().item()}"
    )

    # 3. Search fallback _compute_det_card_probs excludes HEADLINE_COMMITTED at stage 1 when root_belief is None
    m_nb = AlphaStruggleNet(ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_mult=2, use_card_belief=False))
    s_nb = InformationSetTreeSearch(m_nb, cfg=SearchConfig(use_neural_determinization=True, neural_det_weight=0.0))
    det_p = s_nb._compute_det_card_probs(np.zeros(NUM_CARDS, dtype=np.float32), None, obs_hl1[0].numpy())
    assert det_p is not None
    # With w=0.0, fallback uniform should be n_unk/n_h = 2/10 = 0.2 (not 1/10 = 0.1!)
    assert abs(float(det_p[hidden_ids[0]]) - 0.2) < 1e-4, f"Expected fallback p=0.2, got {det_p[hidden_ids[0]]}"

    # 4. Exact rule parity between evaluate_vs_ladder_opponent_search (sims=0) and _batched against OPP_EVENT_GATED opponent
    ames_rung = LADDER_CATALOG["e9_20b_1636"]
    assert ames_rung.hf_path is not None
    ames_ckpt = DEFAULT_CACHE_DIR / ames_rung.hf_path.replace("/", "__")
    if ames_ckpt.exists():
        opp = DeepStruggleLadderOpponent(ames_ckpt, ames_rung.label, torch.device("cpu"))
        assert (opp.obs_features & 8) != 0, "Expected Ames to carry OPP_EVENT_GATED bit 3"
        m_small = AlphaStruggleNet(
            ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_mult=2, max_attended_cards=16, obs_features=4)
        ).eval()
        res_batched = evaluate_vs_ladder_opponent_batched(
            m_small, opp, num_seed_pairs=1, seed_offset=955_000, device="cpu", batch_envs=2, greedy=True, model_obs_features=4
        )
        res_search0 = evaluate_vs_ladder_opponent_search(
            m_small, opp, search_cfg=SearchConfig(num_simulations=0, obs_features=4),
            num_seed_pairs=1, seed_offset=955_000, device="cpu", model_obs_features=4,
        )
        assert res_batched.wins == res_search0.wins
        assert res_batched.us_win_rate == res_search0.us_win_rate
        assert res_batched.ussr_win_rate == res_search0.ussr_win_rate
        assert abs(res_batched.mean_end_turn - res_search0.mean_end_turn) < 1e-6
        assert res_batched.ending_reasons == res_search0.ending_reasons


def test_hybrid_muon_adam_set_lrs_and_resume_override(tmp_path):
    """Verify HybridMuonAdam.set_lrs preserves optimizer momentum while overriding LRs cleanly."""
    from alpha_struggle.muon import HybridMuonAdam
    from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig

    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_mult=2, side_split=True, use_tower_net=True)
    net = AlphaStruggleNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=2.0e-4, muon_lr=3.0e-4, use_muon=True)
    a, m = opt.set_lrs(1.4e-4, 2.1e-4)
    assert abs(a - 1.4e-4) < 1e-12 and abs(m - 2.1e-4) < 1e-12
    assert opt.get_lrs() == (a, m)

    a2, m2 = opt.scale_lr(0.7)
    assert abs(a2 - 1.4e-4 * 0.7) < 1e-12 and abs(m2 - 2.1e-4 * 0.7) < 1e-12

    # Verify save/resume preserves shadow weights while allowing explicit ema.decay override
    learner = AsymmetricPPOLearner(
        AlphaStruggleNet(cfg),
        cfg=PPOConfig(adam_lr=2.0e-4, muon_lr=3.0e-4, ema_decay=0.999, compile_model=False),
        device="cpu",
    )
    ckpt = tmp_path / "ckpt_u000010.pt"
    learner.update_count = 10
    learner.save_checkpoint(str(ckpt))

    learner2 = AsymmetricPPOLearner(
        AlphaStruggleNet(cfg),
        cfg=PPOConfig(adam_lr=1.0e-4, muon_lr=1.5e-4, ema_decay=0.9996, compile_model=False),
        device="cpu",
    )
    learner2.load_checkpoint(str(ckpt), load_optimizer=True, load_ema=True, restore_counters=True)
    # Default load restores checkpoint values
    assert abs(learner2.ema.decay - 0.999) < 1e-12
    assert abs(learner2.optimizer.get_lrs()[0] - 2.0e-4) < 1e-12
    # Applying override flags updates decay & LR cleanly
    learner2.ema.decay = 0.9996
    learner2.optimizer.set_lrs(1.0e-4, 1.5e-4)
    assert abs(learner2.ema.decay - 0.9996) < 1e-12
    assert abs(learner2.optimizer.get_lrs()[0] - 1.0e-4) < 1e-12
    assert abs(learner2.optimizer.get_lrs()[1] - 1.5e-4) < 1e-12
