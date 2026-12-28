#!/usr/bin/env python3
"""Main training script for AlphaStruggle (single-GPU, local smoke, or multi-GPU torchrun DDP)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.env import VectorizedSelfPlayCollector
from alpha_struggle.eval import EvalResult, evaluate_against_opponent, wilson_ci
from alpha_struggle.ladder import (
    LADDER_CATALOG,
    AlphaStruggleCheckpointOpponent,
    elo_delta_from_win_rate,
    evaluate_ladder_rung,
    evaluate_vs_ladder_opponent_batched,
    evaluate_vs_ladder_opponent_ddp,
    fit_bradley_terry_elo,
)
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.pfsp import PFSPOpponentPool
from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig
from alpha_struggle.practice import SavedStatePracticePool

_CKPT_UPDATE_RE = re.compile(r"ckpt_u(\d+)\.pt$")
_LEGACY_3BOSS_RUNGS = ("e8_13b_1539", "e81_b6_1573", "e9_20b_1636")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AlphaStruggle with AlphaDefect-style Asymmetric PPO + PFSP.")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "smoke_local.yaml"))
    p.add_argument("--run-dir", type=str, default=None, help="Output directory for logs and checkpoints.")
    p.add_argument("--device", type=str, default=None, help="Override device: auto, cuda, mps, cpu.")
    p.add_argument("--updates", type=int, default=None, help="Override total PPO updates.")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume (weights+opt+counters).")
    p.add_argument("--init-weights", type=str, default=None, help="Warm-start model weights (EMA if available) with fresh optimizer & counters.")
    p.add_argument("--seed", type=int, default=None, help="Override base random seed.")
    return p.parse_args()


def setup_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=45))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def resolve_device(spec: str | None, ddp: bool, local_rank: int) -> torch.device:
    if ddp:
        return torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    if spec is None or spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def _merge_eval_results(r1: EvalResult, r2: EvalResult) -> EvalResult:
    """Combine fixed-anchor and rotating-seed `EvalResult` objects cleanly (BUG-25)."""
    total_games = int(r1.games + r2.games)
    total_wins = float(r1.wins + r2.wins)
    wr = total_wins / max(total_games, 1)
    lo, hi = wilson_ci(total_wins, total_games)
    p1 = float(r1.games) * 0.5
    p2 = float(r2.games) * 0.5
    tot_p = max(p1 + p2, 1.0)
    us_wr = (r1.us_win_rate * p1 + r2.us_win_rate * p2) / tot_p
    ussr_wr = (r1.ussr_win_rate * p1 + r2.ussr_win_rate * p2) / tot_p
    mean_turn = (r1.mean_end_turn * r1.games + r2.mean_end_turn * r2.games) / max(total_games, 1)
    reasons = Counter(r1.ending_reasons)
    reasons.update(r2.ending_reasons)
    pair_scores: list[float] | None = None
    if r1.pair_scores is not None and r2.pair_scores is not None:
        pair_scores = list(r1.pair_scores) + list(r2.pair_scores)
    return EvalResult(
        opponent=r1.opponent,
        games=total_games,
        wins=total_wins,
        win_rate=wr,
        ci_low=lo,
        ci_high=hi,
        us_win_rate=us_wr,
        ussr_win_rate=ussr_wr,
        mean_end_turn=mean_turn,
        ending_reasons=dict(reasons),
        pair_scores=pair_scores,
    )


def _eval_with_optional_rotation(
    eval_fn: Callable[[int, int], EvalResult],
    num_seed_pairs: int,
    base_seed_offset: int,
    rotate_stride: int,
    eval_cycle: int,
) -> EvalResult:
    """Run fixed-offset eval, or combine fixed anchor + disjoint rotating seed offset (BUG-25)."""
    if rotate_stride <= 0 or num_seed_pairs <= 0:
        return eval_fn(num_seed_pairs, base_seed_offset)
    n_fixed = num_seed_pairs // 2
    n_rot = num_seed_pairs - n_fixed
    rot_offset = base_seed_offset + 100_000 + eval_cycle * rotate_stride
    if n_fixed == 0:
        return eval_fn(n_rot, rot_offset)
    r_fixed = eval_fn(n_fixed, base_seed_offset)
    r_rot = eval_fn(n_rot, rot_offset)
    return _merge_eval_results(r_fixed, r_rot)


def _select_resume_pfsp_checkpoints(
    ckpt_dir: Path,
    cur_update: int,
    pool_max_size: int,
    pool_add_every: int,
    max_seed_count: int = 16,
) -> list[Path]:
    """Select historical checkpoints strictly `<= cur_update` inside the recent PFSP window (BUG-18)."""
    if not ckpt_dir.is_dir():
        return []
    candidates: list[tuple[int, Path]] = []
    for p in sorted(ckpt_dir.glob("ckpt_u*.pt")):
        m = _CKPT_UPDATE_RE.search(p.name)
        if m is None:
            continue
        u_ckpt = int(m.group(1))
        if u_ckpt < cur_update:
            candidates.append((u_ckpt, p))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])
    window_span = max(1, int(pool_max_size)) * max(1, int(pool_add_every))
    min_u = max(0, int(cur_update) - window_span)
    in_window = [item for item in candidates if item[0] >= min_u]
    pool_cands = in_window if in_window else candidates
    k = min(max(1, int(pool_max_size) - 1), int(max_seed_count), len(pool_cands))
    idxs = np.linspace(0, len(pool_cands) - 1, num=k, dtype=int)
    return [pool_cands[i][1] for i in sorted(set(idxs.tolist()))]


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    ddp, rank, local_rank, world_size = setup_distributed()
    is_main = rank == 0
    device = resolve_device(args.device or cfg.get("device"), ddp, local_rank)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    train_cfg = cfg.get("train", {})
    total_updates = int(args.updates if args.updates is not None else train_cfg.get("total_updates", 1000))
    decisions_per_update = int(train_cfg.get("decisions_per_update", 4096))
    local_decisions = max(1, decisions_per_update // world_size)
    num_envs = int(train_cfg.get("num_envs_per_rank", 32))
    self_play_ratio = float(train_cfg.get("self_play_ratio", 0.5))
    obs_features = int(train_cfg.get("obs_features", 0))
    gamma = float(train_cfg.get("gamma", 1.0))
    gae_lambda = float(train_cfg.get("gae_lambda", 0.95))
    two_timescale_gae = bool(train_cfg.get("two_timescale_gae", False))
    macro_lambda = float(train_cfg.get("macro_lambda", 0.95))
    cut_micro_at_macro = bool(train_cfg.get("cut_micro_at_macro", True))
    smdp_ar_aligned = bool(train_cfg.get("smdp_ar_aligned", False))
    practice_ratio = float(train_cfg.get("practice_ratio", 0.0))
    practice_capacity = int(train_cfg.get("practice_capacity", 256))
    practice_v2 = bool(train_cfg.get("practice_v2", False))
    late_war_scenario_ratio = float(train_cfg.get("late_war_scenario_ratio", 0.0))
    late_war_scenario_jitter = float(train_cfg.get("late_war_scenario_jitter", 0.5))
    pool_add_every = int(train_cfg.get("pool_add_every", 25))
    pool_max_size = int(train_cfg.get("pool_max_size", 32))
    pfsp_uniform_mix = float(train_cfg.get("pfsp_uniform_mix", 0.05))
    pfsp_seat_aware = bool(train_cfg.get("pfsp_seat_aware", False))
    pfsp_per_game_pin = bool(train_cfg.get("pfsp_per_game_pin", False))
    pfsp_active_slots = int(train_cfg.get("pfsp_active_slots", 4))
    pfsp_opp_temp = float(train_cfg.get("pfsp_opp_temp", 1.0))
    eval_every = int(train_cfg.get("eval_every", 50))
    eval_seed_pairs = int(train_cfg.get("eval_seed_pairs", 10))
    eval_batch_envs = int(train_cfg.get("eval_batch_envs", 50))
    eval_opponents = list(train_cfg.get("eval_opponents", ["heuristic"]))
    eval_seed_offset = int(train_cfg.get("eval_seed_offset", 920_000))
    eval_rotate_stride = int(train_cfg.get("eval_rotate_stride", 0))
    eval_ddp_shard = bool(train_cfg.get("eval_ddp_shard", True))
    eval_extra_anchors = list(train_cfg.get("eval_extra_anchors", []))
    save_every = int(train_cfg.get("save_every", 50))
    # AlphaDefect plateau schedule: decay LR and double decisions_per_update at listed updates
    lr_halve_updates = set(int(u) for u in train_cfg.get("lr_halve_updates", []))
    lr_decay_factor = float(train_cfg.get("lr_decay_factor", 0.5))
    override_ema_decay_on_resume = bool(train_cfg.get("override_ema_decay_on_resume", False))
    override_lr_on_resume = bool(train_cfg.get("override_lr_on_resume", False))
    pfsp_seed_dir_cfg = train_cfg.get("pfsp_seed_dir", None)
    max_decisions_per_update = int(train_cfg.get("max_decisions_per_update", 131_072))

    model_cfg = ModelConfig(**cfg.get("model", {}))
    ppo_cfg = PPOConfig(**cfg.get("ppo", {}))

    # BUG-23: Always synchronize & persist obs_features inside ModelConfig / checkpoint metadata
    if model_cfg.obs_features == 0 and obs_features != 0:
        model_cfg.obs_features = obs_features
    elif obs_features == 0 and model_cfg.obs_features != 0:
        obs_features = int(model_cfg.obs_features)
    elif model_cfg.obs_features != obs_features:
        raise ValueError(
            f"Mismatched train.obs_features ({obs_features}) vs model.obs_features ({model_cfg.obs_features})"
        )

    run_dir = Path(args.run_dir or cfg.get("run_dir", ROOT / "runs" / f"run_{int(time.time())}"))
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        resolved_cfg = dict(cfg)
        resolved_cfg["model"] = dict(model_cfg.__dict__)
        resolved_cfg["ppo"] = dict(ppo_cfg.__dict__)
        resolved_cfg["train"] = {**dict(train_cfg), "obs_features": obs_features}
        with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(resolved_cfg, f, sort_keys=False)

    model = AlphaStruggleNet(model_cfg)
    learner = AsymmetricPPOLearner(
        model=model,
        cfg=ppo_cfg,
        device=device,
        ddp=ddp,
        local_rank=local_rank,
    )

    if args.resume:
        learner.load_checkpoint(args.resume, load_optimizer=True, load_ema=True, restore_counters=True)
        if override_ema_decay_on_resume:
            learner.ema.decay = float(ppo_cfg.ema_decay)
        if override_lr_on_resume:
            learner.optimizer.set_lrs(ppo_cfg.adam_lr, ppo_cfg.muon_lr)
        # Fast-forward batch doubling schedule for any halving updates already passed before resume
        for u_h in sorted(lr_halve_updates):
            if u_h <= learner.update_count:
                decisions_per_update = min(max_decisions_per_update, decisions_per_update * 2)
        local_decisions = max(1, decisions_per_update // world_size)
        if is_main:
            cur_adam, cur_muon = learner.optimizer.get_lrs()
            print(
                f"[train] Resumed from {args.resume} at update={learner.update_count} "
                f"(decisions_per_update={decisions_per_update:,}, "
                f"adam_lr={cur_adam:.2e}, muon_lr={cur_muon:.2e}, ema_decay={learner.ema.decay:.6f}, "
                f"late_war_scenario_ratio={late_war_scenario_ratio:.2f})"
            )
    elif args.init_weights:
        payload = torch.load(args.init_weights, map_location=device, weights_only=False)
        src_sd = dict(payload["model"])
        # Prefer EMA shadow weights for a cleaner warm-start
        if "ema" in payload and payload["ema"].get("shadow"):
            for k, v in payload["ema"]["shadow"].items():
                if k in src_sd:
                    src_sd[k] = v.to(device=src_sd[k].device, dtype=src_sd[k].dtype)
        expanded = learner.raw_model.load_weights_from_shared(src_sd)
        # Re-init fresh EMA shadow from these warm-started weights
        learner.ema = type(learner.ema)(
            learner.raw_model,
            decay=ppo_cfg.ema_decay,
            warmup_steps=ppo_cfg.ema_warmup_steps,
            smooth_warmup=ppo_cfg.ema_smooth_warmup,
        )
        if is_main:
            src_u = payload.get("update_count", "?")
            src_d = payload.get("total_decisions", 0)
            note = " [expanded shared -> US+USSR side_split towers]" if expanded else ""
            print(f"[train] Warm-started weights from {args.init_weights} (src update={src_u}, src decisions={src_d:,}){note}")

    practice_pool = (
        SavedStatePracticePool(
            capacity_per_category=practice_capacity,
            seed=seed + rank,
            practice_v2=practice_v2,
        )
        if practice_ratio > 0.0
        else None
    )

    collector = VectorizedSelfPlayCollector(
        num_envs=num_envs,
        base_seed=seed + rank * 100_000,
        self_play_ratio=self_play_ratio,
        obs_features=obs_features,
        gamma=gamma,
        gae_lambda=gae_lambda,
        two_timescale_gae=two_timescale_gae,
        macro_lambda=macro_lambda,
        cut_micro_at_macro=cut_micro_at_macro,
        smdp_ar_aligned=smdp_ar_aligned,
        practice_ratio=practice_ratio,
        practice_pool=practice_pool,
        late_war_scenario_ratio=late_war_scenario_ratio,
        late_war_scenario_jitter=late_war_scenario_jitter,
        use_privileged_critic=model_cfg.use_privileged_critic,
        use_card_belief=model_cfg.use_card_belief,
        feature_version=model_cfg.feature_version,
        pfsp_per_game_pin=pfsp_per_game_pin,
        pfsp_active_slots=pfsp_active_slots,
        pfsp_opp_temp=pfsp_opp_temp,
        device=device,
        amp_dtype=learner.amp_dtype,
    )

    pool = PFSPOpponentPool(
        max_size=pool_max_size,
        uniform_mix=pfsp_uniform_mix,
        seed=seed + rank,
        seat_aware=pfsp_seat_aware,
    )
    # BUG-18: On --resume, re-seed PFSP strictly with checkpoints <= learner.update_count in recent window
    if args.resume:
        seed_ckpt_dir = (
            (Path(str(pfsp_seed_dir_cfg)) if Path(str(pfsp_seed_dir_cfg)).is_absolute() else ROOT / str(pfsp_seed_dir_cfg))
            if pfsp_seed_dir_cfg
            else (run_dir / "checkpoints")
        )
        hist_ckpts = _select_resume_pfsp_checkpoints(
            seed_ckpt_dir,
            cur_update=learner.update_count,
            pool_max_size=pool_max_size,
            pool_add_every=pool_add_every,
        )
        if hist_ckpts:
            seeded = 0
            for ckpt_p in hist_ckpts:
                hp = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
                u_hp = int(hp.get("update_count", 0))
                if u_hp > learner.update_count:
                    continue
                h_sd = dict(hp["model"])
                if "ema" in hp and hp["ema"].get("shadow"):
                    for k, v in hp["ema"]["shadow"].items():
                        if k in h_sd:
                            h_sd[k] = v.to(dtype=h_sd[k].dtype)
                pool.add_checkpoint(h_sd, update_step=u_hp)
                seeded += 1
            if is_main:
                print(
                    f"[train] Re-seeded PFSP pool with {seeded} historical checkpoints "
                    f"(<= u={learner.update_count}) from {seed_ckpt_dir}"
                )
    # Seed PFSP pool with current weights
    pool.add_checkpoint(learner.raw_model.state_dict(), update_step=learner.update_count)

    if is_main:
        n_params = sum(p.numel() for p in learner.raw_model.parameters())
        print(
            f"[train] AlphaStruggle | device={device} | world_size={world_size} | "
            f"params={n_params:,} (muon={learner.optimizer.muon_param_count:,}, "
            f"adam={learner.optimizer.adam_param_count:,}) | "
            f"envs/rank={num_envs} | decisions/update={decisions_per_update:,} | "
            f"feat_v={model_cfg.feature_version} | obs_feat={obs_features}"
        )

    metrics_path = run_dir / "metrics.jsonl"
    use_ddp_eval = bool(ddp and eval_ddp_shard and dist.is_initialized() and world_size > 1)

    # BUG-18: Use update_count loop so --resume never overshoots total_updates
    while learner.update_count < total_updates:
        t0 = time.perf_counter()
        batch = collector.collect(learner.infer_model, target_decisions=local_decisions, pool=pool)
        if ddp and (pfsp_seat_aware or pfsp_per_game_pin):
            pool.sync_ddp(device)
        t_roll = time.perf_counter() - t0

        t1 = time.perf_counter()
        upd_metrics = learner.update(batch)
        t_upd = time.perf_counter() - t1

        u = learner.update_count

        # AlphaDefect plateau schedule: decay LR + double batch size (up to cap)
        if u in lr_halve_updates:
            new_adam, new_muon = learner.optimizer.scale_lr(lr_decay_factor)
            decisions_per_update = min(max_decisions_per_update, decisions_per_update * 2)
            local_decisions = max(1, decisions_per_update // world_size)
            if is_main:
                print(
                    f"[schedule] update={u}: scaled LR by {lr_decay_factor:g} "
                    f"(adam={new_adam:.2e}, muon={new_muon:.2e}) "
                    f"& doubled batch -> {decisions_per_update:,} decisions/update"
                )

        if pool_add_every > 0 and u % pool_add_every == 0:
            with learner.ema.apply_to(learner.raw_model):
                pool.add_checkpoint(learner.raw_model.state_dict(), update_step=u)

        eval_record: dict[str, Any] = {}
        run_eval_now = eval_every > 0 and u % eval_every == 0
        if run_eval_now and (use_ddp_eval or is_main):
            eval_cycle = max(0, (u // max(eval_every, 1)) - 1)
            bt_inputs: list[tuple[float, float, int]] = []
            bt_pair_outcomes: list[tuple[float, list[float]]] = []
            legacy_3boss_ests: list[float] = []

            with learner.ema.apply_to(learner.raw_model):
                for opp in eval_opponents:
                    if opp in LADDER_CATALOG and LADDER_CATALOG[opp].kind == "hf_ladder":
                        rung = LADDER_CATALOG[opp]
                        ev = _eval_with_optional_rotation(
                            lambda n_p, s_off, _opp=opp: evaluate_ladder_rung(
                                learner.raw_model,
                                rung_id=_opp,
                                num_seed_pairs=n_p,
                                seed_offset=s_off,
                                device=device,
                                batch_envs=eval_batch_envs,
                                greedy=True,
                                model_obs_features=obs_features,
                                ddp=use_ddp_eval,
                            )[1],
                            num_seed_pairs=eval_seed_pairs,
                            base_seed_offset=eval_seed_offset,
                            rotate_stride=eval_rotate_stride,
                            eval_cycle=eval_cycle,
                        )
                        if is_main:
                            eval_record[f"eval/{opp}_wr"] = round(ev.win_rate, 4)
                            eval_record[f"eval/{opp}_us_wr"] = round(ev.us_win_rate, 4)
                            eval_record[f"eval/{opp}_ussr_wr"] = round(ev.ussr_win_rate, 4)
                            if rung.ref_elo is not None:
                                bt_inputs.append((float(rung.ref_elo), float(ev.wins), int(ev.games)))
                                if ev.pair_scores is not None:
                                    bt_pair_outcomes.append((float(rung.ref_elo), list(ev.pair_scores)))
                                if opp in _LEGACY_3BOSS_RUNGS:
                                    legacy_3boss_ests.append(
                                        float(rung.ref_elo) + elo_delta_from_win_rate(ev.win_rate)
                                    )
                            print(f"[eval u={u}] {ev.format_summary()}", flush=True)
                    elif is_main:
                        ev = _eval_with_optional_rotation(
                            lambda n_p, s_off, _opp=opp: evaluate_against_opponent(
                                learner.raw_model,
                                opponent=_opp,
                                num_seed_pairs=n_p,
                                seed_offset=s_off,
                                device=device,
                                greedy=True,
                                obs_features=obs_features,
                            ),
                            num_seed_pairs=eval_seed_pairs,
                            base_seed_offset=eval_seed_offset,
                            rotate_stride=eval_rotate_stride,
                            eval_cycle=eval_cycle,
                        )
                        eval_record[f"eval/{opp}_wr"] = round(ev.win_rate, 4)
                        eval_record[f"eval/{opp}_us_wr"] = round(ev.us_win_rate, 4)
                        eval_record[f"eval/{opp}_ussr_wr"] = round(ev.ussr_win_rate, 4)
                        print(f"[eval u={u}] {ev.format_summary()}", flush=True)

                for anc in eval_extra_anchors:
                    label = str(anc["label"])
                    raw_p = Path(str(anc["path"]))
                    ckpt_p = raw_p if raw_p.is_absolute() else (ROOT / raw_p)
                    ref_elo = float(anc["ref_elo"]) if anc.get("ref_elo") is not None else None
                    anc_obs = int(anc["obs_features"]) if anc.get("obs_features") is not None else None

                    local_ok = 1 if ckpt_p.exists() else 0
                    if use_ddp_eval and dist.is_initialized():
                        ok_t = torch.tensor([local_ok], device=device, dtype=torch.int64)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        all_ok = int(ok_t.item()) == 1
                    else:
                        all_ok = bool(local_ok)
                    if not all_ok:
                        if is_main:
                            print(
                                f"[eval u={u}] Warning: extra anchor {label!r} missing at {ckpt_p}; skipping.",
                                flush=True,
                            )
                        continue

                    opp_obj = AlphaStruggleCheckpointOpponent(
                        checkpoint_path=ckpt_p,
                        label=f"{label}" + (f" ({ref_elo:.1f} Elo)" if ref_elo is not None else ""),
                        device=device,
                        use_ema=True,
                        obs_features=anc_obs,
                    )
                    eval_anchor_fn = (
                        evaluate_vs_ladder_opponent_ddp
                        if use_ddp_eval
                        else evaluate_vs_ladder_opponent_batched
                    )
                    ev = _eval_with_optional_rotation(
                        lambda n_p, s_off, _o=opp_obj, _fn=eval_anchor_fn: _fn(
                            learner.raw_model,
                            opponent=_o,
                            num_seed_pairs=n_p,
                            seed_offset=s_off,
                            device=device,
                            batch_envs=eval_batch_envs,
                            greedy=True,
                            model_obs_features=obs_features,
                        ),
                        num_seed_pairs=eval_seed_pairs,
                        base_seed_offset=eval_seed_offset,
                        rotate_stride=eval_rotate_stride,
                        eval_cycle=eval_cycle,
                    )
                    del opp_obj
                    if is_main:
                        eval_record[f"eval/anchor_{label}_wr"] = round(ev.win_rate, 4)
                        eval_record[f"eval/anchor_{label}_us_wr"] = round(ev.us_win_rate, 4)
                        eval_record[f"eval/anchor_{label}_ussr_wr"] = round(ev.ussr_win_rate, 4)
                        if ref_elo is not None:
                            bt_inputs.append((ref_elo, float(ev.wins), int(ev.games)))
                            if ev.pair_scores is not None:
                                bt_pair_outcomes.append((ref_elo, list(ev.pair_scores)))
                        print(f"[eval u={u}] {ev.format_summary()}", flush=True)

            if is_main and bt_inputs:
                bt = fit_bradley_terry_elo(
                    bt_inputs,
                    pair_outcomes=bt_pair_outcomes if len(bt_pair_outcomes) == len(bt_inputs) else None,
                )
                eval_record["eval/bt_elo"] = round(bt["bt_elo"], 2)
                eval_record["eval/bt_ci_low"] = round(bt["bt_ci_low"], 2)
                eval_record["eval/bt_ci_high"] = round(bt["bt_ci_high"], 2)
                eval_record["eval/bt_se"] = round(bt["bt_se"], 2)
                if legacy_3boss_ests:
                    eval_record["eval/legacy_3boss_elo"] = round(float(np.mean(legacy_3boss_ests)), 2)
                leg_str = (
                    f" | legacy_3boss={eval_record['eval/legacy_3boss_elo']:.1f}"
                    if "eval/legacy_3boss_elo" in eval_record
                    else ""
                )
                print(
                    f"[eval u={u}] BT-MLE Elo={bt['bt_elo']:.1f} "
                    f"(95% CI {bt['bt_ci_low']:.1f}-{bt['bt_ci_high']:.1f}, n={int(bt['total_games'])}){leg_str}",
                    flush=True,
                )

        if is_main:
            dps = (batch.stats["collected_decisions"] * world_size) / max(t_roll + t_upd, 1e-6)
            record = {
                "update": u,
                "total_decisions": int(learner.total_decisions),
                "decisions_per_sec": round(dps, 1),
                "rollout_sec": round(t_roll, 3),
                "update_sec": round(t_upd, 3),
                **upd_metrics,
                **{f"roll/{k}": v for k, v in batch.stats.items() if k != "ending_reasons"},
                **{f"pfsp/{k}": v for k, v in pool.summary().items()},
                **eval_record,
            }

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")

            max_kl_s = (
                f" max_kl={upd_metrics['max_rank_kl']:.4f}"
                if "max_rank_kl" in upd_metrics and world_size > 1
                else ""
            )
            print(
                f"[u={u:5d}] dec={learner.total_decisions:>9,} | {dps:7.0f} dec/s | "
                f"games={batch.stats['games_finished']:3d} (US={batch.stats['us_win_rate']*100:4.1f}% "
                f"turn={batch.stats['mean_end_turn']:4.1f}) | "
                f"pg={upd_metrics['pg_loss']:+.4f} vf={upd_metrics['vf_loss']:.4f} "
                f"hl={upd_metrics['hl_loss']:.3f} aux={upd_metrics['aux_loss']:.3f} "
                f"ent={upd_metrics['entropy']:.3f} kl={upd_metrics['approx_kl']:.4f}{max_kl_s} "
                f"ev={upd_metrics['explained_var']:+.3f}"
            )

            if save_every > 0 and (u % save_every == 0 or u == total_updates):
                ckpt_extra = {"pfsp": pool.summary(), "obs_features": obs_features}
                ckpt_path = run_dir / "checkpoints" / f"ckpt_u{u:06d}.pt"
                learner.save_checkpoint(str(ckpt_path), extra=ckpt_extra)
                learner.save_checkpoint(str(run_dir / "checkpoints" / "latest.pt"), extra=ckpt_extra)

    if ddp and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
