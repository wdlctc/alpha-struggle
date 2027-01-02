#!/usr/bin/env python3
"""Main training script for AlphaStruggle (single-GPU, local smoke, or multi-GPU torchrun DDP)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.env import VectorizedSelfPlayCollector
from alpha_struggle.eval import evaluate_against_opponent
from alpha_struggle.ladder import LADDER_CATALOG, evaluate_ladder_rung
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.pfsp import PFSPOpponentPool
from alpha_struggle.ppo import AsymmetricPPOLearner, PPOConfig
from alpha_struggle.practice import SavedStatePracticePool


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
    practice_ratio = float(train_cfg.get("practice_ratio", 0.0))
    practice_capacity = int(train_cfg.get("practice_capacity", 256))
    late_war_scenario_ratio = float(train_cfg.get("late_war_scenario_ratio", 0.0))
    late_war_scenario_jitter = float(train_cfg.get("late_war_scenario_jitter", 0.5))
    pool_add_every = int(train_cfg.get("pool_add_every", 25))
    pool_max_size = int(train_cfg.get("pool_max_size", 32))
    pfsp_uniform_mix = float(train_cfg.get("pfsp_uniform_mix", 0.05))
    eval_every = int(train_cfg.get("eval_every", 50))
    eval_seed_pairs = int(train_cfg.get("eval_seed_pairs", 10))
    eval_batch_envs = int(train_cfg.get("eval_batch_envs", 50))
    eval_opponents = list(train_cfg.get("eval_opponents", ["heuristic"]))
    eval_ddp_shard = bool(train_cfg.get("eval_ddp_shard", False))
    save_every = int(train_cfg.get("save_every", 50))
    # AlphaDefect plateau schedule: halve LR and double decisions_per_update at listed updates
    lr_halve_updates = set(int(u) for u in train_cfg.get("lr_halve_updates", []))
    max_decisions_per_update = int(train_cfg.get("max_decisions_per_update", 131_072))

    run_dir = Path(args.run_dir or cfg.get("run_dir", ROOT / "runs" / f"run_{int(time.time())}"))
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    model_cfg = ModelConfig(**cfg.get("model", {}))
    ppo_cfg = PPOConfig(**cfg.get("ppo", {}))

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
        # Fast-forward batch doubling schedule for any halving updates already passed before resume
        for u_h in sorted(lr_halve_updates):
            if u_h <= learner.update_count:
                decisions_per_update = min(max_decisions_per_update, decisions_per_update * 2)
        local_decisions = max(1, decisions_per_update // world_size)
        if is_main:
            print(
                f"[train] Resumed from {args.resume} at update={learner.update_count} "
                f"(decisions_per_update={decisions_per_update:,}, "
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
        learner.ema = type(learner.ema)(learner.raw_model, decay=ppo_cfg.ema_decay, warmup_steps=ppo_cfg.ema_warmup_steps)
        if is_main:
            src_u = payload.get("update_count", "?")
            src_d = payload.get("total_decisions", 0)
            note = " [expanded shared -> US+USSR side_split towers]" if expanded else ""
            print(f"[train] Warm-started weights from {args.init_weights} (src update={src_u}, src decisions={src_d:,}){note}")

    practice_pool = (
        SavedStatePracticePool(capacity_per_category=practice_capacity, seed=seed + rank)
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
        practice_ratio=practice_ratio,
        practice_pool=practice_pool,
        late_war_scenario_ratio=late_war_scenario_ratio,
        late_war_scenario_jitter=late_war_scenario_jitter,
        use_privileged_critic=model_cfg.use_privileged_critic,
        use_card_belief=model_cfg.use_card_belief,
        use_turn_history=model_cfg.use_turn_history,
        device=device,
        amp_dtype=learner.amp_dtype,
    )

    pool = PFSPOpponentPool(max_size=pool_max_size, uniform_mix=pfsp_uniform_mix, seed=seed + rank)
    # On --resume, re-seed PFSP pool with up to 16 evenly-spaced historical checkpoints to keep full opponent diversity
    if args.resume:
        hist_ckpts = sorted((run_dir / "checkpoints").glob("ckpt_u*.pt"))
        if hist_ckpts:
            idxs = np.linspace(0, len(hist_ckpts) - 1, num=min(16, len(hist_ckpts)), dtype=int)
            seeded = 0
            for idx in sorted(set(idxs.tolist())):
                hp = torch.load(str(hist_ckpts[idx]), map_location="cpu", weights_only=False)
                h_sd = dict(hp["model"])
                if "ema" in hp and hp["ema"].get("shadow"):
                    for k, v in hp["ema"]["shadow"].items():
                        if k in h_sd:
                            h_sd[k] = v.to(dtype=h_sd[k].dtype)
                pool.add_checkpoint(h_sd, update_step=int(hp.get("update_count", 0)))
                seeded += 1
            if is_main:
                print(f"[train] Re-seeded PFSP pool with {seeded} historical checkpoints from {run_dir / 'checkpoints'}")
    # Seed PFSP pool with current weights
    pool.add_checkpoint(learner.raw_model.state_dict(), update_step=learner.update_count)

    if is_main:
        n_params = sum(p.numel() for p in learner.raw_model.parameters())
        print(
            f"[train] AlphaStruggle | device={device} | world_size={world_size} | "
            f"params={n_params:,} (muon={learner.optimizer.muon_param_count:,}, "
            f"adam={learner.optimizer.adam_param_count:,}) | "
            f"envs/rank={num_envs} | decisions/update={decisions_per_update:,}"
        )

    metrics_path = run_dir / "metrics.jsonl"

    for _ in range(total_updates):
        t0 = time.perf_counter()
        batch = collector.collect(learner.infer_model, target_decisions=local_decisions, pool=pool)
        t_roll = time.perf_counter() - t0

        t1 = time.perf_counter()
        upd_metrics = learner.update(batch)
        t_upd = time.perf_counter() - t1

        u = learner.update_count

        # AlphaDefect plateau schedule: halve LR + double batch size (up to cap)
        if u in lr_halve_updates:
            new_adam, new_muon = learner.optimizer.scale_lr(0.5)
            decisions_per_update = min(max_decisions_per_update, decisions_per_update * 2)
            local_decisions = max(1, decisions_per_update // world_size)
            if is_main:
                print(
                    f"[schedule] update={u}: halved LR (adam={new_adam:.2e}, muon={new_muon:.2e}) "
                    f"& doubled batch -> {decisions_per_update:,} decisions/update"
                )

        if pool_add_every > 0 and u % pool_add_every == 0:
            with learner.ema.apply_to(learner.raw_model):
                pool.add_checkpoint(learner.raw_model.state_dict(), update_step=u)

        use_ddp_eval = bool(ddp and eval_ddp_shard and dist.is_initialized() and world_size > 1)
        eval_metrics_row: dict[str, float] = {}
        if eval_every > 0 and u % eval_every == 0 and (use_ddp_eval or is_main):
            with learner.ema.apply_to(learner.raw_model):
                for opp in eval_opponents:
                    if opp in LADDER_CATALOG and LADDER_CATALOG[opp].kind == "hf_ladder":
                        _rung, ev = evaluate_ladder_rung(
                            learner.raw_model,
                            rung_id=opp,
                            num_seed_pairs=eval_seed_pairs,
                            device=device,
                            batch_envs=eval_batch_envs,
                            greedy=True,
                            model_obs_features=obs_features,
                            ddp=use_ddp_eval,
                        )
                        if is_main:
                            eval_metrics_row[f"eval/{opp}_wr"] = round(ev.win_rate, 4)
                            eval_metrics_row[f"eval/{opp}_us_wr"] = round(ev.us_win_rate, 4)
                            eval_metrics_row[f"eval/{opp}_ussr_wr"] = round(ev.ussr_win_rate, 4)
                            print(f"[eval u={u}] {ev.format_summary()}", flush=True)
                    elif is_main:
                        ev = evaluate_against_opponent(
                            learner.raw_model,
                            opponent=opp,
                            num_seed_pairs=eval_seed_pairs,
                            device=device,
                            greedy=True,
                            obs_features=obs_features,
                        )
                        eval_metrics_row[f"eval/{opp}_wr"] = round(ev.win_rate, 4)
                        eval_metrics_row[f"eval/{opp}_us_wr"] = round(ev.us_win_rate, 4)
                        eval_metrics_row[f"eval/{opp}_ussr_wr"] = round(ev.ussr_win_rate, 4)
                        print(f"[eval u={u}] {ev.format_summary()}", flush=True)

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
                **eval_metrics_row,
            }

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")

            print(
                f"[u={u:5d}] dec={learner.total_decisions:>9,} | {dps:7.0f} dec/s | "
                f"games={batch.stats['games_finished']:3d} (US={batch.stats['us_win_rate']*100:4.1f}% "
                f"turn={batch.stats['mean_end_turn']:4.1f}) | "
                f"pg={upd_metrics['pg_loss']:+.4f} vf={upd_metrics['vf_loss']:.4f} "
                f"hl={upd_metrics['hl_loss']:.3f} aux={upd_metrics['aux_loss']:.3f} "
                f"ent={upd_metrics['entropy']:.3f} kl={upd_metrics['approx_kl']:.4f} "
                f"ev={upd_metrics['explained_var']:+.3f}"
            )

            if save_every > 0 and (u % save_every == 0 or u == total_updates):
                ckpt_path = run_dir / "checkpoints" / f"ckpt_u{u:06d}.pt"
                learner.save_checkpoint(str(ckpt_path), extra={"pfsp": pool.summary()})
                learner.save_checkpoint(str(run_dir / "checkpoints" / "latest.pt"), extra={"pfsp": pool.summary()})

    if ddp and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
