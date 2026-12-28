#!/usr/bin/env python3
"""Automated CE-Maxing 4-6 GPU Swarm Research-Training Orchestrator for AlphaStruggle v8.

Automates our disciplined small-step hypothesis verification workflow:
  1. `throughput`: 2,000-update 4-GPU compiled baseline check verifying ZERO Dynamo
     `cache_size_limit` warnings, ZERO NaN/Inf, and baseline Elo/GPU-hour CE.
  2. `ablate`: Sequential cumulative 4-GPU 8,000-update ablations (v8_0_base -> v8_1_pfsp ->
     v8_2_attn_graph -> v8_3_obs_arslack -> v8_4_rl_recipe), auditing logs/metrics after each
     step, running a 200-game/rung blind BT-MLE evaluation (seed_offset=700000) vs Harding,
     Allende, Ames, and frozen v7 Champion SWA, updating `ablation_leaderboard.{json,md}`, and
     gating promotion to the next step.
  3. `full`: Full 6-GPU 60,000-update champion training (`configs/cluster_6gpu_v8_full.yaml`)
     + log/metric health audit + 200-game/rung blind BT-MLE evaluation.
  4. `soup`: Builds uniform SWA + decoupled side-split SWA soup via `scripts/make_swa.py`
     followed by 200-game/rung blind BT-MLE evaluation.

GPU Stewardship:
  Enforces `4 <= --gpus <= 6` by default (never monopolizing all 7-8 cluster GPUs) unless
  `--allow-any-gpus` is explicitly passed, and honors `--cuda-visible-devices` cleanly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.model import ModelConfig
from alpha_struggle.ppo import PPOConfig


@dataclass(frozen=True)
class AblationSpec:
    name: str
    config_rel: str
    description: str
    default_updates: int | None = None


ABLATION_STEPS: tuple[AblationSpec, ...] = (
    AblationSpec(
        name="v8_0_base",
        config_rel="configs/ablation_4gpu_v8_0_base.yaml",
        description="Tier 0 bugfixes + TowerNet Dynamo fix + feature_version=2 + clean accum chunks",
    ),
    AblationSpec(
        name="v8_1_pfsp",
        config_rel="configs/ablation_4gpu_v8_1_pfsp.yaml",
        description="+ Tier 1A: per-game pinned seat-aware PFSP (K=4) + US/USSR entropy floors",
    ),
    AblationSpec(
        name="v8_2_attn_graph",
        config_rel="configs/ablation_4gpu_v8_2_attn_graph.yaml",
        description="+ Tier 1B: 64-card attention + unattended LayerNorm + graph-hop attention bias",
    ),
    AblationSpec(
        name="v8_3_obs_arslack",
        config_rel="configs/ablation_4gpu_v8_3_obs_arslack.yaml",
        description="+ Tier 1C: obs_features=63494 (v8 full) + AR-slack globals + AdamW glob_proj",
    ),
    AblationSpec(
        name="v8_4_rl_recipe",
        config_rel="configs/ablation_4gpu_v8_4_rl_recipe.yaml",
        description="+ Tier 1D/1E/1F: per-side norm/clip + per-step EMA + 256 envs + AR-SMDP + practice_v2 + pub critic",
    ),
)

FULL_SPEC = AblationSpec(
    name="v8_full_6gpu",
    config_rel="configs/cluster_6gpu_v8_full.yaml",
    description="Full 6-GPU 60,000-update AlphaStruggle v8 champion run",
)

BLIND_RUNGS: tuple[str, ...] = ("e8_13b_1539", "e81_b6_1573", "e9_20b_1636")
DYNAMO_WARNING_TOKENS: tuple[str, ...] = (
    "hit config.cache_size_limit",
    "torch._dynamo hit config.cache_size_limit",
    "cache_size_limit",
)
# Rollout PFSP win-rate fields are legitimately NaN on updates when their own game count is 0
OPTIONAL_NAN_DENOM_FIELD: dict[str, str] = {
    "roll/pfsp_win_rate": "roll/pfsp_games",
    "roll/pfsp_us_win_rate": "roll/pfsp_us_games",
    "roll/pfsp_ussr_win_rate": "roll/pfsp_ussr_games",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_torchrun = Path(sys.executable).parent / "torchrun"
    p = argparse.ArgumentParser(
        description="Automated CE-Maxing 4-6 GPU Swarm Research-Training Orchestrator for AlphaStruggle v8."
    )
    p.add_argument(
        "--stage",
        choices=["throughput", "ablate", "full", "soup"],
        required=True,
        help="Pipeline stage to execute.",
    )
    p.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Number of GPUs per training job (defaults to 6 for --stage full, 4 otherwise; enforced in [4, 6] unless --allow-any-gpus).",
    )
    p.add_argument(
        "--allow-any-gpus",
        action="store_true",
        help="Override the 4-6 GPU stewardship guardrail.",
    )
    p.add_argument(
        "--cuda-visible-devices",
        type=str,
        default=None,
        help="Explicit CUDA_VISIBLE_DEVICES list (e.g. '0,1,2,3'); count must match --gpus.",
    )
    p.add_argument("--python", type=str, default=sys.executable, help="Python executable path.")
    p.add_argument(
        "--torchrun",
        type=str,
        default=str(default_torchrun) if default_torchrun.exists() else "torchrun",
        help="torchrun executable path.",
    )
    p.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "runs" / "v8_swarm"),
        help="Root directory for swarm run outputs and ablation_leaderboard.{json,md}.",
    )
    p.add_argument(
        "--steps",
        nargs="*",
        default=None,
        help=f"Subset of ablation step names for --stage ablate (available: {[s.name for s in ABLATION_STEPS]}).",
    )
    p.add_argument(
        "--updates-override",
        type=int,
        default=None,
        help="Override total PPO updates passed to scripts/train.py (defaults to 2000 for --stage throughput).",
    )
    p.add_argument("--blind-seed-offset", type=int, default=700_000, help="Blind BT-MLE evaluation seed offset.")
    p.add_argument("--blind-seed-pairs", type=int, default=100, help="Paired seeds per rung (100 = 200 games/rung).")
    p.add_argument("--blind-batch-envs", type=int, default=50, help="Vectorized envs for blind eval.")
    p.add_argument(
        "--v7-anchor",
        type=str,
        default=str(ROOT / "runs" / "h100_v7" / "v7_champion_swa_u36k_u40k_fp32.pt"),
        help="Frozen v7 Champion SWA anchor checkpoint path for blind BT-MLE eval.",
    )
    p.add_argument("--v7-anchor-elo", type=float, default=1861.0, help="Reference Elo for frozen v7 anchor.")
    p.add_argument(
        "--min-elo-delta",
        type=float,
        default=-10.0,
        help="Minimum BT-MLE Elo delta vs previous promoted step required to promote to next ablation step.",
    )
    p.add_argument("--no-gate", action="store_true", help="Disable automatic promotion gating between ablation steps.")
    p.add_argument(
        "--soup-run-dir",
        type=str,
        default=None,
        help="Source run directory for --stage soup (defaults to <output-root>/v8_full_6gpu).",
    )
    p.add_argument("--soup-min-update", type=int, default=48_000, help="Minimum update for SWA window in --stage soup.")
    p.add_argument("--soup-max-update", type=int, default=60_000, help="Maximum update for SWA window in --stage soup.")
    p.add_argument("--soup-us-min-update", type=int, default=None, help="Optional US-tower SWA min update (decoupled soup).")
    p.add_argument("--soup-us-max-update", type=int, default=None, help="Optional US-tower SWA max update (decoupled soup).")
    p.add_argument("--soup-ussr-min-update", type=int, default=None, help="Optional USSR-tower SWA min update (decoupled soup).")
    p.add_argument("--soup-ussr-max-update", type=int, default=None, help="Optional USSR-tower SWA max update (decoupled soup).")
    p.add_argument("--master-port", type=int, default=29518, help="Rendezvous port passed via MASTER_PORT.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all configs/flags and print exact commands without executing subprocesses.",
    )
    return p.parse_args(argv)


def validate_gpu_allocation(gpus: int, allow_any_gpus: bool, cuda_visible_devices: str | None) -> list[str] | None:
    """Enforce 4-6 GPU stewardship guardrail and validate CUDA_VISIBLE_DEVICES."""
    if gpus < 1:
        raise ValueError(f"--gpus must be >= 1, got {gpus}")
    if not allow_any_gpus and not (4 <= gpus <= 6):
        raise ValueError(
            f"GPU stewardship guardrail: --gpus must be between 4 and 6 (got {gpus}). "
            "Pass --allow-any-gpus to explicitly override."
        )
    if cuda_visible_devices is None:
        return None
    dev_list = [d.strip() for d in cuda_visible_devices.split(",") if d.strip()]
    if len(dev_list) != gpus:
        raise ValueError(
            f"--cuda-visible-devices={cuda_visible_devices!r} specifies {len(dev_list)} device(s), "
            f"which does not match --gpus={gpus}"
        )
    return dev_list


def validate_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML and strictly validate that `model` and `ppo` sections instantiate cleanly."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    mcfg = ModelConfig(**cfg.get("model", {}))
    _ = PPOConfig(**cfg.get("ppo", {}))
    t_obs = int(cfg.get("train", {}).get("obs_features", 0))
    if mcfg.obs_features != 0 and t_obs != 0 and mcfg.obs_features != t_obs:
        raise ValueError(f"Mismatched model.obs_features ({mcfg.obs_features}) vs train.obs_features ({t_obs}) in {config_path}")
    return cfg


def build_train_cmd(
    torchrun_bin: str,
    gpus: int,
    config_path: Path,
    run_dir: Path,
    updates_override: int | None = None,
) -> list[str]:
    cmd = [
        torchrun_bin,
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={int(gpus)}",
        str(ROOT / "scripts" / "train.py"),
        "--config",
        str(config_path),
        "--run-dir",
        str(run_dir),
    ]
    if updates_override is not None:
        cmd.extend(["--updates", str(int(updates_override))])
    return cmd


def build_blind_eval_cmd(
    python_bin: str,
    checkpoint_path: Path,
    out_json: Path,
    seed_offset: int,
    seed_pairs: int,
    batch_envs: int,
    v7_anchor: Path | None,
    v7_anchor_elo: float,
    device: str = "cuda",
) -> list[str]:
    cmd = [
        python_bin,
        str(ROOT / "scripts" / "eval_ladder.py"),
        "--checkpoint",
        str(checkpoint_path),
        "--rungs",
        *BLIND_RUNGS,
        "--seed-pairs",
        str(int(seed_pairs)),
        "--seed-offset",
        str(int(seed_offset)),
        "--batch-envs",
        str(int(batch_envs)),
        "--device",
        device,
        "--out-json",
        str(out_json),
    ]
    if v7_anchor is not None and v7_anchor.exists():
        cmd.extend(["--extra-anchor", f"v7_champion_swa:{v7_anchor}:{v7_anchor_elo:.1f}:4"])
    return cmd


def build_swa_commands(
    python_bin: str,
    soup_run_dir: Path,
    out_dir: Path,
    min_update: int,
    max_update: int,
    us_min: int | None,
    us_max: int | None,
    ussr_min: int | None,
    ussr_max: int | None,
) -> list[tuple[str, Path, list[str]]]:
    """Return `(label, output_ckpt_path, cmd)` tuples for uniform and optional decoupled side-split SWA."""
    jobs: list[tuple[str, Path, list[str]]] = []
    uni_out = out_dir / f"v8_swa_u{min_update}_u{max_update}_fp32.pt"
    uni_cmd = [
        python_bin,
        str(ROOT / "scripts" / "make_swa.py"),
        "--run-dir",
        str(soup_run_dir),
        "--min-update",
        str(int(min_update)),
        "--max-update",
        str(int(max_update)),
        "--output",
        str(uni_out),
    ]
    jobs.append(("uniform_swa", uni_out, uni_cmd))

    # Optional decoupled side-split SWA when per-tower update ranges are specified
    if any(x is not None for x in (us_min, us_max, ussr_min, ussr_max)):
        u_us_lo = us_min if us_min is not None else min_update
        u_us_hi = us_max if us_max is not None else max_update
        u_ur_lo = ussr_min if ussr_min is not None else min_update
        u_ur_hi = ussr_max if ussr_max is not None else max_update
        split_out = out_dir / f"v8_sidesplit_swa_us{u_us_lo}_{u_us_hi}_ussr{u_ur_lo}_{u_ur_hi}_fp32.pt"
        ckpt_glob = str(soup_run_dir / "checkpoints" / "ckpt_u*.pt")
        # Pass explicit discovered checkpoint lists when files exist; otherwise use glob + range for dry-run
        us_ckpts = _discover_ckpts_in_range(soup_run_dir, u_us_lo, u_us_hi)
        ussr_ckpts = _discover_ckpts_in_range(soup_run_dir, u_ur_lo, u_ur_hi)
        split_cmd = [python_bin, str(ROOT / "scripts" / "make_swa.py")]
        if us_ckpts and ussr_ckpts:
            split_cmd.extend(["--us-inputs", *[str(p) for p in us_ckpts]])
            split_cmd.extend(["--ussr-inputs", *[str(p) for p in ussr_ckpts]])
        else:
            split_cmd.extend(["--us-glob", ckpt_glob, "--ussr-glob", ckpt_glob])
            split_cmd.extend(["--min-update", str(min(u_us_lo, u_ur_lo)), "--max-update", str(max(u_us_hi, u_ur_hi))])
        split_cmd.extend(["--output", str(split_out)])
        jobs.append(("sidesplit_swa", split_out, split_cmd))

    return jobs


def _discover_ckpts_in_range(run_dir: Path, min_u: int, max_u: int) -> list[Path]:
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return []
    out: list[tuple[int, Path]] = []
    for p in sorted(ckpt_dir.glob("ckpt_u*.pt")):
        stem = p.stem
        try:
            u = int(stem.split("ckpt_u", 1)[1])
        except ValueError:
            continue
        if min_u <= u <= max_u:
            out.append((u, p))
    out.sort(key=lambda t: t[0])
    return [p for _, p in out]


def audit_training_run(log_path: Path, metrics_path: Path, gpus: int, wall_sec: float) -> dict[str, Any]:
    """Audit `train.log` and `metrics.jsonl` for Dynamo warnings, NaN/Inf, and throughput CE."""
    dynamo_warnings = 0
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if any(tok in line for tok in DYNAMO_WARNING_TOKENS):
                    dynamo_warnings += 1

    nan_inf_count = 0
    nan_inf_examples: list[str] = []
    update_secs: list[float] = []
    rollout_secs: list[float] = []
    dps_vals: list[float] = []
    kl_vals: list[float] = []
    last_update = 0
    last_decisions = 0
    total_step_sec = 0.0

    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                u = int(rec.get("update", 0))
                last_update = max(last_update, u)
                last_decisions = max(last_decisions, int(rec.get("total_decisions", 0)))
                if "update_sec" in rec and isinstance(rec["update_sec"], (int, float)):
                    update_secs.append(float(rec["update_sec"]))
                    total_step_sec += float(rec["update_sec"])
                if "rollout_sec" in rec and isinstance(rec["rollout_sec"], (int, float)):
                    rollout_secs.append(float(rec["rollout_sec"]))
                    total_step_sec += float(rec["rollout_sec"])
                if "decisions_per_sec" in rec and isinstance(rec["decisions_per_sec"], (int, float)):
                    dps_vals.append(float(rec["decisions_per_sec"]))
                if "approx_kl" in rec and isinstance(rec["approx_kl"], (int, float)):
                    kl_vals.append(float(rec["approx_kl"]))

                for k, v in rec.items():
                    if isinstance(v, (int, float)) and not math.isfinite(float(v)):
                        denom_k = OPTIONAL_NAN_DENOM_FIELD.get(k)
                        if denom_k is not None and int(rec.get(denom_k, 0)) == 0:
                            continue
                        nan_inf_count += 1
                        if len(nan_inf_examples) < 5:
                            nan_inf_examples.append(f"u={u}:{k}={v}")

    eff_wall_sec = wall_sec if wall_sec > 0.0 else total_step_sec
    gpu_hours = (eff_wall_sec * float(gpus)) / 3600.0
    return {
        "dynamo_warnings": int(dynamo_warnings),
        "nan_inf_count": int(nan_inf_count),
        "nan_inf_examples": nan_inf_examples,
        "updates_completed": int(last_update),
        "total_decisions": int(last_decisions),
        "median_update_sec": round(statistics.median(update_secs), 4) if update_secs else 0.0,
        "median_rollout_sec": round(statistics.median(rollout_secs), 4) if rollout_secs else 0.0,
        "median_dps": round(statistics.median(dps_vals), 1) if dps_vals else 0.0,
        "median_kl": round(statistics.median(kl_vals), 5) if kl_vals else 0.0,
        "wall_sec": round(eff_wall_sec, 1),
        "gpu_hours": round(gpu_hours, 4),
    }


def parse_blind_eval_report(eval_json_path: Path) -> dict[str, Any]:
    """Extract BT-MLE Elo, CI, per-rung win rates, and US-USSR gap vs Ames from `eval_ladder.py` JSON."""
    if not eval_json_path.exists():
        return {}
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    bt = data.get("bt_summary") or {}
    by_rung = {r["rung_id"]: r for r in data.get("results", [])}
    ames = by_rung.get("e9_20b_1636")
    v7 = by_rung.get("anchor:v7_champion_swa")
    return {
        "bt_elo": float(bt["bt_elo"]) if "bt_elo" in bt else None,
        "bt_ci_low": float(bt["bt_ci_low"]) if "bt_ci_low" in bt else None,
        "bt_ci_high": float(bt["bt_ci_high"]) if "bt_ci_high" in bt else None,
        "bt_se": float(bt["bt_se"]) if "bt_se" in bt else None,
        "legacy_mean_elo": float(data["legacy_mean_elo"]) if data.get("legacy_mean_elo") is not None else None,
        "harding_wr": float(by_rung["e8_13b_1539"]["win_rate"]) if "e8_13b_1539" in by_rung else None,
        "allende_wr": float(by_rung["e81_b6_1573"]["win_rate"]) if "e81_b6_1573" in by_rung else None,
        "ames_wr": float(ames["win_rate"]) if ames else None,
        "ames_us_wr": float(ames["us_win_rate"]) if ames else None,
        "ames_ussr_wr": float(ames["ussr_win_rate"]) if ames else None,
        "ames_us_ussr_gap": (
            round(float(ames["us_win_rate"]) - float(ames["ussr_win_rate"]), 4) if ames else None
        ),
        "v7_wr": float(v7["win_rate"]) if v7 else None,
        "v7_us_wr": float(v7["us_win_rate"]) if v7 else None,
        "v7_ussr_wr": float(v7["ussr_win_rate"]) if v7 else None,
    }


def write_leaderboard(output_root: Path, entries: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Write structured JSON + Markdown comparison leaderboard (`ablation_leaderboard.{json,md}`)."""
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "ablation_leaderboard.json"
    md_path = output_root / "ablation_leaderboard.md"

    json_path.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")

    lines = [
        "# AlphaStruggle v8 CE-Maxing Ablation Leaderboard",
        "",
        "| Step | GPUs | Updates | Med dec/s | GPU-h | Dynamo Warn | NaN/Inf | Blind BT-MLE Elo (95% CI) | Delta Elo | Elo/GPU-h | Ames WR (US / USSR) | v7 WR | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in entries:
        aud = e.get("audit", {})
        ev = e.get("blind_eval", {})
        bt = ev.get("bt_elo")
        ci_l = ev.get("bt_ci_low")
        ci_h = ev.get("bt_ci_high")
        bt_s = f"**{bt:.1f}** ({ci_l:.1f}-{ci_h:.1f})" if (bt is not None and ci_l is not None and ci_h is not None) else "—"
        d_elo = e.get("delta_bt_elo")
        d_s = f"{d_elo:+.1f}" if d_elo is not None else "—"
        ce = e.get("elo_per_gpu_hour")
        ce_s = f"{ce:.1f}" if ce is not None else "—"
        ames_s = (
            f"{ev['ames_wr']*100:.1f}% ({ev['ames_us_wr']*100:.1f}% / {ev['ames_ussr_wr']*100:.1f}%)"
            if ev.get("ames_wr") is not None
            else "—"
        )
        v7_s = f"{ev['v7_wr']*100:.1f}%" if ev.get("v7_wr") is not None else "—"
        status = "PROMOTED" if e.get("promoted", False) else f"GATED ({e.get('gate_reason', 'stopped')})"
        lines.append(
            f"| `{e['name']}` | {e.get('gpus', '-')} | {aud.get('updates_completed', 0):,} | "
            f"{aud.get('median_dps', 0.0):,.0f} | {aud.get('gpu_hours', 0.0):.2f} | "
            f"{aud.get('dynamo_warnings', 0)} | {aud.get('nan_inf_count', 0)} | "
            f"{bt_s} | {d_s} | {ce_s} | {ames_s} | {v7_s} | {status} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def _run_subprocess_logged(cmd: list[str], env: dict[str, str], log_path: Path) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        rc = proc.wait()
    return int(rc), time.perf_counter() - t0


def _make_env(cuda_visible_devices: str | None, master_port: int | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    if master_port is not None:
        env["MASTER_PORT"] = str(int(master_port))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _first_eval_device_env(dev_list: list[str] | None) -> dict[str, str]:
    env = dict(os.environ)
    if dev_list:
        env["CUDA_VISIBLE_DEVICES"] = dev_list[0]
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _evaluate_gate(
    audit: dict[str, Any],
    blind_eval: dict[str, Any],
    prev_best_bt_elo: float | None,
    min_elo_delta: float,
    no_gate: bool,
) -> tuple[bool, str]:
    if audit.get("dynamo_warnings", 0) > 0:
        return False, f"dynamo_warnings={audit['dynamo_warnings']}"
    if audit.get("nan_inf_count", 0) > 0:
        return False, f"nan_inf_count={audit['nan_inf_count']}"
    if no_gate:
        return True, "ok (gating disabled)"
    bt_elo = blind_eval.get("bt_elo")
    if prev_best_bt_elo is not None and bt_elo is not None:
        delta = bt_elo - prev_best_bt_elo
        if delta < min_elo_delta:
            return False, f"bt_elo_delta={delta:+.1f} < {min_elo_delta:+.1f}"
    return True, "ok"


def _run_train_and_blind_eval(
    spec: AblationSpec,
    args: argparse.Namespace,
    dev_list: list[str] | None,
    output_root: Path,
    updates_override: int | None,
    prev_best_bt_elo: float | None,
) -> dict[str, Any]:
    cfg_path = ROOT / spec.config_rel
    cfg = validate_yaml_config(cfg_path)
    run_dir = output_root / spec.name
    train_log = run_dir / "train.log"
    metrics_path = run_dir / "metrics.jsonl"
    eval_json = run_dir / f"blind_eval_{args.blind_seed_offset}.json"
    eval_log = run_dir / f"blind_eval_{args.blind_seed_offset}.log"
    ckpt_path = run_dir / "checkpoints" / "latest.pt"
    v7_anchor_p = Path(args.v7_anchor) if args.v7_anchor else None

    eff_updates = updates_override if updates_override is not None else spec.default_updates
    train_cmd = build_train_cmd(
        torchrun_bin=args.torchrun,
        gpus=args.gpus,
        config_path=cfg_path,
        run_dir=run_dir,
        updates_override=eff_updates,
    )
    eval_cmd = build_blind_eval_cmd(
        python_bin=args.python,
        checkpoint_path=ckpt_path,
        out_json=eval_json,
        seed_offset=args.blind_seed_offset,
        seed_pairs=args.blind_seed_pairs,
        batch_envs=args.blind_batch_envs,
        v7_anchor=v7_anchor_p,
        v7_anchor_elo=args.v7_anchor_elo,
        device="cuda",
    )

    train_env = _make_env(args.cuda_visible_devices, master_port=args.master_port)
    eval_env = _first_eval_device_env(dev_list)

    print(f"\n[swarm] === Step `{spec.name}` ({spec.description}) ===", flush=True)
    print(f"[swarm] Config validated: {cfg_path.name} (total_updates={eff_updates or cfg['train']['total_updates']})", flush=True)
    print(f"[swarm] Train cmd: {shlex.join(train_cmd)}", flush=True)
    print(f"[swarm] Blind eval cmd: {shlex.join(eval_cmd)}", flush=True)

    if args.dry_run:
        return {
            "name": spec.name,
            "config": str(cfg_path),
            "gpus": int(args.gpus),
            "dry_run": True,
            "train_cmd": train_cmd,
            "eval_cmd": eval_cmd,
            "promoted": True,
            "gate_reason": "dry-run",
            "audit": {},
            "blind_eval": {},
        }

    rc, wall_sec = _run_subprocess_logged(train_cmd, env=train_env, log_path=train_log)
    if rc != 0:
        raise RuntimeError(f"Training step `{spec.name}` failed with exit code {rc} (see {train_log})")

    audit = audit_training_run(train_log, metrics_path, gpus=args.gpus, wall_sec=wall_sec)
    print(
        f"[swarm] Audit `{spec.name}`: updates={audit['updates_completed']}, "
        f"med_dps={audit['median_dps']:,.0f}, gpu_h={audit['gpu_hours']:.2f}, "
        f"dynamo_warn={audit['dynamo_warnings']}, nan_inf={audit['nan_inf_count']}",
        flush=True,
    )

    rc_ev, _ = _run_subprocess_logged(eval_cmd, env=eval_env, log_path=eval_log)
    if rc_ev != 0:
        raise RuntimeError(f"Blind eval for `{spec.name}` failed with exit code {rc_ev} (see {eval_log})")

    blind_eval = parse_blind_eval_report(eval_json)
    bt_elo = blind_eval.get("bt_elo")
    delta_elo = (bt_elo - prev_best_bt_elo) if (bt_elo is not None and prev_best_bt_elo is not None) else None
    gpu_h = max(float(audit.get("gpu_hours", 0.0)), 1e-6)
    elo_per_gpu_h = (bt_elo / gpu_h) if bt_elo is not None else None
    elo_gain_per_gpu_h = ((bt_elo - 1500.0) / gpu_h) if bt_elo is not None else None
    promoted, reason = _evaluate_gate(
        audit=audit,
        blind_eval=blind_eval,
        prev_best_bt_elo=prev_best_bt_elo,
        min_elo_delta=args.min_elo_delta,
        no_gate=args.no_gate,
    )

    return {
        "name": spec.name,
        "description": spec.description,
        "config": str(cfg_path),
        "run_dir": str(run_dir),
        "gpus": int(args.gpus),
        "audit": audit,
        "blind_eval": blind_eval,
        "delta_bt_elo": round(delta_elo, 2) if delta_elo is not None else None,
        "elo_per_gpu_hour": round(elo_per_gpu_h, 2) if elo_per_gpu_h is not None else None,
        "elo_gain_above_1500_per_gpu_hour": round(elo_gain_per_gpu_h, 2) if elo_gain_per_gpu_h is not None else None,
        "promoted": promoted,
        "gate_reason": reason,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.gpus is None:
        args.gpus = 6 if args.stage == "full" else 4
    dev_list = validate_gpu_allocation(args.gpus, args.allow_any_gpus, args.cuda_visible_devices)
    output_root = Path(args.output_root)

    entries: list[dict[str, Any]] = []
    leaderboard_json = output_root / "ablation_leaderboard.json"
    if not args.dry_run and leaderboard_json.exists():
        try:
            entries = list(json.loads(leaderboard_json.read_text(encoding="utf-8")).get("entries", []))
        except Exception:
            entries = []

    if args.stage == "throughput":
        spec = AblationSpec(
            name="v8_0_throughput_check",
            config_rel="configs/ablation_4gpu_v8_0_base.yaml",
            description="2,000-update 4-GPU Dynamo & throughput verification",
            default_updates=2000,
        )
        res = _run_train_and_blind_eval(
            spec,
            args=args,
            dev_list=dev_list,
            output_root=output_root,
            updates_override=args.updates_override if args.updates_override is not None else 2000,
            prev_best_bt_elo=None,
        )
        entries.append(res)
        if not args.dry_run:
            jp, mp = write_leaderboard(output_root, entries)
            print(f"[swarm] Updated leaderboard: {jp} & {mp}", flush=True)
            if not res["promoted"]:
                print(f"[swarm] THROUGHPUT GATE FAILED: {res['gate_reason']}", flush=True)
                return 2
        return 0

    if args.stage == "ablate":
        step_map = {s.name: s for s in ABLATION_STEPS}
        if args.steps:
            unknown = [s for s in args.steps if s not in step_map]
            if unknown:
                raise ValueError(f"Unknown --steps {unknown}; available: {list(step_map)}")
            selected = [step_map[s] for s in args.steps]
        else:
            selected = list(ABLATION_STEPS)

        prev_best_bt: float | None = None
        for spec in selected:
            res = _run_train_and_blind_eval(
                spec,
                args=args,
                dev_list=dev_list,
                output_root=output_root,
                updates_override=args.updates_override,
                prev_best_bt_elo=prev_best_bt,
            )
            entries.append(res)
            if not args.dry_run:
                jp, mp = write_leaderboard(output_root, entries)
                print(f"[swarm] Updated leaderboard: {jp} & {mp}", flush=True)
                bt_val = res.get("blind_eval", {}).get("bt_elo")
                if res["promoted"]:
                    if bt_val is not None:
                        prev_best_bt = max(prev_best_bt, bt_val) if prev_best_bt is not None else bt_val
                else:
                    print(
                        f"[swarm] GATING STOP after `{spec.name}` ({res['gate_reason']}); "
                        "halting downstream ablations to protect GPU compute.",
                        flush=True,
                    )
                    return 2
        return 0

    if args.stage == "full":
        res = _run_train_and_blind_eval(
            FULL_SPEC,
            args=args,
            dev_list=dev_list,
            output_root=output_root,
            updates_override=args.updates_override,
            prev_best_bt_elo=None,
        )
        entries.append(res)
        if not args.dry_run:
            jp, mp = write_leaderboard(output_root, entries)
            print(f"[swarm] Updated leaderboard: {jp} & {mp}", flush=True)
            if not res["promoted"]:
                print(f"[swarm] FULL-RUN HEALTH AUDIT FLAGGED: {res['gate_reason']}", flush=True)
                return 2
        return 0

    if args.stage == "soup":
        soup_src = Path(args.soup_run_dir) if args.soup_run_dir else (output_root / FULL_SPEC.name)
        soup_out_dir = output_root / "soups"
        v7_anchor_p = Path(args.v7_anchor) if args.v7_anchor else None
        jobs = build_swa_commands(
            python_bin=args.python,
            soup_run_dir=soup_src,
            out_dir=soup_out_dir,
            min_update=args.soup_min_update,
            max_update=args.soup_max_update,
            us_min=args.soup_us_min_update,
            us_max=args.soup_us_max_update,
            ussr_min=args.soup_ussr_min_update,
            ussr_max=args.soup_ussr_max_update,
        )
        eval_env = _first_eval_device_env(dev_list)
        for label, out_ckpt, swa_cmd in jobs:
            eval_json = soup_out_dir / f"{label}_blind_eval_{args.blind_seed_offset}.json"
            eval_cmd = build_blind_eval_cmd(
                python_bin=args.python,
                checkpoint_path=out_ckpt,
                out_json=eval_json,
                seed_offset=args.blind_seed_offset,
                seed_pairs=args.blind_seed_pairs,
                batch_envs=args.blind_batch_envs,
                v7_anchor=v7_anchor_p,
                v7_anchor_elo=args.v7_anchor_elo,
                device="cuda",
            )
            print(f"\n[swarm] === Soup `{label}` ===", flush=True)
            print(f"[swarm] SWA cmd:  {shlex.join(swa_cmd)}", flush=True)
            print(f"[swarm] Eval cmd: {shlex.join(eval_cmd)}", flush=True)
            if args.dry_run:
                continue
            rc_s, _ = _run_subprocess_logged(swa_cmd, env=eval_env, log_path=soup_out_dir / f"{label}_swa.log")
            if rc_s != 0:
                raise RuntimeError(f"SWA build `{label}` failed with exit code {rc_s}")
            rc_e, _ = _run_subprocess_logged(eval_cmd, env=eval_env, log_path=soup_out_dir / f"{label}_eval.log")
            if rc_e != 0:
                raise RuntimeError(f"Soup blind eval `{label}` failed with exit code {rc_e}")
            blind_eval = parse_blind_eval_report(eval_json)
            entries.append(
                {
                    "name": f"soup:{label}",
                    "description": f"SWA soup from {soup_src}",
                    "checkpoint": str(out_ckpt),
                    "gpus": 1,
                    "audit": {"dynamo_warnings": 0, "nan_inf_count": 0, "updates_completed": args.soup_max_update, "gpu_hours": 0.0},
                    "blind_eval": blind_eval,
                    "promoted": True,
                    "gate_reason": "soup",
                }
            )
            jp, mp = write_leaderboard(output_root, entries)
            print(f"[swarm] Updated leaderboard: {jp} & {mp}", flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
