#!/usr/bin/env python3
"""Build an SWA / Model Soup checkpoint by averaging EMA (or raw) weights across AlphaStruggle checkpoints.

Supports:
  - Uniform or weighted FP64 averaging with strict `model_cfg`/key/shape validation (BUG-24)
  - `--run-dir` + `--min-update` / `--max-update` checkpoint discovery
  - Decoupled side-split SWA soups via `--us-inputs`/`--ussr-inputs` OR `--us-glob`/`--ussr-glob`
    for BOTH legacy `side_split` (`self` / `ussr_net.`) AND v8 `use_tower_net=True` (`us_net.` / `ussr_net.`)
  - Compact `--strip-ema` and `--fp16` export while preserving `obs_features` metadata

Usage:
    python scripts/make_swa.py \
        --run-dir runs/alpha_struggle_h100_v7 \
        --min-update 36000 --max-update 40000 \
        --output runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt
"""

from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Any

import torch

_CKPT_UPDATE_RE = re.compile(r"ckpt_u(\d+)\.pt$")


def _extract_weights(payload: dict[str, Any], use_ema: bool = True) -> dict[str, torch.Tensor]:
    sd = {k: v.detach().cpu().clone() for k, v in payload["model"].items()}
    if use_ema and "ema" in payload and payload["ema"].get("shadow"):
        for k, v in payload["ema"]["shadow"].items():
            if k in sd:
                sd[k] = v.detach().cpu().to(dtype=sd[k].dtype)
    return sd


def _extract_obs_features(payload: dict[str, Any]) -> int | None:
    if payload.get("obs_features") is not None:
        return int(payload["obs_features"])
    extra = payload.get("extra")
    if isinstance(extra, dict) and extra.get("obs_features") is not None:
        return int(extra["obs_features"])
    mcfg = payload.get("model_cfg")
    if isinstance(mcfg, dict) and mcfg.get("obs_features") is not None:
        return int(mcfg["obs_features"])
    return None


def _normalize_weights(n: int, weights: list[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / float(n)] * n
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights matching {n} checkpoints, got {len(weights)}")
    if any((not math.isfinite(w)) or w < 0.0 for w in weights):
        raise ValueError(f"All SWA weights must be finite and non-negative, got {weights}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError("Sum of SWA weights must be strictly positive")
    return [float(w) / total for w in weights]


def _cast_sd_fp16(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}


def average_checkpoints(
    paths: list[Path],
    use_ema: bool = True,
    weights: list[float] | None = None,
    strip_ema: bool = False,
    fp16: bool = False,
) -> dict[str, Any]:
    """Average checkpoints in FP64 with strict `model_cfg`, key-set, and tensor-shape validation."""
    if not paths:
        raise ValueError("No input checkpoints provided")

    norm_w = _normalize_weights(len(paths), weights)
    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    ref_payload: dict[str, Any] = {}
    ref_obs_features: int | None = None
    max_update = 0
    max_decisions = 0

    for idx, p in enumerate(paths):
        payload = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = _extract_weights(payload, use_ema=use_ema)
        max_update = max(max_update, int(payload.get("update_count", 0)))
        max_decisions = max(max_decisions, int(payload.get("total_decisions", 0)))
        obs_f = _extract_obs_features(payload)

        if idx == 0:
            ref_payload = payload
            ref_obs_features = obs_f
            w0 = norm_w[0]
            for k, v in sd.items():
                dtypes[k] = v.dtype
                acc[k] = (v.double() * w0) if v.is_floating_point() else v.clone()
        else:
            if payload.get("model_cfg") != ref_payload.get("model_cfg"):
                raise ValueError(
                    f"Mismatched model_cfg in {p} vs {paths[0]}: "
                    f"{payload.get('model_cfg')} != {ref_payload.get('model_cfg')}"
                )
            if obs_f is not None and ref_obs_features is not None and obs_f != ref_obs_features:
                raise ValueError(
                    f"Mismatched obs_features in {p} ({obs_f}) vs {paths[0]} ({ref_obs_features})"
                )
            if ref_obs_features is None and obs_f is not None:
                ref_obs_features = obs_f

            sd_keys = set(sd.keys())
            acc_keys = set(acc.keys())
            if sd_keys != acc_keys:
                missing = sorted(acc_keys - sd_keys)
                extra = sorted(sd_keys - acc_keys)
                raise ValueError(
                    f"Mismatched state_dict keys in {p} vs {paths[0]}: missing={missing[:8]}, extra={extra[:8]}"
                )

            wi = norm_w[idx]
            for k, v in sd.items():
                if v.shape != acc[k].shape:
                    raise ValueError(
                        f"Mismatched tensor shape for key {k!r} in {p} ({tuple(v.shape)}) "
                        f"vs {paths[0]} ({tuple(acc[k].shape)})"
                    )
                if v.is_floating_point():
                    acc[k].add_(v.double(), alpha=wi)

    avg_sd: dict[str, torch.Tensor] = {}
    for k, v in acc.items():
        if v.is_floating_point():
            avg_sd[k] = v.to(dtype=torch.float16 if fp16 else dtypes[k])
        else:
            avg_sd[k] = v

    extra: dict[str, Any] = {
        "swa_count": len(paths),
        "swa_sources": [p.name for p in paths],
        "swa_use_ema": use_ema,
        "swa_fp16": bool(fp16),
        "swa_strip_ema": bool(strip_ema),
    }
    if weights is not None:
        extra["swa_weights"] = norm_w
    if ref_obs_features is not None:
        extra["obs_features"] = int(ref_obs_features)

    out: dict[str, Any] = {
        "model_cfg": ref_payload["model_cfg"],
        "ppo_cfg": ref_payload.get("ppo_cfg", {}),
        "model": avg_sd,
        "update_count": max_update,
        "total_decisions": max_decisions,
        "extra": extra,
    }
    if ref_obs_features is not None:
        out["obs_features"] = int(ref_obs_features)
    if not strip_ema:
        out["ema"] = {
            "decay": 0.999,
            "warmup_steps": 0,
            "updates": max_update,
            "shadow": {
                k: (v.half().clone() if fp16 else v.float().clone())
                for k, v in avg_sd.items()
                if v.is_floating_point()
            },
        }
    return out


def average_side_split_checkpoints(
    us_paths: list[Path],
    ussr_paths: list[Path],
    use_ema: bool = True,
    us_weights: list[float] | None = None,
    ussr_weights: list[float] | None = None,
    strip_ema: bool = False,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a Side-Split Independent SWA Soup by averaging US and USSR towers separately.

    Supports BOTH:
      - `use_tower_net=False`: US = non-`ussr_net.*`, USSR = `ussr_net.*`
      - `use_tower_net=True`:  US = `us_net.*`,       USSR = `ussr_net.*`
    """
    if not us_paths or not ussr_paths:
        raise ValueError("Both us_paths and ussr_paths must be non-empty for side-split SWA")

    us_avg = average_checkpoints(us_paths, use_ema=use_ema, weights=us_weights, strip_ema=True, fp16=False)
    ussr_avg = average_checkpoints(ussr_paths, use_ema=use_ema, weights=ussr_weights, strip_ema=True, fp16=False)

    if not us_avg["model_cfg"].get("side_split", False) or not ussr_avg["model_cfg"].get("side_split", False):
        raise ValueError("Side-split independent SWA requires checkpoints with model_cfg['side_split'] == True")
    if us_avg["model_cfg"] != ussr_avg["model_cfg"]:
        raise ValueError(f"Mismatched model_cfg between US and USSR pools: {us_avg['model_cfg']} vs {ussr_avg['model_cfg']}")

    us_obs = _extract_obs_features(us_avg)
    ussr_obs = _extract_obs_features(ussr_avg)
    if us_obs is not None and ussr_obs is not None and us_obs != ussr_obs:
        raise ValueError(f"Mismatched obs_features between US ({us_obs}) and USSR ({ussr_obs}) pools")
    obs_features = us_obs if us_obs is not None else ussr_obs

    us_keys = set(us_avg["model"].keys())
    ussr_keys = set(ussr_avg["model"].keys())
    if us_keys != ussr_keys:
        raise ValueError(
            f"Mismatched state_dict keys between US and USSR pools: "
            f"us_only={sorted(us_keys - ussr_keys)[:8]}, ussr_only={sorted(ussr_keys - us_keys)[:8]}"
        )

    use_tower_net = bool(us_avg["model_cfg"].get("use_tower_net", False)) or any(
        k.startswith("us_net.") for k in us_keys
    )
    if not any(k.startswith("ussr_net.") for k in us_keys):
        raise ValueError("Side-split SWA expected 'ussr_net.*' keys in checkpoint state_dict")
    if use_tower_net and not any(k.startswith("us_net.") for k in us_keys):
        raise ValueError("use_tower_net=True side-split SWA expected 'us_net.*' keys in checkpoint state_dict")

    merged_sd: dict[str, torch.Tensor] = {}
    for k, v in us_avg["model"].items():
        if k.startswith("ussr_net."):
            merged_sd[k] = ussr_avg["model"][k]
        elif use_tower_net and k.startswith("us_net."):
            merged_sd[k] = v
        else:
            merged_sd[k] = v

    if fp16:
        merged_sd = _cast_sd_fp16(merged_sd)

    max_update = max(int(us_avg["update_count"]), int(ussr_avg["update_count"]))
    max_decisions = max(int(us_avg["total_decisions"]), int(ussr_avg["total_decisions"]))

    extra: dict[str, Any] = {
        "swa_mode": "side_split_independent",
        "swa_tower_layout": "us_net/ussr_net" if use_tower_net else "root/ussr_net",
        "swa_us_count": len(us_paths),
        "swa_ussr_count": len(ussr_paths),
        "swa_us_sources": [p.name for p in us_paths],
        "swa_ussr_sources": [p.name for p in ussr_paths],
        "swa_use_ema": use_ema,
        "swa_fp16": bool(fp16),
        "swa_strip_ema": bool(strip_ema),
    }
    if us_weights is not None:
        extra["swa_us_weights"] = _normalize_weights(len(us_paths), us_weights)
    if ussr_weights is not None:
        extra["swa_ussr_weights"] = _normalize_weights(len(ussr_paths), ussr_weights)
    if obs_features is not None:
        extra["obs_features"] = int(obs_features)

    out: dict[str, Any] = {
        "model_cfg": us_avg["model_cfg"],
        "ppo_cfg": us_avg.get("ppo_cfg", {}),
        "model": merged_sd,
        "update_count": max_update,
        "total_decisions": max_decisions,
        "extra": extra,
    }
    if obs_features is not None:
        out["obs_features"] = int(obs_features)
    if not strip_ema:
        out["ema"] = {
            "decay": 0.999,
            "warmup_steps": 0,
            "updates": max_update,
            "shadow": {
                k: (v.half().clone() if fp16 else v.float().clone())
                for k, v in merged_sd.items()
                if v.is_floating_point()
            },
        }
    return out


def _dedup_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for x in paths:
        rx = x.resolve()
        if rx not in seen:
            seen.add(rx)
            out.append(x)
    return out


def _parse_ckpt_update(path: Path) -> int | None:
    m = _CKPT_UPDATE_RE.search(path.name)
    if m:
        return int(m.group(1))
    return None


def _filter_by_update_range(
    paths: list[Path],
    min_update: int | None = None,
    max_update: int | None = None,
) -> list[Path]:
    if min_update is None and max_update is None:
        return paths
    out: list[Path] = []
    for p in paths:
        u = _parse_ckpt_update(p)
        if u is None:
            payload = torch.load(str(p), map_location="cpu", weights_only=False)
            u = int(payload.get("update_count", -1))
        if min_update is not None and u < min_update:
            continue
        if max_update is not None and u > max_update:
            continue
        out.append(p)
    return out


def _discover_run_dir_checkpoints(
    run_dir: Path,
    min_update: int | None = None,
    max_update: int | None = None,
) -> list[Path]:
    ckpt_dir = run_dir / "checkpoints"
    candidates = sorted(ckpt_dir.glob("ckpt_u*.pt")) if ckpt_dir.is_dir() else []
    if not candidates:
        candidates = sorted(run_dir.glob("ckpt_u*.pt"))
    candidates.sort(key=lambda p: (_parse_ckpt_update(p) or -1, p.name))
    return _filter_by_update_range(candidates, min_update=min_update, max_update=max_update)


def main() -> None:
    p = argparse.ArgumentParser(description="Average multiple AlphaStruggle checkpoints into an SWA / Model Soup.")
    p.add_argument("--inputs", nargs="*", default=[], help="Explicit checkpoint paths to average (uniform mode).")
    p.add_argument("--glob", type=str, default=None, help="Optional glob pattern for checkpoints (uniform mode).")
    p.add_argument("--run-dir", type=str, default=None, help="Run directory containing checkpoints/ckpt_u*.pt.")
    p.add_argument("--min-update", type=int, default=None, help="Minimum checkpoint update number (inclusive).")
    p.add_argument("--max-update", type=int, default=None, help="Maximum checkpoint update number (inclusive).")
    p.add_argument("--last-k", type=int, default=0, help="If >0 with --glob/--run-dir, keep only the last K sorted matches.")
    p.add_argument("--us-inputs", nargs="*", default=[], help="Independent US-tower checkpoints (side-split soup mode).")
    p.add_argument("--ussr-inputs", nargs="*", default=[], help="Independent USSR-tower checkpoints (side-split soup mode).")
    p.add_argument("--us-glob", type=str, default=None, help="Glob pattern for US-tower checkpoints (side-split soup mode).")
    p.add_argument("--ussr-glob", type=str, default=None, help="Glob pattern for USSR-tower checkpoints (side-split soup mode).")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-checkpoint weights (uniform mode).")
    p.add_argument("--us-weights", nargs="+", type=float, default=None, help="Optional per-checkpoint weights for US tower.")
    p.add_argument("--ussr-weights", nargs="+", type=float, default=None, help="Optional per-checkpoint weights for USSR tower.")
    p.add_argument("--raw", action="store_true", help="Average raw model weights instead of EMA weights.")
    p.add_argument("--strip-ema", action="store_true", help="Omit duplicate EMA shadow dict for compact inference checkpoints.")
    p.add_argument("--fp16", action="store_true", help="Export averaged floating-point weights in FP16.")
    p.add_argument("--output", type=str, required=True, help="Output SWA checkpoint path.")
    args = p.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_side_split_mode = bool(args.us_inputs or args.ussr_inputs or args.us_glob or args.ussr_glob)
    if is_side_split_mode:
        us_raw: list[Path] = [Path(x) for x in args.us_inputs]
        ussr_raw: list[Path] = [Path(x) for x in args.ussr_inputs]
        if args.us_glob:
            matched_us = _filter_by_update_range(
                sorted(Path(x) for x in glob.glob(args.us_glob)),
                min_update=args.min_update,
                max_update=args.max_update,
            )
            if args.last_k > 0:
                matched_us = matched_us[-args.last_k :]
            us_raw.extend(matched_us)
        if args.ussr_glob:
            matched_ussr = _filter_by_update_range(
                sorted(Path(x) for x in glob.glob(args.ussr_glob)),
                min_update=args.min_update,
                max_update=args.max_update,
            )
            if args.last_k > 0:
                matched_ussr = matched_ussr[-args.last_k :]
            ussr_raw.extend(matched_ussr)

        us_paths = _dedup_paths(us_raw)
        ussr_paths = _dedup_paths(ussr_raw)
        if not us_paths or not ussr_paths:
            raise SystemExit("Both US (--us-inputs/--us-glob) and USSR (--ussr-inputs/--ussr-glob) checkpoints must be provided for side-split soup!")
        print(f"[make_swa] Side-Split Independent Soup ({'RAW' if args.raw else 'EMA'}): US={len(us_paths)}, USSR={len(ussr_paths)}")
        out_payload = average_side_split_checkpoints(
            us_paths,
            ussr_paths,
            use_ema=not args.raw,
            us_weights=args.us_weights,
            ussr_weights=args.ussr_weights,
            strip_ema=args.strip_ema,
            fp16=args.fp16,
        )
    else:
        paths: list[Path] = [Path(x) for x in args.inputs]
        if args.run_dir:
            matched_rd = _discover_run_dir_checkpoints(
                Path(args.run_dir),
                min_update=args.min_update,
                max_update=args.max_update,
            )
            if args.last_k > 0:
                matched_rd = matched_rd[-args.last_k :]
            paths.extend(matched_rd)
        if args.glob:
            matched = _filter_by_update_range(
                sorted(Path(x) for x in glob.glob(args.glob)),
                min_update=args.min_update,
                max_update=args.max_update,
            )
            if args.last_k > 0:
                matched = matched[-args.last_k :]
            paths.extend(matched)
        unique_paths = _dedup_paths(paths)
        if not unique_paths:
            raise SystemExit("No checkpoints matched!")
        print(f"[make_swa] Averaging {len(unique_paths)} checkpoints ({'RAW' if args.raw else 'EMA'}):")
        for x in unique_paths:
            print(f"  - {x}")
        out_payload = average_checkpoints(
            unique_paths,
            use_ema=not args.raw,
            weights=args.weights,
            strip_ema=args.strip_ema,
            fp16=args.fp16,
        )

    torch.save(out_payload, str(out_path))
    size_mb = out_path.stat().st_size / 1e6
    print(
        f"[make_swa] Saved {out_path} ({size_mb:.2f} MB, update={out_payload['update_count']}, "
        f"dec={out_payload['total_decisions']:,}, strip_ema={args.strip_ema}, fp16={args.fp16})"
    )


if __name__ == "__main__":
    main()
