#!/usr/bin/env python3
"""Build an SWA / Model Soup checkpoint by averaging EMA weights across multiple AlphaStruggle checkpoints.

Usage:
    python scripts/make_swa.py \
        --inputs runs/alpha_struggle_h100_v3/checkpoints/ckpt_u008600.pt ... \
        --output runs/alpha_struggle_h100_v3/checkpoints/swa_u8600_u9600.pt
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Any

import torch


def _extract_weights(payload: dict[str, Any], use_ema: bool = True) -> dict[str, torch.Tensor]:
    sd = {k: v.detach().cpu().clone() for k, v in payload["model"].items()}
    if use_ema and "ema" in payload and payload["ema"].get("shadow"):
        for k, v in payload["ema"]["shadow"].items():
            if k in sd:
                sd[k] = v.detach().cpu().to(dtype=sd[k].dtype)
    return sd


def average_checkpoints(paths: list[Path], use_ema: bool = True) -> dict[str, Any]:
    if not paths:
        raise ValueError("No input checkpoints provided")

    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    ref_payload: dict[str, Any] = {}
    max_update = 0
    max_decisions = 0

    for idx, p in enumerate(paths):
        payload = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = _extract_weights(payload, use_ema=use_ema)
        max_update = max(max_update, int(payload.get("update_count", 0)))
        max_decisions = max(max_decisions, int(payload.get("total_decisions", 0)))
        if idx == 0:
            ref_payload = payload
            for k, v in sd.items():
                dtypes[k] = v.dtype
                acc[k] = v.double() if v.is_floating_point() else v.clone()
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k].add_(v.double())

    n = float(len(paths))
    avg_sd: dict[str, torch.Tensor] = {}
    for k, v in acc.items():
        if v.is_floating_point():
            avg_sd[k] = (v / n).to(dtype=dtypes[k])
        else:
            avg_sd[k] = v

    return {
        "model_cfg": ref_payload["model_cfg"],
        "ppo_cfg": ref_payload.get("ppo_cfg", {}),
        "model": avg_sd,
        "ema": {
            "decay": 0.999,
            "warmup_steps": 0,
            "updates": max_update,
            "shadow": {k: v.float().clone() for k, v in avg_sd.items() if v.is_floating_point()},
        },
        "update_count": max_update,
        "total_decisions": max_decisions,
        "extra": {
            "swa_count": len(paths),
            "swa_sources": [p.name for p in paths],
            "swa_use_ema": use_ema,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Average multiple AlphaStruggle checkpoints into an SWA / Model Soup.")
    p.add_argument("--inputs", nargs="*", default=[], help="Explicit checkpoint paths to average.")
    p.add_argument("--glob", type=str, default=None, help="Optional glob pattern for checkpoints.")
    p.add_argument("--last-k", type=int, default=0, help="If >0 with --glob, keep only the last K sorted matches.")
    p.add_argument("--raw", action="store_true", help="Average raw model weights instead of EMA weights.")
    p.add_argument("--output", type=str, required=True, help="Output SWA checkpoint path.")
    args = p.parse_args()

    paths: list[Path] = [Path(x) for x in args.inputs]
    if args.glob:
        matched = sorted(Path(x) for x in glob.glob(args.glob))
        if args.last_k > 0:
            matched = matched[-args.last_k :]
        paths.extend(matched)

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for x in paths:
        rx = x.resolve()
        if rx not in seen:
            seen.add(rx)
            unique_paths.append(x)

    if not unique_paths:
        raise SystemExit("No checkpoints matched!")

    print(f"[make_swa] Averaging {len(unique_paths)} checkpoints ({'RAW' if args.raw else 'EMA'}):")
    for x in unique_paths:
        print(f"  - {x}")

    out_payload = average_checkpoints(unique_paths, use_ema=not args.raw)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, str(out_path))
    size_mb = out_path.stat().st_size / 1e6
    print(f"[make_swa] Saved {out_path} ({size_mb:.2f} MB, update={out_payload['update_count']}, dec={out_payload['total_decisions']:,})")


if __name__ == "__main__":
    main()
