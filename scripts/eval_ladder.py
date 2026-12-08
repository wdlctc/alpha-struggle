#!/usr/bin/env python3
"""Evaluate an AlphaStruggle checkpoint across the external DeepStruggle Hugging Face Elo ladder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.ema import ModelEMA
from alpha_struggle.ladder import (
    DEFAULT_CACHE_DIR,
    DEFAULT_LADDER_ORDER,
    LADDER_CATALOG,
    elo_delta_from_win_rate,
    evaluate_ladder_rung,
)
from alpha_struggle.model import AlphaStruggleNet, ModelConfig


def load_alpha_struggle(path: str, device: torch.device, use_ema: bool = True) -> tuple[AlphaStruggleNet, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["model_cfg"])
    model = AlphaStruggleNet(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    if use_ema and "ema" in payload:
        ema = ModelEMA(model)
        ema.load_state_dict(payload["ema"])
        ema.copy_to(model)
    model.eval()
    meta = {
        "update_count": int(payload.get("update_count", 0)),
        "total_decisions": int(payload.get("total_decisions", 0)),
    }
    return model, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark AlphaStruggle against DeepStruggle HF Elo ladder.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument(
        "--rungs",
        nargs="+",
        default=list(DEFAULT_LADDER_ORDER),
        help=f"Ladder rungs to run. Available: {list(LADDER_CATALOG.keys())}",
    )
    p.add_argument("--seed-pairs", type=int, default=25, help="Paired seeds per rung (2x games total).")
    p.add_argument("--seed-offset", type=int, default=920_000)
    p.add_argument("--batch-envs", type=int, default=50)
    p.add_argument("--raw", action="store_true", help="Evaluate raw weights instead of EMA.")
    p.add_argument("--obs-features", type=int, default=0, help="obs_features bits for AlphaStruggle (0 for v1, 4 for v2).")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)

    model, meta = load_alpha_struggle(args.checkpoint, dev, use_ema=not args.raw)
    print(
        f"[eval_ladder] Checkpoint: {args.checkpoint} "
        f"(update={meta['update_count']}, decisions={meta['total_decisions']:,}, "
        f"weights={'raw' if args.raw else 'EMA'}, device={dev})",
        flush=True,
    )

    rows = []
    elo_estimates = []
    print("\n| Rung | Opponent | Win Rate | 95% CI | US | USSR | Avg Turn | Est. E8 Elo |", flush=True)
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)

    for rung_id in args.rungs:
        rung, res = evaluate_ladder_rung(
            model,
            rung_id=rung_id,
            num_seed_pairs=args.seed_pairs,
            seed_offset=args.seed_offset,
            device=dev,
            batch_envs=args.batch_envs,
            greedy=True,
            model_obs_features=args.obs_features,
            cache_dir=Path(args.cache_dir),
        )
        est_elo_str = "—"
        est_elo_val = None
        if rung.ref_elo is not None:
            est_elo_val = rung.ref_elo + elo_delta_from_win_rate(res.win_rate)
            elo_estimates.append(est_elo_val)
            est_elo_str = f"{est_elo_val:.0f}"

        print(
            f"| `{rung.rung_id}` | {rung.label} | **{res.win_rate*100:.1f}%** ({res.wins:g}/{res.games}) | "
            f"{res.ci_low*100:.1f}–{res.ci_high*100:.1f}% | {res.us_win_rate*100:.1f}% | "
            f"{res.ussr_win_rate*100:.1f}% | {res.mean_end_turn:.1f} | {est_elo_str} |",
            flush=True,
        )
        rows.append(
            {
                "rung_id": rung.rung_id,
                "label": rung.label,
                "ref_elo": rung.ref_elo,
                "est_elo": est_elo_val,
                "win_rate": res.win_rate,
                "ci_low": res.ci_low,
                "ci_high": res.ci_high,
                "us_win_rate": res.us_win_rate,
                "ussr_win_rate": res.ussr_win_rate,
                "games": res.games,
                "mean_end_turn": res.mean_end_turn,
                "ending_reasons": res.ending_reasons,
            }
        )

    if elo_estimates:
        mean_elo = sum(elo_estimates) / len(elo_estimates)
        print(f"\n[eval_ladder] Estimated E8 Leaderboard Elo (mean over calibrated rungs): {mean_elo:.0f}", flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"checkpoint": args.checkpoint, "meta": meta, "results": rows}, indent=2))
        print(f"[eval_ladder] Wrote JSON report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
