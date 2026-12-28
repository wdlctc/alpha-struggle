#!/usr/bin/env python3
"""Evaluate an AlphaStruggle checkpoint across the external DeepStruggle HF & local Elo ladder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.ema import ModelEMA
from alpha_struggle.eval import resolve_model_obs_features
from alpha_struggle.ladder import (
    DEFAULT_CACHE_DIR,
    DEFAULT_LADDER_ORDER,
    LADDER_CATALOG,
    AlphaStruggleCheckpointOpponent,
    elo_delta_from_win_rate,
    evaluate_ladder_rung,
    evaluate_vs_ladder_opponent_batched,
    evaluate_vs_ladder_opponent_search,
    fit_bradley_terry_elo,
)
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.search import SearchConfig


def load_alpha_struggle(path: str, device: torch.device, use_ema: bool = True) -> tuple[AlphaStruggleNet, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["model_cfg"])
    model = AlphaStruggleNet(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    if use_ema and "ema" in payload:
        ema = ModelEMA(model)
        ema.load_state_dict(payload["ema"])
        ema.copy_to(model)
    model.eval()
    meta: dict[str, Any] = {
        "update_count": int(payload.get("update_count", 0)),
        "total_decisions": int(payload.get("total_decisions", 0)),
        "obs_features": resolve_model_obs_features(model, explicit_obs_features=None, payload=payload),
        "payload_obs_features": payload.get("obs_features"),
    }
    return model, meta


def _parse_extra_anchor(spec: str) -> tuple[str, str, float, int | None]:
    """Parse `--extra-anchor label:path:ref_elo[:obs_features]` cleanly."""
    parts = spec.split(":")
    if len(parts) == 3:
        label, path_s, ref_s = parts
        return label.strip(), path_s.strip(), float(ref_s), None
    if len(parts) == 4:
        label, path_s, ref_s, obs_s = parts
        return label.strip(), path_s.strip(), float(ref_s), int(obs_s)
    raise ValueError(
        f"Invalid --extra-anchor {spec!r}; expected 'label:path:ref_elo' or 'label:path:ref_elo:obs_features'"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark AlphaStruggle against DeepStruggle HF & local Elo ladder.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument(
        "--rungs",
        nargs="*",
        default=list(DEFAULT_LADDER_ORDER),
        help=f"Ladder rungs to run. Available: {list(LADDER_CATALOG.keys())}",
    )
    p.add_argument(
        "--extra-anchor",
        action="append",
        default=[],
        help="Additional frozen AlphaStruggle anchor formatted as 'label:path:ref_elo' (or ':obs_features'). Repeatable.",
    )
    p.add_argument("--seed-pairs", type=int, default=25, help="Paired seeds per rung (2x games total).")
    p.add_argument("--seed-offset", type=int, default=920_000)
    p.add_argument("--batch-envs", type=int, default=50)
    p.add_argument("--raw", action="store_true", help="Evaluate raw weights instead of EMA.")
    p.add_argument(
        "--obs-features",
        type=int,
        default=None,
        help="obs_features bits for AlphaStruggle (default: auto-detected from checkpoint, fallback 0).",
    )
    p.add_argument("--search", action="store_true", help="Enable belief-guided SO-ISMCTS test-time search.")
    p.add_argument("--sims", type=int, default=32, help="IS-MCTS simulations per uncertain decision.")
    p.add_argument("--beta", type=float, default=0.06, help="IS-MCTS regularized policy improvement beta.")
    p.add_argument("--no-neural-det", action="store_true", help="Disable neural opp-hand weighted determinization.")
    p.add_argument("--no-batched-search", action="store_true", help="Disable batched GPU tree expansion in IS-MCTS.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)

    model, meta = load_alpha_struggle(args.checkpoint, dev, use_ema=not args.raw)
    obs_features = int(args.obs_features) if args.obs_features is not None else int(meta["obs_features"])
    search_cfg = (
        SearchConfig(
            num_simulations=args.sims,
            beta=args.beta,
            obs_features=obs_features,
            use_neural_determinization=not args.no_neural_det,
            batched=not args.no_batched_search,
        )
        if args.search
        else None
    )

    search_note = f", search=IS-MCTS({args.sims}sim, beta={args.beta})" if search_cfg is not None else ""
    print(
        f"[eval_ladder] Checkpoint: {args.checkpoint} "
        f"(update={meta['update_count']}, decisions={meta['total_decisions']:,}, "
        f"weights={'raw' if args.raw else 'EMA'}, obs_features={obs_features}, device={dev}{search_note})",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    elo_estimates: list[float] = []
    bt_inputs: list[tuple[float, float, int]] = []
    bt_pair_outcomes: list[tuple[float, list[float]]] = []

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
            model_obs_features=obs_features,
            cache_dir=Path(args.cache_dir),
            search_cfg=search_cfg,
        )
        est_elo_str = "—"
        est_elo_val = None
        if rung.ref_elo is not None:
            est_elo_val = rung.ref_elo + elo_delta_from_win_rate(res.win_rate)
            elo_estimates.append(est_elo_val)
            bt_inputs.append((float(rung.ref_elo), float(res.wins), int(res.games)))
            if res.pair_scores is not None:
                bt_pair_outcomes.append((float(rung.ref_elo), list(res.pair_scores)))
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
                "wins": res.wins,
                "win_rate": res.win_rate,
                "ci_low": res.ci_low,
                "ci_high": res.ci_high,
                "us_win_rate": res.us_win_rate,
                "ussr_win_rate": res.ussr_win_rate,
                "games": res.games,
                "mean_end_turn": res.mean_end_turn,
                "ending_reasons": res.ending_reasons,
                **({"search_stats": res.search_stats} if res.search_stats is not None else {}),
            }
        )

    for spec in args.extra_anchor:
        label, ckpt_path, ref_elo, anchor_obs = _parse_extra_anchor(spec)
        opp = AlphaStruggleCheckpointOpponent(
            checkpoint_path=ckpt_path,
            label=f"{label} ({ref_elo:.1f} Elo)",
            device=dev,
            use_ema=True,
            obs_features=anchor_obs,
        )
        if search_cfg is not None:
            res = evaluate_vs_ladder_opponent_search(
                model,
                opponent=opp,
                search_cfg=search_cfg,
                num_seed_pairs=args.seed_pairs,
                seed_offset=args.seed_offset,
                device=dev,
                model_obs_features=obs_features,
            )
        else:
            res = evaluate_vs_ladder_opponent_batched(
                model,
                opponent=opp,
                num_seed_pairs=args.seed_pairs,
                seed_offset=args.seed_offset,
                device=dev,
                batch_envs=args.batch_envs,
                greedy=True,
                model_obs_features=obs_features,
            )
        est_elo_val = ref_elo + elo_delta_from_win_rate(res.win_rate)
        elo_estimates.append(est_elo_val)
        bt_inputs.append((float(ref_elo), float(res.wins), int(res.games)))
        if res.pair_scores is not None:
            bt_pair_outcomes.append((float(ref_elo), list(res.pair_scores)))

        print(
            f"| `anchor:{label}` | {opp.label} | **{res.win_rate*100:.1f}%** ({res.wins:g}/{res.games}) | "
            f"{res.ci_low*100:.1f}–{res.ci_high*100:.1f}% | {res.us_win_rate*100:.1f}% | "
            f"{res.ussr_win_rate*100:.1f}% | {res.mean_end_turn:.1f} | {est_elo_val:.0f} |",
            flush=True,
        )
        rows.append(
            {
                "rung_id": f"anchor:{label}",
                "label": opp.label,
                "checkpoint_path": ckpt_path,
                "ref_elo": ref_elo,
                "est_elo": est_elo_val,
                "wins": res.wins,
                "win_rate": res.win_rate,
                "ci_low": res.ci_low,
                "ci_high": res.ci_high,
                "us_win_rate": res.us_win_rate,
                "ussr_win_rate": res.ussr_win_rate,
                "games": res.games,
                "mean_end_turn": res.mean_end_turn,
                "ending_reasons": res.ending_reasons,
                **({"search_stats": res.search_stats} if res.search_stats is not None else {}),
            }
        )

    bt_summary: dict[str, float] | None = None
    legacy_mean_elo: float | None = None
    if bt_inputs:
        bt_summary = fit_bradley_terry_elo(
            bt_inputs,
            pair_outcomes=bt_pair_outcomes if len(bt_pair_outcomes) == len(bt_inputs) else None,
        )
        legacy_mean_elo = bt_summary["legacy_mean_elo"]
        print(
            f"\n[eval_ladder] Joint Bradley-Terry MLE Elo: {bt_summary['bt_elo']:.1f} "
            f"(95% CI {bt_summary['bt_ci_low']:.1f}–{bt_summary['bt_ci_high']:.1f}, "
            f"SE={bt_summary['bt_se']:.1f}, n={int(bt_summary['total_games'])})",
            flush=True,
        )
        print(
            f"[eval_ladder] Legacy arithmetic mean Elo (over {len(elo_estimates)} calibrated rungs): "
            f"{legacy_mean_elo:.1f}",
            flush=True,
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "checkpoint": args.checkpoint,
                    "obs_features": obs_features,
                    "meta": {k: v for k, v in meta.items() if k != "payload_obs_features"},
                    "bt_summary": bt_summary,
                    "legacy_mean_elo": legacy_mean_elo,
                    "results": rows,
                },
                indent=2,
            )
        )
        print(f"[eval_ladder] Wrote JSON report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
