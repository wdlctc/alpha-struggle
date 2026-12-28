#!/usr/bin/env python3
"""Standalone evaluation CLI: test an AlphaStruggle checkpoint against baseline bots or another checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.ema import ModelEMA
from alpha_struggle.eval import evaluate_against_opponent, resolve_model_obs_features
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.search import SearchConfig


def load_model_with_payload(
    path: str,
    device: torch.device,
    use_ema: bool = True,
) -> tuple[AlphaStruggleNet, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["model_cfg"])
    model = AlphaStruggleNet(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    if use_ema and "ema" in payload:
        ema = ModelEMA(model)
        ema.load_state_dict(payload["ema"])
        ema.copy_to(model)
    model.eval()
    return model, payload


def load_model(path: str, device: torch.device, use_ema: bool = True) -> AlphaStruggleNet:
    model, _payload = load_model_with_payload(path, device, use_ema=use_ema)
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AlphaStruggle checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--opponent", type=str, default="heuristic", help="'random', 'heuristic', 'strategic', or checkpoint .pt path")
    p.add_argument("--seed-pairs", type=int, default=25, help="Number of paired seeds (2x games total).")
    p.add_argument("--seed-offset", type=int, default=900_000)
    p.add_argument("--raw", action="store_true", help="Evaluate raw weights instead of EMA weights.")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy argmax.")
    p.add_argument(
        "--obs-features",
        type=int,
        default=None,
        help="obs_features bits for checkpoint (default: auto-detected from checkpoint, fallback 0).",
    )
    p.add_argument(
        "--opp-obs-features",
        type=int,
        default=None,
        help="Optional obs_features override when opponent is a checkpoint .pt path.",
    )
    p.add_argument("--search", action="store_true", help="Enable AlphaDefect-style test-time SO-ISMCTS search.")
    p.add_argument("--sims", type=int, default=32, help="IS-MCTS simulations per uncertain decision.")
    p.add_argument("--beta", type=float, default=0.06, help="IS-MCTS regularized policy improvement beta.")
    p.add_argument("--no-neural-det", action="store_true", help="Disable neural opp-hand weighted determinization.")
    p.add_argument("--no-batched-search", action="store_true", help="Disable batched GPU tree expansion in IS-MCTS.")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)

    model, payload = load_model_with_payload(args.checkpoint, dev, use_ema=not args.raw)
    obs_features = resolve_model_obs_features(model, explicit_obs_features=args.obs_features, payload=payload)

    opp: str | AlphaStruggleNet
    opp_obs_features: int | None = args.opp_obs_features
    if args.opponent.endswith(".pt") or Path(args.opponent).exists():
        opp_net, opp_payload = load_model_with_payload(args.opponent, dev, use_ema=True)
        opp = opp_net
        if opp_obs_features is None:
            detected_opp = resolve_model_obs_features(opp_net, explicit_obs_features=None, payload=opp_payload)
            if detected_opp != 0 or obs_features == 0:
                opp_obs_features = detected_opp
    else:
        opp = args.opponent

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

    res = evaluate_against_opponent(
        model,
        opponent=opp,
        num_seed_pairs=args.seed_pairs,
        seed_offset=args.seed_offset,
        device=dev,
        greedy=not args.stochastic,
        obs_features=obs_features,
        search_cfg=search_cfg,
        opp_obs_features=opp_obs_features,
    )
    print(f"[eval_model] obs_features={obs_features}" + (f", opp_obs_features={opp_obs_features}" if isinstance(opp, AlphaStruggleNet) else ""))
    print(res.format_summary())
    print("Ending reasons:", res.ending_reasons)
    if res.search_stats is not None:
        print("Search stats:", res.search_stats)


if __name__ == "__main__":
    main()
