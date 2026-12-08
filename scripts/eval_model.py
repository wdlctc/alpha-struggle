#!/usr/bin/env python3
"""Standalone evaluation CLI: test an AlphaStruggle checkpoint against baseline bots or another checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.ema import ModelEMA
from alpha_struggle.eval import evaluate_against_opponent
from alpha_struggle.model import AlphaStruggleNet, ModelConfig
from alpha_struggle.search import SearchConfig


def load_model(path: str, device: torch.device, use_ema: bool = True) -> AlphaStruggleNet:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["model_cfg"])
    model = AlphaStruggleNet(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    if use_ema and "ema" in payload:
        ema = ModelEMA(model)
        ema.load_state_dict(payload["ema"])
        ema.copy_to(model)
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AlphaStruggle checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--opponent", type=str, default="heuristic", help="'random', 'heuristic', 'strategic', or checkpoint .pt path")
    p.add_argument("--seed-pairs", type=int, default=25, help="Number of paired seeds (2x games total).")
    p.add_argument("--seed-offset", type=int, default=900_000)
    p.add_argument("--raw", action="store_true", help="Evaluate raw weights instead of EMA weights.")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy argmax.")
    p.add_argument("--search", action="store_true", help="Enable AlphaDefect-style test-time IS-MCTS search.")
    p.add_argument("--sims", type=int, default=32, help="IS-MCTS simulations per uncertain decision.")
    p.add_argument("--beta", type=float, default=0.06, help="IS-MCTS regularized policy improvement beta.")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)

    model = load_model(args.checkpoint, dev, use_ema=not args.raw)
    opp: str | AlphaStruggleNet
    if args.opponent.endswith(".pt") or Path(args.opponent).exists():
        opp = load_model(args.opponent, dev, use_ema=True)
    else:
        opp = args.opponent

    search_cfg = SearchConfig(num_simulations=args.sims, beta=args.beta) if args.search else None

    res = evaluate_against_opponent(
        model,
        opponent=opp,
        num_seed_pairs=args.seed_pairs,
        seed_offset=args.seed_offset,
        device=dev,
        greedy=not args.stochastic,
        search_cfg=search_cfg,
    )
    print(res.format_summary())
    print("Ending reasons:", res.ending_reasons)


if __name__ == "__main__":
    main()
