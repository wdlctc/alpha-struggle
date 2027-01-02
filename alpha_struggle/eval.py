"""Paired-seed evaluation harness for AlphaStruggle vs DeepStruggle baseline bots & checkpoints.

Follows AlphaDefect's evaluation discipline:
  - Fixed evaluation seeds never used in training
  - Paired US/USSR seating on each seed (plays seed s as US and seed s as USSR)
  - Strictly public observations (`opp_true_hand=None`) and greedy play by default
  - Reports win rate with 95% Wilson confidence intervals, US/USSR split, mean turn, and ending reasons
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .card_tracker import PublicCardBeliefTracker
from .engine_loader import ensure_deepstruggle_on_path, load_ts_engine
from .features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from .model import AlphaStruggleNet
from .search import InformationSetTreeSearch, SearchConfig
from .turn_history import TurnHistoryTracker


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for proportion `wins / n`."""
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@dataclass
class EvalResult:
    opponent: str
    games: int
    wins: float
    win_rate: float
    ci_low: float
    ci_high: float
    us_win_rate: float
    ussr_win_rate: float
    mean_end_turn: float
    ending_reasons: dict[str, int]

    def format_summary(self) -> str:
        return (
            f"vs {self.opponent}: {self.win_rate * 100:.1f}% "
            f"(95% CI {self.ci_low * 100:.1f}-{self.ci_high * 100:.1f}%, "
            f"US={self.us_win_rate * 100:.1f}%, USSR={self.ussr_win_rate * 100:.1f}%, "
            f"n={self.games}, turn={self.mean_end_turn:.1f})"
        )


def _make_baseline_bot(spec: str, role: str) -> Any:
    ensure_deepstruggle_on_path()
    spec_l = spec.lower()
    if spec_l == "random":
        from bot.random_bot import RandomBot  # type: ignore[import-not-found]
        return RandomBot(role)
    if spec_l == "heuristic":
        from bot.heuristic_bot import HeuristicBot  # type: ignore[import-not-found]
        return HeuristicBot(role)
    if spec_l == "strategic":
        from bot.strategic_bot import StrategicBot  # type: ignore[import-not-found]
        return StrategicBot(role)
    raise ValueError(f"Unknown baseline bot spec: {spec!r} (expected 'random', 'heuristic', 'strategic')")


@torch.no_grad()
def _select_model_flat_action(
    ts: Any,
    model: AlphaStruggleNet,
    state: Any,
    device: torch.device,
    greedy: bool = True,
    temperature: float = 1.0,
    obs_features: int = 0,
    tracker: PublicCardBeliefTracker | None = None,
    history_tracker: TurnHistoryTracker | None = None,
) -> int:
    player = state.ctx().decision_player
    obs_np = np.asarray(
        ts.extract_observation_features(state, player, int(obs_features)),
        dtype=np.float32,
    )[:BASE_OBS_SIZE]
    mask_np = np.asarray(
        ts.Engine.get_flat_action_mask(state, False, False),
        dtype=np.uint8,
    )[:BASE_ACTION_SIZE]
    obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)
    belief_t = None
    if tracker is not None and getattr(model.cfg, "use_card_belief", False):
        b_np = tracker.update_and_get(obs_np[None, :])
        belief_t = torch.from_numpy(b_np).to(device)
    history_t = None
    if history_tracker is not None and getattr(model.cfg, "use_turn_history", False):
        h_np = history_tracker.update_and_get(obs_np[None, :])
        history_t = torch.from_numpy(h_np).to(device)
    acts, _logp, _val = model.act(
        obs_t, mask_t, greedy=greedy, temperature=temperature, card_belief=belief_t, turn_history=history_t
    )
    return int(acts.item())


def _select_bot_micro_action(ts: Any, bot: Any, state: Any) -> Any:
    d = state.to_dict()
    act_dict = bot.select_action(d, d.get("legal_actions", {}))
    if act_dict is None:
        # Engine fallback: first legal flat action
        mask = np.asarray(ts.Engine.get_flat_action_mask(state, False, False), dtype=np.uint8)[:BASE_ACTION_SIZE]
        first = int(np.flatnonzero(mask)[0])
        return ts.decode_flat_action(state, first)
    return ts.MicroAction(
        ts.DecisionType(int(act_dict["decision_type"])),
        int(act_dict["primary_id"]),
        int(act_dict["secondary_id"]),
        int(act_dict["flags"]),
    )


def _play_single_game(
    ts: Any,
    model: AlphaStruggleNet,
    opponent: str | AlphaStruggleNet,
    model_is_us: bool,
    seed: int,
    device: torch.device,
    greedy: bool = True,
    temperature: float = 1.0,
    obs_features: int = 0,
    searcher: InformationSetTreeSearch | None = None,
    max_steps: int = 2500,
) -> tuple[float, int, str]:
    """Play one full game and return `(model_score in {0, 0.5, 1}, end_turn, ending_reason)`."""
    state = ts.GameState()
    ts.Engine.init_game(state, int(seed))
    while not ts.Engine.is_terminal(state) and state.ctx().decision_player == ts.Player.NONE:
        if not ts.Engine.auto_advance_step(state):
            break

    opp_bot = None
    opp_net = None
    if isinstance(opponent, str):
        opp_bot = _make_baseline_bot(opponent, "USSR" if model_is_us else "US")
    else:
        opp_net = opponent

    model_player = ts.Player.US if model_is_us else ts.Player.USSR
    need_tracker = getattr(model.cfg, "use_card_belief", False) or (
        opp_net is not None and getattr(opp_net.cfg, "use_card_belief", False)
    )
    tracker = PublicCardBeliefTracker(1) if need_tracker else None
    need_history = getattr(model.cfg, "use_turn_history", False) or (
        opp_net is not None and getattr(opp_net.cfg, "use_turn_history", False)
    )
    history_tracker = TurnHistoryTracker(1) if need_history else None

    steps = 0
    while not ts.Engine.is_terminal(state) and steps < max_steps:
        dec_player = state.ctx().decision_player
        if dec_player == ts.Player.NONE:
            if not ts.Engine.auto_advance_step(state):
                break
            continue
        if dec_player == model_player:
            if searcher is not None:
                flat_act = searcher.select_action(state)
            else:
                flat_act = _select_model_flat_action(
                    ts,
                    model,
                    state,
                    device=device,
                    greedy=greedy,
                    temperature=temperature,
                    obs_features=obs_features,
                    tracker=tracker,
                    history_tracker=history_tracker,
                )
            ts.Engine.step_flat(state, flat_act, auto_advance=True)
        elif opp_net is not None:
            flat_act = _select_model_flat_action(
                ts,
                opp_net,
                state,
                device=device,
                greedy=greedy,
                temperature=temperature,
                obs_features=obs_features,
                tracker=tracker,
                history_tracker=history_tracker,
            )
            ts.Engine.step_flat(state, flat_act, auto_advance=True)
        else:
            ma = _select_bot_micro_action(ts, opp_bot, state)
            ts.Engine.step(state, ma, auto_advance=True)
        steps += 1

    util = float(ts.Engine.get_terminal_utility(state)) if ts.Engine.is_terminal(state) else 0.0
    model_ret = util if model_is_us else -util
    score = 1.0 if model_ret > 0.0 else (0.0 if model_ret < 0.0 else 0.5)
    reason = str(ts.game_ending_reason(state)) if ts.Engine.is_terminal(state) else "timeout"
    return score, int(state.turn), reason


def evaluate_against_opponent(
    model: AlphaStruggleNet,
    opponent: str | AlphaStruggleNet = "heuristic",
    num_seed_pairs: int = 10,
    seed_offset: int = 900_000,
    device: torch.device | str = "cpu",
    greedy: bool = True,
    temperature: float = 1.0,
    obs_features: int = 0,
    search_cfg: SearchConfig | None = None,
) -> EvalResult:
    """Evaluate `model` across `num_seed_pairs` seeds (playing BOTH US and USSR per seed = `2 * num_seed_pairs` games)."""
    ts = load_ts_engine()
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    if isinstance(opponent, AlphaStruggleNet):
        opponent.eval()

    searcher = InformationSetTreeSearch(model, cfg=search_cfg, device=dev) if search_cfg is not None else None

    us_wins = 0.0
    ussr_wins = 0.0
    turns: list[int] = []
    reasons: Counter[str] = Counter()

    for k in range(num_seed_pairs):
        seed = seed_offset + k
        s_us, t_us, r_us = _play_single_game(
            ts, model, opponent, model_is_us=True, seed=seed, device=dev,
            greedy=greedy, temperature=temperature, obs_features=obs_features,
            searcher=searcher,
        )
        us_wins += s_us
        turns.append(t_us)
        reasons[r_us] += 1

        s_ussr, t_ussr, r_ussr = _play_single_game(
            ts, model, opponent, model_is_us=False, seed=seed, device=dev,
            greedy=greedy, temperature=temperature, obs_features=obs_features,
            searcher=searcher,
        )
        ussr_wins += s_ussr
        turns.append(t_ussr)
        reasons[r_ussr] += 1

    if was_training:
        model.train()

    total_games = 2 * num_seed_pairs
    total_wins = us_wins + ussr_wins
    wr = total_wins / max(total_games, 1)
    lo, hi = wilson_ci(total_wins, total_games)
    opp_name = opponent if isinstance(opponent, str) else "checkpoint"
    if searcher is not None:
        opp_name = f"{opp_name} [IS-MCTS {search_cfg.num_simulations}sim]"

    return EvalResult(
        opponent=opp_name,
        games=total_games,
        wins=total_wins,
        win_rate=wr,
        ci_low=lo,
        ci_high=hi,
        us_win_rate=us_wins / max(num_seed_pairs, 1),
        ussr_win_rate=ussr_wins / max(num_seed_pairs, 1),
        mean_end_turn=float(np.mean(turns)) if turns else 0.0,
        ending_reasons=dict(reasons),
    )
