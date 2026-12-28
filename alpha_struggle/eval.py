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
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from .card_tracker import PublicCardBeliefTracker
from .engine_loader import ensure_deepstruggle_on_path, load_ts_engine
from .features import BASE_ACTION_SIZE, BASE_OBS_SIZE, OBS_FEAT_OWN_KNOWN, get_obs_width
from .model import AlphaStruggleNet
from .search import InformationSetTreeSearch, SearchConfig


def resolve_model_obs_features(
    model: AlphaStruggleNet | None,
    explicit_obs_features: int | None = None,
    payload: dict[str, Any] | None = None,
) -> int:
    """Resolve `obs_features` bitmask cleanly with explicit > checkpoint metadata > ModelConfig priority (BUG-23)."""
    if explicit_obs_features is not None:
        return int(explicit_obs_features)
    if payload is not None:
        if payload.get("obs_features") is not None:
            return int(payload["obs_features"])
        extra = payload.get("extra")
        if isinstance(extra, dict) and extra.get("obs_features") is not None:
            return int(extra["obs_features"])
        mcfg = payload.get("model_cfg")
        if isinstance(mcfg, dict) and mcfg.get("obs_features") is not None:
            return int(mcfg["obs_features"])
    if model is not None:
        return int(getattr(getattr(model, "cfg", None), "obs_features", 0))
    return 0


def make_card_belief_tracker(
    model: AlphaStruggleNet,
    num_envs: int,
    obs_features: int = 0,
) -> PublicCardBeliefTracker | None:
    """Instantiate a `PublicCardBeliefTracker` matching `model.cfg.feature_version` & `obs_features`."""
    if not bool(getattr(getattr(model, "cfg", None), "use_card_belief", False)):
        return None
    tracker_version = 2 if int(getattr(getattr(model, "cfg", None), "feature_version", 1)) >= 2 else 1
    own_known = bool(int(obs_features) & OBS_FEAT_OWN_KNOWN)
    return PublicCardBeliefTracker(num_envs, tracker_version=tracker_version, own_known=own_known)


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
    pair_scores: list[float] | None = None
    search_stats: dict[str, int] | None = None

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


def _model_input_dtype(model: AlphaStruggleNet) -> torch.dtype:
    try:
        dt = next(model.parameters()).dtype
        if dt in (torch.float16, torch.bfloat16):
            return dt
    except StopIteration:
        pass
    return torch.float32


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
) -> int:
    player = state.ctx().decision_player
    obs_width = get_obs_width(int(obs_features))
    obs_np = np.asarray(
        ts.extract_observation_features(state, player, int(obs_features)),
        dtype=np.float32,
    )[:obs_width]
    mask_np = np.asarray(
        ts.Engine.get_flat_action_mask(state, False, False),
        dtype=np.uint8,
    )[:BASE_ACTION_SIZE]
    in_dtype = _model_input_dtype(model)
    obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device=device, dtype=in_dtype)
    mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device=device)
    belief_t = None
    if tracker is not None and getattr(model.cfg, "use_card_belief", False):
        b_np = tracker.update_and_get(obs_np[None, :])
        belief_t = torch.from_numpy(b_np).to(device=device, dtype=in_dtype)
    acts, _logp, _val = model.act(obs_t, mask_t, greedy=greedy, temperature=temperature, card_belief=belief_t)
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
    opp_obs_features: int | None = None,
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

    eff_obs_features = int(obs_features)
    obs_width = get_obs_width(eff_obs_features)

    if opp_net is not None:
        if opp_obs_features is not None:
            eff_opp_obs = int(opp_obs_features)
        else:
            opp_cfg_obs = int(getattr(getattr(opp_net, "cfg", None), "obs_features", 0))
            if opp_cfg_obs != 0:
                eff_opp_obs = opp_cfg_obs
            elif obs_width == BASE_OBS_SIZE:
                eff_opp_obs = eff_obs_features
            else:
                eff_opp_obs = 0
    else:
        eff_opp_obs = 0

    model_player = ts.Player.US if model_is_us else ts.Player.USSR
    model_tracker = make_card_belief_tracker(model, 1, obs_features=eff_obs_features)
    opp_tracker = (
        make_card_belief_tracker(opp_net, 1, obs_features=eff_opp_obs)
        if opp_net is not None
        else None
    )

    steps = 0
    while not ts.Engine.is_terminal(state) and steps < max_steps:
        dec_player = state.ctx().decision_player
        if dec_player == ts.Player.NONE:
            if not ts.Engine.auto_advance_step(state):
                break
            continue
        if dec_player == model_player:
            if searcher is not None:
                if model_tracker is not None:
                    obs_np = np.asarray(
                        ts.extract_observation_features(state, dec_player, eff_obs_features),
                        dtype=np.float32,
                    )[:obs_width]
                    b_np = model_tracker.update_and_get(obs_np[None, :])
                    flat_act = searcher.select_action(
                        state,
                        belief_snap=model_tracker.clone_env(0),
                        root_belief=b_np[0],
                    )
                else:
                    flat_act = searcher.select_action(state)
            else:
                flat_act = _select_model_flat_action(
                    ts,
                    model,
                    state,
                    device=device,
                    greedy=greedy,
                    temperature=temperature,
                    obs_features=eff_obs_features,
                    tracker=model_tracker,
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
                obs_features=eff_opp_obs,
                tracker=opp_tracker,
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
    obs_features: int | None = None,
    search_cfg: SearchConfig | None = None,
    opp_obs_features: int | None = None,
) -> EvalResult:
    """Evaluate `model` across `num_seed_pairs` seeds (playing BOTH US and USSR per seed = `2 * num_seed_pairs` games)."""
    ts = load_ts_engine()
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    if isinstance(opponent, AlphaStruggleNet):
        opponent.eval()

    resolved_obs_features = resolve_model_obs_features(model, explicit_obs_features=obs_features)

    eff_search_cfg = search_cfg
    if eff_search_cfg is not None and eff_search_cfg.obs_features == 0 and resolved_obs_features != 0:
        eff_search_cfg = replace(eff_search_cfg, obs_features=resolved_obs_features)

    searcher = InformationSetTreeSearch(model, cfg=eff_search_cfg, device=dev) if eff_search_cfg is not None else None

    us_wins = 0.0
    ussr_wins = 0.0
    turns: list[int] = []
    pair_scores: list[float] = []
    reasons: Counter[str] = Counter()

    for k in range(num_seed_pairs):
        seed = seed_offset + k
        s_us, t_us, r_us = _play_single_game(
            ts,
            model,
            opponent,
            model_is_us=True,
            seed=seed,
            device=dev,
            greedy=greedy,
            temperature=temperature,
            obs_features=resolved_obs_features,
            searcher=searcher,
            opp_obs_features=opp_obs_features,
        )
        us_wins += s_us
        turns.append(t_us)
        reasons[r_us] += 1

        s_ussr, t_ussr, r_ussr = _play_single_game(
            ts,
            model,
            opponent,
            model_is_us=False,
            seed=seed,
            device=dev,
            greedy=greedy,
            temperature=temperature,
            obs_features=resolved_obs_features,
            searcher=searcher,
            opp_obs_features=opp_obs_features,
        )
        ussr_wins += s_ussr
        turns.append(t_ussr)
        reasons[r_ussr] += 1
        pair_scores.append(float(s_us + s_ussr))

    if was_training:
        model.train()

    total_games = 2 * num_seed_pairs
    total_wins = us_wins + ussr_wins
    wr = total_wins / max(total_games, 1)
    lo, hi = wilson_ci(total_wins, total_games)
    opp_name = opponent if isinstance(opponent, str) else "checkpoint"
    search_stats: dict[str, int] | None = None
    if searcher is not None and eff_search_cfg is not None:
        opp_name = f"{opp_name} [IS-MCTS {eff_search_cfg.num_simulations}sim]"
        search_stats = {
            "total_queries": searcher.total_queries,
            "searched_queries": searcher.searched_queries,
            "changed_greedy": searcher.changed_greedy,
            "nn_evals": searcher.nn_evals,
            "nn_batches": searcher.nn_batches,
            "internal_skips": searcher.internal_skips,
        }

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
        pair_scores=pair_scores,
        search_stats=search_stats,
    )
