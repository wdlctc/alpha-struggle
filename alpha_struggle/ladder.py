"""External Strong-Opponent Elo Ladder using published DeepStruggle checkpoints from Hugging Face.

Loads `mihaild/deepstruggle` LadderNet checkpoints directly via DeepStruggle's own model
constructors and runs high-throughput paired-seed evaluations (both US and USSR per seed)
using `ts.VectorizedBatchRunner`, respecting each seat's exact `obs_features` and action view.
"""

from __future__ import annotations

import math
import os
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from .card_tracker import PublicCardBeliefTracker
from .engine_loader import PROJECT_ROOT, ensure_deepstruggle_on_path, load_ts_engine
from .eval import EvalResult, evaluate_against_opponent, wilson_ci
from .features import BASE_ACTION_SIZE, BASE_OBS_SIZE
from .model import AlphaStruggleNet
from .search import SearchConfig
from .turn_history import TurnHistoryTracker

HF_BASE_URL = "https://huggingface.co/mihaild/deepstruggle/resolve/main"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "hf_ladder"


@dataclass(frozen=True)
class LadderRung:
    rung_id: str
    label: str
    kind: str                 # "bot" or "hf_ladder"
    hf_path: str | None = None
    ref_elo: float | None = None  # Official E8 leaderboard Elo (if calibrated)
    steps_label: str = ""


LADDER_CATALOG: dict[str, LadderRung] = {
    "heuristic": LadderRung(
        rung_id="heuristic",
        label="HeuristicBot (Rule)",
        kind="bot",
        steps_label="rule",
    ),
    "strategic": LadderRung(
        rung_id="strategic",
        label="StrategicBot (Rule)",
        kind="bot",
        steps_label="rule",
    ),
    "e8_50m": LadderRung(
        rung_id="e8_50m",
        label="DeepStruggle E8-R102 @ 50M",
        kind="hf_ladder",
        hf_path="E8-A8-R102-S44_20261030_200841/snapshot_50003968steps.pt",
        steps_label="50M",
    ),
    "e8_100m": LadderRung(
        rung_id="e8_100m",
        label="DeepStruggle E8-R102 @ 100M",
        kind="hf_ladder",
        hf_path="E8-A8-R102-S44_20261030_200841/snapshot_100007936steps.pt",
        steps_label="100M",
    ),
    "e8_300m": LadderRung(
        rung_id="e8_300m",
        label="DeepStruggle E8-R102 @ 300M",
        kind="hf_ladder",
        hf_path="E8-A8-R102-S44_20261030_200841/snapshot_300023808steps.pt",
        steps_label="300M",
    ),
    "e8_1b": LadderRung(
        rung_id="e8_1b",
        label="DeepStruggle E8-R102 @ 1B",
        kind="hf_ladder",
        hf_path="E8-A8-R102-S44_20261030_200841/snapshot_1000013824steps.pt",
        steps_label="1.0B",
    ),
    "e8_3b": LadderRung(
        rung_id="e8_3b",
        label="DeepStruggle E8-R102 @ 3B",
        kind="hf_ladder",
        hf_path="E8-A8-R102-S44_20261030_200841/snapshot_3000041472steps.pt",
        steps_label="3.0B",
    ),
    "e8_13b_1539": LadderRung(
        rung_id="e8_13b_1539",
        label="DeepStruggle E8-R102 SWA @ 13.6B (1539 Elo)",
        kind="hf_ladder",
        hf_path="E8-A8-R102-S44_20261030_200841/swa_13520-13600M.pt",
        ref_elo=1539.0,
        steps_label="13.6B",
    ),
    "e81_b6_1573": LadderRung(
        rung_id="e81_b6_1573",
        label="DeepStruggle E8.1 B6 Soup @ 11.6B (Allende, 1573 Elo)",
        kind="hf_ladder",
        hf_path="_models/E8.1-A8-R132-S45@11160M+(S45,46,47)@11520..11600M.pt",
        ref_elo=1573.0,
        steps_label="11.6B",
    ),
    "e9_20b_1636": LadderRung(
        rung_id="e9_20b_1636",
        label="DeepStruggle E9-R185 SWA @ 20B (Ames, ~1636 Elo)",
        kind="hf_ladder",
        hf_path="E9-A39-R169-S45@1600M+R170@10420M+R180@12700M+A40-R181@13540M+R185_20261127_005026/swa_19920-20000M.pt",
        ref_elo=1636.0,
        steps_label="20.0B",
    ),
}

DEFAULT_LADDER_ORDER = (
    "e8_50m",
    "e8_100m",
    "e8_300m",
    "e8_1b",
    "e8_13b_1539",
    "e81_b6_1573",
    "e9_20b_1636",
)


def elo_delta_from_win_rate(win_rate: float) -> float:
    """Logistic Elo difference corresponding to `win_rate` (clamped smoothly away from 0/1)."""
    p = min(max(float(win_rate), 1e-4), 1.0 - 1e-4)
    return -400.0 * math.log10((1.0 - p) / p)


def download_hf_checkpoint(hf_path: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """Download a DeepStruggle checkpoint from Hugging Face into `cache_dir` if not already cached."""
    safe_name = hf_path.replace("/", "__")
    dest = cache_dir / safe_name
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    cache_dir.mkdir(parents=True, exist_ok=True)
    # URL-encode special characters like '+' or '@' cleanly via urllib.parse.quote
    from urllib.parse import quote
    encoded = "/".join(quote(part, safe="") for part in hf_path.split("/"))
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{base}/mihaild/deepstruggle/resolve/main/{encoded}"
    headers = {"User-Agent": "alpha-struggle/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(".tmp")
    print(f"[ladder] Downloading {hf_path} -> {dest.name} ...", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


class DeepStruggleLadderOpponent:
    """Pure-PyTorch loader for DeepStruggle `LadderNet` checkpoints (no onnxruntime required)."""

    def __init__(self, checkpoint_path: Path, label: str, device: torch.device):
        ensure_deepstruggle_on_path()
        # PyTorch <=2.5 compatibility shim for DeepStruggle E9 `side_heads` static_routing()
        if hasattr(torch, "compiler") and not hasattr(torch.compiler, "is_exporting"):
            torch.compiler.is_exporting = lambda: False  # type: ignore[attr-defined]
        from ai.models.ladder_net import (  # type: ignore[import-not-found]
            create_ladder_net,
            ladder_config_from_state_dict,
        )
        from bindings.ts_env import (  # type: ignore[import-not-found]
            check_obs_width,
            model_obs_features,
        )

        self.label = label
        self.device = device
        state_dict = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        state_dict.pop("keep_idx", None)
        ladder_cfg = ladder_config_from_state_dict(state_dict)
        if ladder_cfg is None:
            raise ValueError(f"{checkpoint_path} is not a LadderNet checkpoint")
        self.model = create_ladder_net(device, **ladder_cfg)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        self.obs_width = int(check_obs_width(self.model))
        self.obs_features = int(model_obs_features(self.model))
        self.macro_influence = bool(getattr(self.model, "macro_influence", False))
        self.action_view = 2 if self.macro_influence else 0

    @torch.no_grad()
    def act_batch(
        self,
        obs_np: np.ndarray,
        masks_np: np.ndarray,
        greedy: bool = True,
        temperature: float = 0.0,
    ) -> np.ndarray:
        obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[:, : self.obs_width])).float().to(self.device)
        mask_t = torch.from_numpy(np.ascontiguousarray(masks_np)).to(self.device)
        actions_t, _, _, _, _ = self.model.sample_action(
            obs_t,
            mask_t,
            temperature=max(temperature, 1e-6),
            deterministic=greedy,
        )
        return actions_t.cpu().numpy().astype(np.int64)


@torch.no_grad()
def evaluate_vs_ladder_opponent_batched(
    model: AlphaStruggleNet,
    opponent: DeepStruggleLadderOpponent,
    num_seed_pairs: int = 25,
    seed_offset: int = 920_000,
    device: torch.device | str = "cpu",
    batch_envs: int = 64,
    greedy: bool = True,
    temperature: float = 1.0,
    model_obs_features: int = 0,
    max_steps: int = 2500,
    ddp: bool = False,
) -> EvalResult:
    """Fast vectorized paired-seed match: `2 * num_seed_pairs` games (US & USSR on every seed)."""
    ts = load_ts_engine()
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    opponent.model.eval()

    # Build paired game schedule: (seed, model_is_us)
    full_schedule: list[tuple[int, bool]] = []
    for k in range(num_seed_pairs):
        s = seed_offset + k
        full_schedule.append((s, True))
        full_schedule.append((s, False))

    ddp_active = bool(ddp) and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if ddp_active:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        schedule = full_schedule[rank::world_size]
    else:
        schedule = full_schedule

    n_total = len(schedule)
    n_global_total = len(full_schedule)
    if n_total > 0:
        n_envs = min(batch_envs, n_total)
        runner = ts.VectorizedBatchRunner(n_envs, seed_offset)
    else:
        n_envs = 0
        runner = None

    # Active game state per slot
    slot_active = np.zeros(n_envs, dtype=bool)
    slot_model_is_us = np.zeros(n_envs, dtype=bool)
    slot_steps = np.zeros(n_envs, dtype=np.int32)
    tracker = PublicCardBeliefTracker(n_envs) if getattr(model.cfg, "use_card_belief", False) else None
    history_tracker = TurnHistoryTracker(n_envs) if getattr(model.cfg, "use_turn_history", False) else None
    next_job = 0

    def assign_slot(slot: int) -> None:
        nonlocal next_job
        if next_job >= n_total:
            slot_active[slot] = False
            return
        seed, m_is_us = schedule[next_job]
        next_job += 1
        slot_active[slot] = True
        slot_model_is_us[slot] = m_is_us
        slot_steps[slot] = 0
        us_feat = int(model_obs_features) if m_is_us else opponent.obs_features
        ussr_feat = opponent.obs_features if m_is_us else int(model_obs_features)
        us_view = 0 if m_is_us else opponent.action_view
        ussr_view = opponent.action_view if m_is_us else 0
        runner.set_obs_features_env(slot, us_feat, ussr_feat)
        runner.set_action_views_env(slot, us_view, ussr_view)
        runner.reset_game(slot, int(seed))
        if tracker is not None:
            tracker.reset_env(slot)
        if history_tracker is not None:
            history_tracker.reset_env(slot)

    for i in range(n_envs):
        assign_slot(i)

    us_wins = 0.0
    ussr_wins = 0.0
    turns: list[int] = []
    reasons: Counter[str] = Counter()
    finished = 0

    while finished < n_total:
        obs = runner.get_observations()
        masks = runner.get_action_masks()
        players, _turns, _vps, _terms, _utils = runner.get_env_scalars()

        # Which active slots belong to our AlphaStruggle model vs DeepStruggle LadderNet?
        model_seat = np.where(slot_model_is_us, 1, -1)
        is_model_turn = slot_active & (players == model_seat)
        is_opp_turn = slot_active & (players == -model_seat)

        actions_all = np.zeros(n_envs, dtype=np.int64)

        m_idx = np.flatnonzero(is_model_turn)
        if m_idx.size > 0:
            obs_t = torch.from_numpy(np.ascontiguousarray(obs[m_idx, :BASE_OBS_SIZE])).to(dev)
            mask_t = torch.from_numpy(np.ascontiguousarray(masks[m_idx, :BASE_ACTION_SIZE])).to(dev)
            belief_t = None
            if tracker is not None:
                b_np = tracker.update_and_get(obs[m_idx], env_indices=m_idx)
                belief_t = torch.from_numpy(b_np).to(dev)
            history_t = None
            if history_tracker is not None:
                h_np = history_tracker.update_and_get(obs[m_idx], env_indices=m_idx)
                history_t = torch.from_numpy(h_np).to(dev)
            acts_t, _lp, _v = model.act(
                obs_t,
                mask_t,
                greedy=greedy,
                temperature=temperature,
                card_belief=belief_t,
                turn_history=history_t,
            )
            actions_all[m_idx] = acts_t.cpu().numpy()

        o_idx = np.flatnonzero(is_opp_turn)
        if o_idx.size > 0:
            actions_all[o_idx] = opponent.act_batch(obs[o_idx], masks[o_idx], greedy=True)

        # Inactive slots pick any legal action harmlessly
        inactive = np.flatnonzero(~slot_active)
        for i in inactive:
            legal = np.flatnonzero(masks[i])
            actions_all[i] = int(legal[0]) if legal.size > 0 else 0

        runner.step_flat_all(actions_all.tolist(), auto_advance=True)
        slot_steps[slot_active] += 1
        _p2, turns2, _vps2, terms2, utils2 = runner.get_env_scalars()

        for i in range(n_envs):
            if not slot_active[i]:
                continue
            done = bool(terms2[i]) or int(slot_steps[i]) >= max_steps
            if not done:
                continue
            util = float(utils2[i]) if bool(terms2[i]) else 0.0
            m_is_us = bool(slot_model_is_us[i])
            m_ret = util if m_is_us else -util
            score = 1.0 if m_ret > 0.0 else (0.0 if m_ret < 0.0 else 0.5)
            if m_is_us:
                us_wins += score
            else:
                ussr_wins += score
            turns.append(int(turns2[i]))
            reason = str(ts.game_ending_reason(runner.get_state(i))) if bool(terms2[i]) else "timeout"
            reasons[reason] += 1
            finished += 1
            assign_slot(i)

    if was_training:
        model.train()

    if ddp_active:
        vec = torch.tensor(
            [float(us_wins), float(ussr_wins), float(sum(turns)), float(len(turns))],
            dtype=torch.float64,
            device=dev,
        )
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        us_wins = float(vec[0].item())
        ussr_wins = float(vec[1].item())
        mean_end_turn = float(vec[2].item()) / max(float(vec[3].item()), 1.0)
        gathered_reasons: list[dict[str, int] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_reasons, dict(reasons))
        merged_reasons: Counter[str] = Counter()
        for r_dict in gathered_reasons:
            if r_dict:
                merged_reasons.update(r_dict)
        final_reasons = dict(merged_reasons)
    else:
        mean_end_turn = float(np.mean(turns)) if turns else 0.0
        final_reasons = dict(reasons)

    total_wins = us_wins + ussr_wins
    wr = total_wins / max(n_global_total, 1)
    lo, hi = wilson_ci(total_wins, n_global_total)
    return EvalResult(
        opponent=opponent.label,
        games=n_global_total,
        wins=total_wins,
        win_rate=wr,
        ci_low=lo,
        ci_high=hi,
        us_win_rate=us_wins / max(num_seed_pairs, 1),
        ussr_win_rate=ussr_wins / max(num_seed_pairs, 1),
        mean_end_turn=mean_end_turn,
        ending_reasons=final_reasons,
    )


def evaluate_ladder_rung(
    model: AlphaStruggleNet,
    rung_id: str,
    num_seed_pairs: int = 25,
    seed_offset: int = 920_000,
    device: torch.device | str = "cpu",
    batch_envs: int = 64,
    greedy: bool = True,
    model_obs_features: int = 0,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    search_cfg: SearchConfig | None = None,
    ddp: bool = False,
) -> tuple[LadderRung, EvalResult]:
    """Evaluate `model` against a named rung from `LADDER_CATALOG`."""
    if rung_id not in LADDER_CATALOG:
        raise KeyError(f"Unknown ladder rung {rung_id!r}; available: {list(LADDER_CATALOG)}")
    rung = LADDER_CATALOG[rung_id]
    dev = torch.device(device)

    if rung.kind == "bot":
        res = evaluate_against_opponent(
            model,
            opponent=rung.rung_id,
            num_seed_pairs=num_seed_pairs,
            seed_offset=seed_offset,
            device=dev,
            greedy=greedy,
            obs_features=model_obs_features,
            search_cfg=search_cfg,
        )
        return rung, res

    assert rung.hf_path is not None
    ckpt_path = download_hf_checkpoint(rung.hf_path, cache_dir=cache_dir)
    opp = DeepStruggleLadderOpponent(ckpt_path, label=rung.label, device=dev)
    if search_cfg is not None:
        raise NotImplementedError("Batched ladder eval currently uses greedy/policy; IS-MCTS ladder coming next.")
    res = evaluate_vs_ladder_opponent_batched(
        model,
        opponent=opp,
        num_seed_pairs=num_seed_pairs,
        seed_offset=seed_offset,
        device=dev,
        batch_envs=batch_envs,
        greedy=greedy,
        model_obs_features=model_obs_features,
        ddp=ddp,
    )
    return rung, res
