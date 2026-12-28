"""External Strong-Opponent Elo Ladder using published DeepStruggle & frozen AlphaStruggle checkpoints.

Loads `mihaild/deepstruggle` LadderNet checkpoints directly via DeepStruggle's own model
constructors (plus frozen local AlphaStruggle anchors via `AlphaStruggleCheckpointOpponent`)
and runs high-throughput paired-seed evaluations (both US and USSR per seed) using
`ts.VectorizedBatchRunner`, with:
  - Joint Bradley-Terry MLE Elo + paired-seed / binomial bootstrap 95% CIs (Tier 2C)
  - Full IS-MCTS evaluation support with per-branch `PublicCardBeliefTracker` (Tier 2A)
  - Multi-GPU DDP sharded evaluation with exact `all_reduce` parity (BUG-27)
  - Variable `obs_width = get_obs_width(model_obs_features)` for v1-v7 (3824) and v8 (4003)
"""

from __future__ import annotations

import math
import os
import urllib.request
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from .card_tracker import PublicCardBeliefTracker
from .ema import ModelEMA
from .engine_loader import PROJECT_ROOT, ensure_deepstruggle_on_path, load_ts_engine
from .eval import (
    EvalResult,
    evaluate_against_opponent,
    make_card_belief_tracker,
    resolve_model_obs_features,
    wilson_ci,
)
from .features import BASE_ACTION_SIZE, OBS_FEAT_OWN_KNOWN, get_obs_width
from .model import AlphaStruggleNet, ModelConfig
from .search import InformationSetTreeSearch, SearchConfig

HF_BASE_URL = "https://huggingface.co/mihaild/deepstruggle/resolve/main"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "hf_ladder"
_ELO_LOG_SCALE = math.log(10.0) / 400.0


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


def _solve_bt_mle_1d(ref_elos: np.ndarray, wins: np.ndarray, games: np.ndarray) -> tuple[float, float]:
    """Solve exact 1-parameter Bradley-Terry MLE via Newton-Raphson; returns `(elo, fisher_se)`.

    Applies tiny boundary regularization ONLY in the completely degenerate all-win (`sum(w) >= sum(n)`)
    or all-loss (`sum(w) <= 0`) case so 100% wins on one individual rung (e.g. Harding) NEVER
    blow up or distort the exact joint MLE when another rung has <100% win rate.
    """
    r_arr = np.asarray(ref_elos, dtype=np.float64)
    w_arr = np.asarray(wins, dtype=np.float64)
    n_arr = np.asarray(games, dtype=np.float64)

    tot_w = float(w_arr.sum())
    tot_n = float(n_arr.sum())
    if tot_n <= 0.0:
        return 0.0, float("inf")

    # Add a single half-game Jeffreys anchor ONLY when every game across all rungs was won or lost
    if tot_w >= tot_n - 1e-9:
        r_arr = np.append(r_arr, float(r_arr.max()))
        w_arr = np.append(w_arr, 0.5)
        n_arr = np.append(n_arr, 1.0)
    elif tot_w <= 1e-9:
        r_arr = np.append(r_arr, float(r_arr.min()))
        w_arr = np.append(w_arr, 0.5)
        n_arr = np.append(n_arr, 1.0)

    r_est = float(np.sum(r_arr * n_arr) / max(float(n_arr.sum()), 1e-9))
    c = _ELO_LOG_SCALE

    for _ in range(80):
        z = np.clip(c * (r_est - r_arr), -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = c * float(np.sum(w_arr - n_arr * p))
        info = (c * c) * float(np.sum(n_arr * p * (1.0 - p)))
        if info <= 1e-18:
            break
        step = max(-250.0, min(250.0, grad / info))
        r_est += step
        if abs(step) < 1e-9:
            break

    z = np.clip(c * (r_est - r_arr), -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-z))
    info = (c * c) * float(np.sum(n_arr * p * (1.0 - p)))
    fisher_se = (1.0 / math.sqrt(info)) if info > 1e-18 else float("inf")
    return float(r_est), float(fisher_se)


def fit_bradley_terry_elo(
    results: list[tuple[float | str, float, int]],
    anchor_elos: dict[str, float] | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
    pair_outcomes: list[tuple[float | str, list[float]]] | None = None,
) -> dict[str, float]:
    """Fit joint 1-parameter Bradley-Terry MLE Elo with 95% bootstrap CI (Tier 2C).

    Args:
        results: List of `(ref_elo, wins, games)` (or `(rung_id, wins, games)` resolved via `anchor_elos`).
        anchor_elos: Optional mapping `{rung_id: ref_elo}` overriding/resolving string keys.
        n_bootstrap: Number of bootstrap replicates for 95% CI (`bt_ci_low`, `bt_ci_high`).
        seed: RNG seed for deterministic bootstrap CIs.
        pair_outcomes: Optional list of `(ref_elo, [pair_score_0, ...])` where each `pair_score_k`
            is the combined US+USSR score in `[0, 2]` on paired seed `k` (enables exact paired-seed
            bootstrap when provided; otherwise uses binomial bootstrap over `(wins, games)`).

    Returns:
        Dict with keys `bt_elo`, `bt_ci_low`, `bt_ci_high`, `bt_se`, `fisher_se`,
        `legacy_mean_elo`, `total_wins`, `total_games`.
    """
    if not results:
        raise ValueError("fit_bradley_terry_elo requires at least one (ref_elo, wins, games) entry")

    def _resolve_ref(key: float | str) -> float:
        if isinstance(key, str):
            if anchor_elos is not None and key in anchor_elos:
                return float(anchor_elos[key])
            if key in LADDER_CATALOG and LADDER_CATALOG[key].ref_elo is not None:
                return float(LADDER_CATALOG[key].ref_elo)
            raise KeyError(f"Unknown anchor_elo key {key!r}")
        return float(key)

    parsed_r: list[float] = []
    parsed_w: list[float] = []
    parsed_n: list[int] = []
    for ref_k, w, n in results:
        n_int = int(n)
        if n_int <= 0:
            continue
        r_val = _resolve_ref(ref_k)
        w_val = float(min(max(float(w), 0.0), float(n_int)))
        parsed_r.append(r_val)
        parsed_w.append(w_val)
        parsed_n.append(n_int)

    if not parsed_r:
        raise ValueError("fit_bradley_terry_elo found zero games across all entries")

    r_arr = np.asarray(parsed_r, dtype=np.float64)
    w_arr = np.asarray(parsed_w, dtype=np.float64)
    n_arr = np.asarray(parsed_n, dtype=np.float64)

    bt_elo, fisher_se = _solve_bt_mle_1d(r_arr, w_arr, n_arr)
    legacy_mean_elo = float(
        np.mean([r + elo_delta_from_win_rate(w / max(n, 1)) for r, w, n in zip(parsed_r, parsed_w, parsed_n)])
    )

    if n_bootstrap > 0:
        rng = np.random.default_rng(int(seed))
        boot_elos = np.empty(n_bootstrap, dtype=np.float64)
        if pair_outcomes:
            po_refs = np.asarray([_resolve_ref(rk) for rk, scs in pair_outcomes if len(scs) > 0], dtype=np.float64)
            po_arrays = [np.asarray(scs, dtype=np.float64) for _rk, scs in pair_outcomes if len(scs) > 0]
            po_games = np.asarray([2.0 * len(a) for a in po_arrays], dtype=np.float64)
            for b in range(n_bootstrap):
                bw = np.empty(len(po_arrays), dtype=np.float64)
                for idx_r, arr in enumerate(po_arrays):
                    picks = rng.integers(0, arr.shape[0], size=arr.shape[0])
                    bw[idx_r] = float(arr[picks].sum())
                boot_elos[b], _ = _solve_bt_mle_1d(po_refs, bw, po_games)
        else:
            probs = np.clip(w_arr / np.maximum(n_arr, 1.0), 0.0, 1.0)
            n_ints = np.asarray(parsed_n, dtype=np.int64)
            for b in range(n_bootstrap):
                bw = rng.binomial(n_ints, probs).astype(np.float64)
                boot_elos[b], _ = _solve_bt_mle_1d(r_arr, bw, n_arr)

        ci_low = float(np.percentile(boot_elos, 2.5))
        ci_high = float(np.percentile(boot_elos, 97.5))
        bt_se = float(np.std(boot_elos, ddof=1)) if n_bootstrap > 1 else fisher_se
    else:
        bt_se = fisher_se
        ci_low = bt_elo - 1.959963984540054 * fisher_se
        ci_high = bt_elo + 1.959963984540054 * fisher_se

    return {
        "bt_elo": float(bt_elo),
        "bt_ci_low": float(ci_low),
        "bt_ci_high": float(ci_high),
        "bt_se": float(bt_se),
        "fisher_se": float(fisher_se),
        "legacy_mean_elo": float(legacy_mean_elo),
        "total_wins": float(w_arr.sum()),
        "total_games": int(sum(parsed_n)),
    }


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
    tmp = dest.with_name(f"{dest.name}.pid{os.getpid()}.tmp")
    print(f"[ladder] Downloading {hf_path} -> {dest.name} ...", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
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

    def init_envs(self, n_envs: int) -> None:
        return None

    def reset_env(self, env_idx: int) -> None:
        return None

    @torch.no_grad()
    def act_batch(
        self,
        obs_np: np.ndarray,
        masks_np: np.ndarray,
        greedy: bool = True,
        temperature: float = 0.0,
        env_indices: np.ndarray | None = None,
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


class AlphaStruggleCheckpointOpponent:
    """Wrapper allowing frozen local AlphaStruggle checkpoints (v6, v7, etc.) as ladder anchors (Tier 2C)."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        label: str | None = None,
        device: torch.device | str = "cpu",
        use_ema: bool = True,
        obs_features: int | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        payload = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        cfg = ModelConfig(**payload["model_cfg"])
        self.model = AlphaStruggleNet(cfg).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        if use_ema and "ema" in payload:
            ema = ModelEMA(self.model)
            ema.load_state_dict(payload["ema"])
            ema.copy_to(self.model)
        self.model.eval()

        self.label = label or self.checkpoint_path.stem
        self.obs_features = resolve_model_obs_features(
            self.model, explicit_obs_features=obs_features, payload=payload
        )
        self.obs_width = get_obs_width(self.obs_features)
        self.macro_influence = False
        self.action_view = 0
        self.use_card_belief = bool(getattr(self.model.cfg, "use_card_belief", False))
        self.tracker_version = 2 if int(getattr(self.model.cfg, "feature_version", 1)) >= 2 else 1
        self.own_known = bool(self.obs_features & OBS_FEAT_OWN_KNOWN)
        self._tracker: PublicCardBeliefTracker | None = None

    def init_envs(self, n_envs: int) -> None:
        if self.use_card_belief:
            self._tracker = PublicCardBeliefTracker(
                n_envs, tracker_version=self.tracker_version, own_known=self.own_known
            )
        else:
            self._tracker = None

    def reset_env(self, env_idx: int) -> None:
        if self._tracker is not None:
            self._tracker.reset_env(env_idx)

    def _input_dtype(self) -> torch.dtype:
        try:
            dt = next(self.model.parameters()).dtype
            if dt in (torch.float16, torch.bfloat16):
                return dt
        except StopIteration:
            pass
        return torch.float32

    @torch.no_grad()
    def act_batch(
        self,
        obs_np: np.ndarray,
        masks_np: np.ndarray,
        greedy: bool = True,
        temperature: float = 1.0,
        env_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        obs_slice = np.ascontiguousarray(obs_np[:, : self.obs_width], dtype=np.float32)
        mask_slice = np.ascontiguousarray(masks_np[:, :BASE_ACTION_SIZE], dtype=np.uint8)
        in_dtype = self._input_dtype()
        obs_t = torch.from_numpy(obs_slice).to(device=self.device, dtype=in_dtype)
        mask_t = torch.from_numpy(mask_slice).to(device=self.device)
        belief_t = None
        if self.use_card_belief:
            if self._tracker is None:
                n_req = int(env_indices.max()) + 1 if env_indices is not None and len(env_indices) > 0 else obs_slice.shape[0]
                self.init_envs(max(n_req, obs_slice.shape[0]))
            assert self._tracker is not None
            b_np = self._tracker.update_and_get(obs_slice, env_indices=env_indices)
            belief_t = torch.from_numpy(b_np).to(device=self.device, dtype=in_dtype)
        acts_t, _lp, _v = self.model.act(
            obs_t,
            mask_t,
            greedy=greedy,
            temperature=max(temperature, 1e-6),
            card_belief=belief_t,
        )
        return acts_t.cpu().numpy().astype(np.int64)


LadderOpponent = DeepStruggleLadderOpponent | AlphaStruggleCheckpointOpponent


def _model_input_dtype(model: AlphaStruggleNet) -> torch.dtype:
    try:
        dt = next(model.parameters()).dtype
        if dt in (torch.float16, torch.bfloat16):
            return dt
    except StopIteration:
        pass
    return torch.float32


def _reduce_ddp_eval(
    us_wins: float,
    ussr_wins: float,
    turns: list[int],
    reasons: Counter[str],
    seed_results: list[tuple[int, bool, float]],
    num_seed_pairs: int,
    seed_offset: int,
    device: torch.device,
    ddp: bool = False,
) -> tuple[float, float, float, dict[str, int], list[float]]:
    """Aggregate exact sharded evaluation statistics across all DDP ranks (BUG-27)."""
    ddp_active = bool(ddp) and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if not ddp_active:
        by_seed: dict[int, float] = {}
        for s, _is_us, sc in seed_results:
            by_seed[s] = by_seed.get(s, 0.0) + sc
        pair_scores = [by_seed.get(seed_offset + k, 0.0) for k in range(num_seed_pairs)]
        mean_turn = float(np.mean(turns)) if turns else 0.0
        return us_wins, ussr_wins, mean_turn, dict(reasons), pair_scores

    # Reduce numeric totals via all_reduce(SUM)
    vec = torch.tensor(
        [float(us_wins), float(ussr_wins), float(sum(turns)), float(len(turns))],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    g_us = float(vec[0].item())
    g_ussr = float(vec[1].item())
    g_turn_sum = float(vec[2].item())
    g_turn_cnt = float(vec[3].item())
    mean_turn = g_turn_sum / max(g_turn_cnt, 1.0)

    # Gather ending reasons & per-seed scores cleanly across ranks
    world_size = dist.get_world_size()
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, (dict(reasons), seed_results))
    merged_reasons: Counter[str] = Counter()
    by_seed_g: dict[int, float] = {}
    for r_dict, s_list in gathered:
        merged_reasons.update(r_dict)
        for s, _is_us, sc in s_list:
            by_seed_g[s] = by_seed_g.get(s, 0.0) + sc
    pair_scores = [by_seed_g.get(seed_offset + k, 0.0) for k in range(num_seed_pairs)]
    return g_us, g_ussr, mean_turn, dict(merged_reasons), pair_scores


@torch.no_grad()
def evaluate_vs_ladder_opponent_batched(
    model: AlphaStruggleNet,
    opponent: LadderOpponent,
    num_seed_pairs: int = 25,
    seed_offset: int = 920_000,
    device: torch.device | str = "cpu",
    batch_envs: int = 64,
    greedy: bool = True,
    temperature: float = 1.0,
    model_obs_features: int | None = None,
    max_steps: int = 2500,
    ddp: bool = False,
) -> EvalResult:
    """Fast vectorized paired-seed match: `2 * num_seed_pairs` games (US & USSR on every seed).

    When `ddp=True` inside an initialized `torch.distributed` group, shards the schedule across
    all ranks and all-reduces exact `(us_wins, ussr_wins, turns, reasons)` with zero idle GPUs.
    """
    ts = load_ts_engine()
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    opponent.model.eval()

    resolved_obs_features = resolve_model_obs_features(model, explicit_obs_features=model_obs_features)
    model_obs_width = get_obs_width(resolved_obs_features)
    in_dtype = _model_input_dtype(model)

    # Build full paired game schedule: (seed, model_is_us)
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

    n_local = len(schedule)
    us_wins = 0.0
    ussr_wins = 0.0
    turns: list[int] = []
    reasons: Counter[str] = Counter()
    seed_results: list[tuple[int, bool, float]] = []

    if n_local > 0:
        n_envs = min(batch_envs, n_local)
        runner = ts.VectorizedBatchRunner(n_envs, seed_offset)

        slot_active = np.zeros(n_envs, dtype=bool)
        slot_model_is_us = np.zeros(n_envs, dtype=bool)
        slot_seed = np.zeros(n_envs, dtype=np.int64)
        slot_steps = np.zeros(n_envs, dtype=np.int32)
        tracker = make_card_belief_tracker(model, n_envs, obs_features=resolved_obs_features)
        if hasattr(opponent, "init_envs"):
            opponent.init_envs(n_envs)
        next_job = 0

        def assign_slot(slot: int) -> None:
            nonlocal next_job
            if next_job >= n_local:
                slot_active[slot] = False
                return
            seed, m_is_us = schedule[next_job]
            next_job += 1
            slot_active[slot] = True
            slot_model_is_us[slot] = m_is_us
            slot_seed[slot] = int(seed)
            slot_steps[slot] = 0
            us_feat = resolved_obs_features if m_is_us else opponent.obs_features
            ussr_feat = opponent.obs_features if m_is_us else resolved_obs_features
            us_view = 0 if m_is_us else opponent.action_view
            ussr_view = opponent.action_view if m_is_us else 0
            runner.set_obs_features_env(slot, us_feat, ussr_feat)
            runner.set_action_views_env(slot, us_view, ussr_view)
            runner.reset_game(slot, int(seed))
            if tracker is not None:
                tracker.reset_env(slot)
            if hasattr(opponent, "reset_env"):
                opponent.reset_env(slot)

        for i in range(n_envs):
            assign_slot(i)

        finished = 0
        while finished < n_local:
            obs = runner.get_observations()
            masks = runner.get_action_masks()
            players, _turns, _vps, _terms, _utils = runner.get_env_scalars()

            model_seat = np.where(slot_model_is_us, 1, -1)
            is_model_turn = slot_active & (players == model_seat)
            is_opp_turn = slot_active & (players == -model_seat)

            actions_all = np.zeros(n_envs, dtype=np.int64)

            m_idx = np.flatnonzero(is_model_turn)
            if m_idx.size > 0:
                obs_slice = np.ascontiguousarray(obs[m_idx, :model_obs_width], dtype=np.float32)
                obs_t = torch.from_numpy(obs_slice).to(device=dev, dtype=in_dtype)
                mask_t = torch.from_numpy(np.ascontiguousarray(masks[m_idx, :BASE_ACTION_SIZE])).to(device=dev)
                belief_t = None
                if tracker is not None:
                    b_np = tracker.update_and_get(obs_slice, env_indices=m_idx)
                    belief_t = torch.from_numpy(b_np).to(device=dev, dtype=in_dtype)
                acts_t, _lp, _v = model.act(
                    obs_t, mask_t, greedy=greedy, temperature=temperature, card_belief=belief_t
                )
                actions_all[m_idx] = acts_t.cpu().numpy()

            o_idx = np.flatnonzero(is_opp_turn)
            if o_idx.size > 0:
                actions_all[o_idx] = opponent.act_batch(
                    obs[o_idx], masks[o_idx], greedy=True, env_indices=o_idx
                )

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
                seed_results.append((int(slot_seed[i]), m_is_us, score))
                reason = str(ts.game_ending_reason(runner.get_state(i))) if bool(terms2[i]) else "timeout"
                reasons[reason] += 1
                finished += 1
                assign_slot(i)

    if was_training:
        model.train()

    us_wins, ussr_wins, mean_turn, merged_reasons, pair_scores = _reduce_ddp_eval(
        us_wins, ussr_wins, turns, reasons, seed_results, num_seed_pairs, seed_offset, dev, ddp=ddp_active
    )

    n_total = 2 * num_seed_pairs
    total_wins = us_wins + ussr_wins
    wr = total_wins / max(n_total, 1)
    lo, hi = wilson_ci(total_wins, n_total)
    return EvalResult(
        opponent=opponent.label,
        games=n_total,
        wins=total_wins,
        win_rate=wr,
        ci_low=lo,
        ci_high=hi,
        us_win_rate=us_wins / max(num_seed_pairs, 1),
        ussr_win_rate=ussr_wins / max(num_seed_pairs, 1),
        mean_end_turn=mean_turn,
        ending_reasons=merged_reasons,
        pair_scores=pair_scores,
    )


def evaluate_vs_ladder_opponent_ddp(
    model: AlphaStruggleNet,
    opponent: LadderOpponent,
    num_seed_pairs: int = 25,
    seed_offset: int = 920_000,
    device: torch.device | str = "cpu",
    batch_envs: int = 64,
    greedy: bool = True,
    temperature: float = 1.0,
    model_obs_features: int | None = None,
    max_steps: int = 2500,
) -> EvalResult:
    """DDP-sharded paired-seed evaluation against a ladder opponent (all ranks participate, BUG-27)."""
    return evaluate_vs_ladder_opponent_batched(
        model=model,
        opponent=opponent,
        num_seed_pairs=num_seed_pairs,
        seed_offset=seed_offset,
        device=device,
        batch_envs=batch_envs,
        greedy=greedy,
        temperature=temperature,
        model_obs_features=model_obs_features,
        max_steps=max_steps,
        ddp=True,
    )


def evaluate_vs_ladder_opponent_search(
    model: AlphaStruggleNet,
    opponent: LadderOpponent,
    search_cfg: SearchConfig,
    num_seed_pairs: int = 25,
    seed_offset: int = 920_000,
    device: torch.device | str = "cpu",
    model_obs_features: int | None = None,
    max_steps: int = 2500,
    ddp: bool = False,
) -> EvalResult:
    """Evaluate `model` with IS-MCTS + `PublicCardBeliefTracker` against any ladder opponent (Tier 2A)."""
    ts = load_ts_engine()
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    opponent.model.eval()

    resolved_obs_features = resolve_model_obs_features(model, explicit_obs_features=model_obs_features)
    model_obs_width = get_obs_width(resolved_obs_features)
    eff_search_cfg = search_cfg
    if eff_search_cfg.obs_features == 0 and resolved_obs_features != 0:
        eff_search_cfg = replace(eff_search_cfg, obs_features=resolved_obs_features)

    ddp_active = bool(ddp) and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if ddp_active else 0
    world_size = dist.get_world_size() if ddp_active else 1

    # Give each rank a deterministic distinct search RNG offset if sharded
    if ddp_active and rank > 0:
        eff_search_cfg = replace(eff_search_cfg, seed=eff_search_cfg.seed + rank * 1009)

    searcher = InformationSetTreeSearch(model, cfg=eff_search_cfg, device=dev)
    opp_macro_infl = bool(getattr(opponent, "macro_influence", False))

    full_schedule: list[tuple[int, bool]] = []
    for k in range(num_seed_pairs):
        s = seed_offset + k
        full_schedule.append((s, True))
        full_schedule.append((s, False))
    schedule = full_schedule[rank::world_size] if ddp_active else full_schedule

    us_wins = 0.0
    ussr_wins = 0.0
    turns: list[int] = []
    reasons: Counter[str] = Counter()
    seed_results: list[tuple[int, bool, float]] = []

    for seed, model_is_us in schedule:
        state = ts.GameState()
        ts.Engine.init_game(state, int(seed))
        us_feat = resolved_obs_features if model_is_us else int(opponent.obs_features)
        ussr_feat = int(opponent.obs_features) if model_is_us else resolved_obs_features
        if hasattr(state, "seat_obs_features"):
            state.seat_obs_features(ts.Player.US, us_feat)
            state.seat_obs_features(ts.Player.USSR, ussr_feat)
        while not ts.Engine.is_terminal(state) and state.ctx().decision_player == ts.Player.NONE:
            if not ts.Engine.auto_advance_step(state):
                break

        model_player = ts.Player.US if model_is_us else ts.Player.USSR
        model_tracker = make_card_belief_tracker(model, 1, obs_features=resolved_obs_features)
        if hasattr(opponent, "init_envs"):
            opponent.init_envs(1)

        steps = 0
        while not ts.Engine.is_terminal(state) and steps < max_steps:
            dec_player = state.ctx().decision_player
            if dec_player == ts.Player.NONE:
                if not ts.Engine.auto_advance_step(state):
                    break
                continue
            if dec_player == model_player:
                if model_tracker is not None:
                    obs_np = np.asarray(
                        ts.extract_observation_features(state, dec_player, resolved_obs_features),
                        dtype=np.float32,
                    )[:model_obs_width]
                    b_np = model_tracker.update_and_get(obs_np[None, :])
                    flat_act = searcher.select_action(
                        state,
                        belief_snap=model_tracker.clone_env(0),
                        root_belief=b_np[0],
                    )
                else:
                    flat_act = searcher.select_action(state)
                ts.Engine.step_flat(state, flat_act, auto_advance=True)
            else:
                opp_obs = np.asarray(
                    ts.extract_observation_features(state, dec_player, int(opponent.obs_features)),
                    dtype=np.float32,
                )[: opponent.obs_width]
                opp_mask = np.asarray(
                    ts.Engine.get_flat_action_mask(state, False, opp_macro_infl),
                    dtype=np.uint8,
                )
                opp_act = int(
                    opponent.act_batch(
                        opp_obs[None, :],
                        opp_mask[None, :],
                        greedy=True,
                        env_indices=np.array([0], dtype=np.int64),
                    )[0]
                )
                ts.Engine.step_flat(
                    state,
                    opp_act,
                    auto_advance=True,
                    merged_influence=False,
                    macro_influence=opp_macro_infl,
                )
            steps += 1

        util = float(ts.Engine.get_terminal_utility(state)) if ts.Engine.is_terminal(state) else 0.0
        m_ret = util if model_is_us else -util
        score = 1.0 if m_ret > 0.0 else (0.0 if m_ret < 0.0 else 0.5)
        if model_is_us:
            us_wins += score
        else:
            ussr_wins += score
        turns.append(int(state.turn))
        seed_results.append((int(seed), model_is_us, score))
        reason = str(ts.game_ending_reason(state)) if ts.Engine.is_terminal(state) else "timeout"
        reasons[reason] += 1

    if was_training:
        model.train()

    us_wins, ussr_wins, mean_turn, merged_reasons, pair_scores = _reduce_ddp_eval(
        us_wins, ussr_wins, turns, reasons, seed_results, num_seed_pairs, seed_offset, dev, ddp=ddp_active
    )

    n_total = 2 * num_seed_pairs
    total_wins = us_wins + ussr_wins
    wr = total_wins / max(n_total, 1)
    lo, hi = wilson_ci(total_wins, n_total)
    return EvalResult(
        opponent=f"{opponent.label} [IS-MCTS {eff_search_cfg.num_simulations}sim]",
        games=n_total,
        wins=total_wins,
        win_rate=wr,
        ci_low=lo,
        ci_high=hi,
        us_win_rate=us_wins / max(num_seed_pairs, 1),
        ussr_win_rate=ussr_wins / max(num_seed_pairs, 1),
        mean_end_turn=mean_turn,
        ending_reasons=merged_reasons,
        pair_scores=pair_scores,
        search_stats={
            "total_queries": searcher.total_queries,
            "searched_queries": searcher.searched_queries,
            "changed_greedy": searcher.changed_greedy,
            "nn_evals": searcher.nn_evals,
            "nn_batches": searcher.nn_batches,
            "internal_skips": searcher.internal_skips,
        },
    )


def evaluate_ladder_rung(
    model: AlphaStruggleNet,
    rung_id: str,
    num_seed_pairs: int = 25,
    seed_offset: int = 920_000,
    device: torch.device | str = "cpu",
    batch_envs: int = 64,
    greedy: bool = True,
    model_obs_features: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    search_cfg: SearchConfig | None = None,
    ddp: bool = False,
) -> tuple[LadderRung, EvalResult]:
    """Evaluate `model` against a named rung from `LADDER_CATALOG` (supports IS-MCTS & DDP sharding)."""
    if rung_id not in LADDER_CATALOG:
        raise KeyError(f"Unknown ladder rung {rung_id!r}; available: {list(LADDER_CATALOG)}")
    rung = LADDER_CATALOG[rung_id]
    dev = torch.device(device)
    resolved_obs = resolve_model_obs_features(model, explicit_obs_features=model_obs_features)

    if rung.kind == "bot":
        res = evaluate_against_opponent(
            model,
            opponent=rung.rung_id,
            num_seed_pairs=num_seed_pairs,
            seed_offset=seed_offset,
            device=dev,
            greedy=greedy,
            obs_features=resolved_obs,
            search_cfg=search_cfg,
        )
        return rung, res

    assert rung.hf_path is not None
    ddp_active = bool(ddp) and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if ddp_active:
        if dist.get_rank() == 0:
            ckpt_path = download_hf_checkpoint(rung.hf_path, cache_dir=cache_dir)
        dist.barrier()
        if dist.get_rank() != 0:
            ckpt_path = download_hf_checkpoint(rung.hf_path, cache_dir=cache_dir)
    else:
        ckpt_path = download_hf_checkpoint(rung.hf_path, cache_dir=cache_dir)

    opp = DeepStruggleLadderOpponent(ckpt_path, label=rung.label, device=dev)
    if search_cfg is not None:
        res = evaluate_vs_ladder_opponent_search(
            model,
            opponent=opp,
            search_cfg=search_cfg,
            num_seed_pairs=num_seed_pairs,
            seed_offset=seed_offset,
            device=dev,
            model_obs_features=resolved_obs,
            ddp=ddp,
        )
        return rung, res

    res = evaluate_vs_ladder_opponent_batched(
        model,
        opponent=opp,
        num_seed_pairs=num_seed_pairs,
        seed_offset=seed_offset,
        device=dev,
        batch_envs=batch_envs,
        greedy=greedy,
        model_obs_features=resolved_obs,
        ddp=ddp,
    )
    return rung, res
