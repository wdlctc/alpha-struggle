#!/usr/bin/env python3
"""Live CE-Maxing (Elo per H100 GPU-Hour & per Decision) Ablation Monitor for AlphaStruggle v8."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_struggle.ladder import LADDER_CATALOG, elo_delta_from_win_rate, fit_bradley_terry_elo

BOSS_RUNGS = ("e8_13b_1539", "e81_b6_1573", "e9_20b_1636")


def summarize_run(run_dir: Path, gpus: int, eval_seed_pairs: int = 50) -> dict[str, Any]:
    mpath = run_dir / "metrics.jsonl"
    lpath = run_dir / "train.log"
    if not mpath.exists():
        return {"name": run_dir.name, "status": "no_metrics"}

    rows: list[dict[str, Any]] = []
    with mpath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rows:
        return {"name": run_dir.name, "status": "empty"}

    last = rows[-1]
    u = int(last.get("update", len(rows)))
    dec = float(last.get("total_decisions", 0.0))
    step_secs = [
        float(r.get("rollout_sec", 0.0)) + float(r.get("update_sec", 0.0))
        for r in rows
    ]
    total_wall_h = sum(step_secs) / 3600.0
    gpu_hours = total_wall_h * gpus

    recent = rows[-min(100, len(rows)) :]
    med_dps = statistics.median(float(r.get("decisions_per_sec", 0.0)) for r in recent)
    med_roll = statistics.median(float(r.get("rollout_sec", 0.0)) for r in recent)
    med_upd = statistics.median(float(r.get("update_sec", 0.0)) for r in recent)

    # Check NaNs (excluding legitimate zero-game PFSP WR) & Dynamo warnings
    bad_nans = 0
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                if k in ("roll/pfsp_win_rate", "roll/pfsp_us_win_rate", "roll/pfsp_ussr_win_rate"):
                    continue
                bad_nans += 1
    dynamo_hits = 0
    if lpath.exists():
        txt = lpath.read_text(encoding="utf-8", errors="ignore")
        dynamo_hits = txt.count("cache_size_limit")

    eval_rows = [r for r in rows if any(f"eval/{opp}_wr" in r for opp in BOSS_RUNGS)]
    eval_history = []
    for er in eval_rows:
        u_e = int(er.get("update", 0))
        dec_e = float(er.get("total_decisions", 0.0))
        # GPU-hours up to u_e
        gh_e = sum(step_secs[:u_e]) / 3600.0 * gpus
        bt_items = []
        us_wrs, su_wrs = [], []
        n_g = 2 * eval_seed_pairs
        for opp in BOSS_RUNGS:
            k_wr = f"eval/{opp}_wr"
            if k_wr in er:
                ref_elo = float(LADDER_CATALOG[opp].ref_elo or 1500.0)
                wr = float(er[k_wr])
                bt_items.append((ref_elo, wr * n_g, n_g))
                if f"eval/{opp}_us_wr" in er:
                    us_wrs.append(float(er[f"eval/{opp}_us_wr"]))
                if f"eval/{opp}_ussr_wr" in er:
                    su_wrs.append(float(er[f"eval/{opp}_ussr_wr"]))
        bt = fit_bradley_terry_elo(bt_items, n_bootstrap=0) if bt_items else {"bt_elo": float("nan"), "legacy_mean_elo": float("nan")}
        eval_history.append({
            "u": u_e,
            "dec_M": round(dec_e / 1e6, 1),
            "gpu_h": round(gh_e, 2),
            "bt_elo": round(float(er.get("eval/bt_elo", bt["bt_elo"])), 1),
            "e8_300m": round(float(er.get("eval/e8_300m_wr", float("nan"))) * 100.0, 1),
            "e8_1b": round(float(er.get("eval/e8_1b_wr", float("nan"))) * 100.0, 1),
            "harding": round(float(er.get("eval/e8_13b_1539_wr", float("nan"))) * 100.0, 1),
            "allende": round(float(er.get("eval/e81_b6_1573_wr", float("nan"))) * 100.0, 1),
            "ames": round(float(er.get("eval/e9_20b_1636_wr", float("nan"))) * 100.0, 1),
            "boss_us": round(statistics.mean(us_wrs) * 100.0, 1) if us_wrs else float("nan"),
            "boss_su": round(statistics.mean(su_wrs) * 100.0, 1) if su_wrs else float("nan"),
        })

    return {
        "name": run_dir.name,
        "status": "ok",
        "update": u,
        "dec_M": round(dec / 1e6, 1),
        "gpu_h": round(gpu_hours, 2),
        "med_dps": round(med_dps, 0),
        "dps_per_gpu": round(med_dps / gpus, 0),
        "roll_s": round(med_roll, 2),
        "upd_s": round(med_upd, 2),
        "vf": round(float(last.get("vf_loss", 0.0)), 4),
        "hl": round(float(last.get("hl_loss", 0.0)), 3),
        "aux": round(float(last.get("aux_loss", 0.0)), 3),
        "ent": round(float(last.get("entropy", 0.0)), 3),
        "kl": round(float(last.get("approx_kl", 0.0)), 4),
        "ev": round(float(last.get("explained_var", 0.0)), 3),
        "bad_nans": bad_nans,
        "dynamo_hits": dynamo_hits,
        "latest_eval": eval_history[-1] if eval_history else None,
        "eval_history": eval_history,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--eval-pairs", type=int, default=50)
    args = p.parse_args()

    summaries = [summarize_run(Path(d), gpus=args.gpus, eval_seed_pairs=args.eval_pairs) for d in args.run_dirs]
    print(f"{'Run':24s} | {'Upd':>5s} | {'Dec(M)':>6s} | {'GPU-h':>5s} | {'dec/s':>6s} | {'/GPU':>5s} | {'r/u(s)':>9s} | {'hl':>5s} {'aux':>5s} {'ev':>5s} | {'Dyn':>3s} {'NaN':>3s} | {'BT-Elo':>6s} | {'300M/1B/H/A/Ames':>24s} | {'US/SU':>11s}")
    print("-" * 148)
    for s in summaries:
        if s["status"] != "ok":
            print(f"{s['name']:24s} | {s['status']}")
            continue
        ev = s["latest_eval"]
        if ev:
            e_str = f"{ev['bt_elo']:6.1f} | {ev['e8_300m']:4.0f}/{ev['e8_1b']:3.0f}/{ev['harding']:3.0f}/{ev['allende']:3.0f}/{ev['ames']:4.0f}% | {ev['boss_us']:4.1f}/{ev['boss_su']:4.1f}%"
        else:
            e_str = f"{'---':>6s} | {'(no eval yet)':>24s} | {'---':>11s}"
        print(
            f"{s['name']:24s} | {s['update']:5d} | {s['dec_M']:6.1f} | {s['gpu_h']:5.2f} | "
            f"{s['med_dps']:6.0f} | {s['dps_per_gpu']:5.0f} | {s['roll_s']:4.2f}/{s['upd_s']:4.2f} | "
            f"{s['hl']:5.3f} {s['aux']:5.3f} {s['ev']:+5.2f} | {s['dynamo_hits']:3d} {s['bad_nans']:3d} | {e_str}"
        )


if __name__ == "__main__":
    main()
