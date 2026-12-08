# AlphaStruggle

An **AlphaDefect-style** (`arXiv:2611.31076v2`) Reinforcement Learning system for **Twilight Struggle (Deluxe Edition, 110 cards)**, built on top of `mihaild/DeepStruggle`'s zero-allocation C++20 simulation engine.

---

## Milestones & Experimental Results (2026-12-07)

All evaluations below use **paired seeds** (playing both US and USSR on every seed, `n=50` games per rung unless noted), strictly public observations (`opp_true_hand=None`, no-SL), and **EMA weights** with greedy play (`argmax`) unless marked `[IS-MCTS]`.

### 1. External Strong-Opponent Elo Ladder (`mihaild/deepstruggle` HF Checkpoints)

Trained **100% from pure self-play (zero human data, zero external teacher/sparring)** on 8× NVIDIA H100 80GB (`~12,700 decisions/s`, 7.68M-parameter 6-layer Entity Transformer):

| External Opponent (`mihaild/deepstruggle`) | `v1 u=400`<br>(26.5M, baseline PPO) | `v2 u=400`<br>(59.7M cum., Phase 2) | `v2 u=2000`<br>(165.9M cum.) | `v2 u=2200`<br>(179.1M cum.) | Key Trend |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `HeuristicBot` (Rule) | **100.0%** (50/50) | — | — | — | Saturated by `u=100` (98%) |
| `StrategicBot` (Rule) | **98.0%** (49/50) | — | — | — | Saturated by `u=100` (100%) |
| **`E8-R102 @ 50M`** | 22.0% (US 36 / USSR 8) | 62.0% | **92.0%** (US 92 / USSR 92) | 86.0% (US 80 / USSR 92) | Crushed (22% → **92%**) |
| **`E8-R102 @ 100M`** | 2.0% (US 4 / USSR 0) | 44.0% | 82.0% (US 76 / USSR 88) | **92.0%** (US 88 / USSR 96) | Crushed (2% → **92%**) |
| **`E8-R102 @ 300M`** | 7.0% (US 10 / USSR 4) | 33.0% | **68.0%** (US 56 / USSR 80) | 51.0% (US 40 / USSR 62) | Decisive win on both sides |
| **`E8-R102 @ 1.0B`** | 4.0% (US 8 / USSR 0) | 22.0% | **51.5%** (`n=100`, 56% @ `n=50`) | **50.0%** (US 40 / USSR 60) | **Beats 1B baseline at ~6× fewer steps** |
| **`E8-R102 SWA @ 13.6B` (Harding, 1539 Elo)** | 2.0% (US 4 / USSR 0) | — | 25.5% (`n=100`, 1353 Elo) | **29.5%** (`n=100`, US 30 / USSR 29, **1388 Elo**) | +400 Elo climb vs 13.6B SWA |
| **`E8.1 B6 Soup @ 11.6B` (Allende, 1573 Elo)** | 0.0% (0/50) | — | **20.5%** (`n=100`, 1338 Elo) | 17.5% (`n=100`, 1304 Elo) | ~1340 Elo pure Greedy |
| **`E9-R185 SWA @ 20B` (Ames, ~1636 Elo)** | — | — | — | **16.0%** (`n=100`, US 14 / USSR 18, **1348 Elo**) | Latest HF #1 champion (`2026-11-28`), <0.9% of its steps |

> **Key takeaway (`v1` → `v2` Phase 2 upgrade):** Enabling **Two-Timescale SMDP GAE + Saved-State Mid/Late-War & DEFCON-2 Practice (`[p(1-p)]^3`) + Sliding PFSP (no random anchor) + `HEADLINE_REVEAL`** eliminated the USSR credit-assignment bottleneck, drove pure-Greedy strength to **~1347 Elo** across all 3 top Hugging Face champions (`Harding 1539` / `Allende 1573` / `Ames 20B ~1636`), and beat the **1.0B-step** DeepStruggle baseline (`51.5%`, `n=100`) using **~6× fewer decisions** (`166M` vs `1,000M`). Training continues on 8× H100 toward saturation.

### 2. Generational Self-Play & Test-Time IS-MCTS Search Gain

| Matchup | Win Rate | 95% Wilson CI | US / USSR | Avg Turn | Ending Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v1 u=200 (Greedy)` vs `v1 u=100 (Greedy)` (`n=50`) | **57.0%** (+50 Elo) | 43.3–69.7% | 48.0% / 66.0% | 6.6 | 23 opponent-provoked DEFCON-1 traps, 16 20-VP, 6 Final Scoring |
| `v1 u=200 [IS-MCTS 16 sims]` vs `v1 u=200 (Greedy)` (`n=16`) | **56.2%** (+44 Elo) | 33.2–76.9% | 50.0% / 62.5% | **7.8** | 37.5% Final Scoring (6/16), strictly no-SL resampled hands |

---

## How AlphaStruggle Differs from Default Approaches

### 1. AlphaStruggle `v2` vs DeepStruggle Default (`LadderNet A8 + NashPG R1/R102`)

| Component | DeepStruggle Default (`A8 + R1/R102`) | AlphaStruggle `v2` (AlphaDefect Transfer) |
| :--- | :--- | :--- |
| **Backbone** | 0-residual-block flat grouped MLP (`grouped flatten` → 256 → 480, ~1.5M params, `--drop-static`, no self-attention) | **6-layer Pre-Norm Entity-Record Transformer** (`d=256, 4H, ff=1024`, 7.68M params) attending over **128 entity tokens** (`1 Global + 6 Regions + 84 Countries + 5 Card-Zone Pools + 32 Salient/Legal Cards`) |
| **Entity Identities & Content Priors** | Positional input slots only (`identity_dim=0`) | Learned entity ID embeddings + static content-table projections (`rules/map.json` 20d/country & `rules/cards.json` 31d/card) + AlphaDefect `bind_pool` residual MLP & `log1p(count)*pool_n` |
| **Engine-Computed Consequences** | Raw 3,824-float v2.3 observation | Adds **10d/country tactical consequences + 14d/region summaries** (exact 2× enemy-control Ops flip cost, 1-Op flip/break flags, exact d6 coup expectation & success prob, DEFCON suicide hazard, regional scoring card live/in-hand status) |
| **Actor-Critic Information** | Symmetric critic (public info only), scalar value regression | **Strict Asymmetric Actor-Critic**: Actor reads strictly public state (unit-tested bit-for-bit invariant); Critic reads privileged opponent true hand (`priv_dropout=0.1`) + **HL-Gauss 128-bin categorical value head** + **public auxiliary opponent-hand BCE head** |
| **Credit Assignment** | Single-timescale GAE (`per_player_gae=false`) | **Per-player zero-sum trajectories + Two-Timescale SMDP GAE** (AlphaDefect Eqs. 3–5: Macro card/mode chain with `macro_lambda=0.95`, Micro chain cut & bootstrapped at next Macro; separate Macro/Micro advantage normalization & entropy weights) |
| **Optimization & Curriculum** | Adam, constant LR, Turn-1 starts, 30% NashPG pool | **Muon (5-step Newton-Schulz on 95% hidden 2D matrices) + AdamW + EMA 0.999** + **Mid/Late-War & DEFCON-2 Saved-State Practice (`[p(1-p)]^3`)** + sliding PFSP (70% self-play / 30% hardest pool, `uniform_mix=0.05`) + plateau LR-halve & batch-double schedule |
| **Test-Time Search** | Rollout Root / Gumbel | **Closed-Loop Information-Set Tree Search (IS-MCTS)** with no-SL hidden-hand resampling, 2-round Sequential Halving + Common Random Numbers, zero-sum sign flipping, and regularized improvement `log π(a) + Q(a)/β` |

### 2. Key Adaptations from Original AlphaDefect (STS2 Single-Player → TS 2-Player)
- Single-player MDP → **2-player asymmetric zero-sum PFSP self-play** with per-`(env, side)` trajectory separation and zero-sum segment bootstrapping (`V_side = ±V_cur`).
- Combat / non-combat dual heads → **Macro** (`SELECT_CARD` / `SELECT_PLAY_MODE` / `SELECT_OP_MODE`) vs **Micro** (`POINT_NODE` / `CHOOSE_BRANCH` / `CONFIRM_DONE`) dual candidate scorers & value heads.
- Privileged draw order / future encounters → **Privileged true opponent hand embeddings & scalars** + **public opponent-hand belief auxiliary head**.

---

## Repository Structure

```text
alpha-struggle/
├── alpha_struggle/
│   ├── content_table.py   # Static entity tables (84 countries, 110 cards) from rules/*.json
│   ├── features.py        # Observation parser + vectorized public tactical consequences
│   ├── model.py           # 6L Entity-Record Transformer, factored Candidate Scorer, Asymmetric Critic, HL-Gauss
│   ├── muon.py            # AlphaDefect Muon (5-step Newton-Schulz) + AdamW hybrid optimizer
│   ├── ema.py             # Exponential Moving Average (0.999) weight tracking
│   ├── pfsp.py            # Sliding-window PFSP historical opponent pool
│   ├── practice.py        # Saved-State Mid/Late-War & DEFCON-2 practice pool ([p(1-p)]^3)
│   ├── env.py             # High-throughput vectorized self-play collector + Two-Timescale SMDP GAE
│   ├── ppo.py             # Asymmetric PPO learner with DDP N_sync alignment & bf16 AMP
│   ├── search.py          # No-SL Information-Set Tree Search (IS-MCTS + Sequential Halving + CRN)
│   ├── eval.py            # Paired-seed evaluation vs bots / checkpoints / IS-MCTS
│   └── ladder.py          # Vectorized external Elo ladder against HF `mihaild/deepstruggle`
├── configs/
│   ├── smoke_local.yaml       # Fast local M3/CPU verification
│   ├── single_gpu_4090.yaml   # Single RTX 4090 / A100 config
│   ├── cluster_8gpu.yaml      # 8x H100 v1 baseline config
│   └── cluster_8gpu_v2.yaml   # 8x H100 v2 full AlphaDefect Phase 2 config
├── scripts/
│   ├── build_engine.sh        # Portable C++20 engine builder (Linux Clang+libgomp / macOS std::thread)
│   ├── train.py               # Single-GPU & torchrun DDP trainer (--resume / --init-weights)
│   ├── launch_cluster.sh      # Multi-GPU torchrun DDP launcher
│   ├── eval_model.py          # Checkpoint vs bots / checkpoints (supports --search --sims 32)
│   └── eval_ladder.py         # External HF DeepStruggle Elo ladder CLI
└── tests/                     # 12 unit & integration tests (strict zero-leakage, SMDP GAE, IS-MCTS, smoke)
```

---

## Quickstart

### 1. Build the C++20 Engine & Run Tests
```bash
bash scripts/build_engine.sh
.venv/bin/pytest -v
```

### 2. Local Smoke Test
```bash
.venv/bin/python scripts/train.py --config configs/smoke_local.yaml --run-dir runs/smoke
```

### 3. Multi-GPU 8× H100 Training (`v2` Full Phase 2 Recipe)
```bash
# Fresh v2 run
NPROC_PER_NODE=8 CONFIG=configs/cluster_8gpu_v2.yaml RUN_DIR=runs/alpha_struggle_h100_v2 \
  bash scripts/launch_cluster.sh

# Warm-start v2 from an earlier checkpoint
NPROC_PER_NODE=8 CONFIG=configs/cluster_8gpu_v2.yaml RUN_DIR=runs/alpha_struggle_h100_v2 \
  bash scripts/launch_cluster.sh --init-weights runs/alpha_struggle_h100_v1/checkpoints/latest.pt
```

### 4. External Elo Ladder & IS-MCTS Evaluation
```bash
# Vectorized 6-tier external ladder against DeepStruggle HF checkpoints
.venv/bin/python scripts/eval_ladder.py \
  --checkpoint runs/alpha_struggle_h100_v2/checkpoints/latest.pt \
  --obs-features 4 \
  --rungs e8_50m e8_100m e8_300m e8_1b e8_13b_1539 e81_b6_1573 \
  --seed-pairs 25 --batch-envs 50 --device cuda:0

# Paired Greedy vs IS-MCTS test-time search evaluation
.venv/bin/python scripts/eval_model.py \
  --checkpoint runs/alpha_struggle_h100_v2/checkpoints/latest.pt \
  --opponent runs/alpha_struggle_h100_v2/checkpoints/latest.pt \
  --search --sims 32 --beta 0.06 --seed-pairs 25 --device cuda:0
```

---

## Roadmap (`v3` — Targeting 1500+ E8 Elo)
- **Side-specific heads (`side_heads`)**: separate US / USSR policy & value heads on top of the shared Entity Transformer (proven strong in DeepStruggle E9 `A38/A39`)
- **Last-play memory (`OBS_FEATURE_LAST_PLAY`)**: ingest opponent's previous Action Round influence deltas & card-use summary (176 floats)
- **AlphaDefect Future-Readout head**: 12-step action-conditioned advantage/VP/control preview residual
- **Multi-checkpoint Snapshot Ensemble Distillation**: distill 8–16 late-stage checkpoints into a single greedy student (`+3.5` to `+6.4` pts in AlphaDefect)
- **Batched GPU IS-MCTS**: parallelize tree search across 64 roots simultaneously for high-throughput Elo testing at 32–64 simulations

---

## Live Visual Self-Play & Steam Pass & Play Driver

### 1. Built-in Deluxe World Map Broadcast Arena (`:8765`)

Watch live AI-vs-AI matches (including `AlphaStruggle v2`, `IS-MCTS 16 sims`, and cached `DeepStruggle` HF ladder champions up to `1573 Elo`) with real-time US/USSR influence cubes, Critic win-probability curve, Top-5 candidate policy bars, and both hands:

```bash
python scripts/live_arena.py \
  --checkpoint runs/h100_v2/latest.pt \
  --obs-features 4 --port 8765 --device auto
```

### 2. Cross-Platform Steam Local Pass & Play Vision Driver (`:8770`, macOS & Windows)

Drive a local offline Steam *Twilight Struggle* **Pass & Play (hotseat)** window using pure external screen perception (`mss` + `RapidOCR`) and local mouse control (`pyautogui`), backed by an exact C++20 `ts_engine` shadow state synchronized on dealt hands and die rolls (with 1-click Human-Assist fallback on low-confidence prompts):

```bash
pip install -e ".[vision]"
python scripts/steam_passplay.py \
  --checkpoint runs/h100_v2/latest.pt \
  --obs-features 4 --port 8770 --device auto
```

1. Open Steam *Twilight Struggle* in windowed mode and start a local **Pass & Play** game.
2. Open `http://127.0.0.1:8770`, click **Detect Window** → **Capture Steam Frame**.
3. Run **Start 4-Corner Wizard** (`Canada → Japan → Argentina → Australia`) to affine-project all 84 countries, then click **Save Profile**.
4. Preview clicks in safe **DRY RUN** mode before switching to **ARMED (LIVE CLICK)**. (On macOS, grant Screen Recording and Accessibility permissions in System Settings; on Windows, works directly with DPI-aware window lookup.)

> **Windows + WSL2 Steam 实机控制进度与完整运行手册**：详见 [README_STEAM_STATUS.md](README_STEAM_STATUS.md)（包含 WSL2 `:8771` 引擎 RPC + Windows `:8770` `PrintWindow` 视觉驱动架构、1024×768 全欧校准配置、Pass & Play 与 US vs Steam 内置 AI 启动命令及后续待办）。

---

## Cloning & Building on a Fresh Machine

```bash
git clone --recurse-submodules https://github.com/wdlctc/alpha-struggle.git
cd alpha-struggle
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev,vision]"
bash scripts/build_engine.sh   # auto-applies patches/deepstruggle_macos.patch on macOS
pytest -v tests/
```
