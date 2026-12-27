# AlphaStruggle

An **AlphaDefect-style** (`arXiv:2611.31076v2`) Reinforcement Learning system for **Twilight Struggle (Deluxe Edition, 110 cards, competitive US +2 handicap)**, built on top of [`mihaild/DeepStruggle`](https://github.com/mihaild/DeepStruggle)'s zero-allocation C++20 simulation engine.

- **Pretrained Checkpoints & Full Training Logs (Hugging Face)**: [https://huggingface.co/wdlctc/alpha-struggle](https://huggingface.co/wdlctc/alpha-struggle)
- **Champion Model (`AlphaStruggle v7`)**: **`1,860.7 Elo` pure Greedy (zero test-time search)** — beating DeepStruggle's flagship 20B-step **`Ames`** (`~1,636 Elo`) by **`79.0%` (`+230 Elo`)** on 200 completely unseen paired games, trained **100% from pure self-play** (zero human games, zero external teacher) in **5.06B decisions** (`~4×` fewer steps than `Ames`).

---

## Benchmarks & Generational Progression

All evaluations below use **paired seeds** (each model plays both US and USSR on every seed, `n=200` completely unseen games per rung at `seed_offset=888000`, strictly disjoint from training), **strictly public observations** (`opp_true_hand=None`, zero state leakage), and **pure Greedy (`argmax`, zero search)** unless marked `[IS-MCTS]`.

### 1. External Strong-Opponent Elo Ladder (`mihaild/deepstruggle` HF Checkpoints)

| External Opponent (`mihaild/deepstruggle`) | `v2 u=2200`<br>(179M, 7.7M) | `v3 Mega SWA`<br>(4.96B, 15.4M) | `v6 Mega SWA`<br>(5.26B, 15.4M) | **`v7 Champion SWA`**<br>**(5.06B, 41.4M, `n=200`)** | `v7` US / USSR | `v7` Est. Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E8-R102 @ 300M`** | 51.0% | 99.0% | 98.0% | **99.0%** | 98.0% / 100.0% | — |
| **`E8-R102 @ 1.0B`** | 50.0% | 95.0% | 97.2% | **96.0%** | 94.0% / 98.0% | — |
| **`E8-R102 SWA @ 13.6B` (Harding, 1539 Elo)** | 29.5% | 79.0% (1769) | 88.5% (1894) | **86.2%** | 83.0% / 89.5% | **1,858.0** |
| **`E8.1 B6 Soup @ 11.6B` (Allende, 1573 Elo)** | 17.5% | 78.0% (1793) | 76.0% (1773) | **83.8%** | 84.5% / 83.0% | **1,857.9** |
| **`E9-R185 SWA @ 20B` (Ames, ~1636 Elo, HF #1)** | 16.0% | 68.8% (1773) | 73.2% (1811) | **79.0%** | 72.0% / 86.0% | **1,866.2** |
| **3-Boss Mean (`600 unseen games`)** | 1,347 Elo | 1,778.3 Elo | 1,825.9 Elo | **83.0%** | **79.8% / 86.2%** | **`1,860.7 Elo`** |

### 2. Direct Head-to-Head Across Generations (`seed_offset=999000`, 400 Paired Blind Games Each)

| Matchup (Pure Greedy, Zero Search) | Overall Win Rate | US Win Rate | USSR Win Rate | Direct Elo Delta |
| :--- | :---: | :---: | :---: | :---: |
| **`v6 Mega SWA` (15.4M)** vs **`v3 Mega SWA` (15.4M)** | **57.75%** | — | — | **`+54.3 Elo`** |
| **`v7 Champion SWA` (41.4M)** vs **`v6 Mega SWA` (15.4M)** | **57.50%** | 49.0% (98W–102L) | 66.0% (132W–68L) | **`+52.5 Elo`** |

### 3. Summary of Released Models ([Hugging Face](https://huggingface.co/wdlctc/alpha-struggle))

| Generation | HF Checkpoint Path | Params | Steps | Est. Elo (Greedy) | Key Upgrade |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v7` (Champion)** | `v7/v7_champion_swa_u36k_u40k_fp32.pt` (166 MB) / `_fp16.pt` (83 MB) | **41.4M** (`20.7M×2`) | 5.06B (scratch) | **`1,860.7`** | Scaled 8L `d=384` Side-Split + Public Bayesian Card Counting + Per-Card Opp-Hand Head + Anti-Plateau LR/Entropy/PFSP |
| **`v6`** | `v6/v6_mega_swa_u16k_u40k_fp32.pt` (62 MB) / `_fp16.pt` (31 MB) | 15.4M (`7.7M×2`) | 5.26B | **`1,825.9`** | Core DEFCON + Card Event Prerequisite/Cancelled Features + 2.1× MLSys Speedups (`torch.compile`, Fused AdamW, GPU Batch) |
| **`v3`** | `models/alpha_struggle_v3_mega_swa_u24000_u38000_fp32.pt` (62 MB) / `_fp16.pt` (31 MB) | 15.4M (`7.7M×2`) | 4.96B | **`1,778.3`** | Side-Split Dedicated US/USSR Towers + 71-ckpt Plateau Mega SWA |

---

## Architecture & Methodology

### 1. AlphaStruggle `v7` vs DeepStruggle Default (`LadderNet A8/E9`)

| Component | DeepStruggle Default (`A8/E9`) | AlphaStruggle `v7` (41.4M Side-Split) |
| :--- | :--- | :--- |
| **Backbone** | Flat grouped MLP (~1.5M shared / ~2.98M side-split, no self-attention) | **Side-Split 8-Layer Pre-Norm Entity-Record Transformer** (`d_model=384, n_layers=8, n_heads=6, ff=1536`, `20.69M` US + `20.69M` USSR = **`41.39M` params**, `1.0×` FLOPs/decision) attending over **136 entity tokens** (`1 Global + 6 Regions + 84 Countries + 5 Card-Zone Pools + 40 Salient/Legal Cards`) |
| **Entity Identities & Content Priors** | Positional slots only | Learned entity ID embeddings + static content-table projections (`rules/map.json` 20d/country & `rules/cards.json` 31d/card) + AlphaDefect `bind_pool` residual MLP & `log1p(count)*pool_n` |
| **Strictly-Public Domain Features** | Raw 3,824-float v2.3 observation | Adds **10d/country tactical consequences + 14d/region summaries** (2× enemy-control Ops flip cost, exact d6 coup expectation, DEFCON hazard), **4d Core DEFCON card flags** (mandatory `-1` DEFCON & indirect suicide traps), **4d Card Event Status** (prerequisite met / cancelled / starred), and **4d Public Bayesian Card-Counting Belief** (`p_opp_bayes`, `unseen_turns_norm`, `is_fresh_reshuffle`, `is_new_era_arrival`, aligned with C++ `reveal_both_hands()` reshuffle rules & Turn 4/8 era arrivals) |
| **Actor-Critic & Auxiliary Heads** | Symmetric critic, scalar MSE value | **Strict Asymmetric Actor-Critic** (Actor unit-tested bit-for-bit invariant to hidden opponent hand; Critic reads privileged opponent hand with `priv_dropout=0.1`) + **HL-Gauss 128-bin categorical value head** + **Per-Card Opponent-Hand BCE head** (`[card_repr[c], glob_repr]`) |
| **Credit Assignment** | Single-timescale GAE | **Per-player zero-sum trajectories + Two-Timescale SMDP GAE** (AlphaDefect Eqs. 3–5: Macro card/mode chain `macro_lambda=0.95`, Micro placement chain cut & bootstrapped at next Macro; separate Macro/Micro advantage norm & entropy) |
| **Optimization & Curriculum** | Adam, constant/cosine LR, Turn-1 starts | **Muon (5-step Newton-Schulz on hidden 2D matrices) + Fused AdamW + EMA 0.999** + **Saved-State Mid/Late-War & DEFCON-2 Practice (`[p(1-p)]^3`, snapshotting public card belief alongside `GameState`)** + 4× wider PFSP pool (`64` snapshots over `7,680` updates, `70%` self-play / `30%` hardest pool) + 4-stage LR halving & late-stage linear entropy annealing |
| **MLSys Throughput** | Standard PyTorch | Train-only `torch.compile` on `_forward_single` (`dynamic=True`, eager eval/rollout, identical `state_dict`), GPU-staged `RolloutBatch` with zero per-minibatch `.item()` CUDA syncs, lazy `GameState` capture → **`~33,000 dec/s` on 7× H100 (`v6`)** |
| **Test-Time Search** | Rollout Root / Gumbel | **Closed-Loop Information-Set Tree Search (IS-MCTS)** with no-SL hidden-hand resampling, 2-round Sequential Halving + Common Random Numbers, zero-sum sign flipping, and regularized improvement `log π(a) + Q(a)/β` |

### 2. Key Adaptations from AlphaDefect (STS2 Single-Player → Twilight Struggle 2-Player)
- Single-player MDP → **2-player asymmetric zero-sum PFSP self-play** with per-`(env, side)` trajectory separation and zero-sum segment bootstrapping (`V_side = ±V_cur`).
- Combat / non-combat dual heads → **Macro** (`SELECT_CARD` / `SELECT_PLAY_MODE` / `SELECT_OP_MODE`) vs **Micro** (`POINT_NODE` / `CHOOSE_BRANCH` / `CONFIRM_DONE`) dual candidate scorers & value heads.
- Privileged draw order / future encounters → **Privileged true opponent hand embeddings & scalars** + **public Bayesian card-counting features & per-card opponent-hand belief auxiliary head**.

---

## Repository Structure

```text
alpha-struggle/
├── alpha_struggle/
│   ├── card_tracker.py    # Strictly-public Bayesian card-counting tracker (reshuffle & Turn 4/8 era-aware)
│   ├── content_table.py   # Static entity tables (84 countries, 110 cards, DEFCON & event prereqs)
│   ├── features.py        # Observation parser + vectorized public tactical consequences
│   ├── model.py           # Side-Split Entity-Record Transformer, Candidate Scorer, Asymmetric Critic, HL-Gauss
│   ├── muon.py            # AlphaDefect Muon (5-step Newton-Schulz) + Fused AdamW hybrid optimizer
│   ├── ema.py             # Exponential Moving Average (0.999) weight tracking
│   ├── pfsp.py            # Sliding-window PFSP historical opponent pool
│   ├── practice.py        # Saved-State Practice pool ([p(1-p)]^3) with GameState + belief snapshots
│   ├── env.py             # High-throughput vectorized self-play collector + Two-Timescale SMDP GAE
│   ├── ppo.py             # Asymmetric PPO learner with GPU-staged batches, bf16 AMP, & entropy annealing
│   ├── search.py          # No-SL Information-Set Tree Search (IS-MCTS + Sequential Halving + CRN)
│   ├── eval.py            # Paired-seed evaluation vs bots / checkpoints / IS-MCTS
│   ├── ladder.py          # Vectorized external Elo ladder against HF `mihaild/deepstruggle`
│   └── steam_bridge/      # Live web broadcast arena & cross-platform Steam Pass & Play vision driver
├── configs/
│   ├── smoke_local.yaml               # Fast local Apple Silicon / CPU verification
│   ├── single_gpu_4090.yaml           # Single RTX 4090 / A100 config
│   ├── cluster_8gpu_v3.yaml           # 8x H100 v3 (15.4M Side-Split, 1,778 Elo)
│   ├── cluster_7gpu_v6.yaml           # 7x H100 v6 (15.4M + DEFCON/Event Status + MLSys, 1,826 Elo)
│   └── cluster_7gpu_v7_scaled.yaml    # 7x H100 v7 (41.4M + Bayesian Card Counting + Anti-Plateau, 1,861 Elo)
├── scripts/
│   ├── build_engine.sh        # Portable C++20 engine builder (Linux Clang+libgomp / macOS std::thread)
│   ├── train.py               # Single-GPU & torchrun DDP trainer (--resume / --init-weights)
│   ├── launch_cluster.sh      # Multi-GPU torchrun DDP launcher
│   ├── make_swa.py            # FP64 SWA / Model Soup builder across checkpoints
│   ├── eval_model.py          # Checkpoint vs bots / checkpoints (supports --search --sims 32)
│   ├── eval_ladder.py         # External HF DeepStruggle Elo ladder CLI
│   ├── live_arena.py          # Deluxe World Map live AI-vs-AI broadcast UI (:8765)
│   └── steam_passplay.py      # Steam Pass & Play vision driver (:8770)
└── tests/                     # 124 unit & integration tests (strict zero-leakage, card belief, SMDP GAE, IS-MCTS)
```

---

## Quickstart

### 1. Clone, Build C++20 Engine, & Run Tests

```bash
git clone --recurse-submodules https://github.com/wdlctc/alpha-struggle.git
cd alpha-struggle
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
bash scripts/build_engine.sh   # auto-applies patches/deepstruggle_macos.patch on macOS
pytest -v tests/
```

### 2. Download Pretrained Champion Weights (`v7`, `1,860.7 Elo`)

```bash
mkdir -p runs/h100_v7
# Lossless FP32 (166 MB) — or use _fp16.pt (83 MB) for compact deployment
curl -L -o runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  https://huggingface.co/wdlctc/alpha-struggle/resolve/main/v7/v7_champion_swa_u36k_u40k_fp32.pt
```

### 3. Evaluate Against the DeepStruggle Elo Ladder

```bash
# Unseen 1,000-game championship benchmark (200 paired games/rung, pure Greedy)
python scripts/eval_ladder.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --obs-features 4 \
  --rungs e8_300m e8_1b e8_13b_1539 e81_b6_1573 e9_20b_1636 \
  --seed-pairs 100 --seed-offset 888000 --batch-envs 100 --device cuda:0

# Paired Greedy vs IS-MCTS test-time search evaluation
python scripts/eval_model.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --opponent runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --search --sims 32 --beta 0.06 --seed-pairs 25 --device cuda:0
```

### 4. Reproduce Training

```bash
# Local smoke test (Apple Silicon MPS / CPU)
python scripts/train.py --config configs/smoke_local.yaml --run-dir runs/smoke

# Full AlphaStruggle v7 training on 7x H100 80GB (41.4M Side-Split from scratch)
NPROC_PER_NODE=7 CONFIG=configs/cluster_7gpu_v7_scaled.yaml RUN_DIR=runs/alpha_struggle_h100_v7 \
  bash scripts/launch_cluster.sh

# Build late-stage FP64 SWA checkpoint (u=36,000..40,000)
python scripts/make_swa.py \
  --run-dir runs/alpha_struggle_h100_v7 \
  --min-update 36000 --max-update 40000 \
  --output runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt
```

---

## Live Visual Broadcast Arena & Steam Pass & Play Driver

### 1. Built-in Deluxe World Map Broadcast Arena (`:8765`)

Watch live AI-vs-AI matches (`AlphaStruggle v7 1,860.7 Elo`, `v6`, `v3`, `IS-MCTS`, and cached `DeepStruggle` HF champions up to `Ames 20B`) with real-time US/USSR influence cubes, Critic win-probability curve, Top-5 candidate policy bars, and both hands:

```bash
python scripts/live_arena.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --obs-features 4 --port 8765 --device auto
```

### 2. Cross-Platform Steam Pass & Play Vision Driver (`:8770`, macOS & Windows)

Drive a local offline Steam *Twilight Struggle* **Pass & Play (hotseat)** window via external screen perception (`mss` + `RapidOCR`) and local mouse control (`pyautogui`), backed by an exact C++20 `ts_engine` shadow state synchronized on dealt hands and die rolls:

```bash
pip install -e ".[vision]"
python scripts/steam_passplay.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --obs-features 4 --port 8770 --device auto
```

For Windows 11 + WSL2 setup details, see [README_STEAM_STATUS.md](README_STEAM_STATUS.md).

---

## Acknowledgments & License

- Built on the C++20 *Twilight Struggle* simulation engine and public Elo ladder from [`mihaild/DeepStruggle`](https://github.com/mihaild/DeepStruggle).
- Training architecture and algorithmic design adapted from **AlphaDefect** (`arXiv:2611.31076v2`).
- *Twilight Struggle* is a board game by Ananda Gupta and Jason Matthews, published by GMT Games.
- Released under the [MIT License](LICENSE).
