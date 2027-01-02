<div align="center">

# AlphaStruggle

**Superhuman-Trajectory Pure Self-Play RL for *Twilight Struggle* (Deluxe Edition, 110 Cards)**

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pretrained%20Models%20%26%20Logs-FFD21E?style=for-the-badge)](https://huggingface.co/wdlctc/alpha-struggle)
[![v7 Champion Elo](https://img.shields.io/badge/v7%20Champion%20Elo-1%2C860.7%20(Zero%20Search)-D97706?style=for-the-badge)](#latest-model-comparison-alphastruggle-v7-vs-deepstruggle)
[![vs Ames 20B](https://img.shields.io/badge/vs%20Ames%20(20B)-79.0%25%20%7C%20%2B230%20Elo-16A34A?style=for-the-badge)](#1-head-to-head-vs-external-deepstruggle-ladder-1000-unseen-games)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB?style=for-the-badge)](LICENSE)

*An **AlphaDefect-inspired** (`arXiv:2611.31076v2`) Side-Split Entity-Record Transformer trained with **Muon**, **HL-Gauss Asymmetric Actor-Critic**, **Two-Timescale SMDP GAE**, **Public Bayesian Card Counting**, and **Saved-State Practice** on top of [`mihaild/DeepStruggle`](https://github.com/mihaild/DeepStruggle)'s C++20 engine.*

[Model Comparison](#latest-model-comparison-alphastruggle-v7-vs-deepstruggle) • [Training Curves](#sample-efficiency--training-progression) • [Model Zoo](#model-zoo--pretrained-weights) • [Architecture](#architecture--key-innovations) • [Quickstart](#quickstart) • [Live Arena & Steam Driver](#live-broadcast-arena--steam-driver)

</div>

---

## Highlights

- **New SOTA Pure-Policy Strength (`1,860.7 Elo`, Zero Search):** **`AlphaStruggle v7`** (`41.4M` params, Side-Split 8-layer Entity Transformer) achieves **`1,860.7 Elo`** using a **single greedy forward pass (`argmax`, zero tree search)** on 1,000 completely unseen paired games against the public [`mihaild/deepstruggle`](https://huggingface.co/mihaild/deepstruggle) Elo ladder.
- **Dominates 20B-Step Flagship Baseline at `~4×` Fewer Steps:** Beats DeepStruggle's strongest public checkpoint **`Ames` (`E9-R185 SWA @ 20B`, ~1,636 Elo)** by **`79.0%` (`+230 Elo`)** (`72.0%` as US, `86.0%` as USSR) after only **5.06B** pure self-play decisions from scratch — and surpasses `Ames`'s strength in just **`~0.83B` decisions (`~24×` higher sample efficiency)**.
- **Consistent Generational Scaling (`v3 → v6 → v7`):** Every architectural and algorithmic release delivered verified `+50 Elo` blind head-to-head gains on 400 paired games: **`v3` (`1,778.3`) → `v6` (`1,825.9`, `+54.3 Elo` H2H) → `v7` (`1,860.7`, `+52.5 Elo` H2H)**.
- **100% Pure Self-Play & Strictly Public Inference:** Zero human replays, zero external teachers, and unit-tested bit-for-bit zero leakage of hidden opponent cards at actor inference time.

<div align="center">
  <img src="assets/benchmark_comparison.png" alt="AlphaStruggle v7 Championship Benchmark Comparison" width="100%" />
</div>

---

## Live Gameplay Highlights (Steam Client, US & USSR)

<div align="center">
  <a href="https://github.com/wdlctc/alpha-struggle/raw/main/assets/alphastruggle_v7_highlights.mp4">
    <img src="assets/alphastruggle_v7_highlights_poster.jpg" alt="Watch AlphaStruggle v7 Unified Live Steam Highlights (2m09s · US & USSR)" width="100%" />
  </a>
  <p><em>Click to play/download the 49-second zero-stutter 720p HD highlight reel (7.5 MB) — live Steam self-play (AlphaStruggle v7 US vs USSR): emergent grandmaster <strong>Empty West Germany + Turn-1 Headline Blockade*</strong> zero-loss neutralization, Turn 1 De-Stalinization, Turn 4 Brush War Natural 6 flipping Italy to 0/18, Southeast Asia Scoring + OPEC 12-VP swing, first-roll Bear Trap escape, Star Wars defense, and Turn 9 <strong>Wargames*</strong> checkmate (zero search).</em></p>
</div>

---

## Latest Model Comparison: AlphaStruggle v7 vs DeepStruggle

> **Evaluation Protocol:** Every benchmark below uses **paired seeds** (each side plays both US and USSR on the exact same deal, `n=200` completely unseen games per rung at `seed_offset=888000`, strictly disjoint from training), **strictly public observations** (`opp_true_hand=None`, zero state leakage), fixed competitive **US +2 handicap**, and **pure Greedy (`argmax`, zero test-time search)**.

### 1. Head-to-Head vs External DeepStruggle Ladder (1,000 Unseen Games)

| External Opponent (`mihaild/deepstruggle`) | Opponent Params / Steps | `v3 Mega SWA`<br>`15.4M · 4.96B` | `v6 Mega SWA`<br>`15.4M · 5.26B` | **`v7 Champion SWA`**<br>**`41.4M · 5.06B`** | `v7` US / USSR | `v7` Est. Elo (Delta) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E8-R102 @ 300M`** | 1.5M / 0.3B | 99.0% | 98.0% | **99.0%** *(198/200)* | 98.0% / 100.0% | — |
| **`E8-R102 @ 1.0B`** | 1.5M / 1.0B | 95.0% | 97.2% | **96.0%** *(192/200)* | 94.0% / 98.0% | — |
| **`Harding`** (`E8-R102 SWA`, 1539 Elo) | 1.5M / 13.6B | 79.0% *(1769)* | **88.5%** *(1894)* | **86.2%** *(172.5/200)* | 83.0% / 89.5% | **1,858.0** *(+319)* |
| **`Allende`** (`E8.1 B6 Soup`, 1573 Elo) | 1.5M / 11.6B | 78.0% *(1793)* | 76.0% *(1773)* | **83.8%** *(167.5/200)* | 84.5% / 83.0% | **1,857.9** *(+285)* |
| **`Ames`** (`E9-R185 SWA`, ~1636 Elo, HF #1) | 3.0M / 20.0B | 68.8% *(1773)* | 73.2% *(1811)* | **79.0%** *(158.0/200)* | 72.0% / 86.0% | **1,866.2** *(+230)* |
| **3-Boss Mean (`600 Unseen Games`)** | — | **1,778.3 Elo** | **1,825.9 Elo** | **83.0%** *(498/600)* | **79.8% / 86.2%** | **`1,860.7 Elo`** *(+225)* |

> **Note on Greedy vs Test-Time Search:** All AlphaStruggle scores above are **pure single-pass neural network (`argmax`, ~13 ms/decision on Apple M3 Pro)** with zero search. For context, DeepStruggle's browser opponent adds a 64-world rollout search (`root64`), which adds roughly `+160 Elo` over greedy on DeepStruggle networks (e.g., `Allende` greedy `1,573` → `Allende + root64` `1,735` → `Allende + belief2048` `1,774`). Pure-policy `AlphaStruggle v7` (`1,860.7 Elo`) already clears those searched reference points without any lookahead, and can be paired with our built-in no-SL **IS-MCTS** (`scripts/eval_model.py --search`) for further strength.

### 2. Direct Generational Head-to-Head (`seed_offset=999000`, 400 Paired Blind Games Each)

| Matchup (Pure Greedy, Zero Search) | Overall Win Rate | US Win Rate | USSR Win Rate | Direct Elo Gain | What Drove the Jump |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v6 Mega SWA`** vs **`v3 Mega SWA`** | **57.75%** *(231/400)* | — | — | **`+54.3 Elo`** | Core DEFCON suicide flags + Card Event prereq/cancelled status + zero-loss MLSys 2.1× speedup |
| **`v7 Champion SWA`** vs **`v6 Mega SWA`** | **57.50%** *(230/400)* | 49.0% *(98–102)* | **66.0%** *(132–68)* | **`+52.5 Elo`** | 2.7× parameter scale (`41.4M`) + Public Bayesian Card Counting + Per-Card Opp-Hand Head + Anti-Plateau Schedule |
| **`v8 Best SWA (u24k–36k)`** vs **`v7 Champion SWA`** | **47.2%** *(283/600)* | 45.7% | 48.6% | **`-20.0 Elo`** *(worse than v7)* | **Negative result:** `1.47×` faster (`Dyn=0`) & lower `hl_loss`, but underperformed `v7` across all 5 SWA windows (pooled `46.2%` / `-26 Elo` over 3,000 games) |

### 3. AlphaStruggle `v8` Research Branch (Archived Negative Result — Underperformed `v7`)

We completed a full `v8` research cycle on the [`v8-research`](https://github.com/wdlctc/alpha-struggle/tree/v8-research) branch (`42.0M` params, `6× H100`, `36,000` updates / `4.67B` decisions, [`v8_champion_6gpu_d384.yaml`](configs/v8_champion_6gpu_d384.yaml)), incorporating 33 codebase bugfixes, zero-recompile `torch.compile` (`Dyn=0`, `1.47×` per-GPU speedup), `feature_version=2` (`obs_features=63494`), `priv_dropout=0.25`, `pub_critic_distill_coef=0.25`, and a `u=14k` hot-upgrade (`ema_decay=0.9999`, aggressive `0.7×` LR decays down to `1.41e-5`).

**Verdict: `v8` is weaker than `v7 Champion SWA (1,860.7 Elo)` — keep using `v7`!** Across **6,000 unseen blind games** (5 SWA windows × 800 games on `seed_offset=888000` + 400 games direct H2H vs `v7` on `seed_offset=999000`), every `v8` SWA window trailed `v7`:

| `v8` SWA Window | `888k` BT-MLE Elo | vs `Ames` (20B) | `888k` vs `v7` (200g) | `999k` vs `v7` (400g) | Combined 600g vs `v7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`u24k–36k` (13 ckpts, best `v8`)** | `1,817.8` | `74.2%` | `45.2%` | `48.1%` *(47.0 / 49.2)* | **`47.2%` (`-20 Elo`)** |
| `u31k–36k` (6 ckpts) | `1,800.4` | `70.5%` | `44.8%` | `48.2%` *(51.7 / 44.8)* | `47.1%` (`-20 Elo`) |
| `u28k–36k` (9 ckpts) | `1,803.2` | `72.5%` | `44.8%` | `46.5%` *(49.2 / 43.8)* | `45.9%` (`-28 Elo`) |
| `u33k–36k` (4 ckpts) | `1,818.4` | `73.8%` | `46.2%` | `45.2%` *(39.5 / 51.0)* | `45.5%` (`-31 Elo`) |
| `u20k–36k` (17 ckpts) | `1,803.2` | `71.5%` | `46.2%` | `45.1%` *(47.5 / 42.8)* | `45.5%` (`-32 Elo`) |
| *Reference: **`v7 Champion SWA`*** | **`1,860.7`** | **`79.0%`** | — | — | *Baseline (`50.0%`)* |

- **Why `v8` lost despite lower `hl_loss` (`2.605` vs `2.634`) and higher `explained_var` (`0.943` vs `0.935`):** (1) Recipes tuned on short `105M`-step ablations over-indexed on value calibration (`priv_dropout=0.25` + `pub_critic_distill_coef=0.25`), leaving `v8` already behind matched-step `v7` on `Ames` by `1.5B` steps (`59.2%` vs `67.5%`); (2) pulling LR decay forward at `u=14k` alongside `ema_decay=0.9999` froze late-stage policy updates (`kl ≈ 0.002`), capping SWA gains to `~+12 Elo` vs `v7`'s `+34 Elo`.
- **Full engineering & postmortem archive:** See branch [`v8-research`](https://github.com/wdlctc/alpha-struggle/tree/v8-research) and [`docs/v8_optimization_report.md`](docs/v8_optimization_report.md).

---

## Sample Efficiency & Training Progression

<div align="center">
  <img src="assets/elo_scaling.png" alt="AlphaStruggle vs DeepStruggle Log-Scale Elo Scaling (32x Sample Efficiency)" width="88%" />
</div>

<div align="center">
  <img src="assets/training_progression.png" alt="AlphaStruggle v3 to v7 Training Progression and Sample Efficiency" width="100%" />
</div>

- **Log-scale Iso-Elo Sample Efficiency (`32×`):** Starting 100% from scratch, **`AlphaStruggle v7`** reaches DeepStruggle `Ames`'s `1,636 Elo` in **`~0.62B` decisions** (binned eval average; `~0.83B` on EMA-smoothed curve) vs `Ames`'s **`20.0B` decisions**, and climbs to **`1,860.7 Elo`** by `5.06B` steps via 21-checkpoint tail SWA (`u=36k..40k`).
- Complete per-update `metrics.jsonl`, `resolved_config.yaml`, and `train.log` for `v1`, `v2`, `v3`, `v6`, and `v7` are publicly archived on [Hugging Face](https://huggingface.co/wdlctc/alpha-struggle).

---

## Model Zoo & Pretrained Weights

All weights and training archives are hosted openly at **[huggingface.co/wdlctc/alpha-struggle](https://huggingface.co/wdlctc/alpha-struggle)**:

| Release | Status | Architecture | Params | Training Steps | Pure Greedy Elo | FP32 Weight | Compact FP16 Weight | Config |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v7 Champion`** | **Recommended** | 8L `d=384` Side-Split + Bayesian Card Counting | **41.4M** (`20.7M×2`) | 5.06B (scratch) | **`1,860.7`** | [`fp32` (166 MB)](https://huggingface.co/wdlctc/alpha-struggle/resolve/main/v7/v7_champion_swa_u36k_u40k_fp32.pt) | [`fp16` (83 MB)](https://huggingface.co/wdlctc/alpha-struggle/resolve/main/v7/v7_champion_swa_u36k_u40k_fp16.pt) | [`cluster_7gpu_v7_scaled.yaml`](configs/cluster_7gpu_v7_scaled.yaml) |
| **`v8 Research`** | *Archived (Worse than `v7`)* | 8L `d=384` Side-Split + `v8` CE Recipe (`v8-research` branch) | 42.0M (`21.0M×2`) | 4.67B | `1,817.8` *(-20 Elo H2H vs `v7`)* | *Not released (use `v7`)* | *See [`v8-research`](https://github.com/wdlctc/alpha-struggle/tree/v8-research)* | [`v8_champion_6gpu_d384.yaml`](configs/v8_champion_6gpu_d384.yaml) |
| **`v6 Mega SWA`** | Fast / Compact | 6L `d=256` Side-Split + DEFCON/Event Status | 15.4M (`7.7M×2`) | 5.26B | **`1,825.9`** | [`fp32` (62 MB)](https://huggingface.co/wdlctc/alpha-struggle/resolve/main/v6/v6_mega_swa_u16k_u40k_fp32.pt) | [`fp16` (31 MB)](https://huggingface.co/wdlctc/alpha-struggle/resolve/main/v6/v6_mega_swa_u16k_u40k_fp16.pt) | [`cluster_7gpu_v6.yaml`](configs/cluster_7gpu_v6.yaml) |
| **`v3 Mega SWA`** | Milestone | 6L `d=256` Side-Split + 71-ckpt Plateau SWA | 15.4M (`7.7M×2`) | 4.96B | **`1,778.3`** | [`fp32` (62 MB)](https://huggingface.co/wdlctc/alpha-struggle/resolve/main/models/alpha_struggle_v3_mega_swa_u24000_u38000_fp32.pt) | [`fp16` (31 MB)](https://huggingface.co/wdlctc/alpha-struggle/resolve/main/models/alpha_struggle_v3_mega_swa_u24000_u38000_fp16.pt) | [`cluster_8gpu_v3.yaml`](configs/cluster_8gpu_v3.yaml) |

```bash
# One-line download for the v7 Champion model (FP32 166 MB)
mkdir -p runs/h100_v7
curl -L -o runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  https://huggingface.co/wdlctc/alpha-struggle/resolve/main/v7/v7_champion_swa_u36k_u40k_fp32.pt
```

---

## Architecture & Key Innovations

```mermaid
flowchart LR
    OBS["Public State (3,824d v2.3)"] --> FEAT["Entity Tokenizer (136 Tokens)<br/>1 Global · 6 Regions · 84 Countries<br/>5 Card Pools · 40 Salient/Legal Cards"]
    CT["Static Content Tables<br/>(map.json + cards.json)<br/>DEFCON & Event Prereqs"] --> FEAT
    BAYES["PublicCardBeliefTracker<br/>(4d Bayesian Card Counting<br/>Reshuffle & Turn 4/8 Era-Aware)"] --> FEAT
    FEAT --> SPLIT{"Side-Split Router<br/>(1.0x Inference FLOPs)"}
    SPLIT -->|"US Seat"| US["US Tower (20.69M)<br/>8L Pre-Norm Transformer<br/>d=384, 6H, ff=1536"]
    SPLIT -->|"USSR Seat"| USSR["USSR Tower (20.69M)<br/>8L Pre-Norm Transformer<br/>d=384, 6H, ff=1536"]
    US --> HEADS["Factored Macro / Micro Policy<br/>+ Per-Card Opp-Hand BCE Head"]
    USSR --> HEADS
    US --> CRITIC["Asymmetric Critic (Train-Only Priv Hand)<br/>HL-Gauss 128-Bin Value + Scalar Head"]
    USSR --> CRITIC
```

### AlphaStruggle `v7` vs DeepStruggle Default (`LadderNet A8/E9`)

| Dimension | DeepStruggle Default (`A8 / E9`) | AlphaStruggle `v7` (`41.4M` Side-Split) |
| :--- | :--- | :--- |
| **Backbone** | Flat grouped MLP (`~1.5M` shared / `~3.0M` side-split, no self-attention) | **Side-Split 8-Layer Pre-Norm Entity-Record Transformer** (`d=384, 8L, 6H, ff=1536`, `20.69M × 2 = 41.39M` params, `1.0×` inference FLOPs/decision) attending over **136 entity tokens** |
| **Domain Priors & Public Features** | Raw 3,824-float v2.3 observation | Learned entity IDs + static content projections + **10d/country tactical consequences & 14d/region summaries** + **4d Core DEFCON suicide/trap flags** + **4d Card Event prerequisite/cancelled status** |
| **Card Counting & Hidden Info** | Implicit in raw slot flags | **4d Strictly-Public Bayesian Card-Counting Tracker** (`alpha_struggle/card_tracker.py`: `p_opp_bayes`, `unseen_turns_norm`, `is_fresh_reshuffle`, `is_new_era_arrival`), aligned with C++ `reveal_both_hands()` reshuffle rules & Turn 4/8 era-transition held-card posteriors + **Per-Card Opponent-Hand BCE Head** (`[card_repr[c], glob_repr]`) |
| **Critic & Value Loss** | Symmetric scalar MSE critic | **Strict Asymmetric Actor-Critic** (Actor bit-for-bit invariant to opponent hand; Critic reads privileged opponent hand with `priv_dropout=0.1`) + **HL-Gauss 128-bin categorical distributional critic** |
| **Credit Assignment** | Single-timescale GAE | **Per-player zero-sum trajectories + Two-Timescale SMDP GAE** (AlphaDefect Eqs. 3–5: Macro card/mode chain `λ=0.95`, Micro placement chain cut & bootstrapped at next Macro; separate Macro/Micro advantage normalization & entropy) |
| **Optimization & Anti-Plateau** | Adam, constant/cosine LR, Turn-1 starts | **Muon (5-step Newton-Schulz on hidden 2D matrices) + Fused AdamW + EMA 0.999** + **Saved-State Mid/Late-War Practice (`[p(1-p)]³`, snapshotting exact public belief alongside `GameState`)** + 4× wider PFSP pool (`64` snapshots / `7,680` updates) + 4-stage LR halving + late-stage linear entropy annealing |
| **MLSys Throughput** | Standard PyTorch | Train-only `torch.compile` on `_forward_single` (`dynamic=True`, eager rollout/eval, identical `state_dict`), GPU-staged `RolloutBatch` with zero per-minibatch `.item()` syncs, lazy `GameState` capture (**`~33,000 dec/s` on 7× H100 for `v6`**, `2.09×` per-GPU speedup) |

---

## Quickstart

### 1. Clone, Build the C++20 Engine, & Run the Test Suite

```bash
git clone --recurse-submodules https://github.com/wdlctc/alpha-struggle.git
cd alpha-struggle
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
bash scripts/build_engine.sh                        # auto-applies macOS patch when needed
pytest -v tests/                                    # 124 unit & integration tests
```

### 2. Evaluate `v7 Champion` Against the External DeepStruggle Ladder

```bash
# Official 1,000-game unseen blind benchmark (200 paired games/rung, pure Greedy)
python scripts/eval_ladder.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --obs-features 4 \
  --rungs e8_300m e8_1b e8_13b_1539 e81_b6_1573 e9_20b_1636 \
  --seed-pairs 100 --seed-offset 888000 --batch-envs 100 --device cuda:0

# Optional: Closed-Loop IS-MCTS test-time search vs Greedy
python scripts/eval_model.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --opponent runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --search --sims 32 --beta 0.06 --seed-pairs 25 --device cuda:0
```

### 3. Reproduce Training

```bash
# Fast local smoke test (Apple Silicon MPS / CPU)
python scripts/train.py --config configs/smoke_local.yaml --run-dir runs/smoke

# Full AlphaStruggle v7 training from scratch on 7x H100 80GB
NPROC_PER_NODE=7 CONFIG=configs/cluster_7gpu_v7_scaled.yaml RUN_DIR=runs/alpha_struggle_h100_v7 \
  bash scripts/launch_cluster.sh

# Build late-stage FP64 SWA checkpoint (u=36,000..40,000)
python scripts/make_swa.py \
  --run-dir runs/alpha_struggle_h100_v7 \
  --min-update 36000 --max-update 40000 \
  --output runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt
```

---

## Live Broadcast Arena & Steam Driver

### 1. Built-in Deluxe World Map Broadcast Arena (`:8765`)
Watch live AI-vs-AI matches (`AlphaStruggle v7 1,860.7 Elo`, `v6`, `v3`, `IS-MCTS`, or DeepStruggle HF champions up to `Ames 20B`) with real-time US/USSR influence cubes, Critic win-probability curve, Top-5 policy bars, and both hands:

```bash
python scripts/live_arena.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --obs-features 4 --port 8765 --device auto
```

### 2. Cross-Platform Steam Pass & Play Vision Driver (`:8770`, macOS & Windows)
Drive a local offline Steam *Twilight Struggle* **Pass & Play** window using pure external screen perception (`mss` + `RapidOCR`) and mouse control (`pyautogui`), synchronized against an exact C++20 `ts_engine` shadow state:

```bash
pip install -e ".[vision]"
python scripts/steam_passplay.py \
  --checkpoint runs/h100_v7/v7_champion_swa_u36k_u40k_fp32.pt \
  --obs-features 4 --port 8770 --device auto
```

See [README_STEAM_STATUS.md](README_STEAM_STATUS.md) for the Windows 11 + WSL2 dual-environment setup guide.

### 3. Live Steam Self-Play Highlights (`AlphaStruggle v7 Champion SWA`)
Watch two autonomous `AlphaStruggle v7 Champion SWA` (`1,860.7 Elo`, zero search) agents play live online matches on the Steam *Twilight Struggle* client (`american bot` US vs `sovietunion_robot` USSR — including US's Turn-4 blitz, Turn-7 SEA Scoring walk-off, Turn-8 `-10 → +20 VP` comeback, and USSR's full Match 33 comeback from `28.4%` win prob & `US +8 VP`, flipping Italy `10/8 → 0/18` on a natural-6 Brush War, surviving `Star Wars → Voice of America`, and closing with Turn 9 `#100 Wargames`):

- **Unified Highlight Reel (2m09s, 1280×800 30fps MP4, 12.3 MB):** [`assets/alphastruggle_v7_highlights.mp4`](assets/alphastruggle_v7_highlights.mp4)
- **Full 9-Turn Match (2× Speed, YouTube):** [Twilight Struggle AI vs AI on Steam: 9-Turn Wargames Comeback! AlphaStruggle v7 (USSR POV, 2x)](https://youtu.be/ntYG5RA3dew)
- **Previous Full Matches (US POV, YouTube):** [8-Turn Comeback](https://youtu.be/AsMw444ci7c) • [First Full Match](https://youtu.be/Hhw8AxM9NTo)

---

## Repository Structure

```text
alpha-struggle/
├── alpha_struggle/
│   ├── card_tracker.py    # Strictly-public Bayesian card-counting tracker (reshuffle & Turn 4/8 era-aware)
│   ├── content_table.py   # Static entity tables (84 countries, 110 cards, DEFCON & event prereqs)
│   ├── features.py        # Observation parser + vectorized public tactical consequences
│   ├── model.py           # Side-Split Entity-Record Transformer, Candidate Scorer, Asymmetric Critic, HL-Gauss
│   ├── muon.py            # Muon (5-step Newton-Schulz) + Fused AdamW hybrid optimizer
│   ├── ema.py             # Exponential Moving Average (0.999) weight tracking
│   ├── pfsp.py            # Sliding-window PFSP historical opponent pool
│   ├── practice.py        # Saved-State Practice pool ([p(1-p)]^3) with GameState + belief snapshots
│   ├── env.py             # High-throughput vectorized self-play collector + Two-Timescale SMDP GAE
│   ├── ppo.py             # Asymmetric PPO learner with GPU-staged batches, bf16 AMP, & entropy annealing
│   ├── search.py          # No-SL Information-Set Tree Search (IS-MCTS + Sequential Halving + CRN)
│   ├── eval.py            # Paired-seed evaluation vs bots / checkpoints / IS-MCTS
│   ├── ladder.py          # Vectorized external Elo ladder against HF `mihaild/deepstruggle`
│   └── steam_bridge/      # Live Deluxe Map broadcast arena & cross-platform Steam Pass & Play driver
├── assets/                # Benchmark comparison & training progression figures
├── configs/               # Smoke, single-GPU, and multi-GPU H100 YAML configs (v1–v7)
├── scripts/               # Engine build, DDP training, SWA soup, ladder eval, live arena, Steam bridge
└── tests/                 # 124 unit & integration tests (zero-leakage, card belief, SMDP GAE, IS-MCTS)
```

---

## Citation & Acknowledgments

- Built on the C++20 *Twilight Struggle* simulation engine and public Elo ladder from **[`mihaild/DeepStruggle`](https://github.com/mihaild/DeepStruggle)**.
- Architecture and RL methodology adapted from **AlphaDefect** (`arXiv:2611.31076v2`).
- *Twilight Struggle* is a board game by Ananda Gupta and Jason Matthews, published by GMT Games.
- Released under the [MIT License](LICENSE).

```bibtex
@misc{alphastruggle2026,
  title  = {AlphaStruggle: Side-Split Entity Transformers and Public Bayesian Card Counting for Twilight Struggle},
  author = {AlphaStruggle Contributors},
  year   = {2026},
  url    = {https://github.com/wdlctc/alpha-struggle}
}
```
