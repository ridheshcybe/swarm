# Scale-Free, Comms-Robust Swarm Search (`ScaleFreeRoleMAPPO`)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-brightgreen.svg)](tests/)

An open-source multi-UAV search benchmark for disaster response and post-disaster triage, paired with a decentralized policy (**ScaleFreeRoleMAPPO**) evaluated across **50 unseen seeds** with paired bootstrap confidence intervals under finite-range delayed communications, RF interference zones, heterogeneous capabilities, sensor faults, and drone attrition.

**One-sentence claim:** *A single Voronoi-warm-started, detached-critic attention policy trained on 10 heterogeneous drones and $\le 128{\times}128$ grids zero-shot transfers to 5–50 drones and $256{\times}256$ maps while cutting time-to-target under degraded conditions and at scale by 16.4%–38.8% over decentralized frontier heuristics.*

> **Notes on scope:** This simulation-only technical report / preprint compares against decentralized frontier heuristics and internal ablations (external learned MARL baselines such as MAANS and ARiADNE are future work). On small nominal `96x96` runs, 95% CIs overlap (`162.2 [142.0, 185.1]` vs. `181.2 [166.9, 195.4]`) and completion is slightly lower (`95.3%` vs. `100%`). On degraded `96x96` runs, mean time improves by `43.4` steps (`[-73.8, -13.6]`) while completion is `86.7%` vs. `90.0%–92.0%` for the top heuristics. Soft capability-aligned roles are an auxiliary component (`fixed_roles` reaches `216.2` vs. `Full` `220.9` on stationary `N=10`).

---

## Key Features
- **Scale-Free Attention Policy (`ScaleFreeRoleNet`):** Parameter-shared actor using `EgoCNN(15x15)`, `SelfMLP(14)`, `NeighborGraphAttn` (variable neighbors, max 12 tokens), and `FrontierCrossAttn` (variable frontiers, max 24 tokens) so one network runs identically across any drone count or arena size (`64x64` to `256x256`).
- **Auxiliary Soft Role Bottleneck:** Temperature-annealed 3-role distribution (`scout`, `sweeper`, `relay`; $\tau: 1.0 \to 0.5$) regularized by state-role mutual information and hardware capability alignment (`role_mi_coef=0.05`, `cap_align_coef=0.05`); treated as a minor finding because `fixed_roles` achieves comparable performance on stationary fleets.
- **Detached-Critic Voronoi-Warm-Started MAPPO:** Initializes with behavioral cloning (64 episodes) + DAgger (16 episodes) on decentralized `VoronoiFrontier`, then fine-tunes with `critic_in.detach()` + Smooth-L1 critic stabilization so value estimation never wrecks spatial exploration features.
- **Realistic Degraded Comms & Attrition:** Finite range, independent packet drops, FIFO link delays, circular jamming zones that sever line-of-sight links, multi-hop relay tracking, heterogeneous profiles (`scout` r=4/speed=2, `sweeper` r=7/speed=1, `relay` r=5/1.65x comms), 10%–50% mid-mission kills, and stochastic sensor faults.
- **Five Purely Decentralized Baselines:** `RandomWalk`, `GreedyFrontier`, `DeconflictedFrontier`, `AuctionFrontier`, and `VoronoiFrontier`, operating strictly on each drone's local/gossiped belief grid.
- **50-Seed Paired Evaluation & Reproducibility:** YAML experiment configs, per-episode CSV logs, 15 trained checkpoints (`3 seeds x 5 variants`), 10,000-resample bootstrap 95% CIs, 6 publication plots, 3 demo videos (`nominal`, `jammed`, `drone_loss`), and a 4-page technical report / preprint (`paper/main.pdf`).

---

## Headline Results (50 Unseen Seeds, 95% Bootstrap CIs)

### Main Nominal & Degraded Benchmarks (`96x96`, `N=10`, `10` Targets)
| Scenario | Policy | Mean Time [95% CI] | Median | Reachable Cov % | Completion % |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Nominal | **LearnedMAPPO (Full, 3 seeds)** | **162.2** [142.0, 185.1] | **135.7** | 91.4% | 95.3% |
| Nominal | DeconflictedFrontier | 181.2 [166.9, 195.4] | 187.5 | 90.3% | 100.0% |
| Nominal | VoronoiFrontier | 186.3 [170.8, 202.5] | 186.0 | 91.1% | 100.0% |
| Nominal | AuctionFrontier | 188.4 [171.7, 206.3] | 189.0 | 90.4% | 100.0% |
| Degraded | Ablation_fixed_roles | 216.2 [190.9, 242.1] | 194.2 | 90.0% | 87.3% |
| Degraded | **LearnedMAPPO (Full, 3 seeds)** | **220.9** [197.5, 245.4] | **199.5** | **90.9%** | 86.7% |
| Degraded | DeconflictedFrontier | 264.3 [239.6, 290.4] | 242.0 | 91.6% | 90.0% |
| Degraded | Ablation_no_attention | 270.3 [243.1, 298.8] | 256.5 | 90.4% | 71.3% |
| Degraded | Ablation_no_comms | 271.3 [244.1, 299.1] | 253.7 | 87.5% | 69.3% |
| Degraded | VoronoiFrontier | 273.4 [248.4, 299.8] | 248.0 | 91.7% | 92.0% |
| Degraded | AuctionFrontier | 273.7 [246.8, 301.3] | 256.5 | 91.4% | 90.0% |
| Degraded | GreedyFrontier | 295.1 [263.6, 326.4] | 283.0 | 88.5% | 76.0% |
| Degraded | Ablation_no_warmstart | 317.8 [286.8, 347.6] | 321.8 | 85.3% | 53.3% |
| Degraded | RandomWalk | 450.0 [450.0, 450.0] | 450.0 | 46.8% | 0.0% |

Paired degraded difference (`LearnedMAPPO - Baseline`, 10k bootstrap CI): **-43.4** steps `[-73.8, -13.6]` vs. `DeconflictedFrontier`, **-52.4** `[-83.6, -21.4]` vs. `VoronoiFrontier`, **-52.8** `[-84.4, -20.4]` vs. `AuctionFrontier`, and **-74.2** `[-102.9, -45.0]` vs. `GreedyFrontier`.

### Zero-Shot Generalization (Single `N=10` Seed-42 Checkpoint, Mixed Degraded Terrain)
| Sweep | Config | LearnedMAPPO Time [95% CI] | Best Heuristic Time | `no_attention` Time | Done % (Ours / Heur) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Team (`128x128`) | `N=5` | **529.4** [510.4, 544.7] | 547.9 (Deconflicted) | 548.7 | **12.0%** / 2.0% |
| Team (`128x128`) | `N=10` | **378.9** [340.2, 417.5] | 454.3 (Deconflicted) | 477.2 | **74.0%** / 48.0% |
| Team (`128x128`) | `N=20` | **173.3** [153.8, 194.3] | 283.1 (Deconflicted) | 278.4 | **100.0%** / 92.0% |
| Team (`128x128`) | `N=35` | **84.6** [75.8, 93.4] | 128.2 (Deconflicted) | 147.4 | 100.0% / 100.0% |
| Team (`128x128`) | `N=50` | **62.8** [52.4, 75.0] | 75.4 (Auction) | 102.5 | 100.0% / 100.0% |
| Map (`N=20`) | `64x64` | **34.1** [29.8, 38.9] | 35.9 (Deconflicted) | — | 100.0% / 100.0% |
| Map (`N=20`) | `96x96` | **94.2** [80.4, 110.4] | 124.0 (Auction) | — | 100.0% / 100.0% |
| Map (`N=20`) | `128x128` | **173.3** [153.8, 194.3] | 283.1 (Deconflicted) | — | **100.0%** / 92.0% |
| Map (`N=20`) | `192x192` | **444.1** [400.4, 489.3] | 645.9 (Auction) | — | **88.0%** / 46.0% |
| Map (`N=20`) | `256x256` | **795.6** [751.0, 837.2] | 876.5 (Deconflicted) | — | **36.0%** / 10.0% |

---

## Visual Outputs & Technical Report
- **4-Page Technical Report / Preprint (Simulation Only, Unreviewed):** [`paper/main.pdf`](paper/main.pdf) (source: [`paper/main.tex`](paper/main.tex), BibTeX: [`paper/refs.bib`](paper/refs.bib))
- **Publication Plots (300 DPI):**
  - [`results/coverage_vs_time.png`](results/coverage_vs_time.png)
  - [`results/time_to_target_cdf.png`](results/time_to_target_cdf.png)
  - [`results/scaling_curve.png`](results/scaling_curve.png)
  - [`results/comms_loss_curve.png`](results/comms_loss_curve.png)
  - [`results/failure_curve.png`](results/failure_curve.png)
  - [`results/ablation_bars.png`](results/ablation_bars.png)
- **Demo Videos (`.mp4` and `.gif`):**
  - Nominal heterogeneous search: [`results/videos/demo_nominal.mp4`](results/videos/demo_nominal.mp4)
  - Heavy jamming & packet drops: [`results/videos/demo_jammed.mp4`](results/videos/demo_jammed.mp4)
  - Mid-mission drone kills & sensor faults: [`results/videos/demo_drone_loss.mp4`](results/videos/demo_drone_loss.mp4)

---

## Repository Structure
```text
swarm_search_v2/
├── configs/                 # YAML configs for training, ablations, sweeps, and demos
├── checkpoints/             # 15 trained checkpoints (5 variants x 3 seeds: 42, 43, 44)
├── paper/                   # IEEEtran LaTeX source, verified refs.bib, and compiled main.pdf
├── results/                 # Episode CSVs, summary_stats.json, PNG plots, and demo MP4/GIF clips
├── swarm_v2/                # Environment, comms, heterogeneity, baselines, MAPPO, eval, plots, render
│   └── policies/            # Decentralized baselines and ScaleFreeRoleNet MAPPO policy
├── tests/                   # Pytest unit & integration suite
├── reproduce.py             # One-command full reproduction runner
├── requirements.txt         # Python dependencies
└── LICENSE                  # MIT License
```

---

## Requirements & Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
Optional tools if you wish to re-render MP4s (`ffmpeg` on `PATH` or `imageio-ffmpeg` from `requirements.txt`) or recompile the LaTeX paper (`tectonic`).

### 2. One-Command Reproduce
```bash
# Fast smoke check (unit + training smoke + eval/plot pipeline)
python reproduce.py --quick

# Reproduce evaluations, plots, videos, and paper PDF from existing checkpoints/
python reproduce.py --skip-train

# Full end-to-end reproduction (trains all 15 checkpoints -> 50-seed evals -> plots -> videos -> PDF)
python reproduce.py
```

### 3. Run Individual Stages
```bash
python -m pytest tests/ -v
python -m swarm_v2.train --config configs/train_full.yaml --reuse-existing
python -m swarm_v2.evaluate --suite all --reuse-existing
python -m swarm_v2.plots --results-dir results
python -m swarm_v2.render --config configs/render_demos.yaml
tectonic paper/main.tex
```

---

## Pushing to GitHub
This repository is initialized on branch `main` with an MIT `LICENSE`. To publish to a new empty GitHub repository:
```bash
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## License
Released under the [MIT License](LICENSE).
