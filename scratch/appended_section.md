

---

# 7. Experimental Results & Evaluation (V2 Update — Levels 1–7, 8 Seeds: 42–49)

This section reports empirical results across **Levels 1 to 7** using 8 random seeds (42 to 49) under procedural map rotation. We evaluate **Tabular Q-Learning** versus **Hybrid Expected SARSA**, comparing Curriculum versus Separate training across Balanced, Dense, and Sparse rewards.

## 7.1 Experimental Setup

- **Levels Evaluated**: Levels 1–7 (N=8 seeds: 42..49).
- **Episode Budgets**: 1k (L1), 8k (L2), 10k (L3), 20k (L4), 100k each (L5–L7).
- **Procedural Map Rotation**: Layout rotates every 100 eps (L1), 150 eps (L2), 500 eps (L3), 200 eps (L4), and 5,000 eps (L5–L7). Each map rotation re-warms epsilon >= 0.25.
- **Training Modes**:
  - *Separate*: Fresh Q-table starting at epsilon = 1.0; on L4–L7 uses fixed reverse-spawn blocks (0.75, 0.50, 0.25).
  - *Curriculum*: Within-level self-imitation path replay of winning trajectories and performance-gated reverse spawns (0.80, 0.60, 0.40, 0.20 with epsilon reset).
- **Evaluation Protocol**:
  - *Canonical Trained Win Rate*: 50 greedy episodes on stage completion map.
  - *100-Seed Blind Generalization*: 100 held-out procedural map seeds (seeds 100 to 199).

# Mario RL Agent — Quantitative Evaluation Tables (Levels 1–7)

**Generated**: 2026-11-29 21:00:57 | **Evaluation Scope**: Levels 1–7 | **Seeds**: `8` (`seed42–seed49`)

---

## Table 1 — Overall Win Rates Across Levels 1–7

Shows Canonical Trained Win Rate (%) and 100-Seed Blind Evaluation Win Rate (%) as `Trained% ± SD% / Blind% ± SD%` across seeds 42..49. $\Delta$ represents Hybrid Expected minus Tabular.

| Level | Reward | Tabular Curr (Train / Blind) | Hybrid Curr (Train / Blind) | Δ Curr (Train) | Tabular Sep (Train / Blind) | Hybrid Sep (Train / Blind) | Δ Sep (Train) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Level 1 | Balanced | 87.5 ± 35.4% / 83.1 ± 34.1% | 100.0 ± 0.0% / 100.0 ± 0.0% | +12.5% | 100.0 ± 0.0% / 100.0 ± 0.0% | 100.0 ± 0.0% / 100.0 ± 0.0% | +0.0% |
| Level 1 | Dense | 87.5 ± 35.4% / 81.6 ± 36.9% | 100.0 ± 0.0% / 100.0 ± 0.0% | +12.5% | 100.0 ± 0.0% / 94.1 ± 11.4% | 100.0 ± 0.0% / 100.0 ± 0.0% | +0.0% |
| Level 1 | Sparse | 50.0 ± 53.5% / 37.8 ± 46.5% | 87.5 ± 35.4% / 75.8 ± 44.9% | +37.5% | 75.0 ± 46.3% / 53.1 ± 50.8% | 62.5 ± 51.8% / 51.0 ± 42.8% | -12.5% |
| Level 2 | Balanced | 25.0 ± 46.3% / 27.6 ± 20.0% | 12.5 ± 35.4% / 19.8 ± 21.2% | -12.5% | 75.0 ± 46.3% / 58.2 ± 28.1% | 37.5 ± 51.8% / 29.6 ± 38.0% | -37.5% |
| Level 2 | Dense | 0.0 ± 0.0% / 47.4 ± 26.2% | 12.5 ± 35.4% / 27.9 ± 29.1% | +12.5% | 37.5 ± 51.8% / 42.4 ± 28.6% | 25.0 ± 46.3% / 17.6 ± 23.1% | -12.5% |
| Level 2 | Sparse | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 3 | Balanced | 12.5 ± 35.4% / 13.6 ± 10.8% | 0.8 ± 2.1% / 7.4 ± 9.6% | -11.8% | 25.0 ± 46.3% / 25.9 ± 16.2% | 12.5 ± 35.4% / 10.6 ± 6.1% | -12.5% |
| Level 3 | Dense | 0.0 ± 0.0% / 16.8 ± 12.1% | 0.0 ± 0.0% / 6.6 ± 11.4% | +0.0% | 12.5 ± 35.4% / 18.9 ± 14.3% | 12.5 ± 35.4% / 6.6 ± 8.5% | +0.0% |
| Level 3 | Sparse | 0.0 ± 0.0% / 0.1 ± 0.3% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.1 ± 0.3% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 4 | Balanced | 0.0 ± 0.0% / 1.8 ± 1.6% | 0.0 ± 0.0% / 1.6 ± 2.0% | +0.0% | 0.0 ± 0.0% / 1.8 ± 1.7% | 0.0 ± 0.0% / 2.1 ± 2.0% | +0.0% |
| Level 4 | Dense | 0.0 ± 0.0% / 1.0 ± 1.4% | 0.0 ± 0.0% / 0.9 ± 1.2% | +0.0% | 0.0 ± 0.0% / 1.2 ± 1.0% | 0.0 ± 0.0% / 1.6 ± 1.1% | +0.0% |
| Level 4 | Sparse | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 5 | Balanced | 0.0 ± 0.0% / 0.2 ± 0.5% | 0.0 ± 0.0% / 0.4 ± 0.5% | +0.0% | 0.0 ± 0.0% / 0.1 ± 0.3% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 5 | Dense | 0.0 ± 0.0% / 0.2 ± 0.5% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.4 ± 0.5% | 0.0 ± 0.0% / 0.1 ± 0.3% | +0.0% |
| Level 5 | Sparse | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 6 | Balanced | 0.0 ± 0.0% / 1.0 ± 2.1% | 0.0 ± 0.0% / 1.2 ± 0.9% | +0.0% | 0.0 ± 0.0% / 1.1 ± 1.0% | 0.0 ± 0.0% / 1.1 ± 1.4% | +0.0% |
| Level 6 | Dense | 0.0 ± 0.0% / 0.4 ± 0.7% | 0.0 ± 0.0% / 0.1 ± 0.3% | +0.0% | 0.0 ± 0.0% / 0.4 ± 0.7% | 0.0 ± 0.0% / 0.5 ± 0.9% | +0.0% |
| Level 6 | Sparse | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 7 | Balanced | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 7 | Dense | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |
| Level 7 | Sparse | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | 0.0 ± 0.0% / 0.0 ± 0.0% | +0.0% |

---

## Table 2 — Sample Efficiency, Clear Steps & Trained Reward (Balanced Only, Levels 1–7)

Convergence rate ($k/8$), Clear Steps ($mean \pm SD$ over converging seeds; DNC = Did Not Converge), Trained Reward ($mean \pm SD$), and 100-Seed Blind Evaluation Avg Progress (%) under Balanced reward.

| Level | Agent & Mode | Conv. (k/8) | Steps to Clear | Trained Reward | Blind Avg Progress |
| :---: | :--- | :---: | :---: | :---: | :---: |
| Level 1 | Tabular Curriculum | 7/8 | 198.3 ± 41.8 | +868.0 ± 395.2 | 86.5 ± 33.0% |
| Level 1 | Tabular Separate | 8/8 | 199.4 ± 41.9 | +1007.3 ± 5.8 | 100.0 ± 0.0% |
| Level 1 | Hybrid Expected Curriculum | 8/8 | 198.6 ± 13.2 | +1002.2 ± 4.6 | 100.0 ± 0.0% |
| Level 1 | Hybrid Expected Separate | 8/8 | 207.0 ± 0.0 | +999.0 ± 0.8 | 100.0 ± 0.0% |
| Level 2 | Tabular Curriculum | 2/8 | 239.5 ± 7.8 | +620.2 ± 387.4 | 57.6 ± 13.7% |
| Level 2 | Tabular Separate | 6/8 | 245.5 ± 7.7 | +1006.0 ± 370.3 | 74.5 ± 20.3% |
| Level 2 | Hybrid Expected Curriculum | 1/8 | 236.0 ± 0.0 | +464.7 ± 329.0 | 47.6 ± 17.9% |
| Level 2 | Hybrid Expected Separate | 3/8 | 228.7 ± 1.5 | +736.0 ± 403.6 | 52.7 ± 28.7% |
| Level 3 | Tabular Curriculum | 1/8 | 389.0 ± 0.0 | +536.3 ± 385.0 | 44.9 ± 10.4% |
| Level 3 | Tabular Separate | 2/8 | 325.5 ± 14.8 | +729.8 ± 426.1 | 53.7 ± 15.8% |
| Level 3 | Hybrid Expected Curriculum | 1/8 | 334.7 ± 0.0 | +485.8 ± 176.1 | 35.0 ± 11.3% |
| Level 3 | Hybrid Expected Separate | 1/8 | 361.0 ± 0.0 | +606.7 ± 355.7 | 38.8 ± 8.5% |
| Level 4 | Tabular Curriculum | 0/8 | DNC | +699.0 ± 337.8 | 32.9 ± 4.2% |
| Level 4 | Tabular Separate | 0/8 | DNC | +655.2 ± 459.0 | 30.4 ± 6.9% |
| Level 4 | Hybrid Expected Curriculum | 0/8 | DNC | +688.6 ± 358.6 | 29.5 ± 6.0% |
| Level 4 | Hybrid Expected Separate | 0/8 | DNC | +664.2 ± 194.2 | 29.9 ± 4.7% |
| Level 5 | Tabular Curriculum | 0/8 | DNC | +370.4 ± 182.7 | 22.7 ± 1.3% |
| Level 5 | Tabular Separate | 0/8 | DNC | +237.4 ± 86.2 | 23.5 ± 2.2% |
| Level 5 | Hybrid Expected Curriculum | 0/8 | DNC | +310.8 ± 90.4 | 23.8 ± 1.5% |
| Level 5 | Hybrid Expected Separate | 0/8 | DNC | +257.1 ± 73.8 | 23.5 ± 1.7% |
| Level 6 | Tabular Curriculum | 0/8 | DNC | +364.7 ± 225.1 | 26.7 ± 4.6% |
| Level 6 | Tabular Separate | 0/8 | DNC | +324.2 ± 324.8 | 27.8 ± 2.7% |
| Level 6 | Hybrid Expected Curriculum | 0/8 | DNC | +388.8 ± 123.1 | 26.4 ± 1.8% |
| Level 6 | Hybrid Expected Separate | 0/8 | DNC | +342.7 ± 229.3 | 28.1 ± 2.8% |
| Level 7 | Tabular Curriculum | 0/8 | DNC | +468.2 ± 176.1 | 14.6 ± 1.7% |
| Level 7 | Tabular Separate | 0/8 | DNC | +481.6 ± 165.8 | 13.7 ± 1.2% |
| Level 7 | Hybrid Expected Curriculum | 0/8 | DNC | +613.6 ± 353.5 | 15.1 ± 2.5% |
| Level 7 | Hybrid Expected Separate | 0/8 | DNC | +347.9 ± 170.2 | 15.0 ± 1.5% |

---

## Table 3 — Discovered State Counts Across Levels 1–7

Discovered state counts ($mean \pm SD$) across all 7 stages and 3 reward profiles. Demonstrates the state-space explosion from 1D linear tracks to high-dimensional obstacle courses.

| Level | Reward | Tabular Curriculum | Hybrid Curriculum | Tabular Separate | Hybrid Separate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Level 1 | Balanced | 123 ± 2 | 118 ± 3 | 123 ± 2 | 119 ± 2 |
| Level 1 | Dense | 124 ± 2 | 119 ± 2 | 123 ± 2 | 117 ± 2 |
| Level 1 | Sparse | 125 ± 2 | 123 ± 3 | 126 ± 2 | 125 ± 2 |
| Level 2 | Balanced | 243 ± 4 | 239 ± 4 | 239 ± 3 | 237 ± 3 |
| Level 2 | Dense | 240 ± 5 | 234 ± 4 | 239 ± 5 | 229 ± 3 |
| Level 2 | Sparse | 234 ± 5 | 227 ± 9 | 234 ± 5 | 227 ± 9 |
| Level 3 | Balanced | 633 ± 20 | 616 ± 22 | 642 ± 22 | 634 ± 18 |
| Level 3 | Dense | 622 ± 22 | 593 ± 22 | 626 ± 15 | 604 ± 18 |
| Level 3 | Sparse | 461 ± 43 | 395 ± 32 | 461 ± 43 | 395 ± 32 |
| Level 4 | Balanced | 2,740 ± 129 | 2,717 ± 123 | 2,748 ± 135 | 2,718 ± 142 |
| Level 4 | Dense | 2,560 ± 91 | 2,452 ± 75 | 2,570 ± 141 | 2,472 ± 108 |
| Level 4 | Sparse | 2,940 ± 171 | 2,992 ± 183 | 3,001 ± 123 | 3,108 ± 113 |
| Level 5 | Balanced | 10,522 ± 183 | 10,475 ± 472 | 11,236 ± 403 | 11,232 ± 478 |
| Level 5 | Dense | 8,978 ± 819 | 9,012 ± 420 | 9,883 ± 353 | 9,149 ± 406 |
| Level 5 | Sparse | 16,819 ± 1,541 | 17,138 ± 1,504 | 17,798 ± 894 | 17,850 ± 891 |
| Level 6 | Balanced | 6,897 ± 457 | 6,535 ± 247 | 6,169 ± 300 | 5,948 ± 319 |
| Level 6 | Dense | 6,324 ± 270 | 5,778 ± 494 | 5,546 ± 212 | 5,363 ± 307 |
| Level 6 | Sparse | 8,376 ± 1,042 | 7,431 ± 847 | 8,051 ± 1,127 | 7,479 ± 1,193 |
| Level 7 | Balanced | 10,509 ± 830 | 10,536 ± 745 | 10,252 ± 621 | 10,264 ± 641 |
| Level 7 | Dense | 9,178 ± 581 | 8,840 ± 437 | 8,752 ± 692 | 0 ± 0 |
| Level 7 | Sparse | 11,106 ± 3,442 | 9,124 ± 3,017 | 11,654 ± 2,131 | 1,405 ± 593 |

---

## Table 4 — 100-Seed Blind Evaluation Generalization Benchmark

Evaluates policies with fixed greedy evaluation across 100 unseen procedural map seeds ($mean \pm SD$ win rate % / mean avg progress %).

| Level | Reward | Tabular Curr (WR / Prog) | Hybrid Curr (WR / Prog) | Tabular Sep (WR / Prog) | Hybrid Sep (WR / Prog) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Level 1 | Balanced | 83.1±34.1% / 86.5±33.0% | 100.0±0.0% / 100.0±0.0% | 100.0±0.0% / 100.0±0.0% | 100.0±0.0% / 100.0±0.0% |
| Level 1 | Dense | 81.6±36.9% / 85.5±33.4% | 100.0±0.0% / 100.0±0.0% | 94.1±11.4% / 98.2±3.5% | 100.0±0.0% / 100.0±0.0% |
| Level 1 | Sparse | 37.8±46.5% / 48.3±47.5% | 75.8±44.9% / 88.5±21.6% | 53.1±50.8% / 65.7±40.6% | 51.0±42.8% / 63.3±42.1% |
| Level 2 | Balanced | 27.6±20.0% / 57.6±13.7% | 19.8±21.2% / 47.6±17.9% | 58.2±28.1% / 74.5±20.3% | 29.6±38.0% / 52.7±28.7% |
| Level 2 | Dense | 47.4±26.2% / 69.6±18.8% | 27.9±29.1% / 54.5±21.5% | 42.4±28.6% / 63.2±20.8% | 17.6±23.1% / 45.5±19.6% |
| Level 2 | Sparse | 0.0±0.0% / 15.7±0.1% | 0.0±0.0% / 0.1±0.1% | 0.0±0.0% / 15.7±0.1% | 0.0±0.0% / 0.1±0.1% |
| Level 3 | Balanced | 13.6±10.8% / 44.9±10.4% | 7.4±9.6% / 35.0±11.3% | 25.9±16.2% / 53.7±15.8% | 10.6±6.1% / 38.8±8.5% |
| Level 3 | Dense | 16.8±12.1% / 46.6±11.9% | 6.6±11.4% / 34.4±11.3% | 18.9±14.3% / 48.4±15.6% | 6.6±8.5% / 34.5±8.9% |
| Level 3 | Sparse | 0.1±0.3% / 8.4±6.4% | 0.0±0.0% / 2.9±5.4% | 0.1±0.3% / 8.4±6.4% | 0.0±0.0% / 2.9±5.4% |
| Level 4 | Balanced | 1.8±1.6% / 32.9±4.2% | 1.6±2.0% / 29.5±6.0% | 1.8±1.7% / 30.4±6.9% | 2.1±2.0% / 29.9±4.7% |
| Level 4 | Dense | 1.0±1.4% / 28.0±6.1% | 0.9±1.2% / 26.4±5.3% | 1.2±1.0% / 27.0±4.7% | 1.6±1.1% / 29.9±4.0% |
| Level 4 | Sparse | 0.0±0.0% / 9.1±4.9% | 0.0±0.0% / 0.0±0.1% | 0.0±0.0% / 9.5±6.8% | 0.0±0.0% / 1.9±3.5% |
| Level 5 | Balanced | 0.2±0.5% / 22.7±1.3% | 0.4±0.5% / 23.8±1.5% | 0.1±0.3% / 23.5±2.2% | 0.0±0.0% / 23.5±1.7% |
| Level 5 | Dense | 0.2±0.5% / 21.9±2.0% | 0.0±0.0% / 22.7±2.4% | 0.4±0.5% / 21.7±1.9% | 0.1±0.3% / 22.1±1.1% |
| Level 5 | Sparse | 0.0±0.0% / 8.1±5.4% | 0.0±0.0% / 1.1±3.2% | 0.0±0.0% / 6.2±5.6% | 0.0±0.0% / 0.0±0.1% |
| Level 6 | Balanced | 1.0±2.1% / 26.7±4.6% | 1.2±0.9% / 26.4±1.8% | 1.1±1.0% / 27.8±2.7% | 1.1±1.4% / 28.1±2.8% |
| Level 6 | Dense | 0.4±0.7% / 26.1±1.6% | 0.1±0.3% / 24.3±2.2% | 0.4±0.7% / 25.3±3.0% | 0.5±0.9% / 25.9±2.7% |
| Level 6 | Sparse | 0.0±0.0% / 11.3±4.8% | 0.0±0.0% / 3.5±6.6% | 0.0±0.0% / 8.6±5.2% | 0.0±0.0% / 3.5±6.6% |
| Level 7 | Balanced | 0.0±0.0% / 14.6±1.7% | 0.0±0.0% / 15.1±2.5% | 0.0±0.0% / 13.7±1.2% | 0.0±0.0% / 15.0±1.5% |
| Level 7 | Dense | 0.0±0.0% / 15.2±1.5% | 0.0±0.0% / 14.2±1.8% | 0.0±0.0% / 14.7±1.2% | 0.0±0.0% / 0.0±0.0% |
| Level 7 | Sparse | 0.0±0.0% / 0.0±0.0% | 0.0±0.0% / 0.0±0.0% | 0.0±0.0% / 0.0±0.0% | 0.0±0.0% / 0.0±0.0% |


## 7.5 Why Hard Levels Fail & Four Structural Bottlenecks

1. **Dual Counter-Rotating Laser Scissors & Cascading Fire Pits (Level 4)**:
   - At x=1200 and x=1320, two LaserGhosts rotate in opposite directions (+/- 0.045 rad/tick). The discretizer's laser_bin (4 values) records only the single nearest laser, creating perceptual aliasing that blinds the agent to the second beam's crossfire.
   - Pits 2 & 3 are separated by a narrow 60px island at x=980. Because pit_dist_bin tracks only the immediate pit ahead without chained lookahead, forward momentum from clearing Pit 2 regularly throws the agent directly into Pit 3.
2. **Compound Vertical Choke Points & State-Space Explosion (Level 5)**:
   - 8 sky Wisp Maidens rain spectral projectiles while 5 ground LaserGhosts sweep 360° beams. Evading ground fire forces Mario to jump, but jumping launches him directly into overhead projectiles. Contradictory survival actions project onto the exact same discrete state.
   - Discovered states explode to 8,978 to 17,850 states. With zero function approximation, state visits in the long tail receive fewer than 5 updates under 5,000-episode map rotations, preventing convergence.
3. **Unrepresented Aerial Platforms & Dual Ambushes (Level 7)**:
   - Precision leaps are required onto floating stone platforms situated between hellfire chasms (x=1270, x=1980) alongside Jiangshi and Corpse Demon ambushes.
   - The 15-tuple discretizer contains no platform elevation, platform width, or landing coordinate features, making aerial trajectory timing unlearnable.
4. **Distribution Shift from Reverse Spawns & Procedural Rotations (Levels 4 & 6)**:
   - On Level 6 Separate, agents achieve 80%–100% win rates during the first 18k episodes (spawning at 75% of the goal distance), but fail completely when required to traverse the full level from x=50 due to distribution shift.
   - On Level 4, 200-episode rotations keep epsilon elevated around 0.24, preventing convergence on fine-grained laser timings.
