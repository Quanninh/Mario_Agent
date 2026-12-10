# Section 7: Experimental Results & Evaluation
This section reports the test results for our agents across Levels 1–7. We compare two learning algorithms, two training modes, and three reward settings, and then look at sample efficiency, failure causes, and how well the saved agents work on new maps.
## 7.1 Setup
We run all experiments on Levels 1–7 of *Hoá's Midnight Escape*. (The training script ran Levels 1–8 sequentially, and this evaluation focuses on the 7 core levels.) Each level runs for 10,000 episodes, giving 70,000 episodes across Levels 1–7. Every setting is repeated with 8 independent random seeds (42 to 49), which control both the agent and the environment.
We compare two agents: **Tabular Q-Learning** (which updates with the max next Q-value) and **Hybrid Expected SARSA** (which weights the next Q-values by the $`\epsilon`$-greedy policy). Both agents are tested in two training modes:
- **Curriculum**: One Q-table starts on Level 1 and keeps training from Level 1 through Level 7. When entering a new level, exploration $`\epsilon`$ re-warms to at least $`0.30`$ on Levels 2–3 and $`0.35`$ on Levels 4–7. To reduce forgetting, after Level 1 the trainer also runs background replay episodes on earlier levels in round-robin order (configured with `replay_ratio = 0.35`, implemented in `training/trainer.py` as a $`\max(0.35, 0.5) = 0.50`$ chance per episode of one greedy replay on a prior level, alongside replay of up to 5 stored winning paths).
- **Separate**: A fresh Q-table starts from scratch on each level with $`\epsilon = 1.0`$, without carry-over or prior-level replay.
We also test three reward functions: **Balanced** (our main shaped reward with forward/backward progress, item bonuses, hazard-timing guidance, and strong death/timeout penalties), **Dense** (goal-distance progress shaping with weaker penalties and no hazard-timing terms), and **Sparse** (only terminal goal/death signals and item bonuses).
For Levels 4–7, `training/trainer.py` uses a reverse-spawn schedule so the agent first practices closer to the goal and then moves back toward the start. In Curriculum mode, spawns step backward through fractions $`(0.80, 0.60, 0.40, 0.20)`$ of the goal distance before reaching the normal start, advancing when the agent passes a greedy check every 25 episodes or hits 1,428 episodes in a segment (with $`\epsilon`$ reset to $`0.30`$ or $`0.25`$ and decay $`0.985`$ during reverse segments). In Separate mode, spawns follow fixed blocks of the 10,000 episodes: $`0.75`$ of goal distance for episodes 1–1,800 (1.8k), $`0.50`$ for 1,801–3,600 (3.6k), $`0.25`$ for 3,601–5,400 (5.4k), and the normal start for 5,401–10,000, without re-warming $`\epsilon`$ between blocks.
**Hyperparameters (Levels 1–7, Seeds 42–49):**
<table header-row="true">
<tr>
<td>Setting</td>
<td>Value</td>
</tr>
<tr>
<td>Episodes per level</td>
<td>10,000 (70,000 for Levels 1–7)</td>
</tr>
<tr>
<td>Learning rate ($`\alpha`$)</td>
<td>Linear decay $`0.10 \to 0.005`$ per level</td>
</tr>
<tr>
<td>Discount factor ($`\gamma`$)</td>
<td>0.99</td>
</tr>
<tr>
<td>Exploration ($`\epsilon`$)</td>
<td>$`1.0 \to 0.01`$, decay 0.999 per episode</td>
</tr>
<tr>
<td>Curriculum re-warm $`\epsilon`$</td>
<td>0.30 (Levels 2–3), 0.35 (Levels 4–7)</td>
</tr>
<tr>
<td>Replay ratio</td>
<td>0.35 (effective 0.50 greedy prior-level replay)</td>
</tr>
<tr>
<td>Action repeat</td>
<td>1</td>
</tr>
</table>
To avoid mixing metrics, we define our four evaluation numbers clearly:
1. **Train100**: Mean win rate over the last 100 training episodes of a level (episodes 9,901–10,000), averaged across the 8 seeds (mean ± SD). Exploration is near $`\epsilon = 0.01`$ here.
2. **Greedy50**: Mean win rate over 50 pure greedy episodes ($`\epsilon = 0.0`$) run right after each level ends, averaged across the 8 seeds.
3. **All-10k Training Outcomes** (Section 7.5): Outcome shares (win, timeout, pit death, and hazard/entity death) averaged across all 10,000 training episodes of a level.
4. **1,000-Episode Procedural Test** (Section 7.6): Blind greedy evaluation ($`\epsilon = 0.0`$) of each saved best per-level checkpoint across 1,000 newly generated procedural maps per level.
---
## 7.2 Overall Results & Reward Choice
Table 1 gives the full scoreboard across all 7 levels, 2 agents, 2 training modes, and 3 rewards, and Fig. 1 plots the smoothed episode returns over training.
**Table 1 — Final Train100 and Greedy50 Win Rates (Mean ± SD across 8 seeds, Levels 1–7). **$`\Delta`$** equals Hybrid minus Tabular on Train100.**
<table header-row="true">
<tr>
<td>Level</td>
<td>Reward</td>
<td>Tabular Curr (Train100 / Greedy50)</td>
<td>Hybrid Curr (Train100 / Greedy50)</td>
<td>Δ Curr (Train100)</td>
<td>Tabular Sep (Train100 / Greedy50)</td>
<td>Hybrid Sep (Train100 / Greedy50)</td>
<td>Δ Sep (Train100)</td>
</tr>
<tr>
<td>Level 1</td>
<td>Balanced</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>+0.0%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 1</td>
<td>Dense</td>
<td>100.0 ± 0.0% / 87.5 ± 35.4%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>+0.0%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 1</td>
<td>Sparse</td>
<td>99.0 ± 2.1% / 62.5 ± 51.8%</td>
<td>87.5 ± 19.5% / 50.0 ± 53.5%</td>
<td>-11.5%</td>
<td>99.2 ± 2.1% / 87.5 ± 35.4%</td>
<td>100.0 ± 0.0% / 100.0 ± 0.0%</td>
<td>+0.8%</td>
</tr>
<tr>
<td>Level 2</td>
<td>Balanced</td>
<td>90.8 ± 5.5% / 100.0 ± 0.0%</td>
<td>60.6 ± 41.7% / 62.5 ± 51.8%</td>
<td>-30.1%</td>
<td>82.1 ± 26.9% / 75.0 ± 46.3%</td>
<td>95.4 ± 5.4% / 100.0 ± 0.0%</td>
<td>+13.2%</td>
</tr>
<tr>
<td>Level 2</td>
<td>Dense</td>
<td>41.8 ± 36.4% / 53.8 ± 50.4%</td>
<td>55.0 ± 41.8% / 50.0 ± 53.5%</td>
<td>+13.2%</td>
<td>86.5 ± 9.3% / 100.0 ± 0.0%</td>
<td>59.9 ± 42.4% / 62.5 ± 51.8%</td>
<td>-26.6%</td>
</tr>
<tr>
<td>Level 2</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 3</td>
<td>Balanced</td>
<td>69.6 ± 30.1% / 75.0 ± 46.3%</td>
<td>26.0 ± 32.9% / 25.0 ± 46.3%</td>
<td>-43.6%</td>
<td>80.5 ± 7.5% / 100.0 ± 0.0%</td>
<td>67.6 ± 27.4% / 87.5 ± 35.4%</td>
<td>-12.9%</td>
</tr>
<tr>
<td>Level 3</td>
<td>Dense</td>
<td>14.6 ± 30.9% / 12.5 ± 35.4%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>-14.6%</td>
<td>16.5 ± 25.4% / 25.0 ± 46.3%</td>
<td>60.8 ± 34.9% / 75.0 ± 46.3%</td>
<td>+44.2%</td>
</tr>
<tr>
<td>Level 3</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 4</td>
<td>Balanced</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>2.9 ± 8.1% / 12.5 ± 35.4%</td>
<td>19.6 ± 19.0% / 37.5 ± 51.8%</td>
<td>+16.8%</td>
</tr>
<tr>
<td>Level 4</td>
<td>Dense</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 4</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 5</td>
<td>Balanced</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 5</td>
<td>Dense</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 5</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 6</td>
<td>Balanced</td>
<td>21.2 ± 27.0% / 25.0 ± 46.3%</td>
<td>7.8 ± 21.9% / 12.5 ± 35.4%</td>
<td>-13.5%</td>
<td>30.8 ± 27.9% / 50.0 ± 53.5%</td>
<td>11.2 ± 15.7% / 12.5 ± 35.4%</td>
<td>-19.5%</td>
</tr>
<tr>
<td>Level 6</td>
<td>Dense</td>
<td>0.2 ± 0.5% / 0.0 ± 0.0%</td>
<td>0.8 ± 1.8% / 0.0 ± 0.0%</td>
<td>+0.5%</td>
<td>1.5 ± 4.2% / 0.0 ± 0.0%</td>
<td>0.9 ± 2.5% / 0.0 ± 0.0%</td>
<td>-0.6%</td>
</tr>
<tr>
<td>Level 6</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 7</td>
<td>Balanced</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 7</td>
<td>Dense</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
<tr>
<td>Level 7</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>0.0 ± 0.0% / 0.0 ± 0.0%</td>
<td>+0.0%</td>
</tr>
</table>
> **Figure 1 (****`figures/fig1_reward_trajectories.pdf`****)**: 100-episode rolling reward trajectories (mean ± 1 SD across 8 seeds) for Sparse (top), Balanced (middle), and Dense (bottom) rewards under Curriculum (left) and Separate (right) training across Levels 1–7.
Comparing the three reward settings shows a clear pattern:
- **Sparse fails after Level 1.** On Level 1, agents still reach 87.5%–100.0% Train100 win rates (50.0%–100.0% Greedy50). From Level 2 to Level 7, every agent and mode ends at 0.0 ± 0.0%. Without step-by-step reward feedback, random exploration rarely finishes a full stage. In Fig. 1 (top row), Sparse returns on Levels 4–7 briefly rise near 0–10 during reverse-spawn segments close to the goal, but drop back once the spawn shifts to the normal start.
- **Dense encourages rushing and fails on Levels 4–7.** Dense gives +1.2 per pixel decrease in goal distance, with a smaller death penalty (-60.0) and no hazard-timing penalties. It learns Level 1 (100.0% Train100) and gets moderate results on Level 2 (41.8%–86.5% Train100) and Level 3 (0.0%–60.8%), though usually worse than Balanced. On Levels 4–7, Dense gets 0.0% on Levels 4, 5, and 7, and at most 1.5% Train100 (0.0% Greedy50) on Level 6. Even when Dense shows high return curves in Fig. 1 (around +500 to +1,300), the agent is only collecting forward-movement points before running into hazards.
- **Balanced is the best reward choice.** Balanced wins 100.0% on Level 1, up to 95.4% Train100 (100.0% Greedy50) on Level 2, and up to 80.5% Train100 (100.0% Greedy50) on Level 3. It is also the only reward that wins on Level 4 (19.6% Train100 / 37.5% Greedy50 for Hybrid Separate) and gets solid wins on Level 6 (30.8% Train100 / 50.0% Greedy50 for Tabular Separate). For this reason, we keep Reward fixed to **Balanced** in Sections 7.3–7.5.
---
## 7.3 Curriculum vs. Separate & Agent Comparison
With Reward fixed to **Balanced**, Fig. 2 shows the full 7-level rolling win-rate curves for both agents and training modes, and Fig. 3 zooms in on Levels 3, 4, and 6.
> **Figure 2 (****`figures/fig2_balanced_overview.pdf`****)**: Balanced-reward 100-episode rolling win rate (mean ± 1 SD) and exploration rate $`\epsilon`$ across Levels 1–7 for Curriculum Transfer (top) and Separate Training (bottom).
> **Figure 3 (****`figures/fig3_spotlight_l3_l4_l6.pdf`****)**: Within-level rolling win rate on Levels 3, 4, and 6 under Balanced reward for Curriculum Transfer (top) and Separate Training (bottom).
Across the two agents, neither wins everywhere. Both reach 100.0 ± 0.0% on Level 1. On Level 2, Tabular beats Hybrid in Curriculum (90.8 ± 5.5% vs. 60.6 ± 41.7% Train100; 100.0% vs. 62.5% Greedy50), while Hybrid beats Tabular in Separate (95.4 ± 5.4% vs. 82.1 ± 26.9% Train100; 100.0% vs. 75.0% Greedy50). On Level 3 and Level 6, Tabular outperforms Hybrid in both modes: on Level 3, Tabular reaches 69.6% (Curriculum) and 80.5% (Separate) vs. 26.0% and 67.6% for Hybrid; on Level 6, Tabular reaches 21.2% (Curriculum) and 30.8% (Separate) vs. 7.8% and 11.2% for Hybrid. On Level 4, however, Hybrid Separate outperforms Tabular Separate (19.6 ± 19.0% vs. 2.9 ± 8.1% Train100; 37.5% vs. 12.5% Greedy50) because Expected SARSA lowers the value of states where random exploratory steps near moving hazards can kill the agent.
One surprising result is that **Separate training beats Curriculum transfer on Levels 3, 4, and 6**:
- **Level 3**: Tabular Separate gets 80.5% Train100 (100.0% Greedy50) vs. 69.6% (75.0%) for Tabular Curriculum; Hybrid Separate gets 67.6% (87.5%) vs. 26.0% (25.0%) for Hybrid Curriculum. In Fig. 3 (left column), Curriculum starts climbing earlier because it already knows basic jumping from Levels 1–2, but Separate starts from $`\epsilon = 1.0`$, explores more broadly, and settles at a higher win rate with lower variance across seeds.
- **Level 4**: Both Curriculum agents end at 0.0 ± 0.0%, while Separate reaches 19.6% (Hybrid) and 2.9% (Tabular) Train100. In Curriculum mode, $`\epsilon`$ only re-warms to 0.35 (and decays quickly at 0.985 during reverse spawns), while the 50% round-robin replay of Levels 1–3 keeps pulling shared Q-values back toward simpler levels that lack dynamic hazards.
- **Level 6**: Tabular Separate gets 30.8% Train100 (50.0% Greedy50) vs. 21.2% (25.0%) in Curriculum, and Hybrid Separate gets 11.2% vs. 7.8% in Curriculum.
On Level 6 Separate (Fig. 3, bottom right), both agents show two sharp drops around episodes 1,800 (1.8k) and 5,400 (5.4k). This comes directly from the fixed reverse-spawn schedule in `training/trainer.py`. For episodes 1–1,800 ($`\le 18\%`$ of 10,000), the agent spawns at 0.75 of the goal distance, so it quickly learns the short final section and reaches about 60% rolling win rate. At episode 1,801, the spawn jumps back to 0.50 of the goal distance while $`\epsilon`$ has already decayed to about 0.165, causing an immediate drop to 0%. The agents recover through the 0.50 and 0.25 blocks (with a smaller dip around 3.6k), climbing above 40% before episode 5,400. At episode 5,401, the spawn switches to the true level start. By then $`\epsilon`$ has already reached its 0.01 floor, and because Separate mode does not re-warm $`\epsilon`$ on spawn shifts, the win rate drops sharply again before slowly recovering to 30.8% (Tabular) and 11.2% (Hybrid).
---
## 7.4 Sample Efficiency
Holding Reward fixed to **Balanced**, Table 2 and Fig. 4 compare how fast the agents reach an 80.0% 100-episode rolling win rate and how many simulator steps they spend across Levels 1–7. We separate *Adaptation Steps* (steps inside the current level up to 80% WR), *Pre-Training Steps* (steps spent on earlier levels in Curriculum mode), *Global Steps* (Pre-Training + Adaptation for converging seeds), and *Total Stage Steps* (all steps across the full 10,000-episode stage).
**Table 2 — Sample Efficiency & Total Compute Cost (Balanced Only, Levels 1–7). Ep to 80% WR, Adaptation, Pre-Training, and Global Steps average over the k/8 converging seeds; Total Stage Steps averages over all 8 seeds. DNC = Did Not Converge.**
<table header-row="true">
<tr>
<td>Level</td>
<td>Agent & Mode</td>
<td>Conv. (k/N)</td>
<td>Ep to 80% WR</td>
<td>Adaptation Steps</td>
<td>Pre-Training Steps</td>
<td>Global Steps to 80% WR</td>
<td>Total Stage Steps</td>
</tr>
<tr>
<td>Level 1</td>
<td>Tabular Curriculum</td>
<td>8/8</td>
<td>165.8 ± 8.6</td>
<td>122,356 ± 5,963</td>
<td>0 ± 0</td>
<td>122,356 ± 5,963</td>
<td>2,050,584 ± 19,218</td>
</tr>
<tr>
<td>Level 1</td>
<td>Tabular Separate</td>
<td>8/8</td>
<td>176.6 ± 7.5</td>
<td>131,197 ± 5,302</td>
<td>0</td>
<td>131,197 ± 5,302</td>
<td>2,163,960 ± 14,177</td>
</tr>
<tr>
<td>Level 1</td>
<td>Hybrid Expected Curriculum</td>
<td>8/8</td>
<td>160.9 ± 7.9</td>
<td>118,493 ± 5,660</td>
<td>0 ± 0</td>
<td>118,493 ± 5,660</td>
<td>2,348,493 ± 53,081</td>
</tr>
<tr>
<td>Level 1</td>
<td>Hybrid Expected Separate</td>
<td>8/8</td>
<td>156.5 ± 8.9</td>
<td>115,373 ± 6,380</td>
<td>0</td>
<td>115,373 ± 6,380</td>
<td>2,398,197 ± 3,466</td>
</tr>
<tr>
<td>Level 2</td>
<td>Tabular Curriculum</td>
<td>8/8</td>
<td>3,039.9 ± 284.1</td>
<td>630,189 ± 73,589</td>
<td>2,050,584 ± 19,218</td>
<td>2,680,773 ± 68,334</td>
<td>2,383,546 ± 76,340</td>
</tr>
<tr>
<td>Level 2</td>
<td>Tabular Separate</td>
<td>8/8</td>
<td>3,262.6 ± 456.8</td>
<td>900,836 ± 137,296</td>
<td>0</td>
<td>900,836 ± 137,296</td>
<td>2,917,696 ± 105,929</td>
</tr>
<tr>
<td>Level 2</td>
<td>Hybrid Expected Curriculum</td>
<td>8/8</td>
<td>3,595.8 ± 1,332.6</td>
<td>746,716 ± 154,209</td>
<td>2,348,493 ± 53,081</td>
<td>3,095,208 ± 167,652</td>
<td>2,412,382 ± 208,318</td>
</tr>
<tr>
<td>Level 2</td>
<td>Hybrid Expected Separate</td>
<td>8/8</td>
<td>3,410.5 ± 585.3</td>
<td>970,581 ± 190,875</td>
<td>0</td>
<td>970,581 ± 190,875</td>
<td>2,912,790 ± 146,503</td>
</tr>
<tr>
<td>Level 3</td>
<td>Tabular Curriculum</td>
<td>7/8</td>
<td>5,250.1 ± 2,246.9</td>
<td>1,331,804 ± 515,862</td>
<td>4,431,503 ± 80,938</td>
<td>5,763,307 ± 540,010</td>
<td>2,829,690 ± 338,387</td>
</tr>
<tr>
<td>Level 3</td>
<td>Tabular Separate</td>
<td>8/8</td>
<td>4,675.1 ± 917.9</td>
<td>1,517,500 ± 429,207</td>
<td>0</td>
<td>1,517,500 ± 429,207</td>
<td>3,382,402 ± 278,286</td>
</tr>
<tr>
<td>Level 3</td>
<td>Hybrid Expected Curriculum</td>
<td>4/8</td>
<td>4,683.5 ± 2,153.7</td>
<td>1,137,576 ± 369,924</td>
<td>4,679,752 ± 251,585</td>
<td>5,817,328 ± 467,288</td>
<td>2,671,212 ± 387,524</td>
</tr>
<tr>
<td>Level 3</td>
<td>Hybrid Expected Separate</td>
<td>7/8</td>
<td>4,410.0 ± 807.7</td>
<td>1,275,779 ± 336,151</td>
<td>0</td>
<td>1,275,779 ± 336,151</td>
<td>3,263,836 ± 283,039</td>
</tr>
<tr>
<td>Level 4</td>
<td>Tabular Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>2,688,631 ± 514,390</td>
</tr>
<tr>
<td>Level 4</td>
<td>Tabular Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>2,533,682 ± 190,026</td>
</tr>
<tr>
<td>Level 4</td>
<td>Hybrid Expected Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>2,157,214 ± 476,690</td>
</tr>
<tr>
<td>Level 4</td>
<td>Hybrid Expected Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>2,563,432 ± 221,571</td>
</tr>
<tr>
<td>Level 5</td>
<td>Tabular Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>822,320 ± 62,509</td>
</tr>
<tr>
<td>Level 5</td>
<td>Tabular Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>1,084,920 ± 228,581</td>
</tr>
<tr>
<td>Level 5</td>
<td>Hybrid Expected Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>853,636 ± 82,909</td>
</tr>
<tr>
<td>Level 5</td>
<td>Hybrid Expected Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>909,847 ± 104,445</td>
</tr>
<tr>
<td>Level 6</td>
<td>Tabular Curriculum</td>
<td>1/8</td>
<td>6,388.0</td>
<td>1,366,889</td>
<td>9,419,566</td>
<td>10,786,455</td>
<td>2,339,462 ± 697,104</td>
</tr>
<tr>
<td>Level 6</td>
<td>Tabular Separate</td>
<td>2/8</td>
<td>7,043.0 ± 3,245.6</td>
<td>1,473,665 ± 1,137,251</td>
<td>0</td>
<td>1,473,665 ± 1,137,251</td>
<td>2,332,832 ± 501,266</td>
</tr>
<tr>
<td>Level 6</td>
<td>Hybrid Expected Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>2,133,405 ± 612,632</td>
</tr>
<tr>
<td>Level 6</td>
<td>Hybrid Expected Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>2,143,057 ± 335,087</td>
</tr>
<tr>
<td>Level 7</td>
<td>Tabular Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>1,789,969 ± 150,160</td>
</tr>
<tr>
<td>Level 7</td>
<td>Tabular Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>1,670,050 ± 332,654</td>
</tr>
<tr>
<td>Level 7</td>
<td>Hybrid Expected Curriculum</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>DNC</td>
<td>1,770,178 ± 152,428</td>
</tr>
<tr>
<td>Level 7</td>
<td>Hybrid Expected Separate</td>
<td>0/8</td>
<td>DNC</td>
<td>DNC</td>
<td>0</td>
<td>DNC</td>
<td>1,680,126 ± 272,547</td>
</tr>
</table>
> **Figure 4 (****`figures/fig4_sample_efficiency.pdf`****)**: Within-level adaptation steps (top) and global compute steps (bottom) to reach an 80% rolling win rate under Balanced reward across Levels 1–7.
Three points stand out in Table 2 and Fig. 4:
1. **Within-level speed vs. global compute.** On Level 1, all four settings converge on 8/8 seeds in 156.5–176.6 episodes (115,373–131,197 steps). On Level 2, all four still converge on 8/8 seeds, and Curriculum cuts within-level adaptation steps by 30.0% for Tabular (630,189 vs. 900,836) and 23.1% for Hybrid (746,716 vs. 970,581). However, once we add the 2.05M–2.35M pre-training steps from Level 1, Curriculum takes nearly 3x more global steps (2.68M and 3.10M vs. 0.90M and 0.97M).
2. **Lower convergence rate on Level 3 and Level 6.** On Level 3, Separate reaches 80% WR more reliably (8/8 for Tabular, 7/8 for Hybrid) than Curriculum (7/8 for Tabular, 4/8 for Hybrid), while requiring only 1.28M–1.52M global steps compared to 5.76M–5.82M for Curriculum. On Level 6, only Tabular converges on a few seeds (2/8 Separate at 1.47M steps; 1/8 Curriculum at 10.79M global steps), while Hybrid stays at 0/8.
3. **Total stage steps reflect survival time.** Levels 4, 5, and 7 never hit 80% WR (0/8 DNC). Level 5 has the lowest Total Stage Steps (0.82M–1.08M, around 82–108 steps per episode) because agents die early in pits and hazards, whereas Level 1 spends 2.05M–2.40M steps across 10,000 full winning runs.
---
## 7.5 Why Hard Levels Fail & Limitations
Table 3 summarizes the outcome breakdown and discovered state counts on Levels 4–7 under Balanced reward. Note that unlike Table 1 (which reports only the final 100 episodes), the Win %, Timeout %, Pit Death %, and Hazard/Entity Death % columns in Table 3 are averaged across **all 10,000 training episodes** per stage (including early reverse-spawn episodes). Hazard/Entity Death % groups all non-pit lethal collisions (ghosts, fire, lasers, wisps, and grave monsters).
**Table 3 — Failure Modes & Discovered State Counts (Levels 4–7, Balanced Only, averaged across all 10,000 training episodes per level across 8 seeds).**
<table header-row="true">
<tr>
<td>Level</td>
<td>Agent & Mode</td>
<td>Win % (All 10k)</td>
<td>Timeout %</td>
<td>Pit Death %</td>
<td>Hazard/Entity Death %</td>
<td>Discovered States</td>
</tr>
<tr>
<td>Level 4</td>
<td>Tabular Curriculum</td>
<td>0.2 ± 0.2%</td>
<td>42.0 ± 7.2%</td>
<td>36.8 ± 7.1%</td>
<td>20.9 ± 3.5%</td>
<td>1,672 ± 187</td>
</tr>
<tr>
<td>Level 4</td>
<td>Tabular Separate</td>
<td>1.3 ± 3.3%</td>
<td>52.4 ± 4.2%</td>
<td>25.6 ± 2.0%</td>
<td>20.7 ± 2.7%</td>
<td>1,562 ± 57</td>
</tr>
<tr>
<td>Level 4</td>
<td>Hybrid Expected Curriculum</td>
<td>0.2 ± 0.2%</td>
<td>38.7 ± 7.6%</td>
<td>38.7 ± 10.4%</td>
<td>22.4 ± 5.0%</td>
<td>1,690 ± 103</td>
</tr>
<tr>
<td>Level 4</td>
<td>Hybrid Expected Separate</td>
<td>6.6 ± 6.3%</td>
<td>47.1 ± 11.6%</td>
<td>19.1 ± 3.0%</td>
<td>27.3 ± 8.4%</td>
<td>1,771 ± 66</td>
</tr>
<tr>
<td>Level 5</td>
<td>Tabular Curriculum</td>
<td>0.0 ± 0.0%</td>
<td>40.1 ± 5.3%</td>
<td>26.3 ± 4.9%</td>
<td>33.6 ± 5.9%</td>
<td>5,688 ± 343</td>
</tr>
<tr>
<td>Level 5</td>
<td>Tabular Separate</td>
<td>0.0 ± 0.0%</td>
<td>26.1 ± 6.0%</td>
<td>46.6 ± 10.9%</td>
<td>27.2 ± 6.0%</td>
<td>4,616 ± 392</td>
</tr>
<tr>
<td>Level 5</td>
<td>Hybrid Expected Curriculum</td>
<td>0.0 ± 0.0%</td>
<td>43.2 ± 5.8%</td>
<td>31.8 ± 6.0%</td>
<td>24.9 ± 6.0%</td>
<td>5,718 ± 188</td>
</tr>
<tr>
<td>Level 5</td>
<td>Hybrid Expected Separate</td>
<td>0.0 ± 0.0%</td>
<td>22.1 ± 3.6%</td>
<td>48.6 ± 12.9%</td>
<td>29.3 ± 12.0%</td>
<td>4,358 ± 337</td>
</tr>
<tr>
<td>Level 6</td>
<td>Tabular Curriculum</td>
<td>10.9 ± 10.8%</td>
<td>33.7 ± 5.0%</td>
<td>15.9 ± 8.2%</td>
<td>39.5 ± 10.3%</td>
<td>6,716 ± 257</td>
</tr>
<tr>
<td>Level 6</td>
<td>Tabular Separate</td>
<td>19.6 ± 13.0%</td>
<td>33.3 ± 10.7%</td>
<td>8.5 ± 6.6%</td>
<td>38.5 ± 7.1%</td>
<td>2,077 ± 125</td>
</tr>
<tr>
<td>Level 6</td>
<td>Hybrid Expected Curriculum</td>
<td>5.0 ± 11.2%</td>
<td>38.0 ± 5.9%</td>
<td>27.7 ± 14.8%</td>
<td>29.2 ± 9.2%</td>
<td>6,726 ± 186</td>
</tr>
<tr>
<td>Level 6</td>
<td>Hybrid Expected Separate</td>
<td>13.3 ± 7.8%</td>
<td>33.8 ± 11.1%</td>
<td>12.2 ± 6.4%</td>
<td>40.7 ± 7.5%</td>
<td>1,973 ± 70</td>
</tr>
<tr>
<td>Level 7</td>
<td>Tabular Curriculum</td>
<td>0.2 ± 0.3%</td>
<td>49.9 ± 5.6%</td>
<td>23.2 ± 4.5%</td>
<td>26.7 ± 4.5%</td>
<td>9,413 ± 302</td>
</tr>
<tr>
<td>Level 7</td>
<td>Tabular Separate</td>
<td>0.0 ± 0.0%</td>
<td>53.0 ± 5.6%</td>
<td>26.3 ± 5.8%</td>
<td>20.7 ± 3.4%</td>
<td>4,326 ± 419</td>
</tr>
<tr>
<td>Level 7</td>
<td>Hybrid Expected Curriculum</td>
<td>0.1 ± 0.1%</td>
<td>41.5 ± 6.6%</td>
<td>29.2 ± 6.6%</td>
<td>29.1 ± 4.3%</td>
<td>9,130 ± 194</td>
</tr>
<tr>
<td>Level 7</td>
<td>Hybrid Expected Separate</td>
<td>0.0 ± 0.0%</td>
<td>50.5 ± 7.2%</td>
<td>28.5 ± 6.4%</td>
<td>20.9 ± 3.9%</td>
<td>4,187 ± 365</td>
</tr>
</table>
Table 3 shows clear failure patterns across the hard stages:
- **Level 4 (Timeouts and pits):** Timeouts are the largest share (38.7%–52.4%), followed by pit deaths (19.1%–38.7%) and hazard deaths (20.7%–27.3%). Separate training cuts pit deaths down to 19.1% (Hybrid) and 25.6% (Tabular), but many runs still stall until timeout in front of moving hazards.
- **Level 5 (0.0% wins across all 10k episodes):** Separate agents die mostly in pits (46.6% Tabular, 48.6% Hybrid) and hazards (27.2%–29.3%), while Curriculum agents stall more often (40.1%–43.2% timeouts).
- **Level 6 (Partial wins, mostly hazard deaths):** Hazard/entity deaths are the main failure (29.2%–40.7%) alongside timeouts (33.3%–38.0%), whereas pit deaths drop to 8.5%–12.2% in Separate mode.
- **Level 7 (Timeouts dominate):** Timeouts account for 41.5%–53.0% of episodes, with 23.2%–29.2% pit deaths and 20.7%–29.1% hazard deaths, leaving near-zero wins (0.0%–0.2%).
Four main limitations explain why these failures happen:
1. **15-tuple state space and perceptual aliasing:** In `discretizer/state_discretizer.py`, continuous game states are quantized into a 15-tuple (`grounded`, `vy`, `obs_dist`, `obs_height`, `pit_dist`, `ghost_dist`, `ghost_alt`, `laser`, `wisp`, `crouch`, `double_jump`, `monster`, `pit_width`, `ghost_vx`, `vx`) with 8,847,360 theoretical states. In practice, agents only visit 1,562–9,413 states (under 0.11%). Because each bin tracks only the nearest entity within coarse distance ranges (such as 0–80 px or 0–100 px) without exact timers or multi-entity ordering, different hazard combinations fall into the same discrete state. A tabular Q-table averages those conflicting outcomes, leading either to hesitation (timeouts) or mistimed jumps (pit and hazard deaths).
2. **Negative transfer in Curriculum mode:** Curriculum carries Q-values from earlier stages and replays prior levels on 50% of episodes. Look at Table 3: on Level 6, Curriculum uses 6,716–6,726 cumulative states, while Separate reaches higher win rates using only 1,973–2,077 states. Replaying simpler stages pulls shared aliased states back toward habits that fail under combined hazards.
3. **Exploration schedule on reverse spawns:** In Separate mode, $`\epsilon`$ decays to 0.01 around episode 4,603, before the full-level phase starts at episode 5,401, leaving too little exploration for the start of Levels 5–7.
4. **Fixed bin thresholds:** Distance and velocity cutoffs are tuned by hand, so changing level timing or adding simultaneous enemies cannot be fixed without a richer model such as a neural network.
---
## 7.6 Checkpoint Blind Evaluation (1,000 Procedural Episodes per Level)
To test how well the trained policies work on unseen layouts, we take each saved best per-level checkpoint (`q_table_lvl{1..7}_best.pkl`) and run a blind greedy test ($`\epsilon = 0.0`$) over 1,000 procedural maps generated by `LevelGenerator` (map seeds 1–1,000) in `evaluation/eval_checkpoints_1000.py`. Table 4 reports the mean ± SD win rate and episode reward across the 8 training seeds (42–49) for all 7 levels, 2 agents, 2 modes, and 3 rewards.
**Table 4 — Blind Greedy Evaluation Over 1,000 Procedural Map Seeds per Level (Mean ± SD across 8 training seeds). Values show Win Rate (%) / Mean Episode Reward.**
<table header-row="true">
<tr>
<td>Level</td>
<td>Reward</td>
<td>Tabular Curr (WR % / Reward)</td>
<td>Hybrid Curr (WR % / Reward)</td>
<td>Tabular Sep (WR % / Reward)</td>
<td>Hybrid Sep (WR % / Reward)</td>
</tr>
<tr>
<td>Level 1</td>
<td>Balanced</td>
<td>97.1 ± 8.1% / 696.2 ± 100.7</td>
<td>100.0 ± 0.0% / 722.3 ± 5.0</td>
<td>100.0 ± 0.0% / 728.5 ± 3.1</td>
<td>98.7 ± 3.7% / 670.8 ± 126.5</td>
</tr>
<tr>
<td>Level 1</td>
<td>Dense</td>
<td>93.1 ± 19.4% / 1,771.2 ± 196.3</td>
<td>100.0 ± 0.0% / 1,841.5 ± 1.5</td>
<td>90.1 ± 23.1% / 1,749.6 ± 208.6</td>
<td>95.7 ± 12.1% / 1,745.6 ± 261.0</td>
</tr>
<tr>
<td>Level 1</td>
<td>Sparse</td>
<td>100.0 ± 0.1% / 100.0 ± 0.1</td>
<td>90.4 ± 27.0% / 90.4 ± 27.0</td>
<td>78.2 ± 37.3% / 78.2 ± 37.3</td>
<td>66.0 ± 38.4% / 66.0 ± 38.4</td>
</tr>
<tr>
<td>Level 2</td>
<td>Balanced</td>
<td>1.4 ± 0.7% / -316.8 ± 954.1</td>
<td>1.5 ± 1.6% / -174.5 ± 401.9</td>
<td>1.7 ± 1.5% / 13.0 ± 55.1</td>
<td>3.1 ± 1.2% / 45.4 ± 19.8</td>
</tr>
<tr>
<td>Level 2</td>
<td>Dense</td>
<td>1.6 ± 1.2% / 570.5 ± 146.0</td>
<td>1.1 ± 1.2% / 571.1 ± 89.6</td>
<td>1.5 ± 0.9% / 618.4 ± 46.1</td>
<td>1.4 ± 0.6% / 598.8 ± 51.6</td>
</tr>
<tr>
<td>Level 2</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / -29.7 ± 17.2</td>
<td>0.0 ± 0.0% / -32.6 ± 13.8</td>
<td>0.0 ± 0.0% / -44.9 ± 0.5</td>
<td>0.0 ± 0.0% / -0.6 ± 1.7</td>
</tr>
<tr>
<td>Level 3</td>
<td>Balanced</td>
<td>1.7 ± 1.6% / 82.2 ± 52.6</td>
<td>2.2 ± 3.1% / 75.0 ± 97.4</td>
<td>0.5 ± 0.2% / -28.7 ± 57.5</td>
<td>0.8 ± 0.2% / 22.0 ± 4.9</td>
</tr>
<tr>
<td>Level 3</td>
<td>Dense</td>
<td>0.8 ± 0.9% / 596.5 ± 72.6</td>
<td>0.5 ± 0.8% / 561.5 ± 81.1</td>
<td>0.1 ± 0.2% / 405.8 ± 42.3</td>
<td>0.2 ± 0.2% / 442.3 ± 36.2</td>
</tr>
<tr>
<td>Level 3</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / -29.3 ± 17.0</td>
<td>0.0 ± 0.0% / -38.3 ± 11.0</td>
<td>0.0 ± 0.0% / -44.3 ± 0.4</td>
<td>0.0 ± 0.0% / -41.8 ± 5.7</td>
</tr>
<tr>
<td>Level 4</td>
<td>Balanced</td>
<td>0.2 ± 0.2% / 70.7 ± 112.9</td>
<td>0.3 ± 0.3% / 66.8 ± 121.7</td>
<td>0.6 ± 0.4% / 142.8 ± 29.4</td>
<td>0.5 ± 0.4% / 139.2 ± 55.6</td>
</tr>
<tr>
<td>Level 4</td>
<td>Dense</td>
<td>0.1 ± 0.1% / 517.0 ± 70.6</td>
<td>0.0 ± 0.0% / 496.5 ± 87.2</td>
<td>0.0 ± 0.0% / 513.4 ± 93.1</td>
<td>0.0 ± 0.0% / 506.1 ± 38.6</td>
</tr>
<tr>
<td>Level 4</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / -4.4 ± 5.5</td>
<td>0.0 ± 0.0% / -5.8 ± 6.4</td>
<td>0.0 ± 0.0% / -12.7 ± 9.9</td>
<td>0.0 ± 0.0% / -4.4 ± 9.6</td>
</tr>
<tr>
<td>Level 5</td>
<td>Balanced</td>
<td>0.0 ± 0.0% / -8.1 ± 93.8</td>
<td>0.0 ± 0.0% / 27.5 ± 6.6</td>
<td>0.0 ± 0.0% / 39.2 ± 8.4</td>
<td>0.0 ± 0.0% / 27.3 ± 13.4</td>
</tr>
<tr>
<td>Level 5</td>
<td>Dense</td>
<td>0.0 ± 0.0% / 391.1 ± 17.4</td>
<td>0.0 ± 0.0% / 401.5 ± 15.3</td>
<td>0.0 ± 0.0% / 410.1 ± 13.0</td>
<td>0.0 ± 0.0% / 424.1 ± 26.6</td>
</tr>
<tr>
<td>Level 5</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / -36.7 ± 13.2</td>
<td>0.0 ± 0.0% / -43.0 ± 1.2</td>
<td>0.0 ± 0.0% / -36.9 ± 15.6</td>
<td>0.0 ± 0.0% / -44.3 ± 0.2</td>
</tr>
<tr>
<td>Level 6</td>
<td>Balanced</td>
<td>0.5 ± 0.4% / 70.6 ± 23.8</td>
<td>0.7 ± 0.6% / 92.8 ± 12.8</td>
<td>0.1 ± 0.1% / 14.8 ± 17.4</td>
<td>0.1 ± 0.1% / 18.5 ± 21.0</td>
</tr>
<tr>
<td>Level 6</td>
<td>Dense</td>
<td>0.1 ± 0.2% / 427.3 ± 40.2</td>
<td>0.0 ± 0.1% / 420.5 ± 25.8</td>
<td>0.0 ± 0.0% / 358.1 ± 34.7</td>
<td>0.0 ± 0.0% / 352.8 ± 19.5</td>
</tr>
<tr>
<td>Level 6</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / -28.6 ± 9.6</td>
<td>0.0 ± 0.0% / -33.6 ± 6.5</td>
<td>0.0 ± 0.0% / -35.5 ± 9.5</td>
<td>0.0 ± 0.0% / -25.5 ± 10.3</td>
</tr>
<tr>
<td>Level 7</td>
<td>Balanced</td>
<td>0.0 ± 0.0% / 21.3 ± 66.2</td>
<td>0.0 ± 0.0% / 47.5 ± 14.7</td>
<td>0.0 ± 0.0% / -11.1 ± 25.2</td>
<td>0.0 ± 0.0% / 1.4 ± 27.1</td>
</tr>
<tr>
<td>Level 7</td>
<td>Dense</td>
<td>0.0 ± 0.0% / 359.7 ± 49.1</td>
<td>0.0 ± 0.0% / 388.4 ± 25.7</td>
<td>0.0 ± 0.0% / 296.0 ± 37.3</td>
<td>0.0 ± 0.0% / 300.5 ± 33.6</td>
</tr>
<tr>
<td>Level 7</td>
<td>Sparse</td>
<td>0.0 ± 0.0% / -34.7 ± 7.7</td>
<td>0.0 ± 0.0% / -42.7 ± 6.7</td>
<td>0.0 ± 0.0% / -37.8 ± 11.0</td>
<td>0.0 ± 0.0% / -34.0 ± 9.3</td>
</tr>
</table>
Table 4 shows a sharp split between Level 1 and Levels 2–7:
- **Level 1 transfers well to new maps (66.0%–100.0%).** Balanced achieves 97.1%–100.0% and Dense reaches 90.1%–100.0%, while Sparse gets 66.0%–100.0%. Comparing `env/map_levels.py` and `env/level_generator.py` explains why: both the fixed and procedural Level 1 maps have only static tombstones on flat ground, with no pits or moving hazards. Because the discretizer tracks local obstacle distance and height relative to the player, the jump timing learned on the fixed map works across procedural Level 1 maps (1,300–1,700 px long, tombstone heights 36–58 px). Sparse Separate drops on some seeds (66.0%–78.2%) only because weaker training feedback leaves more ties in the Q-table, causing stalls until timeout.
- **Levels 2–7 drop to 0.0%–3.1% on procedural maps.** Even agents that scored 80%–100% on the fixed training maps (such as Level 2 Balanced at 82.1%–95.4% Train100 and Level 3 Balanced at 67.6%–80.5% in Separate mode) fall to 1.4%–3.1% on procedural Level 2 and 0.5%–2.2% on procedural Level 3. On Levels 4–7, win rates sit between 0.0% and 0.7%. There are two clear reasons in the code. First, all training runs used `map_seed=None` and `map_seed_interval=0`, so each agent only practiced on one fixed layout per level and overfitted to its exact rhythm. Second, `LevelGenerator` introduces geometry and hazards that differ from the fixed training maps: on Level 2, the fixed map has only two plain pits without fire (1,100 px long), whereas procedural Level 2 adds fire jets to every pit, puts tombstones right before pits, and stretches the map to 1,700–2,200 px. In the raw test logs (`evaluation/checkpoint_eval_1000_raw.csv`), Level 2 Balanced and Dense runs already suffer 40.6%–69.5% pit deaths and end early at 170.4–494.3 steps on average across the 8 agent/mode/reward settings (out of 1,600 max steps), showing that agents fall quickly when pit timing changes.
- **Dense shows high positive rewards even at 0.0% win rate.** Across Levels 2–7, Dense gets mean rewards between +296.0 and +618.4 despite winning 0.0%–1.6% of the time. This happens because Dense pays +1.2 per pixel moved toward the goal while only charging -60.0 for dying. On long procedural maps (1,650–3,200 px), running forward for a few hundred pixels before dying still leaves a large positive score. Balanced penalizes pit deaths by -200.0 and pays less per pixel (+0.4), so failed runs stay near zero or negative (such as -316.8 on Level 2 Tabular Curriculum). Overall, the 1,000-episode test shows that training on a single fixed map is not enough for new procedural levels, especially once pits and moving hazards appear.

---

# 7. Experimental Results & Evaluation (V2 Update — Levels 1–7, 8 Seeds: 42–49)

This section reports empirical results across **Levels 1 to 7** using 8 random seeds (42 to 49) under procedural map rotation. We evaluate **Tabular Q-Learning** versus **Hybrid Expected SARSA**, comparing Curriculum versus Separate training across Balanced, Dense, and Sparse rewards.

## 7.1 Experimental Setup

- **Levels Evaluated**: Levels 1–7 (=8$ seeds: 42..49).
- **Episode Budgets**: 1k (L1), 8k (L2), 10k (L3), 20k (L4), 100k each (L5–L7).
- **Procedural Map Rotation**: Layout rotates every 100 eps (L1), 150 eps (L2), 500 eps (L3), 200 eps (L4), and 5,000 eps (L5–L7). Each map rotation re-warms $\epsilon \ge 0.25$.
- **Training Modes**:
  - *Separate*: Fresh Q-table starting at $\epsilon = 1.0$; on L4–L7 uses fixed reverse-spawn blocks (0.75, 0.50, 0.25).
  - *Curriculum*: Within-level self-imitation path replay of winning trajectories and performance-gated reverse spawns (0.80, 0.60, 0.40, 0.20 with $\epsilon$ reset).
- **Evaluation Protocol**:
  - *Canonical Trained Win Rate*: 50 greedy episodes on stage completion map.
  - *100-Seed Blind Generalization*: 100 held-out procedural map seeds ($--$).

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
   - At =1200$ and =1320$, two LaserGhosts rotate in opposite directions ($\pm 0.045$ rad/tick). The discretizer\'s laser_bin (4 values) records only the single nearest laser, creating perceptual aliasing that blinds the agent to the second beam\'s crossfire.
   - Pits 2 & 3 are separated by a narrow 60px island at =980$. Because pit_dist_bin tracks only the immediate pit ahead without chained lookahead, forward momentum from clearing Pit 2 regularly throws the agent directly into Pit 3.
2. **Compound Vertical Choke Points & State-Space Explosion (Level 5)**:
   - 8 sky Wisp Maidens rain spectral projectiles while 5 ground LaserGhosts sweep 360° beams. Evading ground fire forces Mario to jump, but jumping launches him directly into overhead projectiles. Contradictory survival actions project onto the exact same discrete state.
   - Discovered states explode to ,978$--,850$ states. With zero function approximation, state visits in the long tail receive fewer than 5 updates under 5,000-episode map rotations, preventing convergence.
3. **Unrepresented Aerial Platforms & Dual Ambushes (Level 7)**:
   - Precision leaps are required onto floating stone platforms situated between hellfire chasms (=1270, x=1980$) alongside Jiangshi and Corpse Demon ambushes.
   - The 15-tuple discretizer contains no platform elevation, platform width, or landing coordinate features, making aerial trajectory timing unlearnable.
4. **Distribution Shift from Reverse Spawns & Procedural Rotations (Levels 4 & 6)**:
   - On Level 6 Separate, agents achieve 80%–100% win rates during the first 18k episodes (spawning at 75% of the goal distance), but fail completely when required to traverse the full level from =50$ due to distribution shift.
   - On Level 4, 200-episode rotations keep $\epsilon$ elevated around .24$, preventing convergence on fine-grained laser timings.
