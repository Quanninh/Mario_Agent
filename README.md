# Hoá's Midnight Escape — Autonomous Navigation in 2D Platformers

A custom 2D Vietnamese-folklore platformer environment and reinforcement learning benchmark for evaluating **Tabular Q-Learning**, **Hybrid Expected Q-SARSA**, and a deterministic **Weighted A\*** search baseline. Built with a decoupled **SOLID** architecture, headless-first physics simulation, an invariant 15-tuple egocentric state discretizer ($|\mathcal{S}| = 8{,}847{,}360$), and procedural map generation across progressive difficulty stages.

**Course:** Games and Artificial Intelligence — Vietnamese-German University (VGU)  
**Instructor:** Prof. Dr. Doina Logofătu

---

## 1. Gameplay & Cultural Theme

The protagonist **Hoá** (wearing a traditional Vietnamese *áo dài* and *khăn đống* while carrying a Hội An lantern) traverses a midnight graveyard toward the **Khuê Văn Các** sanctuary. Along the way, the agent must navigate static tombstones and elevated platforms, leap over bottomless and periodically erupting fire pits, evade hovering spirits (*Ma Trành*, rotating **Laser Ghosts**, and projectile-casting **Wisp Maidens**), outmaneuver grave-ambush monsters (**Quỷ Nhập Tràng** and **Cương Thi**), and collect **Warding Garlic Bulbs (*tỏi ta*)** for bonus reward.

---

## 2. Repository Structure

```text
Mario_Agent/
├── core/                   # Abstract contracts: BaseEnvironment, BasePlanner, BaseAgent, BaseDiscretizer, BaseRewardStrategy
├── env/                    # Simulation engine (GameEnvironment), entity hierarchy, procedural LevelGenerator (Levels 1–8), Pygame GameRenderer
├── planner/                # Forward Weighted A* trajectory solver (AStarPlanner)
├── discretizer/            # 15-tuple egocentric state discretizer (MarioStateDiscretizer)
├── agent/                  # TabularQAgent and HybridQSARSAAgent (expected, linear, hazard_gated)
├── rewards/                # Reward shaping strategies (Sparse, Dense, Balanced)
├── training/               # Curriculum & separate Trainer loops, seed rotation, CSV/JSON metrics export
├── evaluation/             # Multi-seed benchmarking, 100-seed blind evaluation, and statistical analysis scripts
├── scripts/                # Weighted A* solver & visual replay runner (play_astar.py)
├── best_checkpoints/       # Pre-trained Hybrid Expected Q-SARSA checkpoints (Levels 1–8) ready for immediate playback
├── tests/                  # Headless unit & integration regression test suite
├── play_human.py           # Interactive 60 FPS keyboard playtesting (God Mode & Levels 1–8 switcher)
├── play_agent.py           # Interactive 60 FPS playback for trained RL checkpoints
├── train.py                # CLI training entry point for Tabular Q-Learning & Hybrid Q-SARSA
├── requirements.txt        # Python dependencies
└── pyproject.toml          # Project metadata & dependency specification
```

---

## 3. Progressive Stages (Levels 1–8)

Levels 1–7 support both fixed benchmark layouts and seeded procedural generation via `LevelGenerator` (`--seed <int>`), while Level 8 serves as a deterministic high-difficulty showcase gauntlet:

1. **Level 1 — Quiet Graveyard**: Basic jumping over static tombstones (`max_steps=800`).
2. **Level 2 — Open Graves Pits**: Introduces lethal gap hazards requiring timed leaps (`max_steps=1000`).
3. **Level 3 — Whispering Graves**: Adds sinusoidal hovering ghosts, periodic fire pits, and garlic pickups (`max_steps=1000`).
4. **Level 4 — Nightmare Catacombs**: Cascades staggered fire pits with diverse ghosts including rotating laser beams (`max_steps=1400`).
5. **Level 5 — Valley of the Wisp Maidens**: High-density aerial and ground gauntlet combining Wisp Maidens, Laser Ghosts, and fire pits (`max_steps=10000`).
6. **Level 6 — Awakening of the Corpse Demon**: Introduces **Quỷ Nhập Tràng** grave ambushes with pit-vaulting pursuit (`max_steps=1500`).
7. **Level 7 — Cataclysm of the Undead**: Full multi-hazard stage combining **Quỷ Nhập Tràng**, **Cương Thi**, elevated platforms, laser scissors, wisps, and staggered fire pits (`max_steps=10000`).
8. **Level 8 — The Celestial Purgatory**: Deterministic end-game boss gauntlet combining all hazard mechanics (`max_steps=20000`).

---

## 4. Installation & Quick Start

### Prerequisites
- Python 3.9+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### 1. Watch Pre-Trained RL Agent Demo (60 FPS)
Pre-trained checkpoints for Levels 1–8 are included in `best_checkpoints/`:
```bash
# Replay Level 1 with the pre-trained Hybrid Expected Q-SARSA checkpoint
python3 play_agent.py --agent hybrid --checkpoint best_checkpoints/hybrid_expected/separate_balanced/q_table_lvl1_best.pkl --level 1

# Replay Level 6 or Level 7 (optional procedural seed via --seed 42)
python3 play_agent.py --agent hybrid --checkpoint best_checkpoints/hybrid_expected/separate_balanced/q_table_lvl6_best.pkl --level 6
python3 play_agent.py --agent hybrid --checkpoint best_checkpoints/hybrid_expected/separate_balanced/q_table_lvl7_best.pkl --level 7
```

### 2. Run Weighted A\* Planner & Visual Replay
```bash
# Solve and visually replay Level 5 (default seed=42)
python3 scripts/play_astar.py --level 5 --seed 42

# Solve Level 7 or Level 8 with custom search budget
python3 scripts/play_astar.py --level 7 --seed 42 --max-expansions 20000 --weight 1.5
python3 scripts/play_astar.py --level 8 --seed 42 --max-expansions 50000 --weight 1.5
```

### 3. Manual Playtesting (`play_human.py`)
```bash
python3 play_human.py
```

| Key | Action |
| :--- | :--- |
| `A` / `Left Arrow` | Walk Left |
| `D` / `Right Arrow` | Walk Right |
| `Space` / `W` / `Up Arrow` | Jump / Mid-air Double Jump |
| `S` / `Down Arrow` | Crouch & Momentum Slide (hitbox height `32 -> 18 px`) |
| `1` – `8` | Switch directly to Level 1–8 |
| `G` | Toggle **God Mode** (invincibility for level inspection) |
| `R` / `Enter` | Reset Level / Dismiss Overlay |
| `Esc` | Quit |

### 4. Train Agents from Scratch (`train.py`)
```bash
# Fast headless smoke test
python3 train.py --smoke-test

# Curriculum training with Hybrid Expected Q-SARSA and Balanced rewards (Levels 1–7)
python3 train.py --agent hybrid --mode curriculum --reward balanced --levels 1 2 3 4 5 6 7 --episodes 2000
```

### 5. Run Automated Verification Suite
```bash
python3 -m pytest -q
# or using standard library unittest
python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## 5. Team & Contributions

| Author | Student ID | Primary Modules | Core Responsibilities |
| :--- | :---: | :--- | :--- |
| **Tran Ninh Nhat Minh** | 10423077 | `core/`, `env/`, `planner/` | Headless-first `GameEnvironment` physics, entity hierarchy, procedural `LevelGenerator` (Levels 1–8), Pygame `GameRenderer`, Weighted A\* (`AStarPlanner`). |
| **Ninh Hoang Quan** | 10423097 | `discretizer/`, `agent/` | Invariant 15-tuple `MarioStateDiscretizer`, `TabularQAgent`, `HybridQSARSAAgent` (expected, linear, hazard-gated), multi-seed generalization experiments. |
| **Nguyen Vu Minh Khoi** | 10423144 | `rewards/`, `training/`, `play_agent.py` | Sparse/Dense/Balanced reward strategies, curriculum & separate `Trainer` loops ($\epsilon$-rewarming, seed rotation), interactive playback runner. |
| **Nguyen Duy Khanh** | 10423056 | `evaluation/`, `outputs/` | 8-seed & 100-seed blind evaluation pipeline, multi-variant hybrid benchmarking, statistical analysis, and report visualization. |
