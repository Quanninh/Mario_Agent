# Reinforcement Learning Mario Agent: Subsystem Architecture & Theoretical Design

This document details the mathematical formulations, system logic, and architectural designs for the **State Discretizer**, **Reward Strategies**, **Tabular Q-Learning Agent**, and **Core Interfaces** in the 2D Mario Reinforcement Learning platform.

---

> [!IMPORTANT]
> **Production Reward Policy Notification**:  
> **`BalancedRewardStrategy` is the sole reward strategy utilized for standard agent training.**  
> The remaining strategies (`SparseRewardStrategy` and `DenseRewardStrategy`) are maintained strictly as experimental baselines for comparative evaluation, ablation studies, and metrics reporting.

---

## 1. Architectural Foundations: `core/interfaces.py`

To satisfy **SOLID architecture**, each subsystem is decoupled via explicit abstract interfaces in `core/interfaces.py`. This ensures that changes to game physics (Member 1) or training harnesses (Member 3) do not propagate bugs into the agent or discretizer.

### 1.1 `DiscreteState` (Type Alias)
* **Definition**: `Tuple[int, int, int, int, int]`
* **Purpose**: Represents the quantized, hashable state vector indexing the agent's $Q$-table.

### 1.2 `BaseDiscretizer` (Abstract Base Class)
* **Core Contract**: `discretize(raw_state: RawState) -> DiscreteState`
* **Role**: Enforces the **Single Responsibility Principle (SRP)**. It isolates coordinate transformation and spatial bucketing from game physics and RL decision-making. 
* **Benefits**: If the level designer modifies the coordinate system or adds new sensors, only the discretizer implementation changes; the agent's logic remains intact.

### 1.3 `BaseRewardStrategy` (Abstract Base Class)
* **Core Contract**: `calculate_reward(prev_state, action, next_state, events, done) -> float`
* **Role**: Implements the **Strategy Pattern** (**Open/Closed Principle** & **Liskov Substitution Principle**). It allows seamless plug-and-play swapping between sparse, dense, and balanced feedback signals without changing the environment step logic or the agent update code.

### 1.4 `BaseAgent` (Abstract Base Class)
* **Core Contracts**:
  * `select_action(state: DiscreteState) -> int`: Policy inference.
  * `update(state, action, reward, next_state, done) -> float`: Bellman value updates.
  * `save(filepath: str) -> None` / `load(filepath: str) -> None`: Checkpointing and serialization.
  * `decay_epsilon() -> float`: Decrements exploration rate $\epsilon$.
  * `set_mode(training: bool) -> None`: Toggles training mode (exploration active) vs evaluation mode (pure greedy).
* **Role**: Decouples policy execution from the training loop. Evaluation scripts and real-time visualization tools depend strictly on this abstraction (**Dependency Inversion Principle**).

---

## 2. State Discretization Logic (`discretizer/state_discretizer.py`)

### 2.1 The Curse of Dimensionality & Spatial Invariance
In a continuous 2D platformer, Mario's position is governed by real-valued coordinates:

$$(x, y) \in \mathbb{R}^2, \quad (v_x, v_y) \in \mathbb{R}^2$$

Directly indexing a lookup table with floating-point values leads to an infinite state space ($|\mathcal{S}| \to \infty$) and total failure of generalization: the agent treats $x = 100.001$ as completely distinct from $x = 100.002$.

Furthermore, using **absolute global coordinates** ($x_{\text{world}}$) destroys level-to-level generalization. The `MarioStateDiscretizer` discards absolute coordinates in favor of **relative hazard proximity features**.

### 2.2 Feature Representation (The 15-Tuple)
Every continuous `RawState` is projected into a compact, hashable discrete 15-tuple:

$$\mathcal{S} = \langle \text{grounded}, \; \text{vy}, \; \text{obs\_dist}, \; \text{obs\_height}, \; \text{pit\_dist}, \; \text{ghost\_dist}, \; \text{ghost\_alt}, \; \text{laser}, \; \text{wisp}, \; \text{crouch}, \; \text{double\_jump}, \; \text{monster}, \; \text{pit\_width}, \; \text{ghost\_vx}, \; \text{vx} \rangle$$

| Index | Feature | Type / Range | Partition Logic & Thresholds | Physical & Navigational Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `0` | **`grounded_bin`** | `0, 1` | `1` if `raw_state.is_grounded` else `0` | Informs the agent if a grounded takeoff jump can be initiated. |
| `1` | **`vy_bin`** | `-1, 0, 1` | `1` if $v_y < -0.1$ (ascending)<br>`-1` if $v_y > 0.1$ (falling)<br>`0` otherwise (flat / stationary) | Distinguishes upward jump trajectory from downward descent. |
| `2` | **`obs_dist_bin`** | `0, 1, 2, 3` | `0`: `NONE` ($> 80\text{ px}$, $< 0\text{ px}$, or vertically cleared)<br>`1`: `FAR` ($45\text{--}80\text{ px}$)<br>`2`: `CLOSE` ($15\text{--}45\text{ px}$)<br>`3`: `IMMEDIATE` ($< 15\text{ px}$) | Resolves **perceptual aliasing**. If Hoá's feet are at or above the obstacle top ($\text{feet} \le 320 - h + 2\text{ px}$), it is treated as cleared (`0`). |
| `3` | **`obs_height_bin`** | `0, 1` | `0`: `LOW / NONE` ($\le 50\text{ px}$ or cleared)<br>`1`: `HIGH` ($> 50\text{ px}$) | Distinguishes low obstacles from tall obstacles requiring higher/timed leaps. |
| `4` | **`pit_dist_bin`** | `0, 1, 2, 3` | `0`: `NONE` ($> 100\text{ px}$ or $< 0\text{ px}$)<br>`1`: `FAR` ($(\text{takeoff\_dist}, 100\text{ px}]$)<br>`2`: `IMMEDIATE SAFE` ($\le \text{takeoff\_dist}$)<br>`3`: `IMMEDIATE/IMMINENT FIRE` ($\le \text{takeoff\_dist}$ with active/imminent fire)<br>*(where $\text{takeoff\_dist} = 42\text{ px}$ if $\text{pit\_width} > 70\text{ px}$ else $32\text{ px}$)* | Calibrated for standard and wide/fire grave pits so Hoá initiates jumps within the safe take-off window and waits out active/imminent flames. |
| `5` | **`ghost_dist_bin`** | `0, 1, 2, 3` | `0`: `NONE` ($> 80\text{ px}$ or $< 0\text{ px}$)<br>`1`: `FAR` ($35 < d \le 80\text{ px}$)<br>`2`: `CLOSE` ($0 < d \le 35\text{ px}$)<br>`3`: `OVERLAP` ($d = 0\text{ px}$) | Provides sensory perception of floating ghosts, distinguishing approach, takeoff, and horizontal overlap. |
| `6` | **`ghost_alt_bin`** | `0, 1` | `1`: `HIGH` (`ghost_dist_bin != 0`, `ghost_y > 0`, and $\text{ghost\_y} + 28 \le \text{player\_y} - 4\text{ px}$)<br>`0`: `LOW / NONE` | Distinguishes whether Hoá must jump over a low ghost (`0`) or stay grounded / crouch under an overhead ghost (`1`). |
| `7` | **`laser_bin`** | `0, 1, 2, 3` | Within $75\text{ px}$:<br>`0`: `SAFE / NONE` ($> 75\text{ px}$ or $< 0\text{ px}$)<br>`1`: `OVERHEAD SAFE WINDOW` ($\text{angle} \in [\pi, 2\pi)$)<br>`2`: `GROUND SWEEP DANGER` (`blocking` or $\text{angle} \in [0, \pi)$)<br>`3`: `CLOSING WINDOW` ($\text{angle} \in [\pi, 2\pi)$ entering $[0, \pi)$ within $8$ ticks) | Encodes rotating laser threat phase and lookahead timing. |
| `8` | **`wisp_bin`** | `0, 1, 2, 3, 4` | Within $65\text{ px}$ (or charging):<br>`0`: `SAFE / NONE`<br>`1`: `INCOMING LOW` (grounded or low arc)<br>`2`: `CHASING BEHIND` (`wisp_dir < 0`)<br>`3`: `INCOMING HIGH` ($\text{wisp\_y} + 6 \le \text{player\_y} - 4\text{ px}$)<br>`4`: `CHARGING` (`wisp_charging` / `wisp_ghost_charging`) | Guides whether to jump over low wisps, walk under high arcs, sprint ahead of chasing wisps, or avoid leaping into a cast. |
| `9` | **`crouch_bin`** | `0, 1` | `1` if `raw_state.is_crouching` else `0` | Tracks whether Hoá is currently crouching/sliding. |
| `10` | **`double_jump_bin`** | `0, 1` | `1` if `raw_state.can_double_jump` else `0` | Tracks mid-air double-jump availability. |
| `11` | **`monster_bin`** | `0, 1, 2, 3` | Within $75\text{ px}$:<br>`0`: `SAFE / NONE`<br>`1`: `AIRBORNE HOP / GENERIC` (`cuong_thi` airborne)<br>`2`: `PAUSED / EMERGING` (`cuong_thi` on ground)<br>`3`: `GROUND SPRINT` (`quy_nhap_trang` or $v_x < -2.0$) | Distinguishes grave monster types and movement phases for jump timing. |
| `12` | **`pit_width_bin`** | `0, 1` | `1`: `WIDE` (`pit_dist_bin != 0` and $\text{pit\_width} > 70\text{ px}$)<br>`0`: `NONE / NARROW` ($\le 70\text{ px}$) | Signals wide pits requiring earlier takeoff (`42 px`) and full `RIGHT_JUMP` momentum. |
| `13` | **`ghost_vx_bin`** | `0, 1, 2` | `0`: `NONE / STATIONARY` (`ghost_dist_bin == 0` or $|v_x| \le 0.05$)<br>`1`: `ADVANCING` ($v_x < 0$)<br>`2`: `RETREATING` ($v_x > 0$) | Captures patrolling ghost direction for runway timing near pits. |
| `14` | **`vx_bin`** | `-1, 0, 1` | `-1`: `MOVING LEFT` ($v_x < -0.5$)<br>`0`: `STATIONARY` ($|v_x| \le 0.5$)<br>`1`: `MOVING RIGHT` ($v_x > 0.5$) | Encodes Hoá's horizontal momentum direction. |


### 2.3 State Space Cardinality Calculation

$$|\mathcal{S}| = 2 \times 3 \times 4 \times 2 \times 4 \times 4 \times 2 \times 4 \times 5 \times 2 \times 2 \times 4 \times 2 \times 3 \times 3 = 8{,}847{,}360 \text{ theoretical states}$$

* **Sparse Reachability**: Because hazards are spatially localized and most hazard-specific bins collapse to `0` outside their respective threat radii (e.g., in early levels without ghosts, lasers, wisps, or monsters), the Q-table (`defaultdict`) only allocates entries for states actually visited during training.

---

## 3. Reward Configurations & Shaping Logic (`rewards/`)

The reward function translates raw physical events emitted by the game engine into scalar reinforcement signals $r_{t+1}$.

### 3.1 Overview of the 3 Implemented Strategies

```mermaid
flowchart TD
    Engine["Environment Step (GameEvents & RawState)"] --> StrategyRouter{"Reward Strategy Selector"}
    
    StrategyRouter -->|"Production Training"| Balanced["BalancedRewardStrategy\n(Primary Agent Training)"]
    StrategyRouter -->|"Report Baseline"| Sparse["SparseRewardStrategy\n(Evaluation Only)"]
    StrategyRouter -->|"Ablation Study"| Dense["DenseRewardStrategy\n(Evaluation Only)"]
```

---

### 3.2 Strategy 1: `BalancedRewardStrategy` (PRIMARY PRODUCTION STRATEGY)

> [!NOTE]
> This is the **default and only** reward strategy utilized during actual agent training runs.

#### Mathematical Formulation

$$r_{t+1} = r_{\text{progress}}(\Delta x) + r_{\text{goal}} \cdot \mathbb{I}_{\text{reached\_goal}} + r_{\text{death}} \cdot \mathbb{I}_{\text{died}} + r_{\text{obstacle}} \cdot \mathbb{I}_{\text{hit\_obstacle}} + r_{\text{item}} \cdot \mathbb{I}_{\text{collected\_item}} + r_{\text{step}} + r_{\text{unnecessary\_jump}} + r_{\text{timing}} + r_{\text{timeout}}$$

#### Key Architectural Features & Default Configuration:
1. **Horizontal Progress / Regression Shaping ($r_{\text{progress}}$)**:
   - Default mode (`use_max_x = False`):
     $$r_{\text{progress}}(\Delta x) = \begin{cases} w_{\text{progress}} \cdot \Delta x = 1.0 \cdot \Delta x, & \text{if } \Delta x > 0 \\ w_{\text{regress}} \cdot \Delta x = 1.0 \cdot \Delta x, & \text{if } \Delta x \le 0 \end{cases}$$
   - Optional frontier mode (`use_max_x = True`): rewards only new forward frontier progress $\max(0, x_{t+1} - x_{\max})$ with $w_{\text{progress}} = 1.0$, and penalizes backward steps ($\Delta x < 0$) by $w_{\text{regress}} \cdot \Delta x$.
2. **Terminal Goal Bonus ($r_{\text{goal}} = +200.0$)**:
   Establishes a high-value global attractor when reaching Hoá's home (`events.reached_goal`).
3. **Unified Death Penalty ($r_{\text{death}} = -75.0$)**:
   Checked once per step across all lethal hazards (`fell_in_pit`, `hit_ghost`, `hit_fire`, `hit_laser`, `hit_wisp`, `hit_monster`, `died`, `is_death`), preventing double-counting when simultaneous hazard flags fire. Optional per-hazard overrides (`pit_penalty`, `ghost_penalty`, `fire_penalty`, `laser_penalty`, `wisp_penalty`, `monster_penalty`) default to `death_penalty`.
4. **Warmth Item Collection Bonus ($r_{\text{item}} = +30.0$)**:
   Provides an explicit positive incentive upon collecting warmth/garlic items (`events.collected_item`).
5. **Obstacle Collision Penalty ($r_{\text{obstacle}} = -3.0$)**:
   Applied only when `events.hit_obstacle` occurs while grounded or descending (`prev_state.is_grounded or prev_state.velocity_y >= 0.0`), so upward leaps clearing the top of an obstacle are not penalized.
6. **Living Cost ($r_{\text{step}} = -0.1$)**:
   Applies a minor penalty every tick, deterring hesitation, standing still (`Action.STAY`), or excessive stalling.
7. **Takeoff-Only Unnecessary Jump Penalty ($r_{\text{unnecessary\_jump}} = -1.5$)**:
   Evaluated strictly on grounded takeoff (`prev_state.is_grounded` and `action in {JUMP, RIGHT_JUMP}`). Penalizes jumping when no obstacle ($\le 50.0\text{ px}$), pit ($\le 45.0\text{ px}$), low/non-cleared ghost ($\le 80.0\text{ px}$), laser ($\le 75.0\text{ px}$), low/non-cleared wisp ($\le 65.0\text{ px}$), or monster ($\le 75.0\text{ px}$) is within threat distance; mid-air frames are never penalized.
8. **Dynamic Timing & Kinematics Guidance ($r_{\text{timing}}$, Levels 4–8, non-death steps)**:
   - **Rotating Laser** ($\le 75.0\text{ px}$): `laser_danger_penalty = -3.0` on `RIGHT`/`RIGHT_JUMP` when blocking, sweeping the floor, or closing the skyward window within `laser_lookahead_ticks = 8`.
   - **Patrolling Ghost over Pit** ($\text{dist\_ghost} \le 80.0\text{ px}$, $\text{dist\_pit} \le 85.0\text{ px}$): `ghost_advance_penalty = -3.0` on `JUMP`/`RIGHT_JUMP` if `ghost_vx < 0`, or `evasion_bonus = +1.5` if `ghost_vx > 0`.
   - **Grave Monsters** ($\le 75.0\text{ px}$): for `quy_nhap_trang`, `monster_ground_rush_penalty = -3.0` on grounded `STAY`/`CROUCH`/`RIGHT` and `evasion_bonus = +1.5` on `JUMP`/`RIGHT_JUMP`; for `cuong_thi`, `monster_airborne_jump_penalty = -3.0` on `JUMP`/`RIGHT_JUMP` while airborne and `evasion_bonus = +1.5` on grounded `JUMP`/`RIGHT_JUMP` when paused on ground.
   - **Fire Pit & Wide-Pit Timing** ($\le 45.0\text{ px}$): `laser_danger_penalty = -3.0` on `RIGHT`/`RIGHT_JUMP`/`JUMP` when fire is active/warning/imminent; for safe wide pits ($\text{pit\_width} > 70.0\text{ px}$, grounded, $\text{dist\_pit} \le 35.0\text{ px}$), `evasion_bonus = +1.5` on `RIGHT_JUMP` and `-3.0` on `RIGHT` within $12.0\text{ px}$.
   - **Will-o'-the-Wisp** ($\le 65.0\text{ px}$): `wisp_danger_penalty = -3.0` / `evasion_bonus = +1.5` based on chasing direction, overhead arc clearance, and ground-rolling trajectory, plus $0.5 \times \text{wisp\_danger\_penalty} = -1.5$ on `RIGHT_JUMP` when `wisp_charging` is active.
9. **Timeout Penalty ($r_{\text{timeout}} = -100.0$)**:
   Applied when `done` is `True` without `reached_goal` or `is_death`.

---

### 3.3 Strategy 2: `SparseRewardStrategy` (Evaluation Baseline)

* **Formulation** (checked in priority order):
  $$r_{t+1} = \begin{cases} +100.0, & \text{if } \text{reached\_goal} \\ -50.0, & \text{if } \text{fell\_in\_pit} \lor \text{hit\_ghost} \lor \text{hit\_fire} \lor \text{hit\_laser} \lor \text{hit\_wisp} \lor \text{hit\_monster} \\ +10.0, & \text{if } \text{collected\_item} \\ 0.0, & \text{otherwise} \end{cases}$$
  *(Each hazard penalty defaults to `death_penalty = -50.0` and supports per-hazard overrides.)*
* **Purpose**: Serves as the unshaped RL theoretical benchmark.
* **Characteristics**: Zero risk of reward hacking, but suffers from the **Credit Assignment Problem**. Mario receives no guidance during mid-level traversal, making learning extremely slow.

---

### 3.4 Strategy 3: `DenseRewardStrategy` (Evaluation Ablation)

* **Formulation**:
  $$r_{t+1} = 1.2 \cdot (\text{dist\_to\_goal}_{t} - \text{dist\_to\_goal}_{t+1}) + r_{\text{events}} + r_{\text{jump}} + r_{\text{idle}} + r_{\text{timeout}}$$
  where defaults are:
  * `progress_mult = 1.2`
  * `goal_bonus = +150.0`
  * `death_penalty = -60.0` (applied additively per triggered hazard: `fell_in_pit`, `hit_ghost`, `hit_fire`, `hit_laser`, `hit_wisp`, `hit_monster`)
  * `obstacle_penalty = -2.0` (`hit_obstacle`)
  * `item_bonus = +30.0` (`collected_item`)
  * `jump_penalty = -0.75` (`prev_state.is_grounded` and `action in {JUMP, RIGHT_JUMP}`)
  * `idle_penalty = -0.15` (`|dx| < 0.05`)
  * `timeout_penalty = -40.0` (`done` without `reached_goal` or hazard death)
* **Purpose**: Tests aggressive continuous shaping based on Euclidean distance reduction to the flagpole.
* **Characteristics**: Produces fast initial forward movement, but can cause greedy local traps (e.g., Mario rushes directly toward obstacles rather than timing jumps early).

---

## 4. Tabular Q-Learning Agent (`agent/tabular_q_agent.py`)

The agent implements an off-policy model-free Temporal Difference control algorithm with state-action mapping:

$$Q: \mathcal{S} \times \mathcal{A} \to \mathbb{R}$$

### 4.1 Action Space ($\mathcal{A}$)
The agent outputs discrete actions defined by `core.Action`:
* `0 (STAY)`: Decelerate or remain stationary.
* `1 (LEFT)`: Move leftward (repositioning).
* `2 (JUMP)`: Vertical jump without forward momentum.
* `3 (RIGHT)`: Move rightward toward the goal.
* `4 (RIGHT_JUMP)`: Forward jump used to clear pipes and pits.

### 4.2 Action Selection & Deterministic Tie-Breaking
During action selection, the agent balances exploration and exploitation using an $\epsilon$-greedy policy:

$$\pi(a \mid s) = \begin{cases} \text{UniformRandom}(\mathcal{A}), & \text{with probability } \epsilon \\ \arg\max_{a'} Q(s, a'), & \text{with probability } 1 - \epsilon \end{cases}$$

#### Deterministic Random Tie-Breaking
At initialization, all $Q(s, a) = 0.0$. Standard Python `argmax()` default-selects the first index (`Action.STAY`), creating severe initialization bias.  
The agent instead identifies all maximal action candidates and samples uniformly:

```python
q_values = self.q_table[state]
max_val = np.max(q_values)
candidates = np.flatnonzero(q_values == max_val)
return int(np.random.choice(candidates))
```

### 4.3 Temporal Difference Control Update (Q-Update)
Upon executing action $a_t$ in state $s_t$, receiving reward $r_{t+1}$, and observing next state $s_{t+1}$:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \cdot \delta_t$$

Where the **TD Error ($\delta_t$)** is:

$$\delta_t = \text{TD Target} - Q(s_t, a_t)$$

$$\text{TD Target} = \begin{cases} r_{t+1}, & \text{if } s_{t+1} \text{ is terminal (win or death)} \\ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a'), & \text{if } s_{t+1} \text{ is non-terminal} \end{cases}$$

* **$\alpha = 0.1$ (Learning Rate)**: Controls how aggressively new experience replaces historical estimates.
* **$\gamma = 0.99$ (Discount Factor)**: Weights future rewards relative to immediate feedback.

### 4.4 Exploration Decay ($\epsilon$-Decay)
Exploration decreases monotonically after each episode:

$$\epsilon_{k+1} = \max(\epsilon_{\min}, \; \epsilon_k \cdot \lambda_{\text{decay}})$$

* Default hyperparameters: $\epsilon_0 = 1.0$, $\lambda_{\text{decay}} = 0.995$, $\epsilon_{\min} = 0.01$.

### 4.5 Dual-Mode Operation
* **Training Mode (`set_mode(True)`)**: Enables $\epsilon$-greedy exploration to discover optimal policies.
* **Evaluation Mode (`set_mode(False)`)**: Fixes $\epsilon = 0.0$, enforcing deterministic exploitation of the optimal policy.

### 4.6 Persistence (`save` and `load`)
* Serializes the internal $Q$-table and hyperparameter configuration to disk.
* Supports both binary Pickle (`.pkl`) for rapid checkpointing and human-readable JSON (`.json`) for report analysis.
* Preserves trained policies across game restarts and facilitates offline evaluation by Member 4 without retraining.

---

## 5. Requirements & Integration Guide for Member 3 (Training Step)

This section defines the explicit operational requirements for **Member 3 (Reward & Training)** when orchestrating the training loop with `TabularQAgent`.

### 5.1 Subsystem Initialization Contract
Member 3 must instantiate the components using the agreed interfaces:

```python
from env import create_env
from discretizer.state_discretizer import MarioStateDiscretizer
from rewards.balanced_reward import BalancedRewardStrategy
from agent.tabular_q_agent import TabularQAgent

# 1. Environment & Subsystem Setup
env = create_env(level_id=1)
discretizer = MarioStateDiscretizer()
reward_strategy = BalancedRewardStrategy()  # Mandatory production strategy
agent = TabularQAgent(
    learning_rate=0.1,
    discount_factor=0.99,
    epsilon=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.995,
    training=True,
)
```

### 5.2 Step Loop Execution Contract
During each step of an episode, Member 3 must execute the following perception-action-learning sequence:

1. **State Discretization**: Convert `RawState` to `DiscreteState`:
   ```python
   discrete_state = discretizer.discretize(raw_state)
   ```
2. **Action Selection**: Query the agent:
   ```python
   action = agent.select_action(discrete_state)
   ```
3. **Environment Physics Step**:
   ```python
   next_raw_state, events, done = env.step(action)
   next_discrete_state = discretizer.discretize(next_raw_state)
   ```
4. **Reward Evaluation**:
   ```python
   reward = reward_strategy.calculate_reward(raw_state, action, next_raw_state, events, done)
   ```
5. **In-Memory Bellman Update**:
   ```python
   agent.update(discrete_state, action, reward, next_discrete_state, done)
   ```
   *(Note: This update operates entirely in RAM within microseconds. Do **not** call file saving here).*
6. **Advance State**:
   ```python
   raw_state = next_raw_state
   discrete_state = next_discrete_state
   ```

### 5.3 Episode Completion Contract
At the end of every episode:
1. **Decay Exploration**: Member 3 must decay $\epsilon$ once per episode:
   ```python
   current_epsilon = agent.decay_epsilon()
   ```

### 5.4 Q-Table Storage & Checkpoint Requirements

> [!CAUTION]
> **Performance Warning**:  
> Never save the Q-table inside the per-step loop (`env.step`). Disk operations will degrade training throughput from >1,000 FPS to under 30 FPS. All learning updates occur in RAM.

Member 3 is required to persist the learned Q-table according to the following storage rules:

#### 1. Best-Model Checkpointing (`.pkl`)
Save the Q-table whenever the current episode achieves a new highest total reward:
```python
if episode_reward > best_reward:
    best_reward = episode_reward
    agent.save("checkpoints/q_table_best.pkl")
```

#### 2. Periodic Checkpointing (`.pkl`)
Save every $N$ episodes (e.g., every 50 or 100 episodes) so training can resume if interrupted:
```python
if episode % 50 == 0:
    agent.save(f"checkpoints/q_table_ep{episode}.pkl")
```

#### 3. Mandatory Final Delivery for Member 4 (`.pkl` and `.json`)
Upon completion of training, Member 3 **must export two files** to the `checkpoints/` directory:

1. **`checkpoints/q_table_final.pkl`**:
   * Required by **Member 4 (Evaluation)** to run headless evaluation benchmarks and launch the visual Pygame demo at $\epsilon = 0$.
2. **`checkpoints/q_table_final.json`**:
   * Required by **Member 4** for data inspection, state-space coverage analysis ($|\mathcal{S}_{\text{visited}}| / 144$), and table visualization in the final technical report.

```python
# At the end of train.py:
agent.save("checkpoints/q_table_final.pkl")
agent.save("checkpoints/q_table_final.json")
print("[Training] Delivered final .pkl and .json checkpoints to checkpoints/")
```

