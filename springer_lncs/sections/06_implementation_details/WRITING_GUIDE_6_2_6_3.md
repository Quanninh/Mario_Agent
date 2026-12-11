# Writing Guide — Sections 6.2 & 6.3 (`implementation.tex`)

> **Target File**: `springer_lncs/sections/06_implementation_details/implementation.tex`  
> **Owner**: Member 1 (`core/`, `env/`, `planner/`)  
> **Core Rule**: Keep **Entities, State Space, Game Environment, and Weighted A\*** focused on **pure engineering & logic**. Place **Vietnamese folklore / cultural visual mapping** inside **Game Renderer (6.2.4)**.

---

## Progress Checklist

- [x] **6.2.0 — UML Diagram Overview** (`fig_env_planner_uml.png` + 5 overview bullets) *(tighten later if anything repeats subsections below)*
- [x] **6.2.1 — Game Entities and Procedural Map Generation** (`\label{subsubsec:entities}` + `fig_entity_mechanics.png`)
- [ ] **6.2.2 — Game State Space & Environment Contract**
- [ ] **6.2.3 — Game Environment (Core Logics)**
- [ ] **6.2.4 — Game Renderer (UI Drawing & Cultural Visuals)**
- [ ] **6.2.5 — Weighted A\* Search Baseline**
- [ ] **6.3 — Refine User Interface and Execution Modes** (remove duplication with 6.2.4, keep focused on entry points & runtime modes)
- [ ] **Final Pass — Compile `main.tex` (2× `pdflatex`) & check page breaks / captions**

---

## Detailed Structure & How to Write Each Part

### Section 6.2 — Simulation, Rendering, and Search Subsystem (`\label{subsec:env_planner}`)

Follow a **bottom-up dependency order** (Data Entities $\rightarrow$ State Contract $\rightarrow$ Physics Engine $\rightarrow$ Renderer/UI $\rightarrow$ Search Baseline) using `\subsubsection{...}` headings directly after the 5-bullet overview.

---

#### 6.2.0. Diagram Overview *(Done — lines 28–43)*
- **Figure**: `figures/fig_env_planner_uml.png` (`\label{fig:env_planner_uml}`)
- **Goal**: Give readers a 30-second structural map of `GameEnvironment`, entity dataclasses, `LevelGenerator`, lazy-initialized `GameRenderer`, and `AStarPlanner`.
- **Polish later**: Once 6.2.2–6.2.5 are complete, trim any repeated constants/formulas from the 5 bullets so they stay purely high-level.

---

#### 6.2.1. Game Entities and Procedural Map Generation *(Done — lines 45–71)*
- **Source Code**: `env/entities.py`, `env/level_generator.py`
- **Figure**: `figures/fig_entity_mechanics.png` (`\label{fig:entity_mechanics}`)
- **Covered**:
  - `Player` (`24×32` standing, `24×18` crouching), `Obstacle`, `WarmthItem` (`14×14`), `GoalFlag` (`64×88`, `is_reached()`).
  - `Pit`: `contains()` center check + 100-tick periodic fire jet (`FIRE_CYCLE = 100.0`, Phases `0/1/2`, `get_flame_rect()`).
  - Polymorphic `Ghost` hierarchy: `Ghost` (bounded patrol + sinusoidal bobbing) $\rightarrow$ `LaserGhost` (`get_laser_segment()`, 360° rotation / sine sweep) and `WispGhost` (`wisp_cycle = 140`, 25-tick telegraph, high/low parabolic shots) $\rightarrow$ `WillOWisp` (`g = 0.28`, pit fall-through or 35-tick ground roll with `0.92` friction).
  - `GraveMonster` 3-state FSM (`DORMANT` $\rightarrow$ `EMERGING` $\rightarrow$ `ACTIVE`), platform sentry mode, `_vault_pit()` $\rightarrow$ `QuyNhapTrang` (`1.4 -> 5.2 px/tick`, dynamic lookahead) and `CuongThi` (`18`-tick pause + rhythmic hops).
  - `LevelGenerator.generate(level_id, seed)`: deterministic `random.Random(seed)` synthesis for Levels 1–7 within single/double jump kinematic invariants.

---

#### 6.2.2. Game State Space and Environment Contract *(Next Step)*
- **Suggested Heading**: `\subsubsection{Game State Space and Environment Contract}` (`\label{subsubsec:state_space}`)
- **Source Code**: `core/base_env.py`
- **Figure to Add**: Adapt or clean up `diagram_get_raw_state.png` into `figures/fig_raw_state.png` (showing the 8 local-vision feature groups extracted around Hoá).
- **What to Write**:
  1. **Abstract Contract (`BaseEnvironment`)**: Briefly state the 4 methods (`reset() -> RawState`, `step(action) -> (RawState, GameEvents, bool)`, `render()`, `close()`) that decouple physics from both RL agents and `AStarPlanner`.
  2. **Discrete Action Space (`Action`)**: List the 6 discrete actions (`STAY=0`, `LEFT=1`, `JUMP=2`, `RIGHT=3`, `RIGHT_JUMP=4`, `CROUCH=5`). Note that `JUMP`/`RIGHT_JUMP` also trigger mid-air double jumps when `can_double_jump=True`, keeping `NUM_ACTIONS = 6`.
  3. **Continuous Local-Vision Observation (`RawState`)**:
     - Group all fields cleanly into **8 entity groups**: (1) Player kinematics & posture, (2) Nearest upcoming Obstacle (`dist_to_obstacle`, `obstacle_height`, `obstacle_dy`, `obstacle_width`), (3) Pit & fire timing (`dist_to_pit`, `pit_width`, `pit_fire_state`, `pit_fire_cycle`, `pit_fire_countdown`), (4) Base Ghost (`dist_to_ghost`, `ghost_y`, `ghost_vx`, `ghost_vy`), (5) Ahead-only LaserGhost (`dist_to_laser`, `laser_angle`, `laser_is_blocking`, etc.), (6) Wisp & WispGhost (`dist_to_wisp`, `wisp_dir`, `wisp_vy`, `wisp_is_grounded`, `wisp_ghost_charging`), (7) GraveMonster (`dist_to_monster`, `monster_y`, `monster_state`, `monster_vx`, `monster_is_grounded`, `dist_to_monster_trigger`, `monster_type`), and (8) Item & Goal (`dist_to_item`, `dist_to_goal`).
     - **Design rationale**: Explain why relative local-vision features (instead of absolute world coordinates) enable spatial invariance and cross-seed generalization, while delegating 15-tuple quantization to `MarioStateDiscretizer` (Section 5).
  4. **Decoupled Event Flags (`GameEvents`)**: Explain how `dx`, `reached_goal`, `collected_item`, `hit_obstacle`, and lethal flags (`fell_in_pit`, `hit_ghost`, `hit_fire`, `hit_laser`, `hit_wisp`, `hit_monster`, aggregated via `is_death`) keep reward math completely outside the simulator.

---

#### 6.2.3. Game Environment (Core Physics & Simulation Logic)
- **Suggested Heading**: `\subsubsection{Game Environment Core Logics}` (`\label{subsubsec:game_env}`)
- **Source Code**: `env/game_env.py`
- **Figures to Add**: Combine or adapt `diagram_step_pipeline.png`, `diagram_axis_crouch.png`, and `diagram_pit_wall_guard.png` (plus an AABB + CCW laser intersection schematic) into 1–2 clean figures in `figures/`.
- **What to Write**:
  1. **Episode Reset (`reset()`)**: Deterministic reset of `Player`, `Ghost`s, `GraveMonster`s, `WarmthItem`s, clearing active `wisps`, resetting `step_count = 0`, and returning initial `_get_raw_state()`.
  2. **Deterministic Tick Pipeline (`step(action)`)** — describe in exact execution order:
     - **Stage 1 — Horizontal Kinematics & Crouch-Slide**: `WALK_SPEED = 4.0`, momentum crouch-slide (`SLIDE_INITIAL_SPEED = 6.8`, `SLIDE_FRICTION = 0.90`, `SLIDE_MIN_CRAWL_SPEED = 2.5`), hitbox height transition (`32 -> 18 px`), low-ceiling check preventing standing up inside tunnels, and X-axis `Obstacle` collision resolution.
     - **Stage 2 — Vertical Kinematics & Jump Mechanics**: `GRAVITY = 0.8`, `JUMP_FORCE = -13.0`, mid-air double jump (`DOUBLE_JUMP_RATIO = 0.75`), and Y-axis `Obstacle` / floor landing resolution.
     - **Stage 3 — Pit-Wall Confinement (`_resolve_pit_wall_collisions()`)**: Explain the `old_bottom <= floor_y` guard that prevents players who have already fallen below ground level from teleporting back onto solid ground, confining them cleanly between pit walls until death.
     - **Stage 4 — Dynamic Entity Updates**: Advancing `Ghost`s, spawning/updating `WillOWisp` projectiles from `WispGhost`, and ticking `GraveMonster` FSMs.
     - **Stage 5 — Collision Detection Primitives**:
       - `_rects_overlap()`: standard AABB-to-AABB overlap test for obstacles, pits/flames, ghosts, wisps, monsters, and items.
       - `_segment_intersects_rect()`: exact 2D line-segment vs. AABB intersection using orientation / Counter-Clockwise (`ccw`) predicates to test the rotating `LaserGhost` beam against the player's bounding box.
     - **Stage 6 — Termination & Observation Extraction**: Setting `GameEvents` (respecting `god_mode` during manual testing), checking `max_steps` / `GoalFlag`, and calling `_get_raw_state()`.

---

#### 6.2.4. Game Renderer (UI Drawing & Cultural Visuals)
- **Suggested Heading**: `\subsubsection{Game Renderer and Cultural Visualization}` (`\label{subsubsec:renderer}`)
- **Source Code**: `env/game_renderer.py`
- **Figures to Add**: Clean multi-panel `subfigure` showcase using the existing slide sprites (`sprite_1_background_sky.png`, `sprite_2_ground_pit_flame.png`, `sprite_3_tombstones.png`, `sprite_4_ghosts.png`, `sprite_5_monsters.png`, `sprite_6_garlic_khuevancac.png`, `sprite_7_pillars_platforms.png`, `sprite_8_moons.png`) — or a clean composite without slide headers/logos.
- **What to Write**:
  1. **Headless-First Lazy Initialization (`0..1`)**: `GameEnvironment._renderer` starts as `None` and only instantiates `GameRenderer` on the first `render()` call (`pygame.init()`, `24`-bit internal canvas + scaled display surface), guaranteeing zero rendering overhead during training and search.
  2. **60 FPS Layered Render Pipeline (`render(env)`)**:
     - Internal physics canvas (`800 × 400`) scaled via `pygame.transform.scale` to display window (`1400 × 700`) at `60 FPS` (`_clock.tick(60)`), keeping physics coordinates resolution-independent.
     - Horizontal camera tracking (`camera_x = max(0, player.x - 0.3 * canvas_width)`).
     - **$O(k)$ Camera Viewport Slicing**: Only drawing ground segments, pits, and entities visible within `[camera_x, camera_x + 800]`.
     - **Data-Driven Sky Caching (`SKY_CONFIGS_BY_LEVEL`)**: Pre-rendered cached sky surfaces (`_get_sky_surface()`) progressing in theme across Levels 1–8.
  3. **Vietnamese Cultural Visual Mapping** *(put the cultural-to-entity mapping here!)*:
     - Map abstract entities to their custom procedural pixel art: `Player` (*Hoá* in *áo dài* & *khăn đóng* carrying a Hội An lantern with dynamic forward lantern light), `WarmthItem` (*Củ Tỏi Trừ Tà* garlic bulb + sparkle/smoke pickup burst), `GoalFlag` (*Khuê Văn Các* pavilion with *Cửa Sổ Sao Khuê*), `Obstacle` styles (`"buddhist"` arch + *chữ Vạn*, `"cross"`, `"pillar"`, `"tablet"`/`"hanging"`), `LaserGhost` (*Nón Lá* + talisman/Bagua spirit), `WispGhost` (*Bạch Y Ma Nữ*), `QuyNhapTrang` & `CuongThi`, plus atmospheric blood moon, Ruyi clouds, and creeping ground fog.
  4. **Real-Time HUD & Event-Pumped Overlays**: `_draw_hud()` (level name, color-coded `Steps Left` countdown, garlic counter, God Mode badge) and `show_overlay()` / `show_game_over()` (semi-transparent banner with active Pygame event loop so the window never freezes).

---

#### 6.2.5. Weighted A\* Search Baseline
- **Suggested Heading**: `\subsubsection{Weighted A* Search Baseline}` (`\label{subsubsec:astar}`)
- **Source Code**: `core/base_planner.py`, `planner/astar_solver.py` *(on branch `game_frontend_dgn` / `main`)*
- **Figure to Add**: Adapt `diagram_astar_slide.png` into `figures/fig_astar_flow.png`.
- **What to Write**:
  1. **Model-Agnostic Interface (`BasePlanner`)**: `solve(env_factory) -> TrajectoryResult` (containing `solved`, `total_steps`, `actions`, and `TrajectoryStep` transitions), depending strictly on `BaseEnvironment`.
  2. **Search Objective & Priority Queue (`AStarPlanner`)**:
     - Min-heap (`heapq`) prioritizing $f(n) = g(n) + w \cdot h(n)$ with weight $w = 1.5$, path cost $g(n) = \text{step count}$, and admissible travel-time heuristic $h(n) = \text{dist\_to\_goal} / 4.0$ (since max walk speed is $4.0\text{ px/tick}$), capped at `max_expansions = 20000`.
  3. **State Expansion, Pruning & Replay**:
     - Clones deterministic simulator states via `copy.deepcopy(current_env)` across all 6 actions (`RIGHT`, `RIGHT_JUMP`, `JUMP`, `CROUCH`, `STAY`, `LEFT`).
     - Discards terminal non-goal states (`done and not events.reached_goal`).
     - Prunes redundant branches via a `visited` set keyed by `_state_key(state, step_count)`.
     - Replays the winning action sequence through a fresh `env_factory()` instance (`_build_trajectory()`) to verify determinism and produce a clean `TrajectoryResult` for solvability audits and visual replay.

---

### Section 6.3 — User Interface and Execution Modes *(lines 73–78 — Keep Concise)*

Avoid repeating `GameRenderer` internals from 6.2.4; focus strictly on **how users and experiments run the system**:
1. **Interactive GUI & Replay Modes (60 FPS)**:
   - `play_human.py`: manual keyboard playtesting, level switching, God Mode invincibility toggle, and end-of-episode overlay pause.
   - `play_agent.py`: visual evaluation of trained Tabular Q / Hybrid SARSA checkpoints with live HUD telemetry.
   - `scripts/play_astar.py`: visual playback of deterministic `TrajectoryResult` paths discovered by `AStarPlanner`.
2. **Headless Training & Batch Search Mode**:
   - Leaves `_renderer = None` (zero Pygame display initialization) for high-speed multi-seed RL training (`train.py`) and automated A\* solvability benchmarking.

---

## Compilation & Verification Command

Run two passes in `springer_lncs/` after each major edit to verify references and page layout:

```bash
cd /Users/DELL/Documents/4th_Year/MachineLearning/Mario_Agent/springer_lncs
/Library/TeX/texbin/pdflatex -interaction=nonstopmode main.tex
/Library/TeX/texbin/pdflatex -interaction=nonstopmode main.tex
```
