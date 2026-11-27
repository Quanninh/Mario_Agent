import argparse
import sys
import time
from pathlib import Path

import pygame

# Ensure project root is on sys.path when running directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env import create_env
from planner.astar_solver import AStarPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve a level with A* and replay it in Pygame.")
    parser.add_argument("--level", type=int, default=7, help="Level ID (default: 7)")
    parser.add_argument("--seed", type=int, default=42, help="Level seed (default: 42)")
    parser.add_argument("--weight", type=float, default=1.5, help="Weighted A* factor (default: 1.5)")
    parser.add_argument("--max-expansions", type=int, default=20000, help="Max A* expansions")
    parser.add_argument("--fps", type=int, default=60, help="Replay FPS (default: 60)")
    args = parser.parse_args()

    env_fn = lambda: create_env(level_id=args.level, seed=args.seed)
    print(f"Solving Level {args.level} (seed={args.seed}) with A*...")
    result = AStarPlanner(weight=args.weight, max_expansions=args.max_expansions).solve(env_fn)

    if not result.solved:
        print("A* could not find a solution within max_expansions.")
        return

    print(f"Solved in {result.total_steps} steps! Launching Pygame replay...")
    env = env_fn()
    env.reset()
    env.render()  # Initialize Pygame display before polling events

    try:
        for action in result.actions:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
            _, events, done = env.step(action)
            env.render()
            time.sleep(1.0 / args.fps)
            if done:
                env.show_game_over(events)
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
