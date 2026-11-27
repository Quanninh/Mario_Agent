import copy
import heapq
from typing import Callable, List, Sequence, Tuple

from core.base_env import Action, BaseEnvironment, RawState
from core.base_planner import BasePlanner, TrajectoryResult, TrajectoryStep

class AStarPlanner(BasePlanner):
    """Forward Weighted A* solver running directly on a deterministic BaseEnvironment."""

    def __init__(
        self,
        weight: float = 1.5,
        max_expansions: int = 20000,
        actions: Sequence[int] = (
            Action.RIGHT,
            Action.RIGHT_JUMP,
            Action.JUMP,
            Action.CROUCH,
            Action.STAY,
            Action.LEFT,
        ),
    ) -> None:
        self.weight = weight
        self.max_expansions = max_expansions
        self.actions = tuple(actions)

    @staticmethod
    def _state_key(s: RawState, step_count: int) -> Tuple:
        """Lightly discretized state key for duplicate pruning."""
        return (
            int(s.player_x // 4),
            int(s.player_y // 4),
            round(s.velocity_x, 1),
            round(s.velocity_y, 1),
            s.is_grounded,
            s.can_double_jump,
            step_count // 2,
        )

    @staticmethod
    def _heuristic(s: RawState) -> float:
        """Estimated minimum ticks remaining to reach the goal."""
        return max(0.0, s.dist_to_goal) / 4.0

    @staticmethod
    def _build_trajectory(
        env_factory: Callable[[], BaseEnvironment], actions: Sequence[int]
    ) -> TrajectoryResult:
        env = env_factory()
        state = env.reset()
        steps: List[TrajectoryStep] = []
        for action in actions:
            next_state, events, done = env.step(action)
            steps.append(
                TrajectoryStep(
                    state=state,
                    action=action,
                    next_state=next_state,
                    events=events,
                    done=done,
                )
            )
            state = next_state

        return TrajectoryResult(
            solved=True,
            total_steps=len(actions),
            actions=list(actions),
            steps=steps,
        )

    def solve(self, env_factory: Callable[[], BaseEnvironment]) -> TrajectoryResult:
        root_env = env_factory()
        root_state = root_env.reset()

        tie_breaker = 0
        open_heap: List[Tuple[float, int, int, BaseEnvironment, Tuple[int, ...]]] = []
        h0 = self._heuristic(root_state)
        heapq.heappush(open_heap, (self.weight * h0, 0, tie_breaker, root_env, ()))

        visited = {self._state_key(root_state, 0)}
        expansions = 0

        while open_heap and expansions < self.max_expansions:
            _, g, _, current_env, path = heapq.heappop(open_heap)
            expansions += 1

            for action in self.actions:
                child_env = copy.deepcopy(current_env)
                next_state, events, done = child_env.step(action)
                new_path = path + (action,)

                if events.reached_goal:
                    return self._build_trajectory(env_factory, new_path)
                
                if done:
                    continue

                next_g = g + 1
                key = self._state_key(next_state, next_g)
                if key not in visited:
                    visited.add(key)
                    tie_breaker += 1
                    f = next_g + self.weight * self._heuristic(next_state)
                    heapq.heappush(open_heap, (f, next_g, tie_breaker, child_env, new_path))

        return TrajectoryResult(solved=False, total_steps=0, actions=[], steps=[])
