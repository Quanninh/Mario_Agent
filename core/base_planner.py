from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List

from core.base_env import BaseEnvironment, GameEvents, RawState

@dataclass
class TrajectoryStep:
    """Single transition in a solved expert trajectory."""
    state: RawState
    action: int
    next_state: RawState
    events: GameEvents
    done: bool

@dataclass
class TrajectoryResult:
    """Model-agnostic output consumable by DQN, Q-Learning, SARSA, or Hybrid."""
    solved: bool
    total_steps: int
    actions: List[int]
    steps: List[TrajectoryStep]

class BasePlanner(ABC):
    """Abstract interface for trajectory planners (A*, Beam Search, etc.)."""
    @abstractmethod
    def solve(self, env_factory: Callable[[], BaseEnvironment]) -> TrajectoryResult:
        """Find a winning trajectory for the environment created by env_factory."""
        pass

