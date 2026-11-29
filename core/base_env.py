from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional

class Action:
    """Discrete action space for the Mario agent."""
    STAY = 0
    LEFT = 1
    JUMP = 2
    RIGHT = 3
    RIGHT_JUMP = 4
    CROUCH = 5

    NUM_ACTIONS = 6

@dataclass
class RawState:
    """Continuous physical state of the game world."""

    # 1. Player Kinematics & Posture
    player_x: float = 0.0                   # Hoá's current horizontal position
    player_y: float = 0.0                   # Hoá's current vertical position
    velocity_x: float = 0.0                 # Current horizontal velocity (momentum / slide)
    velocity_y: float = 0.0                 # Current vertical velocity (gravity / jump)
    is_grounded: bool = True                # True if standing on ground or tombstone
    can_double_jump: bool = False           # True ONLY when in mid-air with second jump available
    is_crouching: bool = False              # True when Hoá is ducking or sliding with low hitbox

    # 2. Obstacles & Platforms
    dist_to_obstacle: float = -1.0          # Distance to nearest obstacle ahead (-1 if none)
    obstacle_height: float = 0.0            # Height of the nearest obstacle ahead
    obstacle_width: float = 0.0             # Width of the nearest obstacle ahead
    obstacle_dy: float = 0.0                # nearest_obs.y - player.y (0 if none)

    # 3. Pit & Flame Hazards
    dist_to_pit: float = -1.0               # Distance to nearest grave pit ahead (-1 if none)
    pit_width: float = 0.0                  # Width of nearest pit (px) (0 if none)
    pit_fire_state: int = 0                 # 0: Safe/Off, 1: Warning embers, 2: Lethal flame
    pit_fire_cycle: float = 0.0             # Progress in 100-tick fire cycle: [0.0 -> 1.0]
    pit_fire_countdown: float = 0.0         # Exact ticks remaining until next phase change

    # 4. Ghost Patrol & Wave Kinematics
    dist_to_ghost: float = -1.0             # Distance to nearest hovering ghost ahead (-1 if none)
    ghost_y: float = 0.0                    # Y-position of that ghost (0 if none)
    ghost_vx: float = 0.0                   # Ghost horizontal velocity (<0 = advancing, >0 = retreating)
    ghost_vy: float = 0.0                   # Ghost vertical sinusoidal velocity (<0 = ascending)

    # 5. Rotating Laser Specter Hazard
    dist_to_laser: float = -1.0             # Distance to nearest overlapping laser beam (-1 if none)
    laser_angle: float = -1.0               # Current angle of nearest upcoming laser [0, 2pi), -1 if none
    laser_rot_speed: float = 0.0            # Laser rotation speed & direction (rad/tick)
    laser_is_blocking: bool = False         # True if laser beam is sweeping across ground/jumping path

    # 6. Will-o'-the-Wisp Projectiles & WispGhost
    dist_to_wisp: float = -1.0              # Distance to nearest threatening wisp (-1 if none)
    wisp_dir: int = 0                       # 1: Ahead (in front), -1: Behind (chasing), 0: None
    wisp_y: float = 0.0                     # Y-position of nearest threatening wisp (0 if none)
    wisp_vx: float = 0.0                    # Horizontal velocity of nearest threatening wisp
    wisp_vy: float = 0.0                    # Vertical velocity of nearest threatening wisp
    wisp_is_grounded: bool = False          # True if wisp is rolling along the grass floor
    wisp_charging: bool = False             # True if a nearby WispGhost (<=150px) is charging
    wisp_ghost_charging: bool = False       # True if any upcoming WispGhost is charging a cast

    # 7. Grave Monsters (Cương Thi & Quỷ Nhập Tràng)
    dist_to_monster: float = -1.0           # Distance to active/emerging monster ahead (-1 if none)
    monster_type: Optional[str] = None      # "cuong_thi" or "quy_nhap_trang" or None
    monster_state: int = 0                  # 0: DORMANT, 1: EMERGING, 2: ACTIVE
    monster_y: float = 0.0                  # Y-position of that monster
    monster_vx: float = 0.0                 # Horizontal velocity (<0 = charging left)
    monster_vy: float = 0.0                 # Vertical velocity (<0 = hopping/airborne)
    monster_is_grounded: bool = True        # True if monster is on ground, False if airborne
    dist_to_monster_trigger: float = -1.0   # Distance to sleeping monster's grave trigger (<0 if none)

    # 8. Items & Destination
    dist_to_item: float = -1.0              # Distance to nearest warmth item ahead (-1 if none)
    dist_to_goal: float = 0.0               # Distance remaining to Hoá's home

    

@dataclass
class GameEvents:
    """Events occurring in the current step (used by RewardStrategy)."""
    dx: float = 0.0               # Horizontal distance traveled this tick
    reached_goal: bool = False    # True if Hoá reached home [WIN]
    fell_in_pit: bool = False     # True if Hoá fell into a grave pit [DIE]
    hit_obstacle: bool = False    # True if Hoá bumped into a tombstone side
    hit_ghost: bool = False       # True if Hoá touched a floating ghost [DIE]
    hit_fire: bool = False        # True if Hoá touched an active flame jet [DIE]
    hit_laser: bool = False       # True if Hoá touched a ghost's eye laser [DIE]
    hit_wisp: bool = False        # True if Hoá touched a will-o'-the-wisp projectile [DIE]
    hit_monster: bool = False     # True if Hoá touched an emerging or active grave monster [DIE]
    monster_type: Optional[str] = None  # Specific monster type: "cuong_thi" or "quy_nhap_trang"
    collected_item: bool = False  # True if Hoá collected a warmth item [BONUS]
    died: bool = False            # True if Hoá died by any lethal hazard [DIE]

    @property
    def is_death(self) -> bool:
        return (
            self.died
            or self.fell_in_pit
            or self.hit_ghost
            or self.hit_fire
            or self.hit_laser
            or self.hit_wisp
            or self.hit_monster
        )

class BaseEnvironment(ABC):
    """Abstract interface that any Mario environment must implement."""

    @abstractmethod
    def reset(self) -> RawState:
        """Reset the game to initial state and return starting RawState."""
        pass

    @abstractmethod
    def step(self, action: int) -> Tuple[RawState, GameEvents, bool]: 
        """
        Execute one action tick.
        Returns:
            - next_state (RawState): New physical measurements
            - events (GameEvents): Game occurrences this tick
            - done (bool): True if game over (death or win)
        """
        pass

    @abstractmethod
    def render(self) -> None:
        """Draw the game on screen (Pygame window)."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Clean up Pygame window and resources."""
        pass
