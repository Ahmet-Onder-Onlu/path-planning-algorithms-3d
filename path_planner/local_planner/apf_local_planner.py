"""
Placeholder local planner interfaces.

The original Adaptive/CAPF implementations have been removed so that the new
local avoidance algorithms can be written from scratch without legacy logic.
The lightweight stubs keep the public API intact and simply pass through the
current velocity so that the rest of the pipeline can continue to run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


Obstacle = Sequence[float]


@dataclass
class APFLocalPlanner:
    """Minimal stand-in for the former CAPF implementation."""

    max_speed: float = 55.0
    k_att: float = 1.0
    k_rep: float = 1.0
    influence_radius: float = 250.0
    parameters: Dict[str, Any] = field(default_factory=dict)

    def plan(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        waypoint: np.ndarray,
        obstacles: Optional[List[Obstacle]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Return the current velocity unchanged.

        This is intentionally simple so the caller can keep running while the
        new algorithm is implemented.
        """
        return np.asarray(uav_velocity, dtype=float)

    def plan_adaptive(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        waypoint: np.ndarray,
        goal: np.ndarray,
        obstacles: Optional[List[Obstacle]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Adaptive mode placeholder that just forwards to plan()."""
        return self.plan(
            uav_position,
            uav_velocity,
            waypoint,
            obstacles=obstacles,
            obstacle_velocities=obstacle_velocities,
        )

    def analyze_environment(
        self,
        uav_position: np.ndarray,
        obstacles: Optional[List[Obstacle]] = None,
    ) -> Dict[str, float]:
        """Return neutral metrics that callers may still expect."""
        return {
            "num_obstacles": float(len(obstacles or [])),
            "avg_distance": self.influence_radius,
            "min_distance": self.influence_radius,
        }


class DynamicAPFPlanner(APFLocalPlanner):
    """
    Compatibility subclass kept for import paths.

    The dynamic tuning hooks are intentionally no-ops until the new algorithm
    is implemented.
    """

    def set_dynamic_parameters(
        self,
        distance_to_goal: float,
        num_obstacles: float,
        avg_obstacle_distance: float,
    ) -> None:
        """Store last-seen metrics for debugging purposes only."""
        self.parameters.update(
            {
                "distance_to_goal": float(distance_to_goal),
                "num_obstacles": float(num_obstacles),
                "avg_obstacle_distance": float(avg_obstacle_distance),
            }
        )
