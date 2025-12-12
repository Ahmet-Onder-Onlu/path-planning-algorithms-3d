"""
L1 navigation placeholders.

The detailed L1 lateral-directional controller has been removed in favour of
stubs that keep the rest of the system compiling. The helpers here simply
point the vehicle towards the supplied waypoint with constant speed so that
new guidance laws can be added later on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


def _unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.zeros_like(vec)
    return vec / norm


@dataclass
class L1NavigationController:
    """Simple waypoint tracker placeholder."""

    l1_distance: float = 50.0
    l1_period: float = 17.0
    l1_damping: float = 0.75
    max_bank_angle: float = 45.0
    cruise_speed: float = 25.0

    def plan_navigation(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        previous_waypoint: np.ndarray,
        next_waypoint: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, bool]:
        """Return a straight-line command toward the next waypoint."""
        target_vec = np.asarray(next_waypoint, dtype=float) - np.asarray(uav_position, dtype=float)
        direction = _unit_vector(target_vec)
        speed = float(np.linalg.norm(uav_velocity)) or self.cruise_speed
        vel_cmd = direction * speed
        heading = math.atan2(direction[1], direction[0]) if np.linalg.norm(direction) > 0 else uav_heading
        return vel_cmd, heading, 0.0, bool(np.linalg.norm(target_vec) < 5.0)


@dataclass
class L1RecoveryPlanner:
    """Minimal wrapper preserving the old API surface."""

    controller: L1NavigationController

    def plan_recovery_to_global_path(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        target_waypoint: np.ndarray,
        prev_waypoint: np.ndarray,
        next_waypoint: np.ndarray,
    ) -> Tuple[np.ndarray, float, float]:
        """Delegate to the navigation controller."""
        vel, heading, roll, _ = self.controller.plan_navigation(
            uav_position,
            uav_velocity,
            uav_heading,
            current_roll,
            prev_waypoint,
            target_waypoint,
        )
        return vel, heading, roll
