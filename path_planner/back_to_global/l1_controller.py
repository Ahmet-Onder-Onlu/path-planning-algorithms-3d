"""
L1 lateral guidance utilities for recovery navigation.

The controller computes a desired heading and roll angle that keeps the platform
on a virtual circle with radius ``L1`` around the target waypoint.  The logic is
based on the standard fixed-wing L1 guidance law and provides smooth commands
for the simplified recovery procedure implemented in :mod:`integration_example`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import math

import numpy as np

from path_planner.utils import angle_diff, g


Vector = np.ndarray


def _as_np(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size < 3:
        pad = np.zeros(3, dtype=float)
        pad[: arr.size] = arr
        return pad
    return arr[:3]


@dataclass
class L1Command:
    velocity: Vector
    heading: float
    roll: float
    target: Vector


class L1NavigationController:
    """Minimal L1 controller for lateral guidance."""

    def __init__(self, *, l1_distance: float = 120.0, max_bank_deg: float = 35.0) -> None:
        self.l1_distance = max(float(l1_distance), 1.0)
        self.max_bank = math.radians(float(max_bank_deg))

    def compute(self, position: Sequence[float], velocity: Sequence[float], target: Sequence[float]) -> L1Command:
        pos = _as_np(position)
        vel = _as_np(velocity)
        tgt = _as_np(target)
        vec = tgt - pos
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            heading = math.atan2(vel[1], vel[0]) if np.linalg.norm(vel[:2]) > 1e-6 else 0.0
            return L1Command(velocity=vel, heading=heading, roll=0.0, target=tgt)
        speed = max(float(np.linalg.norm(vel[:2])), 1.0)
        heading_current = math.atan2(vel[1], vel[0])
        heading_cmd = math.atan2(vec[1], vec[0])
        heading_error = angle_diff(heading_cmd, heading_current)
        lateral_acc = 2.0 * speed * speed / self.l1_distance * math.sin(heading_error)
        roll = math.atan2(lateral_acc, g)
        roll = np.clip(roll, -self.max_bank, self.max_bank)
        direction = vec / dist
        vel_cmd = direction * speed
        return L1Command(velocity=vel_cmd, heading=heading_cmd, roll=roll, target=tgt)


class L1RecoveryPlanner:
    """Tracks a path (or single target) using the L1 guidance law."""

    def __init__(
        self,
        *,
        l1_distance: float = 150.0,
        max_bank_deg: float = 35.0,
        cruise_speed: float = 45.0,
    ) -> None:
        self.controller = L1NavigationController(l1_distance=l1_distance, max_bank_deg=max_bank_deg)
        self.cruise_speed = float(cruise_speed)
        self.path: Optional[np.ndarray] = None
        self._target_index: int = 0
        self._manual_target: Optional[np.ndarray] = None

    def set_path(self, points: Sequence[Sequence[float]]) -> None:
        if points is None:
            self.path = None
            self._target_index = 0
            return
        self.path = np.asarray(points, dtype=float)
        self._target_index = 0 if len(self.path) else 0

    def set_target_index(self, index: int) -> None:
        self._target_index = max(0, int(index))

    def set_manual_target(self, point: Sequence[float]) -> None:
        self._manual_target = _as_np(point)

    def current_target(self) -> Optional[np.ndarray]:
        if self._manual_target is not None:
            return self._manual_target
        if self.path is None or len(self.path) == 0:
            return None
        idx = np.clip(self._target_index, 0, len(self.path) - 1)
        return self.path[idx]

    def advance_if_reached(self, position: Sequence[float], radius: float = 50.0) -> None:
        target = self.current_target()
        if target is None:
            return
        dist = float(np.linalg.norm(_as_np(position) - target))
        if dist <= radius and self.path is not None and self._target_index < len(self.path) - 1:
            self._target_index += 1
            if self._target_index == len(self.path) - 1:
                self._manual_target = None

    def is_finished(self) -> bool:
        if self._manual_target is not None:
            return False
        if self.path is None or len(self.path) == 0:
            return True
        return self._target_index >= len(self.path) - 1

    def plan(self, position: Sequence[float], velocity: Sequence[float]) -> L1Command:
        target = self.current_target()
        if target is None:
            vel = _as_np(velocity)
            heading = math.atan2(vel[1], vel[0]) if np.linalg.norm(vel[:2]) > 1e-6 else 0.0
            return L1Command(velocity=vel, heading=heading, roll=0.0, target=_as_np(position))
        cmd = self.controller.compute(position, velocity, target)
        speed = float(np.linalg.norm(cmd.velocity))
        if speed < self.cruise_speed:
            direction = cmd.velocity / max(speed, 1e-6)
            cmd.velocity = direction * self.cruise_speed
        return cmd
