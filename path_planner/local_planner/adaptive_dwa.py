"""
Lightweight adaptive DWA placeholder.

The original project used a fairly involved Dynamic Window Approach (DWA)
implementation.  For the purposes of this repository we keep a compact,
vector-based variant that still honours the public API so other modules can
rely on :func:`plan_adaptive_dwa_path` and :class:`AdaptiveDWAPlanner`.

The planner interpolates between the current velocity and a desired velocity
that points towards the target waypoint while respecting configurable
acceleration limits.  Even though it is much simpler than the original
algorithm, it still provides smooth commands for offline simulations and the
PNG visualisations requested by the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence
import math

import numpy as np


Vector = np.ndarray


def _as_np(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size < 3:
        pad = np.zeros(3, dtype=float)
        pad[: arr.size] = arr
        return pad
    return arr[:3]


@dataclass
class DWACommand:
    velocity: Vector
    heading: float
    target: Vector


class AdaptiveDWAPlanner:
    """Very small adaptive DWA controller for testing."""

    def __init__(
        self,
        *,
        max_speed: float = 45.0,
        accel_limit: float = 6.0,
        decel_limit: float = 8.0,
    ) -> None:
        self.max_speed = float(max_speed)
        self.accel = float(accel_limit)
        self.decel = float(decel_limit)
        self._target: Optional[np.ndarray] = None

    def set_target(self, waypoint: Sequence[float]) -> None:
        self._target = _as_np(waypoint)

    def plan(self, position: Sequence[float], velocity: Sequence[float], dt: float = 1.0) -> DWACommand:
        pos = _as_np(position)
        vel = _as_np(velocity)
        if self._target is None:
            desired = vel
        else:
            diff = self._target - pos
            dist = float(np.linalg.norm(diff))
            if dist < 1e-3:
                desired = np.zeros(3)
            else:
                desired = diff / dist * self.max_speed
        dv = desired - vel
        limit = self.accel * float(dt)
        for axis in range(3):
            dv_axis = dv[axis]
            limit_axis = limit if dv_axis >= 0 else self.decel * float(dt)
            dv[axis] = np.clip(dv_axis, -limit_axis, limit_axis)
        cmd_vel = vel + dv
        speed = float(np.linalg.norm(cmd_vel))
        if speed > self.max_speed:
            cmd_vel = cmd_vel / speed * self.max_speed
        heading = math.atan2(cmd_vel[1], cmd_vel[0]) if np.linalg.norm(cmd_vel[:2]) > 1e-6 else 0.0
        return DWACommand(velocity=cmd_vel, heading=heading, target=self._target if self._target is not None else pos)


def plan_adaptive_dwa_path(
    waypoints: Iterable[Sequence[float]],
    *,
    dt: float = 1.0,
    max_speed: float = 45.0,
    accel_limit: float = 6.0,
) -> List[np.ndarray]:
    """Generate a smoothed path through waypoints using the simplified DWA."""
    pts = [_as_np(p) for p in waypoints]
    if not pts:
        return []
    planner = AdaptiveDWAPlanner(max_speed=max_speed, accel_limit=accel_limit)
    trajectory: List[np.ndarray] = [pts[0].copy()]
    vel = np.zeros(3)
    for wp in pts[1:]:
        planner.set_target(wp)
        for _ in range(max(1, int(2.0 / max(dt, 1e-3)))):
            cmd = planner.plan(trajectory[-1], vel, dt=dt)
            vel = cmd.velocity
            next_pos = trajectory[-1] + vel * dt
            trajectory.append(next_pos)
            if np.linalg.norm(next_pos - wp) < 1.0:
                break
    return trajectory
