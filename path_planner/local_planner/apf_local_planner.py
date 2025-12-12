"""
Weighted Artificial Potential Field (APF) local planner.

The implementation follows Pavle et al. (2025) style direction/velocity
adaptive APF where each obstacle contribution is scaled according to the
relative bearing between the UAV velocity and obstacle vector as well as the
relative approach speed.  The formulation used in the project documentation:

    F_total = F_attractive + ( -∇(ω(θ, v_e) * U_rep) )

is captured by computing the gradient of the repulsive potential and applying
the dynamic weights before summing all obstacle terms.

The planner also supports a safety corridor constraint by inserting a virtual
force that keeps the UAV close to the global-path centerline while still
allowing sufficient lateral motion to dodge the obstacle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple
import math

import numpy as np

from path_planner.utils import angle_diff

Vector = np.ndarray


def _as_np3(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size < 3:
        pad = np.zeros(3, dtype=float)
        pad[: arr.size] = arr
        return pad
    return arr[:3]


def _norm_or_eps(vec: Vector, eps: float = 1e-6) -> float:
    return float(max(np.linalg.norm(vec), eps))


def _unit(vec: Vector) -> Vector:
    norm = _norm_or_eps(vec)
    return vec / norm


def _nearest_point_on_path(point: Vector, path: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return closest point on a polyline and its segment index."""
    if path is None or len(path) == 0:
        return point.copy(), 0
    pts = np.asarray(path, dtype=float)
    best_dist = float("inf")
    best_point = pts[0]
    best_idx = 0
    for idx in range(len(pts) - 1):
        a = pts[idx]
        b = pts[idx + 1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-12:
            proj = a
        else:
            t = np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0)
            proj = a + t * ab
        dist = float(np.linalg.norm(point - proj))
        if dist < best_dist:
            best_dist = dist
            best_point = proj
            best_idx = idx
    # Consider last waypoint as candidate
    end_dist = float(np.linalg.norm(point - pts[-1]))
    if end_dist < best_dist:
        return pts[-1], len(pts) - 1
    return best_point, best_idx


@dataclass
class ObstacleState:
    """Compact representation of an obstacle for APF computations."""

    position: Vector
    radius: float
    height: float = 0.0
    velocity: Vector = field(default_factory=lambda: np.zeros(3))
    weight: float = 1.0

    def as_tuple(self) -> Tuple[Vector, float, float]:
        return self.position, float(self.radius), float(self.height)

    def influence_vector(self, uav_pos: Vector) -> Tuple[Vector, float]:
        """Vector from obstacle surface towards UAV and effective distance."""
        center_vec = np.asarray(uav_pos, dtype=float) - self.position
        center_norm = _norm_or_eps(center_vec)
        direction = center_vec / center_norm
        clearance = max(center_norm - float(self.radius), 1e-3)
        vec_r = direction * clearance
        return vec_r, clearance

    def clone_with_velocity(self, velocity: Sequence[float]) -> "ObstacleState":
        new_vel = _as_np3(velocity)
        return ObstacleState(
            position=self.position.copy(),
            radius=self.radius,
            height=self.height,
            velocity=new_vel,
            weight=self.weight,
        )


def boxes_to_obstacles(
    boxes: Sequence[Sequence[float]],
    *,
    default_height: float = 0.0,
    weight: float = 1.0,
) -> List[ObstacleState]:
    obs: List[ObstacleState] = []
    for box in boxes or []:
        arr = np.asarray(box, dtype=float).reshape(-1)
        if arr.size < 6:
            continue
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        center = np.array(
            [(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5], dtype=float
        )
        dx = float(abs(xmax - xmin))
        dy = float(abs(ymax - ymin))
        radius = 0.5 * math.hypot(dx, dy)
        height = float(abs(zmax - zmin)) if arr.size >= 6 else default_height
        obs.append(ObstacleState(center, radius, height, np.zeros(3), weight))
    return obs


def dynamic_dict_to_obstacle(cfg: Optional[dict]) -> Optional[ObstacleState]:
    if not cfg:
        return None
    center = cfg.get("position_enu")
    if not center or len(center) < 3:
        return None
    radius = float(cfg.get("radius_m", 200.0))
    height = float(cfg.get("height_m", 0.0))
    base = np.asarray(center[:3], dtype=float)
    if height > 0.0:
        base = base.copy()
        base[2] = base[2] + height * 0.5
    speed = float(cfg.get("speed_mps", 0.0))
    heading = math.radians(float(cfg.get("heading_deg", 0.0)))
    climb = float(cfg.get("climb_rate_mps", 0.0))
    vel = np.array([speed * math.cos(heading), speed * math.sin(heading), climb], dtype=float)
    return ObstacleState(base, radius, height, vel, weight=1.5)


@dataclass
class APFCommand:
    velocity: Vector
    heading: float
    roll: float
    attractive_force: Vector
    repulsive_force: Vector
    corridor_force: Vector


class APFLocalPlanner:
    """Direction & velocity weighted APF planner."""

    def __init__(
        self,
        *,
        attractive_gain: float = 1.0,
        repulsive_gain: float = 12.0,
        direction_gamma: float = 2.0,
        velocity_gain: float = 1.5,
        influence_distance: float = 800.0,
        max_speed: float = 45.0,
        max_roll_deg: float = 35.0,
        damping: float = 0.25,
        corridor_path: Optional[Sequence[Sequence[float]]] = None,
        corridor_half_width: float = 0.0,
        corridor_gain: float = 8.0,
    ) -> None:
        self.k_att = float(attractive_gain)
        self.k_rep = float(repulsive_gain)
        self.gamma = float(direction_gamma)
        self.k_vel = float(velocity_gain)
        self.d_safe = max(float(influence_distance), 1.0)
        self.max_speed = max(float(max_speed), 1e-3)
        self.max_roll = math.radians(float(max_roll_deg))
        self.heading_gain = float(damping)
        self.corridor_half_width = max(float(corridor_half_width), 0.0)
        self.corridor_gain = float(corridor_gain)
        self.corridor_path = (
            np.asarray(list(corridor_path), dtype=float)
            if corridor_path is not None
            else None
        )
        self._target: Optional[np.ndarray] = None

    def set_target(self, target: Sequence[float]) -> None:
        self._target = _as_np3(target)

    def set_corridor(self, path: Sequence[Sequence[float]], half_width: float) -> None:
        self.corridor_path = np.asarray(path, dtype=float)
        self.corridor_half_width = max(float(half_width), 0.0)

    def _corridor_force(self, position: Vector) -> Vector:
        if self.corridor_half_width <= 0.0 or self.corridor_path is None:
            return np.zeros(3)
        closest, _ = _nearest_point_on_path(position, self.corridor_path)
        offset = position - closest
        lateral = float(np.linalg.norm(offset[:2]))
        if lateral <= 1e-3:
            return np.zeros(3)
        direction = offset / lateral
        if lateral <= self.corridor_half_width:
            ratio = lateral / max(self.corridor_half_width, 1e-3)
            gain = self.corridor_gain * (ratio ** 2)
            return -gain * direction
        excess = lateral - self.corridor_half_width
        gain = self.corridor_gain * (1.5 + excess / max(self.corridor_half_width, 1e-3))
        return -gain * direction

    def _attractive_force(self, position: Vector) -> Vector:
        if self._target is None:
            return np.zeros(3)
        return self.k_att * (self._target - position)

    def _repulsive_force(self, position: Vector, velocity: Vector, obstacles: Iterable[ObstacleState]) -> Vector:
        total = np.zeros(3)
        vel_norm = _norm_or_eps(velocity)
        for obs in obstacles or []:
            vec_r, dist = obs.influence_vector(position)
            if dist >= self.d_safe:
                continue
            vec_norm = _norm_or_eps(vec_r)
            if vec_norm <= 1e-6:
                continue
            base = self.k_rep * (1.0 / dist - 1.0 / self.d_safe) * (1.0 / (dist * dist))
            if base <= 0.0:
                continue
            dir_vec = vec_r / vec_norm
            cos_theta = 0.0
            if vel_norm > 1e-6:
                cos_theta = np.clip(float(np.dot(velocity, dir_vec)) / vel_norm, -1.0, 1.0)
            w_theta = 1.0 + self.gamma * ((1.0 + cos_theta) * 0.5)
            rel_vel = velocity - obs.velocity
            G = float(np.dot(rel_vel, dir_vec))
            w_vel = 2.0 + self.k_vel * math.tanh(G)
            omega = w_theta * w_vel * float(obs.weight)
            total += omega * base * dir_vec
        return total

    def _desired_heading(self, velocity: Vector) -> float:
        if np.linalg.norm(velocity[:2]) <= 1e-6:
            return 0.0
        return math.atan2(velocity[1], velocity[0])

    def plan(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
        current_heading: float,
        obstacles: Iterable[ObstacleState],
        dt: float = 1.0,
    ) -> APFCommand:
        pos = _as_np3(position)
        vel = _as_np3(velocity)
        attractive = self._attractive_force(pos)
        repulsive = self._repulsive_force(pos, vel, obstacles)
        corridor_force = self._corridor_force(pos)
        total_force = attractive + repulsive + corridor_force
        force_norm = _norm_or_eps(total_force)
        direction = total_force / force_norm
        desired_velocity = direction * self.max_speed
        heading_cmd = self._desired_heading(desired_velocity)
        heading_error = angle_diff(heading_cmd, current_heading)
        roll_cmd = np.clip(heading_error * self.heading_gain, -self.max_roll, self.max_roll)

        # Small damping so the velocity command respects the available thrust.
        blend = np.clip(float(dt) * 0.5, 0.0, 1.0)
        vel_cmd = vel * (1.0 - blend) + desired_velocity * blend

        return APFCommand(
            velocity=vel_cmd,
            heading=heading_cmd,
            roll=roll_cmd,
            attractive_force=attractive,
            repulsive_force=repulsive,
            corridor_force=corridor_force,
        )


class DynamicAPFPlanner(APFLocalPlanner):
    """APF planner with helper utilities for dynamic obstacle lists."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.dynamic_obstacles: List[ObstacleState] = []

    def update_dynamic_obstacles(self, obstacles: Iterable[ObstacleState]) -> None:
        self.dynamic_obstacles = list(obstacles or [])

    def plan_with_sets(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
        current_heading: float,
        static_obstacles: Iterable[ObstacleState],
        dynamic_obstacles: Optional[Iterable[ObstacleState]] = None,
        dt: float = 1.0,
    ) -> APFCommand:
        combined = list(static_obstacles or [])
        if dynamic_obstacles is None:
            combined.extend(self.dynamic_obstacles)
        else:
            combined.extend(dynamic_obstacles)
        return super().plan(position, velocity, current_heading, combined, dt=dt)
