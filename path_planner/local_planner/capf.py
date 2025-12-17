from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from path_planner.utils import min_turn_radius_from_roll, roll_from_turning_radius


@dataclass
class CAPFCommand:
    velocity: np.ndarray
    heading: float
    roll: float
    lookahead: np.ndarray
    meta: dict


class CAPFPlanner:
    """
    Cauchy Artificial Potential Field (CAPF) for fixed-wing local avoidance.

    - Elliptical Cauchy potential aligned with relative velocity (minor axis || v_rel).
    - Rotational field to steer around the obstacle and escape local minima.
    - Dynamic repulsive gain scaled by relative speed and encounter angle.
    - Outputs a heading/velocity limited by minimum turn radius (bank limit).
    """

    def __init__(
        self,
        k_att: float,
        k_rep: float,
        rot_gain: float,
        ellipse_scale: float,
        safety_radius: float,
        cruise_speed: float,
        max_bank_deg: float,
        min_speed: float,
    ) -> None:
        self.k_att = float(k_att)
        self.k_rep = float(k_rep)
        self.rot_gain = float(rot_gain)
        self.ellipse_scale = float(ellipse_scale)
        self.safety_radius = float(safety_radius)
        self.cruise_speed = float(cruise_speed)
        self.min_speed = float(min_speed)
        self.max_bank_rad = math.radians(max_bank_deg)
        self.min_radius = min_turn_radius_from_roll(self.cruise_speed, self.max_bank_rad)
        self.max_yaw_rate = (self.cruise_speed / max(self.min_radius, 1e-3))

    def plan(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        goal: np.ndarray,
        static_obstacles: Sequence[Sequence[float]],
        dynamic_obstacle: Optional[dict],
        threat: Optional[dict],
        dt: float,
    ) -> CAPFCommand:
        pos = np.asarray(position, dtype=float)
        vel = np.asarray(velocity, dtype=float)
        goal_np = np.asarray(goal, dtype=float)
        att = self.k_att * (goal_np - pos)
        avoid = np.zeros(3, dtype=float)
        # Include dynamic obstacle primary
        if dynamic_obstacle is not None:
            avoid += self._avoid_dynamic(pos, vel, dynamic_obstacle)
        # Coarse static repulsion (AABB distance)
        for box in static_obstacles or []:
            avoid += self._avoid_box(pos, box)
        total = att + avoid
        if np.linalg.norm(total[:2]) < 1e-6:
            total = goal_np - pos
        desired_heading = math.atan2(total[1], total[0])
        yaw_rate_cmd = self._limit_yaw(desired_heading, heading, dt)
        new_heading = heading + yaw_rate_cmd * dt
        v_cmd = max(self.min_speed, self.cruise_speed)
        vel_cmd = np.array(
            [v_cmd * math.cos(new_heading), v_cmd * math.sin(new_heading), self._vz_toward(goal_np, pos)],
            dtype=float,
        )
        roll_cmd = roll_from_turning_radius(v_cmd, self._radius_from_yaw(v_cmd, yaw_rate_cmd))
        return CAPFCommand(
            velocity=vel_cmd,
            heading=new_heading,
            roll=roll_cmd,
            lookahead=pos + vel_cmd * dt,
            meta={"yaw_rate_cmd": yaw_rate_cmd},
        )

    # ------------------------------------------------------------ internals
    def _avoid_dynamic(self, pos: np.ndarray, vel: np.ndarray, dyn: dict) -> np.ndarray:
        center = np.asarray(dyn.get("position"), dtype=float)
        radius = float(dyn.get("radius", 0.0)) + self.safety_radius
        rel = center - pos
        rel_vel = np.asarray(dyn.get("velocity", np.zeros(3)), dtype=float) - vel
        rel_speed = float(np.linalg.norm(rel_vel[:2]))
        theta = math.atan2(rel_vel[1], rel_vel[0]) if rel_speed > 1e-3 else math.atan2(rel[1], rel[0])
        R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=float)
        xy_rot = R @ rel[:2]
        # Ellipse axes scale with relative speed to anticipate faster intruders
        a = self.ellipse_scale * (radius + 0.5 * rel_speed)
        b = 0.6 * a
        denom = 1.0 + (xy_rot[0] / b) ** 2 + (xy_rot[1] / a) ** 2
        # Encounter angle scaling
        eta = self._angle_between(rel[:2], rel_vel[:2])
        k_dyn = self.k_rep * (math.sin(0.5 * math.pi * math.cos(eta)) + 1.0) * (1.0 + rel_speed / max(self.cruise_speed, 1e-3))
        common = k_dyn / (denom * denom)
        fx = common * (2.0 * math.cos(theta) * xy_rot[0] / (b * b) + 2.0 * math.sin(theta) * xy_rot[1] / (a * a))
        fy = common * (2.0 * math.cos(theta) * xy_rot[1] / (a * a) - 2.0 * math.sin(theta) * xy_rot[0] / (b * b))
        rep = np.array([fx, fy], dtype=float)
        rot = np.array([-fy, fx], dtype=float)
        # Choose rotation direction w.r.t goal line
        los = rel
        goal_vec = rel - (pos - center)
        cross = goal_vec[0] * los[1] - goal_vec[1] * los[0]
        sign = -1.0 if cross < 0 else 1.0
        avoid_xy = rep + sign * self.rot_gain * rot
        # Vertical push (keep altitude offset)
        dz = rel[2]
        vz = 0.0
        if abs(dz) > 1e-3:
            vz = k_dyn * dz / (a * a + dz * dz)
        return np.array([avoid_xy[0], avoid_xy[1], vz], dtype=float)

    def _avoid_box(self, pos: np.ndarray, box: Sequence[float]) -> np.ndarray:
        arr = np.asarray(box, dtype=float).reshape(-1)
        if arr.size < 6:
            return np.zeros(3, dtype=float)
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5], dtype=float)
        rel = center - pos
        half = np.array([(xmax - xmin) * 0.5, (ymax - ymin) * 0.5, (zmax - zmin) * 0.5], dtype=float)
        dist_xy = np.linalg.norm(rel[:2])
        # Simple inverse-square repulsion with clamp
        margin = max(self.safety_radius, max(half[:2]))
        gain = self.k_rep * 0.6
        denom = max((dist_xy - margin), 5.0)
        rep_xy = gain * rel[:2] / (denom * denom)
        rep_z = gain * rel[2] / (denom * denom + half[2] * half[2])
        return np.array([rep_xy[0], rep_xy[1], rep_z], dtype=float)

    def _limit_yaw(self, desired: float, current: float, dt: float) -> float:
        d = self._wrap(desired - current)
        raw = d / max(dt, 1e-3)
        return max(-self.max_yaw_rate, min(self.max_yaw_rate, raw))

    def _wrap(self, ang: float) -> float:
        return (ang + math.pi) % (2.0 * math.pi) - math.pi

    def _angle_between(self, a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        cosv = float(np.dot(a, b) / (na * nb))
        cosv = max(-1.0, min(1.0, cosv))
        return math.acos(cosv)

    def _radius_from_yaw(self, speed: float, yaw_rate: float) -> float:
        if abs(yaw_rate) < 1e-6:
            return float("inf")
        return speed / abs(yaw_rate)

    def _vz_toward(self, goal: np.ndarray, pos: np.ndarray) -> float:
        dz = float(goal[2] - pos[2])
        return max(-6.0, min(6.0, 0.3 * dz))
