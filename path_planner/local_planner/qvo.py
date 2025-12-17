from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from path_planner.utils import min_turn_radius_from_roll, roll_from_turning_radius


@dataclass
class QVOCommand:
    velocity: np.ndarray
    heading: float
    roll: float
    lookahead: np.ndarray
    meta: dict


class QuaternionVOPlanner:
    """
    Simplified quaternion-based 3D Velocity Obstacle (VO) avoidance for fixed-wing UAVs.

    - Uses 3D-VO cone check to detect collision risk with dynamic obstacle (spherical model).
    - Samples avoidance directions on multiple planes around current velocity, limited by max bank/min turn radius.
    - Keeps speed constant; outputs heading/roll consistent with fixed-wing kinematics.
    - Represents task hierarchy implicitly: avoidance heading supersedes goal heading when risk is present.
    """

    def __init__(
        self,
        safety_radius: float,
        detection_range_m: float,
        cruise_speed: float,
        max_bank_deg: float,
        plane_angles_deg: Sequence[float],
        alpha_max_deg: float,
        vz_gain: float = 0.25,
    ) -> None:
        self.safety_radius = float(safety_radius)
        self.detection_range = float(detection_range_m)
        self.speed = float(cruise_speed)
        self.max_bank_rad = math.radians(max_bank_deg)
        self.alpha_max = math.radians(alpha_max_deg)
        self.vz_gain = float(vz_gain)
        # Precompute plane rotations (around forward axis)
        self.plane_angles = [math.radians(a) for a in plane_angles_deg] or [0.0, math.radians(45.0), -math.radians(45.0)]

    # ------------------------------------------------------------------ public
    def plan(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        goal: np.ndarray,
        dynamic_obstacle: Optional[dict],
        dt: float,
    ) -> QVOCommand:
        pos = np.asarray(position, dtype=float)
        vel = np.asarray(velocity, dtype=float)
        speed = float(np.linalg.norm(vel[:2]))
        if speed < 1e-3:
            speed = self.speed
            vel = np.array([speed * math.cos(heading), speed * math.sin(heading), 0.0], dtype=float)
        goal_np = np.asarray(goal, dtype=float)
        risk, vo_params = self._detect_vo_risk(pos, vel, dynamic_obstacle)
        if risk:
            avoid_dir, alpha_used = self._select_avoidance_direction(vel, vo_params)
            desired_heading = math.atan2(avoid_dir[1], avoid_dir[0])
        else:
            diff = goal_np - pos
            desired_heading = math.atan2(diff[1], diff[0])
            alpha_used = 0.0
        yaw_rate_cmd = self._limit_yaw(desired_heading, heading, dt)
        new_heading = heading + yaw_rate_cmd * dt
        v_cmd = speed if speed > 1e-3 else self.speed
        vel_cmd = np.array(
            [v_cmd * math.cos(new_heading), v_cmd * math.sin(new_heading), self._vz_toward(goal_np, pos)],
            dtype=float,
        )
        turn_radius = self._radius_from_yaw(v_cmd, yaw_rate_cmd)
        roll_cmd = roll_from_turning_radius(v_cmd, turn_radius)
        return QVOCommand(
            velocity=vel_cmd,
            heading=new_heading,
            roll=roll_cmd,
            lookahead=pos + vel_cmd * dt,
            meta={
                "risk": risk,
                "alpha_used_rad": alpha_used,
                "yaw_rate_cmd": yaw_rate_cmd,
            },
        )

    # --------------------------------------------------------------- internals
    def _detect_vo_risk(
        self, pos: np.ndarray, vel: np.ndarray, dyn: Optional[dict]
    ) -> Tuple[bool, Optional[dict]]:
        if dyn is None:
            return False, None
        center = np.asarray(dyn.get("position", np.zeros(3)), dtype=float)
        radius = float(dyn.get("radius", 0.0))
        obs_vel = np.asarray(dyn.get("velocity", np.zeros(3)), dtype=float)
        rel = center - pos
        dist = float(np.linalg.norm(rel))
        if dist > self.detection_range:
            return False, None
        r_coll = radius + self.safety_radius
        if dist <= r_coll:
            return True, {"rel": rel, "rel_vel": obs_vel - vel, "r_coll": r_coll}
        rel_vel = obs_vel - vel
        rel_speed = float(np.linalg.norm(rel_vel))
        if rel_speed < 1e-6:
            return False, None
        eta_vo = math.asin(max(0.0, min(1.0, r_coll / dist)))
        # Check if relative velocity points into collision cone
        cosang = float(np.dot(rel_vel, rel) / (rel_speed * dist))
        in_cone = cosang > math.cos(eta_vo)
        return in_cone, {"rel": rel, "rel_vel": rel_vel, "r_coll": r_coll, "eta_vo": eta_vo, "dist": dist}

    def _select_avoidance_direction(self, vel: np.ndarray, params: Optional[dict]) -> Tuple[np.ndarray, float]:
        if params is None:
            return vel / max(np.linalg.norm(vel), 1e-6), 0.0
        v_hat = vel / max(np.linalg.norm(vel), 1e-6)
        rel = params["rel"]
        eta_vo = float(params.get("eta_vo", 0.0))
        best_dir = v_hat
        best_alpha = float("inf")
        # Build local frame around current velocity
        forward = v_hat
        up = np.array([0.0, 0.0, 1.0], dtype=float)
        side = np.cross(up, forward)
        if np.linalg.norm(side) < 1e-6:
            side = np.array([1.0, 0.0, 0.0], dtype=float)
        side /= np.linalg.norm(side)
        up = np.cross(forward, side)
        up /= max(np.linalg.norm(up), 1e-6)

        for plane_ang in self.plane_angles:
            # Rotate "up" around forward to create plane normal
            n_plane = self._rotate_axis(up, forward, plane_ang)
            # Sample deflection angles within alpha_max
            for alpha in np.linspace(-self.alpha_max, self.alpha_max, num=11):
                cand_dir = self._rotate_axis(forward, n_plane, alpha)
                if self._outside_vo(cand_dir, params, eta_vo):
                    alpha_abs = abs(alpha)
                    if alpha_abs < best_alpha:
                        best_alpha = alpha_abs
                        best_dir = cand_dir
                        if alpha_abs < 1e-3:
                            break
        # If none found, push to maximum deflection away from obstacle bearing
        if best_alpha == float("inf"):
            bearing = math.atan2(rel[1], rel[0])
            current_heading = math.atan2(forward[1], forward[0])
            sign = -1.0 if self._wrap(current_heading - bearing) >= 0 else 1.0
            cand_dir = self._rotate_axis(forward, up, sign * self.alpha_max)
            best_dir = cand_dir
            best_alpha = self.alpha_max
        return best_dir / max(np.linalg.norm(best_dir), 1e-6), best_alpha

    def _outside_vo(self, dir_vec: np.ndarray, params: dict, eta_vo: float) -> bool:
        rel = params["rel"]
        r_coll = float(params["r_coll"])
        dist = float(np.linalg.norm(rel))
        if dist <= r_coll:
            return False
        # Treat candidate velocity as new relative velocity (same speed)
        rel_speed = float(np.linalg.norm(dir_vec))
        if rel_speed < 1e-6:
            return False
        cosang = float(np.dot(dir_vec, rel) / (rel_speed * dist))
        return cosang <= math.cos(eta_vo)

    def _rotate_axis(self, vec: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
        axis = axis / max(np.linalg.norm(axis), 1e-6)
        c = math.cos(angle)
        s = math.sin(angle)
        dot = np.dot(axis, vec)
        return vec * c + np.cross(axis, vec) * s + axis * dot * (1 - c)

    def _limit_yaw(self, desired: float, current: float, dt: float) -> float:
        d = self._wrap(desired - current)
        yaw_rate_max = self.speed / max(min_turn_radius_from_roll(self.speed, self.max_bank_rad), 1e-3)
        raw = d / max(dt, 1e-3)
        return max(-yaw_rate_max, min(yaw_rate_max, raw))

    def _wrap(self, ang: float) -> float:
        return (ang + math.pi) % (2.0 * math.pi) - math.pi

    def _radius_from_yaw(self, speed: float, yaw_rate: float) -> float:
        if abs(yaw_rate) < 1e-6:
            return float("inf")
        return speed / abs(yaw_rate)

    def _vz_toward(self, goal: np.ndarray, pos: np.ndarray) -> float:
        dz = float(goal[2] - pos[2])
        return max(-6.0, min(6.0, self.vz_gain * dz))
