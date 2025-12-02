"""
Cauchy-based Artificial Potential Field (CAPF) escape planner.

Implements the elliptical potential field described by Srivastava et al.
for dynamic obstacle avoidance. The planner steers toward a local target
extracted from the global path while reacting to close-range obstacles via
repulsive plus rotational forces. The attractive and repulsive components
run in the body frame whose X-axis always points toward the relative
velocity between the UAV and the obstacle so that the minor axis of the
elliptic contour aligns with the closing direction.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple, Optional
import math

import numpy as np

from path_planner.utils import (
    euclid,
    heading_xy,
    pitch_angle,
    angle_diff,
    required_turning_radius_chord,
    roll_from_turning_radius,
)
from path_planner.graphs.prm import segment_in_obstacle


def _obstacle_center(obs: Sequence[float]) -> np.ndarray:
    arr = np.asarray(obs, dtype=float).reshape(-1)
    if arr.size >= 6:
        return np.array(
            [(arr[0] + arr[3]) * 0.5, (arr[1] + arr[4]) * 0.5, (arr[2] + arr[5]) * 0.5],
            dtype=float,
        )
    if arr.size >= 5:
        return np.array([arr[0], arr[1], arr[2] + 0.5 * arr[4]], dtype=float)
    return np.zeros(3, dtype=float)


def _limit_kinematics(
    p: np.ndarray,
    q: np.ndarray,
    prev_heading: float,
    speed: float,
    r_min: float,
    max_pitch_deg: float,
    max_roll_deg: float,
    max_yaw_deg: float,
) -> Tuple[np.ndarray, float, bool]:
    """Clamp maneuver to UAV kinematic limits."""
    h_des = heading_xy(p, q)
    d_yaw = angle_diff(h_des, prev_heading)
    max_dyaw = math.radians(float(max_yaw_deg))
    if abs(d_yaw) > max_dyaw:
        h_des = prev_heading + math.copysign(max_dyaw, d_yaw)
        step = float(np.linalg.norm(q[:2] - p[:2]))
        q = np.array(
            [
                p[0] + step * math.cos(h_des),
                p[1] + step * math.sin(h_des),
                q[2],
            ],
            dtype=float,
        )

    chord = max(1e-3, float(np.linalg.norm(q[:2] - p[:2])))
    r_req = required_turning_radius_chord(chord, angle_diff(h_des, prev_heading))
    if r_req < r_min - 1e-6:
        return p, prev_heading, False

    roll_rad = roll_from_turning_radius(speed, r_req)
    if abs(math.degrees(roll_rad)) > max_roll_deg + 1e-6:
        return p, prev_heading, False

    pit = abs(math.degrees(pitch_angle(p, q)))
    if pit > max_pitch_deg + 1e-6:
        horiz = max(1e-6, float(np.linalg.norm(q[:2] - p[:2])))
        max_dz = math.tan(math.radians(max_pitch_deg)) * horiz
        dz = float(q[2] - p[2])
        dz = max(-max_dz, min(max_dz, dz))
        q = np.array([q[0], q[1], p[2] + dz], dtype=float)
    return q, h_des, True


def _ellipse_forces(
    p: np.ndarray,
    obs: Sequence[float],
    k_rep: float,
    axes: Tuple[float, float, float],
    uav_vel: np.ndarray,
    obs_vel: Optional[np.ndarray],
    rot_gain: float,
    target_vec: np.ndarray,
) -> np.ndarray:
    """Return repulsive + rotational CAPF force."""
    center = _obstacle_center(obs)
    rel = uav_vel - (obs_vel if obs_vel is not None else 0.0)
    rel_norm = float(np.linalg.norm(rel[:2])) if np.ndim(rel) else 0.0
    if rel_norm < 1e-6:
        theta = 0.0
    else:
        theta = math.atan2(rel[1], rel[0])
    c, s = math.cos(-theta), math.sin(-theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    local = rot.dot(p - center)
    a, b, c_axis = axes
    denom = 1.0 + (local[0] / b) ** 2 + (local[1] / a) ** 2 + (local[2] / c_axis) ** 2
    if denom <= 1.0:
        denom = 1.0
    fx_local = k_rep * (2.0 * local[0] / (b * b)) / (denom * denom)
    fy_local = k_rep * (2.0 * local[1] / (a * a)) / (denom * denom)
    fz_local = k_rep * (2.0 * local[2] / (c_axis * c_axis)) / (denom * denom)
    frep = rot.T.dot(np.array([fx_local, fy_local, fz_local], dtype=float))

    # Rotational component to escape head-on traps.
    rot_xy = np.array([-frep[1], frep[0], 0.0], dtype=float)
    # Determine rotation direction using LOS cross obstacle
    obs_vec = center - p
    los = target_vec / (np.linalg.norm(target_vec) + 1e-9)
    sign = np.sign(np.cross(np.append(los[:2], 0.0), np.append(obs_vec[:2], 0.0))[2])
    if sign == 0.0:
        sign = 1.0
    return frep + rot_gain * sign * rot_xy


def plan_capf_path(
    start: Tuple[float, float, float],
    goal: Tuple[float, float, float],
    bounds,
    obstacles,
    params: dict,
) -> Optional[List[Tuple[float, float, float]]]:
    """Plan a local escape path using the CAPF formulation."""
    p = np.array(start, dtype=float)
    g = np.array(goal, dtype=float)
    path = [tuple(p)]

    step = float(params.get("capf_step", params.get("apf_step", 150.0)))
    k_att = float(params.get("capf_k_att", 1.2))
    k_rep = float(params.get("capf_k_rep", 1600.0))
    rot_gain = float(params.get("capf_rot_gain", 0.6))
    tol = float(params.get("capf_goal_tol", params.get("apf_goal_tol", 200.0)))
    iters = int(params.get("capf_max_iters", params.get("apf_max_iters", 3000)))
    a = float(params.get("capf_axis_major", 1800.0))
    b = float(params.get("capf_axis_minor", 900.0))
    c_axis = float(params.get("capf_axis_vertical", 600.0))

    speed = float(params.get("simulation_speed_override") or params.get("speed") or 50.0)
    r_min = float(params.get("r_min") or 50.0)
    max_pitch_deg = float(params.get("max_pitch_deg") or 12.0)
    max_roll_deg = float(params.get("max_roll_deg") or 30.0)
    max_yaw_deg = float(params.get("max_yaw_deg") or 30.0)
    heading = heading_xy(p, g)

    def _clamp_bounds(q: np.ndarray) -> np.ndarray:
        return np.array(
            [
                float(min(max(q[0], bounds[0][0]), bounds[0][1])),
                float(min(max(q[1], bounds[1][0]), bounds[1][1])),
                float(min(max(q[2], bounds[2][0]), bounds[2][1])),
            ],
            dtype=float,
        )

    for _ in range(iters):
        if euclid(p, g) <= tol:
            path.append(tuple(g))
            return path

        attractive = k_att * (g - p)
        total_force = attractive
        if obstacles:
            # assume UAV velocity aligned with heading at the configured speed
            uav_vel = np.array([speed * math.cos(heading), speed * math.sin(heading), 0.0], dtype=float)
            for obs in obstacles:
                f = _ellipse_forces(
                    p,
                    obs,
                    k_rep=k_rep,
                    axes=(a, b, c_axis),
                    uav_vel=uav_vel,
                    obs_vel=None,
                    rot_gain=rot_gain,
                    target_vec=(g - p),
                )
                total_force = total_force + f

        if not np.any(np.isfinite(total_force)):
            break
        f_dir = total_force / (np.linalg.norm(total_force) + 1e-9)
        candidate = p + step * f_dir
        candidate = _clamp_bounds(candidate)
        candidate, heading_new, ok = _limit_kinematics(
            p,
            candidate,
            prev_heading=heading,
            speed=speed,
            r_min=r_min,
            max_pitch_deg=max_pitch_deg,
            max_roll_deg=max_roll_deg,
            max_yaw_deg=max_yaw_deg,
        )
        if not ok:
            return None
        if segment_in_obstacle(p, candidate, obstacles):
            # try slight lateral offsets
            for offs in (15.0, -15.0, 30.0, -30.0):
                off_heading = heading + math.radians(offs)
                alt = np.array(
                    [
                        p[0] + step * math.cos(off_heading),
                        p[1] + step * math.sin(off_heading),
                        candidate[2],
                    ],
                    dtype=float,
                )
                alt = _clamp_bounds(alt)
                alt, heading_new, ok = _limit_kinematics(
                    p,
                    alt,
                    prev_heading=heading,
                    speed=speed,
                    r_min=r_min,
                    max_pitch_deg=max_pitch_deg,
                    max_roll_deg=max_roll_deg,
                    max_yaw_deg=max_yaw_deg,
                )
                if ok and not segment_in_obstacle(p, alt, obstacles):
                    candidate = alt
                    break
            else:
                return None
        path.append(tuple(candidate))
        heading = heading_new
        p = candidate
    return None

