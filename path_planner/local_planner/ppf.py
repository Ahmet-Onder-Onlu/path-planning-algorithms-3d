"""
Piecewise Potential Field (PPF) local planner.

Follows the ideas from Fang et al. (Sci. Reports 13, 2234, 2023) where the
potential-field controller switches between nominal tracking, local minimum
recovery, and formation/rendezvous behaviours. The attractive/repulsive forces
are evaluated in an ego-kinodynamic space so that heading changes automatically
respect the minimum turning radius and braking limits of the fixed-wing UAV.
"""
from __future__ import annotations

from typing import List, Tuple, Optional
import math
import numpy as np

from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)
from path_planner.graphs.prm import segment_in_obstacle
from .ego_kinodynamic import EgoKinematicMapper


def _nearest_point_on_aabb(p, box):
    xmin, ymin, zmin, xmax, ymax, zmax = [float(v) for v in box]
    if xmin > xmax: xmin, xmax = xmax, xmin
    if ymin > ymax: ymin, ymax = ymax, ymin
    if zmin > zmax: zmin, zmax = zmax, zmin
    x = min(max(p[0], xmin), xmax)
    y = min(max(p[1], ymin), ymax)
    z = min(max(p[2], zmin), zmax)
    return np.array([x, y, z], dtype=float)


def _repulsive_force(p: np.ndarray,
                     obstacle,
                     d0: float,
                     k_rep: float) -> np.ndarray:
    arr = np.asarray(obstacle, dtype=float).reshape(-1)
    if arr.size >= 6:
        q = _nearest_point_on_aabb(p, arr[:6])
        v = p - q
        dist = float(np.linalg.norm(v))
        if dist < 1e-9 or dist > d0:
            return np.zeros(3)
        return k_rep * (1.0 / dist - 1.0 / d0) * (v / max(1e-9, dist)) / (dist * dist)
    elif arr.size >= 5:
        ox, oy, oz0, radius, height = arr[:5]
        cx, cy = float(ox), float(oy)
        r = float(radius)
        vxy = np.array([p[0] - cx, p[1] - cy, 0.0])
        dxy = float(np.linalg.norm(vxy[:2]))
        if dxy < 1e-9:
            vxy = np.array([1.0, 0.0, 0.0])
            dxy = 1.0
        dist = max(0.0, dxy - r)
        if dist > d0:
            return np.zeros(3)
        vdir = vxy / dxy
        return k_rep * (1.0 / max(1e-9, dist) - 1.0 / d0) * (vdir / max(1e-9, dist**2))
    return np.zeros(3)


def _attractive_force(p: np.ndarray, g: np.ndarray, k_att: float) -> np.ndarray:
    v = g - p
    d = float(np.linalg.norm(v))
    if d < 1e-9:
        return np.zeros(3)
    return k_att * (v / d)


def _closest_obstacle_distance(p: np.ndarray, obstacles) -> float:
    best = float("inf")
    for obs in obstacles or []:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            q = _nearest_point_on_aabb(p, arr[:6])
        elif arr.size >= 5:
            q = np.array([arr[0], arr[1], max(arr[2], min(arr[2] + arr[4], p[2]))], dtype=float)
        else:
            continue
        best = min(best, float(np.linalg.norm(p - q)))
    return best


def _limit_kinematics(p: np.ndarray,
                      p_next: np.ndarray,
                      prev_heading: float,
                      speed: float,
                      r_min: float,
                      max_pitch_deg: float,
                      max_roll_deg: float,
                      max_yaw_deg: float) -> Tuple[np.ndarray, float, bool]:
    h_des = heading_xy(p, p_next)
    d_yaw = angle_diff(h_des, prev_heading)
    max_dyaw = math.radians(float(max_yaw_deg))
    if abs(d_yaw) > max_dyaw:
        h_des = prev_heading + math.copysign(max_dyaw, d_yaw)
        step = float(np.linalg.norm(p_next[:2] - p[:2]))
        p_next = np.array([p[0] + step * math.cos(h_des),
                           p[1] + step * math.sin(h_des),
                           p_next[2]], dtype=float)

    chord = max(1e-3, float(np.linalg.norm(p_next[:2] - p[:2])))
    r_req = required_turning_radius_chord(chord, angle_diff(h_des, prev_heading))
    if r_req < r_min - 1e-6:
        return p, prev_heading, False

    roll_rad = roll_from_turning_radius(speed, r_req)
    if abs(math.degrees(roll_rad)) > max_roll_deg + 1e-6:
        return p, prev_heading, False

    pit = abs(math.degrees(pitch_angle(p, p_next)))
    if pit > max_pitch_deg + 1e-6:
        horiz = max(1e-6, float(np.linalg.norm(p_next[:2] - p[:2])))
        max_dz = math.tan(math.radians(max_pitch_deg)) * horiz
        dz = float(p_next[2] - p[2])
        dz = max(-max_dz, min(max_dz, dz))
        p_next = np.array([p_next[0], p_next[1], p[2] + dz], dtype=float)

    return p_next, h_des, True


def _ppf_state(params, p, heading, force_norm, min_obs_dist) -> str:
    if min_obs_dist < params.get("ppf_formation_radius", 800.0) and params.get("local_subtargets"):
        return "s3"
    if force_norm < params.get("ppf_min_force", 1e-3) or min_obs_dist < params.get("ppf_local_min_radius", 600.0):
        return "s2"
    return "s1"


def _ppf_velocity_adjustment(state: str, step: float, speed: float, params: dict) -> Tuple[float, float]:
    if state == "s3":
        step *= params.get("ppf_s3_step_scale", 0.4)
        speed *= params.get("ppf_s3_speed_scale", 0.6)
    elif state == "s2":
        step *= params.get("ppf_s2_step_scale", 0.8)
    return step, speed


def plan_ppf_path(start: Tuple[float, float, float],
                  goal: Tuple[float, float, float],
                  bounds,
                  obstacles,
                  params: dict) -> Optional[List[Tuple[float, float, float]]]:
    p = np.array(start, dtype=float)
    g = np.array(goal, dtype=float)

    step = float(params.get("apf_step", 150.0))
    k_att = float(params.get("apf_k_att", 1.0))
    k_rep = float(params.get("apf_k_rep", 800.0))
    d0 = float(params.get("apf_d0", 1000.0))
    iters = int(params.get("apf_max_iters", 3000))
    tol = float(params.get("apf_goal_tol", 200.0))

    speed = float(params.get("simulation_speed_override") or params.get("speed") or 50.0)
    r_min = float(params.get("r_min") or 50.0)
    max_pitch_deg = float(params.get("max_pitch_deg") or 12.0)
    max_roll_deg = float(params.get("max_roll_deg") or 30.0)
    max_yaw_deg = float(params.get("max_yaw_deg") or 30.0)

    heading = heading_xy(p, g)

    mapper = None
    if params.get("use_ego_kinematic"):
        dt = float(params.get("ppf_dt") or 0.2)
        linear_acc = float(params.get("ppf_linear_accel") or 10.0)
        mapper = EgoKinematicMapper(r_min=r_min, speed=speed, linear_accel=linear_acc, dt=dt)

    path = [tuple(p)]

    def _clamp_bounds(q):
        return np.array([
            float(min(max(q[0], bounds[0][0]), bounds[0][1])),
            float(min(max(q[1], bounds[1][0]), bounds[1][1])),
            float(min(max(q[2], bounds[2][0]), bounds[2][1]))
        ], dtype=float)

    for _ in range(iters):
        if euclid(p, g) <= tol:
            path.append(tuple(g))
            return path

        f_att = _attractive_force(p, g, k_att)
        f_rep = np.zeros(3)
        for obs in obstacles or []:
            f_rep += _repulsive_force(p, obs, d0=d0, k_rep=k_rep)
        f = f_att + f_rep
        if not np.any(np.isfinite(f)) or (abs(f).sum() < 1e-9):
            f = _attractive_force(p, g, k_att=1.0)

        if mapper is not None:
            vec = np.array([f[0], f[1], f[2]], dtype=float)
            warped = mapper.warp_vector(heading, vec)
            f[:2] = warped[:2]

        min_obs = _closest_obstacle_distance(p, obstacles)
        state = _ppf_state(params, p, heading, np.linalg.norm(f), min_obs)
        step_eff, speed_eff = _ppf_velocity_adjustment(state, step, speed, params)

        if state == "s2":
            add = params.get("ppf_escape_gain", 0.6)
            perp = np.array([-math.sin(heading), math.cos(heading), 0.0])
            f = f + add * perp

        subtargets = params.get("local_subtargets") or []
        if state == "s3" and subtargets:
            g = np.array(subtargets[0], dtype=float)

        f2 = f / (np.linalg.norm(f) + 1e-9)
        q = p + step_eff * f2
        q, heading_new, ok = _limit_kinematics(
            p, q, prev_heading=heading, speed=speed_eff, r_min=r_min,
            max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
        )
        if not ok:
            reduced = False
            for _try in range(5):
                step2 = step_eff * 0.6
                q2 = p + step2 * f2
                q2, heading_new2, ok2 = _limit_kinematics(
                    p, q2, prev_heading=heading, speed=speed_eff, r_min=r_min,
                    max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                )
                if ok2:
                    q, heading_new = q2, heading_new2
                    step_eff = step2
                    reduced = True
                    break
            if not reduced:
                return None

        q = _clamp_bounds(q)

        if segment_in_obstacle(p, q, obstacles):
            for sgn in (+1, -1):
                off = heading + sgn * math.radians(30.0)
                cand = np.array([p[0] + step_eff * math.cos(off), p[1] + step_eff * math.sin(off), q[2]], dtype=float)
                cand, htmp, ok2 = _limit_kinematics(
                    p, cand, prev_heading=heading, speed=speed_eff, r_min=r_min,
                    max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                )
                if ok2 and not segment_in_obstacle(p, cand, obstacles):
                    q, heading_new = cand, htmp
                    break
            else:
                return None

        path.append(tuple(q))
        heading = heading_new
        p = q

    return None
