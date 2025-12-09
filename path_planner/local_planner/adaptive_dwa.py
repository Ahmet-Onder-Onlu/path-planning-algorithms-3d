"""
Adaptive Dynamic Window Approach (DWA) with bidirectional targets.

The implementation borrows the main ideas from Chang et al. (Scientific
Reports 15:14646, 2025):
- Hierarchical velocity sampling (horizontal yaw motion + sparse vertical)
- Dynamic time-step adjustment based on obstacle density and turn-rate
- Dual-target heading score that tracks both the rejoin waypoint on the
  global path and the ultimate goal
- Adaptive weighting between heading, clearance, and velocity terms so the
  UAV reacts aggressively only when required.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import math

import numpy as np

from path_planner.utils import euclid, heading_xy, angle_diff
from path_planner.no_fly_zones.geometry import obstacle_bounds, obstacle_center


def _obstacle_clearance(pt: np.ndarray, obstacles) -> float:
    best = float("inf")
    for obs in obstacles or []:
        try:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(obs)
        except ValueError:
            continue
        q = np.array(
            [
                min(max(pt[0], xmin), xmax),
                min(max(pt[1], ymin), ymax),
                min(max(pt[2], zmin), zmax),
            ]
        )
        best = min(best, float(np.linalg.norm(pt - q)))
    return best


def _segment_hits_box(a: np.ndarray, b: np.ndarray, box) -> bool:
    try:
        arr = np.asarray(box, dtype=float).reshape(-1)
    except Exception:
        return True
    if arr.size < 6:
        return True
    xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if zmin > zmax:
        zmin, zmax = zmax, zmin
    ax, ay, az = map(float, a[:3])
    bx, by, bz = map(float, b[:3])
    dx = bx - ax
    dy = by - ay
    dz = bz - az
    tmin, tmax = 0.0, 1.0
    for origin, delta, qmin, qmax in (
        (ax, dx, xmin, xmax),
        (ay, dy, ymin, ymax),
        (az, dz, zmin, zmax),
    ):
        if abs(delta) < 1e-9:
            if origin < qmin or origin > qmax:
                return False
            continue
        inv = 1.0 / delta
        t1 = (qmin - origin) * inv
        t2 = (qmax - origin) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False
    return True


def _simulate_primitive(
    start_pos: np.ndarray,
    yaw: float,
    v: float,
    yaw_rate: float,
    pitch_rate: float,
    dt: float,
    horizon: float,
    bounds,
    obstacles,
) -> Tuple[List[Tuple[float, float, float]], float]:
    pts = [tuple(start_pos)]
    pos = np.array(start_pos, dtype=float)
    heading = float(yaw)
    pitch = 0.0
    elapsed = 0.0
    collision_penalty = 0.0
    min_clearance = _obstacle_clearance(pos, obstacles)
    while elapsed < horizon:
        heading += yaw_rate * dt
        pitch += pitch_rate * dt
        vx = v * math.cos(heading) * math.cos(pitch)
        vy = v * math.sin(heading) * math.cos(pitch)
        vz = v * math.sin(pitch)
        pos = pos + np.array([vx * dt, vy * dt, vz * dt])
        pos[0] = float(min(max(pos[0], bounds[0][0]), bounds[0][1]))
        pos[1] = float(min(max(pos[1], bounds[1][0]), bounds[1][1]))
        pos[2] = float(min(max(pos[2], bounds[2][0]), bounds[2][1]))
        prev = np.array(pts[-1], dtype=float)
        for obs in obstacles or []:
            if _segment_hits_box(prev, pos, obs):
                collision_penalty += 1.0
                break
        pts.append(tuple(pos))
        min_clearance = min(min_clearance, _obstacle_clearance(pos, obstacles))
        elapsed += dt
    return pts, collision_penalty, min_clearance, heading, pitch


def plan_adaptive_dwa_path(
    start: Tuple[float, float, float],
    goal: Tuple[float, float, float],
    bounds,
    obstacles,
    params: dict,
) -> Optional[List[Tuple[float, float, float]]]:
    start_np = np.array(start, dtype=float)
    g = np.array(goal, dtype=float)
    local_targets = params.get("local_subtargets") or []
    primary_target = np.array(local_targets[0], dtype=float) if local_targets else g
    secondary_target = np.array(local_targets[1], dtype=float) if len(local_targets) > 1 else g

    yaw = heading_xy(start_np, primary_target)
    speed_nom = float(params.get("current_speed") or params.get("simulation_speed_override") or params.get("speed") or 50.0)
    speed_min = 0.4 * speed_nom
    speed_max = 1.1 * speed_nom
    yaw_rate_max = math.radians(float(params.get("dwa_max_yaw_rate_deg", 18.0)))
    pitch_rate_max = math.radians(float(params.get("dwa_max_pitch_rate_deg", 6.0)))
    dt_base = float(params.get("dwa_base_dt", 0.2))
    dt_min = float(params.get("dwa_min_dt", 0.05))
    dt_max = float(params.get("dwa_max_dt", 0.35))
    horizon = float(params.get("dwa_prediction_horizon", 4.0))
    density_radius = float(params.get("dwa_density_radius", 800.0))
    heading_weight = float(params.get("dwa_heading_weight", 0.5))
    clearance_weight = float(params.get("dwa_clearance_weight", 0.35))
    velocity_weight = float(params.get("dwa_velocity_weight", 0.15))
    clearance_norm = max(1.0, float(params.get("dwa_clearance_norm", 1500.0)))

    v_samples = np.linspace(speed_min, speed_max, num=int(params.get("dwa_speed_samples", 3)))
    yaw_samples = np.linspace(-yaw_rate_max, yaw_rate_max, num=int(params.get("dwa_yaw_samples", 5)))
    pitch_samples = np.linspace(-pitch_rate_max, pitch_rate_max, num=int(params.get("dwa_pitch_samples", 3)))

    best_score = -float("inf")
    best_path: Optional[List[Tuple[float, float, float]]] = None
    base_clearance = _obstacle_clearance(start_np, obstacles)
    density = sum(
        1
        for obs in obstacles or []
        if euclid(start_np, _approx_center(obs)) <= density_radius
    )
    total_weight = max(heading_weight + clearance_weight + velocity_weight, 1e-6)

    for v in v_samples:
        for w in yaw_samples:
            for p_rate in pitch_samples:
                turn_gain = 1.0 + 0.5 * max(abs(w) / (yaw_rate_max + 1e-6), abs(p_rate) / (pitch_rate_max + 1e-6))
                clearance_term = base_clearance if math.isfinite(base_clearance) else clearance_norm
                dt_dynamic = dt_base * (1.0 + 0.3 * max(0.0, min(3.0, clearance_term / clearance_norm - 1.0)))
                dt_dynamic = dt_dynamic / (1.0 + 0.1 * density + 0.25 * turn_gain)
                dt_dynamic = max(dt_min, min(dt_max, dt_dynamic))
                pts, penalty, traj_clearance, final_heading, _ = _simulate_primitive(
                    start_np, yaw, v, w, p_rate, dt_dynamic, horizon, bounds, obstacles
                )
                if penalty > 0:
                    continue

                end = np.array(pts[-1], dtype=float)
                goal_heading = heading_xy(end, primary_target)
                heading_err = angle_diff(goal_heading, final_heading)
                heading_score = max(0.0, 1.0 - abs(heading_err) / math.pi)
                traj_clear = traj_clearance if math.isfinite(traj_clearance) else clearance_norm
                clearance_score = max(0.0, min(1.0, traj_clear / clearance_norm))
                to_primary = float(np.linalg.norm(primary_target - end))
                to_secondary = float(np.linalg.norm(secondary_target - end))
                vel_score = (v - speed_min) / (speed_max - speed_min + 1e-6)
                vel_score = max(0.0, min(1.0, vel_score))
                los_primary = 1.0 / (1.0 + to_primary)
                los_secondary = 1.0 / (1.0 + to_secondary)
                los_score = 0.5 * los_primary + 0.5 * los_secondary
                score = (
                    heading_weight * heading_score
                    + clearance_weight * clearance_score
                    + velocity_weight * vel_score
                ) / total_weight
                score += 0.25 * los_score
                if score > best_score:
                    best_score = score
                    best_path = pts

    return best_path


def _approx_center(obs: Sequence[float]) -> np.ndarray:
    try:
        return obstacle_center(obs)
    except ValueError:
        return np.zeros(3)
