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
from path_planner.graphs.prm import segment_in_obstacle


def _obstacle_clearance(pt: np.ndarray, obstacles) -> float:
    best = float("inf")
    for obs in obstacles or []:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
            q = np.array(
                [
                    min(max(pt[0], xmin), xmax),
                    min(max(pt[1], ymin), ymax),
                    min(max(pt[2], zmin), zmax),
                ]
            )
        elif arr.size >= 5:
            q = np.array(
                [
                    arr[0],
                    arr[1],
                    min(max(pt[2], arr[2]), arr[2] + arr[4]),
                ]
            )
        else:
            continue
        best = min(best, float(np.linalg.norm(pt - q)))
    return best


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
        if segment_in_obstacle(np.array(pts[-1]), pos, obstacles):
            collision_penalty += 1.0
        pts.append(tuple(pos))
        elapsed += dt
    return pts, collision_penalty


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

    v_samples = np.linspace(speed_min, speed_max, num=int(params.get("dwa_speed_samples", 3)))
    yaw_samples = np.linspace(-yaw_rate_max, yaw_rate_max, num=int(params.get("dwa_yaw_samples", 5)))
    pitch_samples = np.linspace(-pitch_rate_max, pitch_rate_max, num=int(params.get("dwa_pitch_samples", 3)))

    best_score = -float("inf")
    best_path: Optional[List[Tuple[float, float, float]]] = None

    for v in v_samples:
        for w in yaw_samples:
            for p_rate in pitch_samples:
                clearance = _obstacle_clearance(start_np, obstacles)
                density = sum(
                    1
                    for obs in obstacles or []
                    if euclid(start_np, _approx_center(obs)) <= float(params.get("dwa_density_radius", 800.0))
                )
                dt_dynamic = dt_base * (1.0 + 0.3 * max(0.0, min(3.0, clearance / 800.0 - 1.0))) / (1.0 + 0.1 * density)
                dt_dynamic = max(dt_min, min(dt_max, dt_dynamic))
                pts, penalty = _simulate_primitive(start_np, yaw, v, w, p_rate, dt_dynamic, horizon, bounds, obstacles)
                if penalty > 0:
                    continue

                end = np.array(pts[-1], dtype=float)
                heading_err = angle_diff(heading_xy(start_np, primary_target), heading_xy(start_np, end))
                heading_score = 1.0 - abs(heading_err) / math.pi
                to_primary = float(np.linalg.norm(primary_target - end))
                to_secondary = float(np.linalg.norm(secondary_target - end))
                goal_score = -0.5 * to_primary - 0.2 * to_secondary
                vel_score = (v - speed_min) / (speed_max - speed_min + 1e-6)
                clear_score = min(clearance / 2000.0, 1.0)

                w_heading = 0.4 + 0.4 * (1.0 - abs(heading_err) / math.pi)
                w_clear = 0.3 + 0.1 * min(1.0, density / 3.0)
                w_vel = 0.3 - 0.1 * min(1.0, density / 3.0)

                score = (
                    w_heading * heading_score
                    + w_clear * clear_score
                    + w_vel * vel_score
                    + goal_score / max(1.0, horizon)
                )
                if score > best_score:
                    best_score = score
                    best_path = pts

    return best_path


def _approx_center(obs: Sequence[float]) -> np.ndarray:
    arr = np.asarray(obs, dtype=float).reshape(-1)
    if arr.size >= 6:
        return np.array(
            [(arr[0] + arr[3]) * 0.5, (arr[1] + arr[4]) * 0.5, (arr[2] + arr[5]) * 0.5],
            dtype=float,
        )
    if arr.size >= 5:
        return np.array([arr[0], arr[1], arr[2] + 0.5 * arr[4]])
    return np.zeros(3)
