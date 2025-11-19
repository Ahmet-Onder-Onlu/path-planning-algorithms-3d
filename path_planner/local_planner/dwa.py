"""
Improved Dynamic Window Approach (DWA) for fixed-wing UAVs.

The implementation follows the paper description by sampling the admissible
velocity space (linear velocity v and angular rate w), simulating the resulting
trajectory over a short prediction horizon, and scoring each simulated path with
an adaptive speed weight derived from the sensed obstacle density.
"""
from __future__ import annotations

import math
from typing import List, Tuple, Optional

import numpy as np

Point3D = Tuple[float, float, float]
Obstacle = Tuple[float, ...]


def _point_to_box_distance(pt: np.ndarray, box: np.ndarray) -> float:
    xmin, ymin, zmin, xmax, ymax, zmax = box[:6]
    dx = max(xmin - pt[0], 0.0, pt[0] - xmax)
    dy = max(ymin - pt[1], 0.0, pt[1] - ymax)
    dz = max(zmin - pt[2], 0.0, pt[2] - zmax)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _point_to_cylinder_distance(pt: np.ndarray, cyl: np.ndarray) -> float:
    ox, oy, oz0, radius, height = cyl[:5]
    dz = 0.0
    if pt[2] < oz0:
        dz = oz0 - pt[2]
    elif pt[2] > oz0 + height:
        dz = pt[2] - (oz0 + height)
    dx = pt[0] - ox
    dy = pt[1] - oy
    d_xy = math.sqrt(dx * dx + dy * dy)
    if d_xy <= radius:
        return math.sqrt((radius - d_xy) ** 2 + dz * dz)
    return math.sqrt((d_xy - radius) ** 2 + dz * dz)


def _distance_to_obstacles(pt: np.ndarray, obstacles: List[Obstacle]) -> float:
    if not obstacles:
        return float("inf")
    best = float("inf")
    for obs in obstacles:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            best = min(best, _point_to_box_distance(pt, arr))
        elif arr.size >= 5:
            best = min(best, _point_to_cylinder_distance(pt, arr))
    return best


def _count_nearby_obstacles(pt: np.ndarray, obstacles: List[Obstacle], radius: float) -> int:
    if not obstacles:
        return 0
    cnt = 0
    r2 = radius * radius
    for obs in obstacles:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            cx = 0.5 * (arr[0] + arr[3])
            cy = 0.5 * (arr[1] + arr[4])
        elif arr.size >= 5:
            cx, cy = arr[0], arr[1]
        else:
            cx, cy = arr[0], arr[1]
        if (cx - pt[0]) ** 2 + (cy - pt[1]) ** 2 <= r2:
            cnt += 1
    return cnt


def plan_dwa_path(start: Point3D,
                  goal: Point3D,
                  bounds,
                  obstacles: List[Obstacle],
                  params: dict) -> Optional[List[Point3D]]:
    """Return a short-horizon path computed by the improved DWA."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)

    dt = float(params.get("dwa_step_dt") or 0.3)
    predict_time = float(params.get("dwa_prediction_horizon") or 4.0)
    sim_dt = float(params.get("dwa_sim_dt") or 0.2)
    v_samples = max(3, int(params.get("dwa_v_samples") or 5))
    w_samples = max(3, int(params.get("dwa_w_samples") or 7))

    speed_ref = float(params.get("current_speed") or params.get("speed") or 50.0)
    v_min = float(params.get("dwa_v_min") or max(20.0, speed_ref * 0.4))
    v_max = float(params.get("dwa_v_max") or speed_ref)
    v_acc = float(params.get("dwa_v_acc") or 20.0)
    v_dec = float(params.get("dwa_v_dec") or 30.0)

    yaw_deg = params.get("current_yaw_deg")
    if yaw_deg is None:
        yaw_deg = math.degrees(math.atan2(goal[1] - start[1], goal[0] - start[0]))
    theta = math.radians(float(yaw_deg))

    w_max = math.radians(float(params.get("max_yaw_deg") or 30.0))
    w_acc = math.radians(float(params.get("dwa_w_acc") or 30.0))
    w_dec = math.radians(float(params.get("dwa_w_dec") or 30.0))

    vc = float(params.get("current_speed") or speed_ref)
    wc = 0.0

    v_lower = max(v_min, vc - v_dec * dt)
    v_upper = min(v_max, vc + v_acc * dt)
    w_lower = max(-w_max, wc - w_dec * dt)
    w_upper = min(w_max, wc + w_acc * dt)

    v_values = np.linspace(v_lower, v_upper, v_samples)
    w_values = np.linspace(w_lower, w_upper, w_samples)

    safety_margin = float(params.get("dwa_safety_margin") or 150.0)
    dist_weight = float(params.get("dwa_dist_weight") or 0.6)
    heading_weight = float(params.get("dwa_heading_weight") or 0.8)
    vel_weight_base = float(params.get("dwa_vel_weight_base") or 0.3)
    density_radius = float(params.get("dwa_density_radius") or 800.0)

    dmin_current = _distance_to_obstacles(start, obstacles)
    density = _count_nearby_obstacles(start, obstacles, density_radius)
    beta = min(1.0, vel_weight_base + 0.5 * (dmin_current / (dmin_current + 400.0)) + 0.2 / (density + 1.0))

    best_score = -float("inf")
    best_path = None

    for v in v_values:
        for w in w_values:
            state = np.array([start[0], start[1], theta], dtype=float)
            traj = [np.array([state[0], state[1], start[2]])]
            min_dist = _distance_to_obstacles(traj[-1], obstacles)
            t = 0.0
            while t < predict_time:
                state[0] += v * math.cos(state[2]) * sim_dt
                state[1] += v * math.sin(state[2]) * sim_dt
                state[2] += w * sim_dt
                traj.append(np.array([state[0], state[1], start[2]]))
                min_dist = min(min_dist, _distance_to_obstacles(traj[-1], obstacles))
                t += sim_dt
                if min_dist < safety_margin:
                    break
            if min_dist < safety_margin:
                continue

            final_heading = math.atan2(goal[1] - state[1], goal[0] - state[0])
            heading_err = abs(math.atan2(math.sin(final_heading - state[2]), math.cos(final_heading - state[2])))
            heading_score = heading_weight * (math.pi - heading_err) / math.pi
            dist_score = dist_weight * (min(min_dist, density_radius) / density_radius)
            vel_score = beta * (v / max(v_max, 1e-3))
            score = heading_score + dist_score + vel_score
            if score > best_score and traj:
                best_score = score
                best_path = traj

    if best_path is None:
        return None
    return [tuple(pt.tolist()) for pt in best_path]
