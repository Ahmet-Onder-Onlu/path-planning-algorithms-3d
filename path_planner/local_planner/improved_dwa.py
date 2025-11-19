"""
Improved Dynamic Window Approach (DWA) for fixed-wing UAVs.

Implements the motion-primitives variant described by Li et al. (Drones 7:324,
2023). Instead of sampling arbitrary (v, w) commands, we simulate a finite set
of feasible arc maneuvers (e.g. ±5°, ±10°, straight) and score them based on the
distance to a sub-target extracted from the global path, expected clearance and
velocity preference.
"""
from __future__ import annotations

from typing import List, Tuple, Optional
import math
import numpy as np

from path_planner.utils import euclid, heading_xy
from path_planner.graphs.prm import segment_in_obstacle


def _obs_center(obs) -> np.ndarray:
    arr = np.asarray(obs, dtype=float).reshape(-1)
    if arr.size >= 6:
        return np.array([(arr[0] + arr[3]) * 0.5,
                         (arr[1] + arr[4]) * 0.5,
                         (arr[2] + arr[5]) * 0.5])
    elif arr.size >= 5:
        return np.array([arr[0], arr[1], arr[2] + 0.5 * arr[4]])
    return np.array([0.0, 0.0, 0.0])


def _simulate_motion(start: np.ndarray,
                     yaw: float,
                     omega: float,
                     v: float,
                     predict_time: float,
                     dt: float,
                     bounds,
                     obstacles,
                     max_pitch_deg: float) -> Tuple[List[Tuple[float, float, float]], float]:
    pts = [tuple(start)]
    pos = np.array(start, dtype=float)
    heading = float(yaw)
    elapsed = 0.0
    while elapsed < predict_time:
        heading += omega * dt
        pos = pos + np.array([v * math.cos(heading) * dt,
                              v * math.sin(heading) * dt,
                              0.0])
        pos[0] = float(min(max(pos[0], bounds[0][0]), bounds[0][1]))
        pos[1] = float(min(max(pos[1], bounds[1][0]), bounds[1][1]))
        pos[2] = float(min(max(pos[2], bounds[2][0]), bounds[2][1]))
        pts.append(tuple(pos))
        elapsed += dt
        if segment_in_obstacle(np.array(pts[-2]), pos, obstacles):
            return pts, float("inf")
    return pts, 0.0


def plan_improved_dwa_path(start: Tuple[float, float, float],
                           goal: Tuple[float, float, float],
                           bounds,
                           obstacles,
                           params: dict) -> Optional[List[Tuple[float, float, float]]]:
    start_np = np.array(start, dtype=float)
    yaw = heading_xy(start_np, np.array(goal, dtype=float))
    predict_time = float(params.get("dwa_prediction_horizon") or 4.0)
    dt = float(params.get("dwa_sim_dt") or 0.2)
    v_nom = float(params.get("simulation_speed_override") or params.get("speed") or 60.0)
    v_samples = [float(v_nom)]
    yaw_samples = [0.0,
                   math.radians(5.0),
                   -math.radians(5.0),
                   math.radians(10.0),
                   -math.radians(10.0)]
    r_min = float(params.get("r_min") or 50.0)
    max_pitch = float(params.get("max_pitch_deg") or 12.0)

    subtargets = params.get("local_subtargets") or [goal]
    subtarget = np.array(subtargets[0], dtype=float)

    best_score = -float("inf")
    best_path = None

    for v in v_samples:
        for w in yaw_samples:
            if abs(w) < 1e-6:
                R = float("inf")
            else:
                R = abs(v / w)
            if R < r_min - 1e-3:
                continue
            pts, penalty = _simulate_motion(start_np, yaw, w, v, predict_time, dt, bounds, obstacles, max_pitch)
            if penalty == float("inf"):
                continue
            end = np.array(pts[-1], dtype=float)
            heading_score = euclid(end, subtarget)
            centers = [_obs_center(obs) for obs in obstacles or []]
            if centers:
                clearance = min([euclid(np.array(pt), c) for pt in pts for c in centers])
            else:
                clearance = 1e6
            vel_score = v / v_nom
            score = -heading_score + 0.002 * clearance + 0.5 * vel_score
            if score > best_score:
                best_score = score
                best_path = pts

    return best_path
