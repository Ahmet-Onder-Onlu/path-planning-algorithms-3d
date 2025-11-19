"""
Dubins-based Vector Field Histogram (VFH) planner.

Based on Zhang et al. (ICCA 2022). A polar histogram is built from sensor
data; viable sectors are evaluated by the Dubins cost required to steer the
fixed-wing UAV towards that heading while respecting the minimum turning
radius. The best sector yields a short arc + straight trajectory which is
returned as the local path.
"""
from __future__ import annotations

from typing import List, Tuple, Optional
import math
import numpy as np

from path_planner.utils import heading_xy, euclid
from path_planner.graphs.prm import segment_in_obstacle


def _histogram(start: np.ndarray,
               obstacles,
               bins: int,
               sensing_range: float) -> np.ndarray:
    hist = np.zeros(bins, dtype=float)
    for obs in obstacles or []:
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            center = np.array([(arr[0] + arr[3]) * 0.5, (arr[1] + arr[4]) * 0.5, (arr[2] + arr[5]) * 0.5])
        elif arr.size >= 5:
            center = np.array([arr[0], arr[1], arr[2] + 0.5 * arr[4]])
        else:
            continue
        diff = center - start
        dist = np.linalg.norm(diff[:2])
        if dist > sensing_range or dist < 1e-6:
            continue
        angle = math.atan2(diff[1], diff[0])
        idx = int(((angle + math.pi) / (2 * math.pi)) * bins) % bins
        hist[idx] += (sensing_range - dist)
    return hist


def _sector_angles(bins: int) -> np.ndarray:
    return np.linspace(-math.pi, math.pi, bins, endpoint=False)


def plan_dubins_vfh_path(start: Tuple[float, float, float],
                         goal: Tuple[float, float, float],
                         bounds,
                         obstacles,
                         params: dict) -> Optional[List[Tuple[float, float, float]]]:
    start_np = np.array(start, dtype=float)
    bins = int(params.get("vfh_bins") or 72)
    sensing = float(params.get("vfh_range") or 3000.0)
    threshold = float(params.get("vfh_block_threshold") or 150.0)
    r_min = float(params.get("r_min") or 50.0)

    hist = _histogram(start_np, obstacles, bins, sensing)
    angles = _sector_angles(bins)
    free = [angles[i] for i in range(bins) if hist[i] < threshold]
    if not free:
        return None

    best_path = None
    best_cost = float("inf")
    goal_heading = heading_xy(start_np, np.array(goal, dtype=float))
    for ang in free:
        delta = ang - goal_heading
        while delta > math.pi:
            delta -= 2 * math.pi
        while delta < -math.pi:
            delta += 2 * math.pi
        arc_cost = r_min * abs(delta)
        straight_cost = sensing * (abs(delta) / math.pi)
        cost = arc_cost + straight_cost
        if cost < best_cost:
            best_cost = cost
            # build local arc then straight segment
            num_arc_pts = 10
            pts = [tuple(start_np)]
            heading = goal_heading
            center = start_np[:2] + np.array([-math.sin(goal_heading), math.cos(goal_heading)]) * r_min
            for i in range(1, num_arc_pts):
                theta = goal_heading + (ang - goal_heading) * (i / num_arc_pts)
                xy = center + np.array([math.cos(theta), math.sin(theta)]) * r_min
                pts.append((xy[0], xy[1], start_np[2]))
            straight_end = start_np + np.array([math.cos(ang), math.sin(ang), 0.0]) * (sensing * 0.3)
            pts.append(tuple(straight_end))
            best_path = pts

    if best_path is None:
        return None

    for i in range(len(best_path) - 1):
        if segment_in_obstacle(np.array(best_path[i]), np.array(best_path[i + 1]), obstacles):
            return None
    return best_path
