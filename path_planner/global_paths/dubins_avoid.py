"""
Dubins-avoid helper utilities.

This module approximates the Dubins-avoid algorithm described in
the referenced paper: given a start point, goal point and a single
polygonal/cylindrical obstacle, it returns one or more collision-free
polylines that respect the minimum turning radius by travelling along
circle tangents around the obstacle.

Assumptions:
  * Obstacles in the current codebase are cylinders or axis-aligned boxes.
  * We approximate arbitrary polygons by a bounding circle that contains
    the entire obstacle footprint.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from path_planner.graphs.prm import segment_in_obstacle

Point3D = Tuple[float, float, float]
Obstacle = Tuple[float, ...]


def _circle_from_obstacle(obs: Obstacle, r_min: float) -> Tuple[np.ndarray, float]:
    """Return (center_xy, radius) describing a circle that fully covers the obstacle."""
    arr = np.asarray(obs, dtype=float).reshape(-1)
    if arr.size >= 6:
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        dx = abs(xmax - xmin)
        dy = abs(ymax - ymin)
        radius = 0.55 * math.hypot(dx, dy)
    elif arr.size >= 5:
        cx, cy = arr[0], arr[1]
        radius = float(arr[3])
    else:
        cx = float(arr[0] if arr.size > 0 else 0.0)
        cy = float(arr[1] if arr.size > 1 else 0.0)
        radius = float(r_min)
    return np.array([cx, cy], dtype=float), float(radius + max(2.0, r_min * 0.2))


def _tangent_points(p: np.ndarray, c: np.ndarray, r: float) -> List[np.ndarray]:
    """Return XY tangent points on circle centered at c with radius r from point p."""
    v = p - c
    d = np.linalg.norm(v)
    if d <= r + 1e-6:
        # Point lies inside or on circle; no tangents. Inflate radius slightly.
        return []
    ang = math.atan2(v[1], v[0])
    delta = math.acos(r / d)
    pts = []
    for sgn in (+1, -1):
        theta = ang + sgn * delta
        pts.append(np.array([c[0] + r * math.cos(theta), c[1] + r * math.sin(theta)]))
    return pts


def _arc_between(t1: np.ndarray, t2: np.ndarray, c: np.ndarray, left: bool, samples: int) -> np.ndarray:
    """Return sampled arc points from t1 to t2 along circle c, radius from c to t1."""
    ang1 = math.atan2(t1[1] - c[1], t1[0] - c[0])
    ang2 = math.atan2(t2[1] - c[1], t2[0] - c[0])
    if left:
        if ang2 <= ang1:
            ang2 += 2 * math.pi
        ts = np.linspace(ang1, ang2, samples)
    else:
        if ang1 <= ang2:
            ang1 += 2 * math.pi
        ts = np.linspace(ang1, ang2, samples)
    r = np.linalg.norm(t1 - c)
    pts = np.stack([c[0] + r * np.cos(ts), c[1] + r * np.sin(ts)], axis=1)
    return pts


def _segment_clear(path: List[Point3D], obstacles: List[Obstacle]) -> bool:
    for i in range(len(path) - 1):
        if segment_in_obstacle(path[i], path[i + 1], obstacles):
            return False
    return True


def generate_dubins_avoid_paths(start: Point3D,
                                goal: Point3D,
                                obstacle: Obstacle,
                                r_min: float,
                                arc_samples: int = 20) -> List[List[Point3D]]:
    """
    Return candidate obstacle-avoidance paths around a single obstacle.

    The function yields up to two paths (left/right wrapping). Each path is
    a list of 3D waypoints (start included, goal appended). If no tangents
    can be computed the function returns an empty list.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    center, radius = _circle_from_obstacle(obstacle, r_min)
    tan_start = _tangent_points(start[:2], center, radius)
    tan_goal = _tangent_points(goal[:2], center, radius)
    if len(tan_start) < 2 or len(tan_goal) < 2:
        return []

    candidates: List[List[Point3D]] = []
    for idx, (ts, tg, left) in enumerate([
        (tan_start[0], tan_goal[0], True),
        (tan_start[1], tan_goal[1], False)
    ]):
        arc_pts = _arc_between(ts, tg, center, left=left, samples=max(4, arc_samples))
        # Interpolate altitude linearly along segments
        z_ts = start[2]
        z_tg = goal[2]
        z_arc = np.linspace(z_ts, z_tg, len(arc_pts))
        path_xy = [start[:2]]
        path_z = [start[2]]
        path_xy.append(ts)
        path_z.append(z_ts)
        for j in range(len(arc_pts)):
            path_xy.append(arc_pts[j])
            path_z.append(z_arc[j])
        path_xy.append(tg)
        path_z.append(z_tg)
        path_xy.append(goal[:2])
        path_z.append(goal[2])
        candidate = [tuple(np.array([path_xy[k][0], path_xy[k][1], path_z[k]], dtype=float)) for k in range(len(path_xy))]
        candidates.append(candidate)
    return candidates
