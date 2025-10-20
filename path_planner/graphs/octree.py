"""
Octree-based graph construction for 3D path planning

Builds an adaptive set of waypoints using an octree over a corridor
between start and goal, then connects them with KNN edges while
checking obstacle intersections, similar to PRM but with structured
sampling from an octree.
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Optional
import numpy as np

# Reuse robust segment/point obstacle checks from PRM
from path_planner.graphs.prm import segment_in_obstacle, point_in_obstacle


Box = Tuple[float, float, float, float, float, float]  # (xmin, xmax, ymin, ymax, zmin, zmax)


def _aabb_circle_intersect_2d(xmin: float, xmax: float,
                              ymin: float, ymax: float,
                              cx: float, cy: float, r: float) -> bool:
    """Circle-rectangle intersection in 2D (XY)."""
    # Clamp circle center to rectangle
    closest_x = min(max(cx, xmin), xmax)
    closest_y = min(max(cy, ymin), ymax)
    dx = cx - closest_x
    dy = cy - closest_y
    return (dx * dx + dy * dy) <= (r * r)


def _aabb_cylinder_intersect(box: Box, cylinder: Tuple[float, float, float, float, float]) -> bool:
    """Conservative test: axis-aligned box vs vertical cylinder obstacle.

    cylinder: (ox, oy, oz0, radius, height)
    """
    xmin, xmax, ymin, ymax, zmin, zmax = box
    ox, oy, oz0, radius, height = cylinder

    # Z overlap
    top = oz0 + height
    if (zmax < oz0) or (zmin > top):
        return False

    # XY overlap: circle vs rectangle
    return _aabb_circle_intersect_2d(xmin, xmax, ymin, ymax, ox, oy, radius)


def _box_intersects_any_obstacle(box: Box, obstacles: Optional[List[Tuple[float, float, float, float, float]]]) -> bool:
    if not obstacles:
        return False
    for obs in obstacles:
        if _aabb_cylinder_intersect(box, obs):
            return True
    return False


def _box_center(box: Box) -> Tuple[float, float, float]:
    xmin, xmax, ymin, ymax, zmin, zmax = box
    return (
        0.5 * (xmin + xmax),
        0.5 * (ymin + ymax),
        0.5 * (zmin + zmax),
    )


def _compute_corridor_aabb(start: List[float], goal: List[float],
                           width_xy: float, height_z: float,
                           bounds: np.ndarray) -> Box:
    """Axis-aligned bounding box around the start-goal segment.

    We use a simple AABB expansion around min/max of start/goal in XY
    and a centered Z band.
    """
    sx, sy, sz = map(float, start)
    gx, gy, gz = map(float, goal)
    xmin = min(sx, gx) - abs(width_xy)
    xmax = max(sx, gx) + abs(width_xy)
    ymin = min(sy, gy) - abs(width_xy)
    ymax = max(sy, gy) + abs(width_xy)
    zc = 0.5 * (sz + gz)
    zmin = zc - 0.5 * abs(height_z)
    zmax = zc + 0.5 * abs(height_z)

    # Clip to global bounds
    xmin = max(xmin, float(bounds[0][0]))
    xmax = min(xmax, float(bounds[0][1]))
    ymin = max(ymin, float(bounds[1][0]))
    ymax = min(ymax, float(bounds[1][1]))
    zmin = max(zmin, float(bounds[2][0]))
    zmax = min(zmax, float(bounds[2][1]))
    return (xmin, xmax, ymin, ymax, zmin, zmax)


def _bounds_to_box(bounds: np.ndarray) -> Box:
    """Convert global bounds [[xmin,xmax],[ymin,ymax],[zmin,zmax]] to Box."""
    return (
        float(bounds[0][0]), float(bounds[0][1]),
        float(bounds[1][0]), float(bounds[1][1]),
        float(bounds[2][0]), float(bounds[2][1]),
    )


def _subdivide_box_selective(box: Box, split_x: bool, split_y: bool, split_z: bool) -> List[Box]:
    """Subdivide the box only along selected axes.

    If an axis is not selected, the interval is kept intact for that axis.
    """
    xmin, xmax, ymin, ymax, zmin, zmax = box
    mx = 0.5 * (xmin + xmax)
    my = 0.5 * (ymin + ymax)
    mz = 0.5 * (zmin + zmax)

    xs = [(xmin, xmax)] if not split_x else [(xmin, mx), (mx, xmax)]
    ys = [(ymin, ymax)] if not split_y else [(ymin, my), (my, ymax)]
    zs = [(zmin, zmax)] if not split_z else [(zmin, mz), (mz, zmax)]

    children: List[Box] = []
    for xb in xs:
        for yb in ys:
            for zb in zs:
                children.append((xb[0], xb[1], yb[0], yb[1], zb[0], zb[1]))
    return children


def _box_size(box: Box) -> Tuple[float, float, float]:
    xmin, xmax, ymin, ymax, zmin, zmax = box
    return (xmax - xmin, ymax - ymin, zmax - zmin)


def build_octree_graph(bounds: np.ndarray,
                       obstacles: Optional[List[Tuple[float, float, float, float, float]]],
                       start: List[float],
                       goal: List[float],
                       k: int,
                       max_depth: int,
                       min_size: float,
                       corridor_width: float,
                       corridor_height: float) -> Tuple[List[Tuple[float, float, float]], Dict[int, List[int]]]:
    """
    Build a KNN graph over octree leaf centers inside a corridor AABB.

    - Recursively subdivides the corridor AABB until max_depth or min_size reached
      and discards occupied cells.
    - Uses KNN with collision checks to form edges.
    """
    # Use FULL MAP bounds instead of start-goal corridor AABB (user request)
    roi = _bounds_to_box(bounds)

    leaves: List[Box] = []

    def recurse(box: Box, depth: int) -> None:
        # Discard fully occupied boxes
        if _box_intersects_any_obstacle(box, obstacles):
            return
        sx, sy, sz = _box_size(box)
        if max(sx, sy, sz) <= min_size or depth >= max_depth:
            leaves.append(box)
            return
        # Split only along axes still larger than min_size (anisotropic refinement)
        split_x = sx > min_size
        split_y = sy > min_size
        split_z = sz > min_size
        for child in _subdivide_box_selective(box, split_x, split_y, split_z):
            cx, cy, cz = _box_size(child)
            if cx <= 1e-6 or cy <= 1e-6 or cz <= 1e-6:
                continue
            recurse(child, depth + 1)

    recurse(roi, 0)

    # Convert leaf boxes to waypoint centers and filter any that sit inside obstacles
    samples: List[Tuple[float, float, float]] = []
    for b in leaves:
        c = _box_center(b)
        if not point_in_obstacle(c, obstacles):
            samples.append((float(c[0]), float(c[1]), float(c[2])))

    # Build KNN adjacency with obstacle-aware line segment checks
    N = len(samples)
    adj: Dict[int, List[int]] = {i: [] for i in range(N)}
    if N == 0:
        return samples, adj

    pts = np.array(samples)
    for i in range(N):
        a = pts[i]
        # Compute distances to all others on-the-fly to avoid NxN memory
        diffs = pts - a  # (N,3)
        ds = np.linalg.norm(diffs, axis=1)
        ds[i] = np.inf  # ignore self
        # Get indices of k nearest neighbors
        if k < N - 1:
            idxs = np.argpartition(ds, kth=k)[:k]
        else:
            idxs = np.argsort(ds)[:k]
        for j in idxs:
            b = pts[j]
            if not segment_in_obstacle(a, b, obstacles):
                adj[i].append(int(j))

    return samples, adj
