"""
Simplified D* Lite local planner (3D).

This implementation builds a coarse 3D grid graph around the current scene and
performs a constrained A*-style search to the goal. It is designed for fast
local replans in dynamic simulation, not full incremental D* Lite with g/rhs
updates between calls.
"""
from typing import List, Tuple, Optional, Dict
import heapq
import math
import numpy as np

from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)
from path_planner.graphs.prm import segment_in_obstacle, point_in_obstacle


def _kin_ok(a: np.ndarray, b: np.ndarray, from_heading: float,
            r_min: float, speed: float,
            max_pitch_deg: float, max_roll_deg: float, max_yaw_deg: float) -> bool:
    dist = euclid(a, b)
    if dist < 1e-6:
        return False
    new_h = heading_xy(a, b)
    d_yaw = abs(math.degrees(angle_diff(new_h, from_heading)))
    if d_yaw > max_yaw_deg + 1e-6:
        return False
    pit = abs(math.degrees(pitch_angle(a, b)))
    if pit > max_pitch_deg + 1e-6:
        return False
    r_req = required_turning_radius_chord(dist, math.radians(d_yaw))
    if r_req < r_min - 1e-6:
        return False
    roll_deg = abs(math.degrees(roll_from_turning_radius(speed, r_req)))
    if roll_deg > max_roll_deg + 1e-6:
        return False
    return True


def _build_local_grid(bounds, resolution=(28, 28, 10)):
    xs = np.linspace(bounds[0][0], bounds[0][1], int(resolution[0]))
    ys = np.linspace(bounds[1][0], bounds[1][1], int(resolution[1]))
    zs = np.linspace(bounds[2][0], bounds[2][1], int(resolution[2]))
    pts = []
    for x in xs:
        for y in ys:
            for z in zs:
                pts.append((float(x), float(y), float(z)))
    return np.asarray(pts, dtype=float), (len(xs), len(ys), len(zs))


def plan_dstar_lite_path(start: Tuple[float, float, float],
                         goal: Tuple[float, float, float],
                         bounds,
                         obstacles,
                         params: dict) -> Tuple[Optional[List[Tuple[float, float, float]]], Optional[List[Tuple[float, float, float]]]]:
    """Compute a constrained grid-based path (A*-style) as a stand-in for local D* Lite.

    Returns (path, nodes) where nodes are the expanded/selected nodes (for overlay).
    """
    speed = float(params.get("simulation_speed_override") or params.get("speed") or 50.0)
    r_min = float(params.get("r_min") or 50.0)
    max_pitch_deg = float(params.get("max_pitch_deg") or 12.0)
    max_roll_deg = float(params.get("max_roll_deg") or 30.0)
    max_yaw_deg = float(params.get("max_yaw_deg") or 30.0)

    grid_pts, shape = _build_local_grid(bounds)

    # Remove points inside obstacles
    keep_mask = np.ones(len(grid_pts), dtype=bool)
    for i, p in enumerate(grid_pts):
        if point_in_obstacle(p, obstacles):
            keep_mask[i] = False
    pts = grid_pts[keep_mask]
    if pts.size == 0:
        return None, None

    # Add start/goal if not in pts
    pts_list = pts.tolist()
    s_idx = len(pts_list)
    g_idx = len(pts_list) + 1
    pts_list.append(tuple(start))
    pts_list.append(tuple(goal))
    pts = np.asarray(pts_list, dtype=float)

    # Build 6-neighborhood adjacency with collision checks
    # Brute-force KNN-ish local connections using a small radius in the grid scale
    # Determine neighbor distance threshold
    xs, ys, zs = shape
    # assume approximately uniform spacing from first two X samples if present
    if xs > 1:
        dx = abs(bounds[0][1] - bounds[0][0]) / (xs - 1)
    else:
        dx = 200.0
    if ys > 1:
        dy = abs(bounds[1][1] - bounds[1][0]) / (ys - 1)
    else:
        dy = 200.0
    if zs > 1:
        dz = abs(bounds[2][1] - bounds[2][0]) / (zs - 1)
    else:
        dz = 200.0
    thr = math.sqrt(dx*dx + dy*dy + dz*dz) * 1.01

    adj: Dict[int, List[int]] = {i: [] for i in range(len(pts))}
    # spatially filter by radius
    for i in range(len(pts)):
        d = np.linalg.norm(pts - pts[i], axis=1)
        idxs = np.where((d > 1e-6) & (d <= thr * 1.05))[0]
        for j in idxs:
            if not segment_in_obstacle(pts[i], pts[j], obstacles):
                adj[i].append(int(j))

    # connect s/g to K nearest collision-free neighbors
    def _connect(idx, K=24):
        d = np.linalg.norm(pts - pts[idx], axis=1)
        ords = np.argsort(d)
        take = []
        for j in ords:
            if j == idx:
                continue
            if not segment_in_obstacle(pts[idx], pts[j], obstacles):
                take.append(int(j))
                if len(take) >= K:
                    break
        return take

    adj[s_idx] = _connect(s_idx)
    adj[g_idx] = _connect(g_idx)
    for nb in adj[s_idx]:
        adj.setdefault(nb, []).append(s_idx)
    for nb in adj[g_idx]:
        adj.setdefault(nb, []).append(g_idx)

    # Initial heading
    init_heading = heading_xy(start, goal)

    # A*-style search with heading in state
    def hfun(i: int) -> float:
        return euclid(pts[i], goal)

    start_h = int(round(math.degrees(init_heading)))
    def hq(rad: float) -> int:
        deg = int(round(math.degrees(rad)))
        if deg > 180: deg -= 360
        if deg <= -180: deg += 360
        return deg

    open_heap: List[Tuple[float, float, int, float, Optional[Tuple[int, int]]]] = []
    visited: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]], float]] = {}

    heapq.heappush(open_heap, (hfun(s_idx), 0.0, s_idx, init_heading, None))
    visited[(s_idx, start_h)] = (0.0, None, init_heading)

    while open_heap:
        f, gcost, u, head_u, parent_key = heapq.heappop(open_heap)
        key_u = (u, hq(head_u))
        cur = visited.get(key_u)
        if cur is None:
            continue
        best_g, best_parent, stored_h = cur
        if best_g < gcost - 1e-9:
            continue
        if u == g_idx:
            # reconstruct
            seq = []
            k = key_u
            while k is not None:
                n, _h = k
                seq.append(n)
                k = visited[k][1]
            seq.reverse()
            return [tuple(pts[i]) for i in seq], seq
        for v in adj.get(u, []):
            a = pts[u]
            b = pts[v]
            if not _kin_ok(a, b, head_u, r_min, speed, max_pitch_deg, max_roll_deg, max_yaw_deg):
                continue
            new_g = best_g + euclid(a, b)
            new_h = heading_xy(a, b)
            key_v = (v, hq(new_h))
            prev = visited.get(key_v)
            if prev is None or new_g < prev[0] - 1e-9:
                visited[key_v] = (new_g, key_u, new_h)
                heapq.heappush(open_heap, (new_g + hfun(v), new_g, v, new_h, key_u))

    return None, None

