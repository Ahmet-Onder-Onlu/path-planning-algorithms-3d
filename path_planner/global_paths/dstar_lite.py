"""
D* Lite (optimized) for 3D graphs.

Adapted to the existing graph/interface:
- Works on any adjacency list graph (PRM / Octree / Grid).
- Uses Euclidean edge costs and filters edges that collide with obstacles
  or violate max pitch (turn-radius/yaw constraints are validated after path extraction).
- Heuristic: Euclidean distance to start (search is run "backwards" from goal).
"""
from __future__ import annotations

import heapq
import math
import time
from typing import Dict, List, Tuple, Optional

import numpy as np

from path_planner.graphs.prm import segment_in_obstacle
from path_planner.utils import (
    euclid,
    pitch_angle,
    validate_kinematics_along_path,
    heading_xy,
    angle_diff,
    required_turning_radius_chord,
    roll_from_turning_radius,
)


class _PriorityQueue:
    """Min-heap with lazy deletion (like the U queue in D* Lite)."""

    def __init__(self):
        self._heap = []  # (k1, k2, node_id, entry_id)
        self._entry_map: Dict[int, Tuple[float, float, float, int]] = {}
        self._counter = 0

    def _push(self, k1: float, k2: float, node: int):
        self._counter += 1
        entry_id = self._counter
        heapq.heappush(self._heap, (k1, k2, node, entry_id))
        self._entry_map[node] = (k1, k2, node, entry_id)

    def insert(self, node: int, key: Tuple[float, float]):
        self._push(key[0], key[1], node)

    def update(self, node: int, key: Tuple[float, float]):
        # Overwrite old entry; lazy removal via id check
        self._push(key[0], key[1], node)
        self._entry_map[node] = (key[0], key[1], node, self._counter)

    def remove(self, node: int):
        if node in self._entry_map:
            del self._entry_map[node]

    def top_key(self) -> Tuple[float, float]:
        self._discard_stale()
        if not self._heap:
            return (float("inf"), float("inf"))
        k1, k2, _, _ = self._heap[0]
        return (k1, k2)

    def top(self) -> Optional[int]:
        self._discard_stale()
        if not self._heap:
            return None
        return self._heap[0][2]

    def pop(self) -> Optional[int]:
        self._discard_stale()
        if not self._heap:
            return None
        k1, k2, node, eid = heapq.heappop(self._heap)
        # Ensure this is the live entry
        cur = self._entry_map.get(node)
        if cur and cur[3] == eid:
            del self._entry_map[node]
            return node
        return self.pop()

    def contains(self, node: int) -> bool:
        return node in self._entry_map

    def _discard_stale(self):
        while self._heap:
            k1, k2, node, eid = self._heap[0]
            cur = self._entry_map.get(node)
            if cur and cur[3] == eid:
                return
            heapq.heappop(self._heap)


def dstar_lite_search(
    graph: Dict[int, List[int]],
    samples: List[Tuple[float, float, float]],
    start: np.ndarray,
    goal: np.ndarray,
    obstacles,
    max_pitch_deg: float,
    r_min: float,
    speed: float,
    max_roll_deg: float,
    max_yaw_deg: float,
    start_yaw_deg=None,
) -> Tuple[Optional[List[Tuple[float, float, float]]], Dict]:
    """
    Run a single D* Lite search on the provided graph.

    Args:
        graph: adjacency dict
        samples: node positions (list of (x,y,z))
        start, goal: numpy arrays (3,)
        obstacles: list of obstacles (cylinders / AABBs)
        max_pitch_deg: pitch limit for an edge
        r_min, speed, max_roll_deg, max_yaw_deg: kept for API consistency/validation

    Returns:
        path, stats
    """
    n = len(samples)
    if n == 0 or graph is None:
        return None, {"time": 0.0, "expanded": 0, "rejects": []}

    pts = np.asarray(samples, dtype=float)
    # Append start/goal as virtual nodes if not already in samples
    s_idx = n
    g_idx = n + 1
    pts = np.vstack([pts, start.reshape(1, 3), goal.reshape(1, 3)])

    # Build adjacency including start/goal KNN links (collision-filtered)
    adj: Dict[int, List[int]] = {i: list(v) for i, v in graph.items()}
    adj[s_idx] = []
    adj[g_idx] = []

    def _knn(idx: int, K=20):
        d = np.linalg.norm(pts - pts[idx], axis=1)
        order = np.argsort(d)
        res = []
        for j in order[1:]:
            if len(res) >= K:
                break
            res.append(int(j))
        return res

    for node in (s_idx, g_idx):
        for nb in _knn(node, K=20):
            if nb == node:
                continue
            if not segment_in_obstacle(pts[node], pts[nb], obstacles):
                adj[node].append(nb)
                adj.setdefault(nb, []).append(node)

    # Reverse adjacency for preds
    preds: Dict[int, List[int]] = {i: [] for i in adj.keys()}
    for u, vs in adj.items():
        for v in vs:
            preds.setdefault(v, []).append(u)

    # Edge cost with obstacle and pitch checks
    def edge_cost(u: int, v: int) -> float:
        a = pts[u]
        b = pts[v]
        if segment_in_obstacle(a, b, obstacles):
            return float("inf")
        pit = abs(math.degrees(pitch_angle(a, b)))
        if pit > max_pitch_deg + 1e-6:
            return float("inf")
        # Approximate heading/roll constraints w.r.t. local goal direction
        # (no parent heading in D* Lite state; use u->goal as reference)
        try:
            seg_h = heading_xy(a, b)
            ref_h = heading_xy(a, goal)
            d_yaw = abs(math.degrees(angle_diff(seg_h, ref_h)))
            if d_yaw > max_yaw_deg + 1e-6:
                return float("inf")
            dist = euclid(a, b)
            r_req = required_turning_radius_chord(max(dist, 1e-6), math.radians(d_yaw))
            if r_req < r_min - 1e-6:
                return float("inf")
            roll = abs(math.degrees(roll_from_turning_radius(speed, max(r_req, 1e-6))))
            if roll > max_roll_deg + 1e-6:
                return float("inf")
        except Exception:
            pass
        return euclid(a, b)

    # Heuristic to start (because search runs from goal backward)
    def h(s: int) -> float:
        return euclid(pts[s], start)

    g = np.ones(len(pts)) * float("inf")
    rhs = np.ones(len(pts)) * float("inf")
    rhs[g_idx] = 0.0

    k_m = 0.0
    U = _PriorityQueue()

    def calculate_key(s: int) -> Tuple[float, float]:
        m = min(g[s], rhs[s])
        return (m + h(s) + k_m, m)

    U.insert(g_idx, calculate_key(g_idx))

    expanded = 0
    t0 = time.perf_counter()

    def update_vertex(u: int):
        if g[u] != rhs[u] and U.contains(u):
            U.update(u, calculate_key(u))
        elif g[u] != rhs[u] and not U.contains(u):
            U.insert(u, calculate_key(u))
        elif g[u] == rhs[u] and U.contains(u):
            U.remove(u)

    def compute_shortest_path():
        nonlocal expanded
        while True:
            k_top = U.top_key()
            k_start = calculate_key(s_idx)
            if (k_top[0] >= k_start[0] and k_top[1] >= k_start[1]) and rhs[s_idx] <= g[s_idx]:
                break
            u = U.pop()
            if u is None:
                break
            expanded += 1
            if g[u] > rhs[u]:
                g[u] = rhs[u]
                for s in preds.get(u, []):
                    if s == g_idx:
                        continue
                    c = edge_cost(s, u)
                    if c == float("inf"):
                        continue
                    rhs[s] = min(rhs[s], c + g[u])
                    update_vertex(s)
            else:
                g_old = g[u]
                g[u] = float("inf")
                for s in preds.get(u, []) + [u]:
                    if s == g_idx:
                        continue
                    if rhs[s] == edge_cost(s, u) + g_old:
                        min_s = float("inf")
                        for sp in adj.get(s, []):
                            c = edge_cost(s, sp)
                            if c == float("inf"):
                                continue
                            min_s = min(min_s, c + g[sp])
                        rhs[s] = min_s
                    update_vertex(s)

    compute_shortest_path()

    # Reconstruct path greedily using rhs/g (like main loop step 34)
    path = [tuple(pts[s_idx])]
    cur = s_idx
    guard = 0
    while cur != g_idx and guard < 10000:
        guard += 1
        succs = adj.get(cur, [])
        best = None
        best_cost = float("inf")
        for s in succs:
            c = edge_cost(cur, s)
            if c == float("inf"):
                continue
            cost = c + g[s]
            if cost < best_cost - 1e-9:
                best_cost = cost
                best = s
        if best is None or best_cost == float("inf"):
            break
        cur = best
        path.append(tuple(pts[cur]))

    if cur != g_idx:
        return None, {"time": time.perf_counter() - t0, "expanded": expanded, "rejects": []}

    # Validate kinematics post-hoc; if violations exist, report but still return path
    kin = validate_kinematics_along_path(path, {
        "r_min": r_min,
        "speed": speed,
        "max_pitch_deg": max_pitch_deg,
        "max_roll_deg": max_roll_deg,
        "max_yaw_deg": max_yaw_deg,
        "simulation_speed_override": speed,
    })
    stats = {
        "time": time.perf_counter() - t0,
        "expanded": expanded,
        "rejects": [],  # D* Lite prunes via edge_cost; keeping empty for consistency
        "kin_violations": kin.get("violations", {}),
    }
    return path, stats

