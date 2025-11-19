"""
Dubins-A* global planner.

This is an implementation of a simplified Dubins-A* search that follows
the pseudocode described in the reference paper. It relies on the
Dubins-avoid helper to wrap individual obstacles with Dubins-compliant
paths and uses an A*-like search strategy with backtracking when a
segment cannot be connected directly to the goal.
"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from path_planner.graphs.prm import segment_in_obstacle
from path_planner.global_paths.dubins_avoid import generate_dubins_avoid_paths
from path_planner.utils import path_length

Point3D = Tuple[float, float, float]
Obstacle = Tuple[float, ...]


def _first_blocking_obstacle(a: Point3D, b: Point3D, obstacles: List[Obstacle]) -> Optional[Tuple[Obstacle, float]]:
    """Return first obstacle intersected along segment a->b and distance from a."""
    if not obstacles:
        return None
    best = None
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    for obs in obstacles:
        if segment_in_obstacle(a, b, [obs]):
            # approximate distance by projecting obstacle center to line
            arr = np.asarray(obs, dtype=float).reshape(-1)
            if arr.size >= 6:
                center = np.array([(arr[0] + arr[3]) * 0.5, (arr[1] + arr[4]) * 0.5, (arr[2] + arr[5]) * 0.5])
            elif arr.size >= 5:
                center = np.array([arr[0], arr[1], arr[2] + arr[4] * 0.5])
            else:
                center = np.array([arr[0], arr[1], arr[2] if arr.size > 2 else a[2]])
            dist = np.linalg.norm(center - a)
            if best is None or dist < best[1]:
                best = (obs, dist)
    return best


def _path_clear(path: List[Point3D], obstacles: List[Obstacle]) -> bool:
    if not path:
        return True
    for i in range(len(path) - 1):
        if segment_in_obstacle(path[i], path[i + 1], obstacles):
            return False
    return True


def dubins_astar_search(start: np.ndarray,
                        goal: np.ndarray,
                        r_min: float,
                        obstacles: List[Obstacle],
                        max_iterations: int = 2000) -> Tuple[Optional[List[Point3D]], Dict]:
    """
    Run the Dubins-A* search using the Dubins-avoid helper for obstacles.
    """
    start = tuple(float(x) for x in start)
    goal = tuple(float(x) for x in goal)
    if not obstacles or not segment_in_obstacle(start, goal, obstacles):
        return [start, goal], {"expanded": 1, "time": 0.0, "rejects": []}

    Node = Tuple[float, float, int, List[Point3D], Point3D]
    open_heap: List[Node] = []

    def heuristic(pt: Point3D) -> float:
        return math.dist(pt[:2], goal[:2])

    initial = (heuristic(start), 0.0, 0, [start], start)
    heapq.heappush(open_heap, initial)
    expanded = 0
    best_len = {start: 0.0}

    while open_heap and expanded < max_iterations:
        f_cost, g_cost, _, path, current = heapq.heappop(open_heap)
        expanded += 1
        if not segment_in_obstacle(current, goal, obstacles):
            full_path = path + [goal]
            return full_path, {"expanded": expanded, "time": 0.0, "rejects": []}

        blocking = _first_blocking_obstacle(current, goal, obstacles)
        if blocking is None:
            full_path = path + [goal]
            if _path_clear(full_path, obstacles):
                return full_path, {"expanded": expanded, "time": 0.0, "rejects": []}
            continue

        obs, _ = blocking
        options = generate_dubins_avoid_paths(current, goal, obs, r_min)
        if not options:
            continue

        for opt in options:
            if not opt or len(opt) < 2:
                continue
            partial = opt[:-1]  # exclude goal, we only move to exit node
            if not _path_clear(partial, [obs]):
                continue
            new_path = path[:-1] + partial
            new_cost = path_length(new_path)
            new_current = partial[-1]
            if best_len.get(new_current, float("inf")) <= new_cost - 1e-6:
                continue
            best_len[new_current] = new_cost
            h = heuristic(new_current)
            heapq.heappush(open_heap, (new_cost + h, new_cost, expanded, new_path, new_current))

    return None, {"expanded": expanded, "time": 0.0, "rejects": ["FAILED"]}
