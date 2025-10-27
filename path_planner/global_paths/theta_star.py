"""
Theta* (any-angle) search algorithm with kinematic constraints.
Maintains constraints on turning radius, pitch, roll, and yaw for UAVs.

Notes:
- During neighbor expansion, if there is LOS (line-of-sight) between parent(u)
    (or grandparent depending on state) and v, and it is kinematically feasible,
    use (parent(u) -> v) instead of direct (u -> v).
- Works on PRM or Grid graphs; on PRM, collision checks rely on
    the existing segment_in_obstacle function.
"""
import heapq
import math
import time
from typing import Dict, List, Tuple, Optional

import numpy as np

from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius
)
from path_planner.graphs.prm import segment_in_obstacle


def _heading_quant(h: float) -> int:
    deg = int(round(math.degrees(h)))
    if deg > 180:
        deg -= 360
    if deg <= -180:
        # normalize to (-180, 180]
        deg += 360
    return deg


def _kinematic_edge_ok(a: np.ndarray, b: np.ndarray, from_heading: float,
                       r_min: float, speed: float,
                       max_pitch_deg: float, max_roll_deg: float, max_yaw_deg: float) -> Tuple[bool, Optional[str]]:
    dist = euclid(a, b)
    if dist < 1e-6:
        return False, "zero_length"
    new_heading = heading_xy(a, b)
    delta_yaw = angle_diff(new_heading, from_heading)
    pitch = abs(math.degrees(pitch_angle(a, b)))

    if pitch > max_pitch_deg:
        return False, f"pitch {pitch:.1f}>{max_pitch_deg}"

    r_req = required_turning_radius_chord(dist, delta_yaw)
    if r_req < r_min:
        return False, f"donus_yaricapi {r_req:.1f}<{r_min}"

    roll_rad = roll_from_turning_radius(speed, r_req)
    roll_deg = abs(math.degrees(roll_rad))
    if roll_deg > max_roll_deg:
        return False, f"roll {roll_deg:.1f}>{max_roll_deg}"

    if abs(math.degrees(delta_yaw)) > max_yaw_deg:
        return False, f"yaw {abs(math.degrees(delta_yaw)):.1f}>{max_yaw_deg}"

    return True, None


def _los_ok(a: np.ndarray, b: np.ndarray, obstacles, max_los_dist: Optional[float]) -> bool:
    if max_los_dist is not None:
        if euclid(a, b) > float(max_los_dist) + 1e-9:
            return False
    return not segment_in_obstacle(a, b, obstacles)


def _cone_ok(parent_heading: float, a: np.ndarray, b: np.ndarray, cone_deg: float) -> bool:
    # a -> b yonu ile parent_heading farki
    new_heading = heading_xy(a, b)
    ddeg = abs(math.degrees(angle_diff(new_heading, parent_heading)))
    return ddeg <= (cone_deg * 0.5)


def theta_star_search(graph: Dict[int, List[int]],
                      samples: List[Tuple[float, float, float]],
                      start: np.ndarray,
                      goal: np.ndarray,
                      r_min: float,
                      speed: float,
                      max_pitch_deg: float,
                      max_roll_deg: float,
                      max_yaw_deg: float,
                      obstacles,
                      start_yaw_deg: Optional[float],
                      use_cone: bool,
                      cone_deg: float,
                      max_los_dist: Optional[float]):
    """
    Kinematik kisitli Theta* arama algoritmasi.

    Returns:
        path: liste veya None
        stats: {expanded, rejects, time}
    """
    samples = list(samples)
    pts = samples.copy()

    s_idx = len(pts)
    g_idx = len(pts) + 1
    pts.append(tuple(start))
    pts.append(tuple(goal))

    arr = np.array(pts)

    def knn_indices(idx, K=20):
        d = np.linalg.norm(arr - arr[idx], axis=1)
        idxs = np.argsort(d)
        return [int(i) for i in idxs if i != idx][:K]

    # Adjacency list + start/goal connections (filtering S/G links for obstacle intersections)
    adj = {i: list(neighs) for i, neighs in graph.items()}
    def safe_knn_links(idx):
        raw = [int(j) for j in knn_indices(idx, K=20) if j < len(graph)]
        if obstacles is None:
            return raw
        res = []
        for j in raw:
            if not segment_in_obstacle(arr[idx], arr[j], obstacles):
                res.append(int(j))
        return res

    adj[s_idx] = safe_knn_links(s_idx)
    adj[g_idx] = safe_knn_links(g_idx)
    for nb in adj[s_idx]:
        adj.setdefault(nb, []).append(s_idx)
    for nb in adj[g_idx]:
        adj.setdefault(nb, []).append(g_idx)

    # Initial heading
    if start_yaw_deg is not None:
        init_heading = math.radians(float(start_yaw_deg))
    else:
        init_heading = heading_xy(start, goal)

    def heuristic(node_idx):
        return euclid(arr[node_idx], goal)

    open_heap = []
    # visited: key=(node_idx, hq) -> (g, parent_key, heading_rad)
    visited: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]], float]] = {}

    start_hq = _heading_quant(init_heading)
    heapq.heappush(open_heap, (heuristic(s_idx), 0.0, s_idx, init_heading, None))
    visited[(s_idx, start_hq)] = (0.0, None, init_heading)
    expanded = 0
    rejects: List[Tuple[int, int, str]] = []

    t0 = time.perf_counter()
    while open_heap:
        f, gcost, node, heading, parent_key = heapq.heappop(open_heap)
        hq = _heading_quant(heading)

        current = visited.get((node, hq))
        if current is None:
            continue
        best_g, best_parent, stored_heading = current
        if best_g < gcost - 1e-9:
            continue

        expanded += 1

        if node == g_idx:
            # Reconstruct path using (node,hq) keys
            path_states = []
            cur_key = (node, hq)
            while cur_key is not None:
                n_idx, _ = cur_key
                g_val, p_key, _h = visited[cur_key]
                path_states.append(n_idx)
                cur_key = p_key
            path_states.reverse()
            path = [tuple(arr[int(i)]) for i in path_states]
            stats = {"expanded": expanded, "rejects": rejects, "time": time.perf_counter() - t0}
            return path, stats

    # Neighbors
        for nb in adj.get(node, []):
            pos_u = arr[node]
            pos_v = arr[nb]

            # 1) Standard expansion u->v
            ok_std, reason_std = _kinematic_edge_ok(pos_u, pos_v, heading,
                                                    r_min, speed,
                                                    max_pitch_deg, max_roll_deg, max_yaw_deg)
            new_g_std = None
            new_heading_std = None
            if ok_std:
                # On PRM, edges are pre-filtered by obstacle checks; for grid use-cases
                # one may optionally add an extra LOS check here.
                # Currently, no extra LOS requirement for the standard edge.
                d_uv = euclid(pos_u, pos_v)
                new_g_std = best_g + d_uv
                new_heading_std = heading_xy(pos_u, pos_v)
            else:
                if reason_std is not None:
                    rejects.append((node, nb, f"std:{reason_std}"))

            # 2) Theta* shortcut: parent(u) -> v (LOS is only checked between parent(u) and v)
            new_g_skip = None
            new_heading_skip = None
            skip_parent_key = None
            if parent_key is not None:
                pu_idx, pu_hq = parent_key
                # parent state's heading
                p_state = visited.get(parent_key)
                if p_state is not None:
                    g_p, pp_key, p_heading = p_state
                    pos_p = arr[pu_idx]
                    # optional cone test
                    cone_ok = True
                    if use_cone:
                        cone_ok = _cone_ok(p_heading, pos_p, pos_v, cone_deg)
                    # los + kinematic from parent heading
                    if cone_ok and _los_ok(pos_p, pos_v, obstacles, max_los_dist):
                        ok_skip, reason_skip = _kinematic_edge_ok(pos_p, pos_v, p_heading,
                                                                  r_min, speed,
                                                                  max_pitch_deg, max_roll_deg, max_yaw_deg)
                        if ok_skip:
                            d_pv = euclid(pos_p, pos_v)
                            new_g_skip = g_p + d_pv
                            new_heading_skip = heading_xy(pos_p, pos_v)
                            skip_parent_key = parent_key
                        else:
                            if reason_skip is not None:
                                rejects.append((pu_idx, nb, f"skip:{reason_skip}"))

            # Decide: use the better candidate
            candidates = []
            if new_g_std is not None:
                candidates.append((new_g_std, new_heading_std, (node, hq)))
            if new_g_skip is not None:
                candidates.append((new_g_skip, new_heading_skip, skip_parent_key))

            if not candidates:
                continue

            cand_g, cand_heading, cand_parent_key = min(candidates, key=lambda t: t[0])
            nb_key = (nb, _heading_quant(cand_heading))
            prev = visited.get(nb_key, (float('inf'), None, 0.0))[0]
            if cand_g < prev - 1e-9:
                visited[nb_key] = (cand_g, cand_parent_key, cand_heading)
                f_new = cand_g + heuristic(nb)
                heapq.heappush(open_heap, (f_new, cand_g, nb, cand_heading, cand_parent_key))

    stats = {"expanded": expanded, "rejects": rejects, "time": time.perf_counter() - t0}
    return None, stats

