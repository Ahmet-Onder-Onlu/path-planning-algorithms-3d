"""
Lazy Theta* search algorithm with kinematic constraints.
Key difference: It validates LOS (line-of-sight) not during neighbor expansion
but when the node is popped for expansion; if LOS fails, it repairs the parent.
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
        deg += 360
    return deg


def _kinematic_edge_ok(a: np.ndarray, b: np.ndarray, from_heading: float,
                       r_min: float, speed: float,
                       max_pitch_deg: float, max_roll_deg: float, max_yaw_deg: float):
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
    new_heading = heading_xy(a, b)
    ddeg = abs(math.degrees(angle_diff(new_heading, parent_heading)))
    return ddeg <= (cone_deg * 0.5)


def lazy_theta_star_search(graph: Dict[int, List[int]],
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
    Lazy Theta* search algorithm with kinematic constraints.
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

    if start_yaw_deg is not None:
        init_heading = math.radians(float(start_yaw_deg))
    else:
        init_heading = heading_xy(start, goal)

    def heuristic(node_idx):
        return euclid(arr[node_idx], goal)

    # visited: key=(node,hq) -> (g, parent_key, heading)
    visited: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]], float]] = {}
    open_heap = []
    closed = set()
    expanded = 0
    rejects: List[Tuple[int, int, str]] = []

    start_hq = _heading_quant(init_heading)
    visited[(s_idx, start_hq)] = (0.0, None, init_heading)
    heapq.heappush(open_heap, (heuristic(s_idx), 0.0, s_idx, init_heading))

    t0 = time.perf_counter()
    while open_heap:
        f, gcost, node, heading = heapq.heappop(open_heap)
        hq = _heading_quant(heading)

        cur = visited.get((node, hq))
        if cur is None:
            continue
        best_g, parent_key, stored_heading = cur
        if gcost > best_g + 1e-9:
            continue

        # Lazy check: if there is no LOS(parent(node), node) then repair the parent
        if parent_key is not None:
            p_idx, p_hq = parent_key
            p_state = visited.get(parent_key)
            if p_state is not None:
                g_p, gp_key, p_heading = p_state
                pos_p = arr[p_idx]
                pos_n = arr[node]
                # Textbook Lazy Theta*: SetVertex repair triggers only if LOS(parent(n), n) is false
                if not _los_ok(pos_p, pos_n, obstacles, max_los_dist):
                    # Parent repair: choose best g + c via neighbors
                    best_alt = None
                    best_alt_heading = None
                    best_alt_parent = None
                    for nb in adj.get(node, []):
                        # Using only neighbors in closed is more stable
                        cand_keys = [k for k in visited.keys() if k[0] == nb]
                        for ck in cand_keys:
                            if ck not in closed and ck != (s_idx, start_hq):
                                continue
                            g_nb, nb_parent, nb_heading = visited[ck]
                            # For repair candidates apply LOS and kinematic checks only
                            # (cone constraint is not mandatory here; LOS is the key rule)
                            if not _los_ok(arr[nb], arr[node], obstacles, max_los_dist):
                                continue
                            ok_edge, reason = _kinematic_edge_ok(arr[nb], arr[node], nb_heading,
                                                                 r_min, speed,
                                                                 max_pitch_deg, max_roll_deg, max_yaw_deg)
                            if not ok_edge:
                                if reason is not None:
                                    rejects.append((nb, node, f"repair:{reason}"))
                                continue
                            cand_g = g_nb + euclid(arr[nb], arr[node])
                            if best_alt is None or cand_g < best_alt:
                                best_alt = cand_g
                                best_alt_heading = heading_xy(arr[nb], arr[node])
                                best_alt_parent = ck

                    if best_alt is not None and (best_alt < best_g - 1e-9 or parent_key is None):
                        # Update and push back into the queue
                        visited[(node, _heading_quant(best_alt_heading))] = (best_alt, best_alt_parent, best_alt_heading)
                        heapq.heappush(open_heap, (best_alt + heuristic(node), best_alt, node, best_alt_heading))
                        # Skip expanding this version now
                        continue

        expanded += 1
        closed.add((node, hq))

        if node == g_idx:
            # reconstruct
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

    # Expansion: for v, prefer parent(node) as parent if available, else node
        for nb in adj.get(node, []):
            pos_n = arr[node]
            pos_v = arr[nb]

            # Lazy Theta* expansion:
            # Assume LOS(parent(u), v) holds and use parent(u) as the provisional parent
            # (skip u) when available; otherwise fall back to u.
            # The LOS(parent(v), v) will be validated when v is popped; if it fails,
            # RepairVertex will relink v.
            cand_parent_key = parent_key if parent_key is not None else (node, hq)
            g_par, gp_key, par_heading = visited[cand_parent_key]

            # Optional cone gating: accept only if within angle cone
            if use_cone and not _cone_ok(par_heading, arr[cand_parent_key[0]], pos_v, cone_deg):
                # If outside the cone, try the standard u->v
                ok_std, reason_std = _kinematic_edge_ok(pos_n, pos_v, heading,
                                                        r_min, speed,
                                                        max_pitch_deg, max_roll_deg, max_yaw_deg)
                if ok_std:
                    new_g = best_g + euclid(pos_n, pos_v)
                    new_heading = heading_xy(pos_n, pos_v)
                    nb_key = (nb, _heading_quant(new_heading))
                    prev = visited.get(nb_key, (float('inf'), None, 0.0))[0]
                    if new_g < prev - 1e-9:
                        visited[nb_key] = (new_g, (node, hq), new_heading)
                        heapq.heappush(open_heap, (new_g + heuristic(nb), new_g, nb, new_heading))
                else:
                    rejects.append((node, nb, f"std:{reason_std}"))
                continue

            # Lazy: postpone LOS check, but limit very long assumed-visible links
            # with max_los_dist (if provided). This enforces JSON constraints
            # early and prevents overly long jumps.
            if (max_los_dist is not None) and (euclid(arr[cand_parent_key[0]], pos_v) > float(max_los_dist) + 1e-9):
                ok_edge, reason_edge = (False, "assumed_los_dist_exceeds_max")
            else:
                # Kinematic check (performed regardless of deferred LOS)
                ok_edge, reason_edge = _kinematic_edge_ok(arr[cand_parent_key[0]], pos_v, par_heading,
                                                          r_min, speed,
                                                          max_pitch_deg, max_roll_deg, max_yaw_deg)
            if not ok_edge:
                # Try standard u->v
                ok_std, reason_std = _kinematic_edge_ok(pos_n, pos_v, heading,
                                                        r_min, speed,
                                                        max_pitch_deg, max_roll_deg, max_yaw_deg)
                if ok_std:
                    new_g = best_g + euclid(pos_n, pos_v)
                    new_heading = heading_xy(pos_n, pos_v)
                    nb_key = (nb, _heading_quant(new_heading))
                    prev = visited.get(nb_key, (float('inf'), None, 0.0))[0]
                    if new_g < prev - 1e-9:
                        visited[nb_key] = (new_g, (node, hq), new_heading)
                        heapq.heappush(open_heap, (new_g + heuristic(nb), new_g, nb, new_heading))
                else:
                    # Log the reason why parent->v was not accepted, as well as std failure
                    if reason_edge is not None:
                        rejects.append((cand_parent_key[0], nb, f"lazy_parent_edge:{reason_edge}"))
                    if reason_std is not None:
                        rejects.append((node, nb, f"std:{reason_std}"))
                continue

            # Compute g and heading for parent(node) -> v
            new_g = g_par + euclid(arr[cand_parent_key[0]], pos_v)
            new_heading = heading_xy(arr[cand_parent_key[0]], pos_v)
            nb_key = (nb, _heading_quant(new_heading))
            prev = visited.get(nb_key, (float('inf'), None, 0.0))[0]
            if new_g < prev - 1e-9:
                visited[nb_key] = (new_g, cand_parent_key, new_heading)
                heapq.heappush(open_heap, (new_g + heuristic(nb), new_g, nb, new_heading))

    stats = {"expanded": expanded, "rejects": rejects, "time": time.perf_counter() - t0}
    return None, stats

