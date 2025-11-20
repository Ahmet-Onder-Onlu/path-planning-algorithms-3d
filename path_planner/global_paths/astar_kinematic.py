"""
A* search algorithm with kinematic constraints
Accounts for turning radius, pitch, roll, and yaw constraints for UAVs
Also filters start/goal KNN links that intersect obstacles (important for
non-PRM graphs like Octree where base graph is safe but S/G links are added here).
"""
import heapq
import math
import time
from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius
)
from path_planner.graphs.prm import segment_in_obstacle

def astar_search(graph, samples, start, goal,
                 r_min, speed,
                 max_pitch_deg, max_roll_deg, max_yaw_deg,
                 obstacles,
                 start_yaw_deg):
    """
    A* search with kinematic constraints
    
    Args:
        graph: Adjacency list (dict)
        samples: List of node positions
        start: Start position [x,y,z]
        goal: Goal position [x,y,z]
        r_min: Minimum turning radius (m)
        speed: UAV speed (m/s)
        max_pitch_deg: Maximum pitch angle (deg)
        max_roll_deg: Maximum roll angle (deg)
        max_yaw_deg: Maximum yaw change (deg)
    
    Returns:
        path: Found path (list) or None
        stats: Statistics (dict)
    """
    samples = list(samples)
    pts = samples.copy()

    # Append start and goal to the graph so obstacle filtering can be applied
    s_idx = len(pts)
    g_idx = len(pts) + 1
    pts.append(tuple(start))
    pts.append(tuple(goal))

    import numpy as np
    arr = np.array(pts)

    def knn_indices(idx, K=20):
        """Find K nearest neighbors of a node"""
        d = np.linalg.norm(arr - arr[idx], axis=1)
        idxs = np.argsort(d)
        return [int(i) for i in idxs if i != idx][:K]

    # Update graph adjacency (for start and goal) with obstacle filtering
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
    
    # Add bidirectional links
    for nb in adj[s_idx]:
        adj.setdefault(nb, []).append(s_idx)
    for nb in adj[g_idx]:
        adj.setdefault(nb, []).append(g_idx)

    # Initial heading (from start toward goal)
    if start_yaw_deg is not None:
        init_heading = math.radians(float(start_yaw_deg))
    else:
        init_heading = heading_xy(start, goal)

    def heuristic(node_idx):
        """Euclidean distance to goal (heuristic)"""
        return euclid(arr[node_idx], goal)

    # A* search
    open_heap = []
    visited = {}

    def heading_quant(h):
        """Convert heading angle to degrees and normalize"""
        deg = int(round(math.degrees(h)))
        if deg > 180: 
            deg -= 360
        return deg

    start_hq = heading_quant(init_heading)
    heapq.heappush(open_heap, (heuristic(s_idx), 0.0, s_idx, init_heading, None))
    visited[(s_idx, start_hq)] = (0.0, None)
    expanded = 0
    rejects = []  # Store rejected edges with reasons

    t0 = time.perf_counter()
    while open_heap:
        f, gcost, node, heading, parent = heapq.heappop(open_heap)
        hq = heading_quant(heading)
        
    # Skip if already visited with a better g-cost
        if visited.get((node, hq), (float('inf'), None))[0] < gcost - 1e-9:
            continue

        expanded += 1
        
    # Reached the goal?
        if node == g_idx:
            # Reconstruct path
            path_states = []
            cur = (node, hq)
            while cur is not None:
                node_idx, hq_cur = cur
                g_val, parent_cur = visited[cur]
                path_states.append(node_idx)
                cur = parent_cur
            path_states.reverse()
            path = [tuple(arr[int(i)]) for i in path_states]
            stats = {"expanded": expanded, "rejects": rejects, "time": time.perf_counter() - t0}
            return path, stats

    # Examine neighbor nodes
        for nb in adj.get(node, []):
            pos_node = arr[node]
            pos_nb = arr[nb]
            dist = euclid(pos_node, pos_nb)
            if dist < 1e-6:
                continue

            # Compute new heading and angle changes
            new_heading = heading_xy(pos_node, pos_nb)
            delta_yaw = angle_diff(new_heading, heading)
            pitch = abs(math.degrees(pitch_angle(pos_node, pos_nb)))

            # Check kinematic constraints
            reason = None
            if pitch > max_pitch_deg:
                reason = f"pitch {pitch:.1f}>{max_pitch_deg}"
            else:
                r_req = required_turning_radius_chord(dist, delta_yaw)
                if r_req < r_min:
                    reason = f"donus_yaricapi {r_req:.1f}<{r_min}"
                else:
                    roll_rad = roll_from_turning_radius(speed, r_req)
                    roll_deg = abs(math.degrees(roll_rad))
                    if roll_deg > max_roll_deg:
                        reason = f"roll {roll_deg:.1f}>{max_roll_deg}"
                    elif abs(math.degrees(delta_yaw)) > max_yaw_deg:
                        reason = f"yaw {abs(math.degrees(delta_yaw)):.1f}>{max_yaw_deg}"

            # If constraints are violated, reject this edge
            if reason:
                rejects.append((node, nb, reason))
                continue

            # Compute new cost and update
            new_g = gcost + dist
            nb_key = (nb, heading_quant(new_heading))
            prev = visited.get(nb_key, (float('inf'), None))[0]
            if new_g < prev:
                visited[nb_key] = (new_g, (node, hq))
                f_new = new_g + heuristic(nb)
                heapq.heappush(open_heap, (f_new, new_g, nb, new_heading, (node, hq)))

    # No path found
    stats = {"expanded": expanded, "rejects": rejects, "time": time.perf_counter() - t0}
    return None, stats
