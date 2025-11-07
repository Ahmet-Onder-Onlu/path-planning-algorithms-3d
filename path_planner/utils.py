"""
Utility functions for path planning.

Provides distance calculations, heading/pitch helpers, angle wrapping, and
simple kinematic relations that are reused across the project.
"""

import math
from math import degrees
import numpy as np

# Gravitational acceleration (m/s^2)
g = 9.81


def euclid(a, b):
    """Return the Euclidean distance between two 3D points."""
    return np.linalg.norm(np.array(a) - np.array(b))


def path_length(path):
    """Return the polyline length (sum of segment lengths)."""
    if len(path) < 2:
        return 0.0
    s = 0.0
    for i in range(1, len(path)):
        s += euclid(path[i - 1], path[i])
    return s


def heading_xy(a, b):
    """Heading angle (radians) from point ``a`` to ``b`` projected to XY."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.atan2(dy, dx)


def pitch_angle(a, b):
    """Pitch angle (radians) from ``a`` to ``b`` (positive = climb)."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    horiz = math.hypot(dx, dy)
    return math.atan2(dz, horiz)


def angle_diff(a, b):
    """Return the wrapped difference ``a-b`` in radians within [-pi, pi]."""
    d = a - b
    while d > math.pi:
        d -= 2 * math.pi
    while d < -math.pi:
        d += 2 * math.pi
    return d


def required_turning_radius_chord(dist, delta_heading):
    """Required turn radius for chord length and heading change.

    - ``dist``: chord length in meters
    - ``delta_heading``: heading change in radians
    Returns the circular arc radius that connects chord endpoints.
    """
    if abs(delta_heading) < 1e-6:
        return float("inf")
    denom = 2.0 * math.sin(abs(delta_heading) / 2.0)
    if abs(denom) < 1e-9:
        return float("inf")
    return dist / denom


def roll_from_turning_radius(speed, r):
    """Return the bank/roll angle (radians) needed for speed and radius.

    Uses the coordinated-turn relation: tan(phi) = V^2 / (g * r).
    """
    if r == float("inf"):
        return 0.0
    return math.atan2(speed * speed, g * r)


# --- Validation helpers ---
def validate_graph(graph: dict, samples, obstacles) -> dict:
    """Basic graph checks: symmetry, collisions, connectivity."""
    issues = {"bad_keys": [], "asym_edges": [], "colliding_edges": []}

    try:
        from path_planner.graphs.prm import segment_in_obstacle
    except Exception:
        segment_in_obstacle = None

    adj = {}
    for k, vs in (graph or {}).items():
        try:
            ki = int(k)
        except Exception:
            issues["bad_keys"].append(k)
            continue
        adj[ki] = [int(x) for x in (vs or [])]

    for i, nbrs in adj.items():
        for j in nbrs:
            if i not in (adj.get(j) or []):
                issues["asym_edges"].append((i, j))
            if segment_in_obstacle is not None and samples is not None:
                try:
                    a = np.asarray(samples[i], dtype=float)
                    b = np.asarray(samples[j], dtype=float)
                    if segment_in_obstacle(a, b, obstacles):
                        issues["colliding_edges"].append((i, j))
                except Exception:
                    pass

    visited = set()
    nodes = list(adj.keys())
    comp_count = 0
    for s in nodes:
        if s in visited:
            continue
        comp_count += 1
        stack = [s]
        visited.add(s)
        while stack:
            u = stack.pop()
            for v in adj.get(u, []):
                if v not in visited:
                    visited.add(v)
                    stack.append(v)

    return {
        "num_nodes": len(nodes),
        "num_edges": sum(len(v) for v in adj.values()),
        "components": comp_count,
        "issues": issues,
    }


def validate_path(path, obstacles) -> dict:
    ok = path is not None and len(path) >= 2
    collides = False
    if ok:
        try:
            from path_planner.graphs.prm import segment_in_obstacle
        except Exception:
            segment_in_obstacle = None
        if segment_in_obstacle is not None:
            arr = np.asarray(path, dtype=float)
            for i in range(len(arr) - 1):
                if segment_in_obstacle(arr[i], arr[i + 1], obstacles):
                    collides = True
                    break
    return {"ok": ok, "collides": collides}


def validate_kinematics_along_path(path, params: dict) -> dict:
    if path is None or len(path) < 2:
        return {"length": 0, "violations": {}}
    pts = np.asarray(path, dtype=float)
    speed = float(params.get("simulation_speed_override") or params.get("speed") or 50.0)
    r_min = float(params.get("r_min") or 50.0)
    max_pitch_deg = float(params.get("max_pitch_deg") or 12.0)
    max_roll_deg = float(params.get("max_roll_deg") or 30.0)
    max_yaw_deg = float(params.get("max_yaw_deg") or 30.0)

    viol = {"yaw": [], "pitch": [], "roll": [], "radius": []}

    from_heading = heading_xy(pts[0], pts[1])
    for i in range(1, len(pts)):
        a, b = pts[i - 1], pts[i]
        new_h = heading_xy(a, b)
        d_yaw = abs(degrees(angle_diff(new_h, from_heading)))
        if d_yaw > max_yaw_deg + 1e-6:
            viol["yaw"].append(i - 1)
        pit = abs(degrees(pitch_angle(a, b)))
        if pit > max_pitch_deg + 1e-6:
            viol["pitch"].append(i - 1)
        chord = float(np.linalg.norm(b[:2] - a[:2]))
        r_req = required_turning_radius_chord(max(chord, 1e-6), np.radians(d_yaw))
        if r_req < r_min - 1e-6:
            viol["radius"].append(i - 1)
        roll = abs(degrees(roll_from_turning_radius(speed, max(r_req, 1e-6))))
        if roll > max_roll_deg + 1e-6:
            viol["roll"].append(i - 1)
        from_heading = new_h

    return {"length": len(pts), "violations": viol}


