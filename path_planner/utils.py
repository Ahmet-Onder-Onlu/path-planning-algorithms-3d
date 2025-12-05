"""
Utility functions for path planning.

Provides:
- Distance/angles helpers
- Kinematic relations (turn radius, roll)
- Aerodynamic/flight mechanics formulas (stall speed, turn performance)

Notes on formulas (fixed‑wing flight):
- Stall speed (level flight): V_stall = sqrt(2*W/(rho*S*CL_max))
- Banked stall speed: V_stall_turn = V_stall / sqrt(cos(phi))
- Min turn radius (roll‑limited): R_min = V^2 / (g * tan(phi_max))
- Max turn rate (yaw rate): psi_dot_max = g * tan(phi_max) / V
- Climb path angle (gamma): from T - D = W * sin(gamma) -> gamma = arcsin((T-D)/W)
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


# --- Aerodynamic/flight mechanics helpers ---

def stall_speed(weight_N: float, rho: float, wing_area_m2: float, CL_max: float) -> float:
    """Return stall speed (m/s) for level flight.

    V_stall = sqrt(2*W / (rho * S * CL_max))
    """
    rho = max(float(rho), 1e-6)
    S = max(float(wing_area_m2), 1e-6)
    CL = max(float(CL_max), 1e-6)
    W = max(float(weight_N), 1e-6)
    return math.sqrt(2.0 * W / (rho * S * CL))


def stall_speed_banked(V_stall: float, bank_rad: float) -> float:
    """Return banked stall speed V_stall_turn = V_stall / sqrt(cos(phi))."""
    c = max(math.cos(float(bank_rad)), 1e-6)
    return float(V_stall) / math.sqrt(c)


def min_turn_radius_from_roll(speed: float, bank_rad: float) -> float:
    """Return roll‑limited minimum turn radius.

    R_min = V^2 / (g * tan(phi))
    """
    tanp = math.tan(float(bank_rad))
    if abs(tanp) < 1e-9:
        return float("inf")
    return float(speed) * float(speed) / (g * tanp)


def max_turn_rate_from_roll(speed: float, bank_rad: float) -> float:
    """Return max yaw rate (rad/s): psi_dot = g * tan(phi) / V."""
    V = max(float(speed), 1e-6)
    return g * math.tan(float(bank_rad)) / V


def derive_aircraft_params(params: dict) -> dict:
    """Derive missing aircraft/aero parameters from JSON or sensible defaults.

    Inputs (optional keys in params):
      - mass_kg or weight_N
      - rho (air density, kg/m^3) [default 1.225]
      - wing_span_m (b), wing_area_m2 (S), aspect_ratio_AR
      - CL_max (max lift coefficient) [default 1.6]
    Returns dict with: mass_kg, weight_N, rho, wing_span_m, wing_area_m2, aspect_ratio_AR, CL_max
    """
    out = {}
    g_local = g
    mass = params.get("mass_kg")
    weight = params.get("weight_N")
    if weight is None and mass is not None:
        try:
            weight = float(mass) * g_local
        except Exception:
            weight = None
    if mass is None and weight is not None:
        try:
            mass = float(weight) / g_local
        except Exception:
            mass = None
    rho = params.get("rho", 1.225)
    b = params.get("wing_span_m")
    S = params.get("wing_area_m2")
    AR = params.get("aspect_ratio_AR")
    CLmax = params.get("CL_max", 1.6)
    # If two of (b,S,AR) exist, derive the third via AR = b^2 / S
    try:
        if AR is None and b is not None and S is not None:
            AR = (float(b) * float(b)) / float(S)
        elif S is None and b is not None and AR is not None:
            S = (float(b) * float(b)) / float(AR)
        elif b is None and S is not None and AR is not None:
            b = math.sqrt(float(S) * float(AR))
    except Exception:
        pass
    # Defaults if missing (typical for ~650–700 kg UAV with 12 m span)
    if b is None:
        b = 12.0
    if S is None:
        S = 14.0
    if AR is None:
        AR = (float(b) * float(b)) / float(S)
    if mass is None and weight is None:
        mass = 650.0
        weight = mass * g_local
    out.update({
        "mass_kg": float(mass),
        "weight_N": float(weight),
        "rho": float(rho),
        "wing_span_m": float(b),
        "wing_area_m2": float(S),
        "aspect_ratio_AR": float(AR),
        "CL_max": float(CLmax),
    })
    return out


def derive_kinematic_limits(params: dict) -> dict:
    """Compute effective kinematic limits from aircraft + mission params.

    - r_min_roll from roll limit and speed
    - V_stall (level) and V_stall_turn using max roll
    - speed_eff >= V_stall_turn (safety margin 5%)
    Returns dict with r_min_eff, r_min_roll, v_stall, v_stall_turn, speed_eff, turn_rate_max
    """
    aero = derive_aircraft_params(params)
    speed = float(params.get("speed", 50.0))
    max_roll_deg = float(params.get("max_roll_deg", 30.0))
    phi = math.radians(max_roll_deg)
    r_roll = min_turn_radius_from_roll(speed, phi)
    v_stall = stall_speed(aero["weight_N"], aero["rho"], aero["wing_area_m2"], aero["CL_max"])
    v_stall_turn = stall_speed_banked(v_stall, phi)
    speed_eff = max(speed, v_stall_turn * 1.05)
    r_param = float(params.get("r_min", 0.0))
    r_eff = max(r_param, r_roll)
    turn_rate_max = max_turn_rate_from_roll(speed_eff, phi)
    return {
        "r_min_eff": float(r_eff),
        "r_min_roll": float(r_roll),
        "v_stall": float(v_stall),
        "v_stall_turn": float(v_stall_turn),
        "speed_eff": float(speed_eff),
        "turn_rate_max": float(turn_rate_max),
        **aero,
    }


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


# --- Dynamic collision prediction helpers ---
def velocity_from_speed_heading(speed_mps: float, heading_deg: float, climb_rate_mps: float = 0.0) -> np.ndarray:
    """
    Build a 3D velocity vector from speed, heading (deg, XY plane), and climb rate.
    Heading 0 deg points along +X, 90 deg along +Y.
    """
    spd = float(speed_mps)
    th = math.radians(float(heading_deg))
    vx = spd * math.cos(th)
    vy = spd * math.sin(th)
    vz = float(climb_rate_mps)
    return np.array([vx, vy, vz], dtype=float)


def closest_point_of_approach(p_u: np.ndarray, v_u: np.ndarray,
                              p_o: np.ndarray, v_o: np.ndarray) -> dict:
    """
    Compute CPA/TCPA between UAV and moving obstacle in 3D (projected to XY for distance).

    Returns dict with:
      - tcpa: time to closest approach [s]
      - dcpa: distance at closest approach [m] (XY-plane)
      - p_u_cpa: UAV position at CPA (3D)
      - p_o_cpa: Obstacle position at CPA (3D)
    """
    p_u = np.asarray(p_u, dtype=float)
    v_u = np.asarray(v_u, dtype=float)
    p_o = np.asarray(p_o, dtype=float)
    v_o = np.asarray(v_o, dtype=float)

    # Relative motion (use XY for distance metric)
    r = (p_u - p_o)[:2]
    v = (v_u - v_o)[:2]
    v2 = float(np.dot(v, v))
    if v2 <= 1e-12:
        tcpa = 0.0
    else:
        tcpa = - float(np.dot(r, v)) / v2
    # Clamp tcpa to non-negative (future only)
    if not np.isfinite(tcpa):
        tcpa = 0.0
    tcpa = max(0.0, tcpa)

    p_u_cpa = p_u + v_u * tcpa
    p_o_cpa = p_o + v_o * tcpa
    dcpa = float(np.linalg.norm((p_u_cpa - p_o_cpa)[:2]))
    return {"tcpa": tcpa, "dcpa": dcpa, "p_u_cpa": p_u_cpa, "p_o_cpa": p_o_cpa}


def collision_risk(p_u: np.ndarray, v_u: np.ndarray,
                   p_o: np.ndarray, v_o: np.ndarray,
                   safety_radius_m: float = 200.0,
                   tcpa_horizon_s: float = 45.0,
                   detection_range_m: float = 1000.0) -> dict:
    """
    Assess collision risk with a moving obstacle using CPA metrics.

    Flags risk if:
      - current separation < detection_range_m, and
      - tcpa within horizon, and
      - dcpa < safety_radius_m
    """
    p_u = np.asarray(p_u, dtype=float)
    p_o = np.asarray(p_o, dtype=float)
    cur_sep = float(np.linalg.norm((p_u - p_o)[:2]))
    metrics = closest_point_of_approach(p_u, np.asarray(v_u, float), p_o, np.asarray(v_o, float))
    risk = (
        cur_sep <= float(detection_range_m) and
        metrics["tcpa"] <= float(tcpa_horizon_s) and
        metrics["dcpa"] <= float(safety_radius_m)
    )
    return {"risk": bool(risk), **metrics, "current_sep": cur_sep}


def bbox_from_cylinder(center_xy: np.ndarray, radius_m: float, z_min: float, z_max: float):
    """
    Axis-aligned bounding box for a vertical cylinder used by local planner.
    Returns (xmin, ymin, zmin, xmax, ymax, zmax).
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r = float(max(radius_m, 0.0))
    return (cx - r, cy - r, float(z_min), cx + r, cy + r, float(z_max))
