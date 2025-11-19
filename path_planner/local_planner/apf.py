"""
Artificial Potential Field (APF) local planner in 3D (UAV).

This is a lightweight, reactive planner that computes a short-horizon path
from current pose to goal using attractive/repulsive potentials. It enforces
basic kinematic feasibility per step (yaw change, min turning radius, roll,
and pitch limits) using the project utilities.

Obstacle formats supported:
- Vertical cylinder: [ox, oy, oz0, radius, height]
- Axis-aligned box: [xmin, ymin, zmin, xmax, ymax, zmax]
"""
from typing import List, Tuple, Optional
import math
import numpy as np

from path_planner.utils import (
    euclid, heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)
from path_planner.graphs.prm import segment_in_obstacle


def _nearest_point_on_aabb(p, box):
    xmin, ymin, zmin, xmax, ymax, zmax = [float(v) for v in box]
    if xmin > xmax: xmin, xmax = xmax, xmin
    if ymin > ymax: ymin, ymax = ymax, ymin
    if zmin > zmax: zmin, zmax = zmax, zmin
    x = min(max(p[0], xmin), xmax)
    y = min(max(p[1], ymin), ymax)
    z = min(max(p[2], zmin), zmax)
    return np.array([x, y, z], dtype=float)


def _repulsive_force(p: np.ndarray,
                     obstacle,
                     d0: float,
                     k_rep: float) -> np.ndarray:
    """Compute simple repulsive force for cylinder/AABB near the surface.

    Returns 3D vector (not normalized), zero if beyond d0.
    """
    arr = np.asarray(obstacle, dtype=float).reshape(-1)
    if arr.size >= 6:
        # AABB
        q = _nearest_point_on_aabb(p, arr[:6])
        v = p - q
        dist = float(np.linalg.norm(v))
        if dist < 1e-9 or dist > d0:
            return np.zeros(3)
        return k_rep * (1.0 / dist - 1.0 / d0) * (v / max(1e-9, dist)) / (dist * dist)
    elif arr.size >= 5:
        # Vertical cylinder; ignore top/bottom when projecting in XY, but clamp Z in range
        ox, oy, oz0, radius, height = arr[:5]
        cx, cy = float(ox), float(oy)
        r = float(radius)
        # project to XY ring at current z
        vxy = np.array([p[0] - cx, p[1] - cy, 0.0])
        dxy = float(np.linalg.norm(vxy[:2]))
        # handle center case
        if dxy < 1e-9:
            # push outward arbitrarily
            vxy = np.array([1.0, 0.0, 0.0])
            dxy = 1.0
        # signed distance in XY to lateral surface
        dist = max(0.0, dxy - r)
        if dist > d0:
            return np.zeros(3)
        vdir = vxy / dxy
        return k_rep * (1.0 / max(1e-9, dist) - 1.0 / d0) * (vdir / max(1e-9, dist**2))
    return np.zeros(3)


def _attractive_force(p: np.ndarray, g: np.ndarray, k_att: float) -> np.ndarray:
    v = g - p
    d = float(np.linalg.norm(v))
    if d < 1e-9:
        return np.zeros(3)
    return k_att * (v / d)


def _limit_kinematics(p: np.ndarray,
                      p_next: np.ndarray,
                      prev_heading: float,
                      speed: float,
                      r_min: float,
                      max_pitch_deg: float,
                      max_roll_deg: float,
                      max_yaw_deg: float) -> Tuple[np.ndarray, float, bool]:
    """Project p->p_next step to respect yaw/pitch/roll limits and min radius.

    Returns: (new_point, new_heading, feasible)
    """
    # compute desired heading
    h_des = heading_xy(p, p_next)
    d_yaw = angle_diff(h_des, prev_heading)
    # yaw limit
    max_dyaw = math.radians(float(max_yaw_deg))
    if abs(d_yaw) > max_dyaw:
        h_des = prev_heading + math.copysign(max_dyaw, d_yaw)
        # keep distance constant but rotate direction
        step = float(np.linalg.norm(p_next[:2] - p[:2]))
        p_next = np.array([p[0] + step * math.cos(h_des),
                           p[1] + step * math.sin(h_des),
                           p_next[2]], dtype=float)

    # turning radius check (approx via chord)
    chord = max(1e-3, float(np.linalg.norm(p_next[:2] - p[:2])))
    r_req = required_turning_radius_chord(chord, angle_diff(h_des, prev_heading))
    if r_req < r_min - 1e-6:
        return p, prev_heading, False

    # roll
    roll_rad = roll_from_turning_radius(speed, r_req)
    if abs(math.degrees(roll_rad)) > max_roll_deg + 1e-6:
        return p, prev_heading, False

    # pitch
    pit = abs(math.degrees(pitch_angle(p, p_next)))
    if pit > max_pitch_deg + 1e-6:
        # clamp z to satisfy pitch
        horiz = max(1e-6, float(np.linalg.norm(p_next[:2] - p[:2])))
        max_dz = math.tan(math.radians(max_pitch_deg)) * horiz
        dz = float(p_next[2] - p[2])
        dz = max(-max_dz, min(max_dz, dz))
        p_next = np.array([p_next[0], p_next[1], p[2] + dz], dtype=float)

    return p_next, h_des, True


def plan_apf_path(start: Tuple[float, float, float],
                  goal: Tuple[float, float, float],
                  bounds,
                  obstacles,
                  params: dict) -> Optional[List[Tuple[float, float, float]]]:
    """Plan a local path from start to goal via APF.

    Tuning parameters (with defaults if missing in params):
      apf_step: step size in meters (default 150.0)
      apf_k_att: attractive gain (1.0)
      apf_k_rep: repulsive gain (800.0)
      apf_d0: repulsion influence range (1000.0 m)
      apf_max_iters: iteration cap (3000)
      apf_goal_tol: goal tolerance (200.0 m)
    """
    p = np.array(start, dtype=float)
    g = np.array(goal, dtype=float)

    # Gains / settings
    step = float(params.get("apf_step", 150.0))
    k_att = float(params.get("apf_k_att", 1.0))
    k_rep = float(params.get("apf_k_rep", 800.0))
    d0 = float(params.get("apf_d0", 1000.0))
    iters = int(params.get("apf_max_iters", 3000))
    tol = float(params.get("apf_goal_tol", 200.0))

    # Kinematic limits
    speed = float(params.get("simulation_speed_override") or params.get("speed") or 50.0)
    r_min = float(params.get("r_min") or 50.0)
    max_pitch_deg = float(params.get("max_pitch_deg") or 12.0)
    max_roll_deg = float(params.get("max_roll_deg") or 30.0)
    max_yaw_deg = float(params.get("max_yaw_deg") or 30.0)

    # Initial heading toward goal
    heading = heading_xy(p, g)

    path = [tuple(p)]
    stuck_counter = 0

    def _clamp_bounds(q):
        return np.array([
            float(min(max(q[0], bounds[0][0]), bounds[0][1])),
            float(min(max(q[1], bounds[1][0]), bounds[1][1])),
            float(min(max(q[2], bounds[2][0]), bounds[2][1]))
        ], dtype=float)

    for _ in range(iters):
        if euclid(p, g) <= tol:
            path.append(tuple(g))
            return path

        # Attractive and repulsive forces
        f_att = _attractive_force(p, g, k_att)
        f_rep = np.zeros(3)
        for obs in obstacles or []:
            f_rep += _repulsive_force(p, obs, d0=d0, k_rep=k_rep)

        f = f_att + f_rep
        if not np.any(np.isfinite(f)) or (abs(f).sum() < 1e-9):
            # deadlock: nudge toward goal slightly
            f = _attractive_force(p, g, k_att=1.0)
        fn = np.linalg.norm(f)
        if fn < 1e-6:
            stuck_counter += 1
        else:
            stuck_counter = max(0, stuck_counter - 1)
        if stuck_counter >= 10:
            # inject perpendicular corrective force as in PPF
            perp = np.array([-math.sin(heading), math.cos(heading), 0.0])
            f = f + params.get("apf_escape_gain", 0.7) * perp
            stuck_counter = 0

        # Desired move
        f2 = f / (np.linalg.norm(f) + 1e-9)
        q = p + step * f2

        # Respect kinematics; may adjust heading or z
        q, heading_new, ok = _limit_kinematics(
            p, q, prev_heading=heading, speed=speed, r_min=r_min,
            max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
        )
        if not ok:
            # Reduce step and retry a few times
            reduced = False
            for _try in range(5):
                step2 = step * 0.6
                q2 = p + step2 * f2
                q2, heading_new2, ok2 = _limit_kinematics(
                    p, q2, prev_heading=heading, speed=speed, r_min=r_min,
                    max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                )
                if ok2:
                    q, heading_new = q2, heading_new2
                    step = step2
                    reduced = True
                    break
            if not reduced:
                return None

        q = _clamp_bounds(q)

        # If segment collides, steer sideways a bit
        if segment_in_obstacle(p, q, obstacles):
            # try two perpendicular yaw offsets
            for sgn in (+1, -1):
                off = heading + sgn * math.radians(30.0)
                cand = np.array([p[0] + step * math.cos(off), p[1] + step * math.sin(off), q[2]], dtype=float)
                cand, htmp, ok2 = _limit_kinematics(
                    p, cand, prev_heading=heading, speed=speed, r_min=r_min,
                    max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                )
                if ok2 and not segment_in_obstacle(p, cand, obstacles):
                    q, heading_new = cand, htmp
                    break
            else:
                return None

        path.append(tuple(q))
        heading = heading_new
        p = q

    return None

