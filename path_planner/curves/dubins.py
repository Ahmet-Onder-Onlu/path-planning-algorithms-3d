"""
Dubins-like corner fillet smoothing in XY with radius >= r_min.
Z component is interpolated along arc/segments.
This approximates Dubins smoothing for a discrete polyline path.
"""
from typing import Optional, List, Tuple
import numpy as np
import math

from path_planner.utils import (
    heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)


def _unit(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def _fillet_corner(p0, p1, p2, r_min: float):
    """
    Compute fillet arc for corner at p1 using XY geometry.
    Returns (ok, T1, T2, C, r_eff, left_turn)
    """
    a = np.array(p0, dtype=float)
    b = np.array(p1, dtype=float)
    c = np.array(p2, dtype=float)
    a2 = a[:2]; b2 = b[:2]; c2 = c[:2]
    v1 = _unit(b2 - a2)
    v2 = _unit(c2 - b2)
    if np.linalg.norm(v1) < 1e-9 or np.linalg.norm(v2) < 1e-9:
        return False, None, None, None, None, None
    dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
    theta = math.acos(dot)  # interior angle between segments
    if theta < math.radians(1.0):
        return False, None, None, None, None, None
    # distance from corner along each segment to tangent points
    t_needed = math.tan(theta/2.0)
    if t_needed < 1e-9:
        return False, None, None, None, None, None
    L1 = np.linalg.norm(b2 - a2)
    L2 = np.linalg.norm(c2 - b2)
    # upper bound for radius to fit within both segments
    r_max = min(L1, L2) / t_needed
    if r_max <= 1e-6:
        return False, None, None, None, None, None
    r_eff = min(max(r_min, 0.0), r_max)
    if r_eff < r_min - 1e-9:
        return False, None, None, None, None, None
    t = r_eff * t_needed
    T1 = b2 - v1 * t
    T2 = b2 + v2 * t
    # turning direction by z-component of cross(v1,v2)
    crossz = v1[0]*v2[1] - v1[1]*v2[0]
    left = True if crossz > 0 else False
    # normals (left-hand)
    n1 = np.array([-v1[1], v1[0]])
    n2 = np.array([-v2[1], v2[0]])
    sgn = +1.0 if left else -1.0
    C1 = T1 + sgn * n1 * r_eff
    C2 = T2 + sgn * n2 * r_eff
    C = 0.5*(C1 + C2)
    return True, T1, T2, C, r_eff, left


def _arc_points(C, r, ang1, ang2, left: bool, n: int):
    if left:
        if ang2 < ang1:
            ang2 += 2*math.pi
        ts = np.linspace(ang1, ang2, n)
    else:
        if ang1 < ang2:
            ang1 += 2*math.pi
        ts = np.linspace(ang1, ang2, n)
    out = np.stack([C[0] + r*np.cos(ts), C[1] + r*np.sin(ts)], axis=1)
    return out


def _resample_equal_arc_length(pts: np.ndarray, num_pts: int):
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    total = float(seg.sum()) or 1.0
    s_targets = np.linspace(0.0, total, num_pts)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for s in s_targets:
        i = int(np.searchsorted(cum, s, side='right') - 1)
        i = max(0, min(i, len(seg)-1))
        if seg[i] <= 1e-12:
            out.append(pts[i].copy())
        else:
            t = (s - cum[i]) / seg[i]
            out.append(pts[i]*(1-t) + pts[i+1]*t)
    return np.asarray(out)


def dubins_smooth(path_xyz: np.ndarray,
                  num_pts: int = 200,
                  r_min: Optional[float] = None,
                  speed: Optional[float] = None,
                  max_pitch_deg: Optional[float] = None,
                  max_roll_deg: Optional[float] = None,
                  max_yaw_deg: Optional[float] = None,
                  start_yaw_deg: Optional[float] = None,
                  arc_samples_per_90deg: int = 10) -> np.ndarray:
    """
    Fillet every interior corner with a circular arc of radius >= r_min.
    Returns a densified path with num_pts points.
    """
    pts = np.asarray(path_xyz, dtype=float)
    N = len(pts)
    if N < 3:
        return _resample_equal_arc_length(pts, max(num_pts, N))

    out_xy: List[np.ndarray] = []
    out_z: List[float] = []
    for i in range(N):
        if i == 0:
            out_xy.append(pts[i,:2]); out_z.append(pts[i,2])
            continue
        if i == N-1:
            out_xy.append(pts[i,:2]); out_z.append(pts[i,2])
            continue
        ok, T1, T2, C, r_eff, left = _fillet_corner(pts[i-1], pts[i], pts[i+1], float(r_min or 0.0))
        if not ok:
            out_xy.append(pts[i,:2]); out_z.append(pts[i,2])
            continue
        # replace sharp corner with: T1 -> arc -> T2
        # add T1 (but remove previous b->i sharp corner point)
        # Compute z at T1 and T2 by linear interpolation along adjacent segments
        # segment (i-1)->i
        L1 = np.linalg.norm((pts[i,:2] - pts[i-1,:2]))
        t1 = np.linalg.norm((T1 - pts[i-1,:2])) / (L1 + 1e-12)
        z_T1 = (1-t1)*pts[i-1,2] + t1*pts[i,2]
        # segment i->i+1
        L2 = np.linalg.norm((pts[i+1,:2] - pts[i,:2]))
        t2 = np.linalg.norm((T2 - pts[i,:2])) / (L2 + 1e-12)
        z_T2 = (1-t2)*pts[i,2] + t2*pts[i+1,2]

        # overwrite last point (which is the sharp corner) with T1
        out_xy[-1] = np.asarray(T1)
        out_z[-1] = z_T1
        # arc samples count proportional to angle
        ang1 = math.atan2(T1[1]-C[1], T1[0]-C[0])
        ang2 = math.atan2(T2[1]-C[1], T2[0]-C[0])
        # arc angle magnitude
        dth = abs((ang2 - ang1 + math.pi)%(2*math.pi) - math.pi)
        m = max(3, int(math.ceil(arc_samples_per_90deg * dth / (math.pi/2))))
        arc_xy = _arc_points(C, r_eff, ang1, ang2, left, m)
        # interpolate z along arc
        z_arc = np.linspace(z_T1, z_T2, m)
        for j in range(1, m):  # skip first (T1 already placed)
            out_xy.append(arc_xy[j])
            out_z.append(z_arc[j])

    # assemble polyline and resample to num_pts
    poly = np.column_stack([np.asarray(out_xy)[:,0], np.asarray(out_xy)[:,1], np.asarray(out_z)])
    sm = _resample_equal_arc_length(poly, num_pts)
    return sm

