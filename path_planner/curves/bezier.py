"""
Composite cubic Bezier smoothing via Catmull-Rom to Bezier conversion.
3D path: treat x,y,z coordinates jointly per curve.
"""
from typing import Optional
import numpy as np
import math

from path_planner.utils import (
    heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)


def _violates(path_xyz: np.ndarray,
              r_min: Optional[float], speed: Optional[float],
              max_pitch_deg: Optional[float], max_roll_deg: Optional[float], max_yaw_deg: Optional[float]) -> bool:
    if path_xyz is None or len(path_xyz) < 3:
        return False
    prev_h = heading_xy(path_xyz[0], path_xyz[1])
    for i in range(1, len(path_xyz)):
        a = path_xyz[i - 1]
        b = path_xyz[i]
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-9:
            continue
        h = heading_xy(a, b)
        dyaw = angle_diff(h, prev_h)
        pitch = abs(math.degrees(pitch_angle(a, b)))
        if max_pitch_deg is not None and pitch > float(max_pitch_deg):
            return True
        if r_min is not None:
            r_req = required_turning_radius_chord(dist, dyaw)
            if r_req < float(r_min):
                return True
            if speed is not None and max_roll_deg is not None:
                roll = abs(math.degrees(roll_from_turning_radius(float(speed), r_req)))
                if roll > float(max_roll_deg):
                    return True
        if max_yaw_deg is not None and abs(math.degrees(dyaw)) > float(max_yaw_deg):
            return True
        prev_h = h
    return False


def _catmull_rom_to_bezier(P0, P1, P2, P3, s: float):
    """Convert Catmull-Rom (centripetal-ish via scale s) segment P1->P2 to cubic Bezier control points.
    s in [0, 1], lower s = smoother (larger control handle).
    Returns B0..B3 for cubic Bezier.
    """
    B0 = P1
    B3 = P2
    B1 = P1 + (P2 - P0) * (s / 6.0)
    B2 = P2 - (P3 - P1) * (s / 6.0)
    return B0, B1, B2, B3


def _bezier_eval(B0, B1, B2, B3, t):
    u = 1.0 - t
    return (u*u*u)*B0 + 3*u*u*t*B1 + 3*u*t*t*B2 + (t*t*t)*B3


def _build_bezier(pts: np.ndarray, num_pts: int, tension: float) -> np.ndarray:
    N = len(pts)
    if N < 2:
        return pts.copy()
    if N == 2:
        t = np.linspace(0, 1, num_pts)
        return (1 - t)[:, None] * pts[0] + t[:, None] * pts[1]

    P = []
    P.append(pts[0])
    P.extend(pts)
    P.append(pts[-1])
    P = np.asarray(P)

    seg_len = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    total = float(seg_len.sum()) or 1.0
    seg_counts = [max(2, int(round(num_pts * (l/total)))) for l in seg_len]
    diff = num_pts - sum(seg_counts)
    if diff != 0:
        seg_counts[-1] += diff

    s = max(0.0, min(1.0, 1.0 - float(tension)))
    out = []
    for i in range(N-1):
        P0, P1, P2, P3 = P[i], P[i+1], P[i+2], P[i+3]
        B0, B1, B2, B3 = _catmull_rom_to_bezier(P0, P1, P2, P3, s)
        m = seg_counts[i]
        for j in range(m):
            t = j/(m-1) if m>1 else 0.0
            out.append(_bezier_eval(B0, B1, B2, B3, t))
    return np.asarray(out)


def bezier_smooth(path_xyz: np.ndarray,
                  num_pts: int = 200,
                  tension: float = 0.0,
                  r_min: Optional[float] = None,
                  speed: Optional[float] = None,
                  max_pitch_deg: Optional[float] = None,
                  max_roll_deg: Optional[float] = None,
                  max_yaw_deg: Optional[float] = None,
                  start_yaw_deg: Optional[float] = None) -> np.ndarray:
    """
    Smooth with a Catmull-Rom-like composite Bezier. The parameter tension in [0,1]
    controls tightness (0 = smoother, 1 = tighter to polyline). Non-recursive.
    """
    pts = np.asarray(path_xyz, dtype=float)
    cur_tension = max(0.0, min(1.0, float(tension)))
    sm = _build_bezier(pts, num_pts=num_pts, tension=cur_tension)
    for _ in range(4):
        if not _violates(sm, r_min, speed, max_pitch_deg, max_roll_deg, max_yaw_deg):
            break
        cur_tension = max(0.0, cur_tension - 0.25)
        sm = _build_bezier(pts, num_pts=num_pts, tension=cur_tension)
    return sm
