"""
Euler-spiral-like smoothing: ease heading change over a finite window and integrate.
This is an approximation that produces smooth heading transitions around corners.
"""
from typing import Optional
import numpy as np
import math

from path_planner.utils import (
    heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)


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


def _build_euler_spiral(pts: np.ndarray,
                        num_pts: int,
                        euler_window: float,
                        samples_per_corner: int) -> np.ndarray:
    N = len(pts)
    if N < 3:
        return _resample_equal_arc_length(pts, max(num_pts, N))
    out = [pts[0].copy()]
    for i in range(1, N-1):
        p_prev, p, p_next = pts[i-1], pts[i], pts[i+1]
        v1 = p[:2] - p_prev[:2]
        v2 = p_next[:2] - p[:2]
        L1 = float(np.linalg.norm(v1)); L2 = float(np.linalg.norm(v2))
        if L1 < 1e-6 or L2 < 1e-6:
            out.append(p.copy());
            continue
        h1 = math.atan2(v1[1], v1[0])
        h2 = math.atan2(v2[1], v2[0])
        dpsi = angle_diff(h2, h1)
        Lw = min(0.5*L1, 0.5*L2, float(euler_window))
        if Lw < 1.0 or abs(math.degrees(dpsi)) < 1.0:
            out.append(p.copy())
            continue
        u1 = v1 / L1
        s1 = p[:2] - u1 * Lw
        z1 = (1 - Lw/L1)*p_prev[2] + (Lw/L1)*p[2]
        u2 = v2 / L2
        s2 = p[:2] + u2 * Lw
        z2 = (Lw/L2)*p_next[2] + (1 - Lw/L2)*p[2]
        M = max(3, int(samples_per_corner))
        xy = []
        z_vals = np.linspace(z1, z2, M)
        ds = (2.0*Lw) / float(M-1)
        cur = np.array([s1[0], s1[1]], dtype=float)
        for k in range(M):
            t = k/float(M-1)
            hh = h1 + dpsi * (3*t*t - 2*t*t*t)
            if k > 0:
                cur = cur + ds * np.array([math.cos(hh), math.sin(hh)])
            xy.append(cur.copy())
        xy[-1] = s2.copy()
        out[-1] = np.array([s1[0], s1[1], z1])
        for k in range(1, M):
            out.append(np.array([xy[k][0], xy[k][1], z_vals[k]]))
    out.append(pts[-1].copy())
    return _resample_equal_arc_length(np.asarray(out), num_pts)


def euler_spiral_smooth(path_xyz: np.ndarray,
                        num_pts: int = 200,
                        euler_window: float = 400.0,
                        samples_per_corner: int = 40,
                        r_min: Optional[float] = None,
                        speed: Optional[float] = None,
                        max_pitch_deg: Optional[float] = None,
                        max_roll_deg: Optional[float] = None,
                        max_yaw_deg: Optional[float] = None,
                        start_yaw_deg: Optional[float] = None) -> np.ndarray:
    """
    Euler-spiral-like smoothing with non-recursive parameter adaptation.
    """
    pts = np.asarray(path_xyz, dtype=float)
    win = float(euler_window)
    sm = _build_euler_spiral(pts, num_pts=num_pts, euler_window=win, samples_per_corner=samples_per_corner)
    for _ in range(2):
        if not _violates(sm, r_min, speed, max_pitch_deg, max_roll_deg, max_yaw_deg):
            break
        win *= 1.5
        sm = _build_euler_spiral(pts, num_pts=num_pts, euler_window=win, samples_per_corner=samples_per_corner)
    return sm
