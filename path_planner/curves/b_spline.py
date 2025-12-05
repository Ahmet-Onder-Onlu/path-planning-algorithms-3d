"""
B-spline curve smoothing for 3D paths (moved from smoothing.py)
"""
import numpy as np
import math
import warnings
from typing import Optional

from path_planner.utils import (
    heading_xy, pitch_angle, angle_diff,
    required_turning_radius_chord, roll_from_turning_radius,
)


def _violates_constraints(path_xyz: np.ndarray,
                          r_min: Optional[float], speed: Optional[float],
                          max_pitch_deg: Optional[float],
                          max_roll_deg: Optional[float],
                          max_yaw_deg: Optional[float]) -> bool:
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
        if max_yaw_deg is not None:
            if abs(math.degrees(dyaw)) > float(max_yaw_deg):
                return True
        prev_h = h
    return False


def _align_start_heading(sm: np.ndarray, start_yaw_deg: Optional[float]) -> np.ndarray:
    if sm is None or len(sm) < 2 or start_yaw_deg is None:
        return sm
    desired = math.radians(float(start_yaw_deg))
    cur = heading_xy(sm[0], sm[1])
    d = abs(math.degrees(angle_diff(cur, desired)))
    if d < 2.0:
        return sm
    seg_len = float(np.linalg.norm(sm[1] - sm[0]))
    dx = seg_len * math.cos(desired)
    dy = seg_len * math.sin(desired)
    dz = sm[1, 2] - sm[0, 2]
    sm2 = sm.copy()
    sm2[1] = np.array([sm[0, 0] + dx, sm[0, 1] + dy, sm[0, 2] + dz])
    return sm2


def bspline_smooth(path_xyz: np.ndarray,
                   degree: int = 3,
                   num_pts: int = 200,
                   r_min: Optional[float] = None,
                   speed: Optional[float] = None,
                   max_pitch_deg: Optional[float] = None,
                   max_roll_deg: Optional[float] = None,
                   max_yaw_deg: Optional[float] = None,
                   start_yaw_deg: Optional[float] = None) -> np.ndarray:
    """
    Smooth a path using B-splines and try to satisfy constraints as much as possible.
    """
    try:
        N = len(path_xyz)
        if N < 2:
            return path_xyz

        from scipy.interpolate import splprep, splev
        pts = np.asarray(path_xyz).T

        def _splprep_safe(arr, s_val, k_val):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return splprep(arr, s=s_val, k=k_val)

        k = max(1, min(degree, N - 1))
        s_factor = max(0.1, N * 0.1)

        sm = None
        for _ in range(6):
            tck, u = _splprep_safe(pts, s_factor, k)
            u_new = np.linspace(0, 1, num_pts)
            out = splev(u_new, tck)
            sm = np.vstack(out).T
            sm = _align_start_heading(sm, start_yaw_deg)
            if not _violates_constraints(sm, r_min, speed, max_pitch_deg, max_roll_deg, max_yaw_deg):
                return sm
            s_factor *= 2.0

        k = max(1, k - 1)
        tck, u = _splprep_safe(pts, s_factor, k)
        u_new = np.linspace(0, 1, num_pts)
        out = splev(u_new, tck)
        sm = np.vstack(out).T
        sm = _align_start_heading(sm, start_yaw_deg)
        return sm

    except Exception as e:
        # Fallback when SciPy is unavailable or spline fitting fails
        print(f"B-spline error; falling back to linear interpolation: {e}")
        N = len(path_xyz)
        if N < 2:
            return path_xyz
        seg_lens = np.linalg.norm(path_xyz[1:] - path_xyz[:-1], axis=1)
        total = seg_lens.sum()
        dist_samples = np.linspace(0, total, num_pts)
        cum = np.concatenate([[0], np.cumsum(seg_lens)])
        xs = []
        for d in dist_samples:
            i = (cum <= d).sum() - 1
            i = max(0, min(i, N - 2))
            denom = (cum[i + 1] - cum[i])
            t = 0.0 if denom <= 1e-12 else (d - cum[i]) / denom
            p = path_xyz[i] * (1 - t) + path_xyz[i + 1] * t
            xs.append(p)
        sm = np.array(xs)
        sm = _align_start_heading(sm, start_yaw_deg)
        return sm
