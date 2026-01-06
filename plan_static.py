#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import time
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
try:
    from PIL import Image
except Exception:
    Image = None
from path_planner.graphs.prm import build_prm, sample_free, sample_free_obstacle_biased
from path_planner.global_paths.dstar_lite import dstar_lite_search
from path_planner.global_paths.theta_star import theta_star_search
from path_planner.curves.b_spline import bspline_smooth
from path_planner.utils import validate_path, path_length, derive_kinematic_limits
from path_planner.io.missionplanner import path_to_geo_points, write_qgc_wpl
from path_planner.no_fly_zones import fetch_mission_planner_hazards
from path_planner.no_fly_zones.geometry import (
    is_polygon_obstacle,
    polygon_vertices,
    polygon_z_range,
    obstacle_bounds,
)
from path_planner.graphs.prm import segment_in_obstacle


def _resample_by_axis_spacing(path_xyz: np.ndarray, axis_spacing):
    try:
        sx, sy, sz = float(axis_spacing[0]), float(axis_spacing[1]), float(axis_spacing[2])
        sx = max(sx, 1e-6); sy = max(sy, 1e-6); sz = max(sz, 1e-6)
    except Exception:
        return path_xyz
    if path_xyz is None or len(path_xyz) < 2:
        return path_xyz
    out = [path_xyz[0]]
    last = path_xyz[0]
    for i in range(1, len(path_xyz)):
        p = path_xyz[i]
        dx = abs(p[0] - last[0]); dy = abs(p[1] - last[1]); dz = abs(p[2] - last[2])
        if (dx >= sx) or (dy >= sy) or (dz >= sz):
            out.append(p)
            last = p
    if (out[-1] != path_xyz[-1]).any():
        out.append(path_xyz[-1])
    return np.asarray(out, dtype=float)

def _as_np3(v):
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.size < 3: raise ValueError("expected 3D vector")
    return a[:3]

def _bounds_from_scene(start, goal, obstacles, margin=500.0):
    xs, ys, zs = [start[0], goal[0]], [start[1], goal[1]], [start[2], goal[2]]
    for obs in obstacles or []:
        try:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(obs)
        except Exception:
            continue
        xs += [xmin, xmax]; ys += [ymin, ymax]; zs += [zmin, zmax]
    xmin, xmax = min(xs)-margin, max(xs)+margin
    ymin, ymax = min(ys)-margin, max(ys)+margin
    zmin, zmax = max(0.0, min(zs)-0.1*margin), max(zs)+0.1*margin
    return [[float(xmin), float(xmax)], [float(ymin), float(ymax)], [float(zmin), float(zmax)]]

def _bounds_from_config(cfg, start, goal, obstacles):
    mb = cfg.get("map_bounds")
    # Expecting [[xmin,xmax],[ymin,ymax],[zmin,zmax]]
    if isinstance(mb, (list, tuple)) and len(mb) == 3:
        try:
            bx = [float(mb[0][0]), float(mb[0][1])]
            by = [float(mb[1][0]), float(mb[1][1])]
            bz = [float(mb[2][0]), float(mb[2][1])]
            # Normalize bounds if swapped
            if bx[0] > bx[1]: bx[0], bx[1] = bx[1], bx[0]
            if by[0] > by[1]: by[0], by[1] = by[1], by[0]
            if bz[0] > bz[1]: bz[0], bz[1] = bz[1], bz[0]
            # Clamp Z min to 0
            bz[0] = max(0.0, bz[0])
            return [bx, by, bz]
        except Exception:
            pass
    # Fallback to inferred bounds
    return _bounds_from_scene(start, goal, obstacles, margin=float(cfg.get("map_margin", 500.0)))


def _mix_with_white(color: str, mix: float = 0.45):
    """Blend color towards white to highlight auxiliary lines."""
    try:
        rgb = np.array(mcolors.to_rgb(color), dtype=float)
    except ValueError:
        rgb = np.array([0.5, 0.5, 0.5], dtype=float)
    mix = np.clip(float(mix), 0.0, 1.0)
    blended = rgb * (1.0 - mix) + np.array([1.0, 1.0, 1.0]) * mix
    return tuple(np.clip(blended, 0.0, 1.0))


def _compute_corridor_paths(path_xyz: np.ndarray, half_width: float):
    """Return left/right offset curves representing the safety corridor."""
    if half_width <= 0.0 or path_xyz is None:
        return None
    arr = np.asarray(path_xyz, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return None
    if arr.shape[1] == 2:
        arr = np.column_stack([arr[:, 0], arr[:, 1], np.zeros(len(arr))])
    tangents = np.zeros((len(arr), 2), dtype=float)
    tangents[1:-1] = arr[2:, 0:2] - arr[:-2, 0:2]
    tangents[0] = arr[1, 0:2] - arr[0, 0:2]
    tangents[-1] = arr[-1, 0:2] - arr[-2, 0:2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    tangents /= norms
    perp = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    perp_norm = np.linalg.norm(perp, axis=1, keepdims=True)
    perp_norm[perp_norm < 1e-9] = 1.0
    perp /= perp_norm
    offsets = perp * float(half_width)
    left_xy = arr[:, 0:2] + offsets
    right_xy = arr[:, 0:2] - offsets
    left = arr.copy()
    right = arr.copy()
    left[:, 0:2] = left_xy
    right[:, 0:2] = right_xy
    return left, right


def _path_frames(path_xyz: np.ndarray):
    """Return forward and lateral unit vectors for each waypoint (XY-based)."""
    arr = np.asarray(path_xyz, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return None, None
    xy = arr[:, 0:2]
    tangents = np.zeros_like(xy)
    tangents[1:-1] = xy[2:] - xy[:-2]
    tangents[0] = xy[1] - xy[0]
    tangents[-1] = xy[-1] - xy[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    forward_xy = tangents / norms
    lateral_xy = np.stack([-forward_xy[:, 1], forward_xy[:, 0]], axis=1)
    forward = np.column_stack([forward_xy, np.zeros(len(forward_xy))])
    lateral = np.column_stack([lateral_xy, np.zeros(len(lateral_xy))])
    return forward, lateral


def _build_formation_paths(reference_path: np.ndarray, formation_cfg: dict, obstacles):
    """Compute leader/follower tracks around the virtual (reference) path."""
    ref = np.asarray(reference_path, dtype=float)
    if ref.ndim != 2 or ref.shape[0] < 2:
        return {}
    cfg = dict(formation_cfg or {})
    formation_change_enabled = bool(cfg.get("formation_change_enabled", True))
    forward, lateral = _path_frames(ref)
    if forward is None or lateral is None:
        return {}

    def _offset_body(trail_m: float, lateral_vals, vertical_m: float = 0.0):
        out = []
        for idx, pt in enumerate(ref):
            fwd = forward[idx]
            lat = lateral[idx]
            lat_val = float(lateral_vals[idx] if hasattr(lateral_vals, "__len__") else lateral_vals)
            delta = (-abs(trail_m)) * fwd + lat_val * lat
            delta[2] += float(vertical_m)
            out.append(pt + delta)
        return np.asarray(out, dtype=float)

    leader_back = float(cfg.get("leader_back_m", cfg.get("virtual_leader_back_m", 100.0)))
    follower_trail = float(cfg.get("follower_trail_m", cfg.get("follower_back_m", 600.0)))
    follower_lat = float(cfg.get("follower_lateral_m", 400.0))
    follower_vert = float(cfg.get("follower_vertical_m", 300.0))
    follower_mode = str(cfg.get("follower_mode", cfg.get("offset_mode", "body"))).lower()
    rejoin_clearance_m = float(cfg.get("formation_rejoin_clearance_m", 100.0))
    leader_path = _offset_body(leader_back, np.zeros(len(ref)), float(cfg.get("leader_vertical_m", 0.0)))

    def _validate(path):
        val = validate_path(path, obstacles)
        if not val.get("ok"):
            return True
        return val.get("collides", False)

    def _build_follower(lat_profile):
        return _offset_body(follower_trail, lat_profile, follower_vert)

    def _first_collision_idx(path):
        arr = np.asarray(path, dtype=float)
        for i in range(len(arr) - 1):
            if segment_in_obstacle(arr[i], arr[i + 1], obstacles):
                return i
        return None

    meta_mode = "body-heading"
    if follower_mode == "enu":
        base_off = np.asarray(cfg.get("follower_offset_enu", [400.0, 600.0, 300.0]), dtype=float).reshape(-1)
        if base_off.size < 3:
            base_off = np.pad(base_off, (0, 3 - base_off.size), mode="constant")
        follower_path = ref + np.array([base_off[0], base_off[1], base_off[2]])
        meta_mode = "enu-fixed"
        lat_profile_used = np.zeros(len(ref))
    elif follower_mode == "reformation":
        meta_mode = "reformation"
        lat_base = np.ones(len(ref)) * follower_lat
        follower_path = _build_follower(lat_base)
        lat_profile_used = lat_base.copy()

        def _blend_segment(profile, start_idx: int, end_idx: int, start_val: float, end_val: float):
            end_idx = max(start_idx, end_idx)
            span = end_idx - start_idx + 1
            blend = 0.5 * (1 - np.cos(np.linspace(0, np.pi, span)))
            for k in range(span):
                mix = blend[k]
                profile[start_idx + k] = start_val * (1 - mix) + end_val * mix

        def _idx_before_by(cum_s: np.ndarray, idx: int, dist: float) -> int:
            target = max(cum_s[idx] - dist, 0.0)
            return max(0, int(np.searchsorted(cum_s, target, side="left")))

        def _idx_after_by(cum_s: np.ndarray, idx: int, dist: float) -> int:
            target = cum_s[idx] + dist
            return min(len(cum_s) - 1, int(np.searchsorted(cum_s, target, side="left")))

        if _validate(follower_path):
            idx = _first_collision_idx(follower_path)
            if idx is not None:
                cum_s = _cum_lengths(ref)
                lookahead_m = float(cfg.get("formation_switch_lookahead_m", 200.0))
                blend_m = max(lookahead_m, float(cfg.get("formation_switch_blend_m", 220.0)))

                start_idx = _idx_before_by(cum_s, idx, lookahead_m)
                blend_in_end = _idx_after_by(cum_s, start_idx, blend_m)
                last_col = idx
                for j in range(idx, len(ref) - 1):
                    if segment_in_obstacle(follower_path[j], follower_path[j + 1], obstacles):
                        last_col = j
                rejoin_start = max(blend_in_end, _idx_after_by(cum_s, last_col, rejoin_clearance_m))
                blend_out_end = _idx_after_by(cum_s, rejoin_start, blend_m)

                base_lat_before = lat_profile_used[start_idx - 1] if start_idx > 0 else follower_lat
                _blend_segment(lat_profile_used, start_idx, blend_in_end, base_lat_before, 0.0)
                if blend_in_end + 1 < len(lat_profile_used):
                    lat_profile_used[blend_in_end + 1 : rejoin_start] = 0.0
                _blend_segment(lat_profile_used, rejoin_start, blend_out_end, 0.0, follower_lat)
                if blend_out_end + 1 < len(lat_profile_used):
                    lat_profile_used[blend_out_end + 1 :] = follower_lat
                follower_path = _build_follower(lat_profile_used)

        if _validate(follower_path):
            # Fallback to mirrored reformation if still colliding
            lat_profile_used *= -1.0
            follower_path = _build_follower(lat_profile_used)
    else:
        lat_base = np.ones(len(ref)) * follower_lat
        follower_path = _build_follower(lat_base)
        lat_profile_used = lat_base
        if _validate(follower_path):
            # try mirrored side
            lat_profile_used = -lat_base
            follower_path = _build_follower(lat_profile_used)
        if _validate(follower_path) and formation_change_enabled:
            # dynamic side swap when collision detected
            lat_profile_used = np.ones(len(ref)) * follower_lat
            follower_path = _build_follower(lat_profile_used)
            idx = _first_collision_idx(follower_path)
            swapped = False
            if idx is not None:
                if idx <= 1:
                    # Early collision: flip side fully to avoid start wiggle
                    lat_profile_used = np.ones(len(ref)) * (-abs(follower_lat))
                    follower_path = _build_follower(lat_profile_used)
                else:
                    cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ref[:, :3], axis=0), axis=1))])
                    lookahead_m = float(cfg.get("formation_switch_lookahead_m", 200.0))
                    blend_m = max(lookahead_m, float(cfg.get("formation_switch_blend_m", 220.0)))
                    start_idx = max(0, idx)
                    for j in range(idx, -1, -1):
                        if cum_s[idx] - cum_s[j] >= lookahead_m:
                            start_idx = j
                            break
                    end_idx = min(len(ref) - 1, idx + 1)
                    while end_idx < len(ref) - 1 and cum_s[end_idx] - cum_s[start_idx] < blend_m:
                        end_idx += 1
                    n_span = max(3, end_idx - start_idx + 1)
                    blend = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_span)))
                    lat_before = lat_profile_used[start_idx - 1] if start_idx > 0 else follower_lat
                    lat_after = -abs(follower_lat)
                    for k in range(n_span):
                        mix = blend[k]
                        lat_profile_used[start_idx + k] = lat_before * (1 - mix) + lat_after * mix
                    lat_profile_used[end_idx + 1 :] = lat_after
                    follower_path = _build_follower(lat_profile_used)
                    swapped = True
            if _validate(follower_path) and swapped:
                # second attempt: swap again later if still colliding
                idx2 = _first_collision_idx(follower_path)
                if idx2 is not None:
                    lat_profile_used[idx2:] *= -1.0
                    follower_path = _build_follower(lat_profile_used)
            if _validate(follower_path):
                # fallback to mirrored constant
                lat_profile_used = np.ones(len(ref)) * (-abs(follower_lat))
                follower_path = _build_follower(lat_profile_used)
        elif _validate(follower_path) and not formation_change_enabled:
            # No formation change allowed: try to widen lateral magnitude smoothly around collision
            lat_profile_used = np.ones(len(ref)) * follower_lat
            idx = _first_collision_idx(follower_path)
            if idx is not None:
                cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ref[:, :3], axis=0), axis=1))])
                lookahead_m = float(cfg.get("formation_switch_lookahead_m", 200.0))
                widen = float(cfg.get("inner_widen_m", abs(follower_lat)))
                start_idx = max(0, idx)
                for j in range(idx, -1, -1):
                    if cum_s[idx] - cum_s[j] >= lookahead_m:
                        start_idx = j
                        break
                end_idx = min(len(ref) - 1, idx + 1)
                n_span = max(3, end_idx - start_idx + 1)
                blend = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_span)))
                base_lat = lat_profile_used[start_idx - 1] if start_idx > 0 else follower_lat
                target_lat = base_lat + np.sign(base_lat) * widen
                for k in range(n_span):
                    mix = blend[k]
                    lat_profile_used[start_idx + k] = base_lat * (1 - mix) + target_lat * mix
                lat_profile_used[end_idx + 1 :] = target_lat
                follower_path = _build_follower(lat_profile_used)
            if _validate(follower_path):
                # As a last resort, mirror side without swap back
                lat_profile_used = -np.ones(len(ref)) * abs(follower_lat)
                follower_path = _build_follower(lat_profile_used)

    warnings = []
    for name, path in (("leader", leader_path), ("follower", follower_path)):
        val = validate_path(path, obstacles)
        if not val.get("ok"):
            warnings.append(f"{name}: gecersiz yol")
        elif val.get("collides"):
            warnings.append(f"{name}: engellerle catismasi var (offset buyuk olabilir)")

    return {
        "leader": leader_path,
        "follower": follower_path,
        "mode": meta_mode,
        "params": {
            "leader_back_m": leader_back,
            "leader_vertical_m": float(cfg.get("leader_vertical_m", 0.0)),
            "follower_trail_m": follower_trail,
            "follower_lateral_m": follower_lat,
            "follower_vertical_m": follower_vert,
            "follower_mode": meta_mode,
            "formation_change_enabled": formation_change_enabled,
            "formation_rejoin_clearance_m": rejoin_clearance_m,
        },
        "warnings": warnings,
        "lateral_profile": lat_profile_used.tolist() if hasattr(lat_profile_used, "tolist") else float(lat_profile_used),
    }


def _cum_lengths(path: np.ndarray) -> np.ndarray:
    segs = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(segs)])


def _interp_path_by_s(path: np.ndarray, s_query: float, cum: Optional[np.ndarray] = None) -> np.ndarray:
    arr = np.asarray(path, dtype=float)
    if cum is None:
        cum = _cum_lengths(arr)
    s_clamped = min(max(0.0, s_query), float(cum[-1]))
    idx = np.searchsorted(cum, s_clamped, side="right") - 1
    idx = max(0, min(idx, len(arr) - 2))
    s0, s1 = cum[idx], cum[idx + 1]
    if s1 - s0 < 1e-9:
        return arr[idx]
    ratio = (s_clamped - s0) / (s1 - s0)
    return arr[idx] + ratio * (arr[idx + 1] - arr[idx])


def _curvature_signed_xy(path: np.ndarray) -> np.ndarray:
    xy = np.asarray(path[:, :2], dtype=float)
    n = len(xy)
    if n < 3:
        return np.zeros(n, dtype=float)
    kappa = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        p_prev, p, p_next = xy[i - 1], xy[i], xy[i + 1]
        dx1, dy1 = p[0] - p_prev[0], p[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p[0], p_next[1] - p[1]
        cross = dx1 * dy2 - dy1 * dx2
        dot = dx1 * dx2 + dy1 * dy2
        denom = (math.hypot(dx1, dy1) * math.hypot(dx2, dy2))
        if denom < 1e-9:
            kappa[i] = 0.0
            continue
        angle = math.atan2(cross, dot)
        chord = math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1])
        if chord < 1e-6:
            kappa[i] = 0.0
        else:
            kappa[i] = 2.0 * math.sin(angle) / max(chord, 1e-9)
    kappa[0] = kappa[1]
    kappa[-1] = kappa[-2]
    return kappa


def _draw_obstacles_topdown(ax, obstacles):
    for obs in obstacles or []:
        if isinstance(obs, dict) and obs.get("type") == "polygon":
            verts = np.asarray(obs.get("vertices", []), dtype=float)
            if verts.ndim == 2 and verts.shape[0] >= 3:
                poly = plt.Polygon(verts[:, :2], closed=True, fill=False, edgecolor="#b0bec5", linewidth=1.0, linestyle="--")
                ax.add_patch(poly)
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, _, xmax, ymax, _ = obstacle_bounds(arr[:6])
            rect = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor="#b0bec5", linewidth=1.0, linestyle="--")
            ax.add_patch(rect)
        elif arr.size >= 5:
            ox, oy, _, radius, _ = arr[:5]
            circ = plt.Circle((ox, oy), radius, fill=False, edgecolor="#b0bec5", linewidth=1.0)
            ax.add_patch(circ)


def _obstacle_bounds_safe(obs):
    try:
        b = obstacle_bounds(obs)
        if hasattr(b, "__len__") and len(b) == 6:
            return tuple(b)
    except Exception:
        return None
    return None


def _inflate_obstacles_for_formation(obstacles, formation_cfg):
    if not formation_cfg:
        return obstacles
    cfg = dict(formation_cfg)
    lat = abs(float(cfg.get("follower_lateral_m", cfg.get("follower_offset_enu", [0, 0, 0])[0] if isinstance(cfg.get("follower_offset_enu"), (list, tuple)) else 0.0)))
    vert = abs(float(cfg.get("follower_vertical_m", cfg.get("follower_offset_enu", [0, 0, 0])[2] if isinstance(cfg.get("follower_offset_enu"), (list, tuple)) else 0.0)))
    margin_xy = max(lat, float(cfg.get("formation_corridor_margin_m", 50.0)))
    margin_z = max(vert, float(cfg.get("formation_corridor_margin_z", 30.0)))
    inflated = []
    for obs in obstacles or []:
        if isinstance(obs, dict) and obs.get("type") == "polygon":
            verts = np.asarray(obs.get("vertices", []), dtype=float)
            if verts.ndim == 2 and verts.shape[0] >= 3:
                centroid = np.mean(verts, axis=0)
                inflated_verts = []
                for v in verts:
                    vec = v - centroid
                    norm = np.linalg.norm(vec)
                    if norm < 1e-6:
                        inflated_verts.append(v)
                    else:
                        inflated_verts.append(v + vec / norm * margin_xy)
                inflated.append(
                    {
                        **obs,
                        "vertices": np.asarray(inflated_verts, dtype=float).tolist(),
                        "z_min": float(obs.get("z_min", 0.0) - margin_z),
                        "z_max": float(obs.get("z_max", margin_z) + margin_z),
                    }
                )
            else:
                inflated.append(obs)
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(arr[:6])
            xmin -= margin_xy; ymin -= margin_xy
            xmax += margin_xy; ymax += margin_xy
            inflated.append([xmin, ymin, zmin - margin_z, xmax, ymax, zmax + margin_z])
        elif arr.size >= 5:
            ox, oy, oz0, radius, height = arr[:5]
            inflated.append([ox, oy, oz0 - margin_z, radius + margin_xy, height + 2 * margin_z])
        else:
            inflated.append(obs)
    return inflated


def _save_formation_gif(base_path: np.ndarray, formation: dict, obstacles, speed_mps: float, out_path: Path, cfg: dict):
    if Image is None:
        print("[gif] Skipped formation GIF (Pillow not installed)")
        return

    def _as_path(arr):
        if arr is None:
            return None
        flat = np.asarray(arr, dtype=float).ravel()
        if flat.size == 0:
            return None
        if flat.size % 3 == 0:
            p = flat.reshape(-1, 3)
        elif flat.size % 2 == 0:
            p = flat.reshape(-1, 2)
            p = np.column_stack([p, np.zeros(len(p))])
        else:
            return None
        return p

    base = _as_path(base_path)
    leader = _as_path(formation.get("leader"))
    follower = _as_path(formation.get("follower"))
    if base is None or leader is None or follower is None:
        return
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 7))

        all_pts = [base, leader, follower]
        xs = np.concatenate([p[:, 0] for p in all_pts if p is not None and p.size])
        ys = np.concatenate([p[:, 1] for p in all_pts if p is not None and p.size])
        if xs.size == 0 or ys.size == 0:
            return
        for obs in obstacles or []:
            bb = _obstacle_bounds_safe(obs)
            if bb:
                xmin, ymin, _, xmax, ymax, _ = bb
                xs = np.concatenate([xs, [xmin, xmax]])
                ys = np.concatenate([ys, [ymin, ymax]])
        margin = float(cfg.get("gif_margin_m", 200.0))
        ax.set_xlim(xs.min() - margin, xs.max() + margin)
        ax.set_ylim(ys.min() - margin, ys.max() + margin)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("Formation (top-down)")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")

        _draw_obstacles_topdown(ax, obstacles)
        ax.plot(base[:, 0], base[:, 1], color="#9e9e9e", linestyle="--", linewidth=1.0, label="Reference")
        ax.plot(leader[:, 0], leader[:, 1], color="#1565c0", linewidth=1.5, label="Leader path")
        ax.plot(follower[:, 0], follower[:, 1], color="#ef6c00", linewidth=1.5, label="Follower path")
        ax.legend(loc="upper right")

        leader_pt = ax.scatter([], [], color="#1565c0", s=30, zorder=5)
        follower_pt = ax.scatter([], [], color="#ef6c00", s=30, zorder=5)
        time_txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, fontsize=8, color="#37474f")

        leader_cum = _cum_lengths(leader)
        follower_cum = _cum_lengths(follower)
        ref_cum = _cum_lengths(base)
        speedup = float(cfg.get("gif_speedup", cfg.get("gif_time_scale", 10.0)))
        travel_speed = max(float(speed_mps or 0.0) * speedup, 1e-3)
        total_s = max(leader_cum[-1], follower_cum[-1], ref_cum[-1])
        total_t = total_s / travel_speed
        dt = max(float(cfg.get("gif_dt_s", 0.4)) / max(speedup, 1e-3), 0.02)
        times = np.arange(0.0, total_t + dt, dt)

        def _pos(path, cum, t):
            return _interp_path_by_s(path, t * travel_speed, cum)

        def init():
            empty = np.empty((0, 2))
            leader_pt.set_offsets(empty)
            follower_pt.set_offsets(empty)
            time_txt.set_text("")
            return leader_pt, follower_pt, time_txt

        def update(frame_t):
            lp = _pos(leader, leader_cum, frame_t)
            fp = _pos(follower, follower_cum, frame_t)
            leader_pt.set_offsets([[lp[0], lp[1]]])
            follower_pt.set_offsets([[fp[0], fp[1]]])
            time_txt.set_text(f"t = {frame_t:5.1f} s")
            return leader_pt, follower_pt, time_txt

        init()
        frames = []
        for t in times:
            update(t)
            fig.canvas.draw()
            buf = np.array(fig.canvas.buffer_rgba())
            frames.append(Image.fromarray(buf, mode="RGBA"))

        if not frames:
            print("[gif] Skipped formation GIF (no frames to render)")
            plt.close(fig)
            return

        duration_ms = max(20, int(dt * 1000))
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            disposal=2,
        )
        plt.close(fig)
        print(f"[gif] Formation animation saved -> {out_path}")
    except Exception as exc:
        print(f"[gif] Skipped formation GIF ({exc})")


def _algo_display_name(name: str) -> str:
    key = (name or "").lower()
    if key.startswith("theta"):
        return "Theta*"
    return "D* Lite"


def _load_obstacles_with_hazards(cfg):
    obstacles = list(cfg.get("obstacles") or [])
    hazard_cfg = cfg.get("hazard_fetch") or (cfg.get("hazards") or {}).get("fetch") or {}
    hazards = []
    if bool(hazard_cfg.get("enabled")):
        mission = cfg.get("mission") or {}
        origin_lat = cfg.get("origin_lat", cfg.get("ardupilot_origin_lat", mission.get("origin_lat")))
        origin_lon = cfg.get("origin_lon", cfg.get("ardupilot_origin_lon", mission.get("origin_lon")))
        origin_alt = cfg.get("origin_alt", cfg.get("ardupilot_origin_alt", mission.get("origin_alt")))
        if origin_lat is None or origin_lon is None or origin_alt is None:
            raise ValueError("origin_lat/lon/alt required to fetch Mission Planner hazards")
        cfg_sources = hazard_cfg.get("sources")
        if not cfg_sources:
            sources = [
                "http://127.0.0.1:56781/hazards.kml",
                "http://127.0.0.1:56781/groundhazards.kml",
            ]
        elif isinstance(cfg_sources, str):
            sources = [cfg_sources]
        else:
            sources = list(cfg_sources)
        hazard_ceiling = hazard_cfg.get("ceiling_m")
        hazard_ceiling_val = float(hazard_ceiling) if hazard_ceiling is not None else None
        hazards = fetch_mission_planner_hazards(
            float(origin_lat),
            float(origin_lon),
            float(origin_alt),
            sources=sources,
            hazard_floor_m=float(hazard_cfg.get("floor_m", 0.0)),
            hazard_ceiling_m=hazard_ceiling_val,
            default_height_m=float(hazard_cfg.get("default_height_m", 2000.0)),
            timeout=float(hazard_cfg.get("timeout_s", 2.0)),
        )
        cache_path = hazard_cfg.get("cache_file")
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(json.dumps(hazards, indent=2), encoding="utf-8")
        if hazards:
            print(f"[hazards] Loaded {len(hazards)} polygons from Mission Planner local server.")
        else:
            print("[hazards] No Mission Planner hazards detected; continuing with static obstacles.")
    return hazards + obstacles


def _resample_path_fixed_spacing(points, spacing_m):
    try:
        spacing = float(spacing_m)
    except Exception:
        return np.asarray(points, dtype=float)
    if spacing <= 0.0:
        return np.asarray(points, dtype=float)
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    coords = arr[:, :3]
    if len(coords) == 1:
        return coords
    seg_lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-6:
        return coords
    targets = list(np.arange(0.0, total, spacing))
    if not targets or targets[-1] < total - 1e-6:
        targets.append(total)
    sampled = []
    seg_idx = 0
    for t in targets:
        if t <= 0.0:
            sampled.append(coords[0])
            continue
        while seg_idx < len(seg_lengths) and cumulative[seg_idx + 1] < t - 1e-9:
            seg_idx += 1
        if seg_idx >= len(seg_lengths):
            sampled.append(coords[-1])
            continue
        seg_start = coords[seg_idx]
        seg_end = coords[seg_idx + 1]
        seg_len = max(seg_lengths[seg_idx], 1e-9)
        ratio = (t - cumulative[seg_idx]) / seg_len
        ratio = min(max(ratio, 0.0), 1.0)
        sampled.append(seg_start + ratio * (seg_end - seg_start))
    if (sampled[-1] != coords[-1]).any():
        sampled.append(coords[-1])
    return np.asarray(sampled, dtype=float)


def _write_yaml_waypoints(points, algo_key, spacing, out_path: Path):
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return
    disp_name = _algo_display_name(algo_key)
    lines = [
        f"algorithm: {disp_name}",
        f"spacing_m: {float(spacing):.3f}",
        "waypoints:",
    ]
    for idx, pt in enumerate(arr):
        x, y, z = (float(pt[0]), float(pt[1]), float(pt[2] if arr.shape[1] >= 3 else 0.0))
        lines.append(f"  - index: {idx}")
        lines.append(f"    x: {x:.3f}")
        lines.append(f"    y: {y:.3f}")
        lines.append(f"    z: {z:.3f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def _plot_comparison(
    bounds,
    obstacles,
    samples,
    start,
    goal,
    results,
    graph_nodes,
    graph_edges,
    out_path: Path,
    corridor_half_width: float,
    view: str = "perspective",
    info: Optional[dict] = None,
):
    if not results:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(11, 8))
    fig.patch.set_facecolor("#f2f6fb")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f8fbff")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.95, 0.97, 0.99, 0.2))
        axis.pane.set_edgecolor("#cccccc")

    if samples:
        pts = np.asarray(samples, float)
        if pts.ndim == 2 and pts.shape[1] >= 2:
            if pts.shape[1] < 3:
                pts = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts))])
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                s=18,
                c="#9b9b9b",
                alpha=0.32,
                linewidths=0,
                depthshade=False,
                label="PRM dugumleri",
            )

    def _draw_verticals(xs, ys, zmin, zmax, color, lw=1.0):
        for x, y in zip(xs, ys):
            ax.plot([x, x], [y, y], [zmin, zmax], color=color, alpha=0.35, linewidth=lw)

    for obs in obstacles or []:
        if is_polygon_obstacle(obs):
            try:
                verts = polygon_vertices(obs)
                zmin, zmax = polygon_z_range(obs)
            except ValueError:
                continue
            if len(verts) < 3:
                continue
            xs = np.append(verts[:, 0], verts[0, 0])
            ys = np.append(verts[:, 1], verts[0, 1])
            ax.plot(xs, ys, np.full_like(xs, zmin), color="#b95555", alpha=0.65, linewidth=1.6, label=None)
            ax.plot(xs, ys, np.full_like(xs, zmax), color="#b95555", alpha=0.4, linewidth=1.6)
            _draw_verticals(xs[:-1], ys[:-1], zmin, zmax, "#b95555", lw=1.6)
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(arr[:6])
            xs = [xmin, xmax, xmax, xmin, xmin]
            ys = [ymin, ymin, ymax, ymax, ymin]
            ax.plot(xs, ys, [zmin] * 5, color="#c08b2c", alpha=0.6, linewidth=1.5)
            ax.plot(xs, ys, [zmax] * 5, color="#c08b2c", alpha=0.35, linewidth=1.5)
            _draw_verticals(xs[:-1], ys[:-1], zmin, zmax, "#c08b2c", lw=1.5)
        elif arr.size >= 5:
            ox, oy, oz0, radius, height = arr[:5]
            ts = np.linspace(0, 2 * np.pi, 80)
            cx = ox + radius * np.cos(ts)
            cy = oy + radius * np.sin(ts)
            ax.plot(cx, cy, np.full_like(cx, oz0), color="#5ca0d8", alpha=0.7, linewidth=1.5)
            ax.plot(cx, cy, np.full_like(cx, oz0 + height), color="#5ca0d8", alpha=0.4, linewidth=1.5)
            for ang in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
                ex = ox + radius * np.cos(ang)
                ey = oy + radius * np.sin(ang)
                ax.plot([ex, ex], [ey, ey], [oz0, oz0 + height], color="#5ca0d8", alpha=0.6, linewidth=1.5)

    start = np.asarray(start, float).reshape(-1)
    goal = np.asarray(goal, float).reshape(-1)
    half_span = max(0.0, float(corridor_half_width or 0.0))

    color_raw = {"dstarlite": "#c62828", "theta": "#1565c0"}
    color_bs = {"dstarlite": "#2ca02c", "theta": "#00897b"}
    bs_styles = {"dstarlite": "-", "theta": (0, (5, 2))}

    for res in results:
        algo_key = res.get("algo", "")
        display_name = _algo_display_name(algo_key)
        raw = res.get("raw_path")
        smooth = res.get("smooth")
        corridor_label_used = False
        if raw is not None and len(raw) > 1:
            rp = np.asarray(raw, float)
            ax.plot(
                rp[:, 0],
                rp[:, 1],
                rp[:, 2] if rp.shape[1] >= 3 else np.zeros(len(rp)),
                color=color_raw.get(algo_key, "#555555"),
                linewidth=2.2,
                alpha=0.95,
                label=f"{display_name} Ham Yol",
            )
        if smooth is not None and len(smooth) > 1:
            sp = np.asarray(smooth, float)
            bs_color = color_bs.get(algo_key, "#2ca02c")
            ax.plot(
                sp[:, 0],
                sp[:, 1],
                sp[:, 2] if sp.shape[1] >= 3 else np.zeros(len(sp)),
                color=bs_color,
                linewidth=1.8,
                linestyle=bs_styles.get(algo_key, "-"),
                alpha=0.95,
                label=f"{display_name} B-Spline",
            )
            if half_span > 0:
                corridor_paths = _compute_corridor_paths(sp, half_span)
                if corridor_paths:
                    left_path, right_path = corridor_paths
                    corridor_color = _mix_with_white(bs_color, mix=0.35)
                    corridor_lines = [
                        ("center", sp),
                        ("left", left_path),
                        ("right", right_path),
                    ]
                    for idx, (_, side) in enumerate(corridor_lines):
                        if side.shape[1] < 3:
                            side = np.column_stack([side[:, 0], side[:, 1], np.zeros(len(side))])
                        label = f"{display_name} Guven Koridoru" if idx == 0 and not corridor_label_used else ""
                        ax.plot(
                            side[:, 0],
                            side[:, 1],
                            side[:, 2],
                            color=corridor_color,
                            linewidth=1.3,
                            linestyle="-" if idx == 0 else (0, (4, 2)),
                            alpha=0.9,
                            label=label,
                        )
                        if idx == 0:
                            corridor_label_used = True
        formation = res.get("formation") or {}
        leader = formation.get("leader")
        follower = formation.get("follower")
        if leader is not None and len(leader) > 1:
            lp = np.asarray(leader, float)
            ax.plot(
                lp[:, 0],
                lp[:, 1],
                lp[:, 2] if lp.shape[1] >= 3 else np.zeros(len(lp)),
                color=_mix_with_white(color_raw.get(algo_key, "#555555"), mix=0.15),
                linewidth=1.4,
                linestyle=(0, (3, 1)),
                alpha=0.9,
                label=f"{display_name} Lider (sanal arka ofset)",
            )
        if follower is not None and len(follower) > 1:
            fp = np.asarray(follower, float)
            ax.plot(
                fp[:, 0],
                fp[:, 1],
                fp[:, 2] if fp.shape[1] >= 3 else np.zeros(len(fp)),
                color=_mix_with_white(color_bs.get(algo_key, "#2ca02c"), mix=0.2),
                linewidth=1.4,
                linestyle=(0, (2, 2)),
                alpha=0.9,
                label=f"{display_name} Takipci",
            )

    ax.scatter(
        [start[0]],
        [start[1]],
        [start[2]],
        s=90,
        c="#2e7d32",
        marker="o",
        edgecolors="white",
        linewidths=1.0,
        depthshade=False,
        label="Ba\u015flang\u0131\u00e7",
    )
    ax.scatter(
        [goal[0]],
        [goal[1]],
        [goal[2]],
        s=110,
        c="#8e24aa",
        marker="s",
        edgecolors="white",
        linewidths=1.0,
        depthshade=False,
        label="Hedef",
    )

    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])
    ax.set_xlabel("Do\u011fu (m)")
    ax.set_ylabel("Kuzey (m)")
    ax.set_zlabel("\u0130rtifa (m)")
    if view == "top":
        ax.view_init(elev=90, azim=-90)
    else:
        ax.view_init(elev=27, azim=-60)
    ax.grid(color="#d0d0d0", linestyle="--", linewidth=0.6, alpha=0.6)

    fig.suptitle(
        "Lider-Takip\u00e7i Yol Planlama ve Guven Koridoru",
        fontsize=18,
        fontweight="bold",
        color="#1b2a45",
        y=0.96,
    )
    title = f"{graph_nodes} dugumlu PRM grafi - Toplam kenar: {graph_edges}"
    if view == "top":
        title += " (\u00dcsten G\u00f6r\u00fcn\u00fcm)"
    ax.set_title(title, fontsize=13, color="#37474f", pad=12)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        legend = ax.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.98),
            frameon=True,
            framealpha=0.95,
            fontsize=9,
        )
        frame = legend.get_frame()
        frame.set_facecolor("#f3f5ff")
        frame.set_edgecolor("#7c8fff")
        frame.set_linewidth(1.4)
        frame.set_alpha(0.95)
        if hasattr(frame, "set_boxstyle"):
            frame.set_boxstyle("round,pad=0.5,rounding_size=0.9")
        if hasattr(legend, "set_shadow"):
            legend.set_shadow(True)

    col1, col2, col3, col4, col5 = 12, 9, 13, 13, 9
    header = f"{'Algoritma':<{col1}} | {'Sure (s)':>{col2}} | {'Kesfedilen':>{col3}} | {'Yol Dugumu':>{col4}} | {'Yol (m)':>{col5}}"
    table_lines = [header]
    for res in results:
        name = _algo_display_name(res.get("algo"))
        comp = float(res.get("comp_time", 0.0))
        expanded = int(res.get("expanded_nodes", 0))
        selected = int(res.get("selected_nodes", 0))
        path_len = float(res.get("smooth_path_len") or res.get("raw_path_len") or 0.0)
        row = f"{name:<{col1}} | {comp:>{col2}.3f} | {expanded:>{col3}} | {selected:>{col4}} | {path_len:>{col5}.1f}"
        table_lines.append(row)
    table_text = "\n".join(table_lines)
    fig.text(
        0.015,
        0.015,
        table_text,
        fontsize=9,
        family="monospace",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#bbbbbb"),
    )

    if info:
        kin = info.get("kinematic") or {}
        form = info.get("formation") or {}
        lines = ["Formasyon ve K\u0131s\u0131tlar:"]
        lines.append(f"  V_stall (min): {kin.get('v_stall', 'NA'):.1f} m/s" if kin else "  V_stall (min): NA")
        lines.append(f"  V_stall(phi_max): {kin.get('v_stall_turn', 'NA'):.1f} m/s" if kin else "  V_stall(phi_max): NA")
        lines.append(f"  R_min (phi_max): {kin.get('r_min_eff', 'NA'):.1f} m" if kin else "  R_min: NA")
        lines.append(f"  Max donus orani: {kin.get('turn_rate_max', 'NA'):.3f} rad/s" if kin else "  Max donus: NA")
        if form:
            lines.append(
                f"  Lider ofset: -{form.get('leader_back_m', 0.0)} m (Do\u011fu-bati/kuzey-g\u00fcney arka)"
            )
            lines.append(
                f"  Follower ofset: trail {form.get('follower_trail_m', 0.0)} m, lat {form.get('follower_lateral_m', 0.0)} m, dz {form.get('follower_vertical_m', 0.0)} m"
            )
            lines.append(
                f"  Formasyon koridoru: XY +/{form.get('formation_corridor_margin_m', 0.0)} m, Z +/{form.get('formation_corridor_margin_z', 0.0)} m"
            )
        fig.text(
            0.70,
            0.015,
            "\n".join(lines),
            fontsize=9,
            family="monospace",
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#bbbbbb"),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def _run_single(algo: str, graph, samples, start, goal, obstacles, kinematic, out_dir: Path, bounds, start_yaw_deg, waypoint_axis_spacing=None, formation_cfg=None):
    algo = algo.strip().lower()
    r_min = kinematic["r_min"]; speed = kinematic["speed"]
    max_pitch_deg = kinematic["max_pitch_deg"]; max_roll_deg = kinematic["max_roll_deg"]; max_yaw_deg = kinematic["max_yaw_deg"]
    t0 = time.perf_counter()
    path = None; stats = {}

    def _finalize(path_points, stats_dict, *, relaxed=False, comp_override=None):
        stats_local = stats_dict or {}
        path_arr = np.asarray(path_points, float)
        smooth_path = bspline_smooth(
            path_arr,
            degree=3,
            num_pts=400,
            r_min=r_min,
            speed=speed,
            max_pitch_deg=max_pitch_deg,
            max_roll_deg=max_roll_deg,
            max_yaw_deg=max_yaw_deg,
            start_yaw_deg=start_yaw_deg,
        )
        final_path = smooth_path
        if waypoint_axis_spacing is not None and smooth_path is not None:
            final_path = _resample_by_axis_spacing(np.asarray(smooth_path, float), waypoint_axis_spacing)

        final_np = np.asarray(final_path, float)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{algo_label}_path.npy", final_np)
        (out_dir / f"{algo_label}_path.json").write_text(
            json.dumps({"algorithm": algo_label, "points_enu": final_np.tolist()}, indent=2),
            encoding="utf-8",
        )
        formation = None
        if formation_cfg:
            formation = _build_formation_paths(final_np, formation_cfg, obstacles)
        comp_time = float(stats_local.get("time", comp_override if comp_override is not None else time.perf_counter() - t0))
        return {
            "algo": algo_label,
            "comp_time": comp_time,
            "raw_path_len": float(path_length(path_arr)),
            "smooth_path_len": float(path_length(final_np)),
            "selected_nodes": int(len(path_arr)),
            "expanded_nodes": int(stats_local.get("expanded", 0)),
            "raw_path": path_arr,
            "smooth": final_np,
            "relaxed": relaxed,
            "formation": formation,
        }

    if algo.startswith("dstar") or algo == "d*lite" or algo == "dstar_lite":
        algo_label = "dstarlite"
        try:
            path, stats = dstar_lite_search(graph, samples, start, goal, obstacles,
                                            max_pitch_deg=max_pitch_deg, r_min=r_min, speed=speed,
                                            max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                                            start_yaw_deg=start_yaw_deg)
        except Exception as e:
            comp_time = time.perf_counter() - t0
            return {"algo": algo_label, "comp_time": comp_time, "raw_path_len": 0.0, "smooth_path_len": 0.0, "selected_nodes": 0, "failed": str(e)}
    elif algo.startswith("theta"):
        algo_label = "theta"
        try:
            path, stats = theta_star_search(graph, samples, start, goal,
                                            r_min=r_min, speed=speed,
                                            max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                                            obstacles=obstacles, start_yaw_deg=start_yaw_deg,
                                            use_cone=False, cone_deg=90.0, max_los_dist=None)
        except Exception as e:
            comp_time = time.perf_counter() - t0
            return {"algo": algo_label, "comp_time": comp_time, "raw_path_len": 0.0, "smooth_path_len": 0.0, "selected_nodes": 0, "failed": str(e)}
    else:
        raise ValueError("global_algorithm must be 'dstar' or 'theta'")
    t1 = time.perf_counter()
    if not path or len(path) < 2:
        # Fallback for D*Lite: relax kinematic constraints to recover a path, flagged as relaxed
        if algo_label == "dstarlite":
            try:
                t_relax0 = time.perf_counter()
                path2, stats2 = dstar_lite_search(
                    graph, samples, start, goal, obstacles,
                    max_pitch_deg=89.0, r_min=0.0, speed=speed,
                    max_roll_deg=89.0, max_yaw_deg=180.0,
                    start_yaw_deg=start_yaw_deg,
                )
                t_relax1 = time.perf_counter()
                if path2 and len(path2) >= 2:
                    return _finalize(path2, stats2, relaxed=True, comp_override=float(stats2.get("time", t_relax1 - t_relax0)))
            except Exception:
                pass
        elif algo_label == "theta":
            try:
                t_relax0 = time.perf_counter()
                path2, stats2 = theta_star_search(
                    graph,
                    samples,
                    start,
                    goal,
                    r_min=0.0,
                    speed=speed,
                    max_pitch_deg=89.0,
                    max_roll_deg=89.0,
                    max_yaw_deg=180.0,
                    obstacles=obstacles,
                    start_yaw_deg=start_yaw_deg,
                    use_cone=False,
                    cone_deg=120.0,
                    max_los_dist=None,
                )
                t_relax1 = time.perf_counter()
                if path2 and len(path2) >= 2:
                    return _finalize(path2, stats2, relaxed=True, comp_override=float(stats2.get("time", t_relax1 - t_relax0)))
            except Exception:
                pass
        comp_time = float(stats.get("time", t1 - t0))
        return {
            "algo": algo_label,
            "comp_time": comp_time,
            "raw_path_len": 0.0,
            "smooth_path_len": 0.0,
            "selected_nodes": 0,
            "expanded_nodes": int(stats.get("expanded", 0)),
            "raw_path": None,
            "smooth": None,
            "failed": f"{algo_label}: no path",
        }
    comp_time = float(stats.get("time", t1 - t0))

    return _finalize(path, stats, relaxed=False, comp_override=comp_time)


def main():
    ap=argparse.ArgumentParser(description="Static PRM + (D*Lite|Theta*) -> B-spline -> WPL+PNG")
    ap.add_argument("--params",type=str,required=True); ap.add_argument("--algo",type=str,default=None)
    args=ap.parse_args(); cfg=json.loads(Path(args.params).read_text(encoding="utf-8"))
    mission = cfg.get("mission") or {}
    outputs_cfg = cfg.get("outputs") or {}
    global_planner = cfg.get("global_planner") or {}
    prm_cfg = global_planner.get("prm") or {}
    kin_cfg = global_planner.get("kinematic_limits") or {}
    safety_corridor = cfg.get("safety_corridor") or {}

    algo=(args.algo or global_planner.get("algorithm") or cfg.get("global_algorithm") or "dstar").strip().lower()
    num_samples=int(prm_cfg.get("num_samples", cfg.get("num_samples",1500))); k=int(prm_cfg.get("k", cfg.get("k",30)))
    r_min=float(kin_cfg.get("r_min", cfg.get("r_min",55.0))); speed=float(kin_cfg.get("speed", cfg.get("speed",50.0)))
    wing_span_cfg = safety_corridor.get("wing_span_m", safety_corridor.get("kanat_acikligi_m"))
    if wing_span_cfg is None:
        wing_span_cfg = cfg.get("wing_span_m", cfg.get("kanat_acikligi_m"))
    try:
        wing_span_m=float(wing_span_cfg if wing_span_cfg is not None else 12.0)
    except Exception:
        wing_span_m=12.0
    enable_sfc = bool(safety_corridor.get("enable_sfc", cfg.get("enable_sfc", True)))
    corridor_half_width = 0.5 * wing_span_m if enable_sfc else 0.0
    max_pitch_deg=float(kin_cfg.get("max_pitch_deg", cfg.get("max_pitch_deg",12.0)))
    max_roll_deg=float(kin_cfg.get("max_roll_deg", cfg.get("max_roll_deg",30.0)))
    max_yaw_deg=float(kin_cfg.get("max_yaw_deg", cfg.get("max_yaw_deg",30.0)))
    start=_as_np3(mission.get("start", cfg.get("start"))); goal=_as_np3(mission.get("goal", cfg.get("goal"))); start_yaw_deg=mission.get("start_yaw_deg", cfg.get("start_yaw_deg",None))
    cfg_with_alias = dict(cfg)
    cfg_with_alias.setdefault("hazard_fetch", (cfg.get("hazards") or {}).get("fetch"))
    cfg_with_alias.setdefault("mission", mission)
    cfg_with_alias.setdefault("origin_lat", mission.get("origin_lat", cfg.get("origin_lat", cfg.get("ardupilot_origin_lat"))))
    cfg_with_alias.setdefault("origin_lon", mission.get("origin_lon", cfg.get("origin_lon", cfg.get("ardupilot_origin_lon"))))
    cfg_with_alias.setdefault("origin_alt", mission.get("origin_alt", cfg.get("origin_alt", cfg.get("ardupilot_origin_alt"))))
    obstacles_raw=_load_obstacles_with_hazards(cfg_with_alias)
    formation_cfg = cfg.get("formation")
    if isinstance(formation_cfg, dict) and formation_cfg.get("enabled") is False:
        formation_cfg = None
    obstacles=_inflate_obstacles_for_formation(obstacles_raw, formation_cfg)
    sampling_mode=(prm_cfg.get("sampling_mode", cfg.get("sampling_mode", "gaussian")) or "gaussian").strip().lower()
    bias_ratio=float(prm_cfg.get("obstacle_bias_ratio", cfg.get("obstacle_bias_ratio",0.5))); sigma_scale=float(prm_cfg.get("obstacle_sigma_scale", cfg.get("obstacle_sigma_scale",1.0)))
    seed=cfg.get("seed",None); 
    if seed is not None: np.random.seed(int(seed))
    bounds=_bounds_from_config({"map_bounds": mission.get("map_bounds", cfg.get("map_bounds")), "map_margin": cfg.get("map_margin", 500.0)}, start, goal, obstacles)
    export_gif = bool(outputs_cfg.get("formation_gif", outputs_cfg.get("export_gif", cfg.get("export_gif", True))))
    t_graph0 = time.perf_counter()
    if sampling_mode in ("gaussian","biased","obstacle"):
        samples=sample_free_obstacle_biased(bounds,obstacles,num_samples,bias_ratio=bias_ratio,sigma_scale=sigma_scale)
    else:
        samples=sample_free(bounds,obstacles,num_samples)
    t_graph1 = time.perf_counter()
    graph=build_prm(samples,k=int(k),obstacles=obstacles)
    t_graph2 = time.perf_counter()

    graph_nodes = int(len(samples))
    graph_edges = int(sum(len(v) for v in graph.values()))
    sampling_time = t_graph1 - t_graph0
    build_time = t_graph2 - t_graph1
    graph_time = t_graph2 - t_graph0

    out_dir = Path("global_output"); out_dir.mkdir(parents=True, exist_ok=True)
    origin_lat = mission.get("origin_lat", cfg.get("origin_lat", cfg.get("ardupilot_origin_lat")))
    origin_lon = mission.get("origin_lon", cfg.get("origin_lon", cfg.get("ardupilot_origin_lon")))
    origin_alt = mission.get("origin_alt", cfg.get("origin_alt", cfg.get("ardupilot_origin_alt")))
    if origin_lat is None or origin_lon is None or origin_alt is None:
        raise ValueError("origin_lat/lon/alt must be provided for Mission Planner export")
    # Run one or both algorithms
    # Derive aero/kinematics (effective limits)
    kin = derive_kinematic_limits({**cfg, "r_min": r_min, "speed": speed, "max_roll_deg": max_roll_deg})
    r_min_eff = float(kin["r_min_eff"])
    speed_eff = float(kin["speed_eff"])
    algos = [algo] if algo != "both" else ["dstar", "theta"]
    yaml_spacing_m = float(cfg.get("yaml_spacing_m", 200.0))
    waypoint_axis_spacing = global_planner.get("waypoint_axis_spacing", cfg.get("waypoint_axis_spacing"))
    rows = []
    for a in algos:
        res = _run_single(a, graph, samples, start, goal, obstacles,
                          {"r_min": r_min_eff, "speed": speed_eff, "max_pitch_deg": max_pitch_deg, "max_roll_deg": max_roll_deg, "max_yaw_deg": max_yaw_deg},
                          out_dir, bounds, start_yaw_deg, waypoint_axis_spacing=waypoint_axis_spacing, formation_cfg=formation_cfg)
        failed = bool(res.get("failed")) or (res.get("selected_nodes", 0) == 0) or (res.get("smooth") is None)
        rows.append(res)
        if failed:
            print(f"{_algo_display_name(res.get('algo'))} basarisiz: {res.get('failed', 'yol bulunamadi')}")
            continue
        geo_pts = path_to_geo_points(res["smooth"], float(origin_lat), float(origin_lon), float(origin_alt))
        mission_path = out_dir / f"{res['algo']}_qgc.waypoints"
        write_qgc_wpl(geo_pts, mission_path, start_yaw_deg=start_yaw_deg)
        print(f"{_algo_display_name(res['algo'])} waypoint cikti -> {mission_path}")
        if yaml_spacing_m > 0.0:
            resampled = _resample_path_fixed_spacing(res["smooth"], yaml_spacing_m)
            yaml_path = out_dir / f"{res['algo']}_waypoints.yaml"
            _write_yaml_waypoints(resampled, res["algo"], yaml_spacing_m, yaml_path)
            print(f"{_algo_display_name(res['algo'])} YAML cikti -> {yaml_path}")
        formation = res.get("formation") or {}
        if formation:
            leader = formation.get("leader")
            follower = formation.get("follower")
            meta = formation.get("params", {})
            warnings = formation.get("warnings", [])
            if leader is not None:
                np.save(out_dir / f"{res['algo']}_leader.npy", np.asarray(leader, dtype=float))
                leader_geo = path_to_geo_points(leader, float(origin_lat), float(origin_lon), float(origin_alt))
                leader_wpl = out_dir / f"{res['algo']}_leader_qgc.waypoints"
                write_qgc_wpl(leader_geo, leader_wpl, start_yaw_deg=start_yaw_deg)
                print(f"{_algo_display_name(res['algo'])} lider waypoint cikti -> {leader_wpl}")
            if follower is not None:
                np.save(out_dir / f"{res['algo']}_follower.npy", np.asarray(follower, dtype=float))
                follower_geo = path_to_geo_points(follower, float(origin_lat), float(origin_lon), float(origin_alt))
                follower_wpl = out_dir / f"{res['algo']}_follower_qgc.waypoints"
                write_qgc_wpl(follower_geo, follower_wpl, start_yaw_deg=start_yaw_deg)
                print(f"{_algo_display_name(res['algo'])} takipci waypoint cikti -> {follower_wpl}")
            formation_path = out_dir / f"{res['algo']}_formation.json"
            formation_path.write_text(
                json.dumps(
                    {
                        "algorithm": res.get("algo"),
                        "mode": formation.get("mode"),
                        "params": meta,
                        "warnings": warnings,
                        "leader": np.asarray(leader, dtype=float).tolist() if leader is not None else None,
                        "follower": np.asarray(follower, dtype=float).tolist() if follower is not None else None,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if warnings:
                for w in warnings:
                    print(f"[uyari][{res.get('algo')}] {w}")
            if export_gif:
                gif_path = out_dir / f"{res['algo']}_formation.gif"
                ref_path = res["smooth"] if res.get("smooth") is not None else res.get("raw_path")
                if ref_path is not None:
                    _save_formation_gif(ref_path, formation, obstacles, speed_eff, gif_path, cfg)

    success_rows = [r for r in rows if not r.get("failed") and r.get("smooth") is not None]
    comparison_png = out_dir / "global_karsilastirma.png"
    plot_info = {"kinematic": kin, "formation": formation_cfg or {}}

    def _safe_plot(out_path: Path, view_mode: str, rows_for_plot):
        try:
            _plot_comparison(
                bounds,
                obstacles,
                samples,
                start,
                goal,
                rows_for_plot,
                graph_nodes,
                graph_edges,
                out_path,
                corridor_half_width,
                view=view_mode,
                info=plot_info,
            )
            print(f"PNG -> {out_path}")
            return True
        except Exception as exc:
            print(f"[warn] Grafik olusturulamadi ({view_mode}): {exc}")
            return False

    if success_rows:
        if len(success_rows) > 1:
            comparison_png = out_dir / "global_karsilastirma.png"
            _safe_plot(comparison_png, "perspective", success_rows)
            comparison_top = comparison_png.with_name(f"{comparison_png.stem}_top{comparison_png.suffix}")
            _safe_plot(comparison_top, "top", success_rows)

        for res in success_rows:
            algo_tag = res.get("algo", "path")
            solo_png = out_dir / f"{algo_tag}_global.png"
            _safe_plot(solo_png, "perspective", [res])
            solo_top = solo_png.with_name(f"{solo_png.stem}_top{solo_png.suffix}")
            _safe_plot(solo_top, "top", [res])

    # Write summary log table
    def fmt(f):
        return f"{f:.3f}"
    total_nodes = graph_nodes
    lines = []
    lines.append("Graf Ozeti:")
    lines.append(f"  X[{bounds[0][0]:.1f},{bounds[0][1]:.1f}]  Y[{bounds[1][0]:.1f},{bounds[1][1]:.1f}]  Z[{bounds[2][0]:.1f},{bounds[2][1]:.1f}]")
    axsp = cfg.get("axis_spacing")
    if isinstance(axsp, (list, tuple)) and len(axsp) == 3:
        try:
            dx, dy, dz = float(axsp[0]), float(axsp[1]), float(axsp[2])
            Lx = max(0.0, bounds[0][1] - bounds[0][0])
            Ly = max(0.0, bounds[1][1] - bounds[1][0])
            Lz = max(0.0, bounds[2][1] - bounds[2][0])
            nx = int(np.ceil(Lx / max(dx, 1e-6)))
            ny = int(np.ceil(Ly / max(dy, 1e-6)))
            nz = int(np.ceil(Lz / max(dz, 1e-6)))
            lines.append(f"  eksen araligi = [{dx:.1f}, {dy:.1f}, {dz:.1f}] -> yaklasik izgara {nx} x {ny} x {nz} = {nx*ny*nz}")
        except Exception:
            pass
    lines.append(f"  dugum sayisi = {graph_nodes}, yonlu kenar sayisi = {graph_edges}")
    # Derived kinematics summary
    lines.append(f"  etkili r_min = {kin['r_min_eff']:.2f} m (roll limiti {kin['r_min_roll']:.2f} m)")
    lines.append(f"  V_stall = {kin['v_stall']:.2f} m/s, phi_max icin V_stall = {kin['v_stall_turn']:.2f} m/s, kullanilan hiz = {speed_eff:.2f} m/s")
    lines.append(f"  maksimum donus orani = {kin['turn_rate_max']:.4f} rad/s")
    lines.append(f"  ornekleme zamani = {fmt(sampling_time)} s, graf kurulumu = {fmt(build_time)} s, toplam = {fmt(graph_time)} s")
    lines.append("")
    lines.append("Sonuclar (hesaplama suresi, toplam dugum ve kesfedilen dugum):")
    header = f"{'Algoritma':12} | {'Sure (s)':>10} | {'Toplam Dugum (adet)':>20} | {'Kesfedilen (adet)':>19} | {'Yol Dugumu (adet)':>18} | {'Yol Uz. (m)':>11}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in rows:
        display = _algo_display_name(r.get("algo"))
        path_len = float(r.get("smooth_path_len") or r.get("raw_path_len") or 0.0)
        row = (
            f"{display:<12} | {fmt(r['comp_time']):>10} | "
            f"{total_nodes:>20} | {int(r.get('expanded_nodes', 0)):>19} | "
            f"{int(r.get('selected_nodes', 0)):>18} | {path_len:>11.1f}"
        )
        if r.get("failed"):
            row += "  (BASARISIZ)"
        if r.get("relaxed"):
            row += "  (RAHATLATILDI)"
        lines.append(row)
    Path("log.txt").write_text("\n".join(lines), encoding="utf-8")

if __name__=="__main__":
    main()
