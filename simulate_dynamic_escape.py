#!/usr/bin/env python3
"""Offline dynamic obstacle escape simulation with multiple local planners."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import patches
import numpy as np

from path_planner.integration_example import IntegratedUAVNavigationPipeline
from path_planner.io.missionplanner import path_to_geo_points, write_qgc_wpl
from path_planner.utils import bbox_from_cylinder


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_path(path_file: Path) -> List[np.ndarray]:
    data = _load_json(path_file)
    pts = data.get("points_enu") or data.get("path") or data.get("points")
    if not pts:
        raise ValueError(f"{path_file} does not contain 'points_enu/path'")
    return [np.asarray(p[:3], dtype=float) for p in pts]


def _corridor_half_width(cfg: Dict[str, Any]) -> float:
    if not cfg:
        return 0.0
    enable = bool(cfg.get("enable_sfc"))
    span = cfg.get("wing_span_m")
    if span is None:
        span = cfg.get("kanat_acikligi_m")
    if not enable or span is None:
        return 0.0
    try:
        return 0.5 * float(span)
    except Exception:
        return 0.0


def _path_length(points: Sequence[np.ndarray]) -> float:
    if not points or len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=float)
    diffs = np.diff(arr, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _with_suffix(path: Path, suffix: str) -> Path:
    if not suffix:
        return path
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def _global_label_from_path(path_arg: str) -> str:
    name = Path(path_arg).stem.lower()
    if "theta" in name:
        return "Theta*"
    if "dstar" in name or "dstarlite" in name:
        return "D* Lite"
    if "rrt" in name:
        return "RRT"
    return "Global"


def _load_static_obstacles(cfg: Dict[str, Any]) -> List[Any]:
    base = list(cfg.get("obstacles") or [])
    hazard_cfg = cfg.get("hazard_fetch", {}) or {}
    cache_path = hazard_cfg.get("cache_file")
    if cache_path:
        hazard_file = Path(cache_path)
        if hazard_file.is_file():
            try:
                hazard_data = json.loads(hazard_file.read_text(encoding="utf-8"))
                if isinstance(hazard_data, dict):
                    base.append(hazard_data)
                elif isinstance(hazard_data, list):
                    base.extend(hazard_data)
            except Exception as exc:
                print(f"[warn] Hazard cache {hazard_file} okunamadi: {exc}")
    # Ek: global ciktilardaki hazard cache (ENG/Poly) varsa ekle
    default_cache = Path("global_output/hazards_cache.json")
    if default_cache.is_file():
        try:
            hazard_data = json.loads(default_cache.read_text(encoding="utf-8"))
            if isinstance(hazard_data, dict):
                base.append(hazard_data)
            elif isinstance(hazard_data, list):
                base.extend(hazard_data)
        except Exception as exc:
            print(f"[warn] global_output/hazards_cache.json okunamadi: {exc}")
    return base


def _build_obstacle_boxes(obstacles: Sequence[Any]) -> List[Tuple[float, ...]]:
    boxes: List[Tuple[float, ...]] = []
    for obs in obstacles or []:
        if isinstance(obs, dict) and obs.get("type") == "polygon":
            verts = np.asarray(obs.get("vertices", []), dtype=float)
            if verts.size >= 6:
                xmin = float(np.min(verts[:, 0]))
                xmax = float(np.max(verts[:, 0]))
                ymin = float(np.min(verts[:, 1]))
                ymax = float(np.max(verts[:, 1]))
                zmin = float(obs.get("z_min", 0.0))
                zmax = float(obs.get("z_max", zmin + 100.0))
                boxes.append((xmin, ymin, zmin, xmax, ymax, zmax))
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            boxes.append(tuple(arr[:6]))
        elif arr.size >= 5:
            ox, oy, oz0, radius, height = arr[:5]
            boxes.append(
                bbox_from_cylinder(
                    np.array([ox, oy], dtype=float),
                    float(radius),
                    float(oz0),
                    float(oz0 + height),
                )
            )
    return boxes


def _draw_obstacles(ax, obstacles: Sequence[Any], color: str = "#90caf9") -> None:
    for obs in obstacles or []:
        if isinstance(obs, dict) and obs.get("type") == "polygon":
            verts = np.asarray(obs.get("vertices", []), dtype=float)
            if verts.ndim == 2 and verts.shape[0] >= 3:
                zmin = float(obs.get("z_min", 0.0))
                zmax = float(obs.get("z_max", zmin + 100.0))
                closed = np.vstack([verts, verts[0]])
                edge_color = "#c62828"
                ax.plot(
                    closed[:, 0],
                    closed[:, 1],
                    np.full(len(closed), zmin),
                    color=edge_color,
                    linewidth=1.6,
                    alpha=0.85,
                )
                ax.plot(
                    closed[:, 0],
                    closed[:, 1],
                    np.full(len(closed), zmax),
                    color=edge_color,
                    linewidth=1.2,
                    alpha=0.55,
                )
                for i in range(verts.shape[0]):
                    ax.plot(
                        [verts[i, 0], verts[i, 0]],
                        [verts[i, 1], verts[i, 1]],
                        [zmin, zmax],
                        color=edge_color,
                        linewidth=1.2,
                        alpha=0.55,
                    )
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
            xs = [xmin, xmax, xmax, xmin, xmin]
            ys = [ymin, ymin, ymax, ymax, ymin]
            ax.plot(xs, ys, [zmin] * 5, color=color, alpha=0.55, linewidth=1.2)
            ax.plot(xs, ys, [zmax] * 5, color=color, alpha=0.35, linewidth=1.2)
            for idx in range(4):
                ax.plot(
                    [xs[idx], xs[idx]],
                    [ys[idx], ys[idx]],
                    [zmin, zmax],
                    color=color,
                    alpha=0.35,
                    linewidth=1.0,
                )
        elif arr.size >= 5:
            ox, oy, oz0, radius, height = arr[:5]
            theta = np.linspace(0, 2 * np.pi, 64)
            cx = ox + radius * np.cos(theta)
            cy = oy + radius * np.sin(theta)
            ax.plot(cx, cy, np.full_like(cx, oz0), color=color, linewidth=1.2, alpha=0.6)
            ax.plot(
                cx,
                cy,
                np.full_like(cx, oz0 + height),
                color=color,
                linewidth=1.0,
                alpha=0.35,
            )
            for ang in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
                ax.plot(
                    [ox + radius * math.cos(ang)] * 2,
                    [oy + radius * math.sin(ang)] * 2,
                    [oz0, oz0 + height],
                    color=color,
                    alpha=0.35,
                )


def _draw_dynamic_cylinder(
    ax, center_xy: Sequence[float], radius: float, z0: float, height: float, color: str = "#111111"
) -> None:
    theta = np.linspace(0, 2 * np.pi, 100)
    cx = center_xy[0] + radius * np.cos(theta)
    cy = center_xy[1] + radius * np.sin(theta)
    ax.plot(cx, cy, np.full_like(cx, z0), color=color, linewidth=1.8, alpha=0.9, label="Dinamik Engel")
    ax.plot(
        cx,
        cy,
        np.full_like(cx, z0 + height),
        color=color,
        linewidth=1.2,
        alpha=0.6,
    )
    for ang in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
        ex = center_xy[0] + radius * math.cos(ang)
        ey = center_xy[1] + radius * math.sin(ang)
        ax.plot([ex, ex], [ey, ey], [z0, z0 + height], color=color, linewidth=1.4, alpha=0.8)


def _plane_polygon(center: np.ndarray, heading: np.ndarray, wingspan: float) -> np.ndarray:
    vec = np.asarray(heading, dtype=float)
    if np.linalg.norm(vec) < 1e-6:
        vec = np.array([1.0, 0.0], dtype=float)
    else:
        vec = vec / np.linalg.norm(vec)
    ortho = np.array([-vec[1], vec[0]], dtype=float)
    half_span = 0.5 * wingspan
    body = wingspan * 0.75
    tail = center - vec * (0.35 * body)
    nose = center + vec * (0.65 * body)
    left = tail + ortho * half_span
    right = tail - ortho * half_span
    return np.vstack([nose, left, tail, right])


def _draw_static_topdown(ax, obstacles: Sequence[Any]) -> None:
    for obs in obstacles or []:
        if isinstance(obs, dict) and obs.get("type") == "polygon":
            verts = np.asarray(obs.get("vertices", []), dtype=float)
            if verts.ndim == 2 and verts.shape[0] >= 3:
                poly = patches.Polygon(
                    verts[:, :2],
                    closed=True,
                    fill=True,
                    facecolor="#ef9a9a",
                    edgecolor="#c62828",
                    linewidth=1.2,
                    alpha=0.35,
                    linestyle="-",
                )
                ax.add_patch(poly)
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin, ymin, _, xmax, ymax, _ = arr[:6]
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor="#b0bec5", linewidth=1.0, linestyle="--"
            )
            ax.add_patch(rect)
        elif arr.size >= 5:
            ox, oy, _, radius, _ = arr[:5]
            circ = patches.Circle((ox, oy), radius, fill=False, edgecolor="#b0bec5", linewidth=1.0)
            ax.add_patch(circ)


def _animate_escape(
    bounds,
    global_path: Sequence[np.ndarray],
    executed: Sequence[np.ndarray],
    states: Sequence[str],
    static_obstacles: Sequence[Any],
    dynamic_trace: Optional[Sequence[Optional[Dict[str, Any]]]],
    dynamic_cfg: Dict[str, Any],
    out_path: Path,
    *,
    interval_ms: int,
    dt: float,
    wingspan_m: float,
    global_label: str,
    local_label: str,
) -> None:
    if not out_path:
        return
    if not executed:
        print("[warn] Animasyon icin icra edilen yol bulunamadi.")
        return
    uav_xy = np.asarray(executed, dtype=float)[:, :2]
    headings = np.zeros_like(uav_xy)
    if len(uav_xy) >= 2:
        diffs = np.diff(uav_xy, axis=0)
        headings[:-1] = diffs
        headings[-1] = diffs[-1]
    else:
        headings[:] = np.array([1.0, 0.0])

    dyn_xy = None
    dyn_radius = float(dynamic_cfg.get("radius_m", 0.0))
    if dynamic_trace:
        coords: List[np.ndarray] = []
        for entry in dynamic_trace:
            if entry and entry.get("position"):
                coords.append(np.asarray(entry["position"][:2], dtype=float))
        if coords:
            dyn_xy = np.vstack(coords)
            if dynamic_trace[0] and dynamic_trace[0].get("radius") is not None:
                dyn_radius = float(dynamic_trace[0]["radius"])
    if dyn_xy is None and dynamic_cfg:
        dyn_xy = np.asarray(dynamic_cfg.get("position_enu", [])[:2], dtype=float).reshape(1, -1)
        if dyn_xy.size == 0:
            dyn_xy = None

    state_colors = {"normal": "#1e88e5", "local_avoidance": "#d32f2f", "recovery": "#1565c0"}
    state_frames: List[str] = []
    if states:
        for idx in range(len(uav_xy)):
            if idx == 0:
                state_frames.append(str(states[0]).lower())
            else:
                state_frames.append(str(states[min(idx - 1, len(states) - 1)]).lower())
    else:
        state_frames = ["normal"] * len(uav_xy)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#fdfdfd")
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_xlabel("Dogu (m)")
    ax.set_ylabel("Kuzey (m)")
    ax.set_title("Dinamik Engel Kacis Simulasyonu")
    _draw_static_topdown(ax, static_obstacles)
    g = np.asarray(global_path, dtype=float)[:, :2]
    goal_xy = g[-1]
    ax.plot(g[:, 0], g[:, 1], linestyle="--", color="#757575", linewidth=1.2, label="Global Yol")
    ax.scatter([uav_xy[0, 0]], [uav_xy[0, 1]], c="#00695c", s=40, label="Baslangic")
    ax.scatter([goal_xy[0]], [goal_xy[1]], c="#6a1b9a", s=60, label="Hedef")
    trail, = ax.plot([], [], color="#2196f3", linewidth=2.0, label="Takip")
    plane_patch = patches.Polygon(np.zeros((4, 2)), closed=True, color="#1e88e5", alpha=0.85, zorder=5)
    ax.add_patch(plane_patch)
    dyn_patch = None
    if dyn_xy is not None and dyn_xy.size > 0 and dyn_radius > 0.0:
        dyn_patch = patches.Circle(dyn_xy[0], dyn_radius, fill=False, edgecolor="#212121", linewidth=1.5, linestyle="-")
        ax.add_patch(dyn_patch)
    info_txt = ax.text(
        0.02,
        0.97,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        color="#424242",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#bdbdbd", alpha=0.9),
    )
    label_txt = ax.text(
        0.98,
        0.97,
        f"Global: {global_label}\\nLokal: {local_label}",
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=10,
        color="#263238",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#e3f2fd", edgecolor="#90a4ae", alpha=0.85),
    )
    # Legend is skipped in animation to avoid layout issues during frame rendering.

    def _init():
        trail.set_data([], [])
        plane_patch.set_xy(_plane_polygon(uav_xy[0], headings[0], wingspan_m))
        color = state_colors.get(state_frames[0], "#1e88e5")
        plane_patch.set_facecolor(color)
        if dyn_patch is not None:
            dyn_patch.center = dyn_xy[0]
        info_txt.set_text("Hazir...")
        artists = [trail, plane_patch, info_txt, label_txt]
        if dyn_patch is not None:
            artists.append(dyn_patch)
        return tuple(artists)

    def _update(frame: int):
        idx = min(frame, len(uav_xy) - 1)
        trail.set_data(uav_xy[: idx + 1, 0], uav_xy[: idx + 1, 1])
        plane_patch.set_xy(_plane_polygon(uav_xy[idx], headings[idx], wingspan_m))
        color = state_colors.get(state_frames[idx], "#1e88e5")
        plane_patch.set_facecolor(color)
        trail.set_color(color)
        info_txt.set_text(f"t={idx*dt:4.0f} s | durum={state_frames[idx]}")
        artists = [trail, plane_patch, info_txt, label_txt]
        if dyn_patch is not None and dyn_xy is not None:
            dyn_idx = min(idx, len(dyn_xy) - 1)
            dyn_patch.center = dyn_xy[dyn_idx]
            artists.append(dyn_patch)
        return tuple(artists)

    frames = len(uav_xy)
    anim = animation.FuncAnimation(
        fig, _update, frames=frames, init_func=_init, interval=max(10, interval_ms), blit=True
    )
    fps = max(1, int(round(1000.0 / max(10, interval_ms))))
    try:
        writer = animation.PillowWriter(fps=fps)
    except Exception as exc:
        print(f"[warn] GIF kaydedilemedi (PillowWriter): {exc}")
        plt.close(fig)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=writer)
    plt.close(fig)


def _plot_segments(ax, executed: List[np.ndarray], states: List[str], global_label: str, local_label: str) -> None:
    if not executed:
        return
    exe = np.asarray(executed, dtype=float)
    color_map = {
        "normal": ("#1e88e5", f"Global Takip ({global_label})"),
        "local_avoidance": ("#d32f2f", f"Lokal Kacis ({local_label})"),
        "recovery": ("#2e7d32", "Geri Donus"),
    }
    state_norm = [str(s or "").lower() for s in states]

    def _draw_segment(key: str, color: str, label: str) -> None:
        seg_pts: List[np.ndarray] = []
        drawn = False
        for idx, point in enumerate(exe):
            active = key == state_norm[min(idx, len(state_norm) - 1)]
            if active:
                seg_pts.append(point)
            elif len(seg_pts) >= 2:
                seg = np.asarray(seg_pts)
                ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, linewidth=2.4, label=label if not drawn else "")
                drawn = True
                seg_pts = []
        if len(seg_pts) >= 2:
            seg = np.asarray(seg_pts)
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, linewidth=2.4, label=label if not drawn else "")

    for key, (clr, lbl) in color_map.items():
        _draw_segment(key, clr, lbl)


def _render_escape_axes(
    ax,
    bounds,
    start: np.ndarray,
    goal: np.ndarray,
    global_path: List[np.ndarray],
    executed: List[np.ndarray],
    states: List[str],
    static_obstacles: Sequence[Sequence[float]],
    dynamic_obs: Dict[str, Any],
    view: str = "perspective",
    show_legend: bool = True,
    global_label: str = "Global",
    local_label: str = "APF",
) -> None:
    ax.set_facecolor("#f7fbff")
    if view == "top":
        ax.view_init(elev=90, azim=-90)

    if static_obstacles:
        _draw_obstacles(ax, static_obstacles, color="#8db3d6")

    if dynamic_obs:
        center = np.asarray(dynamic_obs.get("position_enu", [0.0, 0.0, 0.0]), dtype=float)
        radius = float(dynamic_obs.get("radius_m", 300.0))
        height = float(dynamic_obs.get("height_m", 3000.0))
        motion_cfg = dynamic_obs.get("motion") or {}
        draw_center = center.copy()
        if isinstance(motion_cfg, dict):
            motion_type = str(motion_cfg.get("type", "")).lower()
            if motion_type == "circular":
                orbit_center = np.asarray(motion_cfg.get("center_enu", center.tolist()), dtype=float).reshape(-1)
                if orbit_center.size < 3:
                    orbit_center = np.pad(orbit_center, (0, 3 - orbit_center.size), constant_values=0.0)
                orbit_radius = float(motion_cfg.get("radius_m", 0.0))
                phase = math.radians(float(motion_cfg.get("phase_deg", 0.0)))
                if orbit_radius > 1e-3:
                    theta = np.linspace(0, 2 * np.pi, 180)
                    cx = orbit_center[0] + orbit_radius * np.cos(theta)
                    cy = orbit_center[1] + orbit_radius * np.sin(theta)
                    ax.plot(
                        cx,
                        cy,
                        np.full_like(cx, orbit_center[2]),
                        color="#546e7a",
                        linestyle=(0, (2, 2)),
                        linewidth=1.2,
                        alpha=0.85,
                        label="Dinamik Engel Yolu",
                    )
                    draw_center = np.array(
                        [
                            orbit_center[0] + orbit_radius * math.cos(phase),
                            orbit_center[1] + orbit_radius * math.sin(phase),
                            orbit_center[2],
                        ],
                        dtype=float,
                    )
        _draw_dynamic_cylinder(ax, draw_center[:2], radius, draw_center[2], height)

    g = np.asarray(global_path, dtype=float)
    ax.plot(
        g[:, 0],
        g[:, 1],
        g[:, 2],
        linestyle=(0, (4, 2)),
        color="#424242",
        linewidth=2.0,
        label=f"Global Yol ({global_label})",
    )
    _plot_segments(ax, executed, states, global_label, local_label)

    ax.scatter([start[0]], [start[1]], [start[2]], s=80, c="#00695c", marker="o", edgecolors="white", label="Baslangic")
    ax.scatter([goal[0]], [goal[1]], [goal[2]], s=110, c="#6a1b9a", marker="s", edgecolors="white", label="Hedef")

    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])
    ax.set_xlabel("Dogu (m)")
    ax.set_ylabel("Kuzey (m)")
    ax.set_zlabel("Yukseklik (m)")
    title = f"Global + Dinamik Engel Kacis ({global_label} + {local_label})"
    ax.set_title(title)
    if show_legend:
        ax.legend(loc="upper left")


def _plot_escape(
    bounds,
    start: np.ndarray,
    goal: np.ndarray,
    global_path: List[np.ndarray],
    executed: List[np.ndarray],
    states: List[str],
    static_obstacles: Sequence[Sequence[float]],
    dynamic_obs: Dict[str, Any],
    png_path: Path,
    view: str = "perspective",
    *,
    global_label: str,
    local_label: str,
) -> None:
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    _render_escape_axes(
        ax,
        bounds,
        start,
        goal,
        global_path,
        executed,
        states,
        static_obstacles,
        dynamic_obs,
        view=view,
        show_legend=True,
        global_label=global_label,
        local_label=local_label,
    )
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=170)
    plt.close(fig)


def _plot_escape_with_top_view(
    bounds,
    start: np.ndarray,
    goal: np.ndarray,
    global_path: List[np.ndarray],
    executed: List[np.ndarray],
    states: List[str],
    static_obstacles: Sequence[Sequence[float]],
    dynamic_obs: Dict[str, Any],
    png_path: Path,
    *,
    global_label: str,
    local_label: str,
) -> None:
    fig = plt.figure(figsize=(16, 7))
    ax_perspective = fig.add_subplot(1, 2, 1, projection="3d")
    ax_top = fig.add_subplot(1, 2, 2, projection="3d")
    _render_escape_axes(
        ax_perspective,
        bounds,
        start,
        goal,
        global_path,
        executed,
        states,
        static_obstacles,
        dynamic_obs,
        view="perspective",
        show_legend=True,
        global_label=global_label,
        local_label=local_label,
    )
    _render_escape_axes(
        ax_top,
        bounds,
        start,
        goal,
        global_path,
        executed,
        states,
        static_obstacles,
        dynamic_obs,
        view="top",
        show_legend=False,
        global_label=global_label,
        local_label=local_label,
    )
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=170)
    plt.close(fig)


def _plot_local_comparison(
    bounds,
    start: np.ndarray,
    goal: np.ndarray,
    global_path: List[np.ndarray],
    static_obstacles: Sequence[Any],
    dynamic_obs: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    out_path: Path,
    *,
    global_label: str,
) -> None:
    if not results:
        return

    labels = [str(r.get("label") or r.get("algo") or "?") for r in results]
    runtimes = [float(r.get("runtime") or 0.0) for r in results]
    path_lengths = [float(r.get("path_length") or 0.0) for r in results]
    node_counts = [int(r.get("node_count") or 0) for r in results]

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.8, 1.0], height_ratios=[1.0, 1.0])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_runtime = fig.add_subplot(gs[0, 1])
    ax_pathlen = fig.add_subplot(gs[1, 1])

    ax_map.set_facecolor("#fdfdfd")
    ax_map.set_xlim(bounds[0])
    ax_map.set_ylim(bounds[1])
    ax_map.set_xlabel("Dogu (m)")
    ax_map.set_ylabel("Kuzey (m)")
    ax_map.set_title("Lokal Algoritmalar - Top-Down Karsilastirma")
    _draw_static_topdown(ax_map, static_obstacles)

    g = np.asarray(global_path, dtype=float)[:, :2]
    ax_map.plot(g[:, 0], g[:, 1], linestyle="--", color="#616161", linewidth=1.4, label=f"Global Yol ({global_label})")
    ax_map.scatter([start[0]], [start[1]], c="#00695c", s=50, label="Baslangic")
    ax_map.scatter([goal[0]], [goal[1]], c="#6a1b9a", s=70, label="Hedef")

    if dynamic_obs:
        center = np.asarray(dynamic_obs.get("position_enu", [0.0, 0.0, 0.0]), dtype=float)
        radius = float(dynamic_obs.get("radius_m", 0.0))
        if radius > 0.0:
            ax_map.add_patch(
                patches.Circle(
                    (center[0], center[1]),
                    radius,
                    fill=False,
                    edgecolor="#212121",
                    linewidth=1.5,
                    linestyle="-",
                )
            )

    cmap = plt.get_cmap("tab10")
    for idx, res in enumerate(results):
        executed = res.get("executed") or []
        if not executed or len(executed) < 2:
            continue
        exe = np.asarray(executed, dtype=float)[:, :2]
        ax_map.plot(
            exe[:, 0],
            exe[:, 1],
            color=cmap(idx % 10),
            linewidth=2.1,
            alpha=0.9,
            label=str(res.get("label") or res.get("algo") or f"algo-{idx}"),
        )
    ax_map.legend(loc="lower right")

    x = np.arange(len(labels))
    ax_runtime.bar(x, runtimes, color="#42a5f5")
    ax_runtime.set_xticks(x)
    ax_runtime.set_xticklabels(labels, rotation=25, ha="right")
    ax_runtime.set_ylabel("Sure (s)")
    ax_runtime.set_title("Simulasyon Hesaplama Suresi")
    ax_runtime.grid(axis="y", alpha=0.25)

    ax_pathlen.bar(x, path_lengths, color="#66bb6a")
    ax_pathlen.set_xticks(x)
    ax_pathlen.set_xticklabels(labels, rotation=25, ha="right")
    ax_pathlen.set_ylabel("Yol Uzunlugu (m)")
    ax_pathlen.set_title("Toplam Yol Uzunlugu")
    ax_pathlen.grid(axis="y", alpha=0.25)

    # annotate node counts under path length bars (compact, avoids a 3rd plot)
    for idx, count in enumerate(node_counts):
        ax_pathlen.text(idx, 0.02 * max(path_lengths + [1.0]), f"node={count}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _write_step_log(log_path: Path, records: List[Dict[str, Any]]) -> None:
    lines = ["Dinamik Kacis Simulasyonu"]
    for rec in records:
        lines.append(
            f"[{rec['step']:03d}] state={rec['state']:<16} speed={rec['speed_mps']:5.1f} m/s "
            f"dist={rec['waypoint_distance']:6.1f} m risk={rec['risk']}"
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def _update_summary_log(summary_path: Path, section: str, header: str = "Dinamik Engel Kacis Ozeti") -> None:
    existing = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else ""
    lines = existing.splitlines()
    cleaned: List[str] = []
    skipping = False
    for line in lines:
        if line.strip().startswith(header):
            skipping = True
            continue
        if skipping:
            if not line.strip():
                skipping = False
            continue
        cleaned.append(line)
    cleaned_text = "\n".join(cleaned).rstrip()
    if section.strip():
        updated = cleaned_text + ("\n\n" if cleaned_text else "") + section.strip() + "\n"
        summary_path.write_text(updated, encoding="utf-8")



def _run_simulation(
    pipeline: IntegratedUAVNavigationPipeline,
    global_path: List[np.ndarray],
    static_obstacles: Sequence[Sequence[float]],
    dt: float,
    max_steps: int,
    cruise_speed: float,
) -> Tuple[List[np.ndarray], List[str], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    obstacle_boxes = _build_obstacle_boxes(static_obstacles)
    executed: List[np.ndarray] = []
    state_hist: List[str] = []
    step_records: List[Dict[str, Any]] = []
    dynamic_trace: List[Optional[Dict[str, Any]]] = []

    uav_pos = np.array(global_path[0], dtype=float)
    executed.append(uav_pos.copy())
    dynamic_trace.append(pipeline.get_dynamic_state())
    if len(global_path) >= 2:
        direction = np.array(global_path[1] - global_path[0], dtype=float)
    else:
        direction = np.array([1.0, 0.0, 0.0], dtype=float)
    direction_norm = np.linalg.norm(direction[:2])
    heading = math.atan2(direction[1], direction[0]) if direction_norm > 1e-6 else 0.0
    vel = direction / max(np.linalg.norm(direction), 1e-6) * cruise_speed
    roll = 0.0

    detection_idx: Optional[int] = None
    local_idx: Optional[int] = None
    recovery_idx: Optional[int] = None

    goal_arr = np.asarray(global_path[-1], dtype=float) if global_path else np.zeros(3, dtype=float)
    goal_thresh = max(pipeline.waypoint_radius, 1.0)

    for step in range(max_steps):
        result = pipeline.plan_step(
            uav_pos.copy(),
            vel.copy(),
            heading,
            roll,
            obstacles=obstacle_boxes,
            dt=dt,
        )
        vel_cmd = np.array(result.get("velocity_command", vel), dtype=float)
        heading = float(result.get("heading_command", heading))
        roll_cmd = result.get("roll_command")
        if roll_cmd is not None:
            roll = float(roll_cmd)
        uav_pos = uav_pos + vel_cmd * dt
        vel = vel_cmd
        executed.append(uav_pos.copy())
        dynamic_trace.append(pipeline.get_dynamic_state())

        state = str(result.get("state") or "normal").lower()
        state_hist.append(state)
        collision = result.get("collision") or {}
        detected = bool(collision.get("detected", False))
        risk = bool(collision.get("risk", False))
        if detected and detection_idx is None:
            detection_idx = step
        if state == "local_avoidance" and local_idx is None:
            local_idx = step
        if state == "recovery" and recovery_idx is None:
            recovery_idx = step

        step_records.append(
            {
                "step": step,
                "state": state,
                "speed_mps": float(np.linalg.norm(vel_cmd)),
                "waypoint_distance": float(result.get("waypoint_distance", 0.0)),
                "risk": risk,
            }
        )

        # Erken cikis: hedefe ulasildiysa ve carpismasizsa dur
        dist_goal = float(np.linalg.norm(uav_pos - goal_arr))
        if dist_goal <= goal_thresh and not risk and not detected:
            break
        if (
            result.get("waypoint_distance", 1e9) < 25.0
            and pipeline.current_waypoint_idx >= len(global_path) - 1
        ):
            break

    exe_arr = np.asarray(executed, dtype=float)
    g_arr = np.asarray(global_path, dtype=float)
    track_errors = []
    for point in exe_arr:
        diffs = g_arr - point
        dist = np.min(np.linalg.norm(diffs, axis=1))
        track_errors.append(dist)

    # Collision check (simple cylinder/box + dynamic obstacle)
    collision_hits = False
    for step_idx, pt in enumerate(executed):
        p = np.asarray(pt, dtype=float)
        # static
        for box in obstacle_boxes:
            xmin, ymin, zmin, xmax, ymax, zmax = box
            if xmin <= p[0] <= xmax and ymin <= p[1] <= ymax and zmin <= p[2] <= zmax:
                collision_hits = True
                break
        if collision_hits:
            break
        # dynamic
        if pipeline.dynamic_obstacle and pipeline.dynamic_enabled:
            dyn_pos = (
                np.asarray(dynamic_trace[step_idx]["position"], dtype=float)
                if step_idx < len(dynamic_trace) and dynamic_trace[step_idx] and dynamic_trace[step_idx].get("position")
                else np.asarray(pipeline.dynamic_obstacle["position"], dtype=float)
            )
            dyn_rad = float(pipeline.dynamic_obstacle.get("radius", 0.0))
            dyn_h = float(pipeline.dynamic_obstacle.get("height", 0.0))
            dist_xy = float(np.linalg.norm(p[:2] - dyn_pos[:2]))
            within_z = True
            if dyn_h > 0.0:
                half_h = 0.5 * dyn_h
                within_z = (dyn_pos[2] - half_h) <= p[2] <= (dyn_pos[2] + half_h)
            if dist_xy <= dyn_rad and within_z:
                collision_hits = True
                break

    goal_arr = np.asarray(global_path[-1], dtype=float) if global_path else np.zeros(3, dtype=float)
    goal_dist = float(np.linalg.norm(np.asarray(executed[-1], dtype=float) - goal_arr)) if executed else float("inf")
    total_time_ms = float(len(executed) * dt * 1000.0)
    local_duration_ms = float(sum(1 for s in state_hist if s == "local_avoidance") * dt * 1000.0)
    recovery_duration_ms = float(sum(1 for s in state_hist if s == "recovery") * dt * 1000.0)
    detection_ms = detection_idx * dt * 1000.0 if detection_idx is not None else None
    goal_hit = goal_dist <= pipeline.waypoint_radius
    metrics = {
        "max_track_error_m": float(max(track_errors) if track_errors else 0.0),
        "local_duration_ms": local_duration_ms,
        "recovery_duration_ms": recovery_duration_ms,
        "total_time_ms": total_time_ms,
        "detection_ms": detection_ms,
        "detection_index": detection_idx,
        "local_start_index": local_idx,
        "recovery_index": recovery_idx,
        "collision": collision_hits,
        "completed": (goal_hit or pipeline.current_waypoint_idx >= len(global_path) - 1) and not collision_hits,
        "goal_distance_m": goal_dist,
    }
    extras = {"dynamic_trace": dynamic_trace}
    return executed, state_hist, step_records, metrics, extras


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate dynamic obstacle escape with stubbed local planners.")
    parser.add_argument("--static-params", default="examples/static_params.json")
    parser.add_argument("--global-path", default="global_output/dstarlite_path.json")
    parser.add_argument("--config", default="examples/recovery_config.json")
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--speed", type=float, default=50.0)
    parser.add_argument("--png-out", default="local_output/dynamic_escape.png")
    parser.add_argument(
        "--extra-view",
        default="",
        help="Ek PNG gorunumu icin 'top' yazin; varsayilan perspektif gorunum her zaman kaydedilir.",
    )
    parser.add_argument("--log-out", default="local_output/dynamic_escape_log.txt")
    parser.add_argument("--path-out", default="local_output/dynamic_escape_path.json")
    parser.add_argument("--waypoint-out", default="local_output/dynamic_escape_qgc.waypoints")
    parser.add_argument(
        "--anim-out",
        default="",
        help="GIF animasyonu icin dosya yolu; bos birakilirsa animasyon olusturulmaz.",
    )
    parser.add_argument(
        "--anim-interval",
        type=int,
        default=120,
        help="Animasyon kareleri arasindaki sure (ms).",
    )
    parser.add_argument(
        "--wingspan-m",
        type=float,
        default=12.0,
        help="Top-down animasyonda kullanilacak kanat acikligi (m).",
    )
    args = parser.parse_args()

    extra_view = (args.extra_view or "").strip().lower()
    add_top_view = extra_view == "top"

    static_cfg = _load_json(Path(args.static_params))
    recovery_cfg = _load_json(Path(args.config))
    outputs_cfg = recovery_cfg.get("outputs", {}) or {}
    export_gif = bool(outputs_cfg.get("export_gif", True))
    all_obstacles = _load_static_obstacles(static_cfg)
    global_path = _load_path(Path(args.global_path))
    global_label = _global_label_from_path(args.global_path)

    local_cfg = recovery_cfg.get("local_avoidance", {}) or {}
    hybrid_aliases = ("hybrid", "hybir")
    alias_map = {
        "cpa_apf": "ctga_apf",
        "cpa-apf": "ctga_apf",
        "ctga-apf": "ctga_apf",
        "ctgaapf": "ctga_apf",
        "apfsa": "apf_sa",
        "apf_cauchy": "capf",
        "swarm-apf": "swarm_apf",
        "swarmapf": "swarm_apf",
        "quat_vo": "qvo",
        "3dvo": "qvo",
        "vo_quat": "qvo",
        "advanced_dwa": "ssadwa",
        "advanced-dwa": "ssadwa",
        "advanced_dynamic_window": "ssadwa",
    }
    solo_algorithms = {
        "ctga",
        "ctga_apf",
        "ctgav2",
        "ssadwa",
        "capf",
        "apf_sa",
        "swarm_apf",
        "qvo",
    }
    algo_selection_raw = str(local_cfg.get("algorithm", "ctga")).lower()
    algo_selection = alias_map.get(algo_selection_raw, algo_selection_raw)

    def _uniq(seq):
        return list(dict.fromkeys(seq))

    if algo_selection == "both":
        algo_modes = ["ctga", "ssadwa", "capf", "qvo"]
    elif algo_selection in ("all", "hepsi"):
        algo_modes = ["ctga_apf"] + list(solo_algorithms)
    elif algo_selection in hybrid_aliases:
        algo_modes = ["ctga_apf"]
    elif algo_selection in solo_algorithms or algo_selection in alias_map:
        algo_modes = [_uniq([alias_map.get(algo_selection, algo_selection)])[0]]
    else:
        algo_modes = ["ctga"]
    algo_modes = _uniq([alias_map.get(a, a) for a in algo_modes])
    multi_mode = len(algo_modes) > 1

    bounds = static_cfg.get("map_bounds") or [[0, 10000], [0, 10000], [0, 5000]]
    corridor_half_width = _corridor_half_width(static_cfg)
    results_summary: List[Dict[str, Any]] = []
    last_summary = None

    for algo_choice in algo_modes:
        overrides: Dict[str, Any] = {}
        per_local = copy.deepcopy(local_cfg) if isinstance(local_cfg, dict) else {}
        per_local["algorithm"] = algo_choice
        overrides["local_avoidance"] = per_local

        pipeline = IntegratedUAVNavigationPipeline(
            global_path=global_path,
            config_file=args.config,
            config_overrides=overrides,
            corridor_half_width_m=corridor_half_width,
        )
        active_algo = pipeline.hybrid_profile or pipeline.local_algo
        base_hybrid = str(per_local.get("hybrid", {}).get("base_algorithm", "")).lower()
        if active_algo in ("ctga_apf",) and base_hybrid == "capf":
            plot_local_label = "Hybrid (CTGA+CAPF)"
        elif active_algo in ("ctga_apf",) and base_hybrid:
            plot_local_label = f"Hybrid (CTGA+{base_hybrid.upper()})"
        elif active_algo in ("ctga_apf",) and algo_selection_raw in hybrid_aliases:
            plot_local_label = "Hybrid (CTGA+APF)"
        elif pipeline.hybrid_profile is not None:
            plot_local_label = f"Hybrid ({pipeline.local_algo.upper()})"
        elif pipeline.local_algo in ("ctga", "ctga + l1"):
            plot_local_label = "CTGA + L1"
        elif pipeline.local_algo in ("ctga_apf", "ctga-apf", "cpa_apf"):
            plot_local_label = "CPA-APF (CTGA+APF Faz Kilitli)"
        elif pipeline.local_algo in ("ctgav2",):
            plot_local_label = "CTGA v2 (Once + Clear)"
        elif pipeline.local_algo in ("ssadwa", "advanced_dwa", "advanced-dwa", "advanced_dynamic_window"):
            plot_local_label = "SSADWA (CPA+DWA)"
        elif pipeline.local_algo in ("capf", "apf_cauchy"):
            plot_local_label = "CAPF (Cauchy APF)"
        elif pipeline.local_algo in ("apf_sa", "apfsa"):
            plot_local_label = "APF-SA"
        elif pipeline.local_algo in ("swarm_apf", "swarm-apf", "swarmapf"):
            plot_local_label = "Swarm-APF"
        elif pipeline.local_algo in ("qvo", "quat_vo", "3dvo", "vo_quat"):
            plot_local_label = "QVO (Quat 3D-VO)"
        elif pipeline.local_algo:
            plot_local_label = pipeline.local_algo.upper()
        else:
            plot_local_label = "Lokal"
        dyn_cfg = pipeline.dynamic_cfg.get("obstacle", {}) if pipeline.dynamic_cfg else {}

        t_run0 = time.perf_counter()
        executed, states, records, metrics, extra = _run_simulation(
            pipeline,
            global_path,
            all_obstacles,
            float(args.dt),
            int(args.steps),
            float(args.speed),
        )
        runtime = time.perf_counter() - t_run0
        dynamic_trace = (extra or {}).get("dynamic_trace")

        if not executed or len(executed) < 2:
            raise RuntimeError(f"{algo_choice.upper()} simulasyonu ilerlemedi - girdileri kontrol edin.")

        suffix = "" if len(algo_modes) == 1 else f"_{algo_choice}"
        png_path = _with_suffix(Path(args.png_out), suffix)
        _plot_escape_with_top_view(
            bounds,
            np.asarray(static_cfg.get("start", global_path[0]), dtype=float),
            np.asarray(static_cfg.get("goal", global_path[-1]), dtype=float),
            global_path,
            executed,
            states,
            all_obstacles,
            dyn_cfg,
            png_path,
            global_label=global_label,
            local_label=plot_local_label,
        )
        top_png_path = None
        if add_top_view:
            top_png_path = _with_suffix(png_path, "_top")
            _plot_escape(
                bounds,
                np.asarray(static_cfg.get("start", global_path[0]), dtype=float),
                np.asarray(static_cfg.get("goal", global_path[-1]), dtype=float),
                global_path,
                executed,
                states,
                all_obstacles,
                dyn_cfg,
                top_png_path,
                view="top",
                global_label=global_label,
                local_label=plot_local_label,
            )

        path_out = _with_suffix(Path(args.path_out), suffix)
        path_out.parent.mkdir(parents=True, exist_ok=True)
        path_out.write_text(
            json.dumps({"executed_path": [p.tolist() for p in executed], "states": states, "metrics": metrics}, indent=2),
            encoding="utf-8",
        )
        log_path = _with_suffix(Path(args.log_out), suffix)
        _write_step_log(log_path, records)

        origin_lat = static_cfg.get("origin_lat", recovery_cfg.get("ardupilot_origin_lat"))
        origin_lon = static_cfg.get("origin_lon", recovery_cfg.get("ardupilot_origin_lon"))
        origin_alt = static_cfg.get("origin_alt", recovery_cfg.get("ardupilot_origin_alt", 0.0))
        waypoint_path = _with_suffix(Path(args.waypoint_out), suffix)
        waypoints_written = False
        if origin_lat is not None and origin_lon is not None:
            geo_pts = path_to_geo_points(executed, origin_lat, origin_lon, origin_alt)
            write_qgc_wpl(geo_pts, waypoint_path)
            waypoints_written = True

        detection_txt = "Algilanmadi"
        if metrics.get("detection_ms") is not None:
            detection_txt = f"{metrics['detection_ms']:.0f} ms"

        planner_label = plot_local_label
        local_label = f"Lokal Planlayici ({planner_label})"
        summary = "\n".join(
            [
                "Dinamik Engel Kacis Ozeti:",
                f"  Lokal Planlayici: {local_label}",
                "  Geri Donus      : Placeholder Navigasyon",
                f"  Engel Algilama  : {detection_txt}",
                f"  Lokal Kacis Suresi : {metrics['local_duration_ms']:.0f} ms",
                f"  Geri Donus Suresi : {metrics['recovery_duration_ms']:.0f} ms",
                f"  Maksimum Sapma : {metrics['max_track_error_m']:.1f} m",
                f"  Gorev Tamamlandi mi? : {'Evet' if metrics.get('completed') else 'Hayir'}",
            ]
        )
        print(f"[{algo_choice.upper()}] Dinamik kacis simulasyonu tamamlandi.")
        status_txt = "BASARILI" if metrics.get("completed") else "BASARISIZ"
        print(f"Kacis sonucu: {status_txt}")
        print(f"PNG kaydedildi -> {png_path}")
        if top_png_path:
            print(f"Top PNG kaydedildi -> {top_png_path}")
        print(f"Yol JSON kaydedildi -> {path_out}")
        print(f"Dinamik log kaydedildi -> {log_path}")
        if waypoints_written:
            print(f"Waypoints kaydedildi -> {waypoint_path}")
        else:
            print("Waypoints olusturulamadi (origin bilgisi eksik).")

        allow_gif = export_gif and not multi_mode
        if allow_gif:
            anim_out = (args.anim_out or "").strip()
            # Always attempt to save an animation when a path is given; if empty, fall back to PNG name with .gif
            if not anim_out:
                fallback_gif = Path(args.png_out).with_suffix(".gif")
                anim_out = str(fallback_gif)
            anim_path = _with_suffix(Path(anim_out), suffix)
            _animate_escape(
                bounds,
                global_path,
                executed,
                states,
                all_obstacles,
                dynamic_trace,
                dyn_cfg,
                anim_path,
                interval_ms=max(10, int(args.anim_interval * 0.5)),
                dt=float(args.dt),
                wingspan_m=float(args.wingspan_m),
                global_label=global_label,
                local_label=plot_local_label,
            )
            print(f"Animasyon kaydedildi -> {anim_path}")
        else:
            print("Animasyon atlandi (GIF kapali veya birden cok algoritma karsilastirma modu).")

        results_summary.append(
            {
                "algo": algo_choice,
                "label": planner_label,
                "runtime": runtime,
                "path_length": _path_length(executed),
                "node_count": int(len(executed)),
                "metrics": metrics,
                "collision": metrics.get("collision", False),
                "executed": [p.tolist() for p in executed],
            }
        )
        last_summary = summary

    if results_summary and last_summary:
        log_path = Path("log.txt")
        _update_summary_log(log_path, last_summary)
        comp_lines = [
            "Lokal Algoritma Karsilastirmasi:",
            "  Algoritma        | Sim Sure (ms) | Yol Uz. (m) | Node (adet) | Lokal Sure (ms) | Geri Donus (ms) | Tamamlandi",
            "  -----------------+---------------+------------+------------+-----------------+-----------------+-----------",
        ]
        for item in results_summary:
            metrics = item["metrics"]
            comp_lines.append(
                f"  {item['label']:<16} | {item['runtime']*1000:>12.1f} | {item['path_length']:>10.1f} | {item['node_count']:>10d} | "
                f"{metrics['local_duration_ms']:>14.0f} | {metrics['recovery_duration_ms']:>14.0f} | "
                f"{'Evet' if metrics.get('completed') else 'Hayir':>9}"
            )
        comparison_section = "\n".join(comp_lines)
        _update_summary_log(log_path, comparison_section, header="Lokal Algoritma Karsilastirmasi")

        if len(results_summary) > 1:
            comparison_png = Path(args.png_out).with_name("local_karsilastirma.png")
            dyn_obs_cfg = {}
            dyn_block = recovery_cfg.get("dynamic", {}) or {}
            if isinstance(dyn_block, dict):
                dyn_obs_cfg = dyn_block.get("obstacle", {}) or {}
            _plot_local_comparison(
                bounds,
                np.asarray(static_cfg.get("start", global_path[0]), dtype=float),
                np.asarray(static_cfg.get("goal", global_path[-1]), dtype=float),
                global_path,
                all_obstacles,
                dyn_obs_cfg,
                results_summary,
                comparison_png,
                global_label=global_label,
            )
            print(f"Lokal karsilastirma PNG kaydedildi -> {comparison_png}")


if __name__ == "__main__":
    main()
