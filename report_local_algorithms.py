#!/usr/bin/env python3
"""
Lokal kaçış algoritmaları performans karşılaştırmaları.

- recovery_config.json ve statik/global dosyalarını kullanarak her algoritmayı çalıştırır.
- Lokal çalışma süresi (s) ve toplam yol uzunluğunu (m) toplar, tamamlanma durumunu işaretler.
- Türkçe etiketli bar+çizgi grafiği üretir ve kaçış yollarını global rota, dinamik/ statik engellerle birlikte üst üste çizer.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
import numpy as np

import simulate_dynamic_escape as sim
from path_planner.integration_example import IntegratedUAVNavigationPipeline


def _algorithms_from_config(local_cfg: Dict[str, Any]) -> List[str]:
    known = [
        "ctga",
        "ctga_apf",
        "ctga-apf",
        "ctgaapf",
        "apf_sa",
        "apfsa",
        "swarm_apf",
        "swarm-apf",
        "swarmapf",
        "qvo",
        "capf",
        "ssadwa",
    ]
    algos: List[str] = []
    algo_cfg = str(local_cfg.get("algorithm", "")).lower()
    for cand in known:
        if cand in local_cfg or algo_cfg == cand:
            algos.append(cand)
    for base in ("ctga", "ctga_apf"):
        if base not in algos:
            algos.append(base)
    return algos


def _pretty_label(algo: str, base_algo: str | None = None) -> str:
    algo_l = algo.lower()
    if algo_l == "ctga":
        return "CTGA (Tangent Kaçış + L1)"
    if algo_l in ("ctga_apf", "ctga-apf", "ctgaapf"):
        return "CTGA-APF (Faz Kilitli)"
    if algo_l in ("apf_sa", "apfsa"):
        return "APF-SA (Simüle Tavlama)"
    if algo_l in ("swarm_apf", "swarm-apf", "swarmapf"):
        return "Swarm-APF (Sürü İtici-Çekici)"
    if algo_l == "qvo":
        return "Quaternion VO (3B Çarpışma Kaçış)"
    if algo_l == "capf":
        return "CAPF (Cauchy Potansiyel)"
    if algo_l == "ssadwa":
        return "SSADWA (CPA + Dinamik Pencere)"
    return algo.upper()


def _plot_overlay(global_path: List[np.ndarray], obstacles: List[Any], dyn_cfg: Dict[str, Any], results: List[Dict[str, Any]]) -> Path:
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#fdfdfd")
    g = np.asarray(global_path, dtype=float)[:, :2]
    ax.plot(g[:, 0], g[:, 1], "--", color="#616161", linewidth=1.6, label="Global Yol")

    if dyn_cfg:
        center = np.asarray(dyn_cfg.get("position_enu", [0.0, 0.0, 0.0]), dtype=float)
        radius = float(dyn_cfg.get("radius_m", 0.0))
        if radius > 0.0:
            circ = plt.Circle((center[0], center[1]), radius, fill=False, edgecolor="#1b1b1b", linewidth=1.8, linestyle="-", label="Dinamik Engel")
            ax.add_patch(circ)
    sim._draw_static_topdown(ax, obstacles)

    for idx, res in enumerate(results):
        exe = res.get("executed") or []
        if not exe or len(exe) < 2:
            continue
        exe_arr = np.asarray(exe, dtype=float)[:, :2]
        lbl = res.get("label", res.get("algo", f"algo-{idx}"))
        ax.plot(exe_arr[:, 0], exe_arr[:, 1], color=colors(idx % 10), linewidth=2.1, alpha=0.9, label=lbl)
        ax.scatter(exe_arr[-1, 0], exe_arr[-1, 1], color=colors(idx % 10), s=18)

    ax.set_xlabel("Doğu (m)")
    ax.set_ylabel("Kuzey (m)")
    ax.set_title("Lokal Kaçış Yolları (Top-Down)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    out_path = Path("local_output/algoritma_yollari.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_side_overlay(
    global_path: List[np.ndarray],
    obstacles: List[Any],
    dyn_cfg: Dict[str, Any],
    results: List[Dict[str, Any]],
    bounds: List[List[float]] | None = None,
) -> Path:
    colors = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f7fbff")

    g = np.asarray(global_path, dtype=float)
    ax.plot(g[:, 0], g[:, 1], g[:, 2], linestyle=(0, (4, 2)), color="#424242", linewidth=2.0, label="Global Yol")
    sim._draw_obstacles(ax, obstacles, color="#90caf9")

    orbit_plotted = False
    if dyn_cfg:
        center = np.asarray(dyn_cfg.get("position_enu", [0.0, 0.0, 0.0]), dtype=float)
        radius = float(dyn_cfg.get("radius_m", 0.0))
        height = float(dyn_cfg.get("height_m", 0.0))
        motion_cfg = dyn_cfg.get("motion") or {}
        draw_center = center.copy()
        if isinstance(motion_cfg, dict):
            motion_type = str(motion_cfg.get("type", "")).lower()
            if motion_type == "circular":
                orbit_center = np.asarray(motion_cfg.get("center_enu", center.tolist()), dtype=float).reshape(-1)
                if orbit_center.size < 3:
                    orbit_center = np.pad(orbit_center, (0, 3 - orbit_center.size), constant_values=0.0)
                orbit_radius = float(motion_cfg.get("radius_m", 0.0))
                if orbit_radius > 1e-3:
                    theta = np.linspace(0, 2 * np.pi, 240)
                    cx = orbit_center[0] + orbit_radius * np.cos(theta)
                    cy = orbit_center[1] + orbit_radius * np.sin(theta)
                    ax.plot(
                        cx,
                        cy,
                        np.full_like(cx, orbit_center[2]),
                        color="#1b1b1b",
                        linestyle=(0, (4, 4)),
                        linewidth=1.6,
                        alpha=0.9,
                        label="Dinamik Engel Yolu",
                    )
                    orbit_plotted = True
                    phase = np.deg2rad(float(motion_cfg.get("phase_deg", 0.0)))
                    draw_center = np.array(
                        [
                            orbit_center[0] + orbit_radius * np.cos(phase),
                            orbit_center[1] + orbit_radius * np.sin(phase),
                            orbit_center[2],
                        ],
                        dtype=float,
                    )
        if radius > 0.0:
            sim._draw_dynamic_cylinder(ax, draw_center[:2], radius, draw_center[2], max(height, 0.0), color="#0d47a1")

    for idx, res in enumerate(results):
        exe = res.get("executed") or []
        if not exe or len(exe) < 2:
            continue
        exe_arr = np.asarray(exe, dtype=float)
        lbl = res.get("label", res.get("algo", f"algo-{idx}"))
        ax.plot(exe_arr[:, 0], exe_arr[:, 1], exe_arr[:, 2], color=colors(idx % 10), linewidth=2.1, alpha=0.9, label=lbl)
        ax.scatter(exe_arr[-1, 0], exe_arr[-1, 1], exe_arr[-1, 2], color=colors(idx % 10), s=24)

    if bounds and len(bounds) >= 3:
        ax.set_xlim(bounds[0])
        ax.set_ylim(bounds[1])
        ax.set_zlim(bounds[2])

    ax.set_xlabel("Dogu (m)")
    ax.set_ylabel("Kuzey (m)")
    ax.set_zlabel("Yukseklik (m)")
    ax.set_title("Lokal Kacis Yollari (Yan 3B Gorunum)")
    ax.view_init(elev=18, azim=-85)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    out_path = Path("local_output/algoritma_yollari_side3d.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _save_topdown_gif(
    bounds,
    global_path: List[np.ndarray],
    executed: List[np.ndarray],
    states: List[str],
    static_obstacles: List[Any],
    dynamic_trace: List[Any],
    dynamic_cfg: Dict[str, Any],
    out_path: Path,
    *,
    interval_ms: int,
    dt: float,
    wingspan_m: float,
    algo_label: str,
    radar_m: float = 1000.0,
    safety_m: float = 1200.0,
    min_r_m: float | None = None,
    v_min_mps: float | None = None,
    phi_max_deg: float | None = None,
) -> str:
    imageio = None
    pillow_image = None
    try:
        import imageio.v2 as imageio  # type: ignore
    except Exception:
        try:
            from PIL import Image as pillow_image  # type: ignore
        except Exception as exc:
            print(f"[warn] GIF icin imageio/Pillow yuklenemedi: {exc}")
            return ""

    if not executed or len(executed) < 2:
        return ""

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

    state_frames: List[str] = []
    if states:
        for idx in range(len(uav_xy)):
            if idx == 0:
                state_frames.append(str(states[0]).lower())
            else:
                state_frames.append(str(states[min(idx - 1, len(states) - 1)]).lower())
    else:
        state_frames = ["normal"] * len(uav_xy)

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.set_facecolor("#fdfdfd")
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_xlabel("Doğu (m)")
    ax.set_ylabel("Kuzey (m)")
    ax.ticklabel_format(useOffset=False)
    ax.set_title("Dinamik Engel Kaçış Animasyonu")
    sim._draw_static_topdown(ax, static_obstacles)
    g = np.asarray(global_path, dtype=float)[:, :2]
    goal_xy = g[-1]
    ax.plot(g[:, 0], g[:, 1], linestyle="--", color="#424242", linewidth=1.2, label="Global Yol")
    ax.scatter([uav_xy[0, 0]], [uav_xy[0, 1]], c="#00695c", s=35, label="Başlangıç")
    ax.scatter([goal_xy[0]], [goal_xy[1]], c="#6a1b9a", s=50, label="Hedef")
    trail, = ax.plot([], [], color="#2196f3", linewidth=2.2, label="Takip")
    plane = ax.scatter([], [], c="#1e88e5", s=max(12.0, 0.12 * wingspan_m), zorder=5)
    dyn_patch = None
    if dyn_xy is not None and dyn_xy.size > 0 and dyn_radius > 0.0:
        dyn_patch = plt.Circle(dyn_xy[0], dyn_radius, fill=False, edgecolor="#212121", linewidth=1.5, linestyle="-")
        ax.add_patch(dyn_patch)
    info_txt = ax.text(
        0.02,
        0.97,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        color="#212121",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#bdbdbd", alpha=0.9),
    )
    fig.subplots_adjust(top=0.93, left=0.08, right=0.98, bottom=0.08)

    state_colors = {"normal": "#1e88e5", "local_avoidance": "#d32f2f", "recovery": "#2e7d32"}
    local_start_idx = None
    rejoin_idx = None
    for idx, st in enumerate(state_frames):
        if st == "local_avoidance" and local_start_idx is None:
            local_start_idx = idx
        if st == "normal" and local_start_idx is not None and rejoin_idx is None and idx > local_start_idx:
            rejoin_idx = idx

    frames = []
    step = max(1, int(len(uav_xy) / 180))  # cap frames to ~180
    for idx in range(0, len(uav_xy), step):
        trail.set_data(uav_xy[: idx + 1, 0], uav_xy[: idx + 1, 1])
        trail.set_color(state_colors.get(state_frames[idx], "#1e88e5"))
        plane.set_offsets(uav_xy[idx: idx + 1])
        color = state_colors.get(state_frames[idx], "#1e88e5")
        plane.set_color(color)
        if dyn_patch is not None and dyn_xy is not None:
            dyn_idx = min(idx, len(dyn_xy) - 1)
            dyn_patch.center = dyn_xy[dyn_idx]
        min_r_txt = ""
        if min_r_m is not None:
            vtxt = f", vmin={v_min_mps:.0f} m/s" if v_min_mps is not None else ""
            ptxt = f", φmax={phi_max_deg:.0f}°" if phi_max_deg is not None else ""
            min_r_txt = f" | Min R: {min_r_m:.0f} m{vtxt}{ptxt}"
        info_txt.set_text(
            f"Algoritma: {algo_label}\nAlgılama: {radar_m:.0f} m{min_r_txt}\n"
            f"t={idx*dt:4.0f} s | Durum: {state_frames[idx]}"
        )
        if local_start_idx is not None and idx >= local_start_idx:
            ax.scatter(
                [uav_xy[local_start_idx, 0]],
                [uav_xy[local_start_idx, 1]],
                c="#d32f2f",
                s=26,
                marker="x",
                zorder=6,
            )
        if rejoin_idx is not None and idx >= rejoin_idx:
            ax.scatter(
                [uav_xy[rejoin_idx, 0]],
                [uav_xy[rejoin_idx, 1]],
                c="#1e88e5",
                s=26,
                marker="D",
                zorder=6,
            )
        fig.canvas.draw()
        img = np.asarray(fig.canvas.renderer.buffer_rgba())
        frames.append(img[:, :, :3].copy())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if imageio is not None:
        try:
            imageio.mimsave(out_path, frames, duration=interval_ms / 1000.0)
        except Exception as exc:
            print(f"[warn] GIF kaydedilemedi ({out_path}): {exc}")
            out_path = Path("")
    else:
        try:
            imgs = [pillow_image.fromarray(f) for f in frames]  # type: ignore[arg-type]
            imgs[0].save(out_path, save_all=True, append_images=imgs[1:], optimize=False, duration=interval_ms, loop=0)
        except Exception as exc:
            print(f"[warn] GIF kaydedilemedi ({out_path}) [Pillow]: {exc}")
            out_path = Path("")
    plt.close(fig)
    return str(out_path) if out_path else ""


def main() -> None:
    cfg_path = Path("examples/recovery_config.json")
    static_path = Path("examples/static_params.json")
    global_path_json = Path("global_output/dstarlite_path.json")

    recovery_cfg = sim._load_json(cfg_path)
    static_cfg = sim._load_json(static_path)
    global_path = sim._load_path(global_path_json)
    all_obstacles = sim._load_static_obstacles(static_cfg)
    corridor_half_width = sim._corridor_half_width(static_cfg)
    bounds = static_cfg.get("map_bounds") or [[0.0, 10000.0], [0.0, 10000.0], [0.0, 5000.0]]
    wingspan_m = float(static_cfg.get("wing_span_m") or static_cfg.get("kanat_acikligi_m") or 12.0)
    dt = 1.0
    v_min_mps = float(static_cfg.get("speed", 0.0))
    phi_max_deg = float(static_cfg.get("max_roll_deg", 0.0))
    min_r_m = None
    if v_min_mps > 0.0 and phi_max_deg > 0.0:
        try:
            min_r_m = (v_min_mps**2) / (9.81 * math.tan(math.radians(phi_max_deg)))
        except Exception:
            min_r_m = None

    local_cfg = recovery_cfg.get("local_avoidance", {}) or {}
    algo_list = _algorithms_from_config(local_cfg)

    results = []
    for algo_choice in algo_list:
        per_local = copy.deepcopy(local_cfg)
        per_local["algorithm"] = algo_choice
        overrides = {"local_avoidance": per_local}
        print(f"[info] {algo_choice.upper()} simulasyonu basliyor...")
        pipeline = IntegratedUAVNavigationPipeline(
            global_path=global_path,
            config_file=str(cfg_path),
            config_overrides=overrides,
            corridor_half_width_m=corridor_half_width,
        )

        label = _pretty_label(algo_choice, pipeline.local_algo)
        if algo_choice.lower() == "ssadwa":
            print("[warn] SSADWA algoritmasi raporda atlandi (stabilite problemi).")
            continue

        dyn_cfg = pipeline.dynamic_cfg.get("obstacle", {}) if pipeline.dynamic_cfg else {}
        try:
            executed, states, _, metrics, extra = sim._run_simulation(
                pipeline,
                global_path,
                all_obstacles,
                dt=dt,
                max_steps=600,
                cruise_speed=float(recovery_cfg.get("pipeline", {}).get("cruise_speed", 50.0)),
            )
            dynamic_trace = (extra or {}).get("dynamic_trace")
        except Exception as exc:
            print(f"[warn] {algo_choice.upper()} simulasyonu hata verdi: {exc}")
            results.append(
                {
                    "algo": algo_choice,
                    "label": label,
                    "local_time": 0.0,
                    "path_len": 0.0,
                    "completed": False,
                    "executed": [],
                    "gif": "",
                    "error": str(exc),
                }
            )
            continue

        path_len = sim._path_length(executed)
        print(f"[info] {algo_choice.upper()} icin yol uzunlugu={path_len:.1f}, node={len(executed)}")

        gif_path = _save_topdown_gif(
            bounds,
            global_path,
            executed,
            states,
            all_obstacles,
            dynamic_trace or [],
            dyn_cfg,
            Path("local_output") / f"anim_{algo_choice}.gif",
            interval_ms=120,
            dt=dt,
            wingspan_m=wingspan_m,
            algo_label=label,
            radar_m=1000.0,
            safety_m=200.0,
            min_r_m=min_r_m,
            v_min_mps=v_min_mps,
            phi_max_deg=phi_max_deg,
        )
        if gif_path:
            print(f"[info] {algo_choice.upper()} animasyon kaydedildi -> {gif_path}")

        results.append(
            {
                "algo": algo_choice,
                "label": label,
                "local_time": metrics["local_duration_s"],
                "path_len": path_len,
                "completed": bool(metrics.get("completed", False)),
                "executed": [p.tolist() for p in executed],
                "gif": gif_path,
            }
        )

    labels = [r["label"] for r in results]
    local_times = [r["local_time"] for r in results]
    path_lengths = [r["path_len"] for r in results]

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(x, local_times, color="#42a5f5", alpha=0.85, label="Lokal Çalışma Süresi (s)")
    ax1.set_ylabel("Süre (s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_title("Lokal Kaçış Algoritmaları Performans Karşılaştırmaları")
    ax1.grid(axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, path_lengths, color="#ef6c00", marker="o", linewidth=2, label="Toplam Yol Uzunluğu (m)")
    ax2.set_ylabel("Yol Uzunluğu (m)")

    lines, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels1 + labels2, loc="upper left")

    for idx, r in enumerate(results):
        status = "Tamamlandı" if r["completed"] else "Tamamlanamadı"
        ax1.text(x[idx], local_times[idx] + max(local_times) * 0.03, status, ha="center", va="bottom", fontsize=9)

    perf_path = Path("local_output/algoritma_karsilastirma.png")
    perf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(perf_path, dpi=180)
    plt.close(fig)

    print("[info] Top-down ve yan gorunumler olusturuluyor...")
    traj_path = _plot_overlay(global_path, all_obstacles, recovery_cfg.get("dynamic", {}).get("obstacle", {}) or {}, results)
    side_path = _plot_side_overlay(
        global_path,
        all_obstacles,
        recovery_cfg.get("dynamic", {}).get("obstacle", {}) or {},
        results,
        bounds=bounds,
    )

    summary = {
        "algoritmalar": results,
        "dinamik_kisitlar": {
            "algilama_menzili_m": recovery_cfg.get("dynamic", {}).get("detection_range_m"),
            "guvenlik_yaricapi_m": recovery_cfg.get("dynamic", {}).get("safety_radius_m"),
        },
        "kinematik_kisitlar": {
            "seyir_hizi_mps": recovery_cfg.get("pipeline", {}).get("cruise_speed"),
            "maks_bank_deg": recovery_cfg.get("pipeline", {}).get("max_roll_deg"),
        },
        "cikti_grafik": str(perf_path),
        "cikti_yollar": str(traj_path),
        "cikti_yan3b": str(side_path),
        "gifler": {r["algo"]: r["gif"] for r in results},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
