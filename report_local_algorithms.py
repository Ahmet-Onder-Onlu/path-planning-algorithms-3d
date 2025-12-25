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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def main() -> None:
    cfg_path = Path("examples/recovery_config.json")
    static_path = Path("examples/static_params.json")
    global_path_json = Path("global_output/dstarlite_path.json")

    recovery_cfg = sim._load_json(cfg_path)
    static_cfg = sim._load_json(static_path)
    global_path = sim._load_path(global_path_json)
    all_obstacles = sim._load_static_obstacles(static_cfg)
    corridor_half_width = sim._corridor_half_width(static_cfg)

    local_cfg = recovery_cfg.get("local_avoidance", {}) or {}
    algo_list = _algorithms_from_config(local_cfg)

    results = []
    for algo_choice in algo_list:
        per_local = copy.deepcopy(local_cfg)
        per_local["algorithm"] = algo_choice
        overrides = {"local_avoidance": per_local}
        pipeline = IntegratedUAVNavigationPipeline(
            global_path=global_path,
            config_file=str(cfg_path),
            config_overrides=overrides,
            corridor_half_width_m=corridor_half_width,
        )

        executed, states, _, metrics, _ = sim._run_simulation(
            pipeline,
            global_path,
            all_obstacles,
            dt=1.0,
            max_steps=600,
            cruise_speed=float(recovery_cfg.get("pipeline", {}).get("cruise_speed", 50.0)),
        )

        path_len = sim._path_length(executed)
        label = _pretty_label(algo_choice, pipeline.local_algo)
        results.append(
            {
                "algo": algo_choice,
                "label": label,
                "local_time": metrics["local_duration_s"],
                "path_len": path_len,
                "completed": bool(metrics.get("completed", False)),
                "executed": [p.tolist() for p in executed],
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

    traj_path = _plot_overlay(global_path, all_obstacles, recovery_cfg.get("dynamic", {}).get("obstacle", {}) or {}, results)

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
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
