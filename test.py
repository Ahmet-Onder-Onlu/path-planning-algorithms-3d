#!/usr/bin/env python3
"""
Dynamic obstacle timing study using the shared environment.

Workflow per user request:
1. Build the baseline PRM environment once, save it for reproducibility, and
   compute the initial (t=0) global D*Lite + B-spline plan (with kinematic checks).
2. For each requested replan time (3,5,7,9,11,13 seconds), assume the UAV follows
   the original D*Lite path up to distance = speed * t. At that time, a dynamic
   obstacle is inserted and the planner replans (D*Lite + B-spline). Each case is
   executed as an independent run from the beginning, but all share the saved env.
3. Record metrics (computation times, distances, path lengths, kinematic violations)
   and save both raw/smoothed paths plus a histogram (calc time histogram +
   distance-to-go overlay).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from path_planner.curves.b_spline import bspline_smooth
from path_planner.global_paths.dstar_lite import dstar_lite_search
from path_planner.graphs.prm import (
    build_prm,
    sample_free,
    sample_free_obstacle_biased,
)
from path_planner.utils import path_length, validate_kinematics_along_path
from run import save_environment

BASE_PARAMS = Path("examples/example_params.json")
ENV_SAVE_DIR = Path("env_save/dynamic_eval_env")
OUTPUT_DIR = Path("output_analysis")
PATH_DIR = OUTPUT_DIR / "paths"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PATH_DIR.mkdir(parents=True, exist_ok=True)
METRICS_CSV = OUTPUT_DIR / "dynamic_replan_metrics.csv"
METRICS_JSON = OUTPUT_DIR / "dynamic_replan_metrics.json"
PLOT_PATH = OUTPUT_DIR / "dynamic_replan_histogram.png"

SCENARIO_TIMES = [0, 3, 5, 7, 9, 11, 13]  # seconds since mission start


@dataclass
class EnvArtifacts:
    bounds: np.ndarray
    static_obstacles: List[Sequence[float]]
    samples: List[Tuple[float, float, float]]
    graph: Dict[int, List[int]]


def _load_params(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_environment(cfg: Dict) -> EnvArtifacts:
    bounds = np.array([[0, 10000], [0, 10000], [0, 5000]], dtype=float)
    static_obstacles = list(cfg.get("obstacles") or [])

    seed = int(cfg.get("seed") or 0)
    np.random.seed(seed)
    random.seed(seed)

    num_samples = int(cfg["num_samples"])
    mode = (cfg.get("prm_sampling_mode") or "").strip().lower()
    if not mode:
        mode = "gaussian" if bool(cfg.get("prm_obstacle_bias")) else "uniform"
    if mode in {"gaussian", "obstacle_gaussian", "obstacle-biased", "obs", "biased"} and static_obstacles:
        ratio = float(cfg.get("prm_obstacle_bias_ratio") or 0.6)
        sigma = float(cfg.get("prm_obstacle_sigma_scale") or 2.0)
        samples = sample_free_obstacle_biased(bounds, static_obstacles, num_samples, ratio, sigma)
    else:
        samples = sample_free(bounds, static_obstacles, num_samples)
    graph = build_prm(samples, k=int(cfg["k"]), obstacles=static_obstacles)
    return EnvArtifacts(bounds=bounds, static_obstacles=static_obstacles, samples=samples, graph=graph)


def _ensure_env_saved(env: EnvArtifacts, cfg: Dict) -> None:
    ENV_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    save_environment(
        ENV_SAVE_DIR,
        env.bounds,
        env.static_obstacles,
        env.samples,
        env.graph,
        graph_type="PRM",
        start=cfg["start"],
        goal=cfg["goal"],
        params_path=str(BASE_PARAMS),
    )


def _pose_along_path(path: Sequence[Sequence[float]], distance: float) -> Tuple[np.ndarray, float]:
    """Sample the nominal (static) D*Lite path at the arc-length where time=t."""
    pts = np.asarray(path, dtype=float)
    if pts.shape[0] < 2:
        raise ValueError("Path too short for sampling.")
    remaining = float(distance)
    prev_heading = None
    for i in range(1, len(pts)):
        a = pts[i - 1]
        b = pts[i]
        seg = float(np.linalg.norm(b - a))
        if seg < 1e-6:
            continue
        heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        if remaining <= seg + 1e-9:
            ratio = max(0.0, min(1.0, remaining / seg))
            point = a + ratio * (b - a)
            return point, heading
        remaining -= seg
        prev_heading = heading
    return pts[-1], (prev_heading if prev_heading is not None else 0.0)


def _bspline_path(raw_path: Optional[Sequence[Sequence[float]]], cfg: Dict, start_yaw: Optional[float]) -> Tuple[Optional[np.ndarray], float]:
    if raw_path is None or len(raw_path) < 2:
        return None, 0.0
    degree = int(cfg.get("b_spline_degree") or 3)
    num_pts = int(cfg.get("curve_num_pts") or 200)
    t0 = time.perf_counter()
    smooth = bspline_smooth(
        np.asarray(raw_path),
        degree=degree,
        num_pts=num_pts,
        r_min=cfg["r_min"],
        speed=cfg["speed"],
        max_pitch_deg=cfg["max_pitch_deg"],
        max_roll_deg=cfg["max_roll_deg"],
        max_yaw_deg=cfg["max_yaw_deg"],
        start_yaw_deg=start_yaw,
    )
    dt = time.perf_counter() - t0
    return smooth, dt


def _run_dstar_with_bspline(
    cfg: Dict,
    env: EnvArtifacts,
    start_xyz: np.ndarray,
    start_yaw_deg: float,
    dyn_obstacles: Optional[List[Sequence[float]]],
) -> Dict:
    obstacles = list(env.static_obstacles)
    if dyn_obstacles:
        obstacles.extend(list(dyn_obstacles))

    graph = build_prm(env.samples, k=int(cfg["k"]), obstacles=obstacles)

    t0 = time.perf_counter()
    raw_path, stats = dstar_lite_search(
        graph,
        env.samples,
        start=start_xyz,
        goal=np.asarray(cfg["goal"], dtype=float),
        obstacles=obstacles,
        max_pitch_deg=cfg["max_pitch_deg"],
        r_min=cfg["r_min"],
        speed=cfg["speed"],
        max_roll_deg=cfg["max_roll_deg"],
        max_yaw_deg=cfg["max_yaw_deg"],
        start_yaw_deg=start_yaw_deg,
    )
    runtime = time.perf_counter() - t0
    dstar_time = float(stats.get("time", runtime) if stats else runtime)
    smooth_path, smooth_time = _bspline_path(raw_path, cfg, start_yaw_deg)
    total_time = dstar_time + smooth_time

    raw_len = float(path_length(raw_path)) if raw_path else float("nan")
    smooth_len = float(path_length(smooth_path)) if smooth_path is not None else float("nan")

    raw_seq = list(raw_path) if raw_path is not None else []
    smooth_seq = smooth_path.tolist() if smooth_path is not None else []
    kin_raw = validate_kinematics_along_path(raw_seq, cfg)
    kin_smooth = validate_kinematics_along_path(smooth_seq, cfg)

    return {
        "raw_path": raw_path,
        "smooth_path": smooth_path,
        "raw_time_s": dstar_time,
        "smooth_time_s": smooth_time,
        "total_time_s": total_time,
        "raw_length_m": raw_len,
        "smooth_length_m": smooth_len,
        "kin_raw": kin_raw,
        "kin_smooth": kin_smooth,
        "obstacles": obstacles,
    }


def _save_path_arrays(time_s: float, raw, smooth) -> None:
    stem = f"scenario_t{int(time_s):02d}"
    if raw is not None:
        np.save(PATH_DIR / f"{stem}_raw.npy", np.asarray(raw, dtype=float))
    if smooth is not None:
        np.save(PATH_DIR / f"{stem}_smooth.npy", np.asarray(smooth, dtype=float))


def _write_metrics(records: List[Dict]) -> None:
    header = "time_s,calc_time_s,dstar_time_s,bspline_time_s,target_distance_m,raw_length_m,smooth_length_m,kin_raw_violations,kin_smooth_violations,success\n"
    with METRICS_CSV.open("w", encoding="utf-8") as f:
        f.write(header)
        for rec in records:
            kin_raw = sum(len(v) for v in rec.get("kin_raw", {}).get("violations", {}).values())
            kin_smooth = sum(len(v) for v in rec.get("kin_smooth", {}).get("violations", {}).values())
            f.write(
                "{time_s:.2f},{total_time_s:.4f},{raw_time_s:.4f},{smooth_time_s:.4f},{goal_dist_m:.2f},{raw_length_m:.2f},{smooth_length_m:.2f},{kin_raw},{kin_smooth},{success}\n".format(
                    time_s=rec["time_s"],
                    total_time_s=rec["total_time_s"],
                    raw_time_s=rec["raw_time_s"],
                    smooth_time_s=rec["smooth_time_s"],
                    goal_dist_m=rec["target_distance_m"],
                    raw_length_m=rec["raw_length_m"],
                    smooth_length_m=rec["smooth_length_m"],
                    kin_raw=kin_raw,
                    kin_smooth=kin_smooth,
                    success=rec["success"],
                )
            )
    with METRICS_JSON.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def _plot_histogram(records: List[Dict]) -> None:
    times = [rec["time_s"] for rec in records]
    total_times = [rec["total_time_s"] for rec in records]
    distances = [rec["target_distance_m"] for rec in records]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    bars = ax1.bar(times, total_times, width=0.8, color="#4c72b0", alpha=0.85)
    ax1.set_xlabel("Time since start (s)")
    ax1.set_ylabel("Total computation time (s)")
    ax1.set_title("D*Lite + B-spline replan times vs. dynamic-event time")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, t_val, rec in zip(bars, total_times, records):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            t_val,
            f"{t_val:.3f}s\n(D* {rec['raw_time_s']:.3f}s)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax2 = ax1.twinx()
    ax2.plot(times, distances, color="red", linewidth=2.0, marker="o")
    ax2.set_ylabel("Distance to goal (m)", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.spines["right"].set_color("red")

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = _load_params(BASE_PARAMS)
    env = _build_environment(cfg)
    _ensure_env_saved(env, cfg)

    # Initial plan (t=0) with static obstacles
    base_start = np.asarray(cfg["start"], dtype=float)
    base_yaw = float(cfg.get("start_yaw_deg") or 0.0)
    base_result = _run_dstar_with_bspline(cfg, env, base_start, base_yaw, dyn_obstacles=None)
    base_path = base_result["raw_path"]
    if base_path is None or len(base_path) < 2:
        raise RuntimeError("Initial D*Lite plan failed; aborting scenarios.")
    _save_path_arrays(0.0, base_result["raw_path"], base_result["smooth_path"])

    goal = np.asarray(cfg["goal"], dtype=float)
    records: List[Dict] = []

    def _record(time_s: float, result: Dict, start_xyz: np.ndarray) -> None:
        records.append(
            {
                "time_s": float(time_s),
                "raw_time_s": result["raw_time_s"],
                "smooth_time_s": result["smooth_time_s"],
                "total_time_s": result["total_time_s"],
                "raw_length_m": result["raw_length_m"],
                "smooth_length_m": result["smooth_length_m"],
                "target_distance_m": float(np.linalg.norm(goal - start_xyz)),
                "success": bool(result["raw_path"] and len(result["raw_path"]) >= 2),
                "kin_raw": result["kin_raw"],
                "kin_smooth": result["kin_smooth"],
            }
        )

    _record(0.0, base_result, base_start)

    # Replan scenarios
    dyn_template = cfg.get("dynamic_obstacles") or []
    if not dyn_template or "data" not in dyn_template[0]:
        raise RuntimeError("Missing dynamic obstacle template in params JSON.")
    dyn_data = list(dyn_template[0]["data"])

    for t_sec in [ts for ts in SCENARIO_TIMES if ts > 0]:
        travel = float(cfg["speed"]) * float(t_sec)
        current_xyz, current_yaw = _pose_along_path(base_path, travel)
        dyn_obstacles = [{"time": t_sec, "data": dyn_data}]
        result = _run_dstar_with_bspline(cfg, env, current_xyz, current_yaw, [dyn_data])
        _save_path_arrays(float(t_sec), result["raw_path"], result["smooth_path"])
        _record(float(t_sec), result, current_xyz)
        print(
            f"Scenario t={t_sec:02d}s | total={result['total_time_s']:.3f}s "
            f"(D*={result['raw_time_s']:.3f}s, B-spline={result['smooth_time_s']:.3f}s) "
            f"| smooth_len={result['smooth_length_m']:.1f} m"
        )

    _write_metrics(records)
    _plot_histogram(records)
    print(f"\nEnvironment saved to: {ENV_SAVE_DIR}")
    print(f"Metrics CSV: {METRICS_CSV}")
    print(f"Metrics JSON: {METRICS_JSON}")
    print(f"Histogram: {PLOT_PATH}")
    print(f"Per-scenario paths: {PATH_DIR}/scenario_tXX_raw.npy & ..._smooth.npy")


if __name__ == "__main__":
    main()
