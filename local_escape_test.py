#!/usr/bin/env python3
"""
Evaluate local escape planners (CAPF / adaptive DWA) for dynamic events.

Each scenario:
    1. Load the shared environment (env_save/dynamic_eval_env by default)
    2. Compute the nominal D*Lite path as the reference/global trajectory
    3. Sample the UAV pose at t seconds (distance = speed * t) along the path
    4. Insert the requested dynamic obstacle and run the selected local planner
       to reach a rejoin point on the nominal path located horizon meters
       ahead of the sampled pose.
    5. Record computation time, path length, and target distance metrics.

Outputs are written under output_analysis/local_escape/.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from path_planner.local_planner import plan_local_path
from path_planner.global_paths.dstar_lite import dstar_lite_search
from path_planner.graphs.prm import build_prm, sample_free, sample_free_obstacle_biased
from path_planner.utils import path_length
from run import load_environment, save_environment


BASE_PARAMS = Path("examples/example_params.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local escape planner evaluation")
    p.add_argument("--params", default="examples/example_params.json", help="Parameter JSON (baseline config)")
    p.add_argument("--env", default="env_save/dynamic_eval_env", help="Environment directory to reuse")
    p.add_argument("--algorithms", default="capf,adaptive_dwa", help="Comma-separated list of local planners to test")
    p.add_argument(
        "--times",
        default="0,3,5,7,9,11,13",
        help="Comma-separated seconds since start at which replans are triggered",
    )
    p.add_argument(
        "--rejoin_distance",
        type=float,
        default=2000.0,
        help="Distance (m) ahead on the nominal path to rejoin after the escape",
    )
    p.add_argument(
        "--dynamic-data",
        type=float,
        nargs="+",
        help="Override dynamic obstacle data [x y z radius height ...], default comes from params JSON",
    )
    p.add_argument(
        "--output",
        default="output_analysis/local_escape",
        help="Directory where metrics and paths will be written",
    )
    return p.parse_args()


def load_params(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_environment(cfg: Dict, env_dir: Path) -> Dict:
    if env_dir.exists():
        return load_environment(str(env_dir))
    env_dir.mkdir(parents=True, exist_ok=True)
    env = build_environment(cfg)
    save_environment(
        str(env_dir),
        env["bounds"],
        env["obstacles"],
        env["samples"],
        env["graph"],
        env["graph_type"],
        cfg["start"],
        cfg["goal"],
        str(BASE_PARAMS),
    )
    return env


def build_environment(cfg: Dict) -> Dict:
    bounds = np.array([[0, 10000], [0, 10000], [0, 5000]], dtype=float)
    obstacles = list(cfg.get("obstacles") or [])
    num_samples = int(cfg["num_samples"])
    mode = (cfg.get("prm_sampling_mode") or "").lower()
    if not mode:
        mode = "gaussian" if cfg.get("prm_obstacle_bias") else "uniform"
    np.random.seed(int(cfg.get("seed") or 0))
    if mode in {"gaussian", "obstacle_gaussian", "obstacle-biased", "biased"} and obstacles:
        ratio = float(cfg.get("prm_obstacle_bias_ratio") or 0.6)
        sigma = float(cfg.get("prm_obstacle_sigma_scale") or 2.0)
        samples = sample_free_obstacle_biased(bounds, obstacles, num_samples, ratio, sigma)
        graph_type = "PRM-obs-biased"
    else:
        samples = sample_free(bounds, obstacles, num_samples)
        graph_type = "PRM-uniform"
    graph = build_prm(samples, k=int(cfg["k"]), obstacles=obstacles)
    return {"bounds": bounds, "obstacles": obstacles, "samples": samples, "graph": graph, "graph_type": graph_type}


def sample_pose(path: Sequence[Sequence[float]], distance: float) -> Tuple[np.ndarray, float]:
    pts = np.asarray(path, dtype=float)
    if len(pts) < 2:
        raise ValueError("Path must have at least two waypoints")
    remaining = float(distance)
    prev_heading = heading_xy(pts[0], pts[1])
    for i in range(1, len(pts)):
        seg = float(np.linalg.norm(pts[i] - pts[i - 1]))
        if seg < 1e-6:
            continue
        heading = heading_xy(pts[i - 1], pts[i])
        if remaining <= seg:
            ratio = max(0.0, min(1.0, remaining / seg))
            point = pts[i - 1] + ratio * (pts[i] - pts[i - 1])
            return point, math.degrees(heading)
        remaining -= seg
        prev_heading = heading
    return pts[-1], math.degrees(prev_heading)


def heading_xy(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def select_rejoin_point(path: Sequence[Sequence[float]], start_dist: float, horizon: float) -> np.ndarray:
    target_dist = start_dist + horizon
    return sample_pose(path, target_dist)[0]


def main():
    args = parse_args()
    global BASE_PARAMS
    BASE_PARAMS = Path(args.params)
    cfg = load_params(BASE_PARAMS)
    env_dir = Path(args.env)
    env = ensure_environment(cfg, env_dir)
    bounds = env["bounds"]
    samples = env["samples"]
    graph = env["graph"]
    obstacles = env["obstacles"]

    start = np.asarray(cfg["start"], dtype=float)
    goal = np.asarray(cfg["goal"], dtype=float)
    baseline_path, _ = dstar_lite_search(
        graph,
        samples,
        start=start,
        goal=goal,
        obstacles=obstacles,
        max_pitch_deg=cfg["max_pitch_deg"],
        r_min=cfg["r_min"],
        speed=cfg["speed"],
        max_roll_deg=cfg["max_roll_deg"],
        max_yaw_deg=cfg["max_yaw_deg"],
        start_yaw_deg=cfg.get("start_yaw_deg"),
    )
    if baseline_path is None or len(baseline_path) < 2:
        raise RuntimeError("Baseline D*Lite path could not be computed.")
    baseline_len = path_length(baseline_path)

    dyn_entry = cfg.get("dynamic_obstacles") or []
    if args.dynamic_data:
        dyn_data = list(args.dynamic_data)
    elif dyn_entry:
        dyn_data = list(dyn_entry[0].get("data"))
    else:
        raise RuntimeError("No dynamic obstacle data available.")

    algos = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    times = [float(t.strip()) for t in args.times.split(",") if t.strip()]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    path_dir = out_dir / "paths"
    path_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    speed = float(cfg.get("simulation_speed_override") or cfg.get("speed") or 50.0)
    for algo in algos:
        algo_slug = algo.replace(" ", "_")
        algo_dir = path_dir / algo_slug
        algo_dir.mkdir(parents=True, exist_ok=True)
        for t in times:
            travel = max(0.0, speed * t)
            start_pose, yaw_deg = sample_pose(baseline_path, travel)
            rejoin = select_rejoin_point(baseline_path, travel, args.rejoin_distance)
            combined_obs = list(obstacles) + [dyn_data]
            params = dict(cfg)
            params["current_yaw_deg"] = yaw_deg
            params["current_speed"] = speed
            params["local_subtargets"] = [rejoin.tolist(), goal.tolist()]
            start_tuple = tuple(start_pose.tolist())
            target_tuple = tuple(rejoin.tolist())

            t0 = time.perf_counter()
            path, _ = plan_local_path(algo, start_tuple, target_tuple, bounds, combined_obs, params)
            duration = time.perf_counter() - t0
            success = path is not None and len(path or []) >= 2
            path_len = path_length(path) if success else float("nan")
            target_dist = float(np.linalg.norm(goal - start_pose))

            if success:
                np.save(algo_dir / f"{algo_slug}_t{int(t):02d}.npy", np.asarray(path, dtype=float))

            records.append(
                {
                    "algorithm": algo,
                    "time_s": t,
                    "calc_time_s": duration,
                    "path_length_m": path_len,
                    "target_distance_m": target_dist,
                    "success": success,
                }
            )
            status = "OK" if success else "FAIL"
            print(f"[{algo}] t={t:.0f}s -> {status} time={duration:.3f}s path_len={path_len:.1f}")

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("algorithm,time_s,calc_time_s,path_length_m,target_distance_m,success\n")
        for rec in records:
            f.write(
                "{algorithm},{time_s:.2f},{calc_time_s:.4f},{path_length_m:.2f},{target_distance_m:.2f},{success}\n".format(
                    **rec
                )
            )
    json_path = out_dir / "metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"Saved metrics to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
