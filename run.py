#!/usr/bin/env python3
"""
UAV Path Planning System
Kinematic-constrained path planning for UAVs in 3D environments.
Uses PRM (Probabilistic Roadmap) and A* family algorithms.
"""
import argparse
import time
import numpy as np
import json
import os
from path_planner.graphs.prm import build_prm, sample_free, sample_free_obstacle_biased
from path_planner.graphs.grid_graph import build_grid
from path_planner.graphs.octree import build_octree_graph

from path_planner.global_paths.astar_kinematic import astar_search
from path_planner.global_paths.dijkstra import dijkstra_search
from path_planner.global_paths.theta_star import theta_star_search
from path_planner.global_paths.lazy_theta_star import lazy_theta_star_search
from path_planner.global_paths.dstar_lite import dstar_lite_search
from path_planner.global_paths.dubins_a_star import dubins_astar_search

# curve algorithms
from path_planner.curves.b_spline import bspline_smooth
from path_planner.curves.bezier import bezier_smooth
from path_planner.curves.dubins import dubins_smooth
from path_planner.curves.euler_spiral import euler_spiral_smooth
from path_planner.visualize import plot_3d_scene
from path_planner.local_planner import plan_local_path
from path_planner.integration.local_context import LocalPlannerContext
from path_planner.utils import path_length, validate_graph, validate_path, validate_kinematics_along_path

def parse_args():
    """Parse command-line arguments"""
    p = argparse.ArgumentParser(description="UAV path planning system")
    p.add_argument("--params", type=str, default="examples/example_params.json",
                   help="Path to parameter JSON file")
    # Environment save/load
    p.add_argument("--create_env", action="store_true",
                   help="Save current environment (graph, samples, bounds, obstacles, start, goal) to --env_dir")
    p.add_argument("--use_env", action="store_true",
                   help="Load environment from --env_dir and skip graph generation")
    p.add_argument("--env_dir", type=str, default="env_save",
                   help="Directory to save/load environment .npy files")
    # CLI overrides are optional; if not provided, all parameters MUST exist in JSON.
    p.add_argument("--num_samples", type=int, help="Number of PRM samples (override JSON)")
    p.add_argument("--k", type=int, help="Number of KNN connections (override JSON)")
    p.add_argument("--rmin", type=float, help="Minimum turning radius (m) (override JSON)")
    p.add_argument("--speed", type=float, help="UAV speed (m/s) (override JSON)")
    p.add_argument("--max_pitch_deg", type=float, help="Maximum pitch angle (deg) (override JSON)")
    p.add_argument("--max_roll_deg", type=float, help="Maximum roll angle (deg) (override JSON)")
    p.add_argument("--max_yaw_deg", type=float, help="Maximum yaw change (deg) (override JSON)")
    p.add_argument("--start", type=float, nargs=3, help="Start position [x,y,z] (override JSON)")
    p.add_argument("--goal", type=float, nargs=3, help="Goal position [x,y,z] (override JSON)")
    p.add_argument("--start_yaw_deg", type=float, help="Initial yaw angle (deg) (override JSON)")
    p.add_argument("--seed", type=int, help="Random seed (override JSON)")
    p.add_argument("--show_plot", type=str, help="Show visualization true/false (override JSON)")
    p.add_argument("--global_algorithm", type=str, help="Global algorithm (override JSON)")
    p.add_argument("--optimization_algorithm", type=str, help="Optimization algorithm (override JSON)")
    p.add_argument("--curve_smoothing", type=str, help="Curve smoothing algorithm (override JSON)")
    # Curve params (optional)
    p.add_argument("--curve_num_pts", type=int, help="Number of points in smoothed curve")
    p.add_argument("--b_spline_degree", type=int, help="B-spline degree")
    p.add_argument("--bezier_tension", type=float, help="Bezier/Catmull-Rom tension [0..1]")
    p.add_argument("--dubins_arc_samples", type=int, help="Arc samples per 90deg for Dubins fillets")
    p.add_argument("--euler_window", type=float, help="Euler spiral window length (m)")
    p.add_argument("--euler_samples_per_corner", type=int, help="Euler samples per corner")
    p.add_argument("--local_algorithm", type=str, help="Local algorithm (override JSON)")
    # Grid resolution for grid-based graphs
    p.add_argument("--grid_nx", type=int, help="Grid resolution X (override JSON)")
    p.add_argument("--grid_ny", type=int, help="Grid resolution Y (override JSON)")
    p.add_argument("--grid_nz", type=int, help="Grid resolution Z (override JSON)")
    # Note: PRM corridor parameters removed; PRM and Octree apply to full map
    # Visualization / Simulation parameters (optional; read from JSON if omitted)
    p.add_argument("--visualization_mode", type=str, help="Visualization mode: static or simulation")
    p.add_argument("--simulation_dt", type=float, help="Simulation time step (s)")
    p.add_argument("--simulation_algorithm", type=str, help="Which algorithm path to simulate (A*, Dijkstra, Theta*, LazyTheta*, auto)")
    p.add_argument("--simulation_use_smooth", type=str, help="Use smoothed path in simulation true/false")
    p.add_argument("--simulation_playback_speed", type=float, help="Playback speed multiplier for animation")
    p.add_argument("--simulation_speed_override", type=float, help="Override UAV speed for simulation (m/s)")
    p.add_argument("--simulation_agent", type=str, help="Agent glyph: point or uav")
    p.add_argument("--simulation_uav_scale", type=float, help="UAV glyph scale (meters)")
    p.add_argument("--simulation_output_dir", type=str, help="Directory to store simulation media (GIF/MP4/frames)")
    p.add_argument("--simulation_output_prefix", type=str, help="Filename prefix for simulation media exports")
    p.add_argument("--simulation_save_media", type=str, help="Save simulation media true/false")
    # Dynamic replanning parameters
    p.add_argument("--dynamic_mode", type=str, help="Enable dynamic replanning (on/off)")
    p.add_argument("--dynamic_sensing_range", type=float, help="Dynamic obstacle sensing range (m)")
    # ArduPilot export / upload (optional)
    p.add_argument("--export_ardupilot", action="store_true", help="Export selected path to ArduPilot WPL/JSON/NPY")
    p.add_argument("--ardupilot_origin_lat", type=float, help="Origin latitude for ENU->GPS conversion")
    p.add_argument("--ardupilot_origin_lon", type=float, help="Origin longitude for ENU->GPS conversion")
    p.add_argument("--ardupilot_origin_alt", type=float, help="Origin altitude (m, AMSL) used in conversion")
    p.add_argument("--ardupilot_output_dir", type=str, help="Output directory for ArduPilot exports")
    p.add_argument("--ardupilot_upload", action="store_true", help="Upload mission to ArduPilot via MAVLink")
    p.add_argument("--ardupilot_endpoint", type=str, help="MAVLink endpoint for upload (default udp:127.0.0.1:14550)")
    p.add_argument("--ardupilot_write_alias", type=str, help="Write legacy .waypoint alias (true/false)")
    p.add_argument("--ardupilot_extra_exports", type=str, help="Export raw/smoothed mission variants (true/false)")
    return p.parse_args()

def load_params(args):
    """Load configuration strictly from JSON, with optional CLI overrides. No in-code defaults."""
    if not os.path.exists(args.params):
        raise FileNotFoundError(f"Parametre dosyasi bulunamadi: {args.params}")
    with open(args.params, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Apply CLI overrides only if provided
    def override(key, arg_val):
        return arg_val if arg_val is not None else cfg.get(key)

    def parse_bool_opt(value):
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        sval = str(value).strip().lower()
        if sval in ("1", "true", "yes", "on"):
            return True
        if sval in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Cannot parse boolean value from {value!r}")

    merged = {
        "num_samples": override("num_samples", args.num_samples),
        "k": override("k", args.k),
        "r_min": override("r_min", args.rmin),
        "speed": override("speed", args.speed),
        "max_pitch_deg": override("max_pitch_deg", args.max_pitch_deg),
        "max_roll_deg": override("max_roll_deg", args.max_roll_deg),
        "max_yaw_deg": override("max_yaw_deg", args.max_yaw_deg),
        "start": override("start", args.start),
        "goal": override("goal", args.goal),
        "seed": override("seed", args.seed),
        "start_yaw_deg": override("start_yaw_deg", getattr(args, "start_yaw_deg", None)),
        "show_plot": cfg.get("show_plot") if args.show_plot is None else (str(args.show_plot).lower() == "true"),
        "global_algorithm": override("global_algorithm", args.global_algorithm),
        "optimization_algorithm": override("optimization_algorithm", args.optimization_algorithm),
        "curve_smoothing": override("curve_smoothing", args.curve_smoothing),
        # Curve generic and per-algorithm options (optional)
        "curve_num_pts": cfg.get("curve_num_pts") if getattr(args, 'curve_num_pts', None) is None else args.curve_num_pts,
        "b_spline_degree": cfg.get("b_spline_degree") if getattr(args, 'b_spline_degree', None) is None else args.b_spline_degree,
        "bezier_tension": cfg.get("bezier_tension") if getattr(args, 'bezier_tension', None) is None else args.bezier_tension,
        "dubins_arc_samples": cfg.get("dubins_arc_samples") if getattr(args, 'dubins_arc_samples', None) is None else args.dubins_arc_samples,
        "euler_window": cfg.get("euler_window") if getattr(args, 'euler_window', None) is None else args.euler_window,
        "euler_samples_per_corner": cfg.get("euler_samples_per_corner") if getattr(args, 'euler_samples_per_corner', None) is None else args.euler_samples_per_corner,
        "local_algorithm": override("local_algorithm", args.local_algorithm),
        # Theta*/Lazy Theta*
        "theta_use_cone": cfg.get("theta_use_cone"),
        "theta_cone_deg": cfg.get("theta_cone_deg"),
        "theta_max_los_dist": cfg.get("theta_max_los_dist"),
        "lazy_theta_use_cone": cfg.get("lazy_theta_use_cone"),
        "lazy_theta_cone_deg": cfg.get("lazy_theta_cone_deg"),
        "lazy_theta_max_los_dist": cfg.get("lazy_theta_max_los_dist"),
        # Octree parameters (pass-through; required when using octree)
        "octree_max_depth": cfg.get("octree_max_depth"),
        "octree_min_size": cfg.get("octree_min_size"),
        # Visualization / Simulation (optional)
        "visualization_mode": cfg.get("visualization_mode") if getattr(args, 'visualization_mode', None) is None else args.visualization_mode,
        "simulation_dt": cfg.get("simulation_dt") if getattr(args, 'simulation_dt', None) is None else args.simulation_dt,
        "simulation_algorithm": cfg.get("simulation_algorithm") if getattr(args, 'simulation_algorithm', None) is None else args.simulation_algorithm,
        "simulation_use_smooth": cfg.get("simulation_use_smooth") if getattr(args, 'simulation_use_smooth', None) is None else (str(args.simulation_use_smooth).lower() == "true"),
        "simulation_playback_speed": cfg.get("simulation_playback_speed") if getattr(args, 'simulation_playback_speed', None) is None else args.simulation_playback_speed,
        "simulation_speed_override": cfg.get("simulation_speed_override") if getattr(args, 'simulation_speed_override', None) is None else args.simulation_speed_override,
        "simulation_agent": cfg.get("simulation_agent") if getattr(args, 'simulation_agent', None) is None else args.simulation_agent,
        "simulation_uav_scale": cfg.get("simulation_uav_scale") if getattr(args, 'simulation_uav_scale', None) is None else args.simulation_uav_scale,
        "simulation_output_dir": cfg.get("simulation_output_dir") if getattr(args, 'simulation_output_dir', None) is None else args.simulation_output_dir,
        "simulation_output_prefix": cfg.get("simulation_output_prefix") if getattr(args, 'simulation_output_prefix', None) is None else args.simulation_output_prefix,
        "simulation_save_media": cfg.get("simulation_save_media") if getattr(args, 'simulation_save_media', None) is None else (str(args.simulation_save_media).lower() == "true"),
        # ArduPilot export/upload (optional)
        "export_ardupilot": bool(cfg.get("export_ardupilot")) or bool(getattr(args, 'export_ardupilot', False)),
        "ardupilot_origin_lat": cfg.get("ardupilot_origin_lat") if getattr(args, 'ardupilot_origin_lat', None) is None else args.ardupilot_origin_lat,
        "ardupilot_origin_lon": cfg.get("ardupilot_origin_lon") if getattr(args, 'ardupilot_origin_lon', None) is None else args.ardupilot_origin_lon,
        "ardupilot_origin_alt": cfg.get("ardupilot_origin_alt") if getattr(args, 'ardupilot_origin_alt', None) is None else args.ardupilot_origin_alt,
        "ardupilot_output_dir": cfg.get("ardupilot_output_dir") if getattr(args, 'ardupilot_output_dir', None) is None else args.ardupilot_output_dir,
        "ardupilot_upload": bool(cfg.get("ardupilot_upload")) or bool(getattr(args, 'ardupilot_upload', False)),
        "ardupilot_endpoint": cfg.get("ardupilot_endpoint") if getattr(args, 'ardupilot_endpoint', None) is None else args.ardupilot_endpoint,
        "ardupilot_write_alias": None,
        "ardupilot_extra_exports": None,
        # Obstacles (list of cylinders: [ox, oy, oz0, radius, height])
        "obstacles": cfg.get("obstacles", []),
        # PRM sampling options (optional)
        "prm_sampling_mode": cfg.get("prm_sampling_mode"),
        "prm_obstacle_bias": cfg.get("prm_obstacle_bias"),
        "prm_obstacle_bias_ratio": cfg.get("prm_obstacle_bias_ratio"),
        "prm_obstacle_sigma_scale": cfg.get("prm_obstacle_sigma_scale"),
        # Octree optional flags (pass-through)
        "octree_obs": cfg.get("octree_obs"),
        # Grid resolution (optional; used when optimization_algorithm == "none" a.k.a Grid)
        "grid_resolution": cfg.get("grid_resolution"),
        # Dynamic environment parameters (optional)
        "dynamic_mode": override("dynamic_mode", getattr(args, "dynamic_mode", None)),
        "dynamic_sensing_range": override("dynamic_sensing_range", getattr(args, "dynamic_sensing_range", None)),
        "dynamic_obstacles": cfg.get("dynamic_obstacles"),
        # Local planning coordination toggles
        "local_corridor_enable": cfg.get("local_corridor_enable"),
        "local_corridor_mode": cfg.get("local_corridor_mode"),
        "local_corridor_radius": cfg.get("local_corridor_radius"),
        "local_corridor_margin": cfg.get("local_corridor_margin"),
        "local_corridor_min_radius": cfg.get("local_corridor_min_radius"),
        "local_corridor_bezier_segments": cfg.get("local_corridor_bezier_segments"),
        "local_target_enable": cfg.get("local_target_enable"),
        "local_target_lookahead": cfg.get("local_target_lookahead"),
        "local_target_spacing": cfg.get("local_target_spacing"),
        "local_target_multi_step": cfg.get("local_target_multi_step"),
        "latency_path_following_mode": cfg.get("latency_path_following_mode"),
        "latency_path_following_gain": cfg.get("latency_path_following_gain"),
        "latency_predictive_enable": cfg.get("latency_predictive_enable"),
        "latency_predict_delay": cfg.get("latency_predict_delay"),
        "latency_predict_horizon": cfg.get("latency_predict_horizon"),
    }

    alias_pref = getattr(args, "ardupilot_write_alias", None)
    if alias_pref is None:
        alias_pref = cfg.get("ardupilot_write_alias", None)
    alias_val = parse_bool_opt(alias_pref)
    merged["ardupilot_write_alias"] = alias_val if alias_val is not None else False

    extra_pref = getattr(args, "ardupilot_extra_exports", None)
    if extra_pref is None:
        extra_pref = cfg.get("ardupilot_extra_exports", None)
    extra_val = parse_bool_opt(extra_pref)
    merged["ardupilot_extra_exports"] = extra_val if extra_val is not None else False

    dyn_list = merged.get("dynamic_obstacles")
    if dyn_list is None:
        dyn_list = []
    if isinstance(dyn_list, (list, tuple)):
        dyn_seq = list(dyn_list)
    else:
        dyn_seq = [dyn_list] if dyn_list not in (None, "") else []
    cleaned_dyn = []
    for entry in dyn_seq:
        if entry is None:
            continue
        payload = entry
        spawn_time = 0.0
        if isinstance(entry, dict):
            payload = entry.get("data") or entry.get("shape")
            spawn_time = entry.get("time", entry.get("spawn_time", 0.0))
        if payload is None:
            continue
        try:
            arr = np.asarray(payload, dtype=float).reshape(-1)
        except Exception:
            continue
        if arr.size < 5:
            continue
        try:
            spawn_time = float(spawn_time)
        except Exception:
            spawn_time = 0.0
        cleaned_dyn.append({
            "time": spawn_time,
            "data": arr.tolist()
        })
    merged["dynamic_obstacles"] = cleaned_dyn
    dyn_mode_pref = getattr(args, "dynamic_mode", None)
    if dyn_mode_pref is None:
        dyn_mode_pref = cfg.get("dynamic_mode")
    dyn_mode_flag = parse_bool_opt(dyn_mode_pref)
    if dyn_mode_flag is None:
        dyn_mode_flag = str(dyn_mode_pref or "").strip().lower() in ("on", "dynamic", "enable", "enabled")
    if not dyn_mode_flag or not cleaned_dyn:
        merged["dynamic_mode"] = "off"
    else:
        merged["dynamic_mode"] = "on"

    # CLI overrides for grid resolution
    if getattr(args, "grid_nx", None) is not None or getattr(args, "grid_ny", None) is not None or getattr(args, "grid_nz", None) is not None:
        base = merged.get("grid_resolution") or [20, 20, 5]
        gx = getattr(args, "grid_nx", None)
        gy = getattr(args, "grid_ny", None)
        gz = getattr(args, "grid_nz", None)
        merged["grid_resolution"] = [
            gx if gx is not None else base[0],
            gy if gy is not None else base[1],
            gz if gz is not None else base[2],
        ]

    # Validation: ensure required keys exist
    required = [
        "num_samples", "k", "r_min", "speed", "max_pitch_deg", "max_roll_deg", "max_yaw_deg",
        "start", "goal", "seed", "show_plot", "global_algorithm", "optimization_algorithm",
        "curve_smoothing", "local_algorithm",
        "theta_use_cone", "theta_cone_deg", "lazy_theta_use_cone", "lazy_theta_cone_deg"
    ]
    missing = [k for k in required if merged.get(k) is None]
    # LOS distance can be None by design; don't require it.
    # Algorithm-specific requireds
    opt_alg = str(merged.get("optimization_algorithm")).lower() if merged.get("optimization_algorithm") else None
    if opt_alg == "octree":
        # Require octree-specific parameters
        if merged.get("octree_max_depth") is None:
            missing.append("octree_max_depth")
        if merged.get("octree_min_size") is None:
            missing.append("octree_min_size")
    if missing:
        raise ValueError(f"Eksik parametreler JSON'da bulunuyor: {', '.join(sorted(set(missing)))}")
    return merged


def _ensure_dir(d):
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass


def save_environment(env_dir, bounds, obstacles, samples, graph, graph_type, start, goal, params_path):
    """Persist the current environment to disk as .npy files.

    Files written (matching the requested layout):
      - samples.npy       : (N,3) float array
      - adj.npy           : adjacency dict saved via numpy (pickle)
      - bounds.npy        : (3,2) float array
      - obstacles.npy     : list-like saved via numpy (pickle)
      - start.npy         : (3,) float array
      - goal.npy          : (3,) float array
      - graph_type.npy    : string scalar
      - params.json       : copy of the params file for provenance
    """
    _ensure_dir(env_dir)
    # Samples
    try:
        if samples is None:
            samples = []
        np.save(os.path.join(env_dir, "samples.npy"), np.asarray(list(samples), dtype=float))
    except Exception:
        # Fall back to object save
        np.save(os.path.join(env_dir, "samples.npy"), np.asarray(list(samples), dtype=object), allow_pickle=True)

    # Adjacency as a Python dict (pickle allowed)
    np.save(os.path.join(env_dir, "adj.npy"), np.array(graph, dtype=object), allow_pickle=True)

    # Bounds / start / goal
    np.save(os.path.join(env_dir, "bounds.npy"), np.asarray(bounds, dtype=float))
    np.save(os.path.join(env_dir, "start.npy"), np.asarray(start, dtype=float))
    np.save(os.path.join(env_dir, "goal.npy"), np.asarray(goal, dtype=float))

    # Obstacles may be heterogeneous; save with pickle
    np.save(os.path.join(env_dir, "obstacles.npy"), np.array(obstacles, dtype=object), allow_pickle=True)

    # Graph type (string)
    np.save(os.path.join(env_dir, "graph_type.npy"), np.array(graph_type))

    # Copy params JSON for provenance
    try:
        if params_path and os.path.exists(params_path):
            import shutil
            shutil.copyfile(params_path, os.path.join(env_dir, "params.json"))
    except Exception:
        pass


def load_environment(env_dir):
    """Load environment saved by save_environment(). Returns a dict."""
    def p(name):
        return os.path.join(env_dir, name)

    if not os.path.isdir(env_dir):
        raise FileNotFoundError(f"Env directory not found: {env_dir}")

    bounds = np.load(p("bounds.npy"))
    start = np.load(p("start.npy"))
    goal = np.load(p("goal.npy"))
    graph_type_arr = np.load(p("graph_type.npy"), allow_pickle=True)
    graph_type = str(getattr(graph_type_arr, "item", lambda: graph_type_arr)()) if hasattr(graph_type_arr, "item") else str(graph_type_arr)

    # Load obstacles and adjacency as pickled numpy objects
    obstacles = np.load(p("obstacles.npy"), allow_pickle=True)
    # Normalize obstacles to a plain Python list of lists
    try:
        obstacles = obstacles.tolist()
    except Exception:
        obstacles = list(obstacles)

    # Samples
    samples = np.load(p("samples.npy"), allow_pickle=True)
    try:
        samples = samples.astype(float).tolist()
    except Exception:
        samples = samples.tolist()

    # Adjacency dict
    adj_obj = np.load(p("adj.npy"), allow_pickle=True)
    adj = adj_obj.item() if hasattr(adj_obj, "item") else dict(adj_obj)
    # Ensure canonical dict[int, List[int]]
    canon = {}
    for k, v in adj.items():
        try:
            ki = int(k)
        except Exception:
            ki = k
        canon[ki] = [int(x) for x in list(v)]

    return {
        "bounds": np.asarray(bounds, dtype=float),
        "obstacles": obstacles,
        "samples": samples,
        "graph": canon,
        "graph_type": graph_type,
        "start": np.asarray(start, dtype=float).tolist(),
        "goal": np.asarray(goal, dtype=float).tolist(),
    }

def main():
    """Main function - orchestrates the path planning pipeline"""
    args = parse_args()
    cfg = load_params(args)
    np.random.seed(cfg["seed"])

    # Workspace bounds and obstacles
    bounds = np.array([[0, 10000], [0, 10000], [00, 5000]])
    obstacles = cfg.get("obstacles") or []
    if cfg.get("grid_resolution") is None:
        cfg["grid_resolution"] = [20, 20, 5]

    # Optionally load an existing environment and bypass graph generation
    if getattr(args, "use_env", False):
        env = load_environment(args.env_dir)
        bounds = env["bounds"]
        obstacles = env["obstacles"]
        samples = env["samples"]
        graph = env["graph"]
        graph_type = env["graph_type"]
        # Override start/goal from environment
        cfg["start"] = env["start"]
        cfg["goal"] = env["goal"]
    else:
        samples, graph, graph_type = None, None, None

    # Graph construction
    t0 = time.perf_counter()

    # Normalize optimization algorithm; treat any prm-biased variant as PRM (full-map)
    opt_alg = (cfg["optimization_algorithm"] or "").lower().replace(" ", "").replace("_", "")
    if not getattr(args, "use_env", False):
        if opt_alg in ["prm-biased", "prmbiased", "prmcorridor", "biasedprm"]:
            opt_alg = "prm"
    if (not getattr(args, "use_env", False)) and opt_alg == "prm":
        # PRM sampling mode: 'uniform' (default) or 'gaussian' (obstacle-centered)
        mode = (cfg.get("prm_sampling_mode") or "").lower().strip()
        # Backward-compat: if boolean bias flag provided, map to gaussian
        if not mode:
            if bool(cfg.get("prm_obstacle_bias")):
                mode = "gaussian"
            else:
                mode = "uniform"

        if mode in ["gaussian", "obstacle_gaussian", "obstacle-biased", "obs", "biased"] and len(obstacles) > 0:
            ratio = float(cfg.get("prm_obstacle_bias_ratio") or 0.6)
            sigma_scale = float(cfg.get("prm_obstacle_sigma_scale") or 2.0)
            samples = sample_free_obstacle_biased(bounds, obstacles, int(cfg["num_samples"]), ratio, sigma_scale)
            graph_type = "PRM-obs-biased"
        else:
            samples = sample_free(bounds, obstacles, int(cfg["num_samples"]))
            graph_type = "PRM-uniform"

        graph = build_prm(samples, k=int(cfg["k"]), obstacles=obstacles)
    # Note: 'prm-biased' is deprecated; it maps to uniform PRM over full bounds
    elif (not getattr(args, "use_env", False)) and opt_alg == "octree":
        # Octree-based waypoint graph built inside start-goal corridor AABB
        samples, graph = build_octree_graph(
            bounds=bounds,
            obstacles=obstacles,
            start=cfg["start"],
            goal=cfg["goal"],
            k=int(cfg["k"]),
            max_depth=int(cfg["octree_max_depth"]),
            min_size=float(cfg["octree_min_size"]) 
        )
        graph_type = "Octree"
    elif (not getattr(args, "use_env", False)) and opt_alg == "none":
        # Grid-based graph
        gres = cfg.get("grid_resolution") or [20, 20, 5]
        try:
            gres_t = (int(gres[0]), int(gres[1]), int(gres[2]))
        except Exception:
            gres_t = (20, 20, 5)
        samples, graph = build_grid(bounds, resolution=gres_t, obstacles=obstacles)
        graph_type = f"Grid {gres_t}"
    
    t_graph = time.perf_counter() - t0

    # Validate graph connectivity and edges
    try:
        if graph is not None:
            gsum = validate_graph(graph, samples, obstacles)
            with open('log.txt', 'a', encoding='utf-8') as f:
                f.write("[Validation] Graph components={} nodes={} edges={}\n".format(gsum.get('components'), gsum.get('num_nodes'), gsum.get('num_edges')))
                issues = gsum.get('issues') or {}
                if (issues.get('bad_keys') or issues.get('asym_edges') or issues.get('colliding_edges')):
                    f.write("[Warning] Graph issues: {}\n".format(issues))
            print("Graph built ✅  components={} nodes={}".format(gsum.get('components'), gsum.get('num_nodes')))
    except Exception as e:
        print("Graph validation failed: {}".format(e))

    # If requested, persist the environment for reuse
    if getattr(args, "create_env", False):
        try:
            save_environment(
                env_dir=args.env_dir,
                bounds=bounds,
                obstacles=obstacles,
                samples=samples or [],
                graph=graph or {},
                graph_type=graph_type or (opt_alg.upper() if opt_alg else "Graph"),
                start=cfg["start"],
                goal=cfg["goal"],
                params_path=args.params,
            )
            print(f"Environment saved to {args.env_dir}")
        except Exception as e:
            print(f"Environment save failed: {e}")

    # Algorithm selection
    sel = cfg["global_algorithm"].lower()
    run_all = sel in ["all", "hepsi", "tum", "multi"]
    
    # Collect algorithm results (Dijkstra, A*, Theta*, LazyTheta*, D* Lite)
    results = {}

    # Run Dijkstra (global optimum w.r.t path length) first to know the best baseline
    if (run_all or sel in ["dijkstra", "dijkstra*", "dij", "dikstra"]) and graph is not None:
        d_path, d_stats = dijkstra_search(
            graph, samples,
            start=np.array(cfg["start"]),
            goal=np.array(cfg["goal"]),
            r_min=cfg["r_min"], speed=cfg["speed"],
            max_pitch_deg=cfg["max_pitch_deg"],
            max_roll_deg=cfg["max_roll_deg"],
            max_yaw_deg=cfg["max_yaw_deg"],
            obstacles=obstacles,
            start_yaw_deg=cfg.get("start_yaw_deg")
        )
        results["Dijkstra"] = {"path": d_path, "stats": d_stats}
        # validations
        try:
            ps = validate_path(d_path, obstacles)
            ks = validate_kinematics_along_path(d_path, cfg)
            with open('log.txt', 'a', encoding='utf-8') as f:
                kv = {k: len(v) for k, v in (ks.get('violations') or {}).items()}
                f.write("[Validation][Dijkstra] path_ok={} collides={} kin_violations={}\n".format(ps.get('ok'), ps.get('collides'), kv))
            if (not ps.get('ok')) or ps.get('collides') or any(len(v)>0 for v in (ks.get('violations') or {}).values()):
                print("[Warning] Dijkstra constraints violated; see log.txt")
            else:
                print("Constraints satisfied ✅ (Dijkstra)")
        except Exception:
            pass

    # Run A* (also when in ALL mode)
    if (sel == "a*" or run_all):
        if graph is not None:
            a_path, a_stats = astar_search(
                graph, samples,
                start=np.array(cfg["start"]),
                goal=np.array(cfg["goal"]),
                r_min=cfg["r_min"], speed=cfg["speed"],
                max_pitch_deg=cfg["max_pitch_deg"],
                max_roll_deg=cfg["max_roll_deg"],
                max_yaw_deg=cfg["max_yaw_deg"],
                obstacles=obstacles,
                start_yaw_deg=cfg.get("start_yaw_deg")
            )
            results["A*"] = {"path": a_path, "stats": a_stats}
            try:
                ps = validate_path(a_path, obstacles)
                ks = validate_kinematics_along_path(a_path, cfg)
                with open('log.txt', 'a', encoding='utf-8') as f:
                    kv = {k: len(v) for k, v in (ks.get('violations') or {}).items()}
                    f.write("[Validation][A*] path_ok={} collides={} kin_violations={}\n".format(ps.get('ok'), ps.get('collides'), kv))
            except Exception:
                pass
        else:
            print("Graph is not available for A*")
    # Run D* Lite
    if (run_all or sel in ["d*lite", "dstarlite", "dstar", "d*"]):
        if graph is not None:
            dl_path, dl_stats = dstar_lite_search(
                graph, samples,
                start=np.array(cfg["start"]),
                goal=np.array(cfg["goal"]),
                obstacles=obstacles,
                max_pitch_deg=cfg["max_pitch_deg"],
                r_min=cfg["r_min"],
                speed=cfg["speed"],
                max_roll_deg=cfg["max_roll_deg"],
                max_yaw_deg=cfg["max_yaw_deg"],
                start_yaw_deg=cfg.get("start_yaw_deg")
            )
            results["D*Lite"] = {"path": dl_path, "stats": dl_stats}
            try:
                ps = validate_path(dl_path, obstacles)
                ks = validate_kinematics_along_path(dl_path, cfg)
                with open('log.txt', 'a', encoding='utf-8') as f:
                    kv = {k: len(v) for k, v in (ks.get('violations') or {}).items()}
                    f.write("[Validation][D*Lite] path_ok={} collides={} kin_violations={}\n".format(ps.get('ok'), ps.get('collides'), kv))
            except Exception:
                pass
        else:
            print("Graph is not available for D* Lite")

    if (run_all or sel in ["dubins-a*", "dubinsa*", "dubinsa", "dubins_astar", "dubins"]):
        da_path, da_stats = dubins_astar_search(
            start=np.array(cfg["start"]),
            goal=np.array(cfg["goal"]),
            r_min=float(cfg["r_min"]),
            obstacles=obstacles
        )
        results["Dubins-A*"] = {"path": da_path, "stats": da_stats}
        try:
            ps = validate_path(da_path, obstacles)
            ks = validate_kinematics_along_path(da_path, cfg)
            with open('log.txt', 'a', encoding='utf-8') as f:
                kv = {k: len(v) for k, v in (ks.get('violations') or {}).items()}
                f.write("[Validation][Dubins-A*] path_ok={} collides={} kin_violations={}\n".format(ps.get('ok'), ps.get('collides'), kv))
        except Exception:
            pass
    if (run_all or sel in ["theta*", "theta", "theta-star", "thetastar"]) and graph is not None:
        t_path, t_stats = theta_star_search(
            graph, samples,
            start=np.array(cfg["start"]),
            goal=np.array(cfg["goal"]),
            r_min=cfg["r_min"], speed=cfg["speed"],
            max_pitch_deg=cfg["max_pitch_deg"],
            max_roll_deg=cfg["max_roll_deg"],
            max_yaw_deg=cfg["max_yaw_deg"],
            obstacles=obstacles,
            start_yaw_deg=cfg.get("start_yaw_deg"),
            use_cone=bool(cfg.get("theta_use_cone")),
            cone_deg=float(cfg.get("theta_cone_deg")),
            max_los_dist=cfg.get("theta_max_los_dist")
        )
        results["Theta*"] = {"path": t_path, "stats": t_stats}
        try:
            ps = validate_path(t_path, obstacles)
            ks = validate_kinematics_along_path(t_path, cfg)
            with open('log.txt', 'a', encoding='utf-8') as f:
                kv = {k: len(v) for k, v in (ks.get('violations') or {}).items()}
                f.write("[Validation][Theta*] path_ok={} collides={} kin_violations={}\n".format(ps.get('ok'), ps.get('collides'), kv))
        except Exception:
            pass

    if (run_all or sel in ["lazy-theta*", "lazy theta*", "lazy_theta*", "lazytheta*"]) and graph is not None:
        lt_path, lt_stats = lazy_theta_star_search(
            graph, samples,
            start=np.array(cfg["start"]),
            goal=np.array(cfg["goal"]),
            r_min=cfg["r_min"], speed=cfg["speed"],
            max_pitch_deg=cfg["max_pitch_deg"],
            max_roll_deg=cfg["max_roll_deg"],
            max_yaw_deg=cfg["max_yaw_deg"],
            obstacles=obstacles,
            start_yaw_deg=cfg.get("start_yaw_deg"),
            use_cone=bool(cfg.get("lazy_theta_use_cone")),
            cone_deg=float(cfg.get("lazy_theta_cone_deg")),
            max_los_dist=cfg.get("lazy_theta_max_los_dist")
        )
        results["LazyTheta*"] = {"path": lt_path, "stats": lt_stats}
        try:
            ps = validate_path(lt_path, obstacles)
            ks = validate_kinematics_along_path(lt_path, cfg)
            with open('log.txt', 'a', encoding='utf-8') as f:
                kv = {k: len(v) for k, v in (ks.get('violations') or {}).items()}
                f.write("[Validation][LazyTheta*] path_ok={} collides={} kin_violations={}\n".format(ps.get('ok'), ps.get('collides'), kv))
        except Exception:
            pass

    # For each algorithm, compute lengths and optional smoothing (B-spline / Bezier / Dubins / Euler-spiral)
    for name, data in results.items():
        pth = data.get("path")
        if pth:
            data["raw_len"] = path_length(pth)
            sp = None
            curve_alg = (cfg.get("curve_smoothing") or "").lower()
            if curve_alg:
                num_pts = int(cfg.get("curve_num_pts") or 200)
                if curve_alg in ["b_spline", "bspline", "b-spline"]:
                    degree = int(cfg.get("b_spline_degree") or 3)
                    sp = bspline_smooth(
                        np.array(pth), degree=degree, num_pts=num_pts,
                        r_min=cfg["r_min"], speed=cfg["speed"],
                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                        start_yaw_deg=cfg.get("start_yaw_deg")
                    )
                elif curve_alg in ["bezier", "bézier", "catmullrom", "catmull-rom"]:
                    tension = float(cfg.get("bezier_tension") or 0.0)
                    sp = bezier_smooth(
                        np.array(pth), num_pts=num_pts, tension=tension,
                        r_min=cfg["r_min"], speed=cfg["speed"],
                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                        start_yaw_deg=cfg.get("start_yaw_deg")
                    )
                elif curve_alg in ["dubins", "dubins_like", "fillet"]:
                    arc_samp = int(cfg.get("dubins_arc_samples") or 10)
                    sp = dubins_smooth(
                        np.array(pth), num_pts=num_pts,
                        r_min=cfg["r_min"], speed=cfg["speed"],
                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                        start_yaw_deg=cfg.get("start_yaw_deg"),
                        arc_samples_per_90deg=arc_samp
                    )
                elif curve_alg in ["euler_spiral", "clothoid", "eulerspiral"]:
                    ewin = float(cfg.get("euler_window") or 400.0)
                    eco = int(cfg.get("euler_samples_per_corner") or 40)
                    sp = euler_spiral_smooth(
                        np.array(pth), num_pts=num_pts,
                        euler_window=ewin, samples_per_corner=eco,
                        r_min=cfg["r_min"], speed=cfg["speed"],
                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                        start_yaw_deg=cfg.get("start_yaw_deg")
                    )
            if sp is not None:
                # Ensure downstream consumers always see plain Python lists, not numpy arrays.
                sp = np.asarray(sp, dtype=float).tolist()
            data["smooth_path"] = sp
            data["smooth_len"] = path_length(sp) if sp is not None else None
        else:
            data["raw_len"], data["smooth_len"], data["smooth_path"] = None, None, None
    # Write results to log file
    with open("log.txt", "w", encoding='utf-8') as f:
        f.write("==== UAV Yol Planlama Sistemi Log ====\n")
        f.write(f"Graf tipi: {graph_type}\n")
        f.write(f"Parametreler: {json.dumps(cfg, indent=2, ensure_ascii=False)}\n\n")
        f.write(f"Graf olusturma suresi: {t_graph:.3f}s\n")
        if dl_path:
            dl_stats = results.get("D*Lite", {}).get("stats", {})
            dl_time = dl_stats.get("time")
            dl_len = results.get("D*Lite", {}).get("raw_len")
            f.write(">> D*Lite ilk global rota bilgisi <<\n")
            if dl_len is not None:
                f.write(f"Toplam yol uzunlugu: {dl_len:.2f} m\n")
            if dl_time is not None:
                f.write(f"Hesaplama suresi: {dl_time:.3f} s\n")
            f.write(f" Hedef nokta: {tuple(cfg.get('goal') or [])}\n\n")
        f.write(f"Secilen algoritma: {cfg['global_algorithm']}\n")
        f.write(f"Optimizasyon algoritmasi: {cfg['optimization_algorithm']}\n")
        f.write(f"Egri yumusatma: {cfg['curve_smoothing']}\n")
        f.write(f"Lokal algoritma: {cfg['local_algorithm']}\n\n")
        for name, data in results.items():
            f.write(f"-- {name} --\n")
            st = data.get("stats", {"time": 0.0, "expanded": 0, "rejects": []})
            f.write(f"Arama suresi: {st['time']:.3f}s\n")
            f.write(f"Genisletilen dugum sayisi: {st['expanded']}\n")
            rl = data.get("raw_len"); sl = data.get("smooth_len")
            if rl:
                f.write(f"Ham yol uzunlugu: {rl:.2f} m\n")
            if sl:
                f.write(f"Yumusatilmis yol uzunlugu: {sl:.2f} m\n")
            if not data.get("path"):
                f.write("Uygun yol bulunamadi.\n")
            f.write("-- Reddedilen kenarlar --\n")
            for (u, v, reason) in st.get("rejects", [])[:50]:
                f.write(f"  {u}->{v} : {reason}\n")
    # Visualization / Simulation
    d_path = results.get("Dijkstra", {}).get("path")
    a_path = results.get("A*", {}).get("path")
    t_path = results.get("Theta*", {}).get("path")
    lt_path = results.get("LazyTheta*", {}).get("path")
    dl_path = results.get("D*Lite", {}).get("path")
    da_path = results.get("Dubins-A*", {}).get("path")
    d_smooth = results.get("Dijkstra", {}).get("smooth_path")
    a_smooth = results.get("A*", {}).get("smooth_path")
    t_smooth = results.get("Theta*", {}).get("smooth_path")
    lt_smooth = results.get("LazyTheta*", {}).get("smooth_path")
    dl_smooth = results.get("D*Lite", {}).get("smooth_path")
    da_smooth = results.get("Dubins-A*", {}).get("smooth_path")
    # Optional ArduPilot export/upload
    export_meta = None
    hybrid_exporter = None
    if cfg.get("export_ardupilot"):
        def _select_export_path(preferred_key):
            def _choose(raw, smooth):
                if smooth is not None and len(smooth) >= 2:
                    return smooth
                return raw
            candidates = [
                ("A*", a_path, a_smooth),
                ("Theta*", t_path, t_smooth),
                ("LazyTheta*", lt_path, lt_smooth),
                ("Dijkstra", d_path, d_smooth),
                ("D*Lite", dl_path, dl_smooth),
                ("Dubins-A*", da_path, da_smooth),
            ]
            key = (preferred_key or "").replace(" ", "").replace("_", "").lower()
            lookup = {
                "a*": "A*",
                "astar": "A*",
                "theta*": "Theta*",
                "thetastar": "Theta*",
                "lazytheta*": "LazyTheta*",
                "lazythetastar": "LazyTheta*",
                "dijkstra": "Dijkstra",
                "d*lite": "D*Lite",
                "dstarlite": "D*Lite",
                "dubinsa*": "Dubins-A*",
                "dubinsast": "Dubins-A*",
                "dubins-a*": "Dubins-A*",
            }
            if key in lookup:
                target = lookup[key]
                for nm, raw, sm in candidates:
                    if nm == target:
                        sel = _choose(raw, sm)
                        if sel is not None and len(sel) >= 2:
                            return nm, sel
            for nm, raw, sm in candidates:
                sel = _choose(raw, sm)
                if sel is not None and len(sel) >= 2:
                    return nm, sel
            return None, None

        from sim.ardupilot.bridge import export_path_for_ardupilot

        class _HybridWaypointExporter:
            def __init__(self, cfg_obj):
                self.cfg = cfg_obj
                self._last_sig = None

            def _signature(self, path):
                arr = np.asarray(path, dtype=float)
                if arr.ndim != 2 or arr.shape[0] < 2:
                    return None
                return hash(arr.round(3).tobytes())

            def export(self, path, algo_label, reason="initial"):
                if path is None or len(path) < 2:
                    return None
                sig = self._signature(path)
                if sig is None or sig == self._last_sig:
                    return None
                meta = export_path_for_ardupilot(path, self.cfg, algo_label=algo_label)
                self._last_sig = sig
                prefix = f"[ArduPilot:{reason}]"
                print(f"{prefix} Exported path -> {meta.get('mission_path')}")
                if meta.get("mission_alias_path"):
                    print(f"{prefix} Alias -> {meta['mission_alias_path']}")
                if meta.get("upload_status"):
                    print(f"{prefix} Upload: {meta['upload_status']}")
                if meta.get("upload_error"):
                    print(f"{prefix} Upload error: {meta['upload_error']}")
                try:
                    with open("log.txt", "a", encoding="utf-8") as lf:
                        lf.write(f"\n{prefix} mission_file: {meta.get('mission_path')}\n")
                        if meta.get("mission_alias_path"):
                            lf.write(f"{prefix} mission_alias: {meta.get('mission_alias_path')}\n")
                        if meta.get("upload_status"):
                            lf.write(f"{prefix} upload_status: {meta.get('upload_status')}\n")
                        if meta.get("upload_error"):
                            lf.write(f"{prefix} upload_error: {meta.get('upload_error')}\n")
                except Exception:
                    pass
                return meta

        hybrid_exporter = _HybridWaypointExporter(cfg)
        preferred = cfg.get("simulation_algorithm") or cfg.get("global_algorithm") or "auto"
        exp_name, exp_path = _select_export_path(preferred)
        if exp_path is not None and len(exp_path) >= 2:
            try:
                export_meta = hybrid_exporter.export(exp_path, exp_name or "Path", reason="initial")
            except Exception as exc:
                print(f"[ArduPilot] Export failed: {exc}")
        else:
            print("[ArduPilot] No valid path to export.")

        def _log_export_meta(tag, meta_obj):
            if not meta_obj:
                return None
            try:
                with open("log.txt", "a", encoding="utf-8") as lf:
                    lf.write(f"[ArduPilotExport] {tag} mission_file={meta_obj.get('mission_path')}\n")
                    lf.write(f"[ArduPilotExport] {tag} json_file={meta_obj.get('json_path')}\n")
                    lf.write(f"[ArduPilotExport] {tag} npy_file={meta_obj.get('npy_path')}\n")
            except Exception:
                pass

        if cfg.get("ardupilot_extra_exports"):
            def _export_specific(path, label):
                if path is None or len(path) < 2:
                    return None
                try:
                    meta = export_path_for_ardupilot(path, cfg, algo_label=label)
                    print(f"[ArduPilot:extra] Exported {label} -> {meta.get('mission_path')}")
                    _log_export_meta(label, meta)
                    return meta
                except Exception as exc:
                    print(f"[ArduPilot:extra] Export failed for {label}: {exc}")
                    return None

            if dl_path is not None and len(dl_path) >= 2:
                _export_specific(dl_path, "DStarLite_raw")
            if dl_smooth is not None and len(dl_smooth) >= 2:
                _export_specific(dl_smooth, "DStarLite_bspline")
                _export_specific(dl_smooth, "DStarLite_bspline_initial")
                _export_specific(dl_smooth, "DStarLite_bspline_no_dynamic")
    if d_path or a_path or t_path or lt_path or dl_path:
        viz_mode = (cfg.get("visualization_mode") or "static").lower()
        if viz_mode == "simulation":
            choice = (cfg.get("simulation_algorithm") or "auto").lower()
            use_smooth = bool(cfg.get("simulation_use_smooth"))
            # Preference order for auto: A* -> Theta* -> LazyTheta* -> Dijkstra -> D*Lite
            def pick(name, raw, smooth):
                if use_smooth and smooth is not None and len(smooth) >= 2:
                    return name, smooth
                return name, raw
            selected_name, selected_path = None, None
            if choice in ["auto", "", None]:
                for nm, raw, sm in [("A*", a_path, a_smooth), ("Theta*", t_path, t_smooth), ("LazyTheta*", lt_path, lt_smooth), ("Dijkstra", d_path, d_smooth), ("D*Lite", dl_path, dl_smooth), ("Dubins-A*", da_path, da_smooth)]:
                    candidate = (sm if use_smooth else raw)
                    if candidate is not None and len(candidate) >= 2:
                        selected_name, selected_path = pick(nm, raw, sm)
                        break
            else:
                key = choice.replace(" ", "").replace("_", "")
                mapping = {
                    "a*": ("A*", a_path, a_smooth),
                    "astar": ("A*", a_path, a_smooth),
                    "theta*": ("Theta*", t_path, t_smooth),
                    "thetastar": ("Theta*", t_path, t_smooth),
                    "lazytheta*": ("LazyTheta*", lt_path, lt_smooth),
                    "lazythetastar": ("LazyTheta*", lt_path, lt_smooth),
                    "dijkstra": ("Dijkstra", d_path, d_smooth),
                    "d*lite": ("D*Lite", dl_path, dl_smooth),
                    "dstarlite": ("D*Lite", dl_path, dl_smooth),
                    "dubins-a*": ("Dubins-A*", da_path, da_smooth),
                    "dubinsa*": ("Dubins-A*", da_path, da_smooth),
                    "dubins": ("Dubins-A*", da_path, da_smooth),
                }
                if key in mapping:
                    nm, raw, sm = mapping[key]
                    selected_name, selected_path = pick(nm, raw, sm)

            if selected_path is not None and len(selected_path) >= 2:
                from path_planner.visualize import animate_simulation, animate_dynamic_simulation
                dt = float(cfg.get("simulation_dt") or 0.1)
                playback = float(cfg.get("simulation_playback_speed") or 1.0)
                sim_speed = float(cfg.get("simulation_speed_override") or cfg["speed"])
                agent_kind = (cfg.get("simulation_agent") or "uav").lower()
                uav_scale = float(cfg.get("simulation_uav_scale") or 200.0)
                sim_save_media = cfg.get("simulation_save_media")
                save_media_flag = True if sim_save_media is None else bool(sim_save_media)
                sim_show_plot = bool(cfg.get("show_plot"))
                if not sim_show_plot and not save_media_flag:
                    sim_show_plot = True
                    print("[Simulation] visualization_mode='simulation' requested without output; enabling on-screen playback.")
                local_context = LocalPlannerContext(selected_path, cfg, obstacles)
                local_label = (cfg.get("local_algorithm") or "").strip()
                # Always overlay the raw nodes of the selected global algorithm
                raw_nodes_map = {
                    "A*": a_path,
                    "Theta*": t_path,
                    "LazyTheta*": lt_path,
                    "Dijkstra": d_path,
                    "D*Lite": dl_path,
                    "Dubins-A*": da_path,
                }
                nodes_for_overlay = raw_nodes_map.get(selected_name)
                # Dynamic mode? prepare replanner callback
                dyn_mode = str(cfg.get("dynamic_mode") or "off").lower()
                if dyn_mode in ("on", "dynamic", "true", "yes"):
                    sensing = float(cfg.get("dynamic_sensing_range") or 3000.0)
                    # Dynamic replan event counter for logging
                    event_counter = 0

                    def _replan_cb(cur_pos, cur_yaw_deg, active_obs):
                        # rebuild graph if needed and run the selected global planner
                        nonlocal samples, graph_type
                        nonlocal opt_alg
                        nonlocal event_counter
                        nonlocal local_context
                        event_counter += 1
                        ev_id = event_counter
                        # Open log in append mode
                        def _log_line(s: str):
                            try:
                                with open("log.txt", "a", encoding="utf-8") as lf:
                                    lf.write(s + "\n")
                            except Exception:
                                pass
                        _log_line("")
                        _log_line(f"[Dynamic Replan #{ev_id}] pos={tuple(map(lambda v: round(float(v),1), cur_pos))} yaw={cur_yaw_deg:.1f}°")
                        reason_tag = f"replan#{ev_id}"
                        plan_start_time = time.perf_counter()

                        def _finalize_result(path_to_follow, raw_nodes, meta, label_hint=None):
                            if hybrid_exporter is not None and path_to_follow is not None and len(path_to_follow) >= 2:
                                lbl = label_hint or local_label or (selected_name or cfg.get("global_algorithm") or "Path")
                                try:
                                    hybrid_exporter.export(path_to_follow, lbl, reason=reason_tag)
                                except Exception:
                                    pass
                            duration = time.perf_counter() - plan_start_time
                            path_len = None
                            if path_to_follow is not None and len(path_to_follow) >= 2:
                                try:
                                    path_len = path_length(path_to_follow)
                                except Exception:
                                    path_len = None
                            goal_tuple = tuple(cfg.get("goal") or ())
                            if path_len is not None:
                                _log_line(f"[Dynamic Replan #{ev_id}] yeni rota uzunlugu={path_len:.2f} m hesaplama_suresi={duration:.3f} s hedef={goal_tuple}")
                            else:
                                _log_line(f"[Dynamic Replan #{ev_id}] rota olusamadi hesaplama_suresi={duration:.3f} s hedef={goal_tuple}")
                            return path_to_follow, raw_nodes, meta

                        if local_context is not None:
                            local_context.update_obstacles(active_obs)
                        plan_start = tuple(cur_pos)
                        plan_goal = tuple(cfg["goal"])
                        subtargets_override = None
                        corridor_payload = None
                        if local_context is not None:
                            plan_start = tuple(local_context.prepare_start_state(cur_pos, cur_yaw_deg, sim_speed))
                            plan_goal = tuple(local_context.choose_local_target(plan_start))
                            subtargets_override = local_context.subtargets(plan_start) or None
                            corridor_payload = local_context.corridor_payload()
                        plan_start_tuple = tuple(plan_start)
                        plan_goal_tuple = tuple(plan_goal)


                        # 1) Try local planner first (APF / DWA / graph-based wrappers)
                        local_alg = (cfg.get('local_algorithm') or '').strip()
                        lp_path = None
                        lp_smooth = None
                        lp_raw_len = None
                        lp_smooth_len = None
                        local_used_flag = None
                        local_needs_graph = False
                        local_params = dict(cfg)
                        local_params['current_yaw_deg'] = cur_yaw_deg
                        local_params['current_speed'] = sim_speed
                        if subtargets_override:
                            local_params['local_subtargets'] = subtargets_override
                        if corridor_payload:
                            local_params['safe_flight_corridor'] = corridor_payload
                        escape_pref = str(cfg.get("dynamic_escape_mode") or "global").lower()
                        if local_alg:
                            try:
                                import time as _t
                                t0l = _t.perf_counter()
                                lp_path, lp_nodes = plan_local_path(local_alg, plan_start_tuple, plan_goal_tuple, bounds, active_obs, local_params)
                                tl = (_t.perf_counter() - t0l)
                                if lp_path is not None and len(lp_path) >= 2:
                                    if local_context is not None:
                                        lp_path, directive = local_context.post_process_local_path(plan_start_tuple, lp_path)
                                        if directive is not None:
                                            tgt = tuple(round(float(v), 1) for v in directive.target)
                                            _log_line(f"  Latency[{directive.mode}] target={tgt} cross_track={directive.cross_track_error:.1f} m")
                                    if lp_path is not None and len(lp_path) >= 2:
                                        from path_planner.utils import path_length as _plen
                                        lp_raw_len = _plen(lp_path)
                                        local_used_flag = local_alg
                                        _log_line(f"  Local({local_alg}) time={tl*1000.0:.1f} ms raw_len={lp_raw_len:.2f} m")
                                    else:
                                        _log_line(f"  Local({local_alg}) rejected by corridor/latency constraints")
                                else:
                                    _log_line(f"  Local({local_alg}) failed time={tl*1000.0:.1f} ms")
                                if lp_path is not None and len(lp_path) >= 2 and use_smooth and (cfg.get('curve_smoothing') or '').strip():
                                    final_path = lp_path
                                    curve_alg = (cfg.get('curve_smoothing') or '').lower()
                                    num_pts = int(cfg.get('curve_num_pts') or 200)
                                    try:
                                        if curve_alg in ['b_spline', 'bspline', 'b-spline']:
                                            degree = int(cfg.get('b_spline_degree') or 3)
                                            final_path = bspline_smooth(
                                                np.array(lp_path), degree=degree, num_pts=num_pts,
                                                r_min=cfg['r_min'], speed=cfg['speed'],
                                                max_pitch_deg=cfg['max_pitch_deg'], max_roll_deg=cfg['max_roll_deg'], max_yaw_deg=cfg['max_yaw_deg'],
                                                start_yaw_deg=cur_yaw_deg
                                            )
                                        elif curve_alg in ['bezier', 'catmullrom', 'catmull-rom']:
                                            tension = float(cfg.get('bezier_tension') or 0.0)
                                            final_path = bezier_smooth(
                                                np.array(lp_path), num_pts=num_pts, tension=tension,
                                                r_min=cfg['r_min'], speed=cfg['speed'],
                                                max_pitch_deg=cfg['max_pitch_deg'], max_roll_deg=cfg['max_roll_deg'], max_yaw_deg=cfg['max_yaw_deg'],
                                                start_yaw_deg=cur_yaw_deg
                                            )
                                        elif curve_alg in ['dubins', 'dubins_like', 'fillet']:
                                            arc_samp = int(cfg.get('dubins_arc_samples') or 10)
                                            final_path = dubins_smooth(
                                                np.array(lp_path), num_pts=num_pts,
                                                r_min=cfg['r_min'], speed=cfg['speed'],
                                                max_pitch_deg=cfg['max_pitch_deg'], max_roll_deg=cfg['max_roll_deg'], max_yaw_deg=cfg['max_yaw_deg'],
                                                start_yaw_deg=cur_yaw_deg, arc_samples_per_90deg=arc_samp
                                            )
                                        elif curve_alg in ['euler_spiral', 'clothoid', 'eulerspiral']:
                                            ewin = float(cfg.get('euler_window') or 400.0)
                                            eco = int(cfg.get('euler_samples_per_corner') or 40)
                                            final_path = euler_spiral_smooth(
                                                np.array(lp_path), num_pts=num_pts,
                                                euler_window=ewin, samples_per_corner=eco,
                                                r_min=cfg['r_min'], speed=cfg['speed'],
                                                max_pitch_deg=cfg['max_pitch_deg'], max_roll_deg=cfg['max_roll_deg'], max_yaw_deg=cfg['max_yaw_deg'],
                                                start_yaw_deg=cur_yaw_deg
                                            )
                                        lp_smooth = final_path
                                        from path_planner.utils import path_length as _plen
                                        lp_smooth_len = _plen(lp_smooth)
                                        _log_line(f"  Local({local_alg}) smooth_len={lp_smooth_len:.2f} m")
                                    except Exception:
                                        pass
                            except ValueError as exc:
                                if 'graph_required' in str(exc).lower():
                                    local_needs_graph = True
                                else:
                                    _log_line(f"  Local({local_alg}) exception: {exc}")
                            except Exception as exc:
                                _log_line(f"  Local({local_alg}) exception: {exc}")
# 2) Fallback to global replanning (A*/Theta*/Lazy-Theta*/Dijkstra)
                        # Build graph according to optimization algorithm
                        new_samples, new_graph, new_graph_type = samples, None, graph_type
                        if opt_alg == "prm":
                            # reuse existing samples; rebuild edges wrt active_obs
                            new_graph = build_prm(new_samples, k=int(cfg["k"]), obstacles=active_obs)
                            new_graph_type = "PRM-dyn"
                        elif opt_alg == "octree":
                            new_samples, new_graph = build_octree_graph(
                                bounds=bounds, obstacles=active_obs, start=cur_pos, goal=cfg["goal"],
                                k=int(cfg["k"]), max_depth=int(cfg["octree_max_depth"]), min_size=float(cfg["octree_min_size"]))
                            new_graph_type = "Octree-dyn"
                        else:
                            gres = cfg.get("grid_resolution") or [20, 20, 5]
                            try:
                                gres_t = (int(gres[0]), int(gres[1]), int(gres[2]))
                            except Exception:
                                gres_t = (20, 20, 5)
                            new_samples, new_graph = build_grid(bounds, resolution=gres_t, obstacles=active_obs)
                            new_graph_type = f"Grid-dyn {gres_t}"

                        local_only_mode = escape_pref in ("local", "local_only", "prefer_local", "local-first")
                        hybrid_mode = escape_pref in ("hybrid", "local_then_global", "local-then-global", "localhybrid", "local_then_dstar")
                        if local_only_mode and lp_path is not None and len(lp_path) >= 2:
                            local_used_flag = local_alg
                            meta = {
                                "local_algo_used": local_used_flag,
                                "local_points": lp_path,
                                "algo_label": f"Global: {cfg.get('global_algorithm')} | Local: {local_used_flag} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
                            }
                            chosen = lp_smooth if (use_smooth and lp_smooth is not None) else lp_path
                            label_hint = local_label or local_alg or selected_name or "Path"
                            return _finalize_result(chosen, lp_path, meta, label_hint=label_hint)

                        if local_alg and (lp_path is None or len(lp_path) < 2) and local_needs_graph:
                            try:
                                import time as _t
                                t0l = _t.perf_counter()
                                lp_path, lp_nodes = plan_local_path(local_alg, plan_start_tuple, plan_goal_tuple, bounds, active_obs, local_params, graph=new_graph, samples=new_samples)
                                tl = (_t.perf_counter() - t0l)
                                if lp_path is not None and len(lp_path) >= 2:
                                    if local_context is not None:
                                        lp_path, directive = local_context.post_process_local_path(plan_start_tuple, lp_path)
                                        if directive is not None:
                                            tgt = tuple(round(float(v), 1) for v in directive.target)
                                            _log_line(f"  Latency[{directive.mode}] target={tgt} cross_track={directive.cross_track_error:.1f} m")
                                    if lp_path is not None and len(lp_path) >= 2:
                                        from path_planner.utils import path_length as _plen
                                        lp_raw_len = _plen(lp_path)
                                        local_used_flag = local_alg
                                        _log_line(f"  Local({local_alg})[graph] time={tl*1000.0:.1f} ms raw_len={lp_raw_len:.2f} m")
                                    else:
                                        _log_line(f"  Local({local_alg})[graph] rejected by corridor/latency constraints")
                                else:
                                    _log_line(f"  Local({local_alg})[graph] failed time={tl*1000.0:.1f} ms")
                            except Exception as exc:
                                _log_line(f"  Local({local_alg}) graph exception: {exc}")
                            local_needs_graph = False

                        if lp_path is not None and len(lp_path) >= 2 and lp_smooth is None and use_smooth and (cfg.get("curve_smoothing") or "").strip():
                            final_path = lp_path
                            curve_alg = (cfg.get("curve_smoothing") or "").lower()
                            num_pts = int(cfg.get("curve_num_pts") or 200)
                            try:
                                if curve_alg in ["b_spline", "bspline", "b-spline"]:
                                    degree = int(cfg.get("b_spline_degree") or 3)
                                    final_path = bspline_smooth(
                                        np.array(lp_path), degree=degree, num_pts=num_pts,
                                        r_min=cfg["r_min"], speed=cfg["speed"],
                                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                        start_yaw_deg=cur_yaw_deg
                                    )
                                elif curve_alg in ["bezier", "catmullrom", "catmull-rom"]:
                                    tension = float(cfg.get("bezier_tension") or 0.0)
                                    final_path = bezier_smooth(
                                        np.array(lp_path), num_pts=num_pts, tension=tension,
                                        r_min=cfg["r_min"], speed=cfg["speed"],
                                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                        start_yaw_deg=cur_yaw_deg
                                    )
                                elif curve_alg in ["dubins", "dubins_like", "fillet"]:
                                    arc_samp = int(cfg.get("dubins_arc_samples") or 10)
                                    final_path = dubins_smooth(
                                        np.array(lp_path), num_pts=num_pts,
                                        r_min=cfg["r_min"], speed=cfg["speed"],
                                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                        start_yaw_deg=cur_yaw_deg, arc_samples_per_90deg=arc_samp
                                    )
                                elif curve_alg in ["euler_spiral", "clothoid", "eulerspiral"]:
                                    ewin = float(cfg.get("euler_window") or 400.0)
                                    eco = int(cfg.get("euler_samples_per_corner") or 40)
                                    final_path = euler_spiral_smooth(
                                        np.array(lp_path), num_pts=num_pts,
                                        euler_window=ewin, samples_per_corner=eco,
                                        r_min=cfg["r_min"], speed=cfg["speed"],
                                        max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                        start_yaw_deg=cur_yaw_deg
                                    )
                                lp_smooth = final_path
                                from path_planner.utils import path_length as _plen
                                lp_smooth_len = _plen(lp_smooth)
                                _log_line(f"  Local({local_alg}) smooth_len={lp_smooth_len:.2f} m")
                            except Exception:
                                pass

                        if hybrid_mode and lp_path is not None and len(lp_path) >= 2:
                            try:
                                from path_planner.utils import path_length as _plen
                                prev_start = plan_start_tuple
                                prev_goal = plan_goal_tuple
                                prev_yaw = cur_yaw_deg
                                plan_start_tuple = tuple(lp_path[-1])
                                plan_goal_tuple = tuple(cfg["goal"])
                                if len(lp_path) >= 2:
                                    a = np.asarray(lp_path[-2], dtype=float)
                                    b = np.asarray(lp_path[-1], dtype=float)
                                    cur_yaw_deg = math.degrees(heading_xy(a, b))
                                new_raw_path, _ = _run_global(selected_name or "A*")
                                plan_start_tuple = prev_start
                                plan_goal_tuple = prev_goal
                                cur_yaw_deg = prev_yaw
                                if new_raw_path is not None and len(new_raw_path) >= 2:
                                    combined = list(lp_path[:-1]) + list(new_raw_path)
                                    lp_path = combined
                                    lp_raw_len = _plen(lp_path)
                                    lp_smooth = None
                                    lp_smooth_len = None
                                    if use_smooth and (cfg.get("curve_smoothing") or "").strip():
                                        final_path = lp_path
                                        curve_alg = (cfg.get("curve_smoothing") or "").lower()
                                        num_pts = int(cfg.get("curve_num_pts") or 200)
                                        try:
                                            if curve_alg in ["b_spline", "bspline", "b-spline"]:
                                                degree = int(cfg.get("b_spline_degree") or 3)
                                                final_path = bspline_smooth(
                                                    np.array(lp_path), degree=degree, num_pts=num_pts,
                                                    r_min=cfg["r_min"], speed=cfg["speed"],
                                                    max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                    start_yaw_deg=cur_yaw_deg
                                                )
                                            elif curve_alg in ["bezier", "catmullrom", "catmull-rom"]:
                                                tension = float(cfg.get("bezier_tension") or 0.0)
                                                final_path = bezier_smooth(
                                                    np.array(lp_path), num_pts=num_pts, tension=tension,
                                                    r_min=cfg["r_min"], speed=cfg["speed"],
                                                    max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                    start_yaw_deg=cur_yaw_deg
                                                )
                                            elif curve_alg in ["dubins", "dubins_like", "fillet"]:
                                                arc_samp = int(cfg.get("dubins_arc_samples") or 10)
                                                final_path = dubins_smooth(
                                                    np.array(lp_path), num_pts=num_pts,
                                                    r_min=cfg["r_min"], speed=cfg["speed"],
                                                    max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                    start_yaw_deg=cur_yaw_deg, arc_samples_per_90deg=arc_samp
                                                )
                                            elif curve_alg in ["euler_spiral", "clothoid", "eulerspiral"]:
                                                ewin = float(cfg.get("euler_window") or 400.0)
                                                eco = int(cfg.get("euler_samples_per_corner") or 40)
                                                final_path = euler_spiral_smooth(
                                                    np.array(lp_path), num_pts=num_pts,
                                                    euler_window=ewin, samples_per_corner=eco,
                                                    r_min=cfg["r_min"], speed=cfg["speed"],
                                                    max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                    start_yaw_deg=cur_yaw_deg
                                                )
                                            lp_smooth = final_path
                                            lp_smooth_len = _plen(lp_smooth)
                                            _log_line(f"  Local({local_alg}+{selected_name}) smooth_len={lp_smooth_len:.2f} m")
                                        except Exception:
                                            pass
                                    combined_label = f"{local_alg}+{selected_name}"
                                    meta = {
                                        "local_algo_used": combined_label,
                                        "local_points": lp_path,
                                        "algo_label": f"Global: {selected_name} | Local: {combined_label} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
                                    }
                                    chosen = lp_smooth if (use_smooth and lp_smooth is not None) else lp_path
                                    label_hint = local_label or combined_label or selected_name or "Path"
                                    return _finalize_result(chosen, lp_path, meta, label_hint=label_hint)
                            except Exception as exc:
                                _log_line(f"  Hybrid local->global exception: {exc}")

                        # pick algorithm
                        def _run_global(name):
                            if name == "A*":
                                return astar_search(new_graph, new_samples,
                                                    start=np.array(plan_start_tuple), goal=np.array(plan_goal_tuple),
                                                    r_min=cfg["r_min"], speed=cfg["speed"],
                                                    max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                    obstacles=active_obs, start_yaw_deg=cur_yaw_deg)
                            if name == "Theta*":
                                return theta_star_search(new_graph, new_samples,
                                                         start=np.array(plan_start_tuple), goal=np.array(plan_goal_tuple),
                                                         r_min=cfg["r_min"], speed=cfg["speed"],
                                                         max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                         obstacles=active_obs, start_yaw_deg=cur_yaw_deg,
                                                         use_cone=bool(cfg.get("theta_use_cone")),
                                                         cone_deg=float(cfg.get("theta_cone_deg")),
                                                         max_los_dist=cfg.get("theta_max_los_dist"))
                            if name == "LazyTheta*":
                                return lazy_theta_star_search(new_graph, new_samples,
                                                             start=np.array(plan_start_tuple), goal=np.array(plan_goal_tuple),
                                                             r_min=cfg["r_min"], speed=cfg["speed"] ,
                                                             max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                             obstacles=active_obs, start_yaw_deg=cur_yaw_deg,
                                                             use_cone=bool(cfg.get("lazy_theta_use_cone")),
                                                             cone_deg=float(cfg.get("lazy_theta_cone_deg")),
                                                             max_los_dist=cfg.get("lazy_theta_max_los_dist"))
                            if name == "Dijkstra":
                                return dijkstra_search(new_graph, new_samples,
                                                       start=np.array(plan_start_tuple), goal=np.array(plan_goal_tuple),
                                                       r_min=cfg["r_min"], speed=cfg["speed"],
                                                       max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                       obstacles=active_obs, start_yaw_deg=cur_yaw_deg)
                            if name == "D*Lite":
                                return dstar_lite_search(new_graph, new_samples,
                                                         start=np.array(plan_start_tuple), goal=np.array(plan_goal_tuple),
                                                         obstacles=active_obs,
                                                         max_pitch_deg=cfg["max_pitch_deg"],
                                                         r_min=cfg["r_min"], speed=cfg["speed"],
                                                         max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                         start_yaw_deg=cur_yaw_deg)
                            return None, {"time": 0.0, "expanded": 0}

                        import time as _t
                        t0g = _t.perf_counter()
                        new_raw_path, _ = _run_global(selected_name or "A*")
                        tg = (_t.perf_counter() - t0g)
                        try:
                            from path_planner.utils import path_length as _plen
                            if new_raw_path is not None and len(new_raw_path) >= 2:
                                gp_raw_len = _plen(new_raw_path)
                                _log_line(f"  Global({selected_name}) time={tg*1000.0:.1f} ms raw_len={gp_raw_len:.2f} m")
                            else:
                                _log_line(f"  Global({selected_name}) failed time={tg*1000.0:.1f} ms")
                        except Exception:
                            pass
                        if new_raw_path is None or len(new_raw_path) < 2:
                            # If global failed but local exists, try to use local
                            if local_alg and lp_path is not None and len(lp_path) >= 2:
                                local_used_flag = local_alg
                                meta = {
                                    "local_algo_used": local_used_flag,
                                    "local_points": lp_path,
                                }
                                # Compose label for visualization
                                _smooth_lab = (cfg.get("curve_smoothing") or "off")
                                meta["algo_label"] = f"Global: {selected_name} | Local: {local_used_flag} | Smoothing: {_smooth_lab}"
                                chosen_path = (lp_smooth if (use_smooth and lp_smooth is not None) else lp_path)
                                label_hint = local_label or local_alg or selected_name or "Path"
                                return _finalize_result(chosen_path, lp_path, meta, label_hint=label_hint)
                            meta = {"local_algo_used": "FAILED", "local_points": None,
                                    "algo_label": f"Global: {selected_name} | Local: FAILED | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"}
                            return None, None, meta
                        if local_context is not None and new_raw_path is not None and len(new_raw_path) >= 2:
                            local_context.update_global_path(new_raw_path)
                        # Optional smoothing for display
                        final_path = new_raw_path
                        if use_smooth and (cfg.get("curve_smoothing") or "").strip():
                            curve_alg = (cfg.get("curve_smoothing") or "").lower()
                            num_pts = int(cfg.get("curve_num_pts") or 200)
                            try:
                                if curve_alg in ["b_spline", "bspline", "b-spline"]:
                                    degree = int(cfg.get("b_spline_degree") or 3)
                                    final_path = bspline_smooth(np.array(new_raw_path), degree=degree, num_pts=num_pts,
                                                                r_min=cfg["r_min"], speed=cfg["speed"],
                                                                max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                                start_yaw_deg=cur_yaw_deg)
                                elif curve_alg in ["bezier", "catmullrom", "catmull-rom"]:
                                    tension = float(cfg.get("bezier_tension") or 0.0)
                                    final_path = bezier_smooth(np.array(new_raw_path), num_pts=num_pts, tension=tension,
                                                               r_min=cfg["r_min"], speed=cfg["speed"],
                                                               max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                               start_yaw_deg=cur_yaw_deg)
                                elif curve_alg in ["dubins", "dubins_like", "fillet"]:
                                    arc_samp = int(cfg.get("dubins_arc_samples") or 10)
                                    final_path = dubins_smooth(np.array(new_raw_path), num_pts=num_pts,
                                                               r_min=cfg["r_min"], speed=cfg["speed"],
                                                               max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                               start_yaw_deg=cur_yaw_deg, arc_samples_per_90deg=arc_samp)
                                elif curve_alg in ["euler_spiral", "clothoid", "eulerspiral"]:
                                    ewin = float(cfg.get("euler_window") or 400.0)
                                    eco = int(cfg.get("euler_samples_per_corner") or 40)
                                    final_path = euler_spiral_smooth(np.array(new_raw_path), num_pts=num_pts,
                                                                     euler_window=ewin, samples_per_corner=eco,
                                                                     r_min=cfg["r_min"], speed=cfg["speed"],
                                                                     max_pitch_deg=cfg["max_pitch_deg"], max_roll_deg=cfg["max_roll_deg"], max_yaw_deg=cfg["max_yaw_deg"],
                                                                     start_yaw_deg=cur_yaw_deg)
                            except Exception:
                                pass
                        try:
                            from path_planner.utils import path_length as _plen
                            gp_smooth = final_path
                            gp_smooth_len = _plen(gp_smooth)
                            _log_line(f"  Global({selected_name}) smooth_len={gp_smooth_len:.2f} m")
                        except Exception:
                            gp_smooth = final_path
                            gp_smooth_len = None
                        # Prefer global; if local exists and is shorter after smoothing, switch
                        if local_alg and lp_path is not None and len(lp_path) >= 2:
                            try:
                                if use_smooth and lp_smooth is not None and gp_smooth is not None and lp_smooth_len is not None and gp_smooth_len is not None:
                                    if lp_smooth_len + 1e-6 < gp_smooth_len:
                                        _log_line("  Decision: using Local path (shorter smoothed)")
                                        local_used_flag = local_alg
                                        meta = {
                                            "local_algo_used": local_used_flag,
                                            "local_points": lp_path,
                                            "algo_label": f"Global: {selected_name} | Local: {local_used_flag} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
                                        }
                                        return _finalize_result(lp_smooth, lp_path, meta, label_hint=(local_label or local_alg or selected_name))
                                else:
                                    # compare raw
                                    if lp_raw_len is not None and gp_raw_len is not None and lp_raw_len + 1e-6 < gp_raw_len:
                                        _log_line("  Decision: using Local path (shorter raw)")
                                        local_used_flag = local_alg
                                        meta = {
                                            "local_algo_used": local_used_flag,
                                            "local_points": lp_path,
                                            "algo_label": f"Global: {selected_name} | Local: {local_used_flag} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
                                        }
                                        return _finalize_result(lp_path, lp_path, meta, label_hint=(local_label or local_alg or selected_name))
                            except Exception:
                                pass
                        # Use global path; report local status
                        lid = local_alg or "Global-only"
                        if local_alg and (lp_path is None or len(lp_path) < 2):
                            lid = f"{local_alg}(failed)"
                        meta = {
                            "local_algo_used": lid,
                            "local_points": (lp_path if (lp_path is not None and len(lp_path) >= 2) else None),
                            "algo_label": f"Global: {selected_name} | Local: {lid} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
                        }
                        return _finalize_result(gp_smooth, new_raw_path, meta, label_hint=(selected_name or cfg.get("global_algorithm") or "Path"))

                    dynamic_cfg = {
                        "sensing_range": sensing,
                        "obstacles": cfg.get("dynamic_obstacles") or []
                    }
                    # Build meta label including global/local and smoothing for title/legend
                    _local_used = cfg.get("local_algorithm") or "Global-only"
                    _smooth_name = (cfg.get("curve_smoothing") or "off")
                    _algo_label = f"Global: {cfg['global_algorithm']} | Local: {_local_used or 'NONE'} | Smoothing: {_smooth_name}"
                    animate_dynamic_simulation(
                        bounds, obstacles, samples,
                        path=selected_path,
                        speed=sim_speed, dt=dt, show_plot=sim_show_plot, params=cfg,
                        graph_type=graph_type, algo_label=selected_name or "Path",
                        playback_speed=playback, agent_type=agent_kind, uav_scale=uav_scale,
                        algo_nodes=nodes_for_overlay, nodes_label=(f"{selected_name} nodes" if selected_name else "nodes"),
                        dynamic_cfg=dynamic_cfg, replan_cb=_replan_cb,
                        local_planner_points=None,
                        algo_meta={"algo_label": _algo_label, "local_algo_used": _local_used},
                        media_dir=cfg.get("simulation_output_dir"),
                        media_prefix=cfg.get("simulation_output_prefix") or selected_name or "Path",
                        save_media=save_media_flag
                    )
                else:
                    _local_used = cfg.get("local_algorithm") or "Global-only"
                    _smooth_name = (cfg.get("curve_smoothing") or "off")
                    _algo_label = f"Global: {cfg['global_algorithm']} | Local: {_local_used or 'NONE'} | Smoothing: {_smooth_name}"
                    animate_simulation(
                        bounds, obstacles, samples,
                        path=selected_path,
                        speed=sim_speed,
                        dt=dt,
                        show_plot=sim_show_plot,
                        params=cfg, graph_type=graph_type, algo_label=selected_name or "Path",
                        playback_speed=playback,
                        agent_type=agent_kind,
                        uav_scale=uav_scale,
                        algo_nodes=nodes_for_overlay,
                        nodes_label=(f"{selected_name} nodes" if selected_name else "nodes"),
                        local_planner_points=None,
                        algo_meta={"algo_label": _algo_label, "local_algo_used": _local_used},
                        media_dir=cfg.get("simulation_output_dir"),
                        media_prefix=cfg.get("simulation_output_prefix") or selected_name or "Path",
                        save_media=save_media_flag
                    )
            else:
                print("No valid path for simulation; falling back to static visualization.")
                _desc_label = f"Global: {cfg['global_algorithm']} | Local: {(cfg.get('local_algorithm') or 'Global-only')} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
                plot_3d_scene(
                    bounds, obstacles, samples,
                    raw_path=a_path, smooth_path=a_smooth,
                    start=cfg["start"], goal=cfg["goal"], show_plot=cfg["show_plot"],
                    params=cfg, graph_type=graph_type,
                    astar_path=a_path,
                    theta_path=t_path, lazy_theta_path=lt_path,
                    theta_smooth_path=t_smooth, lazy_theta_smooth_path=lt_smooth,
                    dijkstra_path=d_path, dijkstra_smooth_path=d_smooth,
                    dstar_path=dl_path, dstar_smooth_path=dl_smooth,
                    dubins_path=da_path, dubins_smooth_path=da_smooth,
                    local_planner_points=None, algo_label=_desc_label
                )
        else:
            _desc_label = f"Global: {cfg['global_algorithm']} | Local: {(cfg.get('local_algorithm') or 'Global-only')} | Smoothing: {(cfg.get('curve_smoothing') or 'off')}"
            plot_3d_scene(
                bounds, obstacles, samples,
                raw_path=a_path, smooth_path=a_smooth,
                start=cfg["start"], goal=cfg["goal"], show_plot=cfg["show_plot"],
                params=cfg, graph_type=graph_type,
                astar_path=a_path,
                theta_path=t_path, lazy_theta_path=lt_path,
                theta_smooth_path=t_smooth, lazy_theta_smooth_path=lt_smooth,
                dijkstra_path=d_path, dijkstra_smooth_path=d_smooth,
                dstar_path=dl_path, dstar_smooth_path=dl_smooth,
                dubins_path=da_path, dubins_smooth_path=da_smooth,
                local_planner_points=None, algo_label=_desc_label
            )


if __name__ == "__main__":
    main()
