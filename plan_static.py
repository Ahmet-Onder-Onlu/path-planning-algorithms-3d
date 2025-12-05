#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _load_obstacles_with_hazards(cfg):
    obstacles = list(cfg.get("obstacles") or [])
    hazard_cfg = cfg.get("hazard_fetch") or {}
    hazards = []
    if bool(hazard_cfg.get("enabled")):
        origin_lat = cfg.get("origin_lat", cfg.get("ardupilot_origin_lat"))
        origin_lon = cfg.get("origin_lon", cfg.get("ardupilot_origin_lon"))
        origin_alt = cfg.get("origin_alt", cfg.get("ardupilot_origin_alt"))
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

def _plot_png(bounds, obstacles, samples, raw_path, smooth_path, start, goal, out_path: Path):
    fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111, projection="3d")
    for obs in obstacles or []:
        if is_polygon_obstacle(obs):
            try:
                verts = polygon_vertices(obs)
                zmin, zmax = polygon_z_range(obs)
            except ValueError:
                continue
            xs = np.append(verts[:, 0], verts[0, 0])
            ys = np.append(verts[:, 1], verts[0, 1])
            ax.plot(xs, ys, np.full_like(xs, zmin), color="gray", alpha=0.6)
            ax.plot(xs, ys, np.full_like(xs, zmax), color="gray", alpha=0.6)
            continue
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size >= 6:
            xmin,ymin,zmin,xmax,ymax,zmax = arr[:6]
            xs=[xmin,xmax,xmax,xmin,xmin]; ys=[ymin,ymin,ymax,ymax,ymin]
            ax.plot(xs,ys,[zmin]*5,color="gray",alpha=0.7); ax.plot(xs,ys,[zmax]*5,color="gray",alpha=0.7)
        elif arr.size >= 5:
            ox,oy,oz0,r,h = arr[:5]; ts=np.linspace(0,2*np.pi,80)
            cx=ox+r*np.cos(ts); cy=oy+r*np.sin(ts)
            ax.plot(cx,cy,np.full_like(cx,oz0),color="#777",alpha=0.5)
            ax.plot(cx,cy,np.full_like(cx,oz0+h),color="#777",alpha=0.5)
    if samples:
        pts=np.asarray(samples,float); ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=5,c="#ccc",alpha=0.3)
    if raw_path is not None and len(raw_path)>1:
        rp=np.asarray(raw_path,float); ax.plot(rp[:,0],rp[:,1],rp[:,2],"-",color="orange",lw=1.5,label="Raw")
    if smooth_path is not None and len(smooth_path)>1:
        sp=np.asarray(smooth_path,float); ax.plot(sp[:,0],sp[:,1],sp[:,2],"-",color="green",lw=1.2,label="B-spline")
    ax.scatter([start[0]],[start[1]],[start[2]],c="green",s=60,marker="o",label="Start")
    ax.scatter([goal[0]],[goal[1]],[goal[2]],c="magenta",s=60,marker="s",label="Goal")
    ax.set_xlim(bounds[0]); ax.set_ylim(bounds[1]); ax.set_zlim(bounds[2])
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)"); ax.legend(loc="upper left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out_path,dpi=150); plt.close(fig)

def _run_single(algo: str, graph, samples, start, goal, obstacles, kinematic, out_dir: Path, bounds, start_yaw_deg, waypoint_axis_spacing=None):
    algo = algo.strip().lower()
    r_min = kinematic["r_min"]; speed = kinematic["speed"]
    max_pitch_deg = kinematic["max_pitch_deg"]; max_roll_deg = kinematic["max_roll_deg"]; max_yaw_deg = kinematic["max_yaw_deg"]
    t0 = time.perf_counter()
    path = None; stats = {}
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
                    comp_time = float(stats2.get("time", t_relax1 - t_relax0))
                    path_arr = np.asarray(path2, float)
                    smooth = bspline_smooth(path_arr,
                                            degree=3,
                                            num_pts=400,
                                            r_min=r_min, speed=speed,
                                            max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                                            start_yaw_deg=start_yaw_deg)
                    png_path = out_dir / f"{algo_label}_path.png"
                    _plot_png(bounds, obstacles, samples, path_arr, smooth, start, goal, png_path)
                    np.save(out_dir / f"{algo_label}_path.npy", np.asarray(smooth, float))
                    (out_dir / f"{algo_label}_path.json").write_text(
                        json.dumps({"algorithm": algo_label, "points_enu": np.asarray(smooth, float).tolist()}, indent=2), encoding="utf-8")
                    return {
                        "algo": algo_label,
                        "comp_time": comp_time,
                        "raw_path_len": float(path_length(path_arr)),
                        "smooth_path_len": float(path_length(np.asarray(smooth, float))),
                        "selected_nodes": int(len(path_arr)),
                        "png": str(png_path),
                        "smooth": smooth,
                        "relaxed": True,
                    }
            except Exception:
                pass
        comp_time = float(stats.get("time", t1 - t0))
        return {"algo": algo_label, "comp_time": comp_time, "raw_path_len": 0.0, "smooth_path_len": 0.0, "selected_nodes": 0, "failed": f"{algo_label}: no path"}
    comp_time = float(stats.get("time", t1 - t0))

    path_arr = np.asarray(path, float)
    smooth = bspline_smooth(path_arr,
                            degree=3,
                            num_pts=400,
                            r_min=r_min, speed=speed,
                            max_pitch_deg=max_pitch_deg, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg,
                            start_yaw_deg=start_yaw_deg)
    # Optional resample by axis spacing for output waypoints
    final_path = smooth
    if waypoint_axis_spacing is not None:
        final_path = _resample_by_axis_spacing(np.asarray(smooth, float), waypoint_axis_spacing)

    # Outputs
    png_path = out_dir / f"{algo_label}_path.png"
    _plot_png(bounds, obstacles, samples, path_arr, final_path, start, goal, png_path)
    np.save(out_dir / f"{algo_label}_path.npy", np.asarray(final_path, float))
    (out_dir / f"{algo_label}_path.json").write_text(
        json.dumps({
            "algorithm": algo_label,
            "points_enu": np.asarray(final_path, float).tolist(),
        }, indent=2), encoding="utf-8")
    return {
        "algo": algo_label,
        "comp_time": comp_time,
        "raw_path_len": float(path_length(path_arr)),
        "smooth_path_len": float(path_length(np.asarray(final_path, float))),
        "selected_nodes": int(len(path_arr)),
        "png": str(png_path),
        "smooth": final_path,
    }


def main():
    ap=argparse.ArgumentParser(description="Static PRM + (D*Lite|Theta*) -> B-spline -> WPL+PNG")
    ap.add_argument("--params",type=str,required=True); ap.add_argument("--algo",type=str,default=None)
    args=ap.parse_args(); cfg=json.loads(Path(args.params).read_text(encoding="utf-8"))
    algo=(args.algo or cfg.get("global_algorithm") or "dstar").strip().lower()
    num_samples=int(cfg.get("num_samples",1500)); k=int(cfg.get("k",30))
    r_min=float(cfg.get("r_min",55.0)); speed=float(cfg.get("speed",50.0))
    max_pitch_deg=float(cfg.get("max_pitch_deg",12.0)); max_roll_deg=float(cfg.get("max_roll_deg",30.0)); max_yaw_deg=float(cfg.get("max_yaw_deg",30.0))
    start=_as_np3(cfg.get("start")); goal=_as_np3(cfg.get("goal")); start_yaw_deg=cfg.get("start_yaw_deg",None)
    obstacles=_load_obstacles_with_hazards(cfg); sampling_mode=(cfg.get("sampling_mode") or "gaussian").strip().lower()
    bias_ratio=float(cfg.get("obstacle_bias_ratio",0.5)); sigma_scale=float(cfg.get("obstacle_sigma_scale",1.0))
    seed=cfg.get("seed",None); 
    if seed is not None: np.random.seed(int(seed))
    bounds=_bounds_from_config(cfg, start, goal, obstacles)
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

    out_dir=Path("sim/output"); out_dir.mkdir(parents=True,exist_ok=True)
    origin_lat = cfg.get("origin_lat", cfg.get("ardupilot_origin_lat"))
    origin_lon = cfg.get("origin_lon", cfg.get("ardupilot_origin_lon"))
    origin_alt = cfg.get("origin_alt", cfg.get("ardupilot_origin_alt"))
    if origin_lat is None or origin_lon is None or origin_alt is None:
        raise ValueError("origin_lat/lon/alt must be provided for Mission Planner export")
    # Run one or both algorithms
    # Derive aero/kinematics (effective limits)
    kin = derive_kinematic_limits({**cfg, "r_min": r_min, "speed": speed, "max_roll_deg": max_roll_deg})
    r_min_eff = float(kin["r_min_eff"])
    speed_eff = float(kin["speed_eff"])
    algos = [algo] if algo != "both" else ["dstar", "theta"]
    waypoint_axis_spacing = cfg.get("waypoint_axis_spacing")
    rows = []
    for a in algos:
        res = _run_single(a, graph, samples, start, goal, obstacles,
                          {"r_min": r_min_eff, "speed": speed_eff, "max_pitch_deg": max_pitch_deg, "max_roll_deg": max_roll_deg, "max_yaw_deg": max_yaw_deg},
                          out_dir, bounds, start_yaw_deg, waypoint_axis_spacing=waypoint_axis_spacing)
        failed = bool(res.get("failed")) or (res.get("selected_nodes", 0) == 0) or (res.get("smooth") is None)
        if not failed:
            # Waypoints from smoothed path
            geo_pts = path_to_geo_points(res["smooth"], float(origin_lat), float(origin_lon), float(origin_alt))
            mission_path = out_dir / f"{res['algo']}_qgc.waypoints"
            write_qgc_wpl(geo_pts, mission_path, start_yaw_deg=start_yaw_deg)
            print(f"Waypoints -> {mission_path}"); print(f"PNG -> {res['png']}")
        else:
            print(f"{res.get('algo','algo')} failed or no path: {res.get('failed','no path')}")
        rows.append(res)

    # Write summary log table
    def fmt(f):
        return f"{f:.3f}"
    total_nodes = graph_nodes
    lines = []
    lines.append("Graph Summary:")
    lines.append(f"  bounds = X[{bounds[0][0]:.1f},{bounds[0][1]:.1f}], Y[{bounds[1][0]:.1f},{bounds[1][1]:.1f}], Z[{bounds[2][0]:.1f},{bounds[2][1]:.1f}]")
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
            lines.append(f"  axis_spacing = [{dx:.1f}, {dy:.1f}, {dz:.1f}] -> approx grid {nx} x {ny} x {nz} = {nx*ny*nz}")
        except Exception:
            pass
    lines.append(f"  nodes = {graph_nodes}, edges (directed) = {graph_edges}")
    # Derived kinematics summary
    lines.append(f"  r_min_eff = {kin['r_min_eff']:.2f} m (roll-limit {kin['r_min_roll']:.2f} m)")
    lines.append(f"  V_stall = {kin['v_stall']:.2f} m/s, V_stall_turn(phi_max) = {kin['v_stall_turn']:.2f} m/s, speed_used = {speed_eff:.2f} m/s")
    lines.append(f"  turn_rate_max = {kin['turn_rate_max']:.4f} rad/s")
    lines.append(f"  sampling_time = {fmt(sampling_time)} s, build_time = {fmt(build_time)} s, total = {fmt(graph_time)} s")
    lines.append("")
    lines.append("Results:")
    header = f"{'Algo':8} | {'CompTime[s]':12} | {'PathLen[m]':12} | {'Selected/Total':16} | {'Percent':8}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in rows:
        percent = 100.0 * (r["selected_nodes"] / max(1, total_nodes))
        row = f"{r['algo']:8} | {fmt(r['comp_time']):12} | {fmt(r['smooth_path_len']):12} | {r['selected_nodes']:>4}/{total_nodes:<11} | {fmt(percent):>7}%"
        if r.get("failed"):
            row += "  (FAILED)"
        if r.get("relaxed"):
            row += "  (RELAXED)"
        lines.append(row)
    Path("log.txt").write_text("\n".join(lines), encoding="utf-8")

if __name__=="__main__":
    main()
