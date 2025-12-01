#!/usr/bin/env python3
"""
Matplotlib-based TTC/FSM demonstration.

Runs the CollisionAvoidanceFSM entirely offline (no SITL), simulates a moving
obstacle/second UAV, and visualises how the state machine switches between
velocity escapes, local replans, and full D* Lite replans. The executed path
(global + local segments) is exported as a Mission Planner waypoint file.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_planner.graphs.prm import build_prm, sample_free, sample_free_obstacle_biased
from path_planner.graphs.grid_graph import build_grid
from path_planner.graphs.octree import build_octree_graph
from path_planner.global_paths.dstar_lite import dstar_lite_search
from path_planner.integration.hybrid_fsm import (
    CollisionAvoidanceFSM,
    ObstacleTrack,
    TelemetryState,
)
from path_planner.local_planner import plan_local_path
from sim.ardupilot.bridge import export_path_for_ardupilot
from path_planner.curves.b_spline import bspline_smooth
from path_planner.curves.dubins import dubins_smooth


def _ensure_tuple(pt) -> Tuple[float, float, float]:
    arr = np.asarray(pt, dtype=float).reshape(-1)
    if arr.size < 3:
        raise ValueError("Point must have 3 elements")
    return float(arr[0]), float(arr[1]), float(arr[2])


def _load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _coalesce_path(path: Sequence[Sequence[float]], min_dist: float = 80.0):
    if not path:
        return []
    pts = [tuple(map(float, path[0]))]
    last = np.array(pts[0], dtype=float)
    for pt in path[1:]:
        arr = np.array(pt, dtype=float)
        if float(np.linalg.norm(arr - last)) >= min_dist:
            pts.append(tuple(arr))
            last = arr
    if float(np.linalg.norm(last - np.asarray(path[-1], dtype=float))) > 1e-6:
        pts.append(tuple(map(float, path[-1])))
    return pts


def _sanitize_graph(graph):
    if graph is None:
        return {}
    canon = {}
    for k, vs in graph.items():
        try:
            ki = int(k)
        except Exception:
            continue
        canon[ki] = []
        for nb in vs or []:
            try:
                canon[ki].append(int(nb))
            except Exception:
                continue
    return canon


def _build_environment(cfg: dict):
    bounds = np.array(cfg.get("bounds") or [[0, 10000], [0, 10000], [0, 5000]], dtype=float)
    obstacles = cfg.get("obstacles") or []
    opt_alg = (cfg.get("optimization_algorithm") or "prm").strip().lower()

    if opt_alg == "prm":
        mode = (cfg.get("prm_sampling_mode") or "").strip().lower()
        if not mode:
            mode = "gaussian" if bool(cfg.get("prm_obstacle_bias")) else "uniform"
        if mode in {"gaussian", "obstacle_gaussian", "obstacle-biased", "obs", "biased"} and obstacles:
            ratio = float(cfg.get("prm_obstacle_bias_ratio") or 0.6)
            sigma = float(cfg.get("prm_obstacle_sigma_scale") or 2.0)
            samples = sample_free_obstacle_biased(bounds, obstacles, int(cfg["num_samples"]), ratio, sigma)
            graph_type = "PRM-obs-biased"
        else:
            samples = sample_free(bounds, obstacles, int(cfg["num_samples"]))
            graph_type = "PRM-uniform"
        graph = build_prm(samples, k=int(cfg["k"]), obstacles=obstacles)
    elif opt_alg == "octree":
        samples, graph = build_octree_graph(
            bounds=bounds,
            obstacles=obstacles,
            start=cfg["start"],
            goal=cfg["goal"],
            k=int(cfg["k"]),
            max_depth=int(cfg.get("octree_max_depth") or 64),
            min_size=float(cfg.get("octree_min_size") or 10.0),
        )
        graph_type = "Octree"
    else:  # Grid fallback
        gres = cfg.get("grid_resolution") or [20, 20, 5]
        try:
            gres_t = (int(gres[0]), int(gres[1]), int(gres[2]))
        except Exception:
            gres_t = (20, 20, 5)
        samples, graph = build_grid(bounds, resolution=gres_t, obstacles=obstacles)
        graph_type = "Grid"
    graph = _sanitize_graph(graph)
    return bounds, obstacles, samples, graph, graph_type


def _plan_global_path(cfg, graph, samples):
    start = np.asarray(cfg["start"], dtype=float)
    goal = np.asarray(cfg["goal"], dtype=float)
    path, _ = dstar_lite_search(
        graph,
        samples,
        start=start,
        goal=goal,
        r_min=float(cfg.get("r_min") or 50.0),
        speed=float(cfg.get("speed") or 50.0),
        max_pitch_deg=float(cfg.get("max_pitch_deg") or 12.0),
        max_roll_deg=float(cfg.get("max_roll_deg") or 30.0),
        max_yaw_deg=float(cfg.get("max_yaw_deg") or 30.0),
        obstacles=cfg.get("obstacles") or [],
        start_yaw_deg=cfg.get("start_yaw_deg"),
    )
    if not path or len(path) < 2:
        raise RuntimeError("D* Lite global path could not be found.")
    arr = np.asarray(path, dtype=float)
    curve_alg = (cfg.get("curve_smoothing") or "b_spline").strip().lower()
    if curve_alg in {"b_spline", "bspline", "b-spline"} and arr.shape[0] >= 3:
        num_pts = int(cfg.get("curve_num_pts") or 200)
        degree = int(cfg.get("b_spline_degree") or 3)
        arr = bspline_smooth(
            arr,
            degree=degree,
            num_pts=num_pts,
            r_min=float(cfg.get("r_min") or 50.0),
            speed=float(cfg.get("speed") or 50.0),
            max_pitch_deg=float(cfg.get("max_pitch_deg") or 12.0),
            max_roll_deg=float(cfg.get("max_roll_deg") or 30.0),
            max_yaw_deg=float(cfg.get("max_yaw_deg") or 30.0),
            start_yaw_deg=cfg.get("start_yaw_deg"),
        )
    return [tuple(map(float, p)) for p in arr]


class PathFollower:
    """Constant-speed path follower with re-plan support."""

    def __init__(self, path: Sequence[Sequence[float]], speed: float, dt: float):
        self.speed = float(speed)
        self.dt = float(dt)
        self.reset(path, _ensure_tuple(path[0]))

    def reset(self, path: Sequence[Sequence[float]], start_pos: Tuple[float, float, float]):
        pts = [tuple(map(float, p)) for p in path]
        if not pts or len(pts) < 2:
            raise ValueError("PathFollower requires >=2 points")
        pts[0] = tuple(start_pos)
        self.path = pts
        self.segment = 0
        self.offset = 0.0
        self.position = np.array(start_pos, dtype=float)
        self.finished = False

    def step(self):
        if self.finished:
            return self.position.copy(), np.zeros(3)
        remaining = self.speed * self.dt
        while remaining > 0 and self.segment < len(self.path) - 1:
            a = np.array(self.path[self.segment], dtype=float)
            b = np.array(self.path[self.segment + 1], dtype=float)
            seg_vec = b - a
            seg_len = float(np.linalg.norm(seg_vec))
            if seg_len < 1e-6:
                self.segment += 1
                self.offset = 0.0
                continue
            seg_dir = seg_vec / seg_len
            dist_left = seg_len - self.offset
            if remaining >= dist_left:
                remaining -= dist_left
                self.segment += 1
                self.offset = 0.0
                self.position = b
            else:
                self.offset += remaining
                self.position = a + seg_dir * self.offset
                remaining = 0.0
        if self.segment >= len(self.path) - 1:
            self.finished = True
        vel_dir = self._current_direction()
        return self.position.copy(), vel_dir * self.speed

    def _current_direction(self):
        if self.segment >= len(self.path) - 1:
            if len(self.path) < 2:
                return np.zeros(3)
            diff = np.array(self.path[-1]) - np.array(self.path[-2])
        else:
            diff = np.array(self.path[self.segment + 1]) - np.array(self.path[self.segment])
        n = float(np.linalg.norm(diff))
        return np.zeros(3) if n < 1e-6 else diff / n

    def reached_goal(self, goal: Sequence[float], tol: float = 150.0) -> bool:
        return float(np.linalg.norm(self.position - np.asarray(goal, dtype=float))) <= tol

    def current_direction(self):
        return self._current_direction()


@dataclass
class MovingTrack:
    start: np.ndarray
    velocity: np.ndarray
    spawn_time: float
    duration: float
    radius: float
    track_id: str

    @classmethod
    def from_spec(cls, spec: dict, idx: int) -> "MovingTrack":
        start = np.asarray(spec.get("start") or spec.get("position") or (0.0, 0.0, 0.0), dtype=float)
        vel = np.asarray(spec.get("velocity") or (0.0, 0.0, 0.0), dtype=float)
        return cls(
            start=start,
            velocity=vel,
            spawn_time=float(spec.get("spawn_time") or spec.get("time") or 0.0),
            duration=float(spec.get("duration") or spec.get("lifetime") or 45.0),
            radius=float(spec.get("radius") or 80.0),
            track_id=str(spec.get("id") or f"track_{idx}"),
        )

    def is_active(self, t: float) -> bool:
        return self.spawn_time <= t <= (self.spawn_time + self.duration)

    def position(self, t: float) -> np.ndarray:
        dt = max(0.0, t - self.spawn_time)
        return self.start + self.velocity * dt


class FSMMatplotlibDemo:
    def __init__(self, cfg: dict, ref_path, bounds, obstacles, graph, samples):
        self.cfg = cfg
        self.goal_path = [tuple(map(float, p)) for p in ref_path]
        self.current_ref = list(self.goal_path)
        self.speed = float(cfg.get("speed") or 50.0)
        self.dt = float(cfg.get("simulation_dt") or 0.2)
        self.goal = _ensure_tuple(cfg["goal"])
        self.follower = PathFollower(self.current_ref, self.speed, self.dt)
        self.fsm = CollisionAvoidanceFSM(cfg, bounds, obstacles, graph=graph, samples=samples, reference_path=self.current_ref)
        self.tracks = [MovingTrack.from_spec(spec, i) for i, spec in enumerate(cfg.get("dynamic_tracks") or [])]
        self.history = []
        self.executed_path: List[Tuple[float, float, float]] = []
        self.events: List[str] = []
        self._last_plan: List[Tuple[float, float, float]] = list(self.current_ref)
        self.predict_time = float(cfg.get("fsm_demo_predict_time") or 2.5)
        default_predict = self.speed * self.predict_time
        self.predict_distance = float(cfg.get("fsm_demo_predict_distance") or default_predict)
        self.lookahead_dist = float(cfg.get("fsm_demo_tail_lookahead") or max(self.predict_distance * 0.5, 250.0))
        self.export_spacing = float(cfg.get("fsm_demo_export_spacing") or 150.0)
        self.sensing_range = float(cfg.get("dynamic_sensing_range") or 8000.0)
        self._local_num_pts = int(cfg.get("local_dubins_num_pts") or 160)
        self._local_arc_samples = int(cfg.get("local_dubins_arc_samples") or 10)

    def _active_tracks(self, t: float) -> List[ObstacleTrack]:
        active = []
        for track in self.tracks:
            if not track.is_active(t):
                continue
            pos = track.position(t)
            active.append(ObstacleTrack(position=tuple(pos), velocity=tuple(track.velocity), radius=track.radius, track_id=track.track_id))
        return active

    def _tail_from_goal(self, anchor: Tuple[float, float, float]):
        ref = np.asarray(self.goal_path, dtype=float)
        if ref.size == 0:
            return [anchor]
        dists = np.linalg.norm(ref - np.asarray(anchor, dtype=float), axis=1)
        idx = int(np.argmin(dists))
        if self.lookahead_dist > 1e-3:
            accum = 0.0
            j = idx
            while j < len(ref) - 1 and accum < self.lookahead_dist:
                accum += float(np.linalg.norm(ref[j + 1] - ref[j]))
                j += 1
            idx = min(j, len(ref) - 1)
        tail = [tuple(anchor)]
        tail.extend(tuple(map(float, p)) for p in ref[idx + 1 :])
        if len(tail) < 2:
            tail.append(tuple(self.goal))
        return tail

    def _predict_anchor(self, current_pos, velocity_vec):
        direction = np.asarray(velocity_vec, dtype=float)
        n = float(np.linalg.norm(direction[:2]))
        if n < 1e-3:
            direction = self.follower.current_direction()
            n = float(np.linalg.norm(direction))
        if n < 1e-3:
            direction = np.array([1.0, 0.0, 0.0], dtype=float)
            n = 1.0
        direction = direction / n
        anchor = np.asarray(current_pos, dtype=float) + direction * self.predict_distance
        return tuple(anchor.tolist())

    def _apply_velocity_escape(self, current_pos, velocity_cmd):
        vx, vy, vz = velocity_cmd
        horizon = float(self.cfg.get("fsm_demo_velocity_horizon") or 3.0)
        steps = max(2, int(horizon / max(self.dt, 1e-3)))
        pts = [tuple(current_pos)]
        for i in range(1, steps + 1):
            dt = (i / steps) * horizon
            pts.append(
                (
                    float(current_pos[0] + vx * dt),
                    float(current_pos[1] + vy * dt),
                    float(current_pos[2] + vz * dt),
                )
            )
        pts = self._smooth_local_segment(pts)
        tail = self._tail_from_goal(pts[-1])
        new_plan = pts + tail[1:]
        self.current_ref = new_plan
        self.fsm.update_reference_path(new_plan)
        self.follower.reset(new_plan, current_pos)
        self.events.append("velocity_escape")
        self._last_plan = list(new_plan)

    def _apply_local_path(self, current_pos, local_path):
        pts = [tuple(map(float, p)) for p in local_path]
        if not pts:
            return
        anchor = self._predict_anchor(current_pos, self.follower.current_direction() * self.speed)
        pts[0] = tuple(current_pos)
        if len(pts) == 1 or float(np.linalg.norm(np.asarray(pts[1]) - np.asarray(current_pos))) < 1.0:
            pts.insert(1, anchor)
        pts = self._smooth_local_segment(pts)
        tail = self._tail_from_goal(pts[-1])
        new_plan = pts + tail[1:]
        self.current_ref = new_plan
        self.fsm.update_reference_path(new_plan)
        self.follower.reset(new_plan, current_pos)
        self.events.append("local_replan")
        self._last_plan = list(new_plan)

    def _apply_global_path(self, current_pos, global_path):
        pts = [tuple(map(float, p)) for p in global_path]
        if not pts:
            return
        anchor = self._predict_anchor(current_pos, self.follower.current_direction() * self.speed)
        pts[0] = tuple(current_pos)
        if len(pts) == 1 or float(np.linalg.norm(np.asarray(pts[1]) - np.asarray(current_pos))) < 1.0:
            pts.insert(1, anchor)
        self.goal_path = pts
        self.current_ref = pts
        self.fsm.update_reference_path(pts)
        self.follower.reset(pts, current_pos)
        self.events.append("global_replan")
        self._last_plan = list(pts)

    def _smooth_local_segment(self, pts: Sequence[Sequence[float]]):
        if not pts or len(pts) < 3:
            return [tuple(map(float, p)) for p in pts]
        arr = np.asarray(pts, dtype=float)
        smooth = dubins_smooth(
            arr,
            num_pts=max(self._local_num_pts, len(pts)),
            r_min=float(self.cfg.get("r_min") or 50.0),
            speed=self.speed,
            max_pitch_deg=float(self.cfg.get("max_pitch_deg") or 12.0),
            max_roll_deg=float(self.cfg.get("max_roll_deg") or 30.0),
            max_yaw_deg=float(self.cfg.get("max_yaw_deg") or 30.0),
            start_yaw_deg=self.cfg.get("start_yaw_deg"),
            arc_samples_per_90deg=self._local_arc_samples,
        )
        smooth[0] = np.asarray(pts[0], dtype=float)
        return [tuple(map(float, p)) for p in smooth]

    def simulate(self):
        max_time = float(self.cfg.get("fsm_demo_max_time") or 220.0)
        t = 0.0
        while t <= max_time and not self.follower.reached_goal(self.goal):
            pos, vel_vec = self.follower.step()
            telemetry = TelemetryState(
                position=tuple(pos),
                velocity=tuple(vel_vec),
                yaw_deg=float(math.degrees(math.atan2(vel_vec[1], vel_vec[0]))) if np.linalg.norm(vel_vec[:2]) > 1e-3 else 0.0,
                speed=self.speed,
                timestamp=t,
            )
            tracks = self._active_tracks(t)
            decision = self.fsm.evaluate(telemetry, tracks)
            if decision.velocity_command:
                self._apply_velocity_escape(tuple(pos), decision.velocity_command)
            elif decision.local_path:
                self._apply_local_path(tuple(pos), decision.local_path)
            elif decision.global_path:
                self._apply_global_path(tuple(pos), decision.global_path)
            self.executed_path.append(tuple(pos))
            if decision.velocity_command:
                mode_tag = "ESCAPE_VECTOR"
            elif decision.local_path:
                mode_tag = "TACTICAL_REPLAN"
            elif decision.state.name == "RECOVERY":
                mode_tag = "RECOVERY"
            else:
                mode_tag = "GLOBAL_CRUISE"

            track_positions = []
            for track in self.tracks:
                if track.is_active(t):
                    track_positions.append(tuple(track.position(t)))
                else:
                    track_positions.append(None)
            self.history.append(
                {
                    "time": t,
                    "state": decision.state.name,
                    "mode": mode_tag,
                    "note": decision.note,
                    "ttc": float(decision.ttc),
                    "position": tuple(pos),
                    "track_positions": track_positions,
                    "velocity_command": tuple(decision.velocity_command) if decision.velocity_command else None,
                    "local_path": [tuple(map(float, pt)) for pt in decision.local_path] if decision.local_path else None,
                    "global_path": [tuple(map(float, pt)) for pt in decision.global_path] if decision.global_path else None,
                    "profiling": dict(decision.profiling) if decision.profiling else None,
                }
            )
            t += self.dt
        return self.executed_path

    def final_path(self):
        if self._last_plan:
            return _coalesce_path(self._last_plan, min_dist=self.export_spacing)
        return _coalesce_path(self.executed_path, min_dist=self.export_spacing)

    def animate(self, show_plot: bool = True, out_file: Optional[str] = None):
        if not self.history:
            return
        ref = np.asarray(self.goal_path)
        exec_pts = np.asarray(self.executed_path)
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_title("FSM Dynamic Avoidance (Matplotlib)")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.grid(True, alpha=0.3)
        if ref.size:
            ax.plot(ref[:, 0], ref[:, 1], "--", color="gray", linewidth=1.2, label="D* Lite global path")
        agent_line, = ax.plot([], [], "-", color="tab:blue", linewidth=2.0, label="Executed path")
        agent_point, = ax.plot([], [], "o", color="tab:blue")
        track_markers = []
        for idx in range(len(self.tracks)):
            marker, = ax.plot([], [], "x", color="tab:red", markersize=8, label="Dynamic obstacle" if idx == 0 else "")
            track_markers.append(marker)
        state_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=12, bbox=dict(facecolor="white", alpha=0.8))
        detect_circle = plt.Circle((exec_pts[0, 0], exec_pts[0, 1]), self.sensing_range, fill=False, linestyle="--", color="tab:orange", alpha=0.4, label="Sensing range")
        ax.add_patch(detect_circle)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="upper left")

        def update(frame_idx):
            frame = self.history[frame_idx]
            if exec_pts.size:
                agent_line.set_data(exec_pts[: frame_idx + 1, 0], exec_pts[: frame_idx + 1, 1])
            pos = frame.get("position")
            if isinstance(pos, (tuple, list, np.ndarray)) and len(pos) >= 2:
                agent_point.set_data([pos[0]], [pos[1]])
                detect_circle.center = (pos[0], pos[1])
            for marker, pos in zip(track_markers, frame["track_positions"]):
                if pos is None:
                    marker.set_data([], [])
                else:
                    marker.set_data(pos[0], pos[1])
            state_text.set_text(f"t={frame['time']:.1f}s | state={frame['state']} | TTC={frame['ttc']:.1f}s")
            return [agent_line, agent_point, state_text, detect_circle, *track_markers]

        ani = FuncAnimation(fig, update, frames=len(self.history), interval=max(10, int(self.dt * 1000)), blit=False)
        if out_file:
            fps = max(1, int(round(1.0 / max(self.dt, 1e-3))))
            saved = False
            try:
                from matplotlib.animation import FFMpegWriter

                writer = FFMpegWriter(fps=fps)
                ani.save(out_file, writer=writer, dpi=120)
                print(f"[FSM] Animation saved via FFmpeg -> {out_file}")
                saved = True
            except Exception as exc:
                print(f"[FSM] FFmpeg writer failed ({exc}); trying PillowWriter.")
                try:
                    from matplotlib.animation import PillowWriter

                    alt_path = Path(out_file)
                    if alt_path.suffix.lower() != ".gif":
                        alt_path = alt_path.with_suffix(".gif")
                    ani.save(str(alt_path), writer=PillowWriter(fps=fps))
                    print(f"[FSM] Animation saved via PillowWriter -> {alt_path}")
                    saved = True
                except Exception as exc2:
                    print(f"[FSM] Animation save failed: {exc2}")
            if not saved:
                print("[FSM] Warning: animation could not be written.")
        if show_plot:
            plt.show()
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Matplotlib TTC/FSM demo (no SITL)")
    parser.add_argument("--params", type=str, default="examples/example_params.json", help="Parameter JSON path")
    parser.add_argument("--show-plot", action="store_true", help="Show Matplotlib animation window")
    parser.add_argument("--save-video", type=str, help="Optional MP4 output path")
    parser.add_argument("--export-waypoints", action="store_true", help="Export executed path to Mission Planner file")
    return parser.parse_args()


def run_demo(params_path: str,
             show_plot: bool = False,
             save_video: Optional[str] = None,
             export_waypoints: bool = False) -> dict:
    if not show_plot:
        try:
            plt.switch_backend("Agg")
        except Exception:
            pass
    print(f"[FSM] Loading parameters: {params_path}")
    cfg = _load_cfg(params_path)
    bounds, obstacles, samples, graph, graph_type = _build_environment(cfg)
    print(f"[FSM] Environment built with {graph_type} graph ({len(samples)} samples, {len(graph)} nodes).")
    if cfg.get("dynamic_tracks"):
        print(f"[FSM] Dynamic tracks: {len(cfg['dynamic_tracks'])} threat(s)")
    else:
        print("[FSM] Warning: dynamic_tracks empty; FSM will only consider static obstacles.")
    ref_path = _plan_global_path(cfg, graph, samples)
    print(f"[FSM] D* Lite reference path length: {len(ref_path)} waypoints")
    demo = FSMMatplotlibDemo(cfg, ref_path, bounds, obstacles, graph, samples)
    print("[FSM] Simulation running ...")
    executed = demo.simulate()
    print(f"[FSM] Simulation finished with {len(executed)} executed samples.")
    waypoint_meta = None
    if export_waypoints:
        export_path = demo.final_path()
        if export_path and len(export_path) >= 2:
            waypoint_meta = export_path_for_ardupilot(export_path, cfg, algo_label="fsm_demo_executed")
            print(f"[FSM] Exported {len(export_path)} waypoints (final plan) -> {waypoint_meta.get('mission_path')}")
        else:
            print("[FSM] Export skipped: final path empty.")
    if show_plot:
        print("[FSM] Matplotlib window opening (press ESC to close).")
    else:
        print("[FSM] Matplotlib display disabled (headless).")
    if save_video:
        print(f"[FSM] Saving animation to {save_video} ...")
    demo.animate(show_plot=bool(show_plot), out_file=save_video)
    print("[FSM] FSM Matplotlib demo complete.")
    return {
        "graph_type": graph_type,
        "executed_samples": len(executed),
        "waypoint_meta": waypoint_meta,
        "final_path": demo.final_path(),
    }


def main():
    args = parse_args()
    run_demo(
        args.params,
        show_plot=bool(args.show_plot),
        save_video=args.save_video,
        export_waypoints=bool(args.export_waypoints),
    )


if __name__ == "__main__":
    main()
