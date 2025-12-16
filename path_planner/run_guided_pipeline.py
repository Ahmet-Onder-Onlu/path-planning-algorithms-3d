#!/usr/bin/env python3
"""Run integrated pipeline and stream commands to ArduPilot GUIDED mode via MAVLink."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ is None or __package__ == "":  # pragma: no cover - script usage
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))

from path_planner.integration_example import IntegratedUAVNavigationPipeline
from path_planner.mavlink_bridge import MavlinkBridge
from path_planner.io.missionplanner import path_to_geo_points, write_qgc_wpl


def _load_json_list(path: Optional[str]) -> List[Any]:
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return [data]


def _plot_execution(global_path: List[np.ndarray], executed: List[np.ndarray],
                    states: List[str], hazards: List[Dict[str, Any]], out_path: Path) -> None:
    if not executed:
        return
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    g = np.asarray(global_path, dtype=float)
    ax.plot(g[:, 0], g[:, 1], g[:, 2], "--", color="#888888", label="Global Path")
    exe = np.asarray(executed, dtype=float)

    color_map = {
        "normal": ("#1565c0", "Global Takip"),
        "local_avoidance": ("#e53935", "Lokal Kaçış"),
        "recovery": ("#2e7d32", "L1 Dönüş"),
    }

    def _plot_state_segments(state_key: str, color: str, label: str) -> None:
        label_drawn = label in ax.get_legend_handles_labels()[1]
        segment: List[np.ndarray] = []
        for idx, point in enumerate(exe):
            if state_key == states_norm[idx]:
                segment.append(point)
            else:
                if len(segment) >= 2:
                    seg = np.asarray(segment)
                    ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, linewidth=2.4,
                            label=label if not label_drawn else "")
                    label_drawn = True
                segment = []
        if len(segment) >= 2:
            seg = np.asarray(segment)
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, linewidth=2.4,
                    label=label if not label_drawn else "")

    if states and len(states) == len(exe):
        states_norm = [str(s or "").lower() for s in states]
        states_norm = [s if s in color_map else "normal" for s in states_norm]
        for key, (clr, lbl) in color_map.items():
            _plot_state_segments(key, clr, lbl)
    else:
        ax.plot(exe[:, 0], exe[:, 1], exe[:, 2], "-", color="#0066cc", linewidth=1.8, label="Executed")

    # Plot hazard polygons (top faces)
    for hz in hazards:
        if isinstance(hz, dict) and hz.get("type") == "polygon":
            verts = np.asarray(hz.get("vertices"), dtype=float)
            if verts.ndim == 2 and verts.shape[1] >= 2:
                z_min = float(hz.get("z_min", 0.0))
                z_max = float(hz.get("z_max", z_min + 100.0))
                closed = np.vstack([verts, verts[0]])
                ax.plot(closed[:, 0], closed[:, 1], np.full(len(closed), z_min), color="#999999", alpha=0.4)
                ax.plot(closed[:, 0], closed[:, 1], np.full(len(closed), z_max), color="#999999", alpha=0.4)

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.legend(loc="upper left")
    ax.set_title("Global + Local Avoidance Execution")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _write_execution_log(log_path: Path, records: List[Dict[str, Any]]) -> None:
    lines = ["Guided Pipeline Execution Log"]
    for rec in records:
        ts = time.strftime("%H:%M:%S", time.localtime(rec.get("timestamp", time.time())))
        lines.append(
            f"[{rec['step']:03d}] {ts} state={rec['state']:<15} speed={rec['speed_mps']:.2f} m/s "
            f"dist={rec['waypoint_distance']:.1f} m risk={rec.get('risk', False)}"
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream integrated planner commands to ArduPilot via MAVLink")
    parser.add_argument("--path-json", required=True, help="global_output/...dstarlite_path.json from plan_static")
    parser.add_argument("--config", default="examples/recovery_config.json")
    parser.add_argument("--hazard-json", default=None)
    parser.add_argument("--sitl", default="udp:127.0.0.1:57600", help="MAVLink connection string")
    parser.add_argument("--origin-lat", type=float, required=True)
    parser.add_argument("--origin-lon", type=float, required=True)
    parser.add_argument("--origin-alt", type=float, default=0.0)
    parser.add_argument("--dt", type=float, default=1.0, help="Controller loop period [s]")
    parser.add_argument("--steps", type=int, default=120, help="Loop iterations (approx flight duration)")
    parser.add_argument("--arm", action="store_true", help="Arm vehicle before starting")
    parser.add_argument("--set-guided", action="store_true", help="Force GUIDED mode")
    parser.add_argument("--log-file", default="local_output/guided_log.txt")
    parser.add_argument("--path-out", default="local_output/guided_path.json")
    parser.add_argument("--waypoint-out", default="local_output/guided_path_qgc.waypoints")
    parser.add_argument("--png-out", default="local_output/guided_execution.png")
    parser.add_argument("--local-algorithm", choices=["apf", "dwa"], default=None,
                        help="Override local avoidance algorithm (apf or dwa)")
    parser.add_argument("--timeout", type=float, default=1.0, help="Telemetry wait timeout [s]")
    args = parser.parse_args()

    path_data = json.loads(Path(args.path_json).read_text(encoding="utf-8"))
    pts = path_data.get("points_enu") or path_data.get("path") or path_data.get("points")
    if not pts:
        raise ValueError("path JSON missing 'points_enu/path' array")
    global_path = [np.array(p[:3], dtype=float) for p in pts]

    hazards = _load_json_list(args.hazard_json)

    overrides: Dict[str, Any] = {}
    if args.local_algorithm:
        overrides.setdefault("local_avoidance", {})["algorithm"] = args.local_algorithm.lower()

    pipeline = IntegratedUAVNavigationPipeline(
        global_path=global_path,
        config_file=args.config,
        config_overrides=overrides or None,
    )

    bridge = MavlinkBridge(
        connection=args.sitl,
        origin_lat=args.origin_lat,
        origin_lon=args.origin_lon,
        origin_alt=args.origin_alt,
    )
    bridge.wait_heartbeat()
    if args.set_guided:
        bridge.set_guided_mode()
    if args.arm:
        bridge.arm(wait=True)

    executed_positions: List[np.ndarray] = []
    step_records: List[Dict[str, Any]] = []
    state_history: List[str] = []

    t_prev = time.time()
    for step in range(int(args.steps)):
        state = bridge.update_state(timeout=args.timeout)
        if not state:
            continue
        uav_pos = state.get("position")
        uav_vel = state.get("velocity")
        uav_heading = state.get("heading", 0.0)
        roll = state.get("roll", 0.0)
        now = time.time()
        dt_loop = max(args.dt, now - t_prev)
        t_prev = now
        result = pipeline.plan_step(
            uav_pos.copy(),
            uav_vel.copy(),
            uav_heading,
            roll,
            obstacles=hazards,
            dt=dt_loop,
        )
        vel_cmd = np.array(result.get("velocity_command", uav_vel), dtype=float)
        head_cmd = float(result.get("heading_command", uav_heading))
        bridge.send_velocity_heading(vel_cmd, head_cmd)

        executed_positions.append(uav_pos.copy())
        state_history.append(result.get("state", "unknown"))

        rec = {
            "step": step,
            "state": result.get("state"),
            "timestamp": now,
            "speed_mps": float(np.linalg.norm(vel_cmd)),
            "waypoint_distance": float(result.get("waypoint_distance", 0.0)),
            "risk": bool(result.get("collision", {}).get("risk", False)) if result.get("collision") else False,
        }
        step_records.append(rec)
        print(
            f"[guided {step:03d}] state={rec['state']} speed={rec['speed_mps']:.2f} m/s dist={rec['waypoint_distance']:.1f} m"
        )

        if result.get("waypoint_distance", 1e9) < 20.0 and pipeline.current_waypoint_idx >= len(global_path) - 1:
            print("Reached final waypoint -> stopping guided loop")
            break
        time.sleep(max(0.0, args.dt - (time.time() - now)))

    # Outputs ---------------------------------------------------------
    executed = [p.tolist() for p in executed_positions]
    Path(args.path_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.path_out).write_text(json.dumps({"executed_path": executed}, indent=2), encoding="utf-8")

    _write_execution_log(Path(args.log_file), step_records)
    _plot_execution(global_path, executed_positions, state_history, hazards, Path(args.png_out))

    # Export executed path as QGC waypoint list for Mission Planner visualization
    geo_pts = path_to_geo_points(executed_positions, args.origin_lat, args.origin_lon, args.origin_alt)
    write_qgc_wpl(geo_pts, Path(args.waypoint_out))


if __name__ == "__main__":
    main()
