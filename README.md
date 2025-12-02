# UAV Path Planning & ArduPilot Integration

This repository contains a complete offline–online planning stack for fixed‑wing or multirotor UAVs. The code base:

1. Samples obstacles and builds a 3‑D roadmap (PRM, Octree, Grid).
2. Runs kinematic planners (Dijkstra, A*, Theta*, Lazy Theta*) with obstacle-safe start/goal insertion.
3. Smooths the resulting polyline with B‑Spline / Bezier / Dubins / Euler spiral curves.
4. Visualises the trajectory in Matplotlib **and** exports a `*.waypoints` file that Mission Planner / ArduPilot SITL can consume.
5. Optionally pushes the trajectory live to a running SITL instance via MAVLink (TCP or UDP).

The repository is portable: Python 3.10+ with NumPy/SciPy/Matplotlib; no ROS dependency. All ArduPilot artifacts live under `sim/ardupilot2`.

---

## 1. Repository Layout

```
path_planning_uav/
├── run.py                     # CLI entry point
├── examples/example_params.json
├── path_planner/              # Core package (graphs, planners, curves, visualisation)
├── sim/
│   └── ardupilot2/            # ArduPilot SITL checkout & scripts
└── README.md (this file)
```

- `path_planner/graphs`: PRM, Octree, Grid builders with obstacle collision checking.
- `path_planner/global_paths`: Global planning algorithms (A*, Theta*, Lazy Theta*, Dijkstra) enforcing turning radius & attitude limits.
- `path_planner/curves`: Optional smoothing (B‑Spline, Bezier, Dubins fillet, Euler spiral).
- `path_planner/local_planner`: Specialised local planners (DWA variants, etc.). Optional – global path is the default.
- `path_planner/visualize.py`: Matplotlib 3‑D static/simulation renderers.
- `sim/ardupilot2/`: WSL ArduPilot clone and SITL helpers.

---

## 2. Configuration (`examples/example_params.json`)

All behaviour is driven by the JSON parameters (CLI overrides are optional). Key groups:

| Field | Description |
|-------|-------------|
| `num_samples`, `k` | Size & connectivity of PRM (or Octree) graph. |
| `optimization_algorithm` | Graph back-end: `prm`, `octree`, or `grid`. |
| `global_algorithm` | Route solver: `dijkstra`, `a*`, `theta*`, `lazytheta*`, or `all` (benchmarks). |
| `curve_smoothing` | Post-processor: `b_spline`, `bezier`, `dubins`, `euler_spiral`, or empty for raw polyline. |
| Kinematics | `r_min` (min turning radius), `speed`, `max_pitch_deg`, `max_roll_deg`, `max_yaw_deg`. |
| `start`, `goal`, `start_yaw_deg` | Mission endpoints in metres (ENU frame). |
| `obstacles` | Mix of cylinders `[ox, oy, oz0, radius, height]` and boxes `[xmin, ymin, zmin, xmax, ymax, zmax]`. |
| Dynamic replanning | `dynamic_mode`, `dynamic_sensing_range`, `dynamic_obstacles`, `local_algorithm`. |
| Visualisation | `visualization_mode` = `static` or `simulation`; `show_plot`; simulation speeds/agent style. |
| Export & SITL | `export_ardupilot` flag, `ardupilot_origin_*`, `ardupilot_output_dir`, `ardupilot_upload`, `ardupilot_endpoint`. |

Any key can be overridden via `run.py --param_name value`. For example: `--global_algorithm "theta*"` or `--visualization_mode static`.

---

## 3. Running the Planner

```bash
python run.py --params examples/example_params.json \
  --global_algorithm "theta*" \
  --visualization_mode simulation \
  --show_plot true
```

Outputs:

1. `log.txt` – performance metrics, solver stats.
2. `sim/ardupilot/output/` – exported path: `<algo>_qgc.waypoints`, `<algo>.waypoint`, `<algo>_path.json`, `<algo>_path.npy`. The `.waypoint` file mirrors the Mission Planner/QGC format and is refreshed automatically whenever the hybrid (global + local) planner commits a new path. The JSON includes both ENU and Geo coordinates, latched with `ardupilot_origin_*`.
3. Optionally, Matplotlib GIF/MP4 (if `visualization_mode=simulation` and Matplotlib + ffmpeg are available) or static PNG.

Waypoints always live under `sim/ardupilot/output/` (subdirectory created automatically and updated after each dynamic replan when ArduPilot export is enabled).

---

## 4. ArduPilot SITL & Mission Planner Integration

### 4.1. Launch ArduPlane SITL in WSL

```bash
cd /mnt/c/Users/PC_6585/Desktop/path_planning_uav/sim/ardupilot2/ardupilot
HOST_IP=$(ip route show default | awk '{print $3}')   # e.g. 172.22.x.x
python3 Tools/autotest/sim_vehicle.py -v ArduPlane --no-mavproxy \
  --console --map \
  -l 47.397742,8.545594,0,0 \
  --out=udp:$HOST_IP:14550 \
  --out=tcp:0.0.0.0:5760
```

- UDP: SITL pushes MAVLink to Windows host’s IP/port (14550).
- TCP: SITL listens on 5760 for backup/diagnostics.

### 4.2. Mission Planner

1. AutoConnect OFF, single MP window.
2. `CONNECT`: UDP, port 14550 (or TCP 127.0.0.1:5760).
3. Flight Plan > `Load WP` → select `sim/ardupilot/output/<algo>_qgc.waypoints`.
4. `Write` to upload, then Flight Data: `Mode=AUTO` → Arm → `Start Mission`.

The yellow path shown in Mission Planner is identical to Matplotlib output. To inspect the ENU path, open `*_path.json`.

---

## 5. Matplotlib Simulation vs. SITL

- `visualization_mode = "static"`: single figure with obstacles, raw path, smoothed path, PRM samples.
- `visualization_mode = "simulation"`: 3‑D animation following the UAV polyline. When `show_plot=false`, the animation is saved to GIF/MP4 (fallback to PNG frames). When true, a live plot is displayed.
- Even if SITL is running, you can run the Matplotlib simulation independently (useful for quick verification before uploading to ArduPilot).

---

## 6. Port Reference

| Purpose | Default | Notes |
|---------|---------|-------|
| Planner → SITL upload | `ardupilot_endpoint` in JSON (`udp:127.0.0.1:14550`) | Used when `--ardupilot_upload` is true. |
| SITL console → Mission Planner | UDP 14550 (from `--out=udp:$HOST_IP:<port>`), TCP 5760 | MP must connect to the same port. |
| Planner Matplotlib output | N/A | No network. |

If Mission Planner remains in “Connecting…” state, verify the SITL `--out` port matches the MP port, and allow MP through the Windows Firewall (Private network).

---

## 7. FAQ / Tips

- **Why append start/goal to the PRM?** So the direct edges added for start/goal also go through collision checks, even for Octree/Grid graphs.
- **Waypoint export format?** QGroundControl WPL 110; each line = `seq current frame cmd p1 p2 p3 p4 lat lon alt autocontinue`.
- **Custom map overlays?** In Mission Planner, use “Inject Custom Map” or load KML overlays to visualise PRM obstacles.
- **Dynamic replanning?** Set `dynamic_mode` to `"on"`, populate `dynamic_obstacles`, optionally choose `local_algorithm`.
- **Hybrid/local-only escapes.** Set `"dynamic_escape_mode": "hybrid"` to let the local planner (adaptive DWA, CAPF, etc.) handle the immediate detour and then automatically hand control back to a fresh D*Lite leg that starts from the last local waypoint. Use `"local_only"` if you prefer to skip the global replanning phase entirely.
- **Batch evaluation.** Use `python local_escape_test.py --algorithms capf,adaptive_dwa --times 0,3,5,7,9,11,13` to measure escape-time statistics outside the simulator. Results land in `output_analysis/local_escape/` (metrics CSV/JSON plus per-scenario paths).
- **Non-English line endings?** All files are ASCII; logs/messages are in clear English for portability.
- **License?** (Choose or specify; default: MIT or the original repo’s license – ensure `LICENSE` is present if required.)

---

## 8. Quick Recipe

1. Configure or edit `examples/example_params.json` (set start/goal, obstacles, ArduPilot origin).
2. `python run.py --params examples/example_params.json --global_algorithm "theta*" --export_ardupilot --visualization_mode simulation --show_plot true`
3. Start ArduPlane SITL (WSL command above).
4. Mission Planner: UDP 14550 → Connect → Load WP → Write → AUTO → Arm → Start Mission.

The planner, ArduPilot, and Mission Planner now run a consistent end-to-end simulation – with waypoint files stored under `sim/ardupilot/output/` for archival or manual uploads.
