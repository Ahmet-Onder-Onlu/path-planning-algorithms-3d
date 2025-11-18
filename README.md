UAV Path Planning (3D)

Overview

This project performs path planning for an unmanned aerial vehicle (UAV) in a 3D environment under kinematic constraints. It includes graph generation (PRM / Octree / Grid), global search (Dijkstra, A*, Theta*, Lazy Theta*), curve smoothing (B‑Spline, Bezier, Dubins‑like, Euler spiral), and 3D visualization/simulation.

Important: In‑code defaults have been removed. All configuration is read from a JSON file; selected fields can be overridden via the CLI if desired.

Demo

![Simulation](simulation.gif)

Features

- 3D workspace: 10000 × 10000 × 5000 m (fixed)
- Obstacle model: Vertical cylinders [ox, oy, oz0, radius, height] and axis-aligned boxes [xmin, ymin, zmin, xmax, ymax, zmax]
- Graph construction: PRM (uniform and obstacle‑centered Gaussian bias), Octree, Grid
- Global search: Dijkstra, A*, Theta*, Lazy Theta* (all kinematically constrained)
- Curve smoothing: B‑Spline, Bezier (Catmull–Rom based), Dubins‑like fillet, Euler‑spiral variants
- Visualization: Static 3D plots or simulation animations (GIF/MP4/PNG)
- Configuration: JSON parameters with optional CLI overrides; results are written to `log.txt`

Repository Structure

- `run.py`: Entry point. Reads parameters, builds the graph, runs the selected searches, optionally applies smoothing, and visualizes/simulates.
- `examples/example_params.json`: Comprehensive example parameter file.
- `path_planner/`: Core library code.
  - `path_planner/graphs/`: Graph generators
    - `prm.py`: PRM sampling (uniform / obstacle‑centered Gaussian) and obstacle‑safe KNN connections
    - `octree.py`: Octree‑based sampling; nodes from free leaf centers, KNN connectivity
    - `grid_graph.py`: Regular 3D grid graph (6‑neighborhood)
  - `path_planner/global_paths/`: Global search algorithms
    - `dijkstra.py`: Kinematically constrained Dijkstra
    - `astar_kinematic.py`: Kinematically constrained A*
    - `theta_star.py`: Kinematically constrained Theta* (LOS and cone‑gating options)
    - `lazy_theta_star.py`: Lazy Theta* (performs LOS checks lazily)
  - `path_planner/curves/`: Curve smoothing (post‑processing)
    - `b_spline.py`, `bezier.py`, `dubins.py`, `euler_spiral.py`
- `path_planner/visualize.py`: Static 3D plotting (`plot_3d_scene`) and simulation (`animate_simulation`).
- `path_planner/utils.py`: Geometry/kinematics utilities (distance, angles, turning radius, roll, etc.)
- `path_planner/local_planner/`: Local planners for dynamic replanning
  - `apf.py`: Artificial Potential Field (3D) reactive planner
  - (removed) D* Lite local replanner; only APF local planner remains
- `requirements.txt`: Dependencies (numpy, matplotlib, scipy).
- `log.txt`: Summary log of the last run (written automatically).
- `simulation.gif`: Example simulation output.

How It Works

1) Graph generation
- PRM: Sample in free space and connect KNN neighbors that do not intersect obstacles.
- Octree: Adaptively partition free space, extract nodes from leaf centers, connect via KNN.
- Grid: Generate a regular 3D grid and construct 6‑neighborhood adjacency.

2) Global search (kinematic constraints)
- Constraints: Minimum turning radius (`r_min`), speed (`speed`), maximum pitch/roll/yaw rate or change limits.
- Algorithm: Selected via `global_algorithm`: Dijkstra / A* / Theta* / Lazy Theta* or `all`.

3) Optional curve smoothing
- Applied based on `curve_smoothing`: B‑Spline / Bezier / Dubins‑like / Euler‑spiral.

4) Visualization / Simulation
- `visualization_mode`: If `static`, saves a PNG or opens a window; if `simulation`, follows the path at constant speed and produces GIF/MP4/PNG.

5) Logging
- Summary metrics and reasons for rejected edges are written to `log.txt`.

Installation

- Prerequisites: Python 3.10+ and `pip`.
- Dependencies: `pip install -r requirements.txt`

Clone from GitHub

```bash
git clone https://github.com/Ahmet-Onder-Onlu/path_planning_algorithms_3D.git
cd path_planning_algorithms_3D
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Running

- With default example parameters (Windows PowerShell):
```powershell
python .\run.py --params .\examples\example_params.json
```
- Linux/macOS:
```bash
python3 run.py --params examples/example_params.json
```

Example Scenarios

- PRM + A* + B‑Spline (static plot):
```bash
python run.py --params examples/example_params.json --global_algorithm "a*" --visualization_mode static --show_plot true
```
- Octree + Lazy Theta* + simulation (with speed override):
```bash
python run.py --params examples/example_params.json --global_algorithm "lazytheta*" --visualization_mode simulation --simulation_speed_override 120
```

Dynamic Simulation and Local Replanning

- Enable dynamic mode and set sensing range in your params JSON:
  - `"dynamic_mode": "on"`
  - `"dynamic_sensing_range": 3000.0`
  - `"dynamic_obstacles"`: list of obstacles that appear during the sim.
    Each item can be `{ "time": spawn_time_s, "data": [ox,oy,oz0,radius,height] }` (cylinder)
    or `{ "time": t, "data": [xmin,ymin,zmin,xmax,ymax,zmax] }` (AABB).

- Optional local planner when a new obstacle appears and the remaining path collides:
  - `"local_algorithm": "apf"` uses a 3D Artificial Potential Field.
  - `"local_algorithm": "dstar_lite"` uses a simplified grid-based replanner.
  - If empty/omitted, the selected global planner is used for replanning.


Parameter Reference (selected)

Global configuration
- Workspace and agent constraints are defined in the JSON file (see `examples/example_params.json`).
- Typical fields: number of samples, KNN `k`, `r_min`, `speed`, maximum Euler angle rates/changes, start/goal states, random seed.

Graph construction
- PRM sampling:
  - `prm_sampling_mode`: `"uniform"` or `"gaussian"`.
  - `prm_obstacle_bias` (bool): If `true`, behaves like `gaussian` (backward compatible).
  - `prm_obstacle_bias_ratio`: Biased sampling ratio (default 0.6).
  - `prm_obstacle_sigma_scale`: Gaussian sigma scaled by obstacle radius (default 2.0).
- Octree:
  - `octree_max_depth` (int): Maximum depth.
  - `octree_min_size` (m): Minimum leaf box size.

Global algorithm
- `global_algorithm`: `"dijkstra"`, `"a*"`, `"theta*"`, `"lazytheta*"` or `"all"`.

Theta* / Lazy Theta* advanced settings
- `theta_use_cone` / `lazy_theta_use_cone` (bool): Enable cone gating.
- `theta_cone_deg` / `lazy_theta_cone_deg` (deg): Cone aperture (suggested: 90–180).
- `theta_max_los_dist` / `lazy_theta_max_los_dist` (m or null): LOS distance limit; `null` = unbounded.

Curve smoothing (post‑process)
- `curve_smoothing`: `"b_spline"`, `"bezier"`, `"dubins"`, `"euler_spiral"`, or empty/none.
- Common:
  - `curve_num_pts`: Number of output points (default 200).
- B‑Spline:
  - `b_spline_degree`: Degree (default 3). Requires SciPy; otherwise falls back to linear interpolation.
- Bezier (Catmull–Rom‑like):
  - `bezier_tension`: [0..1], 0 = smoother, 1 = closer to the polyline.
- Dubins‑like:
  - `dubins_arc_samples`: Samples per 90° arc (suggested: 6–20).
- Euler‑spiral:
  - `euler_window` (m), `euler_samples_per_corner`: Window size and corner sampling density.

Visualization / Simulation
- `visualization_mode`: `"static"` or `"simulation"`.
- `simulation_dt`: Time step (s) (default 0.1).
- `simulation_algorithm`: `"auto"`, `"a*"`, `"theta*"`, `"lazytheta*"`, `"dijkstra"`.
- `simulation_use_smooth`: Use the smoothed path if available (true/false).
- `simulation_playback_speed`: Playback speed multiplier.
- `simulation_speed_override`: Speed override in simulation (m/s).
- `simulation_agent`: `"uav"` or `"point"`.
- `simulation_uav_scale`: UAV model scale (m) (suggested: ~200).

Obstacles
- `obstacles`: Each element can be one of:
  - Vertical cylinder: `[ox, oy, oz0, radius, height]` (meters)
  - Axis-aligned box (AABB/wall/block): `[xmin, ymin, zmin, xmax, ymax, zmax]` (meters)
  
  Mixing both types in the same list is supported. Boxes make it easy to define thin, tall “walls” by choosing a small thickness in X or Y and a large height.

CLI Override Map (subset)

- `--params`: Selects the JSON file.
- `--num_samples`, `--k`, `--rmin`, `--speed`, `--max_pitch_deg`, `--max_roll_deg`, `--max_yaw_deg`.
- `--start x y z`, `--goal x y z`, `--start_yaw_deg`, `--seed`.
- `--global_algorithm`, `--optimization_algorithm`, `--curve_smoothing`.
- Curve parameters: `--curve_num_pts`, `--b_spline_degree`, `--bezier_tension`, `--dubins_arc_samples`, `--euler_window`, `--euler_samples_per_corner`.
- Visualization: `--visualization_mode`, `--simulation_dt`, `--simulation_algorithm`, `--simulation_use_smooth`, `--simulation_playback_speed`, `--simulation_speed_override`, `--simulation_agent`, `--simulation_uav_scale`.

Notes and Tips

- Legacy PRM names like `prm-biased` are mapped to `prm` for backward compatibility.
- Grid mode uses a simple 6-neighborhood; obstacle/voxel intersection is intentionally simple.
- Large `num_samples` and high `k` are expensive; start small and scale up.
- B-Spline requires SciPy; otherwise a linear fallback is used.

ArduPilot / SITL / Mission Planner

- Yeni `sim/ardupilot` klasoru ArduPilot SITL kurulumu ve Mission Planner entegrasyonu icin script/README barindirir.
- Planlayici cikisini ArduPilot WPL dosyasina aktarmak icin:
  - `python run.py --params examples/example_params.json --export_ardupilot true`
  - Dosyalar `sim/ardupilot/output/` altinda: `*_qgc.waypoints`, `*_path.json`, `*.npy`.
- Opsiyonel MAVLink yukleme icin: `--ardupilot_upload true --ardupilot_endpoint udp:127.0.0.1:14550` (pymavlink gerekiyor).

License

GNU General Public License v2.0 (GPL-2.0-only). See `LICENSE` for full text.

