# 3D Path Planning for UAVs

Global route planning and dynamic obstacle avoidance for fixed-wing UAVs in 3D. The project builds a probabilistic roadmap, plans with D* Lite or Theta*, smooths the route and simulates local avoidance manoeuvres. Routes are exported as Mission Planner and QGroundControl waypoint files.

## Features

- **Global planning:** PRM graph with D* Lite and Theta*, which can be compared in a single run
- **Trajectory processing:** B-spline smoothing, kinematic limits and safe flight corridors
- **Obstacles:** cylinders, boxes and no-fly zones from KML, GeoJSON and POLY files
- **Local avoidance:** CTGA, SSA-DWA, Cauchy APF, simulated annealing APF, swarm APF, quaternion velocity obstacles and a hybrid mode
- **Formation flight:** leader and follower routes with body-frame, ENU and re-formation modes
- **Output:** plots, animations, JSON/YAML paths and GPS waypoint files

## Getting started

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy matplotlib scipy pymavlink pillow
```

Plan a global route:

```bash
python plan_static.py --params examples/static_params.json
```

Simulate avoidance of a moving obstacle on that route:

```bash
python simulate_dynamic_escape.py \
  --global-path global_output/dstarlite_path.json \
  --config examples/recovery_config.json \
  --png-out local_output/dynamic_escape.png \
  --extra-view top
```

Select the algorithms in the configuration files: `global_planner.algorithm` accepts `dstar`, `theta` or `both`, and `local_avoidance.algorithm` accepts a single method, `both` or `all`.

## Example result

One recorded run with a 2,000-node graph over a 10 × 10 × 5 km volume ([log.txt](log.txt)):

| Algorithm | Time (s) | Nodes explored | Path length (m) |
|---|---:|---:|---:|
| D* Lite | 0.064 | 31 | 12,158 |
| Theta* | 0.805 | 345 | 11,668 |

In this run D* Lite was faster and Theta* found a shorter path. The hybrid avoidance simulation recorded in the same log did not complete its mission.

## Project structure

```
plan_static.py                global planning
simulate_dynamic_escape.py    dynamic obstacle simulation
report_local_algorithms.py    comparison of local algorithms
examples/                     scenario and algorithm settings
path_planner/
  graphs/  global_paths/      PRM, D* Lite and Theta*
  curves/                     B-spline smoothing
  local_planner/              avoidance algorithms
  back_to_global/             return to the global route
  no_fly_zones/  io/          hazard import and waypoint export
```

## Documentation

These documents are in Turkish:

- [Usage guide](docs/README.tr.md), including formation flight and ArduPilot SITL
- [Configuration parameters](CONFIG_PARAMETERS.md)
- [Developer documentation](DEVELOPER_DOCUMENTATION.md)

## License

[GNU General Public License v2.0](LICENSE)
