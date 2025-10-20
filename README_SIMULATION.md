Matplotlib Simulation Mode

This repo can animate following the planned path in 3D using Matplotlib.

Parameters (JSON)
- `visualization_mode`: `"static"` or `"simulation"`
- `simulation_dt`: time step in seconds (e.g., 0.1)
- `simulation_algorithm`: which path to animate: `"A*"`, `"Dijkstra"`, `"Theta*"`, `"LazyTheta*"`, or `"auto"`
- `simulation_use_smooth`: true/false; when true and a smoothed path exists it is animated instead of the raw path

Runtime
```powershell
# Static image
python .\run.py --params .\examples\example_params.json --show_plot false

# Simulation (set visualization_mode in JSON, or override via CLI)
python .\run.py --params .\examples\example_params.json --show_plot true --visualization_mode simulation
```

Notes
- When `show_plot` is false, the simulation is saved to `simulation.gif` (Pillow),
  with a fallback to `simulation.mp4` (ffmpeg) or PNG frames in `sim_frames/`.
- For long paths, consider increasing `simulation_dt` (e.g., 0.2–0.5) to reduce
  the number of frames and rendering time.

