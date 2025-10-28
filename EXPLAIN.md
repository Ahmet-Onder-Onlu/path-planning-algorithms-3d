# Path Planning – Kinematics, Smoothing, and Theta Variants

This companion document explains how the project enforces UAV kinematic limits, how the smoothing algorithms work, and how Theta*/Lazy Theta* link parents and select nodes. It complements the main `README.md`.

## Kinematic Parameters

- `r_min` (m): Minimum admissible turning radius for any single edge.
- `speed` (m/s): Used to derive required roll for a given radius; also used by the animation to compute attitudes.
- `max_pitch_deg` (deg): Absolute limit on climb/descent pitch for an edge.
- `max_roll_deg` (deg): Absolute limit on required bank angle for an edge.
- `max_yaw_deg` (deg): Absolute limit on instantaneous yaw change across an edge.

### Formulas (in `path_planner/utils.py`)

- Heading change and pitch:
  - `heading_xy(a,b)` returns yaw heading in the XY plane: `atan2(dy, dx)` (`path_planner/utils.py:30`).
  - `pitch_angle(a,b)` returns pitch: `atan2(dz, sqrt(dx^2+dy^2))` (`path_planner/utils.py:37`).
- Turning radius from chord length `L` and heading change `Δψ` (radians):
  - `r = L / (2*sin(|Δψ|/2))` in `required_turning_radius_chord` (`path_planner/utils.py:56`).
- Roll (bank) needed for a coordinated turn at `speed` and radius `r`:
  - `φ = atan( V^2 / (g*r) )` in `roll_from_turning_radius` (`path_planner/utils.py:71`).

These helpers are called by the global search algorithms to accept/reject edges (and in the simulator to derive attitudes from the path samples).

### Where They Are Checked

All global algorithms apply the same kinematic gate before accepting a neighbor edge:

- Dijkstra: edge checks at `path_planner/global_paths/dijkstra.py:137` (pitch), `:141` (min radius), `:144` (roll), `:148` (yaw).
- A*: edge checks at `path_planner/global_paths/astar_kinematic.py:146` (pitch), `:150` (min radius), `:153` (roll), `:157` (yaw).
- Theta*: in `_kinematic_edge_ok` (`path_planner/global_paths/theta_star.py:36`) which the search uses at `:187` (u→v) and `:220` (parent(u)→v).
- Lazy Theta*: in `_kinematic_edge_ok` (`path_planner/global_paths/lazy_theta_star.py:29`) used at `:173`, `:223`, `:245`, `:250` during expansion/repair.

If any limit is violated, the edge is rejected and the reason is logged (see `log.txt`).

## Smoothing Algorithms

All smoothers receive a geometric path and optionally try to respect the same kinematic limits by re‑fitting with gentler parameters. Output is an `Nx3` array of 3D points.

### B‑Spline (`bspline_smooth`)

- Location: `path_planner/curves/b_spline.py:65`
- Input:
  - `path_xyz (Nx3)`, `degree` (default 3), `num_pts` (default 200)
  - Optional constraints: `r_min`, `speed`, `max_pitch_deg`, `max_roll_deg`, `max_yaw_deg`, `start_yaw_deg` (to align first segment)
- How:
  - Fits a parametric B‑spline with SciPy (`splprep/splev`) using an increasing smoothing factor. After each fit, checks constraints via helpers (heading/pitch/radius/roll/yaw). If violations remain, increases smoothing and retries a few rounds.
  - If SciPy is unavailable or fitting fails, falls back to piecewise linear interpolation with equal arc‑length resampling.
- Output: Dense `Nx3` smoothed curve (length ≈ `num_pts`).

### Bezier (`bezier_smooth`)

- Location: `path_planner/curves/bezier.py:96`
- Input:
  - `path_xyz (Nx3)`, `num_pts` (default 200), `tension` in [0,1]
  - Same optional constraints as B‑spline
- How:
  - Converts each Catmull‑Rom segment to a cubic Bezier using a scale `s=1−tension` (`_catmull_rom_to_bezier` at `path_planner/curves/bezier.py:46`).
  - Allocates output samples per segment proportional to segment length, evaluates Bezier polynomials, and iteratively reduces tension if constraints are violated.
- Output: Dense `Nx3` smoothed curve.

### Dubins‑Like Fillet (`dubins_smooth`)

- Location: `path_planner/curves/dubins.py:97`
- Input:
  - `path_xyz (Nx3)`, `num_pts` (default 200), `r_min`, `arc_samples_per_90deg` (default 10)
  - Optional constraints (not strictly enforced here; this method builds arcs with `r >= r_min`)
- How:
  - For each interior corner, replaces the sharp turn with a circular XY fillet computed by `_fillet_corner` (`path_planner/curves/dubins.py:21`). Effective radius is bounded by geometry and `r_min`.
  - Interpolates Z linearly on the incoming/outgoing segments to obtain Z at tangent points, and interpolates along the arc between them. The final polyline is re‑sampled to `num_pts` with equal arc length.
- Output: Dense `Nx3` polyline with circular fillets in XY.

## Theta* vs Lazy Theta*

Both algorithms work over a graph (PRM/Octree/Grid) and keep kinematic constraints. They differ in when the “line‑of‑sight (LOS)” shortcut is validated.

### Common Structure

- Start/goal are added as new nodes; KNN links to the base graph are filtered against obstacles (`segment_in_obstacle`) at:
  - A*: `path_planner/global_paths/astar_kinematic.py:58`…`:75`
  - Dijkstra: `path_planner/global_paths/dijkstra.py:58`…`:73`
  - Theta*: `path_planner/global_paths/theta_star.py:115`…`:130`
  - Lazy Theta*: `path_planner/global_paths/lazy_theta_star.py:98`…`:113`
- The search state includes node index and a quantized heading; costs and parents are stored per `(node, heading_quant)`.

### Theta* (Any‑Angle)

- Key functions: `_kinematic_edge_ok` (`path_planner/global_paths/theta_star.py:36`), `_los_ok` (`:64`), `_cone_ok` (`:71`).
- Expansion from node `u` with parent `p` to neighbor `v`:
  1) Try standard edge `u→v` if kinematically feasible.
  2) If there is LOS between `p` and `v` and the edge `p→v` is kinematically OK (and optionally within the heading cone), use the shortcut with cost `g(p)+dist(p,v)` instead of `g(u)+dist(u,v)`.
  3) Heuristic is Euclidean distance to goal; open queue orders by `g+h`.
- Optional gating:
  - `theta_use_cone` + `theta_cone_deg`: bound the deviation from the parent heading.
  - `theta_max_los_dist`: reject very long `p→v` shortcuts even if LOS is free.

Example (textual): If S is the parent of A, and testing neighbor B of A, Theta* checks LOS(S,B). If visible and constraints OK, it links S→B directly (skipping A), which reduces path zig‑zag.

### Lazy Theta*

- Key functions: `_kinematic_edge_ok` (`path_planner/global_paths/lazy_theta_star.py:29`), `_los_ok` (`:53`), `_cone_ok` (`:60`).
- Main idea: assume LOS(parent(n), n) is valid while pushing nodes, but when a node `n` is popped for expansion, verify LOS(parent(n), n). If the LOS fails, “repair” the parent by selecting a better predecessor from already‑closed neighbors that yields the best `g` and satisfies LOS + kinematics.
- Also supports the same cone and max‑LOS‑distance options.

Example: Suppose S→A is assumed visible. When A is popped, LOS(S,A) is checked. If blocked, Lazy Theta* tries to find an alternative predecessor for A (e.g., some C in closed) that sees A with feasible kinematics; otherwise it falls back to the standard edge.

---

If you want deeper mathematical derivations or to attach figures, let me know and I can extend this document with sketches and parameter sweep tips.

