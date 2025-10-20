Octree Integration

This project now supports an octree-based optimization graph as an alternative to PRM.

How to use
- Set `optimization_algorithm` to `"octree"` in your JSON params.
- Required keys when `octree` is selected:
  - `octree_max_depth` (int) – maximum recursive depth
  - `octree_min_size` (float, meters) – minimum leaf box size
  - `prm_biased_width` (float, meters) – corridor half-width in XY (reused)
  - `prm_biased_height` (float, meters) – corridor height in Z (reused)

Notes
- The octree is built inside an axis-aligned box around the start–goal segment
  expanded by `prm_biased_width`/`prm_biased_height`.
- Leaf centers are used as waypoints; edges are formed via KNN with obstacle
  checks (similar to PRM).
- For large maps, tune `octree_min_size` to keep the waypoint count manageable
  (e.g., 800–1200m in the included example yields ≈1k–2k nodes).

