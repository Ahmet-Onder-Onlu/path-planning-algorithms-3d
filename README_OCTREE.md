Octree Integration

This project supports an octree-based waypoint graph as an alternative to PRM.

How to use
- Set `optimization_algorithm` to `"octree"` in your JSON params.
- Required keys when `octree` is selected:
  - `octree_max_depth` (int) — maximum recursive depth
  - `octree_min_size` (float, meters) — minimum leaf box size

Notes
- The octree is built over the full map bounds and recursively subdivides free space. Boxes that intersect obstacles are discarded; free boxes are kept as large as possible down to `octree_min_size` or `octree_max_depth`.
- Leaf centers become graph nodes; edges are formed via KNN with obstacle checks (similar to PRM).
- Tune `octree_min_size` to control node count (e.g., 600–1200 m yields ~1k–2k nodes on the default map).

