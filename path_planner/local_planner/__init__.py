"""
Local planners for reactive/dynamic navigation in 3D.

Exposes simple interfaces used by the simulation's dynamic replanning hook.

Available planners:
- APF (Artificial Potential Field): gradient-based local navigation with basic
  3D obstacle repulsion and kinematic gating.
"""
from .apf import plan_apf_path


def plan_local_path(name: str,
                    start_xyz,
                    goal_xyz,
                    bounds,
                    obstacles,
                    params: dict):
    """Dispatch to a local planner by name.

    Args:
        name: planner id (e.g., "apf")
        start_xyz: (x,y,z) tuple
        goal_xyz: (x,y,z) tuple
        bounds: [[xmin,xmax],[ymin,ymax],[zmin,zmax]]
        obstacles: list of obstacles (cylinders or AABBs)
        params: dictionary with relevant fields (speed, r_min, limits, etc.)

    Returns:
        path (list of (x,y,z)) or None if failed.
        nodes/debug list (optional), can be None.
    """
    key = (name or "").strip().lower().replace(" ", "").replace("_", "")
    if key in ("apf",):
        return plan_apf_path(start_xyz, goal_xyz, bounds, obstacles, params), None
    # Note: D* Lite implementation removed; keep API stable by
    # gracefully returning no path when requested.
    if key in ("dstarlite", "d*lite", "dstar", "dslite"):
        return None, None
    return None, None

