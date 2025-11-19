"""
Local planners for reactive/dynamic navigation in 3D.

Exposes simple interfaces used by the simulation's dynamic replanning hook.

Available planners:
- APF / PPF (piecewise potential field)
- Improved DWA (dynamic window approach)
- Wrappers around global planners (A*, Theta*, etc.)
"""
from typing import Optional, Tuple, List

import numpy as np

from .apf import plan_apf_path
from .dwa import plan_dwa_path

from path_planner.global_paths.astar_kinematic import astar_search
from path_planner.global_paths.dijkstra import dijkstra_search
from path_planner.global_paths.theta_star import theta_star_search
from path_planner.global_paths.lazy_theta_star import lazy_theta_star_search
from path_planner.global_paths.dstar_lite import dstar_lite_search
from path_planner.global_paths.dubins_a_star import dubins_astar_search


GRAPH_PLANNERS = {"a*", "astar", "theta*", "thetastar",
                  "lazytheta*", "lazythetastar", "dijkstra", "dstarlite", "d*lite", "dstar"}


def _global_wrapper(key: str,
                    start_xyz,
                    goal_xyz,
                    obstacles,
                    params: dict,
                    graph=None,
                    samples=None) -> Optional[List[Tuple[float, float, float]]]:
    if key in GRAPH_PLANNERS and (graph is None or samples is None):
        raise ValueError("GRAPH_REQUIRED")

    start_arr = np.asarray(start_xyz, dtype=float)
    goal_arr = np.asarray(goal_xyz, dtype=float)
    r_min = float(params.get("r_min") or 50.0)
    speed = float(params.get("speed") or 50.0)
    max_pitch = float(params.get("max_pitch_deg") or 12.0)
    max_roll = float(params.get("max_roll_deg") or 30.0)
    max_yaw = float(params.get("max_yaw_deg") or 30.0)
    yaw_deg = params.get("current_yaw_deg", params.get("start_yaw_deg"))

    if key in ("a*", "astar"):
        path, _ = astar_search(graph, samples, start=start_arr, goal=goal_arr,
                               r_min=r_min, speed=speed,
                               max_pitch_deg=max_pitch, max_roll_deg=max_roll,
                               max_yaw_deg=max_yaw, obstacles=obstacles,
                               start_yaw_deg=yaw_deg)
        return path
    if key in ("theta*", "thetastar"):
        path, _ = theta_star_search(graph, samples,
                                    start=start_arr, goal=goal_arr,
                                    r_min=r_min, speed=speed,
                                    max_pitch_deg=max_pitch, max_roll_deg=max_roll,
                                    max_yaw_deg=max_yaw, obstacles=obstacles,
                                    start_yaw_deg=yaw_deg,
                                    use_cone=bool(params.get("theta_use_cone")),
                                    cone_deg=float(params.get("theta_cone_deg") or 90.0),
                                    max_los_dist=params.get("theta_max_los_dist"))
        return path
    if key in ("lazytheta*", "lazythetastar"):
        path, _ = lazy_theta_star_search(graph, samples,
                                         start=start_arr, goal=goal_arr,
                                         r_min=r_min, speed=speed,
                                         max_pitch_deg=max_pitch, max_roll_deg=max_roll,
                                         max_yaw_deg=max_yaw, obstacles=obstacles,
                                         start_yaw_deg=yaw_deg,
                                         use_cone=bool(params.get("lazy_theta_use_cone")),
                                         cone_deg=float(params.get("lazy_theta_cone_deg") or 90.0),
                                         max_los_dist=params.get("lazy_theta_max_los_dist"))
        return path
    if key in ("dijkstra",):
        path, _ = dijkstra_search(graph, samples,
                                  start=start_arr, goal=goal_arr,
                                  r_min=r_min, speed=speed,
                                  max_pitch_deg=max_pitch, max_roll_deg=max_roll,
                                  max_yaw_deg=max_yaw, obstacles=obstacles,
                                  start_yaw_deg=yaw_deg)
        return path
    if key in ("dstarlite", "d*lite", "dstar"):
        path, _ = dstar_lite_search(graph, samples,
                                    start=start_arr, goal=goal_arr,
                                    r_min=r_min, speed=speed,
                                    max_pitch_deg=max_pitch, max_roll_deg=max_roll,
                                    max_yaw_deg=max_yaw, obstacles=obstacles,
                                    start_yaw_deg=yaw_deg)
        return path
    if key in ("dubins-a*", "dubinsa*", "dubins"):
        path, _ = dubins_astar_search(start_arr, goal_arr, r_min=r_min, obstacles=obstacles)
        return path
    return None


def plan_local_path(name: str,
                    start_xyz,
                    goal_xyz,
                    bounds,
                    obstacles,
                    params: dict,
                    graph=None,
                    samples=None):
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
    if key in ("apf", "ppf"):
        return plan_apf_path(start_xyz, goal_xyz, bounds, obstacles, params), None
    if key in ("dwa", "improveddwa", "dwa_improved"):
        return plan_dwa_path(start_xyz, goal_xyz, bounds, obstacles, params), None

    if key in GRAPH_PLANNERS or key in ("dubinsa*", "dubins-a*", "dubins"):
        path = _global_wrapper(key, start_xyz, goal_xyz, obstacles, params, graph=graph, samples=samples)
        return path, None
    return None, None

