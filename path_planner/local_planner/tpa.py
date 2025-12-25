from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .ctga import CTGAPlanner


class TPAPlanner:
    """Tangent-Plus-APF (TPA) avoidance: CTGA for approach, APF for exit/smoothing."""

    def __init__(self, cfg: Dict[str, float]) -> None:
        self.angle_switch_deg = float(cfg.get("angle_switch_deg", 70.0))
        self.tcpа_time_threshold = float(cfg.get("tcpa_time_threshold_s", 40.0))
        self.tcpа_distance_threshold = float(cfg.get("tcpa_distance_threshold_m", 450.0))
        self.ctga_replan_interval = float(cfg.get("ctga_replan_interval_s", 1.0))
        self.ctga_extra_margin = float(cfg.get("ctga_extra_margin_m", 100.0))
        self.clear_margin = float(cfg.get("clear_margin_m", 60.0))
        self.narrow_corridor_width = float(cfg.get("narrow_corridor_width_m", 300.0))
        self.weights = cfg.get("ctga_cost_weights", {}) or {}
        self.w_clear = float(self.weights.get("distance", 1.5))
        self.w_static = float(self.weights.get("other_obstacles", 1.0))
        self.w_goal = float(self.weights.get("goal", 0.5))
        self.apf_goal_gain = float(cfg.get("apf_goal_gain", 1.0))
        self.apf_rep_gain = float(cfg.get("apf_rep_gain", 1.2))
        self.apf_influence = float(cfg.get("apf_influence_m", 600.0))
        rep_ellipse = cfg.get("apf_rep_ellipse", {}) or {}
        self.rep_long = float(rep_ellipse.get("long_axis_scale", 1.0))
        self.rep_lat = float(rep_ellipse.get("lat_axis_scale", 0.7))
        self.min_safe_offset = float(cfg.get("min_safe_offset_m", 50.0))
        self.ctga_planner = CTGAPlanner(
            static_margin_m=cfg.get("static_margin_m", 120.0),
            dynamic_margin_m=cfg.get("dynamic_margin_m", 200.0),
        )
        self._timer = 0.0
        self._mode = "ctga"

    @property
    def mode(self) -> str:
        return self._mode

    def reset(self) -> None:
        self._timer = 0.0
        self._mode = "ctga"

    def should_use_ctga(self, rel_vec: np.ndarray, rho_dot: float, tcpa: float, d_cpa: float) -> bool:
        angle_to_north = abs(math.degrees(math.atan2(rel_vec[0], rel_vec[1])))
        risk = rho_dot < 0.0 and 0.0 < tcpa < self.tcpа_time_threshold and d_cpa < self.tcpа_distance_threshold
        if not risk:
            return False
        return angle_to_north <= self.angle_switch_deg

    def update_timer(self, dt: float) -> None:
        self._timer += float(dt)

    def ready_to_replan(self) -> bool:
        if self._timer >= self.ctga_replan_interval:
            self._timer = 0.0
            return True
        return False

    # ------------------------------ APF
    def apf_command(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        goal: np.ndarray,
        obstacle_state: Optional[Dict[str, float]],
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        to_goal = np.asarray(goal, dtype=float) - position
        if np.linalg.norm(to_goal) < 1e-6:
            to_goal = np.array([1.0, 0.0, 0.0], dtype=float)
        attract = to_goal / np.linalg.norm(to_goal) * self.apf_goal_gain

        repulse = np.zeros(3, dtype=float)
        if obstacle_state is not None:
            obs_pos = np.asarray(obstacle_state.get("position", np.zeros(3)), dtype=float)
            rel = position - obs_pos
            dist = float(np.linalg.norm(rel))
            if dist > 1e-6 and dist < self.apf_influence:
                rel_unit = rel / dist
                perp = np.array([-rel_unit[1], rel_unit[0], 0.0], dtype=float)
                # Elliptic scaling on repulsive direction to smooth lateral motion.
                dir_elliptic = self.rep_long * rel_unit + self.rep_lat * perp
                if np.linalg.norm(dir_elliptic) < 1e-6:
                    dir_elliptic = rel_unit
                dir_elliptic = dir_elliptic / np.linalg.norm(dir_elliptic)
                gain = self.apf_rep_gain * (self.apf_influence / max(dist, 1.0)) ** 2
                repulse = dir_elliptic * gain

        total = attract + repulse
        if np.linalg.norm(total) < 1e-6:
            total = attract
        total = total / np.linalg.norm(total)
        vel_cmd = total * np.linalg.norm(velocity) if np.linalg.norm(velocity) > 1e-6 else total
        heading_cmd = math.atan2(total[1], total[0]) if np.linalg.norm(total[:2]) > 1e-6 else heading
        waypoint = position + total * min(self.apf_influence * 0.5, np.linalg.norm(to_goal))
        self._mode = "apf"
        return vel_cmd, heading_cmd, waypoint

    # ------------------------------ CTGA
    def ctga_path(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        rejoin_target: np.ndarray,
        dynamic_obstacle: Optional[dict],
        turn_radius_min: float,
        static_boxes: Optional[Sequence[Sequence[float]]],
        cylinders: Optional[Sequence[Tuple[np.ndarray, float]]],
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        path, radius = self.ctga_planner.build_path(
            position,
            velocity,
            rejoin_target,
            dynamic_obstacle,
            turn_radius_min + self.clear_margin + self.min_safe_offset,
            static_boxes,
        )
        if path is None:
            return None, radius
        # Lightweight cost: prefer larger clearance to obstacle and statics, then goal closeness.
        clearance_dyn = self._path_min_clearance(path, dynamic_obstacle, radius)
        clearance_static = self._path_min_clearance_static(path, cylinders)
        goal_cost = float(np.linalg.norm(path[-1] - rejoin_target))
        cost = (
            self.w_clear * (1.0 / max(clearance_dyn, 1.0))
            + self.w_static * (1.0 / max(clearance_static, 1.0))
            + self.w_goal * goal_cost
        )
        return path, cost

    @staticmethod
    def _path_min_clearance(path: np.ndarray, dynamic_obstacle: Optional[dict], follow_radius: Optional[float]) -> float:
        if dynamic_obstacle is None or follow_radius is None:
            return float("inf")
        center = np.asarray(dynamic_obstacle.get("position", np.zeros(3))[:2], dtype=float)
        min_clear = float("inf")
        for pt in np.asarray(path, dtype=float):
            dist = float(np.linalg.norm(pt[:2] - center))
            min_clear = min(min_clear, dist - follow_radius)
        return max(min_clear, 0.0)

    @staticmethod
    def _path_min_clearance_static(path: np.ndarray, cylinders: Optional[Sequence[Tuple[np.ndarray, float]]]) -> float:
        if not cylinders:
            return float("inf")
        min_clear = float("inf")
        for pt in np.asarray(path, dtype=float):
            for center, radius in cylinders:
                dist = float(np.linalg.norm(pt[:2] - center))
                min_clear = min(min_clear, dist - radius)
        return max(min_clear, 0.0)
