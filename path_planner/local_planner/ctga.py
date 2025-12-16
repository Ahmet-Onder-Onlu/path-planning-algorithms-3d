from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


class CTGAPlanner:
    """Generates CTGA-style avoidance arcs around a cylindrical obstacle."""

    def __init__(self, static_margin_m: float, dynamic_margin_m: float) -> None:
        self.static_margin = float(static_margin_m)
        self.dynamic_margin = float(dynamic_margin_m)

    def build_path(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        rejoin_target: np.ndarray,
        dynamic_obstacle: Optional[dict],
        turn_radius_min: float,
        static_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> tuple[Optional[np.ndarray], Optional[float]]:
        """Return a discretized CTGA path and the follow radius."""
        if dynamic_obstacle is None:
            return None, None
        center = np.asarray(dynamic_obstacle.get("position", np.zeros(3))[:2], dtype=float)
        rejoin = np.asarray(rejoin_target, dtype=float)
        target_xy = np.asarray(rejoin[:2], dtype=float)
        start_xy = np.asarray(position[:2], dtype=float)
        radius_follow = max(float(dynamic_obstacle.get("radius", 0.0)) + self.dynamic_margin, turn_radius_min + 25.0)
        vel_xy = np.asarray(velocity[:2], dtype=float)
        if np.linalg.norm(vel_xy) < 1e-3:
            vel_xy = target_xy - start_xy
        rel = center - start_xy
        cross_pref = vel_xy[0] * rel[1] - vel_xy[1] * rel[0]
        preferred = -1 if cross_pref >= 0 else 1
        candidates = []
        for orientation in (1, -1):
            entry_angle = self._tangent_angle(center, start_xy, radius_follow, orientation)
            exit_angle = self._tangent_angle(center, target_xy, radius_follow, -orientation)
            entry_point = self._point_on_circle(center, radius_follow, entry_angle)
            exit_point = self._point_on_circle(center, radius_follow, exit_angle)
            sweep = self._arc_sweep(entry_angle, exit_angle, orientation)
            arc_len = abs(sweep * radius_follow)
            line_cost = np.linalg.norm(start_xy - entry_point) + np.linalg.norm(exit_point - target_xy)
            bias = 0.8 if orientation == preferred else 1.0
            total_cost = bias * (arc_len + line_cost)
            path = self._build_candidate_path(
                center,
                radius_follow,
                sweep,
                entry_angle,
                exit_angle,
                entry_point,
                exit_point,
                orientation,
                position,
                rejoin,
            )
            is_clear = self._path_is_clear(path, static_boxes)
            candidates.append((is_clear, total_cost, path))

        feasible = [item for item in candidates if item[0]]
        if not feasible:
            return None, radius_follow
        feasible.sort(key=lambda x: x[1])
        best_path = feasible[0][2]
        return best_path, radius_follow

    @staticmethod
    def _point_on_circle(center: np.ndarray, radius: float, angle: float) -> np.ndarray:
        return np.array(
            [
                center[0] + radius * math.cos(angle),
                center[1] + radius * math.sin(angle),
            ],
            dtype=float,
        )

    @staticmethod
    def _tangent_angle(center: np.ndarray, point: np.ndarray, radius: float, orientation: int) -> float:
        rel = np.asarray(point, dtype=float) - center
        d = float(np.linalg.norm(rel))
        if d <= radius + 1e-3:
            d = radius + 1e-3
        base = math.atan2(rel[1], rel[0])
        ratio = max(min(radius / d, 1.0), -1.0)
        offset = math.acos(ratio)
        return base + orientation * offset

    @staticmethod
    def _arc_sweep(start_angle: float, end_angle: float, orientation: int) -> float:
        if orientation > 0:
            diff = (end_angle - start_angle) % (2.0 * math.pi)
            if diff < 1e-3:
                diff = 1e-3
            return diff
        diff = (start_angle - end_angle) % (2.0 * math.pi)
        if diff < 1e-3:
            diff = 1e-3
        return -diff

    def _build_candidate_path(
        self,
        center: np.ndarray,
        radius: float,
        sweep: float,
        entry_angle: float,
        exit_angle: float,
        entry_point: np.ndarray,
        exit_point: np.ndarray,
        orientation: int,
        position: np.ndarray,
        rejoin: np.ndarray,
    ) -> np.ndarray:
        num_arc = max(4, int(abs(sweep) / (math.pi / 18.0)))
        entry_z = float(position[2])
        exit_z = float(rejoin[2])
        path_points: List[np.ndarray] = []
        path_points.append(np.array([entry_point[0], entry_point[1], entry_z], dtype=float))
        for idx in range(1, num_arc):
            frac = idx / num_arc
            angle = entry_angle + orientation * frac * abs(sweep)
            xy = self._point_on_circle(center, radius, angle)
            z = entry_z + (exit_z - entry_z) * frac
            path_points.append(np.array([xy[0], xy[1], z], dtype=float))
        path_points.append(np.array([exit_point[0], exit_point[1], exit_z], dtype=float))
        path_points.append(rejoin.copy())
        return np.asarray(path_points, dtype=float)

    def _path_is_clear(self, path_points: np.ndarray, static_boxes: Optional[Sequence[Sequence[float]]]) -> bool:
        if path_points is None:
            return False
        cylinders = self._cylinder_obstacles(static_boxes)
        if not cylinders:
            return True
        for pt in np.asarray(path_points, dtype=float):
            for center, radius in cylinders:
                dist = float(np.linalg.norm(pt[:2] - center))
                if dist <= radius + self.static_margin:
                    return False
        return True

    @staticmethod
    def _cylinder_obstacles(
        static_boxes: Optional[Sequence[Sequence[float]]],
    ) -> List[Tuple[np.ndarray, float]]:
        cylinders: List[Tuple[np.ndarray, float]] = []
        for box in static_boxes or []:
            arr = np.asarray(box, dtype=float).reshape(-1)
            if arr.size < 6:
                continue
            xmin, ymin, _, xmax, ymax, _ = arr[:6]
            center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5], dtype=float)
            radius = 0.5 * math.hypot(xmax - xmin, ymax - ymin)
            cylinders.append((center, radius))
        return cylinders
