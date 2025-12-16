from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class _Obstacle:
    """Lightweight description of inflated obstacles used by APF-SA."""

    kind: str  # "sphere" or "box"
    center: Optional[np.ndarray] = None
    radius: float = 0.0
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
    influence: float = 0.0
    weight: float = 1.0


class APFSAPlanner:
    """Implements the modified APF + Simulated Annealing local planner."""

    def __init__(self, params: Optional[dict] = None) -> None:
        cfg = dict(params or {})
        self.eta = float(cfg.get("attractive_gain", cfg.get("k_att", 1.0)))
        self.beta = float(cfg.get("repulsive_gain", cfg.get("k_rep", 20.0)))
        self.goal_exponent = float(cfg.get("goal_exponent", cfg.get("mu", 2.0)))
        self.influence_distance = float(cfg.get("influence_distance_m", 1200.0))
        self.step_size = float(cfg.get("step_size_m", 120.0))
        self.goal_tolerance = float(cfg.get("goal_tolerance_m", 30.0))
        self.max_iters = int(cfg.get("max_iters", 600))
        self.oscillation_window = int(cfg.get("oscillation_window", 12))
        self.oscillation_threshold = float(cfg.get("oscillation_threshold_m", 35.0))
        self.dynamic_margin = float(cfg.get("dynamic_margin_m", 180.0))
        self.static_inflation = float(cfg.get("static_inflation_m", 25.0))
        self.min_clearance = float(cfg.get("min_clearance_m", 5.0))
        self.force_epsilon = float(cfg.get("force_epsilon", 1e-3))
        self.attraction_boost = float(cfg.get("epsilon", cfg.get("attraction_epsilon", 0.35)))
        self.escape_enabled = bool(cfg.get("sa_enabled", True))
        sa_cfg = dict(cfg.get("sa", {}))
        self.sa_temperature = float(sa_cfg.get("temperature_init", 80.0))
        self.sa_temperature_min = float(sa_cfg.get("temperature_min", 1.0))
        self.sa_cooling_rate = float(sa_cfg.get("cooling_rate", 0.92))
        self.sa_attempts = int(sa_cfg.get("max_attempts", 30))
        self.sa_perturb_radius = float(sa_cfg.get("perturb_radius_m", 180.0))
        self.sa_perturb_decay = float(sa_cfg.get("perturb_decay", 0.85))
        seed_val = cfg.get("seed", None)
        self.random_seed = int(seed_val) if seed_val is not None else None
        self._rng = np.random.default_rng(self.random_seed)

    # ------------------------------------------------------------------ public
    def build_path(
        self,
        position: np.ndarray,
        target: np.ndarray,
        static_boxes: Optional[Sequence[Sequence[float]]] = None,
        dynamic_obstacle: Optional[dict] = None,
    ) -> Optional[np.ndarray]:
        """Return an APF-SA path (current + discretized curve + goal)."""
        start = np.asarray(position, dtype=float)
        goal = np.asarray(target, dtype=float)
        obstacles = self._build_obstacles(static_boxes, dynamic_obstacle)
        if not obstacles:
            return np.asarray([start, goal], dtype=float)
        path: List[np.ndarray] = [start.copy()]
        recent: List[np.ndarray] = []
        pos = start.copy()

        for _ in range(max(1, self.max_iters)):
            dist_goal = float(np.linalg.norm(goal - pos))
            if dist_goal <= self.goal_tolerance:
                path.append(goal.copy())
                return np.asarray(path, dtype=float)

            force = self._attractive_force(pos, goal, dist_goal)
            repulsive = np.zeros(3, dtype=float)
            for obs in obstacles:
                repulsive += self._repulsive_force(pos, goal, dist_goal, obs)
            force = force + repulsive
            norm = float(np.linalg.norm(force))

            stalled = norm <= self.force_epsilon or self._is_oscillating(pos, recent)
            if stalled and self.escape_enabled:
                escaped, escaped_pos = self._simulated_annealing_escape(pos, goal, obstacles)
                if not escaped:
                    break
                pos = escaped_pos
                path.append(pos.copy())
                recent = self._update_history(recent, pos)
                continue
            if norm <= self.force_epsilon:
                break

            step = force / norm * self.step_size
            pos = pos + step
            path.append(pos.copy())
            recent = self._update_history(recent, pos)

        if float(np.linalg.norm(goal - path[-1])) > self.goal_tolerance:
            path.append(goal.copy())
        return np.asarray(path, dtype=float)

    # ----------------------------------------------------------- force helpers
    def _attractive_force(self, position: np.ndarray, goal: np.ndarray, dist_goal: float) -> np.ndarray:
        dir_goal = np.asarray(goal - position, dtype=float)
        norm = dist_goal if dist_goal > 1e-6 else 1e-6
        direction = dir_goal / norm
        boost = math.exp(-(dist_goal - self.attraction_boost * self.step_size))
        magnitude = self.eta * (dist_goal + boost)
        return direction * magnitude

    def _repulsive_force(
        self,
        position: np.ndarray,
        goal: np.ndarray,
        dist_goal: float,
        obstacle: _Obstacle,
    ) -> np.ndarray:
        rho, direction = self._distance_and_direction(position, obstacle)
        rho = max(rho, self.min_clearance)
        rho0 = obstacle.influence or self.influence_distance
        if rho >= rho0:
            return np.zeros(3, dtype=float)
        term = (1.0 / rho) - (1.0 / rho0)
        d_goal = max(dist_goal, 1e-3)
        attraction_weight = d_goal ** self.goal_exponent
        goal_dir = (position - goal) / d_goal

        frep1 = (
            self.beta
            * term
            * attraction_weight
            / (rho * rho)
            * direction
        )
        frep2 = (
            -0.5
            * self.beta
            * (term ** 2)
            * self.goal_exponent
            * (d_goal ** (self.goal_exponent - 1.0))
            * goal_dir
        )
        return obstacle.weight * (frep1 + frep2)

    # --------------------------------------------------------------- SA escape
    def _simulated_annealing_escape(
        self,
        position: np.ndarray,
        goal: np.ndarray,
        obstacles: Sequence[_Obstacle],
    ) -> Tuple[bool, np.ndarray]:
        temperature = self.sa_temperature
        radius = self.sa_perturb_radius
        current_energy = self._potential(position, goal, obstacles)

        for _ in range(max(1, self.sa_attempts)):
            direction = self._random_direction()
            candidate = position + direction * radius
            radius *= self.sa_perturb_decay
            if not self._point_valid(candidate, obstacles):
                continue
            candidate_energy = self._potential(candidate, goal, obstacles)
            delta = candidate_energy - current_energy
            if delta <= 0:
                return True, candidate
            prob = math.exp(-delta / max(temperature, 1e-6))
            if prob >= self._rng.random():
                return True, candidate
            temperature = max(self.sa_temperature_min, temperature * self.sa_cooling_rate)
        return False, position

    # ------------------------------------------------------------- potentials
    def _potential(self, position: np.ndarray, goal: np.ndarray, obstacles: Sequence[_Obstacle]) -> float:
        dist_goal = float(np.linalg.norm(goal - position))
        attractive = 0.5 * self.eta * (dist_goal ** 2) + self.eta * math.exp(
            -(dist_goal - self.attraction_boost * self.step_size)
        )
        repulsive = 0.0
        for obs in obstacles:
            rho, _ = self._distance_and_direction(position, obs)
            rho = max(rho, self.min_clearance)
            rho0 = obs.influence or self.influence_distance
            if rho >= rho0:
                continue
            term = (1.0 / rho) - (1.0 / rho0)
            repulsive += 0.5 * self.beta * (term ** 2) * (dist_goal ** self.goal_exponent) * obs.weight
        return attractive + repulsive

    # --------------------------------------------------------------- utilities
    def _build_obstacles(
        self,
        static_boxes: Optional[Sequence[Sequence[float]]],
        dynamic_obstacle: Optional[dict],
    ) -> List[_Obstacle]:
        obstacles: List[_Obstacle] = []
        for box in static_boxes or []:
            arr = np.asarray(box, dtype=float).reshape(-1)
            if arr.size < 6:
                continue
            mins = arr[:3] - self.static_inflation
            maxs = arr[3:6] + self.static_inflation
            influence = max(self.influence_distance, float(np.linalg.norm(maxs - mins)) * 0.35)
            obstacles.append(
                _Obstacle(
                    kind="box",
                    bounds=(mins, maxs),
                    influence=influence,
                    weight=1.0,
                )
            )
        if dynamic_obstacle:
            center = np.asarray(dynamic_obstacle.get("position", np.zeros(3)), dtype=float)
            radius = float(dynamic_obstacle.get("radius", 0.0)) + self.dynamic_margin
            height = float(dynamic_obstacle.get("height", 0.0))
            if height > 0.0 and center.size >= 3:
                center = center.copy()
                center[2] = center[2] + 0.5 * height
                radius = max(radius, math.sqrt((radius ** 2) + (0.5 * height) ** 2))
            influence = max(self.influence_distance, radius + self.dynamic_margin)
            obstacles.append(
                _Obstacle(
                    kind="sphere",
                    center=center,
                    radius=radius,
                    influence=influence,
                    weight=1.4,
                )
            )
        return obstacles

    def _distance_and_direction(self, position: np.ndarray, obstacle: _Obstacle) -> Tuple[float, np.ndarray]:
        if obstacle.kind == "sphere" and obstacle.center is not None:
            rel = np.asarray(position, dtype=float) - obstacle.center
            dist = float(np.linalg.norm(rel))
            direction = rel / max(dist, 1e-6)
            rho = max(dist - obstacle.radius, self.min_clearance)
            return rho, direction
        if obstacle.kind == "box" and obstacle.bounds is not None:
            mins, maxs = obstacle.bounds
            clamped = np.minimum(np.maximum(position, mins), maxs)
            vec = position - clamped
            dist = float(np.linalg.norm(vec))
            if dist < 1e-6:
                axis_dirs = []
                for axis in range(3):
                    axis_dirs.append((position[axis] - mins[axis], -np.eye(3)[axis]))
                    axis_dirs.append((maxs[axis] - position[axis], np.eye(3)[axis]))
                min_axis = min(axis_dirs, key=lambda item: item[0])
                direction = min_axis[1]
                rho = max(min_axis[0], self.min_clearance)
                return rho, direction
            direction = vec / dist
            rho = max(dist, self.min_clearance)
            return rho, direction
        return float("inf"), np.zeros(3, dtype=float)

    def _is_oscillating(self, position: np.ndarray, history: List[np.ndarray]) -> bool:
        if len(history) < self.oscillation_window:
            return False
        for prev in history:
            if np.linalg.norm(position - prev) <= self.oscillation_threshold:
                return True
        return False

    def _update_history(self, history: List[np.ndarray], position: np.ndarray) -> List[np.ndarray]:
        hist = history[-(self.oscillation_window - 1) :]
        hist.append(position.copy())
        return hist

    def _random_direction(self) -> np.ndarray:
        vec = self._rng.normal(size=3)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return np.array([1.0, 0.0, 0.0], dtype=float)
        return vec / norm

    def _point_valid(self, point: np.ndarray, obstacles: Sequence[_Obstacle]) -> bool:
        for obs in obstacles:
            rho, _ = self._distance_and_direction(point, obs)
            if rho <= self.min_clearance:
                return False
        return True
