from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RepulsiveObject:
    """Compact representation of a repulsive potential source."""

    center: np.ndarray
    radius: float
    beta: float
    alpha_xy: float
    alpha_z: float


class SwarmAPFPlanner:
    """Implements steering + repulsive + circular potentials for swarm guidance."""

    def __init__(self, params: Optional[dict] = None) -> None:
        cfg = dict(params or {})
        self.formation = str(cfg.get("formation", "ring")).lower()
        self.sigma_d = float(cfg.get("sigma_desired", 0.0))
        self.sigma_d_z = float(cfg.get("sigma_desired_z", 0.0))
        vec = np.asarray(cfg.get("formation_vector", [1.0, 0.0, 0.0]), dtype=float)
        norm = float(np.linalg.norm(vec))
        self.formation_vector = vec / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=float)

        self.alpha_s = float(cfg.get("alpha_s", 1.0))
        self.alpha_s_z = float(cfg.get("alpha_s_z", self.alpha_s))
        self.alpha_r = float(cfg.get("alpha_r", 18.0))
        self.alpha_r_z = float(cfg.get("alpha_r_z", self.alpha_r))
        self.beta_r = float(cfg.get("beta_r", 250.0))
        self.alpha_c = float(cfg.get("alpha_c", 120.0))
        self.beta_c = float(cfg.get("beta_c", 0.02))
        self.beta_phi = float(cfg.get("beta_phi", 180.0))

        self.step_size = float(cfg.get("step_size_m", 90.0))
        self.max_steps = int(cfg.get("max_steps", 240))
        self.goal_tolerance = float(cfg.get("goal_tolerance_m", 55.0))
        self.oscillation_window = int(cfg.get("oscillation_window", 14))
        self.oscillation_threshold = float(cfg.get("oscillation_threshold_m", 40.0))
        self.force_epsilon = float(cfg.get("force_epsilon", 0.05))
        self.min_speed = float(cfg.get("min_speed_mps", 40.0))
        self.max_speed = float(cfg.get("max_speed_mps", 110.0))
        self.perturb_radius = float(cfg.get("perturb_radius_m", 45.0))
        self.perturb_decay = float(cfg.get("perturb_decay", 0.75))
        self.max_bank_deg = float(cfg.get("max_bank_deg", 30.0))
        self.gravity = 9.80665
        self.random = np.random.default_rng(int(cfg.get("seed", 0) or 0))

    # ------------------------------------------------------------------ API
    def build_path(
        self,
        position: np.ndarray,
        target: np.ndarray,
        static_boxes: Optional[Sequence[Sequence[float]]] = None,
        dynamic_obstacles: Optional[Sequence[dict]] = None,
        neighbors: Optional[Sequence[Sequence[float]]] = None,
    ) -> Optional[np.ndarray]:
        """Integrate the velocity field into a local path."""
        start = np.asarray(position, dtype=float)
        goal = np.asarray(target, dtype=float)
        obstacles = self._collect_obstacles(static_boxes, dynamic_obstacles, neighbors)
        if np.linalg.norm(goal - start) < self.goal_tolerance:
            return np.asarray([start, goal], dtype=float)

        pos = start.copy()
        path: List[np.ndarray] = [pos.copy()]
        history: List[np.ndarray] = []

        for _ in range(max(1, self.max_steps)):
            velocity = self._desired_velocity(pos, goal, obstacles)
            norm = float(np.linalg.norm(velocity))
            if norm < self.force_epsilon:
                jumped, pos = self._perturb(pos, history)
                if not jumped:
                    break
                path.append(pos.copy())
                history = self._update_history(history, pos)
                if np.linalg.norm(pos - goal) <= self.goal_tolerance:
                    path.append(goal.copy())
                    return np.asarray(path, dtype=float)
                continue

            step = velocity / norm * self.step_size
            pos = pos + step
            path.append(pos.copy())
            history = self._update_history(history, pos)
            if np.linalg.norm(pos - goal) <= self.goal_tolerance:
                path.append(goal.copy())
                return np.asarray(path, dtype=float)

        if np.linalg.norm(path[-1] - goal) > self.goal_tolerance:
            path.append(goal.copy())
        return np.asarray(path, dtype=float)

    # ----------------------------------------------------------- velocity field
    def _desired_velocity(
        self,
        position: np.ndarray,
        goal: np.ndarray,
        obstacles: Sequence[RepulsiveObject],
    ) -> np.ndarray:
        sigma, grad_sigma = self._sigma_and_gradient(position, goal)
        sigma_z = float(position[2] - goal[2])

        grad_phi_s = self._steering_gradient(sigma, grad_sigma)
        grad_phi_s_z = self._steering_gradient_axis(
            sigma_z,
            np.array([0.0, 0.0, 1.0], dtype=float),
            self.alpha_s_z,
            self.sigma_d_z,
        )

        grad_phi_r = self._repulsive_gradient(position, obstacles)

        grad_phi_c = self._circular_gradient(sigma, grad_sigma)

        u_x = -grad_phi_s[0] - grad_phi_r[0]
        u_y = -grad_phi_s[1] - grad_phi_r[1]
        v_z = -grad_phi_s_z[2] - grad_phi_r[2]

        v_x = u_x - grad_phi_c[1]
        v_y = u_y - grad_phi_c[0]

        velocity = np.array([v_x, v_y, v_z], dtype=float)
        return self._enforce_speed_bounds(velocity, sigma)

    def _steering_gradient(self, sigma: float, grad_sigma: np.ndarray) -> np.ndarray:
        return self._steering_gradient_axis(sigma, grad_sigma, self.alpha_s, self.sigma_d)

    @staticmethod
    def _steering_gradient_axis(
        sigma: float,
        grad_sigma: np.ndarray,
        alpha: float,
        sigma_d: float,
    ) -> np.ndarray:
        delta = sigma - sigma_d
        base = math.sqrt(delta * delta + 1.0)
        coeff = alpha * (delta / base) + 1.0
        return coeff * grad_sigma

    def _repulsive_gradient(self, position: np.ndarray, obstacles: Sequence[RepulsiveObject]) -> np.ndarray:
        grad = np.zeros(3, dtype=float)
        for obj in obstacles:
            rel = position - obj.center
            dist = float(np.linalg.norm(rel))
            if dist < 1e-6:
                rel = np.array([1e-6, 0.0, 0.0], dtype=float)
                dist = 1e-6
            effective = max(dist - obj.radius, 1e-3)
            weight_xy = obj.alpha_xy * math.exp(-((effective / obj.beta) ** 2))
            coeff = weight_xy * (-2.0 / (obj.beta ** 2))
            grad[:2] += coeff * rel[:2]
            weight_z = obj.alpha_z * math.exp(-((effective / obj.beta) ** 2))
            coeff_z = weight_z * (-2.0 / (obj.beta ** 2))
            grad[2] += coeff_z * rel[2]
        return grad

    def _circular_gradient(self, sigma: float, grad_sigma: np.ndarray) -> np.ndarray:
        exp_term = math.exp(self.beta_c * (sigma - self.sigma_d))
        logistic = 1.0 / (1.0 + exp_term)
        dphi_dsigma = -self.alpha_c * self.beta_c * logistic * (1.0 - logistic)
        grad = dphi_dsigma * grad_sigma
        grad[2] = 0.0
        return grad

    def _enforce_speed_bounds(self, velocity: np.ndarray, sigma: float) -> np.ndarray:
        xy = float(np.linalg.norm(velocity[:2]))
        if xy < 1e-6:
            return velocity
        heading = math.atan2(velocity[1], velocity[0])
        desired = np.clip(xy, self.min_speed, self.max_speed)
        sigma_radius = max(abs(sigma), 1.0)
        base_phi = math.atan2(desired**2, self.gravity * sigma_radius)
        base_phi = min(base_phi, math.radians(self.max_bank_deg))
        expo = (sigma - self.sigma_d) / max(self.beta_phi, 1e-6)
        phi_cmd = base_phi * math.exp(-math.exp(-expo) - expo + 1.0)
        max_speed_sigma = math.sqrt(
            max(self.gravity * sigma_radius * math.tan(max(phi_cmd, 1e-3)), 1e-3)
        )
        desired = min(desired, max_speed_sigma, self.max_speed)
        vx = desired * math.cos(heading)
        vy = desired * math.sin(heading)
        vz = float(np.clip(velocity[2], -self.max_speed * 0.4, self.max_speed * 0.4))
        return np.array([vx, vy, vz], dtype=float)

    # --------------------------------------------------------------- geometry
    def _sigma_and_gradient(self, position: np.ndarray, goal: np.ndarray) -> Tuple[float, np.ndarray]:
        rel = np.asarray(position - goal, dtype=float)
        if self.formation in ("line-x", "line_x"):
            return rel[0], np.array([1.0, 0.0, 0.0], dtype=float)
        if self.formation in ("line-y", "line_y"):
            return rel[1], np.array([0.0, 1.0, 0.0], dtype=float)
        if self.formation in ("line-z", "line_z"):
            return rel[2], np.array([0.0, 0.0, 1.0], dtype=float)
        if self.formation == "plane":
            grad = self.formation_vector
            sigma = float(np.dot(rel, grad))
            return sigma, grad
        # default ring formation
        norm = float(np.linalg.norm(rel))
        if norm < 1e-6:
            return 0.0, np.array([1.0, 0.0, 0.0], dtype=float)
        grad = rel / norm
        return norm, grad

    # -------------------------------------------------------------- obstacles
    def _collect_obstacles(
        self,
        static_boxes: Optional[Sequence[Sequence[float]]],
        dynamic_obstacles: Optional[Sequence[dict]],
        neighbors: Optional[Sequence[Sequence[float]]],
    ) -> List[RepulsiveObject]:
        obstacles: List[RepulsiveObject] = []
        for box in static_boxes or []:
            arr = np.asarray(box, dtype=float).reshape(-1)
            if arr.size < 6:
                continue
            xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
            center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5], dtype=float)
            radius = 0.5 * math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2)
            beta = max(self.beta_r, radius + 20.0)
            obstacles.append(RepulsiveObject(center, radius, beta, self.alpha_r, self.alpha_r_z))
        for dyn in dynamic_obstacles or []:
            position = np.asarray(dyn.get("position", np.zeros(3)), dtype=float)
            radius = float(dyn.get("radius", 0.0))
            height = float(dyn.get("height", 0.0))
            if height > 0.0:
                position = position.copy()
                position[2] += 0.5 * height
                radius = max(radius, 0.5 * height)
            beta = max(self.beta_r, radius + 40.0)
            obstacles.append(RepulsiveObject(position, radius, beta, self.alpha_r * 1.2, self.alpha_r_z * 1.2))
        for nb in neighbors or []:
            arr = np.asarray(nb, dtype=float).reshape(-1)
            if arr.size < 3:
                continue
            center = arr[:3]
            radius = float(arr[3]) if arr.size >= 4 else 0.0
            obstacles.append(RepulsiveObject(center, radius, self.beta_r, self.alpha_r, self.alpha_r_z))
        return obstacles

    # ----------------------------------------------------------- oscillations
    def _update_history(self, history: List[np.ndarray], position: np.ndarray) -> List[np.ndarray]:
        hist = history[-(self.oscillation_window - 1) :]
        hist.append(position.copy())
        return hist

    def _perturb(self, position: np.ndarray, history: List[np.ndarray]) -> Tuple[bool, np.ndarray]:
        for past in history:
            if np.linalg.norm(position - past) <= self.oscillation_threshold:
                break
        else:
            return False, position
        radius = self.perturb_radius
        for _ in range(6):
            direction = self.random.normal(size=3)
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            step = direction / norm * radius
            radius *= self.perturb_decay
            candidate = position + step
            return True, candidate
        return False, position
