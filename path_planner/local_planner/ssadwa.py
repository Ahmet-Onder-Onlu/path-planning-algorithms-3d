from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class _TrajectorySample:
    v: float
    w: float
    heading_cost: float
    clearance_cost: float
    speed_cost: float
    end_point: np.ndarray
    min_clearance: float
    cpa_cost: float


class SSADWAPlanner:
    """
    Sparrow Search Algorithm enhanced Dynamic Window Approach (SSADWA).

    - Builds a dynamic window (Eq. 2-5) from speed/yaw/accel limits.
    - Shrinks the window adaptively with obstacle density and goal proximity (Eq. 6).
    - Adapts velocity sampling resolution with density (Eq. 7).
    - Uses a lightweight SSA loop (Eq. 8-14) to tune heading/clearance/speed weights.
    - Evaluates candidate (v, w) pairs over a short horizon using the 3D kinematic model (Eq. 1).
    - CPA/collision-cone awareness: penalizes trajectories that approach the predicted impact point.
    """

    def __init__(
        self,
        max_speed: float,
        min_speed: float,
        max_yaw_rate: float,
        max_accel: float,
        max_yaw_accel: float,
        safety_radius: float,
        horizon_s: float = 3.0,
        step_s: float = 0.2,
        density_threshold: float = 0.25,
        target_slowdown_dist: float = 400.0,
        density_scale: float = 0.6,
        target_scale: float = 0.7,
        base_vel_resolution: float = 3.0,
        base_yaw_resolution: float = math.radians(6.0),
        density_radius: float = 800.0,
        ssa_population: int = 10,
        ssa_iterations: int = 8,
    ) -> None:
        self.max_speed = float(max_speed)
        self.min_speed = float(min_speed)
        self.max_yaw_rate = float(max_yaw_rate)
        self.max_accel = float(max_accel)
        self.max_yaw_accel = float(max_yaw_accel)
        self.safety_radius = float(safety_radius)
        self.horizon_s = float(horizon_s)
        self.step_s = max(0.05, float(step_s))
        self.density_threshold = float(density_threshold)
        self.target_slowdown_dist = float(target_slowdown_dist)
        self.density_scale = float(density_scale)
        self.target_scale = float(target_scale)
        self.base_vel_res = float(base_vel_resolution)
        self.base_yaw_res = float(base_yaw_resolution)
        self.density_radius = float(density_radius)
        self.ssa_population = max(4, int(ssa_population))
        self.ssa_iterations = max(2, int(ssa_iterations))
        self._weight_bounds = np.array([[0.05, 0.25], [0.1, 0.5], [0.05, 0.25]], dtype=float)

    # ------------------------------------------------------------------ public
    def plan(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        goal: np.ndarray,
        static_obstacles: Sequence[Sequence[float]],
        dynamic_obstacle: Optional[dict],
        threat: Optional[dict],
        dt: float,
    ) -> dict:
        pos = np.asarray(position, dtype=float)
        vel = np.asarray(velocity, dtype=float)
        goal_np = np.asarray(goal, dtype=float)
        speed = float(np.linalg.norm(vel[:2]))
        yaw_rate_est = 0.0
        distance_to_goal = float(np.linalg.norm(goal_np - pos))
        density = self._obstacle_density(pos, static_obstacles, dynamic_obstacle)
        window = self._dynamic_window(speed, yaw_rate_est, dt, density, distance_to_goal)
        if window is None:
            return self._brake_command(pos, heading, goal_np, speed)
        vel_res, yaw_res = self._sampling_resolution(density)
        samples = self._enumerate(window, vel_res, yaw_res)
        traj_samples = self._simulate_samples(
            pos,
            heading,
            goal_np,
            samples,
            static_obstacles,
            dynamic_obstacle,
            threat,
            dt,
        )
        if not traj_samples:
            return self._brake_command(pos, heading, goal_np, speed)
        weights = self._optimize_weights(traj_samples)
        best = min(traj_samples, key=lambda s: self._score_sample(s, weights))
        new_heading = heading + best.w * dt
        vel_cmd = np.array(
            [best.v * math.cos(new_heading), best.v * math.sin(new_heading), self._vz_toward(goal_np, pos)],
            dtype=float,
        )
        return {
            "velocity": vel_cmd,
            "heading": new_heading,
            "roll": 0.0,
            "lookahead_target": best.end_point,
            "weights": weights,
            "density": density,
        }

    # --------------------------------------------------------------- internals
    def _dynamic_window(
        self, speed: float, yaw_rate: float, dt: float, density: float, dist_goal: float
    ) -> Optional[Tuple[float, float, float, float]]:
        vs0_min = self.min_speed
        vs0_max = self.max_speed
        if density > self.density_threshold:
            vs0_max *= self.density_scale
        if dist_goal < self.target_slowdown_dist:
            vs0_max *= self.target_scale
        vmax = max(self.min_speed, min(self.max_speed, vs0_max))
        vmin = max(0.0, min(vs0_min, vmax))
        dw_v_min = max(vmin, speed - self.max_accel * dt)
        dw_v_max = min(vmax, speed + self.max_accel * dt)
        dw_w_min = max(-self.max_yaw_rate, yaw_rate - self.max_yaw_accel * dt)
        dw_w_max = min(self.max_yaw_rate, yaw_rate + self.max_yaw_accel * dt)
        if dw_v_max <= dw_v_min + 1e-3:
            return None
        return dw_v_min, dw_v_max, dw_w_min, dw_w_max

    def _sampling_resolution(self, density: float) -> Tuple[float, float]:
        if density > self.density_threshold:
            return self.base_vel_res * self.density_scale, self.base_yaw_res * self.density_scale
        return self.base_vel_res, self.base_yaw_res

    def _enumerate(
        self, window: Tuple[float, float, float, float], dv: float, dw: float
    ) -> List[Tuple[float, float]]:
        vmin, vmax, wmin, wmax = window
        velocities = np.arange(vmin, vmax + 1e-6, max(dv, 0.5))
        if velocities.size == 0:
            velocities = np.array([vmin])
        yaw_rates = np.arange(wmin, wmax + 1e-6, max(dw, math.radians(1.0)))
        if yaw_rates.size == 0:
            yaw_rates = np.array([0.0])
        samples: List[Tuple[float, float]] = []
        for v in velocities:
            for w in yaw_rates:
                samples.append((float(v), float(w)))
        return samples

    def _simulate_samples(
        self,
        position: np.ndarray,
        heading: float,
        goal: np.ndarray,
        samples: Iterable[Tuple[float, float]],
        static_obstacles: Sequence[Sequence[float]],
        dynamic_obstacle: Optional[dict],
        threat: Optional[dict],
        dt: float,
    ) -> List[_TrajectorySample]:
        trajs: List[_TrajectorySample] = []
        steps = max(1, int(self.horizon_s / self.step_s))
        threat_point = None
        if threat and threat.get("impact_point") is not None:
            threat_point = np.asarray(threat["impact_point"], dtype=float)
        for v, w in samples:
            h = heading
            pos = position.copy()
            min_clear = float("inf")
            for _ in range(steps):
                pos, h = self._integrate(pos, h, v, w, self.step_s)
                clear = self._clearance(pos, static_obstacles, dynamic_obstacle)
                min_clear = min(min_clear, clear)
            heading_cost = self._heading_cost(pos, h, goal)
            clearance_cost = self._clearance_cost(min_clear)
            speed_cost = (self.max_speed - v) / max(self.max_speed, 1e-3)
            cpa_cost = 0.0
            if threat_point is not None:
                cpa_cost = self._cpa_cost(pos[:2], threat_point)
            trajs.append(
                _TrajectorySample(
                    v=v,
                    w=w,
                    heading_cost=heading_cost,
                    clearance_cost=clearance_cost,
                    speed_cost=speed_cost,
                    end_point=pos.copy(),
                    min_clearance=min_clear,
                    cpa_cost=cpa_cost,
                )
            )
        return trajs

    def _integrate(self, pos: np.ndarray, heading: float, v: float, w: float, dt: float) -> Tuple[np.ndarray, float]:
        heading_new = heading + w * dt
        dx = v * math.cos(heading_new) * dt
        dy = v * math.sin(heading_new) * dt
        dz = 0.0
        return pos + np.array([dx, dy, dz], dtype=float), heading_new

    def _heading_cost(self, pos: np.ndarray, heading: float, goal: np.ndarray) -> float:
        vec = goal - pos
        if np.linalg.norm(vec[:2]) < 1e-6:
            return 0.0
        goal_heading = math.atan2(vec[1], vec[0])
        return abs(self._wrap(goal_heading - heading)) / math.pi

    def _clearance(self, point: np.ndarray, boxes: Sequence[Sequence[float]], dyn: Optional[dict]) -> float:
        min_d = float("inf")
        for box in boxes or []:
            d = self._distance_to_box(point, box)
            min_d = min(min_d, d)
        if dyn:
            center = np.asarray(dyn.get("position", np.zeros(3)), dtype=float)
            radius = float(dyn.get("radius", 0.0))
            min_d = min(min_d, max(0.0, np.linalg.norm(point[:2] - center[:2]) - radius))
        return min_d

    def _distance_to_box(self, point: np.ndarray, box: Sequence[float]) -> float:
        arr = np.asarray(box, dtype=float).reshape(-1)
        if arr.size < 6:
            return float("inf")
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        clamped_x = min(max(point[0], xmin), xmax)
        clamped_y = min(max(point[1], ymin), ymax)
        clamped_z = min(max(point[2], zmin), zmax)
        return float(np.linalg.norm(point - np.array([clamped_x, clamped_y, clamped_z], dtype=float)))

    def _clearance_cost(self, clearance: float) -> float:
        margin = max(self.safety_radius, 1.0)
        if clearance >= margin:
            return 0.0
        return (margin - clearance) / margin

    def _cpa_cost(self, pos_xy: np.ndarray, impact_xy: np.ndarray) -> float:
        dist = float(np.linalg.norm(pos_xy - impact_xy[:2]))
        if dist <= 1e-3:
            return 1.0
        return min(1.0, (self.safety_radius - dist) / max(self.safety_radius, 1.0))

    def _vz_toward(self, goal: np.ndarray, pos: np.ndarray) -> float:
        dz = float(goal[2] - pos[2])
        return max(-6.0, min(6.0, 0.3 * dz))

    def _obstacle_density(
        self, pos: np.ndarray, obstacles: Sequence[Sequence[float]], dyn: Optional[dict]
    ) -> float:
        count = 0
        total = 0
        for box in obstacles or []:
            total += 1
            d = self._distance_to_box(pos, box)
            if d <= self.density_radius:
                count += 1
        if dyn is not None:
            total += 1
            center = np.asarray(dyn.get("position", np.zeros(3)), dtype=float)
            if np.linalg.norm(center[:2] - pos[:2]) <= self.density_radius:
                count += 1
        if total == 0:
            return 0.0
        return min(1.0, count / float(total))

    def _score_sample(self, sample: _TrajectorySample, weights: np.ndarray) -> float:
        w1, w2, w3 = weights
        return w1 * sample.heading_cost + w2 * (sample.clearance_cost + sample.cpa_cost) + w3 * sample.speed_cost

    def _optimize_weights(self, samples: List[_TrajectorySample]) -> np.ndarray:
        lb = self._weight_bounds[:, 0]
        ub = self._weight_bounds[:, 1]
        pop = lb + (ub - lb) * np.random.rand(self.ssa_population, 3)
        for _ in range(self.ssa_iterations):
            fitness = np.array([self._evaluate_weights(w, samples) for w in pop])
            order = np.argsort(fitness)
            best = pop[order[0]].copy()
            worst = pop[order[-1]].copy()
            n_prod = max(1, int(0.2 * len(pop)))
            for idx in order[:n_prod]:
                perturb = np.random.normal(0.0, 0.05, size=3)
                pop[idx] = best + perturb * (best - pop[idx])
            for idx in order[n_prod:]:
                beta = np.random.normal(0.0, 0.08, size=3)
                pop[idx] = pop[idx] + beta * (pop[idx] - worst)
            pop = np.clip(pop, lb, ub)
        fitness = np.array([self._evaluate_weights(w, samples) for w in pop])
        return pop[int(np.argmin(fitness))]

    def _evaluate_weights(self, weights: np.ndarray, samples: List[_TrajectorySample]) -> float:
        return min(self._score_sample(s, weights) for s in samples)

    def _wrap(self, ang: float) -> float:
        return (ang + math.pi) % (2.0 * math.pi) - math.pi

    def _brake_command(self, pos: np.ndarray, heading: float, goal: np.ndarray, speed: float) -> dict:
        heading_to_goal = math.atan2(goal[1] - pos[1], goal[0] - pos[0])
        h_cmd = heading_to_goal
        v_cmd = max(self.min_speed, min(speed, self.min_speed + 2.0))
        vel = np.array([v_cmd * math.cos(h_cmd), v_cmd * math.sin(h_cmd), self._vz_toward(goal, pos)], dtype=float)
        return {
            "velocity": vel,
            "heading": h_cmd,
            "roll": 0.0,
            "lookahead_target": goal,
            "weights": np.array([0.2, 0.5, 0.2], dtype=float),
            "density": 0.0,
        }
