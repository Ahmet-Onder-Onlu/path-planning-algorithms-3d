from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from path_planner.utils import min_turn_radius_from_roll, roll_from_turning_radius


@dataclass
class MankaCommand:
    velocity: np.ndarray
    heading: float
    roll: float
    lookahead: np.ndarray
    meta: dict


@dataclass
class _Candidate:
    delta: float
    delta_h: float
    velocity: np.ndarray
    direction: np.ndarray
    lookahead: np.ndarray
    turn_radius: float
    cost: float


class MANKAPlanner:
    """
    Hybrid predictive APF + commit-based escape planner (MANKA).

    - Mode switching on CPA: APF by default, escape when t_CPA/d_CPA exceed hard limits.
    - APF: attractive + dynamically weighted repulsion (distance + CPA).
    - Deflection: cost-minimized heading offset with commit time to prevent oscillation.
    - Vertical maneuvers: admitted only if pitch/altitude gates pass and heavily fuel-biased.
    - Outputs an escape/biased waypoint for upstream L1 guidance.
    """

    def __init__(
        self,
        cruise_speed: float,
        max_bank_deg: float,
        safety_radius: float,
        k_att: float = 1.0,
        k_rep: float = 16.0,
        d_safe: float = 900.0,
        d0: float = 600.0,
        T0: float = 28.0,
        tcpa_soft: float = 20.0,
        cpa_soft: float = 450.0,
        tcpa_crit: float = 12.0,
        cpa_crit: Optional[float] = None,
        tcpa_hyst: Optional[float] = None,
        cpa_hyst: Optional[float] = None,
        sigma_d: float = 120.0,
        horizon_s: float = 4.0,
        delta_max_deg: float = 45.0,
        delta_samples: int = 9,
        t_commit: float = 3.0,
        eps_force: float = 0.1,
        goal_threshold: float = 200.0,
        k_def: float = 0.9,
        theta_max_deg: float = 18.0,
        h_min: float = 60.0,
        h_step: float = 60.0,
        alpha_climb: float = 6.0,
        alpha_desc: float = 25.0,
        w_obs: float = 1.6,
        w_goal: float = 0.6,
        w_turn: float = 0.9,
        w_fuel: float = 1.2,
        w_clear: float = 0.4,
    ) -> None:
        self.cruise_speed = float(cruise_speed)
        self.max_bank_rad = math.radians(max_bank_deg)
        self.safety_radius = float(safety_radius)
        self.k_att = float(k_att)
        self.k_rep = float(k_rep)
        self.d_safe = float(d_safe)
        self.d0 = float(d0)
        self.T0 = float(T0)
        self.tcpa_soft = float(tcpa_soft)
        self.cpa_soft = float(cpa_soft)
        self.tcpa_crit = float(tcpa_crit)
        self.cpa_crit = float(cpa_crit) if cpa_crit is not None else self.safety_radius
        self.tcpa_hyst = float(tcpa_hyst) if tcpa_hyst is not None else self.tcpa_crit + 4.0
        self.cpa_hyst = float(cpa_hyst) if cpa_hyst is not None else self.cpa_crit + 80.0
        self.sigma_d = float(sigma_d)
        self.horizon_s = float(horizon_s)
        self.delta_max = math.radians(delta_max_deg)
        self.delta_samples = max(3, int(delta_samples))
        self.t_commit = float(t_commit)
        self.eps_force = float(eps_force)
        self.goal_threshold = float(goal_threshold)
        self.k_def = float(k_def)
        self.theta_max = math.radians(theta_max_deg)
        self.h_min = float(h_min)
        self.h_step = float(h_step)
        self.alpha_climb = float(alpha_climb)
        self.alpha_desc = float(alpha_desc)
        self.w_obs = float(w_obs)
        self.w_goal = float(w_goal)
        self.w_turn = float(w_turn)
        self.w_fuel = float(w_fuel)
        self.w_clear = float(w_clear)
        self.min_radius = min_turn_radius_from_roll(self.cruise_speed, self.max_bank_rad)
        self.mode = "APF"
        self._commit_elapsed = 0.0
        self._last_delta = 0.0
        self._prev_vel: Optional[np.ndarray] = None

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
    ) -> MankaCommand:
        pos = np.asarray(position, dtype=float)
        vel = np.asarray(velocity, dtype=float)
        goal_np = np.asarray(goal, dtype=float)
        heading = float(heading)
        dt = max(1e-3, float(dt))
        speed = max(1.0, float(np.linalg.norm(vel[:2])))
        t_cpa, d_cpa = self._threat_metrics(threat)
        self._update_mode(t_cpa, d_cpa, dt)
        f_total = self._apf_force(pos, vel, goal_np, static_obstacles, dynamic_obstacle)
        dist_goal = float(np.linalg.norm(goal_np - pos))
        local_min = np.linalg.norm(f_total) < self.eps_force and dist_goal > self.goal_threshold
        soft_risk = t_cpa < self.tcpa_soft and d_cpa < self.cpa_soft

        cmd_dir = self._unit(f_total if np.linalg.norm(f_total) > 1e-6 else goal_np - pos)
        meta_mode = "apf"
        chosen: Optional[_Candidate] = None

        if self.mode == "APF":
            if local_min or soft_risk:
                chosen = self._select_candidate(pos, cmd_dir, goal_np, static_obstacles, dynamic_obstacle, speed)
                blend_dir = self._unit(cmd_dir + self.k_def * chosen.direction)
                cmd_dir = blend_dir
                meta_mode = "blend_deflect"
                self._commit_elapsed = 0.0
                self._last_delta = chosen.delta
        else:
            hold = self._commit_elapsed < self.t_commit and self._accel_norm(vel, dt) <= 1.0
            if hold:
                delta_use = self._last_delta
                chosen = self._select_candidate(
                    pos, cmd_dir, goal_np, static_obstacles, dynamic_obstacle, speed, preferred_delta=delta_use
                )
            else:
                chosen = self._select_candidate(pos, cmd_dir, goal_np, static_obstacles, dynamic_obstacle, speed)
                self._commit_elapsed = 0.0
            cmd_dir = chosen.direction
            meta_mode = "escape"
            self._last_delta = chosen.delta

        vel_cmd = np.array([cmd_dir[0] * self.cruise_speed, cmd_dir[1] * self.cruise_speed, 0.0], dtype=float)
        lookahead = pos + cmd_dir * self.cruise_speed * self.horizon_s
        if chosen is not None and abs(chosen.delta_h) > 1e-3:
            vz = chosen.delta_h / self.horizon_s
            max_vz = self.cruise_speed * math.tan(self.theta_max)
            vz = float(np.clip(vz, -max_vz, max_vz))
            vxy = math.sqrt(max(self.cruise_speed * self.cruise_speed - vz * vz, 1.0))
            vel_cmd = np.array([cmd_dir[0] * vxy, cmd_dir[1] * vxy, vz], dtype=float)
            lookahead = np.array([pos[0] + vel_cmd[0] * self.horizon_s, pos[1] + vel_cmd[1] * self.horizon_s, pos[2] + chosen.delta_h], dtype=float)

        heading_cmd = math.atan2(vel_cmd[1], vel_cmd[0])
        turn_radius = self._radius_from_delta(self._last_delta, speed)
        roll_cmd = roll_from_turning_radius(self.cruise_speed, turn_radius)
        meta = {
            "mode": self.mode,
            "mode_detail": meta_mode,
            "t_cpa": t_cpa,
            "d_cpa": d_cpa,
            "local_min": local_min,
            "selected_delta_deg": math.degrees(self._last_delta),
            "vertical_step_m": chosen.delta_h if chosen else 0.0,
        }
        self._prev_vel = vel.copy()
        return MankaCommand(velocity=vel_cmd, heading=heading_cmd, roll=roll_cmd, lookahead=lookahead, meta=meta)

    # -------------------------------------------------------------- internals
    def _apf_force(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        goal: np.ndarray,
        static_obstacles: Sequence[Sequence[float]],
        dynamic_obstacle: Optional[dict],
    ) -> np.ndarray:
        att = self.k_att * self._unit(goal - position)
        rep = np.zeros(3, dtype=float)
        for box in static_obstacles or []:
            rep += self._repulsive_box(position, box)
        if dynamic_obstacle is not None:
            rep += self._repulsive_dynamic(position, velocity, dynamic_obstacle)
        return att + rep

    def _repulsive_box(self, position: np.ndarray, box: Sequence[float]) -> np.ndarray:
        arr = np.asarray(box, dtype=float).reshape(-1)
        if arr.size < 6:
            return np.zeros(3, dtype=float)
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        closest = np.array(
            [
                np.clip(position[0], xmin, xmax),
                np.clip(position[1], ymin, ymax),
                np.clip(position[2], zmin, zmax),
            ],
            dtype=float,
        )
        r = position - closest
        d = float(np.linalg.norm(r))
        if d < 1e-6:
            r = np.array([1.0, 0.0, 0.0], dtype=float)
            d = 1e-6
        alpha = math.exp(-d / self.d0)
        if d >= self.d_safe:
            return np.zeros(3, dtype=float)
        gain = self.k_rep * alpha * (1.0 / d - 1.0 / self.d_safe)
        return gain * r / d

    def _repulsive_dynamic(self, position: np.ndarray, velocity: np.ndarray, obs: dict) -> np.ndarray:
        center = np.asarray(obs.get("position"), dtype=float)
        radius = float(obs.get("radius", 0.0)) + self.safety_radius
        rel = position - center
        d = float(np.linalg.norm(rel))
        rel_vel = velocity[:2] - np.asarray(obs.get("velocity", [0.0, 0.0, 0.0]), dtype=float)[:2]
        tcpa = self._tcpa(rel[:2], rel_vel)
        alpha = math.exp(-d / self.d0) * math.exp(-tcpa / self.T0) if math.isfinite(tcpa) else math.exp(-d / self.d0)
        if d >= self.d_safe:
            return np.zeros(3, dtype=float)
        gain = self.k_rep * alpha * (1.0 / max(d, 1e-3) - 1.0 / self.d_safe)
        return gain * rel / max(d, 1e-3)

    def _select_candidate(
        self,
        position: np.ndarray,
        base_dir: np.ndarray,
        goal: np.ndarray,
        static_obstacles: Sequence[Sequence[float]],
        dynamic_obstacle: Optional[dict],
        speed: float,
        preferred_delta: Optional[float] = None,
    ) -> _Candidate:
        base_dir = self._unit(base_dir)
        deltas = np.linspace(-self.delta_max, self.delta_max, self.delta_samples)
        if preferred_delta is not None:
            deltas = np.unique(np.concatenate([[preferred_delta], deltas]))
        candidates: List[_Candidate] = []
        vertical_options = self._vertical_steps(position)
        for delta in deltas:
            rotated = self._rotate_z(base_dir, delta)
            lookahead = position + rotated * self.cruise_speed * self.horizon_s
            radius = self._radius_from_delta(delta, speed)
            cost = self._cost(lookahead, goal, radius, 0.0, static_obstacles, dynamic_obstacle, delta)
            cand = _Candidate(delta=delta, delta_h=0.0, velocity=rotated * self.cruise_speed, direction=rotated, lookahead=lookahead, turn_radius=radius, cost=cost)
            candidates.append(cand)
        for dh in vertical_options:
            rotated = self._rotate_z(base_dir, 0.0)
            lookahead = np.array(
                [
                    position[0] + rotated[0] * self.cruise_speed * self.horizon_s,
                    position[1] + rotated[1] * self.cruise_speed * self.horizon_s,
                    position[2] + dh,
                ],
                dtype=float,
            )
            radius = float("inf")
            cost = self._cost(lookahead, goal, radius, dh, static_obstacles, dynamic_obstacle, 0.0)
            cand = _Candidate(delta=0.0, delta_h=dh, velocity=np.array([rotated[0] * self.cruise_speed, rotated[1] * self.cruise_speed, dh / self.horizon_s], dtype=float), direction=rotated, lookahead=lookahead, turn_radius=radius, cost=cost)
            candidates.append(cand)
        if not candidates:
            fallback_dir = self._unit(base_dir)
            lookahead = position + fallback_dir * self.cruise_speed * self.horizon_s
            return _Candidate(0.0, 0.0, fallback_dir * self.cruise_speed, fallback_dir, lookahead, float("inf"), 0.0)
        best = min(candidates, key=lambda c: (c.cost, abs(c.delta), -c.turn_radius))
        return best

    def _vertical_steps(self, position: np.ndarray) -> List[float]:
        steps = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            dh = mult * self.h_step
            theta_req = math.atan2(dh, self.cruise_speed * self.horizon_s)
            target_alt = position[2] + dh
            if abs(theta_req) > self.theta_max:
                continue
            if target_alt < self.h_min:
                continue
            steps.append(dh)
        return steps

    def _cost(
        self,
        lookahead: np.ndarray,
        goal: np.ndarray,
        radius: float,
        delta_h: float,
        static_obstacles: Sequence[Sequence[float]],
        dynamic_obstacle: Optional[dict],
        delta: float,
    ) -> float:
        dists = []
        for box in static_obstacles or []:
            dists.append(self._distance_to_box(lookahead, box))
        if dynamic_obstacle is not None:
            d_dyn = self._distance_to_dyn(lookahead, dynamic_obstacle)
            dists.append(d_dyn)
        if not dists:
            dists = [float("inf")]
        d_min = min(dists)
        J_obs = sum(math.exp(-max(d, 1e-3) / self.sigma_d) for d in dists)
        J_goal = float(np.linalg.norm(lookahead - goal))
        if radius < self.min_radius:
            J_turn = float("inf")
        else:
            J_turn = (self.min_radius / max(radius, 1e-3)) ** 2
        altitude_after = lookahead[2]
        J_fuel = self.alpha_climb * max(0.0, delta_h) + self.alpha_desc * max(0.0, self.h_min - altitude_after)
        J_clear = math.exp(-max(d_min, 1e-3) / self.sigma_d)
        return self.w_obs * J_obs + self.w_goal * J_goal + self.w_turn * J_turn + self.w_fuel * J_fuel + self.w_clear * J_clear + 0.05 * abs(delta)

    def _distance_to_box(self, point: np.ndarray, box: Sequence[float]) -> float:
        arr = np.asarray(box, dtype=float).reshape(-1)
        if arr.size < 6:
            return float("inf")
        xmin, ymin, zmin, xmax, ymax, zmax = arr[:6]
        dx = max(xmin - point[0], 0.0, point[0] - xmax)
        dy = max(ymin - point[1], 0.0, point[1] - ymax)
        dz = max(zmin - point[2], 0.0, point[2] - zmax)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _distance_to_dyn(self, point: np.ndarray, obs: dict) -> float:
        center = np.asarray(obs.get("position"), dtype=float)
        vel = np.asarray(obs.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
        pred = center + vel * self.horizon_s
        radius = float(obs.get("radius", 0.0))
        height = float(obs.get("height", 0.0))
        dxdy = np.linalg.norm(point[:2] - pred[:2])
        dz = abs(point[2] - pred[2])
        radial = max(0.0, dxdy - radius)
        if height > 0.0:
            dz = max(0.0, dz - 0.5 * height)
        return math.hypot(radial, dz)

    def _update_mode(self, t_cpa: float, d_cpa: float, dt: float) -> None:
        if self.mode == "APF" and t_cpa < self.tcpa_crit and d_cpa < self.cpa_crit:
            self.mode = "ESCAPE"
            self._commit_elapsed = 0.0
            return
        if self.mode == "ESCAPE":
            self._commit_elapsed += dt
            if self._commit_elapsed >= self.t_commit and t_cpa > self.tcpa_hyst and d_cpa > self.cpa_hyst:
                self.mode = "APF"
                self._commit_elapsed = 0.0

    def _threat_metrics(self, threat: Optional[dict]) -> tuple[float, float]:
        if not threat:
            return float("inf"), float("inf")
        t_cpa = float(threat.get("tcpa", float("inf")))
        d_cpa = float(threat.get("cpa_distance", threat.get("distance", float("inf"))))
        if not math.isfinite(t_cpa):
            t_cpa = float("inf")
        if not math.isfinite(d_cpa):
            d_cpa = float("inf")
        return t_cpa, d_cpa

    def _accel_norm(self, velocity: np.ndarray, dt: float) -> float:
        if self._prev_vel is None:
            return 0.0
        dv = velocity - self._prev_vel
        return float(np.linalg.norm(dv) / max(dt, 1e-3))

    def _radius_from_delta(self, delta: float, speed: float) -> float:
        if abs(delta) < 1e-6:
            return float("inf")
        yaw_rate = delta / self.horizon_s
        return speed / abs(yaw_rate)

    def _tcpa(self, rel_pos_xy: np.ndarray, rel_vel_xy: np.ndarray) -> float:
        denom = float(np.dot(rel_vel_xy, rel_vel_xy))
        if denom < 1e-9:
            return float("inf")
        tcpa = -float(np.dot(rel_pos_xy, rel_vel_xy)) / denom
        return tcpa if tcpa >= 0.0 else float("inf")

    def _unit(self, vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            return np.array([1.0, 0.0, 0.0], dtype=float)
        return vec / norm

    def _rotate_z(self, vec: np.ndarray, delta: float) -> np.ndarray:
        c, s = math.cos(delta), math.sin(delta)
        return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]], dtype=float)
