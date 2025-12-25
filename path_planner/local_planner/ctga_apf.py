from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from path_planner.back_to_global import L1RecoveryPlanner
from path_planner.utils import g, min_turn_radius_from_roll

Vector = np.ndarray


@dataclass
class CTGAAPFCommand:
    velocity: Vector
    heading: float
    roll: float
    lookahead: Vector
    mode: str
    finished: bool
    meta: Dict[str, float]


class CTGAAPFPlanner:
    """
    CTGA + APF hybrid with TCPA/dCPA gating, angle switch, and corridor logic.

    - Dynamic risk: rho_dot < 0, 0 < tcpa < tcpa_th, d_cpa < d_safe (R + m + R_min + m_extra)
    - Mode switch: theta <= angle_switch_deg -> CTGA, else APF (also APF when obstacle is behind)
    - Static obstacles: default CTGA; narrow corridors fall back to APF
    - CTGA replans at a limited rate and locks the path to avoid oscillations
    - APF uses elliptical repulsion and disables dynamic repulsion when obstacle is opening (rho_dot >= 0)
    """

    def __init__(self, cfg: Dict[str, float], cruise_speed: float, max_bank_deg: float) -> None:
        self.cfg = cfg or {}
        self.speed_ref = float(self.cfg.get("reference_speed_mps", cruise_speed))
        self.max_bank_deg = float(max_bank_deg)
        self.max_bank_rad = math.radians(self.max_bank_deg)
        self.turn_radius_min = min_turn_radius_from_roll(self.speed_ref, self.max_bank_rad)
        self.angle_switch_deg = float(self.cfg.get("angle_switch_deg", 70.0))
        self.tcpa_time_threshold = float(self.cfg.get("tcpa_time_threshold_s", 60.0))
        self.phase_horizon = float(self.cfg.get("phase_horizon_s", self.tcpa_time_threshold))
        self.phase_samples = max(6, int(self.cfg.get("phase_samples", 24)))
        self.detection_range = float(self.cfg.get("detection_range_m", 1200.0))
        self.ignore_static = bool(self.cfg.get("ignore_static", False))
        self.safety_extra = float(self.cfg.get("safety_extra_m", 60.0))
        self.dynamic_buffer = float(self.cfg.get("dynamic_buffer_m", 0.0))
        self.static_buffer = float(self.cfg.get("static_buffer_m", 0.0))
        self.ctga_extra = float(self.cfg.get("ctga_extra_margin_m", 100.0))
        self.ctga_replan_interval = float(self.cfg.get("ctga_replan_interval_s", 5.0))
        self.narrow_corridor_width = float(
            self.cfg.get("narrow_corridor_width_m", 2.0 * (self.turn_radius_min + self.safety_extra))
        )
        self.wp_radius = float(self.cfg.get("waypoint_radius_m", 80.0))
        self.lookahead_apf = float(self.cfg.get("apf_lookahead_m", 400.0))
        self.apf_goal_gain = float(self.cfg.get("apf_goal_gain", 1.0))
        self.apf_rep_gain = float(self.cfg.get("apf_rep_gain", 18.0))
        self.apf_influence = float(self.cfg.get("apf_influence_m", 800.0))
        ellipse_cfg = self.cfg.get("apf_rep_ellipse", {}) or {}
        self.apf_long = float(ellipse_cfg.get("long_axis_scale", 1.0))
        self.apf_lat = float(ellipse_cfg.get("lat_axis_scale", 0.7))
        self.rho_dot_scale = float(self.cfg.get("rho_dot_scale", 5.0))
        self.phase_cost_gain = float(self.cfg.get("phase_cost_gain", 2.0))
        self.rejoin_clearance_extra = float(self.cfg.get("rejoin_clearance_extra_m", 60.0))
        self.lock_clearance_margin = float(self.cfg.get("lock_clearance_margin_m", 80.0))
        self.passed_clear_margin = float(self.cfg.get("passed_clear_margin_m", 150.0))
        weights = self.cfg.get("ctga_cost_weights", {}) or {}
        self.w_clear = float(weights.get("distance", 3.0))
        self.w_other = float(weights.get("other_obstacles", 1.5))
        self.w_goal = float(weights.get("goal", 0.4))
        self.mode = "idle"
        self.ctga_path: Optional[np.ndarray] = None
        self.ctga_radius: Optional[float] = None
        self.ctga_locked: bool = False
        self.ctga_timer = 0.0
        self._motion_signature: Optional[Tuple[float, float]] = None
        self.guidance = L1RecoveryPlanner(
            l1_distance=float(self.cfg.get("l1_distance_m", 180.0)),
            max_bank_deg=self.max_bank_deg,
            cruise_speed=self.speed_ref,
        )

    def reset(self) -> None:
        self.mode = "idle"
        self.ctga_path = None
        self.ctga_radius = None
        self.ctga_timer = 0.0
        self.ctga_locked = False
        self._motion_signature = None
        self.guidance.set_path(None)

    @staticmethod
    def _unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return fallback.copy()
        return vec / norm

    @staticmethod
    def _heading_basis(velocity: np.ndarray, heading: float) -> Tuple[np.ndarray, np.ndarray]:
        forward = np.asarray(velocity[:2], dtype=float)
        if np.linalg.norm(forward) < 1e-6:
            forward = np.array([math.cos(heading), math.sin(heading)], dtype=float)
        t_hat = CTGAAPFPlanner._unit(np.array([forward[0], forward[1], 0.0]), np.array([1.0, 0.0, 0.0]))
        s_hat = np.array([-t_hat[1], t_hat[0], 0.0], dtype=float)
        return t_hat, s_hat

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
            return diff if diff >= 1e-3 else 1e-3
        diff = (start_angle - end_angle) % (2.0 * math.pi)
        return -diff if diff <= -1e-3 else -1e-3

    @staticmethod
    def _cylinders(static_boxes: Optional[Sequence[Sequence[float]]]) -> List[Tuple[np.ndarray, float]]:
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

    def evaluate_dynamic(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        obstacle: Optional[dict],
    ) -> Dict[str, float]:
        if obstacle is None:
            return {
                "risk": False,
                "distance": float("inf"),
                "tcpa": float("inf"),
                "tcpa_phase": float("inf"),
                "d_cpa": float("inf"),
                "approaching": False,
                "theta_deg": 180.0,
                "rho_dot": 0.0,
                "behind": True,
                "detected": False,
                "omega": 0.0,
            }
        obs_pos = np.asarray(obstacle.get("position", np.zeros(3)), dtype=float)
        obs_vel = np.asarray(obstacle.get("velocity", np.zeros(3)), dtype=float)
        motion = obstacle.get("motion") or {}
        base_vel = np.asarray(obstacle.get("base_velocity", np.zeros(3)), dtype=float)
        linear_offset = np.asarray(obstacle.get("linear_offset", np.zeros(3)), dtype=float)
        has_orbit = motion.get("type") == "circular" and abs(float(motion.get("radius", 0.0))) > 1e-3
        omega = float(motion.get("omega", 0.0)) if has_orbit else 0.0
        phase0 = float(motion.get("phase", 0.0)) if has_orbit else 0.0
        center = np.asarray(motion.get("center", obs_pos), dtype=float) if has_orbit else obs_pos

        def obs_future(t: float) -> np.ndarray:
            if has_orbit:
                angle = phase0 + omega * t
                pos_xy = np.array(
                    [center[0] + motion["radius"] * math.cos(angle), center[1] + motion["radius"] * math.sin(angle)],
                    dtype=float,
                )
                return np.array([pos_xy[0], pos_xy[1], center[2]], dtype=float) + linear_offset + base_vel * t
            return obs_pos + obs_vel * t

        best_t = 0.0
        best_dist = float("inf")
        t_grid = np.linspace(0.0, self.phase_horizon, self.phase_samples)
        for t in t_grid:
            pu = np.asarray(position, dtype=float) + np.asarray(velocity, dtype=float) * t
            po = obs_future(float(t))
            d = float(np.linalg.norm((pu - po)[:2]))
            if d < best_dist:
                best_dist = d
                best_t = float(t)
        obs_future_pos = obs_future(best_t)
        rel_phase = obs_future_pos - (np.asarray(position, dtype=float) + np.asarray(velocity, dtype=float) * best_t)
        rel_phase_xy = rel_phase[:2]
        rel_phase_dist = float(np.linalg.norm(rel_phase_xy))
        if has_orbit:
            obs_future_vel = (
                obs_future(best_t + 1e-2) - obs_future(best_t - 1e-2)
            ) / 2e-2  # finite diff for tangential velocity
        else:
            obs_future_vel = obs_vel
        rel_vel = obs_future_vel - np.asarray(velocity, dtype=float)
        rel_vel_xy = rel_vel[:2]
        rho_dot = float(np.dot(rel_phase_xy, rel_vel_xy) / max(rel_phase_dist, 1e-3))
        approaching = rho_dot < 0.0
        tcpa_phase = best_t
        heading_vec = self._heading_basis(velocity, 0.0)[0]
        r_hat = self._unit(np.array([rel_phase_xy[0], rel_phase_xy[1], 0.0]), np.array([1.0, 0.0, 0.0]))
        theta = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(heading_vec, r_hat))))))
        behind = float(np.dot(rel_phase_xy, heading_vec[:2])) <= 0.0
        d_safe = float(obstacle.get("radius", 0.0)) + self.dynamic_buffer + self.turn_radius_min + self.safety_extra
        risk = approaching and rel_phase_dist <= self.detection_range and 0.0 <= tcpa_phase < self.phase_horizon and best_dist < d_safe
        return {
            "risk": bool(risk),
            "distance": float(np.linalg.norm((obs_pos - position)[:2])),
            "detected": rel_phase_dist <= self.detection_range,
            "tcpa": float("inf"),
            "tcpa_phase": tcpa_phase,
            "d_cpa": best_dist,
            "approaching": approaching,
            "theta_deg": theta,
            "rho_dot": rho_dot,
            "behind": behind,
            "d_safe": d_safe,
            "rel_xy": rel_phase_xy,
            "rel_vel_xy": rel_vel_xy,
            "omega": omega,
            "phase_center": center,
        }

    def evaluate_static(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        static_boxes: Optional[Sequence[Sequence[float]]],
    ) -> Dict[str, float]:
        if self.ignore_static:
            return {"risk": False, "distance": float("inf"), "narrow_corridor": False}
        cylinders = self._cylinders(static_boxes)
        if not cylinders:
            return {"risk": False, "distance": float("inf"), "narrow_corridor": False}
        pos_xy = np.asarray(position[:2], dtype=float)
        vel_xy = np.asarray(velocity[:2], dtype=float)
        closest = min(cylinders, key=lambda c: float(np.linalg.norm(pos_xy - c[0]) - c[1]))
        rel = closest[0] - pos_xy
        dist = float(np.linalg.norm(rel))
        rho_dot = float(np.dot(rel, -vel_xy) / max(np.linalg.norm(rel), 1e-3))
        d_safe = closest[1] + self.static_buffer + self.turn_radius_min + self.safety_extra
        # Tighter gating for statics: only consider within both detection_range and d_safe band.
        risk = dist <= min(self.detection_range, d_safe + 60.0)
        narrow = self._narrow_corridor(cylinders)
        return {
            "risk": bool(risk),
            "distance": dist,
            "center": closest[0],
            "radius": closest[1],
            "rho_dot": rho_dot,
            "d_safe": d_safe,
            "narrow_corridor": narrow,
        }

    def _narrow_corridor(self, cylinders: List[Tuple[np.ndarray, float]]) -> bool:
        if len(cylinders) < 2:
            return False
        for idx in range(len(cylinders)):
            for jdx in range(idx + 1, len(cylinders)):
                c_a, r_a = cylinders[idx]
                c_b, r_b = cylinders[jdx]
                width = float(np.linalg.norm(c_a - c_b) - (r_a + self.static_buffer) - (r_b + self.static_buffer))
                if width < self.narrow_corridor_width:
                    return True
        return False

    def _ctga_follow_radius(self, obstacle_radius: float, is_dynamic: bool) -> float:
        base = obstacle_radius + (self.dynamic_buffer if is_dynamic else self.static_buffer)
        return max(base, self.turn_radius_min) + self.ctga_extra

    def _path_clearance(
        self,
        path: np.ndarray,
        primary_center: np.ndarray,
        primary_radius: float,
        other_cylinders: List[Tuple[np.ndarray, float]],
    ) -> Tuple[float, float]:
        pc = np.asarray(primary_center[:2], dtype=float)
        min_primary = float("inf")
        min_other = float("inf")
        for pt in np.asarray(path, dtype=float):
            dist_primary = float(np.linalg.norm(pt[:2] - pc)) - primary_radius
            min_primary = min(min_primary, dist_primary)
            for center, rad in other_cylinders:
                dist_other = float(np.linalg.norm(pt[:2] - center)) - rad
                min_other = min(min_other, dist_other)
        return max(min_primary, 0.0), max(min_other, 0.0)

    def _ctga_candidates(
        self,
        position: np.ndarray,
        goal: np.ndarray,
        center: np.ndarray,
        follow_radius: float,
        other_cylinders: List[Tuple[np.ndarray, float]],
        omega: float,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        start_xy = np.asarray(position[:2], dtype=float)
        goal_xy = np.asarray(goal[:2], dtype=float)
        candidates: List[Tuple[float, np.ndarray]] = []
        preferred_cross = (goal_xy - start_xy)[0] * (center[1] - start_xy[1]) - (goal_xy - start_xy)[1] * (
            center[0] - start_xy[0]
        )
        preferred = 1 if preferred_cross >= 0 else -1
        for orientation in (1, -1):
            entry_angle = self._tangent_angle(center, start_xy, follow_radius, orientation)
            exit_angle = self._tangent_angle(center, goal_xy, follow_radius, -orientation)
            entry_point = self._point_on_circle(center, follow_radius, entry_angle)
            exit_point = self._point_on_circle(center, follow_radius, exit_angle)
            sweep = self._arc_sweep(entry_angle, exit_angle, orientation)
            arc_len = abs(sweep * follow_radius)
            line_cost = np.linalg.norm(start_xy - entry_point) + np.linalg.norm(exit_point - goal_xy)
            bias = 0.8 if orientation == preferred else 1.0
            total_cost = bias * (arc_len + line_cost)
            num_arc = max(6, int(abs(sweep) / (math.pi / 18.0)))
            path_points: List[np.ndarray] = []
            entry_z = float(position[2])
            exit_z = float(goal[2])
            path_points.append(np.array([entry_point[0], entry_point[1], entry_z], dtype=float))
            for idx in range(1, num_arc):
                frac = idx / num_arc
                angle = entry_angle + orientation * frac * abs(sweep)
                xy = self._point_on_circle(center, follow_radius, angle)
                z = entry_z + (exit_z - entry_z) * frac
                path_points.append(np.array([xy[0], xy[1], z], dtype=float))
            path_points.append(np.array([exit_point[0], exit_point[1], exit_z], dtype=float))
            path_points.append(np.asarray(goal, dtype=float))
            path = np.asarray(path_points, dtype=float)
            d_primary, d_other = self._path_clearance(path, center, follow_radius, other_cylinders)
            goal_cost = float(np.linalg.norm(goal_xy - exit_point))
            yaw_rate_uav = (self.speed_ref / max(follow_radius, 1e-3)) * orientation
            cost = (
                self.w_clear * (1.0 / max(d_primary, 1.0))
                + self.w_other * (1.0 / max(d_other, 1.0))
                + self.w_goal * goal_cost
                + self.phase_cost_gain * abs(omega - yaw_rate_uav)
            )
            cost += total_cost * 1e-3  # small tie-breaker for shorter arcs
            candidates.append((cost, path))
        if not candidates:
            return None, None
        candidates.sort(key=lambda c: c[0])
        return candidates[0][1], follow_radius

    def _plan_ctga_path(
        self,
        position: np.ndarray,
        goal: np.ndarray,
        obstacle_center: np.ndarray,
        obstacle_radius: float,
        is_dynamic: bool,
        static_boxes: Optional[Sequence[Sequence[float]]],
        omega: float,
    ) -> Optional[np.ndarray]:
        obstacle_center = np.asarray(obstacle_center[:2], dtype=float)
        goal = self._enforce_rejoin_clearance(goal, obstacle_center, obstacle_radius)
        follow_radius = self._ctga_follow_radius(obstacle_radius, is_dynamic)
        cylinders = self._cylinders(static_boxes)
        path, radius = self._ctga_candidates(position, goal, obstacle_center, follow_radius, cylinders, omega)
        if path is not None:
            self.ctga_radius = radius
            self.ctga_path = path
            self.guidance.set_path(self.ctga_path)
            self.guidance.set_target_index(0)
            d_primary, _ = self._path_clearance(path, obstacle_center, follow_radius, cylinders)
            self.ctga_locked = d_primary > self.lock_clearance_margin
        return path

    def _enforce_rejoin_clearance(self, goal: np.ndarray, obstacle_center: np.ndarray, obstacle_radius: float) -> np.ndarray:
        desired = np.asarray(goal, dtype=float)
        if obstacle_center is None:
            return desired
        center = np.asarray(obstacle_center, dtype=float)
        dist = float(np.linalg.norm(desired[:2] - center[:2]))
        min_req = obstacle_radius + self.rejoin_clearance_extra
        if dist >= min_req:
            return desired
        vec = desired[:2] - center[:2]
        if np.linalg.norm(vec) < 1e-6:
            vec = np.array([1.0, 0.0], dtype=float)
        vec = vec / np.linalg.norm(vec)
        corrected_xy = center[:2] + vec * min_req
        corrected = desired.copy()
        corrected[0], corrected[1] = corrected_xy[0], corrected_xy[1]
        return corrected

    def _apf_force(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        goal: np.ndarray,
        dynamic_obstacle: Optional[dict],
        dynamic_metrics: Dict[str, float],
        static_boxes: Optional[Sequence[Sequence[float]]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(position, dtype=float)
        goal_vec = np.asarray(goal, dtype=float) - pos
        if np.linalg.norm(goal_vec) < 1e-6:
            goal_vec = np.array([1.0, 0.0, 0.0], dtype=float)
        f_att = self.apf_goal_gain * goal_vec / np.linalg.norm(goal_vec)
        f_rep = np.zeros(3, dtype=float)
        t_hat, s_hat = self._heading_basis(velocity, heading)

        def add_rep(center: np.ndarray, radius: float, rho_dot: float) -> None:
            nonlocal f_rep
            rel = pos - center
            dist = float(np.linalg.norm(rel))
            if dist < 1e-6 or dist >= self.apf_influence:
                return
            if rho_dot >= 0.0:
                return
            n_hat = rel / dist
            gain = self.apf_rep_gain * (1.0 / dist - 1.0 / self.apf_influence) * (1.0 / (dist * dist))
            force = gain * n_hat
            f_par = float(np.dot(force, t_hat))
            f_lat = float(np.dot(force, s_hat))
            force_scaled = self.apf_long * f_par * t_hat + self.apf_lat * f_lat * s_hat
            f_rep = f_rep + force_scaled

        if dynamic_obstacle is not None:
            obs_pos = np.asarray(dynamic_obstacle.get("position", np.zeros(3)), dtype=float)
            rho = dynamic_metrics.get("rho_dot", -1.0)
            add_rep(obs_pos, float(dynamic_obstacle.get("radius", 0.0)), rho)

        for center, radius in self._cylinders(static_boxes):
            add_rep(np.array([center[0], center[1], pos[2]], dtype=float), radius, -1.0)

        total = f_att + f_rep
        if np.linalg.norm(total) < 1e-6:
            total = f_att
        direction = total / np.linalg.norm(total)
        lookahead = pos + direction * self.lookahead_apf
        return direction, lookahead

    def plan(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        goal: np.ndarray,
        static_boxes: Optional[Sequence[Sequence[float]]],
        dynamic_obstacle: Optional[dict],
        dynamic_metrics: Optional[Dict[str, float]],
        static_metrics: Optional[Dict[str, float]],
        dt: float,
    ) -> CTGAAPFCommand:
        self.ctga_timer += float(dt)
        dyn = dynamic_metrics or self.evaluate_dynamic(position, velocity, dynamic_obstacle)
        stat = static_metrics or self.evaluate_static(position, velocity, static_boxes)
        desired_mode = "idle"
        obstacle_center = None
        obstacle_radius = None
        is_dynamic = False
        omega = float(dyn.get("omega", 0.0))
        center_xy_for_clear = None

        if dyn.get("risk", False):
            desired_mode = "ctga" if dyn.get("theta_deg", 180.0) <= self.angle_switch_deg else "apf"
            if dynamic_obstacle:
                obstacle_center = np.asarray(dynamic_obstacle.get("position", np.zeros(3)), dtype=float)
                center_xy_for_clear = obstacle_center[:2]
            obstacle_radius = float(dynamic_obstacle.get("radius", 0.0)) if dynamic_obstacle else 0.0
            is_dynamic = True
        elif stat.get("risk", False):
            desired_mode = "apf" if stat.get("narrow_corridor", False) else "ctga"
            obstacle_center = np.array([stat.get("center", np.zeros(2))[0], stat.get("center", np.zeros(2))[1]], dtype=float)
            obstacle_radius = float(stat.get("radius", 0.0))
            is_dynamic = False

        # State machine transitions
        if self.mode != desired_mode:
            self.mode = desired_mode
            self.ctga_timer = self.ctga_replan_interval  # force evaluation on entry

        if self.mode == "ctga" and obstacle_center is not None:
            need_replan = self.ctga_path is None
            # If already locked, only replan when safety violated or motion changed significantly.
            if not need_replan and self.ctga_timer >= self.ctga_replan_interval:
                cylinders = self._cylinders(static_boxes)
                d_primary, _ = self._path_clearance(
                    self.ctga_path,
                    np.asarray(obstacle_center[:2], dtype=float),
                    self.ctga_radius or obstacle_radius,
                    cylinders,
                )
                motion_changed = False
                if self._motion_signature is not None:
                    prev_center_norm, prev_omega = self._motion_signature
                    motion_changed = abs(prev_omega - omega) > 1e-3 or abs(prev_center_norm - float(np.linalg.norm(obstacle_center[:2]))) > 5.0
                need_replan = (not self.ctga_locked) or d_primary <= self.lock_clearance_margin or motion_changed
            if need_replan:
                center_xy = np.asarray(obstacle_center[:2], dtype=float)
                self._plan_ctga_path(position, goal, center_xy, obstacle_radius, is_dynamic, static_boxes, omega)
                self.ctga_timer = 0.0
                self._motion_signature = (float(np.linalg.norm(center_xy)), omega)
            if self.ctga_path is not None and len(self.ctga_path) >= 2:
                cmd = self.guidance.plan(position, velocity)
                self.guidance.advance_if_reached(position, self.wp_radius)
                target = self.guidance.current_target()
                lookahead = target if target is not None else np.asarray(goal, dtype=float)
                return CTGAAPFCommand(
                    velocity=cmd.velocity,
                    heading=cmd.heading,
                    roll=cmd.roll,
                    lookahead=np.asarray(lookahead, dtype=float),
                    mode="ctga",
                    finished=False,
                    meta={
                        "theta_deg": dyn.get("theta_deg", 0.0),
                        "tcpa_phase": dyn.get("tcpa_phase", float("inf")),
                        "d_cpa": dyn.get("d_cpa", float("inf")),
                    },
                )

        # If obstacle is now clearly behind and outside clearance, drop to APF/IDLE.
        if obstacle_center is not None and self.ctga_radius is not None and self.mode == "ctga":
            rel_center = np.asarray(obstacle_center[:2], dtype=float) - np.asarray(position[:2], dtype=float)
            goal_vec = np.asarray(goal[:2], dtype=float) - np.asarray(position[:2], dtype=float)
            center_dist = float(np.linalg.norm(rel_center))
            if np.dot(goal_vec, rel_center) <= 0.0 and center_dist >= (self.ctga_radius + self.passed_clear_margin):
                self.mode = "idle"
                self.ctga_path = None
                self.ctga_locked = False
                self.ctga_radius = None

        direction, lookahead = self._apf_force(position, velocity, heading, goal, dynamic_obstacle, dyn, static_boxes)
        speed = max(self.speed_ref, float(np.linalg.norm(velocity[:2])))
        vel_cmd = direction * speed
        heading_cmd = math.atan2(direction[1], direction[0])
        roll_cmd = math.atan2(speed * speed, max(self.turn_radius_min * g, 1e-3)) if abs(direction[0]) + abs(direction[1]) > 0 else 0.0
        finished = not dyn.get("risk", False) and not stat.get("risk", False)
        if finished:
            self.mode = "idle"
            self.ctga_path = None
            self.ctga_locked = False
        return CTGAAPFCommand(
            velocity=vel_cmd,
            heading=heading_cmd,
            roll=roll_cmd,
            lookahead=np.asarray(lookahead, dtype=float),
            mode="apf" if self.mode != "idle" else "idle",
            finished=finished,
            meta={"theta_deg": dyn.get("theta_deg", 0.0), "tcpa": dyn.get("tcpa", float("inf"))},
        )
