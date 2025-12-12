"""
Integrated navigation pipeline with APF-based local avoidance and recovery.

The module keeps the public API that the simulator relies on (plan_step,
get_pipeline_status, etc.) while implementing the weighted APF algorithm
described in the task requirements together with a simple L1-based recovery
controller.  The dynamic obstacle parameters are read from
``examples/recovery_config.json`` so the offline simulations and PNG exports
can share the same configuration files.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from path_planner.local_planner import (
    AdaptiveDWAPlanner,
    DynamicAPFPlanner,
    ObstacleState,
    boxes_to_obstacles,
    dynamic_dict_to_obstacle,
)
from path_planner.back_to_global import L1RecoveryPlanner
from path_planner.utils import min_turn_radius_from_roll


ConfigDict = Dict[str, Any]


class IntegratedUAVNavigationPipeline:
    """Global path follower with weighted APF local avoidance and recovery."""

    def __init__(
        self,
        global_path: List[np.ndarray],
        config_file: Optional[str] = None,
        config_overrides: Optional[ConfigDict] = None,
        corridor_half_width_m: Optional[float] = None,
    ) -> None:
        if not global_path:
            raise ValueError("global_path must contain at least one waypoint.")
        self.global_path = [np.asarray(p, dtype=float) for p in global_path]
        self.global_path_np = np.asarray(self.global_path, dtype=float)
        self.current_waypoint_idx = 0
        cfg = self._load_config(config_file)
        if config_overrides:
            cfg = self._merge_configs(cfg, config_overrides)
        self.config = cfg
        self.pipeline_cfg = cfg.get("pipeline", {}) or {}
        self.cruise_speed = float(self.pipeline_cfg.get("cruise_speed", 50.0))
        self.waypoint_radius = float(self.pipeline_cfg.get("waypoint_radius", 60.0))
        self.corridor_half_width = float(self.pipeline_cfg.get("corridor_half_width_m", 0.0))
        if corridor_half_width_m is not None:
            self.corridor_half_width = float(corridor_half_width_m)
        self.local_cfg = cfg.get("local_avoidance", {}) or {}
        self.local_algo = str(self.local_cfg.get("algorithm", "apf")).lower()
        self.dynamic_cfg = cfg.get("dynamic", {}) or {}
        self.nav_state = "normal"
        self.dynamic_obstacle = dynamic_dict_to_obstacle(self.dynamic_cfg.get("obstacle"))
        self.dynamic_enabled = bool(self.dynamic_cfg.get("enabled", False)) and self.dynamic_obstacle is not None
        self._dynamic_position = (
            self.dynamic_obstacle.position.copy() if self.dynamic_obstacle is not None else None
        )
        self._dynamic_velocity = (
            self.dynamic_obstacle.velocity.copy() if self.dynamic_obstacle is not None else None
        )
        self.detection_range = float(self.dynamic_cfg.get("detection_range_m", 1500.0))
        self.safety_radius = float(self.dynamic_cfg.get("safety_radius_m", 350.0))
        self.tcpa_horizon = float(self.dynamic_cfg.get("tcpa_horizon_s", 60.0))
        self.turn_radius_min = min_turn_radius_from_roll(
            self.cruise_speed, math.radians(float(self.pipeline_cfg.get("max_roll_deg", 35.0)))
        )
        self.local_target_index = len(self.global_path) - 1
        self.rejoin_index = self._infer_rejoin_index()
        self.local_planner = self._build_local_planner()
        self.dwa_planner = self._build_dwa_planner()
        self.recovery_planner = L1RecoveryPlanner(
            l1_distance=float(self.local_cfg.get("recovery_l1_distance_m", 200.0)),
            max_bank_deg=float(self.pipeline_cfg.get("max_roll_deg", 35.0)),
            cruise_speed=self.cruise_speed,
        )
        self.recovery_planner.set_path(self.global_path_np)
        self.local_guidance = L1RecoveryPlanner(
            l1_distance=float(self.local_cfg.get("recovery_l1_distance_m", 200.0)),
            max_bank_deg=float(self.pipeline_cfg.get("max_roll_deg", 35.0)),
            cruise_speed=self.cruise_speed,
        )
        self.local_path: Optional[np.ndarray] = None
        self._last_threat = {"risk": False, "distance": float("inf"), "tcpa": float("inf"), "detected": False}

    # ------------------------------------------------------------------ utils
    def _load_config(self, config_file: Optional[str]) -> ConfigDict:
        if not config_file:
            return self._default_config()
        try:
            return json.loads(Path(config_file).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return self._default_config()

    @staticmethod
    def _merge_configs(base: ConfigDict, overrides: ConfigDict) -> ConfigDict:
        merged = dict(base or {})
        for key, value in (overrides or {}).items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = IntegratedUAVNavigationPipeline._merge_configs(merged[key], value)
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _default_config() -> ConfigDict:
        return {
            "pipeline": {"cruise_speed": 50.0, "waypoint_radius": 60.0},
            "local_avoidance": {"algorithm": "apf"},
            "dynamic": {},
        }

    def _current_waypoint(self) -> np.ndarray:
        return self.global_path[min(self.current_waypoint_idx, len(self.global_path) - 1)]

    def _build_local_planner(self) -> Optional[DynamicAPFPlanner]:
        if self.local_algo != "apf":
            return None
        influence = float(self.local_cfg.get("influence_distance_m", self.detection_range))
        planner = DynamicAPFPlanner(
            attractive_gain=float(self.local_cfg.get("k_att", 1.0)),
            repulsive_gain=float(self.local_cfg.get("k_rep", 14.0)),
            direction_gamma=float(self.local_cfg.get("gamma", 2.4)),
            velocity_gain=float(self.local_cfg.get("k_vel", 1.5)),
            influence_distance=influence,
            max_speed=self.cruise_speed,
            max_roll_deg=float(self.pipeline_cfg.get("max_roll_deg", 35.0)),
            corridor_path=self.global_path_np,
            corridor_half_width=self.corridor_half_width,
        )
        planner.set_target(self.global_path[-1])
        return planner

    def _build_dwa_planner(self) -> Optional[AdaptiveDWAPlanner]:
        if self.local_algo != "dwa":
            return None
        planner = AdaptiveDWAPlanner(max_speed=self.cruise_speed)
        planner.set_target(self.global_path[-1])
        return planner

    def _infer_rejoin_index(self) -> int:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return len(self.global_path) - 1
        center_xy = self.dynamic_obstacle.position[:2]
        xy = self.global_path_np[:, :2]
        distances = np.linalg.norm(xy - center_xy, axis=1)
        closest_idx = int(np.argmin(distances))
        safety_margin = self.dynamic_obstacle.radius + self.safety_radius + max(self.corridor_half_width, 100.0)
        for idx in range(closest_idx, len(self.global_path)):
            if distances[idx] >= safety_margin:
                return idx
        return len(self.global_path) - 1

    def _rejoin_target(self) -> np.ndarray:
        idx = np.clip(self.local_target_index, 0, len(self.global_path) - 1)
        return self.global_path[idx]

    def _update_dynamic_position(self, dt: float) -> None:
        if not self.dynamic_enabled or self._dynamic_position is None or self._dynamic_velocity is None:
            return
        self._dynamic_position = self._dynamic_position + self._dynamic_velocity * float(dt)

    def _current_dynamic_obstacle(self) -> Optional[ObstacleState]:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return None
        pos = (
            np.asarray(self._dynamic_position, dtype=float)
            if self._dynamic_position is not None
            else self.dynamic_obstacle.position
        )
        vel = (
            np.asarray(self._dynamic_velocity, dtype=float)
            if self._dynamic_velocity is not None
            else self.dynamic_obstacle.velocity
        )
        return ObstacleState(
            position=pos.copy(),
            radius=self.dynamic_obstacle.radius,
            height=self.dynamic_obstacle.height,
            velocity=vel.copy(),
            weight=self.dynamic_obstacle.weight,
        )

    def _distance_to_target(self, position: np.ndarray, target: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(target, dtype=float) - np.asarray(position, dtype=float)))

    def _evaluate_dynamic_threat(self, position: np.ndarray, velocity: np.ndarray) -> Dict[str, Any]:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return {"risk": False, "distance": float("inf"), "tcpa": float("inf"), "detected": False}
        dyn_pos = (
            np.asarray(self._dynamic_position, dtype=float)
            if self._dynamic_position is not None
            else self.dynamic_obstacle.position
        )
        rel_xy = dyn_pos[:2] - position[:2]
        distance_xy = float(np.linalg.norm(rel_xy))
        detected = distance_xy <= self.detection_range
        rel_vel_xy = (
            np.asarray(self._dynamic_velocity, dtype=float)[:2]
            if self._dynamic_velocity is not None
            else np.zeros(2, dtype=float)
        ) - velocity[:2]
        rel_vel_norm = float(np.dot(rel_vel_xy, rel_vel_xy))
        tcpa = float("inf")
        if rel_vel_norm > 1e-6:
            tcpa = -float(np.dot(rel_xy, rel_vel_xy)) / rel_vel_norm
        tcpa_eff = np.clip(tcpa, 0.0, self.tcpa_horizon)
        closest_vec = rel_xy + rel_vel_xy * tcpa_eff
        cpa_distance = float(np.linalg.norm(closest_vec))
        radius = float(self.dynamic_obstacle.radius)
        avoid_radius = radius + self.safety_radius
        height = float(self.dynamic_obstacle.height or 0.0)
        if height <= 0.0:
            inside_height = True
        else:
            half_h = 0.5 * height
            z_min = dyn_pos[2] - half_h - 5.0
            z_max = dyn_pos[2] + half_h + 5.0
            inside_height = z_min <= position[2] <= z_max
        risk = detected and inside_height and (
            distance_xy <= avoid_radius or (0.0 <= tcpa <= self.tcpa_horizon and cpa_distance <= avoid_radius)
        )
        return {"risk": bool(risk), "distance": distance_xy, "tcpa": tcpa, "detected": detected}

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + math.pi) % (2.0 * math.pi) - math.pi)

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
        offset = math.acos(radius / d)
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

    def _build_ctga_path(self, position: np.ndarray, velocity: np.ndarray) -> Optional[np.ndarray]:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return None
        center = np.asarray(self.dynamic_obstacle.position[:2], dtype=float)
        rejoin = self._rejoin_target()
        target_xy = np.asarray(rejoin[:2], dtype=float)
        start_xy = np.asarray(position[:2], dtype=float)
        radius_follow = max(float(self.dynamic_obstacle.radius) + self.safety_radius, self.turn_radius_min)
        vel_xy = np.asarray(velocity[:2], dtype=float)
        if np.linalg.norm(vel_xy) < 1e-3:
            vel_xy = target_xy - start_xy
        rel = center - start_xy
        cross_pref = vel_xy[0] * rel[1] - vel_xy[1] * rel[0]
        preferred = -1 if cross_pref >= 0 else 1
        options = []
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
            options.append((total_cost, orientation, entry_angle, exit_angle, entry_point, exit_point, sweep))
        if not options:
            return None
        options.sort(key=lambda x: x[0])
        _, orientation, entry_angle, exit_angle, entry_point, exit_point, sweep = options[0]
        num_arc = max(4, int(abs(sweep) / (math.pi / 18.0)))
        path_points: List[np.ndarray] = []
        entry_z = float(position[2])
        exit_z = float(rejoin[2])
        path_points.append(np.array([entry_point[0], entry_point[1], entry_z], dtype=float))
        for idx in range(1, num_arc):
            frac = idx / num_arc
            angle = entry_angle + orientation * frac * abs(sweep)
            xy = self._point_on_circle(center, radius_follow, angle)
            z = entry_z + (exit_z - entry_z) * frac
            path_points.append(np.array([xy[0], xy[1], z], dtype=float))
        path_points.append(np.array([exit_point[0], exit_point[1], exit_z], dtype=float))
        path_points.append(rejoin.copy())
        return np.asarray(path_points, dtype=float)

    def _enter_local_mode(self, position: np.ndarray, velocity: np.ndarray) -> None:
        if self.nav_state == "local_avoidance":
            return
        self.nav_state = "local_avoidance"
        self.local_target_index = max(self.rejoin_index, self.current_waypoint_idx + 1)
        target = self._rejoin_target()
        if self.local_planner is not None:
            self.local_planner.set_target(target)
        if self.dwa_planner is not None:
            self.dwa_planner.set_target(target)
        self.local_path = self._build_ctga_path(position, velocity)
        if self.local_path is not None and len(self.local_path) >= 2:
            self.local_guidance.set_path(self.local_path)
            self.local_guidance.set_target_index(0)
        else:
            self.local_path = None

    def _enter_recovery_mode(self) -> None:
        if self.nav_state == "recovery":
            return
        self.nav_state = "recovery"
        self.recovery_planner.set_target_index(self.local_target_index)
        self.local_path = None
        self.local_guidance.set_path(None)

    def _complete_recovery(self) -> None:
        self.nav_state = "normal"
        self.current_waypoint_idx = max(self.current_waypoint_idx, self.local_target_index)
        self.local_path = None
        self.local_guidance.set_path(None)

    def _plan_normal(
        self, position: np.ndarray, velocity: np.ndarray, heading: float
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        waypoint = self._current_waypoint()
        diff = waypoint - position
        dist = float(np.linalg.norm(diff))
        if dist < self.waypoint_radius and self.current_waypoint_idx < len(self.global_path) - 1:
            self.current_waypoint_idx += 1
            waypoint = self._current_waypoint()
            diff = waypoint - position
            dist = float(np.linalg.norm(diff))
        norm = float(np.linalg.norm(diff))
        if norm < 1e-6:
            vel_cmd = velocity
        else:
            vel_cmd = diff / norm * self.cruise_speed
        heading_cmd = math.atan2(vel_cmd[1], vel_cmd[0]) if np.linalg.norm(vel_cmd[:2]) > 1e-6 else heading
        return vel_cmd, heading_cmd, 0.0, waypoint, dist

    def _plan_local(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        obstacles: Optional[Sequence[Sequence[float]]],
        dt: float,
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        if self.local_path is not None:
            cmd = self.local_guidance.plan(position, velocity)
            waypoint = cmd.target
            self.local_guidance.advance_if_reached(position, self.waypoint_radius * 0.8)
            dist = self._distance_to_target(position, waypoint)
            return cmd.velocity, cmd.heading, cmd.roll, waypoint, dist
        static_obs = boxes_to_obstacles(obstacles or [])
        dyn_obs = self._current_dynamic_obstacle()
        dyn_list = [dyn_obs] if dyn_obs is not None else []
        target = self._rejoin_target()
        if self.local_planner is not None:
            cmd = self.local_planner.plan_with_sets(position, velocity, heading, static_obs, dyn_list, dt=dt)
            vel_cmd = cmd.velocity
            heading_cmd = cmd.heading
            roll_cmd = cmd.roll
        elif self.dwa_planner is not None:
            dwa_cmd = self.dwa_planner.plan(position, velocity, dt=dt)
            vel_cmd = dwa_cmd.velocity
            heading_cmd = dwa_cmd.heading
            roll_cmd = 0.0
        else:
            vel_cmd, heading_cmd, roll_cmd, _, _ = self._plan_normal(position, velocity, heading)
        dist = self._distance_to_target(position, target)
        return vel_cmd, heading_cmd, roll_cmd, target, dist

    def _plan_recovery(
        self, position: np.ndarray, velocity: np.ndarray
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        cmd = self.recovery_planner.plan(position, velocity)
        waypoint = cmd.target
        dist = self._distance_to_target(position, waypoint)
        self.recovery_planner.advance_if_reached(position, self.waypoint_radius)
        return cmd.velocity, cmd.heading, cmd.roll, waypoint, dist

    # ---------------------------------------------------------------- plan API
    def plan_step(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        obstacles: Optional[Any] = None,
        dt: float = 1.0,
    ) -> Dict[str, Any]:
        del current_roll  # roll feedback not used in this offline pipeline
        pos = np.asarray(uav_position, dtype=float)
        vel = np.asarray(uav_velocity, dtype=float)
        self._update_dynamic_position(dt)
        threat = self._evaluate_dynamic_threat(pos, vel)
        if threat["risk"]:
            self._enter_local_mode(pos, vel)
        elif self.nav_state == "local_avoidance":
            if self.local_path is not None:
                if self.local_guidance.is_finished():
                    self._enter_recovery_mode()
            elif not threat["detected"]:
                self._enter_recovery_mode()
        if self.nav_state == "recovery":
            if self._distance_to_target(pos, self._rejoin_target()) <= self.waypoint_radius:
                self._complete_recovery()

        if self.nav_state == "local_avoidance":
            vel_cmd, heading_cmd, roll_cmd, waypoint, dist = self._plan_local(pos, vel, uav_heading, obstacles, dt)
        elif self.nav_state == "recovery":
            vel_cmd, heading_cmd, roll_cmd, waypoint, dist = self._plan_recovery(pos, vel)
        else:
            vel_cmd, heading_cmd, roll_cmd, waypoint, dist = self._plan_normal(pos, vel, uav_heading)

        self._last_threat = threat
        return {
            "state": self.nav_state,
            "velocity_command": vel_cmd,
            "heading_command": heading_cmd,
            "roll_command": roll_cmd,
            "next_waypoint": waypoint,
            "waypoint_distance": dist,
            "local_avoidance": {"active": self.nav_state != "normal", "algorithm": self.local_algo},
            "collision": {
                "risk": threat.get("risk", False),
                "distance_m": threat.get("distance"),
                "tcpa_s": threat.get("tcpa"),
                "detected": threat.get("detected", False),
            },
        }

    # --------------------------------------------------------------- utilities
    def get_pipeline_status(self) -> Dict[str, Any]:
        return {
            "navigation_state": self.nav_state,
            "current_waypoint_index": self.current_waypoint_idx,
            "total_waypoints": len(self.global_path),
            "local_algorithm": self.local_algo,
            "rejoin_index": self.rejoin_index,
            "dynamic_enabled": self.dynamic_enabled,
        }


# ---------------------------------------------------------------------- CLI
def _load_path(path_json: Optional[str]) -> List[np.ndarray]:
    if not path_json:
        return [
            np.array([0.0, 0.0, 50.0]),
            np.array([100.0, 0.0, 50.0]),
            np.array([300.0, 200.0, 50.0]),
        ]
    data = json.loads(Path(path_json).read_text(encoding="utf-8"))
    pts = data.get("points_enu") or data.get("path") or data.get("points") or []
    if not pts:
        raise ValueError(f"No points found in {path_json}")
    return [np.array(p[:3], dtype=float) for p in pts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrated navigation pipeline dry-run.")
    parser.add_argument("--path-json", type=str, default=None)
    parser.add_argument("--config", type=str, default="examples/recovery_config.json")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--dt", type=float, default=1.0)
    args = parser.parse_args()

    global_path = _load_path(args.path_json)
    pipeline = IntegratedUAVNavigationPipeline(global_path=global_path, config_file=args.config)
    pos = np.array(global_path[0], dtype=float)
    vel = np.array([pipeline.cruise_speed, 0.0, 0.0], dtype=float)
    heading = 0.0

    print("Initial pipeline status:")
    print(json.dumps(pipeline.get_pipeline_status(), indent=2))

    for step in range(max(1, args.steps)):
        result = pipeline.plan_step(pos.copy(), vel.copy(), heading, 0.0, dt=args.dt)
        vel = np.asarray(result["velocity_command"], dtype=float)
        heading = float(result["heading_command"])
        pos = pos + vel * float(args.dt)
        print(f"[step {step+1}] state={result['state']} waypoint_dist={result['waypoint_distance']:.1f} m")

    print("Final pipeline status:")
    print(json.dumps(pipeline.get_pipeline_status(), indent=2))


if __name__ == "__main__":
    main()
