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

from path_planner.back_to_global import L1RecoveryPlanner
from path_planner.local_planner import (
    APFSAPlanner,
    CTGAAPFPlanner,
    CAPFPlanner,
    QuaternionVOPlanner,
    SSADWAPlanner,
    SwarmAPFPlanner,
)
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
        self.hybrid_cfg = self.local_cfg.get("hybrid", {}) if isinstance(self.local_cfg, dict) else {}
        ctga_cfg = self.local_cfg.get("ctga", {}) if isinstance(self.local_cfg, dict) else {}
        ctgav2_cfg = self.local_cfg.get("ctgav2", {}) if isinstance(self.local_cfg, dict) else {}
        algo_raw = str(self.local_cfg.get("algorithm", "ctga")).lower()
        if algo_raw in ("cpa_apf", "cpa-apf", "cpaapf", "ctga_apf", "ctga-apf", "ctgaapf"):
            algo_raw = "ctga_apf"
        self.hybrid_profile: Optional[str] = None
        if algo_raw in ("hybrid", "hybir", "hybrid2", "hybrid3"):
            self.hybrid_profile = "hybrid" if algo_raw in ("hybrid", "hybir") else algo_raw
            base_algo = str(self.hybrid_cfg.get("base_algorithm", "ctga")).lower()
            self.local_algo = base_algo if base_algo else "ctga"
        else:
            self.local_algo = algo_raw
        if self.local_algo in ("both", "all", "hepsi"):
            self.local_algo = "ctga"
        if self.hybrid_profile is not None and self.local_algo not in ("ctga", "ctga + l1"):
            self.local_algo = "ctga"
        self.ssadwa_planner: Optional[SSADWAPlanner] = None
        self.capf_planner: Optional[CAPFPlanner] = None
        self.qvo_planner: Optional[QuaternionVOPlanner] = None
        self.apf_sa_planner: Optional[APFSAPlanner] = None
        self.swarm_apf_planner: Optional[SwarmAPFPlanner] = None
        self.ctga_apf_planner: Optional[CTGAAPFPlanner] = None
        self.dynamic_cfg = cfg.get("dynamic", {}) or {}
        self.nav_state = "normal"
        self.dynamic_obstacle = self._parse_dynamic_obstacle(self.dynamic_cfg.get("obstacle"))
        self.dynamic_motion = self.dynamic_obstacle.get("motion") if self.dynamic_obstacle else None
        self.dynamic_enabled = bool(self.dynamic_cfg.get("enabled", False)) and self.dynamic_obstacle is not None
        self._base_velocity = (
            self.dynamic_obstacle["velocity"].copy() if self.dynamic_obstacle is not None else None
        )
        self._dynamic_velocity = self._base_velocity.copy() if self._base_velocity is not None else None
        self._linear_offset = np.zeros(3, dtype=float)
        self._motion_angle = float(self.dynamic_motion.get("phase", 0.0)) if self.dynamic_motion else 0.0
        if self.dynamic_motion:
            self._dynamic_position = self._circular_position(self._motion_angle)
            if self._dynamic_velocity is None:
                self._dynamic_velocity = self._circular_velocity(self._motion_angle)
        else:
            self._dynamic_position = (
                self.dynamic_obstacle["position"].copy() if self.dynamic_obstacle is not None else None
            )
        self.detection_range = float(self.dynamic_cfg.get("detection_range_m", 1500.0))
        self.safety_radius = float(self.dynamic_cfg.get("safety_radius_m", 350.0))
        self.tcpa_horizon = float(self.dynamic_cfg.get("tcpa_horizon_s", 60.0))
        self.turn_radius_min = min_turn_radius_from_roll(
            self.cruise_speed, math.radians(float(self.pipeline_cfg.get("max_roll_deg", 35.0)))
        )
        self.local_target_index = len(self.global_path) - 1
        self.rejoin_index = self._infer_rejoin_index()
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
        self.local_clearance_margin = float(
            self.local_cfg.get(
                "ctga_static_margin_m",
                ctga_cfg.get("static_margin_m", 120.0),
            )
        )
        self.ctga_dynamic_margin = float(
            self.local_cfg.get(
                "ctga_dynamic_margin_m",
                ctga_cfg.get("dynamic_margin_m", min(self.safety_radius, 180.0)),
            )
        )
        self.ctga_radius_buffer_scale = float(
            self.local_cfg.get("ctga_radius_buffer_scale", ctga_cfg.get("radius_buffer_scale", 0.0))
        )
        self.ctga_extra_buffer_m = float(
            self.local_cfg.get("ctga_extra_buffer_m", ctga_cfg.get("extra_buffer_m", 0.0))
        )
        replan_hz = float(self.local_cfg.get("ctga_replan_hz", ctga_cfg.get("replan_hz", 1.0)))
        replan_interval = float(self.local_cfg.get("ctga_replan_interval_s", ctga_cfg.get("replan_interval_s", 0.0)))
        if replan_interval <= 0.0:
            replan_interval = 1.0 / replan_hz if replan_hz > 1e-6 else 1.0
        self.ctga_replan_interval = max(0.1, replan_interval)
        ctgav2_replan = ctgav2_cfg.get("replan_interval_s")
        if ctgav2_replan is not None:
            self.ctga_replan_interval = max(0.1, float(ctgav2_replan))
        hybrid_replan = self.hybrid_cfg.get("ctga_replan_interval_s")
        if hybrid_replan is not None:
            self.ctga_replan_interval = max(0.1, float(hybrid_replan))
        self._ctga_replan_timer = 0.0
        # Hybrid profile switches
        keep_cfg = self.hybrid_cfg.get("ctga_keep_target_on_replan")
        exit_cfg = self.hybrid_cfg.get("ctga_exit_when_safe")
        self.ctga_keep_target_on_replan = bool(keep_cfg) if keep_cfg is not None else self.hybrid_profile != "hybrid2"
        self.ctga_exit_when_not_approaching = bool(exit_cfg) if exit_cfg is not None else self.hybrid_profile != "hybrid2"
        self.hybrid_release_margin = float(self.hybrid_cfg.get("release_margin_m", 30.0))
        self.ctgav2_clear_margin = float(ctgav2_cfg.get("clear_margin_m", 0.6 * self.safety_radius))
        self.local_path: Optional[np.ndarray] = None
        self._ctga_release_radius: Optional[float] = None
        self._current_ctga_radius: Optional[float] = None
        self._last_threat = {"risk": False, "distance": float("inf"), "tcpa": float("inf"), "detected": False}
        self._ctgav2_locked = False
        self._risk_counter = 0
        self._clear_counter = 0
        self._risk_confirm_steps = int(max(1, float(self.local_cfg.get("risk_confirm_steps", 3))))
        self._risk_clear_steps = int(max(1, float(self.local_cfg.get("risk_clear_steps", 8))))
        # Engage/exit distances (helps avoid late turns or cutting through the obstacle)
        engage_default = max(self.safety_radius + 200.0, 0.8 * self.detection_range)
        exit_default = max(self.safety_radius + 300.0, self.detection_range)
        self.engage_distance = float(self.local_cfg.get("engage_distance_m", engage_default))
        self.exit_distance = float(self.local_cfg.get("exit_distance_m", exit_default))
        if self.local_algo in ("ssadwa", "advanced_dwa", "advanced-dwa", "advanced_dynamic_window"):
            self.ssadwa_planner = self._build_ssadwa()
        if self.local_algo in ("capf", "apf_cauchy"):
            self.capf_planner = self._build_capf()
        if self.local_algo in ("qvo", "quat_vo", "3dvo", "vo_quat"):
            self.qvo_planner = self._build_qvo()
        if self.local_algo in ("apf_sa", "apfsa"):
            self.apf_sa_planner = self._build_apf_sa()
        if self.local_algo in ("swarm_apf", "swarm-apf", "swarmapf"):
            self.swarm_apf_planner = self._build_swarm_apf()
        if self.local_algo in ("ctga_apf",):
            self.ctga_apf_planner = self._build_ctga_apf()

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

    def _build_ssadwa(self) -> SSADWAPlanner:
        cfg = self.local_cfg.get("ssadwa", {}) if isinstance(self.local_cfg, dict) else {}
        cfg = cfg or self.local_cfg or {}
        max_speed = float(cfg.get("max_speed_mps", self.cruise_speed))
        min_speed = float(cfg.get("min_speed_mps", max(8.0, 0.35 * self.cruise_speed)))
        return SSADWAPlanner(
            max_speed=max_speed,
            min_speed=min_speed,
            max_yaw_rate=math.radians(float(cfg.get("max_yaw_rate_deg", 45.0))),
            max_accel=float(cfg.get("max_accel_mps2", 8.0)),
            max_yaw_accel=math.radians(float(cfg.get("max_yaw_accel_deg_s2", 45.0))),
            safety_radius=float(self.dynamic_cfg.get("safety_radius_m", self.safety_radius)),
            horizon_s=float(cfg.get("horizon_s", cfg.get("sampling_horizon_s", 3.0))),
            step_s=float(cfg.get("step_s", cfg.get("sampling_dt_s", 0.2))),
            density_threshold=float(cfg.get("obstacle_density_threshold", 0.25)),
            target_slowdown_dist=float(cfg.get("target_slowdown_dist_m", 400.0)),
            density_scale=float(cfg.get("window_density_scale", 0.6)),
            target_scale=float(cfg.get("window_target_scale", 0.7)),
            base_vel_resolution=float(cfg.get("velocity_resolution", cfg.get("base_velocity_resolution", 3.0))),
            base_yaw_resolution=math.radians(float(cfg.get("yaw_resolution_deg", 6.0))),
            density_radius=float(cfg.get("density_radius_m", 800.0)),
            ssa_population=int(cfg.get("ssa_population", 12)),
            ssa_iterations=int(cfg.get("ssa_iterations", 10)),
        )

    def _build_capf(self) -> CAPFPlanner:
        cfg = self.local_cfg.get("capf", {}) if isinstance(self.local_cfg, dict) else {}
        cfg = cfg or self.local_cfg or {}
        return CAPFPlanner(
            k_att=float(cfg.get("k_att", 1.0)),
            k_rep=float(cfg.get("k_rep", 18.0)),
            rot_gain=float(cfg.get("rot_gain", 0.6)),
            ellipse_scale=float(cfg.get("ellipse_scale", 1.0)),
            safety_radius=float(self.dynamic_cfg.get("safety_radius_m", 350.0)),
            cruise_speed=self.cruise_speed,
            max_bank_deg=float(self.pipeline_cfg.get("max_roll_deg", 35.0)),
            min_speed=float(cfg.get("min_speed_mps", max(8.0, 0.35 * self.cruise_speed))),
        )

    def _build_qvo(self) -> QuaternionVOPlanner:
        cfg = self.local_cfg.get("qvo", {}) if isinstance(self.local_cfg, dict) else {}
        cfg = cfg or self.local_cfg or {}
        plane_angles = cfg.get("plane_angles_deg", [0.0, 45.0, -45.0, 90.0, -90.0])
        return QuaternionVOPlanner(
            safety_radius=float(self.dynamic_cfg.get("safety_radius_m", 350.0)),
            detection_range_m=float(self.dynamic_cfg.get("detection_range_m", 1000.0)),
            cruise_speed=self.cruise_speed,
            max_bank_deg=float(self.pipeline_cfg.get("max_roll_deg", 35.0)),
            plane_angles_deg=plane_angles,
            alpha_max_deg=float(cfg.get("alpha_max_deg", 35.0)),
            vz_gain=float(cfg.get("vz_gain", 0.25)),
        )

    def _build_apf_sa(self) -> APFSAPlanner:
        cfg = self.local_cfg.get("apf_sa", {}) if isinstance(self.local_cfg, dict) else {}
        cfg = cfg or self.local_cfg or {}
        return APFSAPlanner(cfg)

    def _build_swarm_apf(self) -> SwarmAPFPlanner:
        cfg = self.local_cfg.get("swarm_apf", {}) if isinstance(self.local_cfg, dict) else {}
        cfg = cfg or self.local_cfg or {}
        if cfg.get("max_speed_mps") is None:
            cfg = dict(cfg)
            cfg["max_speed_mps"] = self.cruise_speed
        if cfg.get("min_speed_mps") is None:
            cfg = dict(cfg)
            cfg["min_speed_mps"] = max(8.0, 0.35 * self.cruise_speed)
        return SwarmAPFPlanner(cfg)

    def _build_ctga_apf(self) -> CTGAAPFPlanner:
        cfg = self.local_cfg.get("ctga_apf", {}) if isinstance(self.local_cfg, dict) else {}
        cfg = cfg or self.local_cfg or {}
        return CTGAAPFPlanner(cfg, cruise_speed=self.cruise_speed, max_bank_deg=float(self.pipeline_cfg.get("max_roll_deg", 35.0)))

    def _current_waypoint(self) -> np.ndarray:
        return self.global_path[min(self.current_waypoint_idx, len(self.global_path) - 1)]

    @staticmethod
    def _parse_dynamic_obstacle(cfg: Optional[dict]):
        if not cfg:
            return None
        center = np.asarray(cfg.get("position_enu", [0.0, 0.0, 0.0]), dtype=float)
        radius = float(cfg.get("radius_m", 200.0))
        height = float(cfg.get("height_m", 0.0))
        speed = float(cfg.get("speed_mps", 0.0))
        heading = math.radians(float(cfg.get("heading_deg", 0.0)))
        climb = float(cfg.get("climb_rate_mps", 0.0))
        velocity = np.array([speed * math.cos(heading), speed * math.sin(heading), climb], dtype=float)
        motion_cfg = cfg.get("motion") or {}
        motion = None
        if motion_cfg:
            motion_type = str(motion_cfg.get("type", "")).lower()
            if motion_type == "circular":
                motion_radius = float(motion_cfg.get("radius_m", 0.0))
                if motion_radius > 1e-3:
                    center_motion = np.asarray(motion_cfg.get("center_enu", center.tolist()), dtype=float).reshape(-1)
                    if center_motion.size < 3:
                        center_motion = np.pad(center_motion, (0, 3 - center_motion.size), constant_values=0.0)
                    omega = motion_cfg.get("angular_speed_rad_s")
                    if omega is None:
                        deg_per_sec = motion_cfg.get("angular_speed_dps", motion_cfg.get("angular_speed_deg_s"))
                        if deg_per_sec is not None:
                            omega = math.radians(float(deg_per_sec))
                        else:
                            period = float(motion_cfg.get("period_s", 0.0))
                            omega = 2.0 * math.pi / period if period > 1e-3 else 0.0
                    omega = float(omega)
                    clockwise = bool(motion_cfg.get("clockwise", False))
                    omega = -abs(omega) if clockwise else abs(omega)
                    phase = math.radians(float(motion_cfg.get("phase_deg", 0.0)))
                    motion = {
                        "type": "circular",
                        "center": center_motion,
                        "radius": motion_radius,
                        "omega": omega,
                        "phase": phase,
                        "vertical_rate": float(motion_cfg.get("vertical_rate_mps", 0.0)),
                    }
                    if abs(omega) < 1e-6:
                        motion = None
        data = {
            "position": center,
            "radius": radius,
            "height": height,
            "velocity": velocity,
        }
        if motion:
            data["motion"] = motion
        return data

    def _advance_index_by_distance(self, start_idx: int, lookahead_m: float) -> int:
        if start_idx >= len(self.global_path) - 1 or lookahead_m <= 0.0:
            return start_idx
        accum = 0.0
        for i in range(start_idx, len(self.global_path) - 1):
            seg = float(np.linalg.norm(self.global_path_np[i + 1] - self.global_path_np[i]))
            accum += seg
            if accum >= lookahead_m:
                return i + 1
        return len(self.global_path) - 1

    def _infer_rejoin_index(self) -> int:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return len(self.global_path) - 1
        center_xy = self.dynamic_obstacle["position"][:2]
        xy = self.global_path_np[:, :2]
        distances = np.linalg.norm(xy - center_xy, axis=1)
        closest_idx = int(np.argmin(distances))
        safety_margin = self.dynamic_obstacle["radius"] + self.safety_radius + max(self.corridor_half_width, 100.0)
        base_idx = len(self.global_path) - 1
        for idx in range(closest_idx, len(self.global_path)):
            if distances[idx] >= safety_margin:
                base_idx = idx
                break
        lookahead_cfg = 0.0
        if isinstance(self.local_cfg, dict):
            lookahead_cfg = float(self.local_cfg.get("rejoin_lookahead_m", 0.0) or 0.0)
        return self._advance_index_by_distance(base_idx, lookahead_cfg)

    def _rejoin_target(self) -> np.ndarray:
        idx = np.clip(self.local_target_index, 0, len(self.global_path) - 1)
        return self.global_path[idx]

    def _update_dynamic_position(self, dt: float) -> None:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return
        step = float(dt)
        base_vel = self._base_velocity.copy() if self._base_velocity is not None else np.zeros(3, dtype=float)
        if self.dynamic_motion and self.dynamic_motion.get("type") == "circular":
            self._motion_angle += float(self.dynamic_motion["omega"]) * step
            orbit_pos = self._circular_position(self._motion_angle)
            self._linear_offset = self._linear_offset + base_vel * step
            orbit_vel = self._circular_velocity(self._motion_angle)
            self._dynamic_position = orbit_pos + self._linear_offset
            self._dynamic_velocity = orbit_vel + base_vel
            return
        if self._dynamic_position is None:
            self._dynamic_position = self.dynamic_obstacle["position"].copy()
        self._dynamic_position = self._dynamic_position + base_vel * step
        self._dynamic_velocity = base_vel

    def _distance_to_target(self, position: np.ndarray, target: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(target, dtype=float) - np.asarray(position, dtype=float)))

    def _evaluate_dynamic_threat(self, position: np.ndarray, velocity: np.ndarray) -> Dict[str, Any]:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return {"risk": False, "distance": float("inf"), "tcpa": float("inf"), "detected": False}
        dyn_pos = (
            np.asarray(self._dynamic_position, dtype=float)
            if self._dynamic_position is not None
            else self.dynamic_obstacle["position"]
        )
        rel_xy = dyn_pos[:2] - position[:2]
        distance_xy = float(np.linalg.norm(rel_xy))
        if self._ctga_release_radius is not None:
            if distance_xy <= self._ctga_release_radius:
                return {"risk": False, "distance": distance_xy, "tcpa": float("inf"), "detected": False}
            self._ctga_release_radius = None
        detected = distance_xy <= self.detection_range
        obs_vel_xy = (
            np.asarray(self._dynamic_velocity, dtype=float)[:2]
            if self._dynamic_velocity is not None
            else np.asarray(self.dynamic_obstacle["velocity"], dtype=float)[:2]
        )
        rel_vel_xy = obs_vel_xy - velocity[:2]
        rel_vel_norm = float(np.dot(rel_vel_xy, rel_vel_xy))
        closing = float(np.dot(rel_xy, rel_vel_xy)) < 0.0
        tcpa = float("inf")
        if rel_vel_norm > 1e-6:
            tcpa = -float(np.dot(rel_xy, rel_vel_xy)) / rel_vel_norm
        tcpa_eff = np.clip(tcpa, 0.0, self.tcpa_horizon)
        closest_vec = rel_xy + rel_vel_xy * tcpa_eff
        cpa_distance = float(np.linalg.norm(closest_vec))
        uav_future_xy = position[:2] + velocity[:2] * tcpa_eff
        obstacle_future_xy = dyn_pos[:2] + obs_vel_xy * tcpa_eff
        radius = float(self.dynamic_obstacle["radius"])
        avoid_radius = radius + max(120.0, 0.6 * self.safety_radius)
        hard_radius = radius + 25.0
        height = float(self.dynamic_obstacle["height"] or 0.0)
        if height <= 0.0:
            inside_height = True
        else:
            half_h = 0.5 * height
            z_min = dyn_pos[2] - half_h - 5.0
            z_max = dyn_pos[2] + half_h + 5.0
            inside_height = z_min <= position[2] <= z_max
        projected = closing and 0.0 <= tcpa <= self.tcpa_horizon and cpa_distance <= avoid_radius
        distance_trigger = distance_xy <= hard_radius
        risk = detected and inside_height and (distance_trigger or projected)
        return {
            "risk": bool(risk),
            "distance": distance_xy,
            "tcpa": tcpa,
            "detected": detected,
            "approaching": closing,
            "impact_point": obstacle_future_xy.tolist(),
            "uav_projection": uav_future_xy.tolist(),
            "relative_velocity": rel_vel_xy.tolist(),
            "cpa_distance": cpa_distance,
        }

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + math.pi) % (2.0 * math.pi) - math.pi)

    def _circular_position(self, angle: float) -> np.ndarray:
        if not self.dynamic_motion or self.dynamic_motion.get("type") != "circular":
            if self.dynamic_obstacle is None:
                return np.zeros(3, dtype=float)
            return self.dynamic_obstacle["position"].copy()
        center = np.asarray(self.dynamic_motion["center"], dtype=float)
        radius = float(self.dynamic_motion["radius"])
        return np.array(
            [
                center[0] + radius * math.cos(angle),
                center[1] + radius * math.sin(angle),
                center[2],
            ],
            dtype=float,
        )

    def _circular_velocity(self, angle: float) -> np.ndarray:
        if not self.dynamic_motion or self.dynamic_motion.get("type") != "circular":
            return np.zeros(3, dtype=float)
        radius = float(self.dynamic_motion["radius"])
        omega = float(self.dynamic_motion["omega"])
        vel_xy = np.array(
            [
                -radius * omega * math.sin(angle),
                radius * omega * math.cos(angle),
            ],
            dtype=float,
        )
        vel_z = float(self.dynamic_motion.get("vertical_rate", 0.0))
        return np.array([vel_xy[0], vel_xy[1], vel_z], dtype=float)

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

    def _ctgav2_clear_of_obstacle(
        self, position: np.ndarray, velocity: np.ndarray, threat: Optional[Dict[str, Any]]
    ) -> bool:
        """Return True when obstacle is effectively cleared so CTGAV2 can stop replanning."""
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return True
        dyn_pos = (
            np.asarray(self._dynamic_position, dtype=float)
            if self._dynamic_position is not None
            else self.dynamic_obstacle["position"]
        )
        rel = dyn_pos[:2] - position[:2]
        dist = float(np.linalg.norm(rel))
        obs_radius = float(self.dynamic_obstacle.get("radius", 0.0))
        avoid_radius = obs_radius + max(80.0, self.ctgav2_clear_margin)
        dot_vel = float(np.dot(rel, velocity[:2]))
        # If we are moving away (dot_vel < 0) and far enough, consider clear.
        moving_away = dot_vel < 0.0
        if moving_away and dist >= avoid_radius:
            return True
        if threat:
            cpa_dist = float(threat.get("cpa_distance", 1e9))
            approaching = threat.get("approaching", False)
            risk = threat.get("risk", False)
            if not risk and not approaching and cpa_dist >= avoid_radius:
                return True
        return False

    def _cylinder_obstacles(self, static_boxes: Optional[Sequence[Sequence[float]]]) -> List[Tuple[np.ndarray, float]]:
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

    def _ctga_path_clear(self, path_points: np.ndarray, static_boxes: Optional[Sequence[Sequence[float]]]) -> bool:
        if path_points is None:
            return False
        pts = np.asarray(path_points, dtype=float)
        cylinders = self._cylinder_obstacles(static_boxes)
        if not cylinders:
            return True
        clearance = self.local_clearance_margin
        for pt in pts:
            for center, radius in cylinders:
                dist = float(np.linalg.norm(pt[:2] - center))
                if dist <= radius + clearance:
                    return False
        return True

    def _ctga_follow_radius(self) -> float:
        """Compute CTGA follow radius with dynamic + obstacle-scale buffers."""
        if not self.dynamic_obstacle:
            return self.turn_radius_min + 25.0
        obs_radius = float(self.dynamic_obstacle.get("radius", 0.0))
        buffer_from_radius = obs_radius * max(0.0, self.ctga_radius_buffer_scale)
        base = obs_radius + self.ctga_dynamic_margin + buffer_from_radius + max(0.0, self.ctga_extra_buffer_m)
        return max(base + 100.0, self.turn_radius_min + 25.0)

    def _build_ctga_path(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        static_boxes: Optional[Sequence[Sequence[float]]],
        threat: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return None
        dyn_pos = (
            np.asarray(self._dynamic_position, dtype=float)
            if self._dynamic_position is not None
            else self.dynamic_obstacle["position"]
        )
        obs_vel_xy = (
            np.asarray(self._dynamic_velocity, dtype=float)[:2]
            if self._dynamic_velocity is not None
            else np.asarray(self.dynamic_obstacle["velocity"], dtype=float)[:2]
        )
        center = np.asarray(dyn_pos[:2], dtype=float)
        predicted_center = center.copy()
        if threat:
            impact = threat.get("impact_point")
            if impact is not None:
                pred = np.asarray(impact[:2], dtype=float)
                if pred.shape[0] >= 2:
                    predicted_center = pred[:2]
            else:
                tcpa_hint = threat.get("tcpa")
                if tcpa_hint is not None and math.isfinite(tcpa_hint):
                    tcpa_clip = np.clip(float(tcpa_hint), 0.0, self.tcpa_horizon)
                    predicted_center = center + obs_vel_xy * tcpa_clip
        else:
            rel = center - position[:2]
            rel_vel = obs_vel_xy - np.asarray(velocity[:2], dtype=float)
            rel_norm = float(np.dot(rel_vel, rel_vel))
            if rel_norm > 1e-6:
                tcpa_guess = np.clip(-float(np.dot(rel, rel_vel)) / rel_norm, 0.0, self.tcpa_horizon)
                predicted_center = center + obs_vel_xy * tcpa_guess
        center = predicted_center
        rejoin = self._rejoin_target()
        target_xy = np.asarray(rejoin[:2], dtype=float)
        start_xy = np.asarray(position[:2], dtype=float)
        radius_follow = self._ctga_follow_radius()
        self._current_ctga_radius = radius_follow
        vel_xy = np.asarray(velocity[:2], dtype=float)
        if np.linalg.norm(vel_xy) < 1e-3:
            vel_xy = target_xy - start_xy
        rel_pref = start_xy - center
        rel_vel_pref = vel_xy - obs_vel_xy
        if np.linalg.norm(rel_vel_pref) < 1e-3:
            rel_vel_pref = vel_xy
        cross_pref = rel_vel_pref[0] * rel_pref[1] - rel_vel_pref[1] * rel_pref[0]
        preferred = -1 if cross_pref >= 0 else 1
        # Decide whether obstacle is effectively "ahead"; if not, fall back to APF-style push toward goal.
        goal_vec = target_xy - start_xy
        ahead = np.dot(vel_xy, rel_pref) < 0 and np.dot(goal_vec, rel_pref) < 0
        if not ahead:
            path_apf = self._build_apf_escape_path(start_xy, position[2], rejoin, center, radius_follow, static_boxes)
            if path_apf is not None:
                return path_apf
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
        path_points.append(np.array([start_xy[0], start_xy[1], float(position[2])], dtype=float))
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
        path = np.asarray(path_points, dtype=float)
        if not self._ctga_path_clear(path, static_boxes):
            return None
        return path

    def _build_apf_escape_path(
        self,
        start_xy: np.ndarray,
        start_z: float,
        rejoin: np.ndarray,
        obstacle_center: np.ndarray,
        avoid_radius: float,
        static_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> Optional[np.ndarray]:
        """Simple APF blend to move away from obstacle while pulling toward target."""
        goal_xy = np.asarray(rejoin[:2], dtype=float)
        goal_vec = goal_xy - start_xy
        if np.linalg.norm(goal_vec) < 1e-6:
            return None
        repulse_vec = start_xy - obstacle_center
        dist = float(np.linalg.norm(repulse_vec))
        if dist < 1e-3:
            repulse_vec = np.array([1.0, 0.0], dtype=float)
            dist = 1.0
        repulse_scale = (avoid_radius / max(dist, avoid_radius * 0.5)) ** 2
        repulse = repulse_vec / dist * repulse_scale
        attract = goal_vec / np.linalg.norm(goal_vec)
        blended = attract + repulse
        if np.linalg.norm(blended) < 1e-6:
            blended = attract
        blended /= np.linalg.norm(blended)
        step = max(avoid_radius * 1.2, min(np.linalg.norm(goal_vec), avoid_radius * 2.5))
        waypoint_xy = start_xy + blended * step
        path_points = [
            np.array([waypoint_xy[0], waypoint_xy[1], start_z], dtype=float),
            np.array([goal_xy[0], goal_xy[1], float(rejoin[2])], dtype=float),
            np.asarray(rejoin, dtype=float),
        ]
        path = np.asarray(path_points, dtype=float)
        if not self._ctga_path_clear(path, static_boxes):
            return None
        return path

    def _enter_local_mode(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        static_boxes: Optional[Sequence[Sequence[float]]] = None,
        threat: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.nav_state == "local_avoidance":
            return
        self.nav_state = "local_avoidance"
        self.local_target_index = max(self.rejoin_index, self.current_waypoint_idx + 1)
        if self.local_algo in ("ssadwa", "advanced_dwa", "advanced-dwa", "advanced_dynamic_window", "capf", "apf_cauchy", "qvo", "quat_vo", "3dvo", "vo_quat"):
            self.local_path = None
            self.local_guidance.set_path(None)
            self._ctga_release_radius = None
            self._ctgav2_locked = False
            return
        if self.local_algo in ("ctga_apf",):
            self.local_path = None
            self.local_guidance.set_path(None)
            self._ctga_release_radius = None
            self._ctgav2_locked = False
            return
        if self.local_algo in ("apf_sa", "apfsa"):
            if self.apf_sa_planner is None:
                self.apf_sa_planner = self._build_apf_sa()
            target = self._rejoin_target()
            self.local_path = self.apf_sa_planner.build_path(
                position,
                target,
                static_boxes=static_boxes,
                dynamic_obstacle=self.get_dynamic_state(),
            )
            if self.local_path is None or len(self.local_path) < 2:
                fallback = np.vstack([position, target])
                self.local_path = np.asarray(fallback, dtype=float)
            self.local_guidance.set_path(self.local_path)
            self.local_guidance.set_target_index(0)
            self._ctga_release_radius = None
            return
        if self.local_algo in ("swarm_apf", "swarm-apf", "swarmapf"):
            if self.swarm_apf_planner is None:
                self.swarm_apf_planner = self._build_swarm_apf()
            target = self._rejoin_target()
            dynamic_state = self.get_dynamic_state()
            dynamic_list = [dynamic_state] if dynamic_state is not None else None
            self.local_path = self.swarm_apf_planner.build_path(
                position,
                target,
                static_boxes=static_boxes,
                dynamic_obstacles=dynamic_list,
                neighbors=None,
            )
            if self.local_path is None or len(self.local_path) < 2:
                fallback = np.vstack([position, target])
                self.local_path = np.asarray(fallback, dtype=float)
            self.local_guidance.set_path(self.local_path)
            self.local_guidance.set_target_index(0)
            self._ctga_release_radius = None
            self._ctgav2_locked = False
            return
        target = self._rejoin_target()
        self.local_path = self._build_ctga_path(position, velocity, static_boxes, threat)
        if self.local_path is None or len(self.local_path) < 2:
            fallback = np.vstack([position, self._rejoin_target()])
            self.local_path = np.asarray(fallback, dtype=float)
        self.local_guidance.set_path(self.local_path)
        self.local_guidance.set_target_index(0)
        self._ctga_release_radius = None
        self._ctga_replan_timer = 0.0
        self._ctgav2_locked = False

    def _enter_recovery_mode(self) -> None:
        if self.nav_state == "recovery":
            return
        self.nav_state = "recovery"
        self.recovery_planner.set_target_index(self.local_target_index)
        self.local_path = None
        self.local_guidance.set_path(None)

    def _complete_recovery(self, ctga_finished: bool = False) -> None:
        self.nav_state = "normal"
        self.current_waypoint_idx = max(self.current_waypoint_idx, self.local_target_index)
        self.local_path = None
        self.local_guidance.set_path(None)
        if ctga_finished and self._current_ctga_radius is not None:
            margin = max(0.0, float(self.hybrid_release_margin))
            self._ctga_release_radius = self._current_ctga_radius + margin
        else:
            self._ctga_release_radius = None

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
        threat: Optional[Dict[str, Any]] = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        if self.local_algo in ("ssadwa", "advanced_dwa", "advanced-dwa", "advanced_dynamic_window"):
            return self._plan_local_ssadwa(position, velocity, heading, obstacles, dt, threat)
        if self.local_algo in ("capf", "apf_cauchy"):
            return self._plan_local_capf(position, velocity, heading, obstacles, dt, threat)
        if self.local_algo in ("qvo", "quat_vo", "3dvo", "vo_quat"):
            return self._plan_local_qvo(position, velocity, heading, dt, threat)
        if self.local_algo in ("ctga_apf",):
            return self._plan_local_ctga_apf(position, velocity, heading, obstacles, dt, threat)
        if self.local_path is None or len(self.local_path) < 2:
            fallback = np.vstack([position, self._rejoin_target()])
            self.local_path = np.asarray(fallback, dtype=float)
            self.local_guidance.set_path(self.local_path)
            self.local_guidance.set_target_index(0)
        if self.local_algo in ("ctga", "ctga + l1", "ctgav2"):
            self._ctga_replan_timer += float(dt)
            allow_replan = self.local_algo != "ctgav2" or not self._ctgav2_locked
            approaching = threat.get("approaching") if threat else None
            should_replan = self._ctga_replan_timer >= self.ctga_replan_interval and allow_replan
            if threat and threat.get("risk"):
                tcpa_val = threat.get("tcpa", float("inf"))
                if math.isfinite(tcpa_val) and tcpa_val <= self.tcpa_horizon:
                    should_replan = True
                if threat.get("distance", float("inf")) <= 1.2 * self.exit_distance:
                    should_replan = True
            if not threat or (not threat.get("risk") and not threat.get("detected")):
                if self.local_path is not None and self._ctga_path_clear(self.local_path, obstacles):
                    should_replan = False
                else:
                    should_replan = should_replan and bool(self.local_path is None)
            if self.local_algo == "ctgav2":
                # Replan only while obstacle still ahead/approaching.
                if threat:
                    if not threat.get("risk", False) or approaching is False:
                        self._ctgav2_locked = self._ctgav2_locked or self._ctgav2_clear_of_obstacle(position, velocity, threat)
                        should_replan = False
                else:
                    self._ctgav2_locked = self._ctgav2_locked or self._ctgav2_clear_of_obstacle(position, velocity, None)
                    should_replan = should_replan and not self._ctgav2_locked
            if should_replan:
                updated = self._build_ctga_path(position, velocity, obstacles, threat)
                if updated is not None and len(updated) >= 2:
                    current_idx = getattr(self.local_guidance, "_target_index", 0)
                    self.local_path = updated
                    self.local_guidance.set_path(self.local_path)
                    if self.ctga_keep_target_on_replan:
                        self.local_guidance.set_target_index(min(current_idx, len(self.local_path) - 1))
                    else:
                        self.local_guidance.set_target_index(0)
                self._ctga_replan_timer = 0.0
        cmd = self.local_guidance.plan(position, velocity)
        waypoint = cmd.target
        self.local_guidance.advance_if_reached(position, min(self.waypoint_radius * 0.3, 80.0))
        dist = self._distance_to_target(position, waypoint)
        return cmd.velocity, cmd.heading, cmd.roll, waypoint, dist

    def _plan_local_ssadwa(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        obstacles: Optional[Sequence[Sequence[float]]],
        dt: float,
        threat: Optional[Dict[str, Any]] = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        if self.ssadwa_planner is None:
            self.ssadwa_planner = self._build_ssadwa()
        goal = self._rejoin_target()
        cmd = self.ssadwa_planner.plan(
            position,
            velocity,
            heading,
            goal,
            obstacles or [],
            self.get_dynamic_state(),
            threat,
            dt,
        )
        waypoint = np.asarray(cmd.get("lookahead_target", goal), dtype=float)
        dist = self._distance_to_target(position, waypoint)
        return (
            np.asarray(cmd["velocity"], dtype=float),
            float(cmd["heading"]),
            float(cmd.get("roll", 0.0)),
            waypoint,
            dist,
        )

    def _plan_local_capf(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        obstacles: Optional[Sequence[Sequence[float]]],
        dt: float,
        threat: Optional[Dict[str, Any]] = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        if self.capf_planner is None:
            self.capf_planner = self._build_capf()
        goal = self._rejoin_target()
        cmd = self.capf_planner.plan(
            position,
            velocity,
            heading,
            goal,
            obstacles or [],
            self.get_dynamic_state(),
            threat,
            dt,
        )
        waypoint = np.asarray(cmd.lookahead, dtype=float)
        dist = self._distance_to_target(position, waypoint)
        return cmd.velocity, cmd.heading, cmd.roll, waypoint, dist

    def _plan_local_qvo(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        dt: float,
        threat: Optional[Dict[str, Any]] = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        if self.qvo_planner is None:
            self.qvo_planner = self._build_qvo()
        goal = self._rejoin_target()
        cmd = self.qvo_planner.plan(
            position,
            velocity,
            heading,
            goal,
            self.get_dynamic_state(),
            dt,
        )
        waypoint = np.asarray(cmd.lookahead, dtype=float)
        dist = self._distance_to_target(position, waypoint)
        return cmd.velocity, cmd.heading, cmd.roll, waypoint, dist

    def _plan_local_ctga_apf(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        obstacles: Optional[Sequence[Sequence[float]]],
        dt: float,
        threat: Optional[Dict[str, Any]] = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray, float]:
        if self.ctga_apf_planner is None:
            self.ctga_apf_planner = self._build_ctga_apf()
        goal = self._rejoin_target()
        cmd = self.ctga_apf_planner.plan(
            position,
            velocity,
            heading,
            goal,
            obstacles,
            self.get_dynamic_state(),
            threat,
            None,
            dt,
        )
        waypoint = np.asarray(cmd.lookahead, dtype=float)
        dist = self._distance_to_target(position, waypoint)
        return cmd.velocity, cmd.heading, cmd.roll, waypoint, dist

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
        near_engage = threat.get("distance", float("inf")) <= self.engage_distance
        if threat.get("risk") or (threat.get("detected") and near_engage):
            self._risk_counter += 1
        else:
            self._risk_counter = 0

        if self.nav_state == "local_avoidance":
            if (not threat["risk"]) or (threat.get("distance", float("inf")) >= self.exit_distance):
                self._clear_counter += 1
            else:
                self._clear_counter = 0
        else:
            self._clear_counter = 0

        if self._risk_counter >= self._risk_confirm_steps:
            self._enter_local_mode(pos, vel, obstacles, threat)
        elif self.nav_state == "local_avoidance":
            if self.local_path is not None:
                if self.local_guidance.is_finished():
                    self._complete_recovery(ctga_finished=True)
            elif (
                (self.ctga_exit_when_not_approaching and (not threat["risk"] and not threat.get("approaching", False)))
                or not threat["detected"]
                or (self._clear_counter >= self._risk_clear_steps and threat.get("distance", float("inf")) >= self.exit_distance)
            ):
                self._enter_recovery_mode()
        if self.nav_state == "recovery":
            if self._distance_to_target(pos, self._rejoin_target()) <= self.waypoint_radius:
                self._complete_recovery()

        if self.nav_state == "local_avoidance":
            vel_cmd, heading_cmd, roll_cmd, waypoint, dist = self._plan_local(
                pos, vel, uav_heading, obstacles, dt, threat
            )
        elif self.nav_state == "recovery":
            vel_cmd, heading_cmd, roll_cmd, waypoint, dist = self._plan_recovery(pos, vel)
        else:
            vel_cmd, heading_cmd, roll_cmd, waypoint, dist = self._plan_normal(pos, vel, uav_heading)

        self._last_threat = threat
        algo_label = self.hybrid_profile or self.local_algo
        local_block: Dict[str, Any] = {"active": self.nav_state != "normal", "algorithm": algo_label}
        if self.hybrid_profile is not None:
            local_block["base_algorithm"] = self.local_algo
        return {
            "state": self.nav_state,
            "velocity_command": vel_cmd,
            "heading_command": heading_cmd,
            "roll_command": roll_cmd,
            "next_waypoint": waypoint,
            "waypoint_distance": dist,
            "local_avoidance": local_block,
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
            "local_algorithm": self.local_algo if self.hybrid_profile is None else self.hybrid_profile,
            "rejoin_index": self.rejoin_index,
            "dynamic_enabled": self.dynamic_enabled,
        }

    def get_dynamic_state(self) -> Optional[Dict[str, Any]]:
        if not self.dynamic_enabled or self.dynamic_obstacle is None:
            return None
        pos = (
            np.asarray(self._dynamic_position, dtype=float)
            if self._dynamic_position is not None
            else self.dynamic_obstacle["position"]
        )
        vel = (
            np.asarray(self._dynamic_velocity, dtype=float)
            if self._dynamic_velocity is not None
            else self.dynamic_obstacle["velocity"]
        )
        return {
            "position": pos.tolist(),
            "velocity": vel.tolist(),
            "radius": float(self.dynamic_obstacle["radius"]),
            "height": float(self.dynamic_obstacle["height"]),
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
