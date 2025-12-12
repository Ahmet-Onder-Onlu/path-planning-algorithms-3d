"""
Lightweight integration pipeline.

All local-avoidance and back-to-global controllers have been stripped so the
remaining code focuses on replaying a pre-computed global path. The pipeline
keeps the original public API (plan_step, get_pipeline_status, etc.) so the new
modules can be dropped in later without touching the rest of the tooling.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


ConfigDict = Dict[str, Any]


class IntegratedUAVNavigationPipeline:
    """Minimal global-path follower."""

    def __init__(
        self,
        global_path: List[np.ndarray],
        config_file: Optional[str] = None,
        config_overrides: Optional[ConfigDict] = None,
    ) -> None:
        if not global_path:
            raise ValueError("global_path must contain at least one waypoint.")
        self.global_path = [np.asarray(p, dtype=float) for p in global_path]
        self.current_waypoint_idx = 0
        cfg = self._load_config(config_file)
        if config_overrides:
            cfg = self._merge_configs(cfg, config_overrides)
        self.config = cfg
        self.pipeline_cfg = cfg.get("pipeline", {})
        self.cruise_speed = float(self.pipeline_cfg.get("cruise_speed", 50.0))
        self.waypoint_radius = float(self.pipeline_cfg.get("waypoint_radius", 60.0))
        local_cfg = cfg.get("local_avoidance", {}) or {}
        self.local_algo = str(local_cfg.get("algorithm", "apf")).lower()
        self.dynamic_cfg = cfg.get("dynamic", {}) or {}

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
        del obstacles, dt, current_roll  # unused in the stripped pipeline
        waypoint = self._current_waypoint()
        diff = waypoint - np.asarray(uav_position, dtype=float)
        dist = float(np.linalg.norm(diff))
        if dist < self.waypoint_radius and self.current_waypoint_idx < len(self.global_path) - 1:
            self.current_waypoint_idx += 1
            waypoint = self._current_waypoint()
            diff = waypoint - np.asarray(uav_position, dtype=float)
            dist = float(np.linalg.norm(diff))

        direction = diff
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            vel_cmd = np.asarray(uav_velocity, dtype=float)
        else:
            vel_cmd = direction / norm * self.cruise_speed
        heading = math.atan2(vel_cmd[1], vel_cmd[0]) if np.linalg.norm(vel_cmd[:2]) > 1e-6 else uav_heading

        return {
            "state": "normal",
            "velocity_command": vel_cmd,
            "heading_command": heading,
            "roll_command": 0.0,
            "next_waypoint": waypoint,
            "waypoint_distance": dist,
            "local_avoidance": {"active": False, "algorithm": self.local_algo},
        }

    # --------------------------------------------------------------- utilities
    def get_pipeline_status(self) -> Dict[str, Any]:
        return {
            "navigation_state": "normal",
            "current_waypoint_index": self.current_waypoint_idx,
            "total_waypoints": len(self.global_path),
            "local_algorithm": self.local_algo,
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
    parser = argparse.ArgumentParser(description="Minimal integrated pipeline dry-run.")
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
