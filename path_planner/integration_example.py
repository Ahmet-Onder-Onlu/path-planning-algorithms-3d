"""
Integration example: Complete UAV navigation pipeline with local and global planning.

This example demonstrates the full pipeline:
1. Global path planning (theta-star, D* Lite, etc.)
2. Local collision avoidance (Dynamic APF)
3. Recovery to global path (PPF or L1 Controller)

For fixed-wing UAVs in dynamic obstacle environments.
"""

from typing import List, Optional, Dict, Any, Tuple
import copy
import numpy as np
import json
import argparse
from pathlib import Path

# Ensure package imports work when run as a script
if __package__ is None or __package__ == "":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from path_planner.local_planner import APFLocalPlanner, DynamicAPFPlanner
from path_planner.local_planner.adaptive_dwa import plan_adaptive_dwa_path
from path_planner.back_to_global import (
    HierarchicalRecoveryPlanner,
    L1NavigationController,
    PPFRecoveryPlanner,
)
from path_planner.no_fly_zones.geometry import obstacle_center
from path_planner.utils import (
    collision_risk,
    velocity_from_speed_heading,
    bbox_from_cylinder,
)


class IntegratedUAVNavigationPipeline:
    """
    Complete navigation pipeline combining global planning with local avoidance
    and recovery mechanisms for fixed-wing UAVs.
    """
    
    def __init__(
        self,
        global_path: List[np.ndarray],
        config_file: Optional[str] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize integrated navigation pipeline.
        
        Args:
            global_path: Pre-planned global path (list of waypoints)
            config_file: Optional JSON configuration file path
        """
        self.global_path = global_path
        self.current_waypoint_idx = 0
        
        # Load configuration
        base_cfg = self._load_config(config_file)
        if config_overrides:
            base_cfg = self._merge_configs(base_cfg, config_overrides)
        self.config = base_cfg
        
        # Initialize planners
        self._initialize_planners()

        # State tracking
        self.navigation_state = 'normal'  # 'normal', 'local_avoidance', 'recovery'
        self.local_avoidance_active = False
        self.last_global_position = None

        # Dynamic obstacle state
        self.dynamic_cfg = self.config.get('dynamic', {})
        self.dynamic_enabled = bool(self.dynamic_cfg.get('enabled', False))
        self._dyn_initialized = False
        self._dyn_pos = None  # np.ndarray([x,y,z])
        self._dyn_vel = None  # np.ndarray([vx,vy,vz])
        self._dyn_obstacle: Optional[Tuple[float, float, float, float, float, float]] = None
        if self.dynamic_enabled:
            self._init_dynamic_state()
    
    def _load_config(self, config_file: Optional[str]) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        if config_file is None:
            # Default configuration
            return {
                'recovery_method': 'auto',
                'ppf_parameters': {
                    'influence_distance': 50.0,
                    'k_global': 1.0,
                    'k_local': 2.0,
                    'min_turn_radius': 15.0,
                },
                'l1_parameters': {
                    'l1_distance': 50.0,
                    'l1_period': 17.0,
                    'l1_damping': 0.75,
                    'max_bank_angle': 45.0,
                    'cruise_speed': 15.0,
                },
            }
        
        try:
            with open(config_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not load config file {config_file}: {e}")
            return {}

    @staticmethod
    def _merge_configs(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Deep-merge overrides into base configuration without mutating the original."""
        def _merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
            for key, value in src.items():
                if isinstance(value, dict) and isinstance(dst.get(key), dict):
                    dst[key] = _merge(copy.deepcopy(dst[key]), value)
                else:
                    dst[key] = copy.deepcopy(value)
            return dst

        if not base:
            base = {}
        return _merge(copy.deepcopy(base), overrides or {})
    
    def _initialize_planners(self) -> None:
        """Initialize all planners."""
        # Local collision avoidance
        self.apf_planner = DynamicAPFPlanner(
            k_att=1.0,
            k_rep=2.0,
            influence_radius=self.config.get('ppf_parameters', {}).get(
                'influence_distance', 50.0
            ),
        )
        
        # Recovery to global path
        ppf_cfg = dict(self.config.get('ppf_parameters', {}) or {})
        l1_cfg = dict(self.config.get('l1_parameters', {}) or {})
        # Drop non-ctor keys if present
        for d in (ppf_cfg, l1_cfg):
            d.pop('enabled', None)
            d.pop('description', None)
        
        self.recovery_planner = HierarchicalRecoveryPlanner(
            method=self.config.get('recovery_method', 'auto'),
            ppf_params=ppf_cfg,
            l1_params=l1_cfg,
        )

        # Local avoidance algorithm selection
        la = self.config.get('local_avoidance', {})
        self.local_algo = str(la.get('algorithm', 'apf')).lower()
        # Tune APF from config if provided
        apf_cfg = la.get('apf', {}) if isinstance(la, dict) else {}
        if apf_cfg:
            self.apf_planner.k_att = float(apf_cfg.get('k_att', self.apf_planner.k_att))
            self.apf_planner.k_rep = float(apf_cfg.get('k_rep', self.apf_planner.k_rep))
            self.apf_planner.influence_radius = float(apf_cfg.get('influence_radius', self.apf_planner.influence_radius))
        dwa_cfg = {}
        if isinstance(la, dict):
            dwa_cfg = la.get('dwa', {}) or {}
        if not dwa_cfg:
            dwa_cfg = self.config.get('dwa', {}) or {}
        self.dwa_params = dwa_cfg

    def _init_dynamic_state(self) -> None:
        cfg = self.dynamic_cfg
        pos = cfg.get('obstacle', {}).get('position_enu', [2000.0, 1400.0, 0.0])
        speed = float(cfg.get('obstacle', {}).get('speed_mps', 35.0))
        heading = float(cfg.get('obstacle', {}).get('heading_deg', -45.0))
        climb = float(cfg.get('obstacle', {}).get('climb_rate_mps', 0.0))
        radius = float(cfg.get('obstacle', {}).get('radius_m', 250.0))
        height = float(cfg.get('obstacle', {}).get('height_m', 3000.0))
        self._dyn_pos = np.array(pos, dtype=float)
        self._dyn_vel = velocity_from_speed_heading(speed, heading, climb)
        self._dyn_obstacle = bbox_from_cylinder(self._dyn_pos[:2], radius, self._dyn_pos[2], self._dyn_pos[2] + height)
        self._dyn_initialized = True

    def _update_dynamic_state(self, dt: float) -> None:
        if not self.dynamic_enabled:
            return
        if not self._dyn_initialized:
            self._init_dynamic_state()
        # Integrate obstacle motion
        self._dyn_pos = self._dyn_pos + self._dyn_vel * float(max(dt, 0.0))
        # Rebuild its AABB
        radius = float(self.dynamic_cfg.get('obstacle', {}).get('radius_m', 250.0))
        height = float(self.dynamic_cfg.get('obstacle', {}).get('height_m', 3000.0))
        self._dyn_obstacle = bbox_from_cylinder(self._dyn_pos[:2], radius, self._dyn_pos[2], self._dyn_pos[2] + height)
    
    def plan_step(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        obstacles: Optional[List[tuple]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
        dt: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Execute one planning step of the navigation pipeline.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_velocity: Current UAV velocity [vx, vy, vz]
            uav_heading: Current heading (radians)
            current_roll: Current roll angle (radians)
            obstacles: List of obstacle bounds (xmin, ymin, zmin, xmax, ymax, zmax)
            obstacle_velocities: List of obstacle velocities (for prediction)
        
        Returns:
            Dictionary with planning results:
            - 'state': Current navigation state
            - 'velocity_command': Commanded velocity
            - 'heading_command': Desired heading
            - 'waypoint_current': Current target waypoint
            - 'waypoint_distance': Distance to current waypoint
            - 'local_avoidance': Details of local avoidance (if active)
            - 'recovery': Details of recovery (if active)
        """
        result = {
            'state': self.navigation_state,
            'timestamp': np.datetime64('now'),
        }

        # Update dynamic obstacle and fuse with static ones
        if self.dynamic_enabled:
            self._update_dynamic_state(dt)
            dyn_list = [self._dyn_obstacle] if self._dyn_obstacle is not None else []
            dyn_vels = [self._dyn_vel.copy()] if self._dyn_obstacle is not None else []
            if obstacles:
                obstacles = list(obstacles) + dyn_list
            else:
                obstacles = dyn_list
            if obstacle_velocities:
                obstacle_velocities = list(obstacle_velocities) + dyn_vels
            else:
                obstacle_velocities = dyn_vels if dyn_list else None

        # Get current target waypoint
        current_waypoint = self.global_path[self.current_waypoint_idx]
        waypoint_distance = np.linalg.norm(current_waypoint - uav_position)
        
        # Check if waypoint reached
        if waypoint_distance < 10.0 and self.current_waypoint_idx < len(self.global_path) - 1:
            self.current_waypoint_idx += 1
            current_waypoint = self.global_path[self.current_waypoint_idx]
            waypoint_distance = np.linalg.norm(current_waypoint - uav_position)
        
        result['waypoint_current'] = current_waypoint
        result['waypoint_distance'] = waypoint_distance
        
        # PHASE 1: Check for obstacles and activate local avoidance if needed
        needs_avoidance = False
        if obstacles:
            # If dynamic obstacle present, use CPA-based risk
            collision_info = None
            if self.dynamic_enabled and self._dyn_obstacle is not None:
                det_range = float(self.dynamic_cfg.get('detection_range_m', 1000.0))
                safety_r = float(self.dynamic_cfg.get('safety_radius_m', 200.0))
                tcpa_hor = float(self.dynamic_cfg.get('tcpa_horizon_s', 60.0))
                collision_info = collision_risk(
                    uav_position, uav_velocity, self._dyn_pos, self._dyn_vel,
                    safety_radius_m=safety_r, tcpa_horizon_s=tcpa_hor, detection_range_m=det_range,
                )
                needs_avoidance = bool(collision_info.get('risk', False))
            else:
                # Fallback: proximity only
                min_obstacle_distance = float('inf')
                for obs in obstacles:
                    try:
                        obs_center = obstacle_center(obs)
                    except ValueError:
                        continue
                    dist = np.linalg.norm(uav_position - obs_center)
                    min_obstacle_distance = min(min_obstacle_distance, dist)
                if min_obstacle_distance < 30.0:
                    needs_avoidance = True
            if collision_info is not None:
                result['collision'] = collision_info
        
        # PHASE 2: Local collision avoidance (if needed)
        if needs_avoidance:
            self.navigation_state = 'local_avoidance'
            self.local_avoidance_active = True
            
            # Note: Avoid going TOO far from global path during evasion
            lookahead_point = min(
                self.current_waypoint_idx + 1,
                len(self.global_path) - 1
            )
            evasion_waypoint = self.global_path[lookahead_point]

            if self.local_algo.startswith('dwa'):
                dwa_cfg = self.dwa_params or {}
                dwa_params = {
                    'current_speed': np.linalg.norm(uav_velocity),
                    'dwa_max_yaw_rate_deg': dwa_cfg.get('max_yaw_rate_deg', 18.0),
                    'dwa_max_pitch_rate_deg': dwa_cfg.get('max_pitch_rate_deg', 6.0),
                    'dwa_base_dt': dwa_cfg.get('base_dt', 0.2),
                    'dwa_min_dt': dwa_cfg.get('min_dt', 0.05),
                    'dwa_max_dt': dwa_cfg.get('max_dt', 0.35),
                    'dwa_prediction_horizon': dwa_cfg.get('prediction_horizon', 4.0),
                    'dwa_speed_samples': dwa_cfg.get('speed_samples', 3),
                    'dwa_yaw_samples': dwa_cfg.get('yaw_samples', 5),
                    'dwa_pitch_samples': dwa_cfg.get('pitch_samples', 3),
                    'dwa_density_radius': dwa_cfg.get('density_radius', 800.0),
                    'dwa_heading_weight': dwa_cfg.get('heading_weight', 0.5),
                    'dwa_clearance_weight': dwa_cfg.get('clearance_weight', 0.35),
                    'dwa_velocity_weight': dwa_cfg.get('velocity_weight', 0.15),
                    'dwa_clearance_norm': dwa_cfg.get('clearance_norm_m', dwa_cfg.get('clearance_norm', 1500.0)),
                    'local_subtargets': [
                        evasion_waypoint.tolist(),
                        self.global_path[-1].tolist(),
                    ],
                }
                best_path = plan_adaptive_dwa_path(
                    tuple(uav_position.tolist()),
                    tuple(evasion_waypoint.tolist()),
                    bounds=[[ -1e9, 1e9 ], [ -1e9, 1e9 ], [ -1e9, 1e9 ]],
                    obstacles=obstacles,
                    params=dwa_params,
                )
                if best_path and len(best_path) >= 2:
                    step_vec = np.array(best_path[1], dtype=float) - uav_position
                    # Convert to velocity command over dt
                    if np.linalg.norm(step_vec) > 1e-6:
                        avoidance_velocity = step_vec / float(max(dt, 1e-6))
                    else:
                        avoidance_velocity = uav_velocity
                else:
                    avoidance_velocity = uav_velocity
            else:
                avoidance_velocity = self.apf_planner.plan_adaptive(
                    uav_position,
                    uav_velocity,
                    evasion_waypoint,
                    evasion_waypoint,  # Goal
                    obstacles,
                    obstacle_velocities,
                )

            result['velocity_command'] = avoidance_velocity
            result['heading_command'] = np.arctan2(
                avoidance_velocity[1], avoidance_velocity[0]
            )
            result['local_avoidance'] = {
                'active': True,
                'velocity': avoidance_velocity,
                'evasion_target': evasion_waypoint,
                'algorithm': self.local_algo,
            }
            
        # PHASE 3: Recovery to global path (if just exited avoidance or far from path)
        elif self.local_avoidance_active or self._distance_to_global_path(uav_position) > 20.0:
            self.navigation_state = 'recovery'
            
            # Plan recovery
            recovery_plan = self.recovery_planner.plan_recovery(
                uav_position,
                uav_velocity,
                uav_heading,
                current_roll,
                self.global_path,
            )
            
            result['velocity_command'] = recovery_plan['velocity_command']
            result['heading_command'] = recovery_plan['heading_command']
            result['recovery'] = recovery_plan
            
            # Check if recovery is complete
            if recovery_plan['status'] == 'complete':
                self.local_avoidance_active = False
                self.navigation_state = 'normal'
        
        # PHASE 4: Normal path following (no obstacles, on path)
        else:
            self.navigation_state = 'normal'
            self.local_avoidance_active = False
            
            # Use L1 controller for smooth waypoint tracking
            l1_controller = self.recovery_planner.l1_controller
            
            prev_waypoint = self.global_path[
                max(0, self.current_waypoint_idx - 1)
            ]
            
            cmd_vel, des_hdg, des_roll, wp_reached = l1_controller.plan_navigation(
                uav_position,
                uav_velocity,
                uav_heading,
                current_roll,
                prev_waypoint,
                current_waypoint,
            )
            
            result['velocity_command'] = cmd_vel
            result['heading_command'] = des_hdg
            result['roll_command'] = des_roll
        
        self.last_global_position = uav_position.copy()
        return result
    
    def _distance_to_global_path(self, position: np.ndarray) -> float:
        """Compute distance to global path."""
        segment_idx, closest_point, distance = (
            self.recovery_planner.ppf_planner.find_closest_point_on_path(
                position, self.global_path
            )
        )
        return distance
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        return {
            'navigation_state': self.navigation_state,
            'current_waypoint_index': self.current_waypoint_idx,
            'total_waypoints': len(self.global_path),
            'local_avoidance_active': self.local_avoidance_active,
            'recovery_stats': self.recovery_planner.get_recovery_statistics(),
        }


# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrated UAV pipeline dry-run")
    parser.add_argument("--path-json", type=str, default=None,
                        help="Path to ENU path JSON exported by plan_static (defaults to sample path).")
    parser.add_argument("--config", type=str, default="examples/recovery_config.json",
                        help="Recovery configuration JSON (defaults to examples/recovery_config.json).")
    parser.add_argument("--hazard-json", type=str, default=None,
                        help="Optional hazard/obstacle JSON (e.g., sim/output/hazards_cache.json).")
    parser.add_argument("--steps", type=int, default=5, help="Number of simulation steps to run.")
    parser.add_argument("--dt", type=float, default=1.0, help="Integration timestep for the dry-run [s].")
    args = parser.parse_args()

    def _load_path(path_json: Optional[str]) -> List[np.ndarray]:
        if not path_json:
            return [
                np.array([0.0, 0.0, 50.0]),
                np.array([50.0, 0.0, 50.0]),
                np.array([100.0, 50.0, 50.0]),
                np.array([150.0, 100.0, 50.0]),
            ]
        data = json.loads(Path(path_json).read_text(encoding="utf-8"))
        pts = data.get("points_enu") or data.get("path") or data.get("points") or []
        if not pts:
            raise ValueError(f"No points found in {path_json}")
        return [np.array(p[:3], dtype=float) for p in pts]

    def _load_hazards(haz_json: Optional[str]):
        if not haz_json:
            return []
        path = Path(haz_json)
        if not path.is_file():
            raise FileNotFoundError(haz_json)
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return [data]
        return list(data)

    global_path = _load_path(args.path_json)
    hazards = _load_hazards(args.hazard_json)

    pipeline = IntegratedUAVNavigationPipeline(
        global_path=global_path,
        config_file=args.config,
    )

    # Initialize vehicle state on the first waypoint
    uav_pos = np.array(global_path[0], dtype=float)
    uav_vel = np.array([15.0, 0.0, 0.0], dtype=float)
    uav_hdg = 0.0
    roll = 0.0

    print("Navigation Pipeline Status (initial):")
    print(json.dumps(pipeline.get_pipeline_status(), indent=2, default=float))

    for step in range(max(1, args.steps)):
        result = pipeline.plan_step(
            uav_pos.copy(),
            uav_vel.copy(),
            uav_hdg,
            roll,
            obstacles=hazards,
            dt=float(args.dt),
        )
        vel_cmd = np.array(result.get("velocity_command", uav_vel), dtype=float)
        uav_pos = uav_pos + vel_cmd * float(args.dt)
        uav_vel = vel_cmd
        uav_hdg = float(result.get("heading_command", uav_hdg))
        roll_val = result.get("roll_command", roll)
        roll = float(roll if roll_val is None else roll_val)
        info_extra = ""
        if 'collision' in result:
            c = result['collision']
            info_extra = f" tcpa={c.get('tcpa',0):.1f}s dcpa={c.get('dcpa',0):.1f}m risk={c.get('risk',False)}"
        print(f"[step {step+1}] state={result.get('state')} speed={np.linalg.norm(vel_cmd):.2f} m/s "
              f"heading={np.degrees(uav_hdg):.1f} deg local_active={result.get('local_avoidance', {}).get('active', False)}")
        if result.get("recovery"):
            print(f"  -> recovery via {result['recovery'].get('method', 'unknown')} status={result['recovery'].get('status')}")
        if info_extra:
            print("  ->" + info_extra)
    print("Final pipeline status:")
    print(json.dumps(pipeline.get_pipeline_status(), indent=2, default=float))
