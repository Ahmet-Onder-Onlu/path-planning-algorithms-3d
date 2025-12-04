"""
Integration example: Complete UAV navigation pipeline with local and global planning.

This example demonstrates the full pipeline:
1. Global path planning (theta-star, D* Lite, etc.)
2. Local collision avoidance (Dynamic APF)
3. Recovery to global path (PPF or L1 Controller)

For fixed-wing UAVs in dynamic obstacle environments.
"""

from typing import List, Optional, Dict, Any
import numpy as np
import json

from path_planner.local_planner import APFLocalPlanner, DynamicAPFPlanner
from path_planner.back_to_global import (
    HierarchicalRecoveryPlanner,
    L1NavigationController,
    PPFRecoveryPlanner,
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
        self.config = self._load_config(config_file)
        
        # Initialize planners
        self._initialize_planners()
        
        # State tracking
        self.navigation_state = 'normal'  # 'normal', 'local_avoidance', 'recovery'
        self.local_avoidance_active = False
        self.last_global_position = None
    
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
        ppf_cfg = self.config.get('ppf_parameters', {})
        l1_cfg = self.config.get('l1_parameters', {})
        
        self.recovery_planner = HierarchicalRecoveryPlanner(
            method=self.config.get('recovery_method', 'auto'),
            ppf_params=ppf_cfg,
            l1_params=l1_cfg,
        )
    
    def plan_step(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        obstacles: Optional[List[tuple]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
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
            # Check distance to nearest obstacle
            min_obstacle_distance = float('inf')
            for obs in obstacles:
                # Simplified: use center of obstacle
                obs_center = np.array([
                    (obs[0] + obs[3]) / 2,
                    (obs[1] + obs[4]) / 2,
                    (obs[2] + obs[5]) / 2,
                ])
                dist = np.linalg.norm(uav_position - obs_center)
                min_obstacle_distance = min(min_obstacle_distance, dist)
            
            # Activate avoidance if too close
            if min_obstacle_distance < 30.0:
                needs_avoidance = True
        
        # PHASE 2: Local collision avoidance (if needed)
        if needs_avoidance:
            self.navigation_state = 'local_avoidance'
            self.local_avoidance_active = True
            
            # Use APF for local avoidance
            # Note: Avoid going TOO far from global path during evasion
            lookahead_point = min(
                self.current_waypoint_idx + 1,
                len(self.global_path) - 1
            )
            evasion_waypoint = self.global_path[lookahead_point]
            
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
            result['roll_command'] = des_roll if hasattr(self, 'l1_controller') else None
        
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
    # Create global path
    global_path = [
        np.array([0.0, 0.0, 50.0]),
        np.array([50.0, 0.0, 50.0]),
        np.array([100.0, 50.0, 50.0]),
        np.array([150.0, 100.0, 50.0]),
    ]
    
    # Create pipeline
    pipeline = IntegratedUAVNavigationPipeline(
        global_path=global_path,
        config_file=None,
    )
    
    # Simulate a few steps
    uav_pos = np.array([25.0, 5.0, 50.0])
    uav_vel = np.array([10.0, 0.0, 0.0])
    uav_hdg = 0.0  # radians
    roll = 0.0
    
    # Define some obstacles
    obstacles = [
        (40.0, -5.0, 45.0, 60.0, 5.0, 55.0),  # Obstacle near path
    ]
    
    print("Navigation Pipeline Status:")
    print(pipeline.get_pipeline_status())
    print("\nPlanning step with obstacles...")
    
    result = pipeline.plan_step(
        uav_pos, uav_vel, uav_hdg, roll,
        obstacles=obstacles,
    )
    
    print(f"State: {result['state']}")
    print(f"Commanded velocity: {result['velocity_command']}")
    if 'local_avoidance' in result:
        print(f"Local avoidance active!")
    if 'recovery' in result:
        print(f"Recovery plan: {result['recovery']['method']}")
