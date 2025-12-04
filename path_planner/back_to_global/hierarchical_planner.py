"""
Hierarchical Recovery Planner for Fixed-Wing UAVs.

Manages the return to global path after local collision avoidance using
either PPF (Piecewise Potential Field) or L1 controller, selectable via configuration.

This module orchestrates:
1. Detection of path deviation after local avoidance
2. Selection between recovery methods (PPF or L1)
3. Generation of smooth recovery trajectory
4. Transition back to global path following
"""

from __future__ import annotations

from typing import List, Optional, Literal, Dict, Any
import numpy as np

from .ppf_recovery import PPFRecoveryPlanner
from .l1_controller import L1NavigationController, L1RecoveryPlanner


class HierarchicalRecoveryPlanner:
    """
    Hierarchical recovery planner managing local-to-global path transitions.
    
    Selects and orchestrates recovery algorithm based on configuration and
    environmental conditions.
    """
    
    def __init__(
        self,
        method: Literal["PPF", "L1", "auto"] = "L1",
        ppf_params: Optional[Dict[str, Any]] = None,
        l1_params: Optional[Dict[str, Any]] = None,
        auto_threshold_distance: float = 50.0,
    ):
        """
        Initialize Hierarchical Recovery Planner.
        
        Args:
            method: Recovery method - "PPF", "L1", or "auto" (selects based on conditions)
            ppf_params: Parameters for PPF planner (dict)
            l1_params: Parameters for L1 controller (dict)
            auto_threshold_distance: Distance threshold for auto-selection
        """
        self.method = method
        self.auto_threshold_distance = auto_threshold_distance
        self.recovery_in_progress = False
        self.recovery_start_position = None
        
        # Initialize both planners
        ppf_params = ppf_params or {}
        l1_params = l1_params or {}
        
        self.ppf_planner = PPFRecoveryPlanner(**ppf_params)
        self.l1_controller = L1NavigationController(**l1_params)
        self.l1_recovery = L1RecoveryPlanner(self.l1_controller)
        
        # Recovery statistics
        self.recovery_attempts = 0
        self.successful_recoveries = 0
        self.average_recovery_time = 0.0
    
    def select_recovery_method(
        self,
        distance_to_path: float,
        uav_velocity_magnitude: float,
        path_curvature: float,
    ) -> Literal["PPF", "L1"]:
        """
        Auto-select recovery method based on conditions.
        
        Args:
            distance_to_path: Distance from UAV to nearest path point
            uav_velocity_magnitude: Current velocity magnitude
            path_curvature: Curvature of the path (higher = more curved)
        
        Returns:
            Selected method: "PPF" or "L1"
        """
        if self.method != "auto":
            return self.method if self.method in ["PPF", "L1"] else "L1"
        
        # Decision logic:
        # - L1 is better for straight segments with high speeds (low curvature)
        # - PPF is better for curved paths and recovery from large deviations
        
        # If far from path, use PPF (more aggressive)
        if distance_to_path > self.auto_threshold_distance * 0.8:
            return "PPF"
        
        # If path is highly curved, use PPF (smoother transitions)
        if path_curvature > 0.05:  # High curvature
            return "PPF"
        
        # If high speed and low curvature, use L1 (more efficient)
        if uav_velocity_magnitude > 15.0 and path_curvature < 0.02:
            return "L1"
        
        # Default: use L1
        return "L1"
    
    def compute_path_curvature(
        self,
        waypoints: List[np.ndarray],
    ) -> float:
        """
        Compute average curvature of a path segment.
        
        Args:
            waypoints: List of waypoints [x, y, z]
        
        Returns:
            Average curvature (inverse of turn radius)
        """
        if len(waypoints) < 3:
            return 0.0
        
        curvatures = []
        for i in range(1, len(waypoints) - 1):
            p1 = np.array(waypoints[i - 1])
            p2 = np.array(waypoints[i])
            p3 = np.array(waypoints[i + 1])
            
            # Compute curvature using cross product method
            v1 = p2 - p1
            v2 = p3 - p2
            
            len1 = np.linalg.norm(v1)
            len2 = np.linalg.norm(v2)
            
            if len1 < 1e-6 or len2 < 1e-6:
                continue
            
            v1_norm = v1 / len1
            v2_norm = v2 / len2
            
            # Change in direction
            cross = np.linalg.norm(np.cross(v1_norm, v2_norm))
            curvatures.append(cross / (len1 + len2))
        
        return np.mean(curvatures) if curvatures else 0.0
    
    def plan_recovery(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        global_path: List[np.ndarray],
        distance_to_path: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Plan recovery trajectory back to global path.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_velocity: Current UAV velocity [vx, vy, vz]
            uav_heading: Current heading (radians)
            current_roll: Current roll angle (radians)
            global_path: List of global path waypoints
            distance_to_path: Optional pre-computed distance to path
        
        Returns:
            Dictionary containing:
            - 'method': Selected recovery method
            - 'velocity_command': Commanded velocity
            - 'heading_command': Desired heading
            - 'roll_command': Desired roll (if L1)
            - 'waypoints': Recovery waypoints (if PPF)
            - 'recovery_time': Estimated recovery time (if PPF)
            - 'status': Recovery status ('in_progress', 'complete', 'idle')
        """
        # Compute distance if not provided
        if distance_to_path is None:
            segment_idx, closest_point, distance_to_path = (
                self.ppf_planner.find_closest_point_on_path(
                    uav_position, global_path
                )
            )
        else:
            segment_idx, closest_point = self._find_closest_on_path(
                uav_position, global_path
            )
        
        # Compute path curvature
        path_curvature = self.compute_path_curvature(global_path)
        
        # Select recovery method
        selected_method = self.select_recovery_method(
            distance_to_path,
            np.linalg.norm(uav_velocity),
            path_curvature,
        )
        
        # Generate recovery plan
        if selected_method == "PPF":
            recovery_result = self._plan_ppf_recovery(
                uav_position,
                uav_velocity,
                uav_heading,
                current_roll,
                global_path,
                distance_to_path,
            )
        else:  # L1
            recovery_result = self._plan_l1_recovery(
                uav_position,
                uav_velocity,
                uav_heading,
                current_roll,
                global_path,
                distance_to_path,
            )
        
        recovery_result['method'] = selected_method
        recovery_result['distance_to_path'] = distance_to_path
        
        # Update recovery state
        if not self.recovery_in_progress:
            self.recovery_in_progress = True
            self.recovery_start_position = uav_position.copy()
            self.recovery_attempts += 1
        
        # Check if recovery is complete
        if distance_to_path < 5.0 and np.linalg.norm(uav_velocity) > 0.1:
            self.recovery_in_progress = False
            self.successful_recoveries += 1
            recovery_result['status'] = 'complete'
        else:
            recovery_result['status'] = 'in_progress'
        
        return recovery_result
    
    def _plan_ppf_recovery(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        global_path: List[np.ndarray],
        distance_to_path: float,
    ) -> Dict[str, Any]:
        """
        Plan recovery using PPF method.
        
        Returns:
            Recovery plan dictionary
        """
        ppf_vector, dubins_waypoints, recovery_time = self.ppf_planner.plan_recovery(
            uav_position,
            uav_heading,
            uav_velocity,
            global_path,
            max_distance_threshold=100.0,
        )
        
        # Generate velocity command
        velocity_command = self.ppf_planner.generate_recovery_velocity_command(
            uav_velocity,
            ppf_vector,
            max_velocity=np.linalg.norm(uav_velocity) + 2.0,
        )
        
        return {
            'velocity_command': velocity_command,
            'heading_command': np.arctan2(ppf_vector[1], ppf_vector[0]),
            'waypoints': dubins_waypoints,
            'recovery_time': recovery_time,
        }
    
    def _plan_l1_recovery(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        global_path: List[np.ndarray],
        distance_to_path: float,
    ) -> Dict[str, Any]:
        """
        Plan recovery using L1 controller method.
        
        Returns:
            Recovery plan dictionary
        """
        # Find recovery waypoint ahead on path
        segment_idx, closest_point, _ = self.ppf_planner.find_closest_point_on_path(
            uav_position, global_path
        )
        
        recovery_waypoint = self.ppf_planner.get_recovery_waypoint(
            uav_position, segment_idx, closest_point, global_path
        )
        
        # Get previous waypoint for L1 reference
        prev_waypoint = global_path[max(0, segment_idx - 1)]
        next_waypoint = recovery_waypoint
        
        # Use L1 recovery planner
        velocity_command, desired_heading, desired_roll = (
            self.l1_recovery.plan_recovery_to_global_path(
                uav_position,
                uav_velocity,
                uav_heading,
                current_roll,
                next_waypoint,
                prev_waypoint,
                next_waypoint,
            )
        )
        
        return {
            'velocity_command': velocity_command,
            'heading_command': desired_heading,
            'roll_command': desired_roll,
            'recovery_waypoint': next_waypoint,
        }
    
    def _find_closest_on_path(
        self,
        uav_position: np.ndarray,
        global_path: List[np.ndarray],
    ) -> tuple:
        """Find closest point on path (simplified)."""
        segment_idx, closest_point, _ = (
            self.ppf_planner.find_closest_point_on_path(
                uav_position, global_path
            )
        )
        return segment_idx, closest_point
    
    def get_recovery_statistics(self) -> Dict[str, Any]:
        """
        Get recovery performance statistics.
        
        Returns:
            Dictionary with statistics
        """
        success_rate = (
            self.successful_recoveries / max(self.recovery_attempts, 1)
        ) * 100
        
        return {
            'recovery_attempts': self.recovery_attempts,
            'successful_recoveries': self.successful_recoveries,
            'success_rate': success_rate,
            'average_recovery_time': self.average_recovery_time,
            'recovery_in_progress': self.recovery_in_progress,
        }
    
    def reset_statistics(self) -> None:
        """Reset recovery statistics."""
        self.recovery_attempts = 0
        self.successful_recoveries = 0
        self.average_recovery_time = 0.0
        self.recovery_in_progress = False
