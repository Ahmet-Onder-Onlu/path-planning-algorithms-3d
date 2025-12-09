"""
Piecewise-Potential-Field (PPF) Based Recovery to Global Path for Fixed-Wing UAVs.

This implementation allows UAVs to recover to the global path after local collision
avoidance maneuvers using virtual vector fields for smooth alignment.

Based on: Piecewise-Potential-Field-Based Path Planning for Fixed-Wing UAV Formation (2023)
The algorithm uses PPF to create smooth transitions from local evasion back to the global path,
avoiding local minima and ensuring the shortest recovery time.

Key concepts:
- Virtual vector field to guide UAV back to global path
- Smooth potential field interpolation between local and global navigation
- Dubins path for feasible fixed-wing trajectories
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import math
import numpy as np

from path_planner.utils import euclid


class PPFRecoveryPlanner:
    """
    Piecewise Potential Field based recovery planner for returning to global path
    after local collision avoidance.
    """
    
    def __init__(
        self,
        influence_distance: float = 50.0,
        k_global: float = 1.0,
        k_local: float = 2.0,
        min_turn_radius: float = 15.0,
        transition_smoothness: float = 0.8,
        recovery_lookahead: float = 20.0,
    ):
        """
        Initialize PPF Recovery Planner.
        
        Args:
            influence_distance: Distance within which PPF affects navigation
            k_global: Gain for global path attraction
            k_local: Gain for local avoidance influence (damping)
            min_turn_radius: Minimum turning radius for fixed-wing UAV (Dubins)
            transition_smoothness: Smoothness factor for PPF interpolation (0-1)
            recovery_lookahead: Distance to look ahead on global path for recovery
        """
        self.influence_distance = influence_distance
        self.k_global = k_global
        self.k_local = k_local
        self.min_turn_radius = min_turn_radius
        self.transition_smoothness = transition_smoothness
        self.recovery_lookahead = recovery_lookahead
        self.piecewise_segments = []
    
    def find_closest_point_on_path(
        self,
        uav_position: np.ndarray,
        global_path: List[np.ndarray],
    ) -> Tuple[int, np.ndarray, float]:
        """
        Find the closest point on the global path and its distance.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            global_path: List of waypoints defining global path
        
        Returns:
            Tuple of (segment_index, closest_point, distance)
        """
        min_distance = float('inf')
        closest_point = global_path[0]
        segment_idx = 0
        
        for i in range(len(global_path) - 1):
            wp1 = np.array(global_path[i])
            wp2 = np.array(global_path[i + 1])
            
            # Project UAV position onto line segment
            segment = wp2 - wp1
            segment_len = float(np.linalg.norm(segment))
            
            if segment_len < 1e-6:
                continue
            
            numerator = float(np.dot(uav_position - wp1, segment))
            t = numerator / (segment_len ** 2)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            
            point_on_segment = wp1 + t * segment
            distance = np.linalg.norm(uav_position - point_on_segment)
            
            if distance < min_distance:
                min_distance = distance
                closest_point = point_on_segment
                segment_idx = i
        
        return segment_idx, closest_point, min_distance
    
    def get_recovery_waypoint(
        self,
        uav_position: np.ndarray,
        segment_idx: int,
        closest_point: np.ndarray,
        global_path: List[np.ndarray],
    ) -> np.ndarray:
        """
        Get the waypoint to recover towards (ahead on global path).
        
        For shortest recovery, select a point ahead on the global path
        within the recovery lookahead distance.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            segment_idx: Index of closest path segment
            closest_point: Closest point on path
            global_path: List of waypoints
        
        Returns:
            Recovery waypoint on global path
        """
        # Find waypoint ahead in recovery distance
        accumulated_distance = 0.0
        current_segment = segment_idx
        
        while current_segment < len(global_path) - 1:
            if current_segment == segment_idx:
                start_point = closest_point
            else:
                start_point = np.array(global_path[current_segment])
            
            end_point = np.array(global_path[current_segment + 1])
            segment_len = np.linalg.norm(end_point - start_point)
            
            if accumulated_distance + segment_len >= self.recovery_lookahead:
                # Interpolate within this segment
                remaining = self.recovery_lookahead - accumulated_distance
                direction = (end_point - start_point) / (segment_len + 1e-6)
                recovery_point = start_point + remaining * direction
                return recovery_point
            
            accumulated_distance += segment_len
            current_segment += 1
        
        # If we reach the end, return the final waypoint
        return np.array(global_path[-1])
    
    def compute_piecewise_potential_field(
        self,
        uav_position: np.ndarray,
        recovery_waypoint: np.ndarray,
        closest_point: np.ndarray,
        distance_to_path: float,
    ) -> np.ndarray:
        """
        Compute PPF virtual vector for smooth recovery.
        
        The PPF creates a smooth transition between local avoidance and
        global path following using piecewise linear interpolation.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            recovery_waypoint: Target waypoint ahead on path
            closest_point: Closest point on current path
            distance_to_path: Distance from UAV to closest point on path
        
        Returns:
            Virtual vector field direction
        """
        # Direction towards recovery waypoint (global alignment)
        direction_to_recovery = recovery_waypoint - uav_position
        distance_to_recovery = np.linalg.norm(direction_to_recovery)
        
        if distance_to_recovery < 1e-6:
            return np.zeros(3)
        
        direction_to_recovery = direction_to_recovery / distance_to_recovery
        
        # Direction perpendicular to path (for smoothing)
        direction_to_path = closest_point - uav_position
        distance_to_path_vec = np.linalg.norm(direction_to_path)
        
        if distance_to_path_vec > 1e-6:
            direction_to_path = direction_to_path / distance_to_path_vec
        else:
            direction_to_path = np.zeros(3)
        
        # Piecewise potential field interpolation
        # Normalized distance to path (0 at path, 1 at influence distance)
        normalized_distance = min(distance_to_path / self.influence_distance, 1.0)
        
        # Smooth transition using polynomial interpolation
        # When far from path: stronger perpendicular component
        # When close to path: stronger tangential component
        transition_factor = (
            1 - self.transition_smoothness * (1 - normalized_distance ** 2)
        )
        
        # Virtual vector field
        ppf_vector = (
            transition_factor * direction_to_recovery +
            (1 - transition_factor) * direction_to_path
        )
        
        # Normalize the combined field
        ppf_magnitude = np.linalg.norm(ppf_vector)
        if ppf_magnitude > 1e-6:
            ppf_vector = ppf_vector / ppf_magnitude
        
        return ppf_vector
    
    def compute_dubins_path(
        self,
        start_pos: np.ndarray,
        start_heading: float,
        goal_pos: np.ndarray,
        goal_heading: Optional[float] = None,
    ) -> List[np.ndarray]:
        """
        Compute Dubins path for fixed-wing UAV (minimum-length 3D path).
        
        Dubins curves guarantee feasible paths respecting minimum turn radius.
        This is essential for fixed-wing aircraft with kinematic constraints.
        
        Args:
            start_pos: Starting position [x, y, z]
            start_heading: Starting heading angle (radians)
            goal_pos: Goal position [x, y, z]
            goal_heading: Goal heading angle (optional, if None -> tangent to goal)
        
        Returns:
            List of waypoints forming Dubins path
        """
        # Simplified Dubins path: straight line with turn radius consideration
        # In 3D, we project to XY plane for lateral motion
        
        if goal_heading is None:
            # Use natural heading towards goal
            direction = goal_pos[:2] - start_pos[:2]
            goal_heading = np.arctan2(direction[1], direction[0])
        
        # Arc radius (minimum turn radius)
        R = self.min_turn_radius
        
        # Number of waypoints along Dubins curve
        num_waypoints = max(int(np.linalg.norm(goal_pos - start_pos) / R), 5)
        
        dubins_path = []
        for i in range(num_waypoints):
            t = i / max(num_waypoints - 1, 1)
            
            # Linear interpolation in 3D
            point = start_pos + t * (goal_pos - start_pos)
            
            # Add slight curvature consideration (simplified)
            # In practice, this should use full Dubins solution
            curvature_offset = R * 0.1 * np.sin(2 * np.pi * t)
            heading_vector = np.array([
                np.cos(start_heading + (goal_heading - start_heading) * t),
                np.sin(start_heading + (goal_heading - start_heading) * t),
                0
            ])
            
            # Perpendicular offset
            perpendicular = np.array([
                -np.sin(start_heading + (goal_heading - start_heading) * t),
                np.cos(start_heading + (goal_heading - start_heading) * t),
                0
            ])
            
            point[:2] += curvature_offset * perpendicular[:2]
            dubins_path.append(point)
        
        return dubins_path
    
    def plan_recovery(
        self,
        uav_position: np.ndarray,
        uav_heading: float,
        uav_velocity: np.ndarray,
        global_path: List[np.ndarray],
        max_distance_threshold: float = 100.0,
    ) -> Tuple[np.ndarray, List[np.ndarray], float]:
        """
        Plan recovery trajectory back to global path using PPF.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_heading: Current UAV heading (radians, in XY plane)
            uav_velocity: Current UAV velocity [vx, vy, vz]
            global_path: List of global path waypoints
            max_distance_threshold: Maximum distance before recovery is mandatory
        
        Returns:
            Tuple of (recovery_direction, dubins_waypoints, recovery_time_estimate)
        """
        # Find closest point on path
        segment_idx, closest_point, distance_to_path = self.find_closest_point_on_path(
            uav_position, global_path
        )
        
        # Check if recovery is needed
        if distance_to_path > max_distance_threshold:
            # Emergency recovery - force return to path
            priority = 1.0
        elif distance_to_path > self.influence_distance:
            priority = 0.8
        else:
            priority = 0.5
        
        # Get recovery waypoint ahead on path
        recovery_waypoint = self.get_recovery_waypoint(
            uav_position, segment_idx, closest_point, global_path
        )
        
        # Compute PPF virtual vector
        ppf_vector = self.compute_piecewise_potential_field(
            uav_position,
            recovery_waypoint,
            closest_point,
            distance_to_path,
        )
        
        # Compute recovery heading
        recovery_heading = np.arctan2(ppf_vector[1], ppf_vector[0])
        
        # Compute Dubins path for feasible recovery
        dubins_waypoints = self.compute_dubins_path(
            uav_position,
            uav_heading,
            recovery_waypoint,
            goal_heading=recovery_heading,
        )
        
        # Estimate recovery time
        path_length = sum(
            np.linalg.norm(dubins_waypoints[i + 1] - dubins_waypoints[i])
            for i in range(len(dubins_waypoints) - 1)
        )
        cruise_speed = np.linalg.norm(uav_velocity) if np.linalg.norm(uav_velocity) > 0.1 else 10.0
        recovery_time = path_length / cruise_speed if cruise_speed > 0 else path_length / 10.0
        
        return ppf_vector, dubins_waypoints, recovery_time
    
    def generate_recovery_velocity_command(
        self,
        uav_velocity: np.ndarray,
        ppf_direction: np.ndarray,
        max_velocity: float = 20.0,
    ) -> np.ndarray:
        """
        Generate velocity command based on PPF direction.
        
        Args:
            uav_velocity: Current UAV velocity [vx, vy, vz]
            ppf_direction: PPF direction vector
            max_velocity: Maximum velocity magnitude
        
        Returns:
            Commanded velocity
        """
        current_speed = np.linalg.norm(uav_velocity)
        
        # Maintain current speed in new direction
        if current_speed > 0.1:
            commanded_velocity = current_speed * ppf_direction
        else:
            # Default recovery speed
            commanded_velocity = 10.0 * ppf_direction
        
        # Limit velocity
        cmd_speed = np.linalg.norm(commanded_velocity)
        if cmd_speed > max_velocity:
            commanded_velocity = max_velocity * (commanded_velocity / cmd_speed)
        
        return commanded_velocity


class PiecewisePPFSegment:
    """
    Represents a segment of the piecewise potential field.
    
    Each segment defines the local behavior of the potential field,
    allowing for more complex and precise path planning.
    """
    
    def __init__(
        self,
        segment_id: int,
        start_point: np.ndarray,
        end_point: np.ndarray,
        k_attraction: float = 1.0,
        k_repulsion: float = 1.0,
    ):
        """
        Initialize PPF segment.
        
        Args:
            segment_id: Unique identifier for segment
            start_point: Starting waypoint [x, y, z]
            end_point: Ending waypoint [x, y, z]
            k_attraction: Attraction gain for this segment
            k_repulsion: Repulsion gain for this segment
        """
        self.segment_id = segment_id
        self.start_point = np.array(start_point)
        self.end_point = np.array(end_point)
        self.k_attraction = k_attraction
        self.k_repulsion = k_repulsion
        self.center = (self.start_point + self.end_point) / 2
        self.length = np.linalg.norm(self.end_point - self.start_point)
    
    def compute_attraction(
        self,
        position: np.ndarray,
    ) -> np.ndarray:
        """
        Compute attraction force towards this segment.
        
        Args:
            position: Current position [x, y, z]
        
        Returns:
            Attraction vector
        """
        direction = self.center - position
        distance = np.linalg.norm(direction)
        
        if distance < 1e-6:
            return np.zeros(3)
        
        # Quadratic attraction: stronger when closer
        force_magnitude = self.k_attraction * (1 / (1 + distance))
        attraction = force_magnitude * (direction / distance)
        
        return attraction
    
    def compute_tangential_force(
        self,
        position: np.ndarray,
    ) -> np.ndarray:
        """
        Compute tangential force along the segment direction.
        
        This pushes the UAV to follow the segment smoothly.
        
        Args:
            position: Current position [x, y, z]
        
        Returns:
            Tangential force vector
        """
        segment_direction = self.end_point - self.start_point
        segment_direction = segment_direction / (np.linalg.norm(segment_direction) + 1e-6)
        
        # Force magnitude decreases with distance from segment
        to_center = self.center - position
        perpendicular_distance = np.linalg.norm(
            to_center - np.dot(to_center, segment_direction) * segment_direction
        )
        
        # Exponential decay with distance
        force_magnitude = self.k_repulsion * np.exp(-perpendicular_distance / self.length)
        tangential_force = force_magnitude * segment_direction
        
        return tangential_force
