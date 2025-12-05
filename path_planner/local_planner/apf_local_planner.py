"""
Collision Avoidance Potential Field (CAPF) Local Planner for UAV.

This implementation follows the CAPF algorithm from the paper "A Modified 
Artificial Potential Field for UAV Collision Avoidance". The algorithm uses
attractive and repulsive vector fields to guide the UAV towards the goal
while avoiding obstacles.

Main components:
- Attractive Force (F_att): Pulls UAV towards waypoint/goal
- Repulsive Force (F_rep): Pushes UAV away from obstacles using Cauchy-based
  elliptic potential field
- Rotational Force (F_rot): Adds tangential component to avoid local minima
  in head-on collision scenarios
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Dict
import math
import numpy as np

from path_planner.utils import euclid
from path_planner.no_fly_zones.geometry import obstacle_bounds


class APFLocalPlanner:
    """
    Collision Avoidance Potential Field (CAPF) Local Planner.
    
    Generates velocity commands for UAV to navigate towards waypoint while
    avoiding obstacles using potential field approach with dynamic parameters.
    """
    
    def __init__(
        self,
        k_att: float = 1.0,
        k_rep: float = 2.0,
        influence_radius: float = 20.0,
        min_distance: float = 1.0,
        max_velocity: float = 10.0,
        dt: float = 0.1,
    ):
        """
        Initialize APF Local Planner.
        
        Args:
            k_att: Attractive force constant (higher = stronger pull to goal)
            k_rep: Repulsive force constant (higher = stronger push from obstacles)
            influence_radius: Distance within which obstacles affect the UAV
            min_distance: Minimum safe distance from obstacles
            max_velocity: Maximum velocity magnitude
            dt: Time step for integration
        """
        self.k_att = k_att
        self.k_rep = k_rep
        self.influence_radius = influence_radius
        self.min_distance = min_distance
        self.max_velocity = max_velocity
        self.dt = dt
    
    def set_dynamic_parameters(
        self,
        distance_to_goal: float,
        num_obstacles: int,
        avg_obstacle_distance: float,
    ) -> None:
        """
        Dynamically adjust parameters based on environment.
        
        Args:
            distance_to_goal: Current distance to goal
            num_obstacles: Number of obstacles in influence radius
            avg_obstacle_distance: Average distance to nearby obstacles
        """
        # Increase attractive force as UAV gets closer to goal
        self.k_att = 0.5 + (1.0 / max(distance_to_goal, 1.0))
        
        # Increase repulsive force based on obstacle density
        if num_obstacles > 0:
            self.k_rep = 2.0 + (num_obstacles * 0.5)
        else:
            self.k_rep = 2.0
        
        # Adjust based on proximity to obstacles
        if avg_obstacle_distance < self.influence_radius / 2:
            self.k_rep *= 1.5  # More aggressive avoidance when close
    
    def compute_attractive_force(
        self,
        uav_position: np.ndarray,
        waypoint: np.ndarray,
    ) -> np.ndarray:
        """
        Compute attractive force towards waypoint.
        
        Stage 1: Compute F_att
        F_att = k_att * (r_wp - r)
        
        Args:
            uav_position: Current UAV position [x, y, z]
            waypoint: Target waypoint position [x, y, z]
        
        Returns:
            Attractive force vector
        """
        direction = waypoint - uav_position
        f_att = self.k_att * direction
        return f_att
    
    def compute_repulsive_potential(
        self,
        uav_position: np.ndarray,
        obstacle: Tuple[float, float, float, float, float, float],
        obstacle_velocity: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute repulsive potential using Cauchy-based elliptic potential field.
        
        Stage 2a: Compute U_rep using Cauchy distribution
        U_rep = exp(-d_norm^2) where d_norm is normalized distance
        
        Args:
            uav_position: Current UAV position [x, y, z]
            obstacle: Obstacle as (xmin, ymin, zmin, xmax, ymax, zmax)
            obstacle_velocity: Velocity of obstacle for dynamic prediction
        
        Returns:
            Repulsive potential value
        """
        # Extract obstacle bounds
        try:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(obstacle)
        except ValueError:
            return 0.0
        
        # Find closest point on obstacle to UAV
        closest_point = np.array([
            np.clip(uav_position[0], xmin, xmax),
            np.clip(uav_position[1], ymin, ymax),
            np.clip(uav_position[2], zmin, zmax),
        ])
        
        # Distance from UAV to closest point on obstacle
        distance = np.linalg.norm(uav_position - closest_point)
        
        # Normalize distance by influence radius
        d_norm = distance / self.influence_radius
        
        # Cauchy-based potential (exponential decay)
        # Higher potential when closer to obstacle
        if distance < self.min_distance:
            u_rep = float('inf')  # Infinite repulsion at critical distance
        else:
            u_rep = np.exp(-d_norm**2)
        
        return u_rep
    
    def compute_repulsive_force(
        self,
        uav_position: np.ndarray,
        obstacle: Tuple[float, float, float, float, float, float],
        obstacle_velocity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute repulsive force (negative gradient of repulsive potential).
        
        Stage 2b: Compute F_rep,i = -∇U_rep
        
        Args:
            uav_position: Current UAV position [x, y, z]
            obstacle: Obstacle bounds
            obstacle_velocity: Velocity of obstacle (for future prediction)
        
        Returns:
            Repulsive force vector
        """
        try:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(obstacle)
        except ValueError:
            return np.zeros(3)
        
        # Closest point on obstacle
        closest_point = np.array([
            np.clip(uav_position[0], xmin, xmax),
            np.clip(uav_position[1], ymin, ymax),
            np.clip(uav_position[2], zmin, zmax),
        ])
        
        direction_away = uav_position - closest_point
        distance = np.linalg.norm(direction_away)
        
        # Normalize direction
        if distance > self.min_distance:
            direction_away = direction_away / (distance + 1e-6)
        else:
            direction_away = direction_away / (self.min_distance + 1e-6)
        
        # Gradient magnitude based on normalized distance
        d_norm = distance / self.influence_radius
        
        if distance < self.min_distance:
            magnitude = self.k_rep * 10.0  # Maximum repulsion
        else:
            # Derivative of exponential: -2*d_norm * exp(-d_norm^2) / influence_radius
            magnitude = self.k_rep * 2.0 * d_norm * np.exp(-d_norm**2) / self.influence_radius
        
        f_rep = magnitude * direction_away
        return f_rep
    
    def compute_rotational_force(
        self,
        repulsive_force: np.ndarray,
        uav_position: np.ndarray,
        obstacle: Tuple[float, float, float, float, float, float],
    ) -> np.ndarray:
        """
        Compute rotational force to avoid local minima in head-on collisions.
        
        Stage 2c: Compute F_rot,i using gradient components
        Creates tangential component perpendicular to repulsive force
        
        Args:
            repulsive_force: The computed repulsive force vector
            uav_position: Current UAV position [x, y, z]
            obstacle: Obstacle bounds
        
        Returns:
            Rotational force vector
        """
        # Normalize repulsive force to get direction
        f_rep_mag = np.linalg.norm(repulsive_force)
        
        if f_rep_mag < 1e-6:
            return np.zeros(3)
        
        f_rep_dir = repulsive_force / f_rep_mag
        
        # Create perpendicular direction in XY plane (rotate 90 degrees)
        # This helps UAV navigate around obstacle
        rotation_dir = np.array([-f_rep_dir[1], f_rep_dir[0], 0.0])
        rotation_mag = np.linalg.norm(rotation_dir)
        
        if rotation_mag < 1e-6:
            # If force is purely vertical, use different perpendicular
            rotation_dir = np.array([f_rep_dir[2], 0.0, -f_rep_dir[0]])
        else:
            rotation_dir = rotation_dir / rotation_mag
        
        # Magnitude of rotational force (typically smaller than repulsive)
        try:
            xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(obstacle)
        except ValueError:
            return np.zeros(3)
        closest_point = np.array([
            np.clip(uav_position[0], xmin, xmax),
            np.clip(uav_position[1], ymin, ymax),
            np.clip(uav_position[2], zmin, zmax),
        ])
        distance = np.linalg.norm(uav_position - closest_point)
        
        # Rotational force decreases with distance
        rot_magnitude = 0.3 * f_rep_mag * np.exp(-distance / self.influence_radius)
        
        f_rot = rot_magnitude * rotation_dir
        return f_rot
    
    def compute_total_avoidance_force(
        self,
        uav_position: np.ndarray,
        obstacles: List[Tuple[float, float, float, float, float, float]],
        obstacle_velocities: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Compute total avoidance force from all obstacles.
        
        Stage 2d: Compute F_avoid = Σ(F_rep,i + sign(k) * F_rot,i)
        
        Args:
            uav_position: Current UAV position [x, y, z]
            obstacles: List of obstacle bounds
            obstacle_velocities: List of obstacle velocities (optional)
        
        Returns:
            Total avoidance force
        """
        f_avoid = np.zeros(3)
        
        for i, obs in enumerate(obstacles or []):
            obs_vel = None
            if obstacle_velocities and i < len(obstacle_velocities):
                obs_vel = obstacle_velocities[i]
            
            # Compute repulsive force
            f_rep = self.compute_repulsive_force(uav_position, obs, obs_vel)
            
            # Compute rotational force
            f_rot = self.compute_rotational_force(f_rep, uav_position, obs)
            
            # Combine: sign(k_rep) is always positive for repulsive
            f_avoid += f_rep + f_rot
        
        return f_avoid
    
    def plan(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        waypoint: np.ndarray,
        obstacles: Optional[List[Tuple[float, float, float, float, float, float]]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Generate velocity command using APF approach.
        
        Stage 3 & 4: Compute net force, normalize, and generate velocity command
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_velocity: Current UAV velocity [vx, vy, vz]
            waypoint: Target waypoint [x, y, z]
            obstacles: List of obstacle bounds (xmin, ymin, zmin, xmax, ymax, zmax)
            obstacle_velocities: List of obstacle velocities (optional)
        
        Returns:
            Commanded velocity [vx, vy, vz]
        """
        # Stage 2: Calculate forces
        # Attractive force towards waypoint
        f_att = self.compute_attractive_force(uav_position, waypoint)
        
        # Avoidance forces from all obstacles
        f_avoid = self.compute_total_avoidance_force(
            uav_position, obstacles, obstacle_velocities
        )
        
        # Stage 3: Net force and normalization
        f_net = f_avoid + f_att
        f_net_mag = np.linalg.norm(f_net)
        
        # Normalize net force to unit vector
        if f_net_mag > 1e-6:
            f_net_normalized = f_net / f_net_mag
        else:
            # If net force is very small, maintain current direction
            uav_vel_mag = np.linalg.norm(uav_velocity)
            if uav_vel_mag > 1e-6:
                f_net_normalized = uav_velocity / uav_vel_mag
            else:
                # Default direction towards waypoint
                direction = waypoint - uav_position
                direction_mag = np.linalg.norm(direction)
                if direction_mag > 1e-6:
                    f_net_normalized = direction / direction_mag
                else:
                    f_net_normalized = np.zeros(3)
        
        # Stage 4: Commanded velocity
        # Maintain current speed magnitude in new direction
        uav_vel_mag = np.linalg.norm(uav_velocity)
        if uav_vel_mag > 0.1:  # Only if moving
            commanded_velocity = uav_vel_mag * f_net_normalized
        else:
            # If stationary, use moderate velocity
            commanded_velocity = 2.0 * f_net_normalized
        
        # Limit to maximum velocity
        cmd_vel_mag = np.linalg.norm(commanded_velocity)
        if cmd_vel_mag > self.max_velocity:
            commanded_velocity = self.max_velocity * (commanded_velocity / cmd_vel_mag)
        
        return commanded_velocity
    
    def compute_waypoint_from_direction(
        self,
        current_position: np.ndarray,
        direction: np.ndarray,
        distance: float = 5.0,
    ) -> np.ndarray:
        """
        Create moving waypoint in given direction (useful for fixed-wing UAVs).
        
        For fixed-wing UAVs that need waypoint-based navigation.
        
        Args:
            current_position: Current UAV position [x, y, z]
            direction: Normalized direction vector [dx, dy, dz]
            distance: Distance to create waypoint ahead
        
        Returns:
            Moving waypoint position
        """
        direction_normalized = direction / (np.linalg.norm(direction) + 1e-6)
        moving_waypoint = current_position + distance * direction_normalized
        return moving_waypoint


class DynamicAPFPlanner(APFLocalPlanner):
    """
    Enhanced CAPF planner with dynamic parameter adjustment.
    
    Extends base APF planner with adaptive parameter tuning based on
    real-time environmental analysis.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.obstacle_history = []
        self.history_size = 10
    
    def analyze_environment(
        self,
        uav_position: np.ndarray,
        obstacles: List[Tuple[float, float, float, float, float, float]],
    ) -> Dict[str, float]:
        """
        Analyze environment and return metrics for dynamic adjustment.
        
        Args:
            uav_position: Current UAV position
            obstacles: List of obstacles
        
        Returns:
            Dictionary with metrics: num_obstacles, avg_distance, min_distance
        """
        if not obstacles:
            return {
                'num_obstacles': 0,
                'avg_distance': self.influence_radius,
                'min_distance': self.influence_radius,
            }
        
        distances = []
        for obs in obstacles:
            try:
                xmin, ymin, zmin, xmax, ymax, zmax = obstacle_bounds(obs)
            except ValueError:
                continue
            closest = np.array([
                np.clip(uav_position[0], xmin, xmax),
                np.clip(uav_position[1], ymin, ymax),
                np.clip(uav_position[2], zmin, zmax),
            ])
            dist = np.linalg.norm(uav_position - closest)
            distances.append(dist)
        
        return {
            'num_obstacles': len(obstacles),
            'avg_distance': np.mean(distances) if distances else self.influence_radius,
            'min_distance': min(distances) if distances else self.influence_radius,
        }
    
    def plan_adaptive(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        waypoint: np.ndarray,
        goal: np.ndarray,
        obstacles: Optional[List[Tuple[float, float, float, float, float, float]]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Plan with dynamic parameter adjustment.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_velocity: Current UAV velocity [vx, vy, vz]
            waypoint: Next waypoint [x, y, z]
            goal: Final goal position [x, y, z]
            obstacles: List of obstacles
            obstacle_velocities: List of obstacle velocities
        
        Returns:
            Commanded velocity
        """
        # Analyze environment
        env_metrics = self.analyze_environment(uav_position, obstacles or [])
        
        # Calculate distances
        dist_to_waypoint = np.linalg.norm(waypoint - uav_position)
        
        # Set dynamic parameters based on environment
        self.set_dynamic_parameters(
            distance_to_goal=dist_to_waypoint,
            num_obstacles=env_metrics['num_obstacles'],
            avg_obstacle_distance=env_metrics['avg_distance'],
        )
        
        # Generate plan
        return self.plan(
            uav_position, uav_velocity, waypoint,
            obstacles, obstacle_velocities
        )
