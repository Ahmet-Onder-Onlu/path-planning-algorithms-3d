"""
L1 Adaptive Lateral Navigation Controller for Fixed-Wing UAV Recovery.

Implements the L1 controller concept from ArduPilot, providing smooth waypoint
tracking with cross-track error correction. The L1 distance (lookahead distance)
automatically adjusts control authority based on error magnitude.

Based on:
- ArduPilot L1 Navigation Controller
- Beard, R. W., et al. "Coordinated target assignment and intercept for
  unmanned air vehicles" (IEEE TAC, 2006)

The L1 controller provides natural damping for fixed-wing aircraft constraints
(maximum bank angle, turn radius) while ensuring smooth path following.
"""

from __future__ import annotations

from typing import Optional, Tuple
import math
import numpy as np


class L1NavigationController:
    """
    L1 Adaptive Lateral Navigation Controller.
    
    Provides smooth waypoint tracking for fixed-wing UAVs with automatic
    cross-track error correction using L1 lookahead distance.
    """
    
    def __init__(
        self,
        l1_distance: float = 50.0,
        l1_period: float = 17.0,
        l1_damping: float = 0.75,
        max_bank_angle: float = 45.0,
        max_roll_rate: float = 60.0,
        cruise_speed: float = 15.0,
        dt: float = 0.1,
    ):
        """
        Initialize L1 Navigation Controller.
        
        Args:
            l1_distance: L1 lookahead distance (dynamic in real implementation)
            l1_period: Period of oscillation in seconds (default ArduPilot: 17s)
            l1_damping: Damping factor (0.6-1.0, default ArduPilot: 0.75)
            max_bank_angle: Maximum bank angle in degrees (typically 45-65°)
            max_roll_rate: Maximum roll rate in degrees/second
            cruise_speed: Cruise speed in m/s
            dt: Time step
        """
        self.l1_distance = l1_distance
        self.l1_period = l1_period
        self.l1_damping = l1_damping
        self.max_bank_angle = np.radians(max_bank_angle)
        self.max_roll_rate = np.radians(max_roll_rate)
        self.cruise_speed = cruise_speed
        self.dt = dt
        
        # Derived parameters
        self.l1_gain = 2.0 * self.l1_damping * cruise_speed / self.l1_period
        
        # State tracking
        self.integral_error = 0.0
        self.previous_cross_track_error = 0.0
    
    def compute_cross_track_error(
        self,
        uav_position: np.ndarray,
        previous_waypoint: np.ndarray,
        next_waypoint: np.ndarray,
    ) -> float:
        """
        Compute cross-track error (perpendicular distance from track line).
        
        Args:
            uav_position: Current UAV position [x, y, z]
            previous_waypoint: Previous waypoint [x, y, z]
            next_waypoint: Next waypoint [x, y, z]
        
        Returns:
            Cross-track error (positive/negative based on side)
        """
        # Vector from previous to next waypoint
        track_vector = next_waypoint[:2] - previous_waypoint[:2]
        track_length = np.linalg.norm(track_vector)
        
        if track_length < 1e-6:
            return 0.0
        
        # Normalize track vector
        track_direction = track_vector / track_length
        
        # Vector from previous waypoint to current UAV position
        position_vector = uav_position[:2] - previous_waypoint[:2]
        
        # Cross-track error (signed)
        # Positive: UAV is to the left of track
        # Negative: UAV is to the right of track
        cross_track_error = np.cross(track_direction, position_vector)
        
        return cross_track_error
    
    def compute_along_track_error(
        self,
        uav_position: np.ndarray,
        previous_waypoint: np.ndarray,
        next_waypoint: np.ndarray,
    ) -> float:
        """
        Compute along-track error (along the track direction).
        
        Args:
            uav_position: Current UAV position [x, y, z]
            previous_waypoint: Previous waypoint [x, y, z]
            next_waypoint: Next waypoint [x, y, z]
        
        Returns:
            Along-track error (distance along track from previous waypoint)
        """
        track_vector = next_waypoint[:2] - previous_waypoint[:2]
        track_length = np.linalg.norm(track_vector)
        
        if track_length < 1e-6:
            return 0.0
        
        track_direction = track_vector / track_length
        position_vector = uav_position[:2] - previous_waypoint[:2]
        
        # Along-track distance
        along_track_error = np.dot(position_vector, track_direction)
        
        return along_track_error
    
    def compute_desired_heading(
        self,
        uav_position: np.ndarray,
        uav_heading: float,
        previous_waypoint: np.ndarray,
        next_waypoint: np.ndarray,
        uav_velocity: np.ndarray,
    ) -> float:
        """
        Compute desired heading using L1 control law.
        
        The L1 control law is: chi_d = chi_track + 2 * sin(eta) / L1
        where eta is the bearing error and L1 is the lookahead distance.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_heading: Current heading (radians)
            previous_waypoint: Previous waypoint [x, y, z]
            next_waypoint: Next waypoint [x, y, z]
            uav_velocity: Current velocity [vx, vy, vz]
        
        Returns:
            Desired heading (radians)
        """
        # Track vector (desired direction)
        track_vector = next_waypoint[:2] - previous_waypoint[:2]
        track_heading = np.arctan2(track_vector[1], track_vector[0])
        
        # Cross-track error
        cte = self.compute_cross_track_error(
            uav_position, previous_waypoint, next_waypoint
        )
        
        # L1 control law: lateral tracking command
        # psi_d = psi_track + 2 * arcsin(cte / L1)
        cte_normalized = np.clip(cte / self.l1_distance, -1.0, 1.0)
        tracking_command = 2.0 * np.arcsin(cte_normalized)
        
        desired_heading = track_heading + tracking_command
        
        # Normalize to [-pi, pi]
        desired_heading = self._normalize_angle(desired_heading)
        
        return desired_heading
    
    def compute_desired_roll(
        self,
        desired_heading: float,
        current_heading: float,
        current_roll: float,
    ) -> float:
        """
        Compute desired roll angle to achieve desired heading.
        
        Using simplified kinematic model:
        d(heading)/dt = g/v_cruise * tan(roll)
        
        Args:
            desired_heading: Desired heading (radians)
            current_heading: Current heading (radians)
            current_roll: Current roll angle (radians)
        
        Returns:
            Desired roll angle (radians)
        """
        # Heading error
        heading_error = self._normalize_angle(desired_heading - current_heading)
        
        # Roll command (proportional-integral-derivative)
        # Simplified: just proportional with L1 gain
        desired_roll = self.l1_gain * heading_error
        
        # Limit roll angle
        desired_roll = np.clip(desired_roll, -self.max_bank_angle, self.max_bank_angle)
        
        # First-order roll rate limiter
        roll_rate = (desired_roll - current_roll) / (self.dt + 1e-6)
        roll_rate = np.clip(roll_rate, -self.max_roll_rate, self.max_roll_rate)
        
        # Update roll with rate limiting
        next_roll = current_roll + roll_rate * self.dt
        
        return next_roll
    
    def compute_desired_altitude(
        self,
        current_altitude: float,
        next_waypoint: np.ndarray,
        altitude_gain: float = 0.5,
    ) -> float:
        """
        Compute desired altitude for waypoint transition.
        
        Smooth vertical climb to waypoint altitude.
        
        Args:
            current_altitude: Current altitude (z)
            next_waypoint: Target waypoint [x, y, z]
            altitude_gain: Altitude gain factor
        
        Returns:
            Desired altitude
        """
        target_altitude = next_waypoint[2] if len(next_waypoint) > 2 else current_altitude
        altitude_error = target_altitude - current_altitude
        
        # Smooth altitude transition
        desired_altitude = current_altitude + altitude_gain * np.clip(
            altitude_error, -5.0, 5.0
        )
        
        return desired_altitude
    
    def compute_velocity_command(
        self,
        uav_position: np.ndarray,
        next_waypoint: np.ndarray,
        distance_to_waypoint: Optional[float] = None,
        transition_mode: bool = False,
    ) -> np.ndarray:
        """
        Compute velocity command for waypoint tracking.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            next_waypoint: Next waypoint [x, y, z]
            distance_to_waypoint: Optional pre-computed distance
            transition_mode: If True, use reduced speed during transition
        
        Returns:
            Commanded velocity [vx, vy, vz]
        """
        if distance_to_waypoint is None:
            direction = next_waypoint - uav_position
            distance_to_waypoint = np.linalg.norm(direction)
        else:
            direction = next_waypoint - uav_position
            if np.linalg.norm(direction) > 1e-6:
                direction = direction / np.linalg.norm(direction)
        
        # Slow down near waypoint for accurate transition
        if distance_to_waypoint < self.l1_distance:
            # Slow to minimum speed based on distance
            speed_factor = max(0.5, distance_to_waypoint / self.l1_distance)
            velocity_magnitude = self.cruise_speed * speed_factor
        else:
            velocity_magnitude = self.cruise_speed
        
        if transition_mode:
            velocity_magnitude *= 0.8  # Reduce speed during waypoint transition
        
        commanded_velocity = velocity_magnitude * (direction / (np.linalg.norm(direction) + 1e-6))
        
        return commanded_velocity
    
    def plan_navigation(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        previous_waypoint: np.ndarray,
        next_waypoint: np.ndarray,
        waypoint_radius: float = 30.0,
    ) -> Tuple[np.ndarray, float, float, bool]:
        """
        Compute full navigation commands using L1 controller.
        
        Args:
            uav_position: Current position [x, y, z]
            uav_velocity: Current velocity [vx, vy, vz]
            uav_heading: Current heading (radians)
            current_roll: Current roll angle (radians)
            previous_waypoint: Previous waypoint [x, y, z]
            next_waypoint: Next waypoint [x, y, z]
            waypoint_radius: Radius to consider waypoint reached
        
        Returns:
            Tuple of:
            - commanded_velocity [vx, vy, vz]
            - desired_heading (radians)
            - desired_roll (radians)
            - waypoint_reached (bool)
        """
        # Check if waypoint reached
        distance_to_next = np.linalg.norm(next_waypoint - uav_position)
        waypoint_reached = distance_to_next < waypoint_radius
        
        # Compute L1 desired heading
        desired_heading = self.compute_desired_heading(
            uav_position,
            uav_heading,
            previous_waypoint,
            next_waypoint,
            uav_velocity,
        )
        
        # Compute desired roll
        desired_roll = self.compute_desired_roll(
            desired_heading,
            uav_heading,
            current_roll,
        )
        
        # Compute velocity command
        commanded_velocity = self.compute_velocity_command(
            uav_position,
            next_waypoint,
            distance_to_waypoint=distance_to_next,
            transition_mode=waypoint_reached,
        )
        
        return commanded_velocity, desired_heading, desired_roll, waypoint_reached
    
    def _normalize_angle(self, angle: float) -> float:
        """
        Normalize angle to [-pi, pi] range.
        
        Args:
            angle: Angle in radians
        
        Returns:
            Normalized angle
        """
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def update_l1_distance(
        self,
        cross_track_error: float,
        along_track_distance: float,
        track_length: float,
    ) -> None:
        """
        Dynamically update L1 distance based on tracking performance.
        
        This adaptive mechanism allows faster convergence when far from track
        and finer control when close to track.
        
        Args:
            cross_track_error: Current cross-track error
            along_track_distance: Distance along track
            track_length: Total track segment length
        """
        # Increase L1 if error is large (aggressive correction)
        error_ratio = abs(cross_track_error) / (1.0 + self.l1_distance)
        
        if error_ratio > 0.5:
            # Large error: increase lookahead
            self.l1_distance *= 1.1
        elif error_ratio < 0.1:
            # Small error: decrease lookahead for finer control
            self.l1_distance *= 0.95
        
        # Bounds on L1 distance
        self.l1_distance = np.clip(self.l1_distance, 10.0, 200.0)
        
        # Recompute gain
        self.l1_gain = 2.0 * self.l1_damping * self.cruise_speed / self.l1_period


class L1RecoveryPlanner:
    """
    Specialized L1 controller for recovery to global path after local evasion.
    """
    
    def __init__(
        self,
        l1_controller: Optional[L1NavigationController] = None,
        recovery_speed_factor: float = 0.9,
    ):
        """
        Initialize L1 Recovery Planner.
        
        Args:
            l1_controller: Base L1 controller (creates new if None)
            recovery_speed_factor: Speed reduction during recovery (0-1)
        """
        self.l1_controller = l1_controller or L1NavigationController()
        self.recovery_speed_factor = recovery_speed_factor
    
    def plan_recovery_to_global_path(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        recovery_waypoint: np.ndarray,
        global_path_previous: np.ndarray,
        global_path_next: np.ndarray,
        max_heading_rate: float = 15.0,  # degrees/second
    ) -> Tuple[np.ndarray, float, float]:
        """
        Plan recovery trajectory using L1 controller.
        
        Args:
            uav_position: Current UAV position [x, y, z]
            uav_velocity: Current UAV velocity [vx, vy, vz]
            uav_heading: Current heading (radians)
            current_roll: Current roll (radians)
            recovery_waypoint: Point to recover towards (on global path)
            global_path_previous: Previous global path point for reference
            global_path_next: Next global path point for reference
            max_heading_rate: Maximum heading change rate (deg/s)
        
        Returns:
            Tuple of (commanded_velocity, desired_heading, desired_roll)
        """
        # Use L1 controller with recovery waypoint as target
        cmd_vel, des_hdg, des_roll, _ = self.l1_controller.plan_navigation(
            uav_position,
            uav_velocity,
            uav_heading,
            current_roll,
            global_path_previous,
            recovery_waypoint,
            waypoint_radius=self.l1_controller.l1_distance * 0.5,
        )
        
        # Reduce speed during recovery for stability
        cmd_vel *= self.recovery_speed_factor
        
        return cmd_vel, des_hdg, des_roll
