"""
Utility functions for path planning
Distance computations, angle operations, and kinematic calculations
"""
import numpy as np
import math

# Gravitational acceleration (m/s²)
g = 9.81


def euclid(a, b):
    """Euclidean distance between two points"""
    return np.linalg.norm(np.array(a) - np.array(b))


def path_length(path):
    """Compute total path length"""
    if len(path) < 2:
        return 0.0
    s = 0.0
    for i in range(1, len(path)):
        s += euclid(path[i-1], path[i])
    return s


def heading_xy(a, b):
    """Heading angle (radians) between two points in XY plane"""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.atan2(dy, dx)


def pitch_angle(a, b):
    """Pitch angle (radians) between two points"""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    horiz = math.hypot(dx, dy)  # Horizontal distance
    return math.atan2(dz, horiz)


def angle_diff(a, b):
    """
    Minimum difference between two angles (a-b)
    Result in range [-π, π]
    """
    d = a - b
    while d > math.pi: 
        d -= 2 * math.pi
    while d < -math.pi: 
        d += 2 * math.pi
    return d


def required_turning_radius_chord(dist, delta_heading):
    """
    Compute required turning radius for a given chord length and heading change
    
    Args:
        dist: Chord length (m)
        delta_heading: Heading change (radians)
    
    Returns:
        r: Required turning radius (m)
    """
    # Straight motion approximates infinite radius
    if abs(delta_heading) < 1e-6:
        return float('inf')
    
    # Circular arc relation: L = 2*r*sin(delta/2) -> r = L / (2*sin(delta/2))
    denom = 2.0 * math.sin(abs(delta_heading) / 2.0)
    if abs(denom) < 1e-9:
        return float('inf')
    
    r = dist / denom
    return r


def roll_from_turning_radius(speed, r):
    """
    Compute required roll angle for given speed and turning radius
    
    Args:
        speed: UAV speed (m/s)
        r: Turning radius (m)
    
    Returns:
        roll: Roll angle (radians)
    """
    if r == float('inf'):
        return 0.0
    # roll = atan(V² / (g * r))
    return math.atan2(speed * speed, g * r)
