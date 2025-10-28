"""
Utility functions for path planning.

Provides distance calculations, heading/pitch helpers, angle wrapping, and
simple kinematic relations that are reused across the project.
"""

import math
import numpy as np

# Gravitational acceleration (m/s^2)
g = 9.81


def euclid(a, b):
    """Return the Euclidean distance between two 3D points."""
    return np.linalg.norm(np.array(a) - np.array(b))


def path_length(path):
    """Return the polyline length (sum of segment lengths)."""
    if len(path) < 2:
        return 0.0
    s = 0.0
    for i in range(1, len(path)):
        s += euclid(path[i - 1], path[i])
    return s


def heading_xy(a, b):
    """Heading angle (radians) from point ``a`` to ``b`` projected to XY."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.atan2(dy, dx)


def pitch_angle(a, b):
    """Pitch angle (radians) from ``a`` to ``b`` (positive = climb)."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    horiz = math.hypot(dx, dy)
    return math.atan2(dz, horiz)


def angle_diff(a, b):
    """Return the wrapped difference ``a-b`` in radians within [-pi, pi]."""
    d = a - b
    while d > math.pi:
        d -= 2 * math.pi
    while d < -math.pi:
        d += 2 * math.pi
    return d


def required_turning_radius_chord(dist, delta_heading):
    """Required turn radius for chord length and heading change.

    - ``dist``: chord length in meters
    - ``delta_heading``: heading change in radians
    Returns the circular arc radius that connects chord endpoints.
    """
    if abs(delta_heading) < 1e-6:
        return float("inf")
    denom = 2.0 * math.sin(abs(delta_heading) / 2.0)
    if abs(denom) < 1e-9:
        return float("inf")
    return dist / denom


def roll_from_turning_radius(speed, r):
    """Return the bank/roll angle (radians) needed for speed and radius.

    Uses the coordinated-turn relation: tan(phi) = V^2 / (g * r).
    """
    if r == float("inf"):
        return 0.0
    return math.atan2(speed * speed, g * r)

