"""
Ego-KinoDynamic (EKD) helper utilities.

The EKD transform (inspired by Minguez & Montano, IROS 2003) warps a local
Cartesian map into a space where each point is described by the arc-length and
the turning radius required by a non-holonomic vehicle to reach it while
respecting kinematic/dynamic limits. Local planners can operate in this space
to implicitly satisfy minimum-turning-radius and braking constraints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


def _arc_params(dx: float, dy: float) -> Tuple[float, float, float]:
    """
    Return (radius, arc_length, heading_change) for a motion from origin to (dx,dy)
    assuming a circular arc. Inf radius is returned for near-straight motion.
    """
    if abs(dy) < 1e-6:
        return float("inf"), abs(dx), 0.0
    R = (dx * dx + dy * dy) / (2.0 * dy)
    theta = math.atan2(2.0 * dx * dy, dx * dx - dy * dy)
    L = abs(R * theta)
    return R, L, theta


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, limit))


@dataclass
class EgoSample:
    x: float
    y: float
    radius: float
    arc_length: float
    heading_delta: float


class EgoKinematicMapper:
    """
    Helper that builds the EKD representation for a set of obstacle points and
    provides vector warping utilities.
    """

    def __init__(self,
                 r_min: float,
                 speed: float,
                 linear_accel: float,
                 dt: float):
        self.r_min = max(1.0, float(r_min))
        self.speed = max(1.0, float(speed))
        self.linear_accel = max(0.5, float(linear_accel))
        self.dt = max(0.05, float(dt))
        self.max_yaw_step = self.dt * self.speed / self.r_min

    def build_samples(self, points: Iterable[Sequence[float]]) -> List[EgoSample]:
        samples: List[EgoSample] = []
        for pt in points or []:
            dx = float(pt[0])
            dy = float(pt[1])
            R, L, theta = _arc_params(dx, dy)
            if math.isinf(R):
                R = float("inf")
            samples.append(EgoSample(dx, dy, R, L, theta))
        return samples

    def warp_vector(self, heading: float, vector: np.ndarray) -> np.ndarray:
        """
        Clamp the command vector so that the implied yaw increment does not
        exceed what the vehicle can achieve in self.dt.
        """
        vx, vy = float(vector[0]), float(vector[1])
        desired_heading = math.atan2(vy, vx)
        delta = desired_heading - heading
        while delta > math.pi:
            delta -= 2 * math.pi
        while delta < -math.pi:
            delta += 2 * math.pi
        delta = _clamp(delta, self.max_yaw_step)
        new_heading = heading + delta
        length = np.linalg.norm([vx, vy]) + 1e-9
        return np.array([math.cos(new_heading) * length,
                         math.sin(new_heading) * length,
                         vector[2]])

    def braking_distance(self) -> float:
        return (self.speed * self.speed) / (2.0 * self.linear_accel + 1e-6)


def ego_transform_points(points: Iterable[Sequence[float]]) -> List[Tuple[float, float]]:
    """Expose (radius, arc_length) tuples for diagnostic purposes."""
    out = []
    for pt in points or []:
        dx = float(pt[0])
        dy = float(pt[1])
        R, L, _ = _arc_params(dx, dy)
        out.append((R, L))
    return out

