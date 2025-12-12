"""
PPF recovery stubs.

All previous Piecewise Potential Field code has been removed. The lightweight
implementations in this file exist solely to preserve the module boundaries so
that a new recovery approach can be added without touching the rest of the
pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class PiecewisePPFSegment:
    """Simple container preserved for compatibility."""

    start: np.ndarray
    end: np.ndarray


class PPFRecoveryPlanner:
    """Minimal placeholder for the old recovery planner."""

    def __init__(self, **_: float) -> None:
        self._last_vector = np.zeros(3, dtype=float)

    def plan_recovery(
        self,
        uav_position: np.ndarray,
        uav_heading: float,
        uav_velocity: np.ndarray,
        global_path: List[np.ndarray],
        max_distance_threshold: float = 100.0,
    ) -> Tuple[np.ndarray, List[np.ndarray], float]:
        """
        Return a zero vector and the input path.

        The result keeps the calling code running while contributing no custom
        behavior.
        """
        self._last_vector = np.zeros(3, dtype=float)
        return self._last_vector.copy(), [p.copy() for p in global_path], 0.0

    def generate_recovery_velocity_command(
        self,
        current_velocity: np.ndarray,
        ppf_vector: np.ndarray,
        max_velocity: float | None = None,
    ) -> np.ndarray:
        """Pass current_velocity straight through."""
        return np.asarray(current_velocity, dtype=float)

    def find_closest_point_on_path(
        self,
        position: np.ndarray,
        path: Sequence[np.ndarray],
    ):
        """
        Return the closest waypoint using brute force distance.

        Keeping a working implementation here simplifies later debugging when
        the new recovery module is reintroduced.
        """
        if not path:
            return 0, np.zeros(3, dtype=float), 0.0
        points = np.asarray(path, dtype=float)
        diffs = points - np.asarray(position, dtype=float)
        dists = np.linalg.norm(diffs, axis=1)
        idx = int(np.argmin(dists))
        return idx, points[idx], float(dists[idx])

    def get_recovery_waypoint(
        self,
        uav_position: np.ndarray,
        segment_idx: int,
        closest_point: np.ndarray,
        global_path: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Return the next waypoint, or the closest point if at the end."""
        if not global_path:
            return np.asarray(uav_position, dtype=float)
        next_idx = min(segment_idx + 1, len(global_path) - 1)
        return np.asarray(global_path[next_idx], dtype=float)
