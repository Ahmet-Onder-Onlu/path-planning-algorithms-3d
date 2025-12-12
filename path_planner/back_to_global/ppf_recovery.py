"""
Piecewise Path Following (PPF) recovery helpers.

The historic code base exposed two utility types: ``PiecewisePPFSegment`` and
``PPFRecoveryPlanner``.  To keep the public API intact while still offering a
usable recovery mechanism for the new local avoidance workflow we provide a
lightweight implementation that interpolates between a list of waypoints and
tracks the currently active segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


Vector = np.ndarray


def _as_np(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size < 3:
        pad = np.zeros(3, dtype=float)
        pad[: arr.size] = arr
        return pad
    return arr[:3]


@dataclass
class PiecewisePPFSegment:
    start: Vector
    end: Vector
    duration: float
    speed: float


class PPFRecoveryPlanner:
    """Simple piecewise path follower used during the recovery phase."""

    def __init__(self, *, cruise_speed: float = 45.0) -> None:
        self.cruise_speed = float(cruise_speed)
        self.segments: List[PiecewisePPFSegment] = []
        self._active_index: int = 0

    def set_path(self, points: Sequence[Sequence[float]]) -> None:
        pts = [_as_np(p) for p in points or []]
        if len(pts) < 2:
            self.segments = []
            self._active_index = 0
            return
        segments: List[PiecewisePPFSegment] = []
        for i in range(len(pts) - 1):
            start = pts[i]
            end = pts[i + 1]
            dist = float(np.linalg.norm(end - start))
            if dist < 1e-6:
                continue
            duration = dist / max(self.cruise_speed, 1e-3)
            segments.append(PiecewisePPFSegment(start, end, duration, self.cruise_speed))
        self.segments = segments
        self._active_index = 0

    def reset(self) -> None:
        self._active_index = 0

    def is_finished(self) -> bool:
        return self._active_index >= len(self.segments)

    def current_segment(self) -> Optional[PiecewisePPFSegment]:
        if self.is_finished():
            return None
        return self.segments[self._active_index]

    def advance_if_reached(self, position: Sequence[float], radius: float = 60.0) -> None:
        if self.is_finished():
            return
        seg = self.current_segment()
        if seg is None:
            return
        dist = float(np.linalg.norm(_as_np(position) - seg.end))
        if dist <= radius:
            self._active_index += 1

    def target_point(self) -> Optional[np.ndarray]:
        seg = self.current_segment()
        if seg is None:
            return None
        return seg.end.copy()

    def remaining_points(self) -> List[np.ndarray]:
        if self.is_finished():
            return []
        pts: List[np.ndarray] = []
        seg = self.current_segment()
        if seg is not None:
            pts.append(seg.end.copy())
        for idx in range(self._active_index + 1, len(self.segments)):
            pts.append(self.segments[idx].end.copy())
        return pts
