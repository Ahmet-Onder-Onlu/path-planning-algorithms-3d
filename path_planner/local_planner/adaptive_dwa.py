"""
Adaptive DWA placeholder.

The original DWA implementation has been removed. This stub keeps the function
signature alive so callers can keep their architecture unchanged while new
logic is authored.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Sequence, Tuple


Point3D = Tuple[float, float, float]


def plan_adaptive_dwa_path(
    start_position: Point3D,
    goal_position: Point3D,
    bounds: Sequence[Sequence[float]],
    obstacles: Iterable[Any],
    params: dict | None = None,
) -> List[Point3D]:
    """
    Return a trivial path consisting of the current position and goal.

    The shape matches the former API while intentionally avoiding any motion
    planning so the new implementation can be added incrementally.
    """
    return [tuple(start_position), tuple(goal_position)]
