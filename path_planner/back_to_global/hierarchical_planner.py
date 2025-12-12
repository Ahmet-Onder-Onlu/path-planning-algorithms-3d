"""
Hierarchical recovery orchestrator.

The helper glues together the local avoidance planner (APF/DWA) with the L1
based recovery planner.  It can be reused by unit tests as well as the offline
simulation driver to keep the state transitions in a single location.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

from path_planner.local_planner.apf_local_planner import APFLocalPlanner, ObstacleState
from path_planner.local_planner.adaptive_dwa import AdaptiveDWAPlanner
from path_planner.back_to_global.l1_controller import L1RecoveryPlanner, L1Command


class HierarchicalRecoveryPlanner:
    """Manages transitions between global, local avoidance and recovery modes."""

    def __init__(
        self,
        *,
        local_planner: Optional[APFLocalPlanner] = None,
        dwa_planner: Optional[AdaptiveDWAPlanner] = None,
        recovery_planner: Optional[L1RecoveryPlanner] = None,
    ) -> None:
        self.local_planner = local_planner
        self.dwa_planner = dwa_planner
        self.recovery_planner = recovery_planner
        self.state = "normal"

    def set_state(self, state: str) -> None:
        self.state = state

    def plan_local(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
        heading: float,
        obstacles: Iterable[ObstacleState],
        *,
        dt: float = 1.0,
    ):
        if self.local_planner is not None:
            return self.local_planner.plan(position, velocity, heading, obstacles, dt=dt)
        if self.dwa_planner is not None:
            cmd = self.dwa_planner.plan(position, velocity, dt=dt)
            return cmd
        raise RuntimeError("No local planner configured.")

    def plan_recovery(self, position: Sequence[float], velocity: Sequence[float]) -> L1Command:
        if self.recovery_planner is None:
            raise RuntimeError("Recovery planner not configured.")
        return self.recovery_planner.plan(position, velocity)

    def to_normal(self) -> None:
        self.state = "normal"

    def to_local(self) -> None:
        self.state = "local_avoidance"

    def to_recovery(self) -> None:
        self.state = "recovery"

    def current_target(self):
        if self.state == "local_avoidance" and self.local_planner:
            return getattr(self.local_planner, "_target", None)
        if self.state == "recovery" and self.recovery_planner:
            return self.recovery_planner.current_target()
        return None
