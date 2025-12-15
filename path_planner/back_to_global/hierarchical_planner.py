"""
Hierarchical recovery orchestrator placeholder.

Legacy releases bundled several local avoidance algorithms (APF, DWA, etc.)
under a single interface.  Those implementations have been removed in favour of
the CTGA + L1 workflow, but the module remains so that external imports do not
break.  It simply forwards recovery planning to an ``L1RecoveryPlanner``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from path_planner.back_to_global.l1_controller import L1RecoveryPlanner, L1Command


@dataclass
class HierarchicalRecoveryPlanner:
    """Slim wrapper that preserves the historical API surface."""

    recovery_planner: Optional[L1RecoveryPlanner] = None
    state: str = "normal"

    def set_state(self, state: str) -> None:
        self.state = state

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
        if self.recovery_planner:
            return self.recovery_planner.current_target()
        return None
