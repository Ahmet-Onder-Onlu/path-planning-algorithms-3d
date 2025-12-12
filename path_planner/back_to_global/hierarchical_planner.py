"""
Hierarchical recovery scaffolding.

All former recovery algorithms (PPF/L1) have been removed so a brand new
solution can be implemented. The coordinator logic is kept intentionally
simple: it records requests and mirrors inputs back to the caller while still
exposing the same public API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

import numpy as np

from .ppf_recovery import PPFRecoveryPlanner
from .l1_controller import L1NavigationController, L1RecoveryPlanner


@dataclass
class HierarchicalRecoveryPlanner:
    """Placeholder orchestrator that keeps method signatures stable."""

    method: Literal["PPF", "L1", "auto"] = "auto"
    ppf_params: Dict[str, Any] | None = None
    l1_params: Dict[str, Any] | None = None
    auto_threshold_distance: float = 50.0
    recovery_attempts: int = 0
    successful_recoveries: int = 0
    recovery_in_progress: bool = False
    _ppf: PPFRecoveryPlanner = field(default_factory=PPFRecoveryPlanner, init=False)
    _l1: L1NavigationController = field(default_factory=L1NavigationController, init=False)

    def __post_init__(self) -> None:
        if self.ppf_params:
            self._ppf = PPFRecoveryPlanner(**self.ppf_params)
        self.l1_controller = L1NavigationController(**(self.l1_params or {}))
        self.l1_recovery = L1RecoveryPlanner(self.l1_controller)
        self.ppf_planner = self._ppf

    def plan_recovery(
        self,
        uav_position: np.ndarray,
        uav_velocity: np.ndarray,
        uav_heading: float,
        current_roll: float,
        global_path: List[np.ndarray],
    ) -> Dict[str, Any]:
        """Return a pass-through command while logging the attempt."""
        self.recovery_attempts += 1
        velocity_command = np.asarray(uav_velocity, dtype=float)
        heading_command = float(uav_heading)
        result = {
            "status": "skipped",
            "method": self.method,
            "velocity_command": velocity_command,
            "heading_command": heading_command,
        }
        return result

    def get_recovery_statistics(self) -> Dict[str, Any]:
        """Basic counters preserved for downstream consumers."""
        success_rate = (
            self.successful_recoveries / max(self.recovery_attempts, 1)
        ) * 100.0
        return {
            "recovery_attempts": self.recovery_attempts,
            "successful_recoveries": self.successful_recoveries,
            "success_rate": success_rate,
            "recovery_in_progress": self.recovery_in_progress,
        }
