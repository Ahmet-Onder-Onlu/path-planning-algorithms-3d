"""
Back-to-Global module exports.

The package now ships a compact yet functional PPF/L1 recovery stack which is
used by the dynamic obstacle escape pipeline to return to the global path once
the APF based local avoidance manoeuvre is complete.
"""

from .ppf_recovery import PPFRecoveryPlanner, PiecewisePPFSegment
from .l1_controller import L1NavigationController, L1RecoveryPlanner
from .hierarchical_planner import HierarchicalRecoveryPlanner

__all__ = [
    'PPFRecoveryPlanner',
    'PiecewisePPFSegment',
    'L1NavigationController',
    'L1RecoveryPlanner',
    'HierarchicalRecoveryPlanner',
]
