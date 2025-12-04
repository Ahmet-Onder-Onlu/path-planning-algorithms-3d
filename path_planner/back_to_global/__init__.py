"""
Back-to-Global Module

Contains algorithms for returning to global path after local collision avoidance:
- PPF (Piecewise Potential Field): Smooth virtual vector field based recovery
- L1 Controller: ArduPilot-style adaptive lateral navigation
- Hierarchical Planner: Auto-selects best recovery method

Both methods are optimized for fixed-wing UAVs with kinematic constraints.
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
