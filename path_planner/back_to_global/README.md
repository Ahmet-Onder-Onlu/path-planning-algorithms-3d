# Back-to-Global Recovery Module

## Overview

Complete navigation pipeline for fixed-wing UAVs combining local collision avoidance with intelligent recovery to global path planning. Features two complementary recovery algorithms that can be used independently or selected automatically based on environmental conditions.

## Components

### 1. **Dynamic APF Local Planner** (`local_planner/apf_local_planner.py`)
- **Algorithm**: Collision Avoidance Potential Field (CAPF)
- **Features**:
  - Attractive force towards waypoint
  - Repulsive force from obstacles (Cauchy-based elliptic potential)
  - Rotational force to avoid local minima in head-on collisions
  - Dynamic parameter tuning based on obstacle density
  - Support for both multirotor and fixed-wing dynamics

### 2. **PPF Recovery Planner** (`back_to_global/ppf_recovery.py`)
- **Algorithm**: Piecewise Potential Field (PPF)
- **Best for**:
  - Curved paths with complex obstacle scenarios
  - Large deviations from global path
  - Smooth transitions with minimal trajectory ripple
- **Features**:
  - Virtual vector field for smooth global alignment
  - Dubins path generation respecting turn radius
  - Piecewise linear interpolation for trajectory smoothing
  - Path segmentation for precise control

### 3. **L1 Controller** (`back_to_global/l1_controller.py`)
- **Algorithm**: L1 Adaptive Lateral Navigation (from ArduPilot)
- **Best for**:
  - High-speed cruise on relatively straight paths
  - Precise waypoint tracking
  - ArduPilot-compatible navigation commands
- **Features**:
  - Adaptive lookahead distance (L1)
  - Cross-track error correction
  - Natural damping for fixed-wing aircraft
  - Roll rate limiting and bank angle constraints

### 4. **Hierarchical Planner** (`back_to_global/hierarchical_planner.py`)
- **Purpose**: Orchestrates recovery process and auto-selects between PPF and L1
- **Decision Logic**:
  - **PPF**: Large deviations (>50m), high path curvature, complex scenarios
  - **L1**: Straight segments, high speed (>15 m/s), near-path conditions

## Installation

All modules are part of the path planner package:

```python
from path_planner.local_planner import DynamicAPFPlanner
from path_planner.back_to_global import (
    PPFRecoveryPlanner,
    L1NavigationController,
    HierarchicalRecoveryPlanner,
)
```

## Quick Start

### Basic Usage - Integrated Pipeline

```python
from path_planner.integration_example import IntegratedUAVNavigationPipeline
import numpy as np

# Define global path
global_path = [
    np.array([0, 0, 100]),
    np.array([100, 0, 100]),
    np.array([200, 100, 100]),
]

# Create pipeline with auto-selection of recovery method
pipeline = IntegratedUAVNavigationPipeline(
    global_path=global_path,
    config_file='examples/recovery_config.json'
)

# Plan one step
uav_pos = np.array([50, 10, 100])
uav_vel = np.array([15, 0, 0])
uav_heading = 0.0  # radians
obstacles = [(60, -10, 95, 80, 10, 105)]  # Single obstacle

result = pipeline.plan_step(
    uav_position=uav_pos,
    uav_velocity=uav_vel,
    uav_heading=uav_heading,
    current_roll=0.0,
    obstacles=obstacles,
)

print(f"Navigation state: {result['state']}")  # 'normal', 'local_avoidance', or 'recovery'
print(f"Velocity command: {result['velocity_command']}")
print(f"Heading command: {result['heading_command']}")
```

### Using L1 Controller Only

```python
from path_planner.back_to_global import L1NavigationController
import numpy as np

# Initialize L1 controller
l1 = L1NavigationController(
    l1_distance=50.0,
    l1_period=17.0,      # Default from ArduPilot
    l1_damping=0.75,     # Default from ArduPilot
    max_bank_angle=45.0,
    cruise_speed=15.0,
)

# Plan navigation
uav_pos = np.array([50, 20, 100])
uav_vel = np.array([15, 0, 0])
uav_hdg = 0.1
roll = 0.0
prev_wp = np.array([0, 0, 100])
next_wp = np.array([100, 0, 100])

cmd_vel, des_hdg, des_roll, wp_reached = l1.plan_navigation(
    uav_pos, uav_vel, uav_hdg, roll,
    prev_wp, next_wp,
    waypoint_radius=30.0
)

print(f"Desired heading: {des_hdg} rad")
print(f"Desired roll: {des_roll} rad")
print(f"Commanded velocity: {cmd_vel}")
```

### Using PPF Recovery

```python
from path_planner.back_to_global import PPFRecoveryPlanner
import numpy as np

# Initialize PPF planner
ppf = PPFRecoveryPlanner(
    influence_distance=50.0,
    k_global=1.0,
    k_local=2.0,
    min_turn_radius=15.0,
    transition_smoothness=0.8,
)

# Global path
global_path = [
    np.array([0, 0, 100]),
    np.array([100, 0, 100]),
    np.array([200, 100, 100]),
]

# Plan recovery after local avoidance
uav_pos = np.array([150, 50, 100])
uav_vel = np.array([10, 5, 0])
uav_hdg = 0.5

ppf_vector, dubins_waypoints, recovery_time = ppf.plan_recovery(
    uav_pos,
    uav_hdg,
    uav_vel,
    global_path,
    max_distance_threshold=100.0
)

print(f"Recovery waypoints: {len(dubins_waypoints)}")
print(f"Estimated recovery time: {recovery_time:.2f}s")
print(f"PPF direction: {ppf_vector}")
```

## Configuration

Use `recovery_config.json` in the examples folder:

```json
{
  "recovery_method": "auto",
  "l1_parameters": {
    "l1_distance": 50.0,
    "l1_period": 17.0,
    "l1_damping": 0.75,
    "max_bank_angle": 45.0,
    "cruise_speed": 15.0
  },
  "ppf_parameters": {
    "influence_distance": 50.0,
    "k_global": 1.0,
    "k_local": 2.0,
    "min_turn_radius": 15.0
  }
}
```

### L1 Tuning (from ArduPilot Documentation)

| Parameter | Role | Tuning |
|-----------|------|--------|
| `NAVL1_PERIOD` | Oscillation period (17s default) | Reduce by 5 if turns too slow; increase by 1-2 if weaving |
| `NAVL1_DAMPING` | Damping factor (0.75 default) | Typical 0.6-1.0; avoid below 0.6 |
| `max_bank_angle` | Maximum roll angle (45° default) | 50° for slow gliders, 65° for aerobatic |
| `WP_RADIUS` | Waypoint acceptance radius | Set to turn radius for neat transitions |

## Algorithm Comparison

| Feature | PPF | L1 |
|---------|-----|-----|
| **Best for** | Curved paths, large deviations | Straight paths, cruise |
| **Convergence** | Smooth, multi-step | Fast, direct |
| **Computation** | Moderate | Low |
| **Robustness** | Local minima resistant | Responsive to errors |
| **Fixed-wing suitability** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Complex obstacles** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |

## Mathematical Details

### CAPF (Local Avoidance)

**Attractive Force**:
$$F_{att} = k_{att} \cdot (r_{wp} - r)$$

**Repulsive Force** (Cauchy-based):
$$F_{rep,i} = -\nabla U_{rep,i} = k_{rep} \cdot 2d_{norm} e^{-d_{norm}^2} \cdot \frac{\mathbf{d}}{|\mathbf{d}|}$$

**Rotational Force** (avoid head-on collisions):
$$F_{rot,i} = 0.3 \cdot |F_{rep,i}| \cdot e^{-d/L_1} \cdot \hat{n}_{\perp}$$

### L1 Control Law

**Cross-track Error**:
$$e = \text{distance from track line}$$

**L1 Desired Heading**:
$$\chi_d = \chi_{track} + 2\arcsin\left(\frac{e}{L_1}\right)$$

**Roll Command**:
$$\phi_d = k_g \cdot (\chi_d - \chi)$$

### PPF (Recovery)

**Virtual Field Interpolation**:
$$\mathbf{F}_{ppf} = \alpha \cdot \mathbf{F}_{global} + (1-\alpha) \cdot \mathbf{F}_{local}$$

where $\alpha$ is a smoothing function based on distance to path.

## Performance Metrics

The hierarchical planner tracks:
- **Recovery attempts**: Number of times recovery was initiated
- **Success rate**: Percentage of successful recoveries
- **Average recovery time**: Mean time to return to path
- **Recovery statistics**: Accessible via `get_recovery_statistics()`

```python
stats = pipeline.recovery_planner.get_recovery_statistics()
print(f"Success rate: {stats['success_rate']:.1f}%")
print(f"Recovery attempts: {stats['recovery_attempts']}")
```

## References

1. **CAPF Algorithm**: 
   - "A Modified Artificial Potential Field for UAV Collision Avoidance"
   - Uses Cauchy distribution for smooth potential field

2. **PPF Recovery**: 
   - "Piecewise-Potential-Field-Based Path Planning for Fixed-Wing UAV Formation" (2023)
   - Virtual vector fields for smooth transitions

3. **L1 Controller**: 
   - Beard, R. W., et al. "Coordinated target assignment and intercept for unmanned air vehicles"
   - IEEE Transactions on Automatic Control, 2006
   - Implemented in ArduPilot autopilot

## Examples

See `integration_example.py` for complete working example with:
- Global path planning
- Local collision avoidance
- Recovery mechanism
- State machine management

## Future Enhancements

- [ ] 3D path curvature calculation
- [ ] Real-time wind disturbance estimation
- [ ] Formation flight support
- [ ] Integration with real ArduPilot telemetry
- [ ] Machine learning for method selection
- [ ] GPU acceleration for real-time performance

## License

Part of the path_planning_algorithms_3D project.
