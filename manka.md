# MANKA Local Avoidance Architecture (Deterministic Flow)

This document explains how the MANKA planner works end-to-end: sensing, mode switching, force computation, deflection, cost evaluation, oscillation control, vertical gating, and rejoin. Every formula is paired with its rationale.

## 0) Inputs & Assumptions
- UAV state: position `p_u`, velocity `v_u`, heading `ψ`, speed `V = ||v_u||`.
- Global path waypoints `Γ_global`, current goal `p_goal`.
- Obstacles:
  - Static boxes/cylinders.
  - One dynamic obstacle (position `p_o`, velocity `v_o`, radius/height).
- Vehicle limits: max bank `φ_max` → min turn radius `R_min = V^2 / (g·tanφ_max)` (ensures commanded turns are flyable).
- Vertical limits: max pitch `|θ| ≤ θ_max`, min altitude above ground `h_min`.

## 1) CPA Threat Detection (When to Enter Escape)
- Compute time-to-CPA and distance-at-CPA vs dynamic obstacle:
  - Relative xy vectors: `r = p_o - p_u`, `v_rel = v_o - v_u`.
  - `t_CPA = clamp( - (r·v_rel) / ||v_rel||² , 0 , T_horizon )` → predicts when the xy separation is smallest; negative values mean past; we clamp to look-ahead only.
  - `d_CPA = || r + v_rel·t_CPA ||` → predicted closest xy distance during the horizon.
- Hard trigger to ENTER escape:
  - `t_CPA < T_crit ∧ d_CPA < R_crit` (with `R_crit ≥ R_min`). We use both time and distance to catch imminent conflicts and ensure the turn is physically possible.
- Hysteresis to EXIT escape:
  - Require `t_CPA > T_hyst ∧ d_CPA > R_hyst` to hold for `Δt_exit` and after commit time. This prevents chatter when risk hovers near thresholds.

## 2) Modes
- **Mode APF (default):** Attractive + repulsive forces; smooth motion.
- **Mode ESCAPE:** APF suppressed; follow a cost-minimized deflection/escape waypoint with commit time to avoid dithering.

## 3) APF Baseline (used in APF mode and for direction reference)
- Total force:
  ```
  F_total = F_att + Σ_i F_rep,i   (obstacles within influence)
  ```
- Attractive (direction only; speed handled by guidance):
  ```
  F_att = k_att · (p_goal − p_u) / ||p_goal − p_u||
  ```
  *Why:* Pulls toward goal without over-driving speed.
- Repulsion for each obstacle:
  - Static box: closest point `p_c`; `r = p_u − p_c`, `d = ||r||`.
  - Dynamic obstacle: `r = p_u − p_o`, `d = ||r||`, CPA-aware weight.
  - Dynamic weight: `α = exp(−d/d0) · exp(−t_CPA/T0)` (if `t_CPA` finite).
  - Force:
    ```
    F_rep = k_rep · α · (1/d − 1/d_safe) · (r / d)   if d < d_safe else 0
    ```
  *Why:* Distance term repels nearby obstacles; time term makes moving obstacles “felt” earlier.
- Local minimum test:
  ```
  ||F_total|| < ε  ∧  d_goal > d_th
  ```
  *Why:* Near-zero force while far from goal indicates a trap; triggers deflection help.

## 4) Candidate Generation (deflection + vertical)
- Lateral candidates:
  ```
  δ ∈ [−δ_max, δ_max]   (sampled)
  u(δ) = R_z(δ) · f̂     where f̂ = unit(F_total or goal−pos)
  ```
  Turn feasibility: reject if `R(δ) = V / |δ/horizon_s| < R_min`.
  *Why:* Only flyable turns are considered.
- Vertical candidates (conditional):
  ```
  Δh ∈ {±h_step, ±2·h_step}
  θ_req ≈ atan(Δh / (V·horizon_s))
  gate: |θ_req| ≤ θ_max  ∧  (h_AGL − |Δh|) ≥ h_min
  ```
  *Why:* Allow climb/descend only if pitch is within limits and ground clearance stays safe; climb is expensive, descent near ground is forbidden.

Each candidate defines a temporary escape waypoint over horizon `T = horizon_s`:
```
p_escape = p_u + u_xy · V · T   (z shifted by Δh if vertical)
```

## 5) Unified Cost (minimize)
For each feasible candidate `u`:
```
J(u) = w_obs·J_obs + w_goal·J_goal + w_turn·J_turn + w_fuel·J_fuel + w_clear·J_clear
```
- Obstacle proximity:
  ```
  J_obs = Σ exp(− d_i(u) / σ_d)
  ```
  *Why:* Heavily penalize paths that pass close to any obstacle.
- Goal deviation:
  ```
  J_goal = || p_escape(u) − p_goal ||
  ```
  *Why:* Prefer minimal detours; faster rejoin.
- Turn feasibility:
  ```
  J_turn = (R_min / R(u))^2   if R(u) ≥ R_min else ∞
  ```
  *Why:* Discard or penalize turns that approach bank limits.
- Fuel/altitude:
  ```
  J_fuel = α_climb·max(0, Δh) + α_desc·max(0, h_min − h_after)
  ```
  *Why:* Climb is expensive; descent near ground is forbidden (drives cost to large values).
- Corridor/multi-obstacle clearance:
  ```
  J_clear = Σ exp(− d_corridor,j )
  ```
  *Why:* Avoid threading narrow gaps that create new traps.
- Tie-break: deterministic (e.g., lower |δ|, prefer left) to avoid flip-flop.

Select:
```
u* = argmin J(u)
```

## 6) Execution & Mode Coupling
- APF mode:
  - If not in local min and no soft CPA: command APF direction.
  - If local min or soft CPA: pick `u*`, blend deflection
    ```
    F_mix = unit( F_total + k_def·u* )
    ```
    send as heading vector (converted to waypoint). *Why:* Aid APF without fully overriding.
- ESCAPE mode:
  - APF suppressed. Command `u*` (escape waypoint) directly.
  - Commit rule: hold current `δ*` for `t_commit`; allow change earlier only if `||v̇|| > a_th` (heuristic accel check). *Why:* Prevent oscillation/dither.
  - Mode exits only after hysteresis and commit completed.

Guidance: The commanded direction/waypoint is handed to L1; L1 enforces smooth bank-limited turns.

## 7) Vertical Logic Summary
- Gate: `|θ_req| ≤ θ_max` and `h_AGL − |Δh| ≥ h_min`.
- Cost: climbs penalized by `α_climb·Δh`; descent near ground penalized by `α_desc`.
- Result: Vertical avoidance used only when it meaningfully lowers total cost without violating safety.

## 8) Oscillation Prevention
- Commit timer `t_commit`: freezes `δ*` for a minimum duration.
- Accel-based release: permit earlier switch if `||v̇|| > a_th` (vehicle already maneuvering).
- CPA hysteresis (enter vs. exit bands) to prevent mode chatter.
- Deterministic tie-break on costs (e.g., fixed left/right preference).

## 9) Rejoin to Global Path
- Inflate obstacles by `R_obs + 30 m`.
- Pick nearest global waypoint outside inflated region:
  ```
  w_rejoin = argmin_k ||w_k − p_u||  s.t.  ||w_k − p_obs|| > R_obs + 30
  ```
  *Why:* Ensures safe clearance before resuming nominal route.*
- Switch back to APF mode, set `w_rejoin` as the attractive goal; L1/pure pursuit handles capture.

## 10) Determinism & Safety Checks
- Candidates violating `R_min`, `θ_max`, or `h_min` → discarded (cost = ∞).
- Fixed sampling sets for `δ` and `Δh` → repeatable choices.
- Hysteresis and commit enforce temporal consistency.
- Costs and penalties are explicit, making every decision explainable and bounded.

## 11) Why This Works for Fixed-Wing
- Turn-radius constraint ensures commands are flyable at cruise speed.
- L1 handles smooth banking; planner provides feasible geometry.
- Vertical moves are gated and energy-weighted, respecting pitch and ground clearance.
- CPA-aware repulsion + cost sampling anticipates moving obstacles.
- Commit + hysteresis removes dithering common in pure APF/minima scenarios.
