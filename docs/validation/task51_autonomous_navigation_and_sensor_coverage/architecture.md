# Silent Sentry Task 51 — Architecture

## Fleet Scope
Permanent maximum fleet size: **three independent robots** (`alpha`, `beta`, `gamma`) operating asynchronously in disjoint regions of the headless Gazebo Harmonic `thar_desert` world:

| Robot | Assigned Region `[X, Y]` (m) | Spawn `(x, y)` (m) |
|---|---|---|
| `alpha` | `[-25, 50] × [-35, 40]` | `(0, 0)` |
| `beta` | `[60, 140] × [-55, 20]` | `(95, -15)` |
| `gamma` | `[-30, 50] × [50, 120]` | `(10, 80)` |

## Frozen Stack Contract
- `localization_profile:=task24`, `zero_delta_debounce_s:=0.10`
- `enable_clear_turn_speed:=true` (`0.25 m/s`, `>= 60°`, clearance `>= 0.50 m`)
- SBLP Lévy parameters: `l_min=8.0`, `l_max=80.0`, `levy_beta=1.8`, `terrain_cost_threshold=0.8`
- Nav2 XY goal tolerance: `2.0 m`
- Headless execution: `launch_rviz:=false`, `launch_visualizer:=false`
- **Truth isolation:** Gazebo ground truth is strictly confined to offline evaluation, coverage verification, and independent safety supervision. Production localization, TRN, SBLP, APF, recovery, and geofence enforcement consume zero simulator ground truth.

## Two-Level Localization + Navigation + Containment Stack
1. **Lower-level local motion:** IMU + wheel encoders + `terramechanic_odom` → smooth `odom → base_footprint`.
2. **Upper-level global localization:** LiDAR-derived local DEM + global DEM matching (`ugv_localization`) → `map → odom`.
3. **Global waypoint sampling & lifecycle:** `sblp_goal_generator` + `SBLPSessionManager` (`ACTIVE`, `FAILURE_DETECTED`, `RECOVERY_PENDING`, `RECOVERING`, `RECOVERY_VERIFICATION`, `SAFE_HOLD`, `TERMINATING`, `TERMINATED`).
4. **Local planning & predictive containment:** `APFController` + `AckermannAvoidance` with `0.10 m` arc sampling, optional `enable_short_escape_arcs` (`2.0 m` forward + `{1.5, 0.75} m` curved reverse), and fail-closed concave-safe geofence gating with uncertainty-aware margin.
5. **Independent supervision & replay:** `T51Observer` (watchdog acknowledgement chain + source-stamped LiDAR `.npz` capture) and `task51_replay_verify.py` (Replay v10).
