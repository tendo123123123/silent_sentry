# Task 50 Architecture

Silent Sentry maintains a **three-robot maximum fleet** (`alpha`, `beta`, `gamma`) operating asynchronously in disjoint regions of the persistent headless Gazebo Harmonic `thar_desert` world:

- **Region A (`alpha`):** `X = [-25, 50], Y = [-35, 40]`, spawn `(0, 0)`
- **Region B (`beta`):** `X = [60, 140], Y = [-55, 20]`, spawn `(95, -15)`
- **Region C (`gamma`):** `X = [-30, 50], Y = [50, 120]`, spawn `(10, 80)`

## Per-Robot Stack (Isolated Namespaces, Single Fleet Clock Bridge)

1. **Lower-level local odometry:** IMU + wheel encoders → terramechanic odometry (`zero_delta_debounce_s:=0.10`) → continuous `odom -> base_footprint`.
2. **Upper-level global localization:** LiDAR-derived local DEM → global DEM matching (`localization_profile:=task24`) → `map -> odom`.
3. **Reactive navigation:** `GoalToPath` + `APFController` (`enable_clear_turn_speed:=true`, `enable_geofence_protection:=true`, `enable_curved_reverse:=true`, `geofence_margin_m:=0.6`). Subscribes to `sblp/session_state` for live polygon updates.
4. **Autonomous patrol & recovery:** `sblp_goal_generator` (`l_min=8.0, l_max=80.0, levy_beta=1.8, terrain_cost_threshold=0.8`, `enable_failure_recovery:=true`, `max_consecutive_aborts:=3`, `max_recovery_attempts:=2`, `geofence_runtime_margin_m:=0.25`). Uses estimated TF pose only — never ground truth.
5. **Independent safety supervision & replay:** `T50Observer` (`SimulationWatchdogV3` with `oscillation_min_elapsed_s=10.0, max_reversals_without_progress=3`, source-sim-time TF wait window `3.0 sim s`, immutable snapshot freeze before summary) verified out-of-process by `task50_replay_verify.py` (v9).
