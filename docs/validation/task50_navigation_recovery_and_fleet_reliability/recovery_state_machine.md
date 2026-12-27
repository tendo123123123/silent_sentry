# Task 50 Bounded Recovery State Machine

Implemented directly inside `src/2_ugv_fleet_brain/sblp_planner/sblp_planner/sblp_session.py` (`SBLPSessionManager`) and `sblp_goal_generator.py` with **zero duplicate competing state machines** and **zero ground-truth inputs**.

## States

- `ACTIVE`: normal stochastic Lévy-flight waypoint generation and execution (`goal_kind='stochastic'`).
- `FAILURE_DETECTED`: entered when `consecutive_aborts >= max_consecutive_aborts` (default `3`) OR `local_cluster_aborts >= max_consecutive_aborts` (failures within `local_cluster_radius_m = 2.0 m`).
- `RECOVERY_PENDING`: awaits fresh TF pose and Nav2 action server before selecting a checked escape waypoint (`source='recovery'`, `goal_kind='recovery'`).
- `RECOVERING`: executing a collision-checked, terrain-gated, geofence-contained recovery waypoint aimed opposite the last failed goal heading (sweeping 8 radial offsets at `8.0 m` and `12.0 m`).
- `RECOVERY_VERIFICATION`: verifies estimated displacement from `local_failure_anchor_xy` is `>= recovery_progress_m` (`2.0 m`) before returning to `ACTIVE` and emitting `RECOVERY_SUCCEEDED`.
- `SAFE_HOLD`: entered when `recovery_attempts >= max_recovery_attempts` (default `2`) or no checked recovery waypoint exists. Stops further dispatch cleanly without masquerading as navigation success.
- `TERMINATING` / `TERMINATED`: strictly irreversible session shutdown; late accept/result callbacks cannot restart waypoint generation.

## Baseline vs Candidate Toggle

`enable_failure_recovery=false` reproduces the historical Task 49 unbounded `ABORTED -> GENERATE -> DISPATCH` loop strictly for controlled paired A/B comparisons (`Group F`).

## Accounting Separation

`recovery_summary()` separates `stochastic_succeeded` from `recovery_succeeded` and `safe_hold_count`. Recovery actions are never reported as stochastic patrol successes.
