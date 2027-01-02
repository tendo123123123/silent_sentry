# Task 67 — Measurement Contract

1. **Canonical physical rest (`task67_measurement_core.py::verify_physical_rest_canonical`):**
   - Strictly integer-nanosecond source timestamps (no float rounding drift, no wall-time substitution).
   - Sampling-rate independent: enforces linear speed `<= 0.02 m/s`, yaw rate `<= 0.03 rad/s`, cumulative displacement `<= 0.02 m`, wheel rate `<= 0.02 rad/s` across **all 4 named wheels**, max inter-sample gap `<= 0.25 s`, and continuous jointly supported overlap `>= 1.0 s`.
   - Rejects `NaN`/non-finite poses, non-strict timestamps, missing wheel channels, and initial moving wheel samples (no backdating).
   - Distinct verdicts: `VERIFIED_REST`, `RESIDUAL_CHASSIS_MOTION`, `RESIDUAL_WHEEL_MOTION`, `INSUFFICIENT_EVIDENCE`, `INVALID_TIMESTAMP`, `INVALID_PAYLOAD`, `INSUFFICIENT_CONTINUOUS_DURATION`.
2. **Canonical four-wheel validity (`audit_wheel_channels_canonical`):**
   - Aggregate `valid=True` iff **every** required named wheel satisfies its individual contract.
   - Distinct classes: `VALID_MOVING`, `VALID_STATIONARY`, `MISSING_CHANNEL`, `INSUFFICIENT_SAMPLES`, `INVALID_PAYLOAD`, `FROZEN_SUSPECTED`, `INCONCLUSIVE`.
3. **Motion acceptance criteria (`classify_motion_control_outcome`):**
   - Stationary: `gt_path_m <= 0.05 m`.
   - Moving: `gt_path_m >= 0.30 m` and `gt_path_m / odom_path_m >= 0.65` (flags `IMPAIRED_PROGRESS_SLIP` separately).
   - Turning: additionally requires `|gt_yaw_signed_rad| >= 0.12 rad` in the commanded direction.
   - Missing diagnostics/errors stay `None` / unavailable (never coerced to numeric zero).
4. **Experiment hygiene (`experiment_lifecycle.py`):**
   - Preflight & post-trial cleanliness gates (`11` explicit verdicts) wrap every trial, including failures.
   - Three-state Gazebo entity checks: `PRESENT`, `ABSENT`, `UNKNOWN` (`UNKNOWN` blocks spawn/motion).
   - Descendant-safe staged process-group termination reusing `task38_lifecycle.kill_pg_and_confirm_empty()`.
   - `SessionIsolationBuffer` enforces source-time acquisition epoch barriers while preserving transient-local static transforms/descriptions/maps.
5. **Cross-file & replay integrity:** Strict ID-keyed and verdict-matched consistency checks (`verify_cross_file_keyed`); row-count equality alone is rejected. Fresh-process replay (`task67_replay_verifier.py`) must reject all `11` corruption scenarios.
6. **Scope & held-out lock:** Max 3 robots (`alpha`, `beta`, `gamma`), fixed whole-map regions, `J4`/`J5` strictly unseen, Task 64/65 stall-gate/re-anchor fixes frozen, Task 60 baseline (`A0`) frozen, ground truth strictly offline.
