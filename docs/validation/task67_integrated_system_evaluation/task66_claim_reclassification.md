# Task 66 Claim Reclassification (Task 67 P0 Bounded Audit)

All 15 findings (`P0.1–P0.15`) reproduced verbatim against `620e36b246cf0998bc955aeee87fe86d199c934c`. Task 66 historical artifacts remain preserved unchanged.

| Task 66 Claim / Check | Reclassification | Corrected in Task 67 |
|---|---|---|
| `verify_terminal_rest_strict` `31/33 VERIFIED_REST` | **QUALIFIED / WITHDRAWN** (`P0.1–P0.4`) | Step-distance check (`0.01 m`) was sampling-rate dependent, ignored `NaN` poses, and backdated `w_sub[0]`. Replaced by integer-ns speed/displacement/yaw/wheel-rate checker in `task67_measurement_core.py`. |
| `audit_wheel_channels` `valid=True` & `H0` `wheel_valid=False` | **QUALIFIED** (`P0.5–P0.6`) | Single-sample bug returned `valid=True`; stationary wheels were misclassified as `frozen`. Replaced with strict aggregate contract & distinct `VALID_MOVING`/`VALID_STATIONARY`/`INSUFFICIENT_SAMPLES`/`MISSING_CHANNEL`/`INVALID_PAYLOAD`/`FROZEN_SUSPECTED`/`INCONCLUSIVE`. |
| `H7_start_stop_r2` publisher check (`imu_raw_pubs=0`) | **QUALIFIED** (`P0.7`) | Single-shot `ros2 topic info` failed without retry or gating motion. Replaced by bounded stable-discovery readiness barrier in `experiment_lifecycle.py`. |
| `_kill_pg()` & `_dynamic_pose_has()` safety | **REPLACED** (`P0.8–P0.9`) | Reused `task38_lifecycle.kill_pg_and_confirm_empty()` and strict three-state `PRESENT`/`ABSENT`/`UNKNOWN` queries (`UNKNOWN` blocks spawn/motion). |
| `H3_r3`, `H5_r2`, `H5_r3` as unqualified healthy motion | **QUALIFIED** (`P0.10`) | Genuine commanded yaw occurred (`+0.195`, `+0.294`, `+0.192 rad`), but physical progress was substantially impaired (`0.58 vs 1.57 m`, `1.20 vs 2.50 m`, `0.59 vs 2.34 m`). Task 67 separates impaired slip/progress from healthy free motion. |
| Task 66 `odom_aligned_rmse_m` | **CLARIFIED** (`P0.11`) | Task 66 `H0–H10` ran with `enable_trn=False`; RMSE reflects spawn-aligned continuous odometry, **not** global TRN map-frame RMSE. |
| `trial_compact.json` completeness | **SUPERSEDED** (`P0.12`) | Downsampled `::2` and lacked raw `js`/`imu_raw`. Task 67 archives full-resolution local source-time streams. |
| `cross_file_consistency.json` `mc_vs_rest_match` | **WITHDRAWN** (`P0.13`) | Row-count-only check passed swapped trial IDs/verdicts. Replaced with strict ID-keyed and value-matched checks. |
| `three_robot_stream_integrity.csv` `gamma` rows | **QUALIFIED** (`P0.14`) | Literal status strings replaced in Task 67 by live measurements from the simultaneous 3-robot P2 control & P4 sessions. |
| Missing diagnostics zero-defaulting | **FIXED** (`P0.15`) | Missing diagnostics/errors stay `None`/`UNAVAILABLE` (never coerced to `0.0`). |
| Beta IMU leftover bridge root cause (`PID 4023450`) & `850/850` regressions | **PRESERVED / SUPPORTED** | Confirmed independently and retained. |
