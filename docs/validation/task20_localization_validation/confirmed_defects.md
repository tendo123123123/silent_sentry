# Task 20 — Confirmed Defects and Root Causes

1. **Legacy `rpe_over_dist` was not SE(2) relative pose error (`CONFIRMED & FIXED`, `b8d3893`)**
   - Old implementation computed `||(est[j]-est[i]) - (gt[j]-gt[i])||`, which is not rigid-transform invariant and reported `>5 m` false error under constant `+37°` global rotation.
   - Replaced by `eval_se2.py` (`inv(inv(GT_i)*GT_j) * (inv(EST_i)*EST_j)`), distance-sampled at `5, 10, 20, 50 m` (legacy metric preserved under `legacy_disp_rmse_m`). Verified with 10 deterministic pytest cases (`test_eval_se2.py`).

2. **Task 18 H2 persistent-streak reporting mismatch (`CONFIRMED & FIXED`, `b8d3893`)**
   - `persistent_error_analysis.csv` used exact callback-time `gt_at_recv` (`33` bad, `22` max consecutive, `33.64 s`); Task 19 Fig 05 used nearest `0.5 s` sample (`32` bad, `23` max consecutive, `57.94 s`).
   - Exact root cause: 3 observations flipped across `1.5 m` due to `0.18–0.25 s` nearest-sample lag (`t=73.39 s`: `1.5168 → 1.4450`, `t=249.87 s`: `1.5393 → 1.4655`, `t=282.51 s`: `1.4895 → 1.5820`).
   - Single canonical table `canonical_correction_events.csv` now drives all plots and statistics (automated `assert` confirms `gt_at_recv == SE(2) interp == 33/22/33.64 s`).

3. **Terrain-OFF `E_mixed_600s` lateral flyaway (`CONFIRMED & FIXED`, `c5aefdd`)**
   - Task 19 `ablation_off_E_fixed_600s` flew laterally to `opt_y = +4.2 m` (`opt_vy = +0.34 m/s`, RMSE `3.4362 m`) during `75–130 s` because `evaluate_slip_gate()` set lateral `Y`, yaw, and `Z` sigmas to `1e6` — leaving `ImuFactor` unconstrained laterally whenever TRN priors were absent.
   - Added shared finite continuity sigmas (`nonholonomic_sigma_y=0.50 m`, `continuity_sigma_yaw=0.25 rad`, `continuity_sigma_z=0.50 m`) identically across terrain-ON and terrain-OFF graphs.
   - Result on `E_mixed_600s`: `T20:off_E` dropped from **`3.4362 → 0.4908 m`** (`-85.7%`).

4. **Graph updates coupled to TRN arrival (`CONFIRMED & FIXED`, `c5aefdd`)**
   - `fuser_node` previously only triggered iSAM2 keyframes inside `trn_callback()`.
   - Added independent `local_keyframe_period_s = 2.0 s` local-only keyframe cadence (`add_local_keyframe()`), and `trn_callback()` returns immediately when `enable_trn_factors=false`.
   - Verified in both live `T20_off_E_decoupled_600s` (`302/302` local keyframes, `0` IMU gaps) and paired `no_trn_pub` replays across `E_mixed`, `fresh_N`, and `ext_nw`.

5. **Moving-gap velocity used interval average `wheel_dx/dt` (`CONFIRMED & FIXED`, `c5aefdd`)**
   - Replaced average projected displacement with fresh **terminal wheel velocity** (`last_wheel_vx_`, gated by `wheel_stale_timeout_s = 0.5 s`). Stale/missing wheel velocity uses a loose zero-mean anchor (`sigma=2.0`, `gap_vel_source="stale_wheel_loose"`) without claiming stationarity.
   - Verified across 8 measured C++ scenarios (`core_probe_measured.json`, Fig 11): `fwd_then_stop`, `stat_then_acc`, `net_zero_rev`, `curved_35deg`, `slip_high`, and `stale_wheel`.

6. **Undamped passive front wheels caused 4/4 `stop_verification_timeout` failures (`CONFIRMED & FIXED`, `f7bb236`)**
   - `base_front_left_wheel_joint` and `base_front_right_wheel_joint` had zero `<dynamics damping friction/>`, spinning indefinitely at `2.2–5.4 rad/s` even with rear wheels at `0.000 rad/s`.
   - Added `<dynamics damping="0.15" friction="0.10"/>` to both passive front wheel joints without weakening any Watchdog v3 threshold.
   - Result: **6/6 (100%) Task 20 Gazebo runs achieved `verified_stopped` (`0.00000–0.00014 rad/s`, `40/40` stationary samples).**

7. **NEW — Slope gravity false-slip + Mahalanobis lockout on `T20_holdout_ne_420s` (`CONFIRMED — UNFIXED, documented honestly`)**
   - During `t=123.46–163.46 s` (`kf=94..114`), pitch > ~8.7° leaked gravity into raw `imu_accel_x`, triggering `slip=T` (`|a_wheel - a_imu| > 1.5 m/s²`) even while stationary (`wd=0`), inflating wheel sigma `25×` (`0.25 → 6.25 m`) and allowing `ImuFactor` to drift `~3.5 m` inside a 30 s pause.
   - Once error reached `~6.5 m`, the fuser's `max_trn_innovation_mahal = 5.0` gate used `pred_var = 0.25 + 0.04 * dist_since_kf`, where `dist_since_kf` resets on **every `2.0 s` local keyframe** instead of accumulating since the last TRN update! Result: **all `57/57` subsequent valid TRN updates were permanently rejected (`mahal = 7.64 > 5.0`)**, driving `T20_holdout_ne_420s` to `4.5973 m` RMSE (`6.9519 m` max).
   - Preserved unedited as a prime Task 21 fix target (gravity-compensated slip gate + outage-accumulated innovation covariance / reset policy).

8. **LocalDEM overlap terminology & unrecorded provenance (`CONFIRMED — clarified`)**
   - Reconciled previous `99.83%/99.70%` (Dice) vs `99.67%/99.40%` (IoU) valid-cell mask overlap, and added common-world-frame `20×20 m` footprint overlap (`98.99%/98.46%` snapshots; `98.09%` on `T20:ext_nw`; `94.84%/92.78%` for TRN-accepted updates). Per-cell sensor-return vs `morph_close` fill provenance is not stored in `LocalDEM.msg` and remains explicitly unverified.

9. **Task 19 figure frame-mixing & hardcoded snag markers (`CONFIRMED & FIXED`, `task20_report.py`)**
   - Separated World-frame XY (Fig 05, filtered odometry transformed via `T_world_spawn`) from independently SE(2)-start-aligned XY (Fig 06).
   - Derived snag markers dynamically from recorded `terminated_normally == false` endpoints (Fig 29).
