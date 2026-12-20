# Task 16 — Extended Gazebo Reliability, Watchdog v3 & Slip Characterization

## Summary

- **Base commit:** `639279ad22533a27e7e3797d510f72d67a19edf9`
- **World:** `thar_desert` (Gazebo Harmonic, Bullet-Featherstone, headless, reused persistent world)
- **Campaign totals:** `8` bounded experiments, **`2,289.3 sim s` (`38.2 min`)**, **`393.36 m`** total GT distance, **`0`** crashes/shutdown errors, **`0`** TF conflicts, **`0`** clock resets, **`0`** non-finite samples.
- **Scope preserved:** TRN math/thresholds, GTSAM math/params, stall detection code, navigation/planner, terrain geometry, frozen eval package, historical evidence, and `gz.rviz` untouched.

## 1. Watchdog v3 & Regression Tests

Implemented in `tools/sim_test_supervisor/watchdog_v3.py` (commit `f197bbb`), retaining v2 untouched for comparison:
- **Defect A fixed:** Command direction flips reset the short progress window so legitimate forward-to-reverse transitions never false-trip `IMMOBILIZED`; a separate bounded oscillation guard (`OSCILLATING_NO_PROGRESS`) catches stuck oscillation.
- **Defect B fixed:** `verify_wheel_stoppage_v3()` separates initial deceleration peak, settling duration, first verified stationary window, residual wheel velocity, and timeout, requiring consecutive fresh finite samples.
- **Tests (`87 passed, 0 failed, 0 skipped`):** Watchdog v1+v2+v3 `36/36` (explicit v2-fails / v3-passes demos for Defects A & B), Ackermann geometry `8/8`, Ackermann shutdown `6/6`, frozen `silent_sentry_eval` `24/24`, `silent_sentry_recorder` `13/13`.

## 2. Completed Task 15 Geometry Check (Independent Scrub-Radius & Saturation Audit)

- Full 10-phase run (`task15_10phase`) completed **`52.02 / 52.0 s`** with `0` clipping, `0` false reversal trips, and `wheel_stop = verified_stopped` (`0.100 s`, final `1.67e-6 rad/s`).
- **Scrub-radius qualification (`s = 0.075 m`):** Using `T_front = 0.680 m` without scrub-radius compensation leaves a small ICR error at full lock (`δ_c = 13.666°`): `+0.320°` inner / `-0.225°` outer (`T_pivot = 0.530 m` matches inner within `0.007°`).
- **Wheel-speed saturation threshold:** At full lock, outer wheel hits `10.0 rad/s` at `v = 1.605 m/s` (above which independent clamping breaks `ω_outer / ω_inner`). All Task 15/16 experiments run at `v ≤ 0.45 m/s` (`max ω = 2.804 rad/s`).

## 3. Cross-Experiment Results (Initial SE(2) Spawn Alignment Only)

| Profile | Planned / Actual (s) | Exit Reason | `wheel_stop` | GT Dist (m) | Terra RMSE (m) | Filt RMSE (m) | Map RMSE (m) | Map Max (m) | Stall FP (s) | Slip Sat % | ZUPT (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `task15_10phase` | `52 / 52.02` | `completed` | `verified_stopped` | `9.69` | `0.317` | `0.292` | `0.492` | `0.900` | `20.82` | `58.25%` | `11.38` |
| `A_stationary_300s` | `300 / 300.02` | `completed` | `verified_stopped` | `0.00` | `0.0001` | `0.0001` | `0.0001` | `0.0002` | `0.00` | `0.00%` | `300.02` |
| `B_low_speed_180s` | `180 / 180.01` | `completed` | `stop_verification_timeout`¹ | `30.89` | `0.527` | `0.522` | `0.765` | `1.378` | `41.15` | `61.13%` | `61.68` |
| `C_steer_rev_180s` | `180 / 180.00` | `completed` | `verified_stopped` | `39.42` | `0.607` | `0.557` | `0.812` | `1.765` | `68.99` | `62.54%` | `22.76` |
| `D_start_stop_180s` | `180 / 180.01` | `completed` | `verified_stopped` | `26.30` | `0.227` | `0.225` | `0.682` | `1.213` | `42.59` | `36.24%` | `91.84` |
| `E_mixed_600s` | `600 / 600.04` | `completed` | `verified_stopped` | `102.25` | `0.514` | `0.463` | `3.023`² | `25.949`² | `179.68` | `44.34%` | `246.71` |
| `F_mixed_repeat_600s` | `600 / 600.03` | `completed` | `verified_stopped` | `102.27` | `0.657` | `0.615` | `2.929`² | `23.753`² | `150.89` | `45.78%` | `251.06` |
| `G_wide_explore_300s` | `300 / 197.18` | **`immobilized`**³ | `stop_verification_timeout`¹ | `82.54` | `7.490` | `1.486` | `2.265` | `4.593` | `87.94` | `84.02%` | `14.18` |

¹ Unactuated passive front wheel free-spin quirk in Bullet-Featherstone while chassis & rear drive wheels are stopped (`B`: `fr = -0.502 rad/s`; `G`: `fr = +2.53 rad/s`, `fl = -0.269 rad/s` even after 8 confirmed `cmd_v = 0.00` commands).
² Repeatable `~24–26 m` pure-translation `map → odom` outlier spike lasting 1 TRN cycle (`~2.0 s`) at `t ≈ 342 s` (right after `stat_mid` when `ss_fwd` resumed) despite high shifted NCC score (`q = 0.883–0.885`).
³ Incomplete wide-area exploration (`x ∈ [-22.45, +3.14]`, `y ∈ [-6.65, +8.15]`): Watchdog v3 caught a second real low-height terrain/mesh immobilization at `(-22.45, -6.63, z = 6.50, yaw = +178.3°)` with `window_latency = 4.52 s` / `physical_stall_latency = 4.22 s`.

## 4. Key Research & Engineering Findings

1. **Repeatable TRN outlier spikes:** Even `q = 0.883–0.885` shifted NCC produced `23.75–25.95 m` pure-translation jumps in both independent 600 s runs (`E` & `F`). Innovation/Mahalanobis gating before accepting global corrections into `fuser_node` is a top priority.
2. **Stall & slip diagnostic reliability:** Open-loop IMU linear-acceleration integration (`v_true_imu`) saturates `slip_ratio` to `0.95` during ordinary driving (`36–84%` saturated in moving runs; `0%` when stationary). Frequent ZUPT pauses (`D`: `36.2%` sat) cut saturation vs. continuous driving (`B/C/G`: `61–84%` sat).
3. **Wide-area drift:** Across `82.54 m` spanning `25.6 × 14.8 m` (`G`), raw kinematic `terramechanic_odom` reached `7.49 m` RMSE, IMU-fused `filtered_odom` reached `1.49 m` RMSE, and `map_tf` ended at `0.675 m` final error (`2.265 m` RMSE).
4. **Long-duration resource profile (600 s runs `E` / `F`):**
   - `terramechanic_odometry`: dead flat (`71.07 → 70.98 MiB` in `E`; `70.84 → 70.88 MiB` in `F`).
   - `dem_builder_node`: bounded plateau (`~81–83 MiB`).
   - `trn_node`: flat (`+1.68 MiB` over 600 s in both runs).
   - `fuser_node`: retained iSAM2 graph growth (`31.77 → 52.47 MiB` in `E`; `31.44 → 53.91 MiB` in `F`, `~0.12 MiB/TRN update`).
   - `supervisor_recorder`: flat (`+1.41–1.51 MiB`).
5. **Note on `/trn/correction` recording:** `trn_corr_count` stayed `0` in `samples.jsonl` (topic type/name mismatch; `/trn/match_quality` recorded `174–176` updates in `E`/`F`, matching `02_loc.log`).
6. **Note on `F_mixed_repeat_600s`:** `dup_stamp_counts: {"filt_odom": 1}` (single duplicate header timestamp in 30,203 messages).

## 5. Artifacts (all 12 plots + compact summaries)

- Plots: [01_xy_trajectories.png](01_xy_trajectories.png), [02_horizontal_error_vs_time.png](02_horizontal_error_vs_time.png), [03_yaw_discrepancy_vs_time.png](03_yaw_discrepancy_vs_time.png), [04_wheel_rotation_vs_physical_motion.png](04_wheel_rotation_vs_physical_motion.png), [05_stall_diagnostic_vs_motion.png](05_stall_diagnostic_vs_motion.png), [06_slip_ratio_distribution.png](06_slip_ratio_distribution.png), [07_zupt_activation_timeline.png](07_zupt_activation_timeline.png), [08_steering_and_reversal_validation.png](08_steering_and_reversal_validation.png), [09_watchdog_detection_and_stoppage.png](09_watchdog_detection_and_stoppage.png), [10_cpu_and_memory.png](10_cpu_and_memory.png), [11_timing_discrepancies.png](11_timing_discrepancies.png), [12_cross_experiment_comparison.png](12_cross_experiment_comparison.png)
- Summaries: [experiment_manifest.json](experiment_manifest.json), [metrics.json](metrics.json), [comparison_table.csv](comparison_table.csv), [diagnostic_summary.json](diagnostic_summary.json), [watchdog_v3_results.json](watchdog_v3_results.json), [resource_summary.json](resource_summary.json), [regression_test_results.json](regression_test_results.json)
- Raw JSONL, launch logs, and PIDs remain local only.
