# Task 17 — TRN Performance Engineering, False-Match Elimination & Gazebo A/B Validation

**Baseline commit:** `e915559` · **Diagnostics:** `664d439`, `791d865` · **Fixes:** `34d2726`  
**Environment:** Gazebo Harmonic · Bullet-Featherstone (100 Hz) · ROS 2 Jazzy · `thar_desert` · `alpha` (headless)  
**Primary question:** *Does updated TRN + fuser beat SE(2)-aligned filtered odometry on repeatable held-out Gazebo runs?*  
**Honest answer:** **INCONCLUSIVE / PARTIAL (NO on held-out wide-area routes; YES on spawn-aligned calibration & 4 of 9 short/mixed fixed runs).**  
The `34d2726` fixes cut `E_mixed_600s` world-frame RMSE by **`-86.6%`** (`2.851 → 0.382 m`), peak error by **`-96.5%`** (`23.439 → 0.823 m`), and final error by **`-96.9%`** (`3.319 → 0.101 m`) with high repeatability (`fixed_F_mixed_repeat_600s`: `0.401 m` world / `0.289 m` spawn / `0.081 m` final), zero spike regressions across `0–120 s` stationary pauses, and `100%` correction availability (`174/174` and `176/176`). However, on the two distinct wide-area held-out routes (`holdout_E_mixed_600s`, `holdout_F_wide_360s`), TRN still trailed filtered odometry due to **1D East–West dune-ridge aperture ambiguity**, a **steady `-3.4°` startup AHRS yaw-anchor offset**, and **terrain-snag wheel slip** (safely halted by Watchdog v3).

## Key Results (`comparison_table.csv`)

| Run | Profile | Term. | Sim (s) | GT Dist (m) | Filt RMSE | Map World RMSE | Map World Max | Map World Final | Map Spawn RMSE | TRN Acc/Eval | IMU Guard |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_E_mixed_600s` | `E_mixed_600s` | `completed` | 600.0 | 102.29 | 0.3615 | 2.8510 | 23.4393 | 3.3186 | 2.9255 | 177/177 | 0 |
| `fixed_E_mixed_600s` | `E_mixed_600s` | `completed` | 600.0 | 102.50 | 0.3413 | **0.3817** | **0.8227** | **0.1013** | **0.2949** | 174/174 | 12 |
| `fixed_F_mixed_repeat_600s` | `F_mixed_repeat_600s` | `completed` | 600.0 | 102.20 | 0.2805 | **0.4007** | **0.8701** | **0.0813** | **0.2893** | 176/176 | 12 |
| `fixed_B_start_stop_rev_300s` | `B_start_stop_rev_300s` | `completed` | 300.0 | 44.89 | 0.2017 | 0.3594 | 0.5306 | 0.3136 | 0.2663 | 62/62 | 15 |
| `holdout_E_mixed_600s` | `E_holdout_mixed_600s` | `oscillating_no_progress` | 252.9 | 67.28 | 1.7167 | 2.7322 | 6.2603 | 5.2161 | 2.2165 | 112/112 | 2 |
| `holdout_F_wide_360s` | `F_wide_holdout_360s` | `oscillating_no_progress` | 237.3 | 83.12 | 1.3584 | 1.8317 | 6.4026 | 6.4026 | 2.0166 | 150/150 | 2 |
| `stat_motion_0s` | `stat_motion_0s` | `completed` | 50.0 | 13.54 | 0.4218 | 0.5162 | 0.8215 | 0.8085 | **0.3709** | 21/21 | 1 |
| `stat_motion_15s` | `stat_motion_15s` | `completed` | 65.0 | 13.45 | 0.2802 | 0.3862 | 0.7715 | 0.7715 | **0.2488** | 21/21 | 2 |
| `stat_motion_30s` | `stat_motion_30s` | `completed` | 80.0 | 13.51 | 0.1882 | 0.3352 | 0.7753 | 0.7423 | 0.2450 | 23/23 | 1 |
| `stat_motion_60s` | `stat_motion_60s` | `completed` | 110.0 | 13.46 | 0.1837 | 0.2713 | 0.7503 | 0.7503 | **0.1823** | 22/22 | 1 |
| `stat_motion_120s` | `stat_motion_120s` | `completed` | 170.0 | 13.44 | 0.1423 | 0.2383 | 0.7811 | 0.7561 | 0.1689 | 24/24 | 1 |

*All 11 runs reported `bad_counts={}`, `dup_stamp_counts={}`, `ooo_stamp_counts={}`, `clock_resets=0`, `tf_conflicts={}`, and `fuser_gated=0`.*

## Verified Changes (`34d2726`)
1. `ugv_estimation`: `max_imu_preint_dt_s = 5.0` guard skipping diverged `ImuFactor` across long pauses (with zero-vel anchor & wheel-predicted init when prediction diverges `> 3.0 m`), configurable `trn_cov_scale = 1.0`, finite/quaternion guards, and 2D Mahalanobis innovation gate (`max_trn_innovation_mahal = 5.0`).
2. `ugv_local_dem`: restricted `morph_close` to isolated interior pinholes (`iterations = 1`, `neighbors_count >= 5`) instead of 3-cell border dilation into shadowed valleys.
3. `ugv_trn`: median-shifted trimmed RMS likelihood (`robust_trim_fraction = 0.80`), `terrain_residual_sigma_m = 0.08`, `max_match_residual_m = 0.25`, `min_peak_quality = 0.60`.

## Generated Artifacts
- `01_ab_xy_trajectories.png`, `02_ab_error_vs_time.png`, `03_catastrophic_event_pipeline.png`, `04_ab_yaw_error.png`
- `05_campaign_rmse_comparison.png`, `06_holdout_xy_trajectories.png`, `07_holdout_error_vs_time.png`
- `08_confidence_calibration.png`, `09_stationary_duration_regression.png`, `10_timing_sim_age.png`
- `comparison_table.csv`, `metrics.json`, `resource_summary.json`, `confirmed_defects.md`

## Reproduction Commands
```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
colcon test --packages-select ugv_trn ugv_estimation ugv_local_dem
python3 -m pytest -q tools/sim_test_supervisor/test_task17_timestamps.py tools/sim_test_supervisor/test_watchdog.py tools/sim_test_supervisor/test_watchdog_v2.py tools/sim_test_supervisor/test_watchdog_v3.py
bash tools/sim_test_supervisor/run_task17_run.sh E_mixed_600s docs/validation/task17_trn_performance/runs/fixed_E_mixed_600s --capture-local-dem
bash tools/sim_test_supervisor/run_task17_matrix.sh fixed_F_mixed_repeat_600s:F_mixed_repeat_600s holdout_E_mixed_600s:E_holdout_mixed_600s holdout_F_wide_360s:F_wide_holdout_360s
python3 tools/sim_test_supervisor/task17_report.py
```

*Raw JSONL streams, LocalDEM arrays, and launch logs remain local under `runs/` (excluded from git).*
