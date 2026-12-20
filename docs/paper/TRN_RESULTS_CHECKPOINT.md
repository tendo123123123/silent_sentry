# Silent Sentry — TRN Results Checkpoint (Post Task 17)

**Updated:** 2026-12-21 · **Task 17 fixes:** `34d2726` · **Task 18 fixes:** `fd31b99`  
**Validation artifacts:** `docs/validation/task17_trn_performance/`, `docs/validation/task18_wide_area_trn/`

## Active Implementation (Supersedes Stale Manuscript Text)
- **Global map:** `synthetic_dem.bin` (`900×300`, `1.0 m/px`, `origin=(-450, -150)`, `global_dem_flip_y=true`).
- **Local DEM builder (`ugv_local_dem`):** Gaussian splatting + obstacle rejection + `morph_close(1)` limited to isolated interior pinholes (`neighbors_count >= 5`).
- **TRN (`ugv_trn`):** `N = 800` persistent particles; **median-shifted 80%-trimmed RMS height residual** (`robust_trim_fraction = 0.80`, `terrain_residual_sigma_m = 0.08 m`, `max_match_residual_m = 0.12 m`); shifted NCC `(ncc + 1) / 2` acts as a secondary gate (`min_peak_quality = 0.60`); anisotropic posterior eigen-gating (`max_posterior_lambda_major = 2.0`, `max_posterior_anisotropy = 5.0`); rejected observations restore prior weights without resampling.
- **Factor graph (`ugv_estimation`):** GTSAM iSAM2 consuming `/trn/global_correction` (`PoseWithCovarianceStamped`); `max_imu_preint_dt_s = 5.0 s` gap guard; `ahrs_yaw_sigma = 1e6` (roll/pitch gravity-anchored at `0.05 rad`, local non-mag yaw decoupled from `map`); `trn_cov_scale = 1.0`; SPD covariance check; 2D Mahalanobis innovation gate (`5.0`).
- **TF ownership:** `fuser_node` owns both `map→odom` and `odom→base_footprint`; `imu_filter_madgwick_node` runs with `publish_tf: False`.

## Key Verified Findings (11 Live Gazebo Runs, 2,520.2 Sim s)
1. **Catastrophic spike root cause resolved:** The recurring `~23–26 m` spike after `~62 s` pauses originated in unguarded IMU preintegration (`baseline_E_mixed_600s` `seq=107`: `imu_dt = 62.94 s`, `pim_->predict = 193.301 m`, `opt = 23.426 m`, while TRN error was `2.790 m`). With the `5.0 s` gap guard (`fixed_E_mixed_600s` `seq=101`: `imu_dt = 61.94 s`), `opt = 0.312 m` (`75×` lower).
2. **Calibration route A/B (`E_mixed_600s`, 600 s / ~102.5 m):** World-frame RMSE `2.8510 → 0.3817 m` (`-86.6%`), max `23.4393 → 0.8227 m` (`-96.5%`), final `3.3186 → 0.1013 m` (`-96.9%`), spawn-aligned RMSE `2.9255 → 0.2949 m` (beating `filt_odom` `0.3413 m`), `174/174` corrections accepted. Repeat `fixed_F_mixed_repeat_600s`: `0.4007 m` world / `0.2893 m` spawn / `0.0813 m` final (`176/176` accepted).
3. **Stationary-to-motion regression (`0, 15, 30, 60, 120 s`):** Zero spikes across all 5 runs (`max 0.750–0.822 m`, `spawn_rmse 0.169–0.371 m`).
4. **Wide-area held-out routes (`holdout_E_mixed_600s`, `holdout_F_wide_360s`):** **TRN did NOT beat filtered odometry** (`2.732 vs 1.717 m` and `1.832 vs 1.358 m` world-frame RMSE; both halted by Watchdog v3 on terrain snags at `252.9 s` and `237.3 s`). Failure analysis revealed:
   - **1D East–West dune-ridge aperture ambiguity** (`1 m` gradient `3.6×–9.1×` steeper along Y than X → `4–6 m` along-ridge slide with `res = 0.074–0.139 m`, `ncc ≈ 0.98`, `cov_xx` peaking at `6.25 m²`).
   - **Startup AHRS yaw-anchor offset** (`-2.8°` to `-4.1°` mean world-frame yaw error across all fixed runs).
   - **Terrain-snag wheel slip** pulling odometry and particles during physical immobilization.

## Task 18 Frozen Held-Out Results (`fd31b99`, `INCONCLUSIVE` / Major Robustness Gain)
- **Aperture-problem proof:** Median angle between weak terrain-gradient axis and posterior major uncertainty axis = `15.6°` (`7.9°` on `holdout_E`, `11.5°` on `holdout_F_wide`).
- **Held-out comparisons (zero parameter tuning after freeze):**
  - `H1_holdout_mixed_600s` (152.2 s snag halt): world RMSE `2.732 → 1.497 m` (`-45.2%`), max `6.260 → 2.705 m` (`-56.8%`), spawn `1.350 m` (beats `filt_odom` `1.431 m`).
  - `H2_holdout_wide_360s` (360.0 s, 130.94 m): world RMSE `1.832 → 1.391 m` (tied with `filt_odom` `1.383 m`), max `6.403 → 2.347 m` (`-63.3%`), yaw RMSE **`1.844°`** (beats `filt_odom` `2.832°` & T17 `3.766°`).
  - `H3_wide_loop_360s` (215.3 s snag halt): world RMSE **`1.542 m`** (beats `filt_odom` `1.737 m`), spawn **`1.392 m`**.
  - `H4_mixed_repeat_600s` (600.0 s, 102.41 m): world RMSE `0.409 m`, **final `0.0296 m`**, spawn **`0.308 m`** (beats `filt_odom` `0.333 m`), yaw RMSE `3.484° → 1.768°` (`-49.3%`).
- **Calibration (`cal_ridge_300s`, 300 s, 73.73 m):** world RMSE **`2.433 m`** (beats `filt_odom` `2.608 m`; `61` ambiguous ridge rejections).
- **Verdict:** **`INCONCLUSIVE`** — eliminates `6.4 m` ridge slides, cuts yaw RMSE by `~50%`, beats `/terramechanic_odom` by `2–3×` on wide routes, and beats `/odometry/filtered` on `3/4` spawn-aligned held-out runs (`1/4` world-frame + `1/4` tied within `8 mm`), but initial world-frame convergence delay and terrain snags remain.

## Publication Guidance
- Report the `E_mixed_600s` / `F_mixed_repeat_600s` improvement as **controlled A/B simulation results on the calibration route** and report Task 18 wide-area held-out metrics (including `H1`/`H3` snag halts and `INCONCLUSIVE` verdict) honestly alongside `/odometry/filtered` and `/terramechanic_odom`.
- Keep `docs/paper/CLAIM_EVIDENCE_MATRIX.md` aligned with the active code (`Trim80` residual, `max_imu_preint_dt_s = 5.0`, `trn_cov_scale = 1.0`).
