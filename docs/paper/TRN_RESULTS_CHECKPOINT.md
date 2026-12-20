# Silent Sentry — TRN Results Checkpoint (Post Task 17)

**Updated:** 2026-12-20 · **Code baseline:** `e915559` · **Fixes:** `34d2726`  
**Validation artifacts:** `docs/validation/task17_trn_performance/`

## Active Implementation (Supersedes Stale Manuscript Text)
- **Global map:** `synthetic_dem.bin` (`900×300`, `1.0 m/px`, `origin=(-450, -150)`, `global_dem_flip_y=true`).
- **Local DEM builder (`ugv_local_dem`):** Gaussian splatting + obstacle rejection + `morph_close(1)` limited to isolated interior pinholes (`neighbors_count >= 5`).
- **TRN (`ugv_trn`):** `N = 800` persistent particles; **median-shifted 80%-trimmed RMS height residual** (`robust_trim_fraction = 0.80`, `terrain_residual_sigma_m = 0.08 m`, `max_match_residual_m = 0.25 m`); shifted NCC `(ncc + 1) / 2` acts as a secondary gate (`min_peak_quality = 0.60`), NOT the particle likelihood; `mode_radius_m = 3.0 m`, `min_mode_mass = 0.55`.
- **Factor graph (`ugv_estimation`):** GTSAM iSAM2 consuming `/trn/global_correction` (`PoseWithCovarianceStamped`); `max_imu_preint_dt_s = 5.0 s` gap guard skipping diverged `ImuFactor` across long pauses; `trn_cov_scale = 1.0` (replacing hardcoded `0.1`); covariance-aware 2D Mahalanobis innovation gate (`max_trn_innovation_mahal = 5.0`).
- **TF ownership:** `fuser_node` owns both `map→odom` and `odom→base_footprint`; `imu_filter_madgwick_node` runs with `publish_tf: False`.

## Key Verified Findings (11 Live Gazebo Runs, 2,520.2 Sim s)
1. **Catastrophic spike root cause resolved:** The recurring `~23–26 m` spike after `~62 s` pauses originated in unguarded IMU preintegration (`baseline_E_mixed_600s` `seq=107`: `imu_dt = 62.94 s`, `pim_->predict = 193.301 m`, `opt = 23.426 m`, while TRN error was `2.790 m`). With the `5.0 s` gap guard (`fixed_E_mixed_600s` `seq=101`: `imu_dt = 61.94 s`), `opt = 0.312 m` (`75×` lower).
2. **Calibration route A/B (`E_mixed_600s`, 600 s / ~102.5 m):** World-frame RMSE `2.8510 → 0.3817 m` (`-86.6%`), max `23.4393 → 0.8227 m` (`-96.5%`), final `3.3186 → 0.1013 m` (`-96.9%`), spawn-aligned RMSE `2.9255 → 0.2949 m` (beating `filt_odom` `0.3413 m`), `174/174` corrections accepted. Repeat `fixed_F_mixed_repeat_600s`: `0.4007 m` world / `0.2893 m` spawn / `0.0813 m` final (`176/176` accepted).
3. **Stationary-to-motion regression (`0, 15, 30, 60, 120 s`):** Zero spikes across all 5 runs (`max 0.750–0.822 m`, `spawn_rmse 0.169–0.371 m`).
4. **Wide-area held-out routes (`holdout_E_mixed_600s`, `holdout_F_wide_360s`):** **TRN did NOT beat filtered odometry** (`2.732 vs 1.717 m` and `1.832 vs 1.358 m` world-frame RMSE; both halted by Watchdog v3 on terrain snags at `252.9 s` and `237.3 s`). Failure analysis revealed:
   - **1D East–West dune-ridge aperture ambiguity** (`1 m` gradient `3.6×–9.1×` steeper along Y than X → `4–6 m` along-ridge slide with `res = 0.074–0.139 m`, `ncc ≈ 0.98`, `cov_xx` peaking at `6.25 m²`).
   - **Startup AHRS yaw-anchor offset** (`-2.8°` to `-4.1°` mean world-frame yaw error across all fixed runs).
   - **Terrain-snag wheel slip** pulling odometry and particles during physical immobilization.

## Publication Guidance
- Report the `E_mixed_600s` / `F_mixed_repeat_600s` improvement as **controlled A/B simulation results on the calibration route** — do NOT generalize them to arbitrary wide-area terrain until anisotropic ridge-ambiguity gating, startup yaw-frame alignment, and fixed-lag smoothing are validated on held-out unobstructed runs.
- Keep `docs/paper/CLAIM_EVIDENCE_MATRIX.md` aligned with the active code (`Trim80` residual, `max_imu_preint_dt_s = 5.0`, `trn_cov_scale = 1.0`).
