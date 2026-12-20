# Task 17 — Confirmed Defects & Root-Cause Evidence

All root causes below were verified directly from instrumented Gazebo Harmonic runs (`baseline_E_mixed_600s` at `e915559`/`791d865` vs `fixed_E_mixed_600s` & `fixed_F_mixed_repeat_600s` at `34d2726`) and offline analysis of `synthetic_dem.bin`.

## 1. Catastrophic `~23–26 m` Spike After Stationary Pauses (FIXED in `34d2726`)
- **Symptom:** Both Task 16 `E_mixed_600s` (`25.95 m`) and `F_mixed_repeat_600s` (`23.75 m`) and Task 17 `baseline_E_mixed_600s` (`23.44 m`) spiked immediately after the `~62 s` `stat_mid` pause (`t ≈ 342 s`).
- **Earliest failing layer:** **Factor graph IMU preintegration (`SE3FuserCore::add_global_correction`), NOT TRN.**
  - At `baseline_E_mixed_600s` `seq=107` (`t = 342.76 s`, `imu_dt = 62.94 s`, `6,294` samples): TRN correction error was **`2.790 m`**, `pim_->predict` exploded to **`193.301 m`** (`pred_vx = +6.344 m/s`), and iSAM2 optimized `X(107)` to **`23.426 m`** (`opt_vx = -2.157 m/s`).
  - At `seq=2` (`imu_dt = 76.58 s`), `pim_->predict` hit **`56.829 m`** while TRN error was `0.144 m`.
  - Even during `10–12 s` stop-start bursts (`seq=115, 121`), `pim_->predict` reached `14.5–14.7 m`.
- **Fix:** Added `max_imu_preint_dt_s = 5.0` guard in `se3_fuser_core.cpp` (skips diverged `ImuFactor`, anchors `V(next)` softly with `σ = 0.5 m/s`, initializes `X(next)` from `current_pose_.compose(wheel_delta)` if gap > `5.0 s` or prediction diverges `> 3.0 m`). Added configurable `trn_cov_scale = 1.0`, finite/quaternion guards, and 2D Mahalanobis innovation gate (`max_trn_innovation_mahal = 5.0`) in `fuser_node.cpp`.
- **Verified result:** At `fixed_E_mixed_600s` `seq=101` (`imu_dt = 61.94 s`), `pim_->predict` still hit `116.656 m`, **and the guard completely isolated it**: `opt_err = 0.312 m` (`75×` lower than baseline `23.426 m`).

## 2. `LocalDEM` Border Extrapolation Into Shadowed Valleys (FIXED in `34d2726`)
- **Symptom:** Even at `t = 0.0 s` (zero motion), `LocalDEM` disagreed with `synthetic_dem.bin` by `+0.35` to `+0.69 m` along shadowed valley cells (`r01–r04`), and `+2.78 m` near obstacles/ridges at `t = 85.0 s`.
- **Root cause:** `dem_builder_core.cpp` called `morph_close(out_grid, 3)` with `if (neighbors_count >= 1)`, bleeding dune-crest elevations 3 meters outward into unobserved shadowed cells.
- **Fix:** Restricted `morph_close` to isolated interior pinholes (`iterations = 1`, `neighbors_count >= 5`).

## 3. Outlier-Sensitive L2 Terrain Residual Likelihood (FIXED in `34d2726`)
- **Symptom:** Baseline `E_mixed_600s` carried a persistent `~2.8 m` bias (`TRN` accepted `177/177` with `mode_mass = 0.60–0.70`, `sel_res = 0.12–0.57 m`).
- **Offline counterfactual proof (25 real `baseline_E_mixed_600s` `LocalDEM` snapshots, 3-DoF `±6 m, ±6°`):**
  - `L2_RMS`: **`5.58 m` XY RMSE** (`5.82°` yaw RMSE)
  - `MAD_med`: **`0.66 m` XY RMSE** (`1.70°` yaw RMSE)
  - **`Trim80_RMS`**: **`0.62 m` XY RMSE** (`2.08°` yaw RMSE)
- **Calibration curve (from `baseline_E_mixed_600s` only):** True-pose `Trim80_RMS` mean `0.0722 m` (max `0.0915 m`); `2 m`: `0.1307 m`; `4 m`: `0.2052 m`; `6 m`: `0.2685 m`.
- **Fix:** Added configurable median-shifted trimmed RMS (`robust_trim_fraction = 0.80`) in `trn_core.cpp` and calibrated `trn_slam.yaml` (`terrain_residual_sigma_m = 0.08`, `max_match_residual_m = 0.25`, `min_peak_quality = 0.60`).
- **Verified A/B result on `E_mixed_600s` (identical 600 s profile, ~102.5 m GT):**
  - Map world-frame RMSE: `2.8510 m → 0.3817 m` (`-86.6%`)
  - Map world-frame max: `23.4393 m → 0.8227 m` (`-96.5%`)
  - Map world-frame final: `3.3186 m → 0.1013 m` (`-96.9%`)
  - Map spawn-aligned RMSE: `2.9255 m → 0.2949 m` (`-89.9%`, beats `filt_odom` `0.3413 m`)
  - Repeated cleanly in `fixed_F_mixed_repeat_600s`: `map_world = 0.4007 m`, `map_spawn = 0.2893 m`, `final = 0.0813 m`.

## 4. Remaining Unfixed Defects Identified on Held-Out Wide-Area Runs
1. **1D Dune-Ridge Aperture Ambiguity (`holdout_E_mixed_600s`, `holdout_F_wide_360s`):**
   - `thar_desert` dunes are predominantly East–West ridges (`1 m` elevation gradient is **`3.6×–9.1×` steeper along Y than X**).
   - At `holdout_E` `(-2.0, 17.7)`, shifting `+4 m` along X changes patch RMS by only `0.13 m`. TRN slid `4–6 m` along X (`res = 0.074–0.139 m`, `ncc = 0.98`, `cov_xx` peaked at `6.25 m²`, `ess = 0.14`) and then resampled around the wrong ridge position.
   - Circular `mode_radius_m = 3.0` does not detect anisotropic ridge ambiguity (`cov_xx >> cov_yy`), and `fuser_node` accepted the `cov_xx = 6.25 m²` update without an anisotropic uncertainty gate.
2. **Startup Yaw Anchor Tug-of-War (`-3.4°` constant offset):**
   - `alpha` spawns at world yaw `+4.454°`, while `fuser_node` zeroes initial yaw (`ahrs_yaw_offset_`) and feeds a `0.05 rad` (`2.86°`) AHRS yaw prior aligned to `0.0°` on every correction.
   - All four fixed runs exhibit a steady `map_yaw_world_mean_deg` of `-2.82°` to `-3.46°`, inflating `map_world` error relative to `map_spawn` (`0.382` vs `0.295 m` on `E`; `0.401` vs `0.289 m` on `F_repeat`).
3. **Unbounded iSAM2 Growth & Planar `LocalDEM` Z:**
   - `fuser_node` RSS grows monotonically with keyframe count (`+19` to `+31 MiB` over `112–176` keyframes; no fixed-lag smoother).
   - `fuser_node` propagates `pure_odom_to_base_` with `z = 0.0` (compensated partially by TRN's per-patch vertical offset).
4. **Terrain Snags & Wheel-Slip Coupling:**
   - `holdout_E` (`252.9 s`) and `holdout_F_wide` (`237.3 s`) were safely halted by Watchdog v3 (`oscillating_no_progress`). In `holdout_F_wide` at `t = 233–237 s`, wheel spinning pushed `odom` forward while GT stayed pinned at `(-9.7, -11.9)`, pulling TRN `6.40 m` off-position in 4 s.
   - `fixed_F_mixed_repeat_600s` reported `stop_verification_timeout` because passive `fr` wheel velocity lingered at `-0.365 rad/s` on the sloped patch during `stat_end`.
5. **100 Hz Gazebo `/clock` Quantization:**
   - `recv_sim_ns - src_ns` is quantized to multiples of `10 ms` (`step_size = 0.01 s`), producing mostly `0.0 ms` (occasional `10–30 ms`) simulation-clock ages.
