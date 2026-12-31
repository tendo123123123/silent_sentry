# Task 19 — Confirmed Defects and Status

1. **Task 18 H2 evaluation frame-alignment mismatch (`CONFIRMED`, fixed in `task19_audit.py` & `task19_report.py`)**
   - `task18_report.py` compared `map` (world coordinates) against `gt_s` (spawn-aligned, `+4.4538°`).
   - At `max_disp = 31.002 m`, theoretical rotation separation is `2.409 m`.
   - True `H2` metrics: `filt_se2 = 1.3830 m`, `map_world = 1.3912 m`, `map_buggy_mixed = 2.1948 m`, `map_indep_se2 = 2.1470 m` (locks `-4.34°` initial yaw offset), `map_pos_only = 1.3621 m`.

2. **GTSAM `PriorFactor<Pose3>` covariance tangent-frame bug (`CONFIRMED & FIXED`, commit `1fa3bfa`)**
   - `TRNCore` publishes planar XY covariance in **world/map** frame, while `gtsam::PriorFactor<Pose3>` evaluates `Logmap(trn_pose.between(X))` in the **prior's local (body)** frame.
   - At `+35°` robot heading with world-X `16:0.04` covariance, the unrotated prior gave `|p_tight.y()| = 1.329 m` instead of `>1.5 m`.
   - Fixed in `src/2_ugv_fleet_brain/ugv_estimation/src/se3_fuser_core.cpp` by rotating translation and cross-covariance blocks by `R_trn^T`. Verified at `0°`, `35°`, and `90°` in `FuserAnisotropic.NonZeroRobotHeadingPreservesRotatedCovarianceTransformation`.

3. **Moving IMU-gap wrongly assumed zero velocity (`CONFIRMED & FIXED`, commit `1fa3bfa`)**
   - In Task 18, `12/12` (`cal_E`), `9/9` (`H2`), `12/12` (`H4`), and `2/3` (`H3`) gap-guarded keyframes (`imu_dt > 5.0 s`) had `wheel_delta > 0.2 m`, yet the fuser added a `v = 0.0` prior.
   - Fixed in `se3_fuser_core.cpp` by injecting map-rotated average wheel velocity (`wheel_avg_vel_map`) when `|wheel_vx| > 0.05 m/s`. Verified in live Gazebo (`T19_E: 8/12`, `T19_H2: 2/4`, `T19_fresh_N: 4/6`, `T19_fresh_W: 1/2` used `gap_wvel = true`).

4. **Terrain-OFF IMU-gap rank deficiency (`CONFIRMED & FIXED` for ablation branch)**
   - Unpatched `ablation_off_E_mixed_600s` (`x10`) and `ablation_off_H2_wide_360s` (`x16`) crashed `fuser_node` with `gtsam::IndeterminantLinearSystemException` (`exit code -6`).
   - Root cause: `evaluate_slip_gate` sets Y/Z/yaw sigmas to `1e6` and `ahrs_yaw_sigma = 1e6`; when `imu_gap` skips `ImuFactor` and `enable_trn_factors = false`, `X(next_idx)` becomes rank-deficient.
   - Preserved both crash logs as evidence. Fixed `se3_fuser_core.cpp` on `imu_gap_too_long && !config_.enable_trn_factors` to apply finite kinematic continuity sigmas `(yaw=0.15, y=0.25, z=0.25)` and verified with unit test + stabilized Gazebo runs.

5. **Overlapping particle mode diagnostics (`CONFIRMED & FIXED`, commit `1fa3bfa`)**
   - Legacy `mode_mass + mode2_mass > 1.01` occurred on `229/262` archived Task 18 observations and `611/616` live Task 18 accepted observations.
   - Added mutually exclusive partition `dom_mode_mass_excl + sec_mode_mass_excl + unassigned_mode_mass == 1.0` in `trn_core.cpp` (verified `<= 1e-4` rounding error in all live Task 19 runs).

6. **MAP-only scoring vs published weighted-mean pose (`CONFIRMED — diagnostic added`, commit `1fa3bfa`)**
   - Terrain residual/NCC gating evaluates the MAP particle (`sel_res`, `sel_ncc`), not the published weighted mean.
   - Added `mean_pose_residual_m` (`mean_res`) and `mean_pose_ncc` (`mean_ncc`) diagnostics.
   - In live Task 19 runs, `mean_res > 0.12 m` occurred `0/172` (`T19_E`), `4/86` (`T19_H2`), `4/130` (`T19_fresh_N`), `0/69` (`T19_fresh_W`).

7. **Raw vs post-floor covariance eigenvalues (`CONFIRMED — diagnostic added`, commit `1fa3bfa`)**
   - `TRNCore` applies a `0.04 m²` floor on published planar variances after gating on raw eigenvalues.
   - Added `lam_major_pub`, `lam_minor_pub`, `anisotropy_pub` to `/trn/eval_diag`.

8. **Undamped passive front wheel joints causing `stop_verification_timeout` (`CONFIRMED — unfixed in URDF to preserve physics parity`)**
   - `base_front_left_wheel_joint` and `base_front_right_wheel_joint` in `src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro` are unactuated continuous joints with no `<dynamics damping friction/>`.
   - Responsible for 4/4 `stop_verification_timeout` events: `T18:H3` (`fl=2.219 rad/s`, `fr=-0.001`), `T19_H2` (`fr=5.355 rad/s`), `T19_fresh_N` (`fl=-2.200 rad/s` while `bl=br=fr=0.000`!), `T19_fresh_W` (`fr=2.482 rad/s`).

9. **Non-independent consecutive `LocalDEM` observations (`CONFIRMED — open architectural limitation`)**
   - Real `20×20` `LocalDEM` snapshots overlap by mean `99.83%` (`cal_E_mixed_600s`, `n=1207`) and `99.70%` (`cal_ridge_300s`, `n=608`), causing correlated repeated corrections and overconfident NEES on wide-area routes (`H1/H2/H3` mean NEES `4.45–5.77`).

10. **Statistics terminology (`CONFIRMED — corrected`)**
    - Previous Task 18 notes mixed pre-update innovation (`NIS`, `0.003–0.136`) with offline ground-truth `NEES` (`1.28–5.77`). Separated cleanly in Task 19 CSVs/plots.
