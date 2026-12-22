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
- Keep `docs/paper/CLAIM_EVIDENCE_MATRIX.md` aligned with the active code (`Trim80` residual, `max_imu_preint_dt_s = 5.0`, `trn_cov_scale = 1.0`, body-frame TRN covariance rotation, moving-gap wheel-velocity anchor).

## Task 19 Long-Distance Validation, Ablation & Frame Fixes (`1fa3bfa`, **`PARTIALLY SUPPORTED`**)
**Artifacts:** `docs/validation/task19_long_distance_trn/` (32 PNGs + CSV/JSON/MD summaries)
- **Four confirmed defects fixed/isolated:**
  1. Task 18 `H2` mixed-frame bug (`map` world vs `gt_s` spawn `+4.45°`, `2.409 m` max separation at `31.0 m`): true `H2` `map_world = 1.3912 m`, `filt_se2 = 1.3830 m`, `map_buggy_mixed = 2.1948 m`, `map_indep_se2 = 2.1470 m`.
  2. **GTSAM `PriorFactor<Pose3>` body-frame covariance rotation bug** (`R_trn^T C_world R_trn` in `se3_fuser_core.cpp`): verified across `0°/35°/90°`.
  3. **Moving IMU-gap zero-velocity assumption** replaced with map-rotated wheel velocity (`gap_wvel = true`: `8/12` `T19_E`, `2/4` `T19_H2`, `4/6` `T19_fresh_N`, `1/2` `T19_fresh_W`).
  4. **Mutually exclusive mode partition** (`dom_m_ex + sec_m_ex + un_m_ex == 1.0`), replacing legacy overlapping sums (`611/616 > 1.01` in T18); plus `mean_res` / `mean_ncc` and post-floor `lam_*_pub` diagnostics.
- **Terrain-OFF crash & stabilized ablation:** Unpatched `enable_trn_factors=false` crashed `fuser_node` (`IndeterminantLinearSystemException` at `x10`/`x16`). With finite continuity sigmas on `imu_gap_too_long && !enable_trn_factors`:
  - `E_mixed_600s` (600 s vs 600 s): `map_world` **`3.4362 → 0.4030 m` (`-88.3%`)**, final `3.9600 → 0.1242 m`, `RPE-10m` `1.0739 → 0.2988 m`.
  - `H2_wide_360s` (360 s OFF vs 233.2 s snag-halted ON): `map_world` **`5.6094 → 1.0540 m` (`-81.2%`)**, final `4.9893 → 0.2266 m`, `RPE-10m` `1.8471 → 1.1290 m`.
- **Fresh unseen holdouts:** `T19_fresh_north_360s` (360 s, `111.0 m`, `27.6 m` disp): `map_world = 1.5718 vs 1.6242 m` (`filt_se2`), but `RPE-10m = 1.2660 vs 0.8476 m` (`mean_res > 0.12 m` leaked 4×, incl. `-8.4°` yaw dip at `t=254 s`). `T19_fresh_west_wide_420s` (165.3 s snag halt, `35.8 m` disp): `map_world = 1.8148 vs 2.2659 m` (`-19.9%`), `RPE-10m = 0.7996 vs 0.8671 m` (`-7.8%`).
- **Remaining limitations:** Consecutive `20×20` `LocalDEM` overlap `~99.4–99.8%`, `mean_res` not yet gated, passive front wheels undamped in `bot.urdf.xacro` (4/4 `stop_verification_timeout` cases), and terrain snags on wide routes.

## Task 20 Decoupling, Paired Replay & Extended Validation (`b8d3893`, `c5aefdd`, `f7bb236`, **`PARTIALLY SUPPORTED`**)
**Artifacts:** `docs/validation/task20_localization_validation/` (36 PNGs + CSV/JSON/MD summaries)
- **Evaluation fixes:** Exact distance-sampled `SE(2) RPE` (`5, 10, 20, 50 m`, rigid-transform invariant); canonical `gt_at_recv` event table reconciling T18 `H2` (`33/22/33.64 s` vs legacy nearest-sample `32/23/57.94 s`); frame-consistent World and SE(2)-start plots; reconciled `LocalDEM` Dice (`99.83%/99.70%`) vs IoU (`99.67%/99.40%`) vs footprint IoU (`98.99%/98.46%/98.09%`).
- **Architectural & simulation fixes:**
  1. Independent `2.0 s` local-only keyframe cadence + shared continuity sigmas (`y=0.50, yaw=0.25, z=0.50`) — dropped `T20:off_E` from **`3.4362 → 0.4908 m`** (`-85.7%`).
  2. Fresh terminal wheel velocity (stale timeout `0.5 s`) verified across 8 C++ scenarios.
  3. Passive front-wheel `<dynamics damping="0.15" friction="0.10"/>` — **`6/6 (100%)` Task 20 Gazebo runs achieved `verified_stopped` (`0.00000–0.00014 rad/s`)**.
- **Deterministic paired replays (identical recorded streams, `ROS_DOMAIN_ID=77`):**
  - `E_mixed_600s` (`101.9 m`, `6.0 m` disp): `trn_off 0.458` / `no_trn_pub 0.477` → **`trn_on 0.409 m`** (`-10.7% to -14.3%`). Live `T20:on_E = 0.395 m`.
  - `fresh_N` (`58.2 m`, `27.3 m` disp): `trn_off 2.658` / `no_trn_pub 2.684` → **`trn_on 1.272 m`** (`-52.2% to -52.6%`). Live `1.266 m` vs `filt_se2 2.042 m`.
  - `ext_nw` (**completed `480.0 s`, `149.2 m`, `65.3 m` disp**): `trn_off 4.851` / `no_trn_pub 5.160` → **`trn_on 1.787 m`** (`-63.2% to -65.4%`). Live `1.810 m` vs `filt_se2 3.627 m` (`-50.1%`).
- **New confirmed failure mode (resolved in Task 21):** `T20_holdout_ne_420s` (`4.597 m` RMSE) exposed slope-gravity false-slip (`pitch > ~8.7°` triggers `slip=T` while stationary, inflating wheel sigma `25×`) followed by permanent Mahalanobis lockout (`57/57` valid TRN updates rejected because `dist_since_kf` resets on every `2.0 s` local keyframe).

## Task 21 Slope-Robust Slip Gate, Event Identity, Deterministic C++ Replay & Provenance (`adce828`, `85c5820`, `10502aa`, `c52c1d8`, `61fbb5d`, **`PARTIALLY SUPPORTED`**)
**Artifacts:** `docs/validation/task21_slope_and_localization/` (40 PNGs + 23 CSV/JSON/MD deliverables)
- **P0 canonical event identity:** Single unique `corr_pub_ns` in `trn_node.cpp` + strict TRN-only matching in `eval_se2.py` achieved **`669 / 669` (`100.00%`) `exact_pub_stamp`** across all 6 valid TRN-enabled Task 21 runs (`0` missing, `0` false joins, `0` unmatched).
- **Slope-gravity slip fix + TRN gap distance accumulation:** Gravity removal ONLY inside `accel_accum_` (raw specific force preserved in GTSAM preint) + `odom_at_last_trn_kf_` dropped live **`T21:ho_ne` `4.5973 → 1.3010 m` (`-71.7%`)**, max `6.9519 → 2.0829 m`, final `6.0987 → 0.9196 m`, TRN factors **`61 → 123`**, lockouts **`57 → 0`**, false slips **`0`** across all live runs.
- **Bit-for-bit deterministic C++ replay (`fuser_replay_cli`):** Common-time 10 Hz world RMSE (`trn_on ×3` identical SHA-256; `trn_off == no_trn_pub` identical SHA-256): `E_mixed` **`0.4693 → 0.3947 m` (`-15.9%`)**; `fresh_N` **`2.7140 → 1.2673 m` (`-53.3%`, slips `3→0`)**; `ext_nw` **`4.9084 → 1.7931 m` (`-63.5%`, slips `31→2` `trn_on`, `22→0` `trn_off`)**.
- **Extended & fresh live Gazebo runs (`launch_visualizer:=false` saves `107.5%` CPU):**
  - `T21:on_E` (`600.01 s`, completed): **`0.3827 m`** (`final 0.1323 m`, `DEM reuse 0.91%`).
  - `T21:ext_nw` (`480.01 s`, completed, `149.48 m / 65.16 m` disp): **`1.5789 m`** vs `filt_se2 3.0895 m` (**`-48.9%`**, `DEM reuse 7.37%`).
  - `T21:rep_ext_nw` (`480.03 s`, completed, `149.08 m / 65.12 m` disp): **`1.8175 m`** vs `filt_se2 3.2914 m` (**`-44.8%`**, `DEM reuse 7.86%`).
  - `T21:fresh_nw_ext` (`171.49 s`, snag halt, `53.94 m / 42.36 m` disp): **`2.1704 m`** vs `filt_se2 2.3492 m` (**`-7.6%`**).
  - `T21:fresh_sw` (`309.60 s`, snag halt + stop timeout): honest terrain-unavailability case (`17` accepts, `200` qual/res + `71` ambig rejections, `1.8640 vs 1.5500 m`, `+20.3%`).
- **Task 19 `mean_res > 0.12 m` reconciliation:** `T19:fresh_N` `t=125.14 s` had `pub_pre = 1.393 m` (matches Fig 17), whereas Task 20 misreported the stale `15.65 s` `prev_opt` keyframe (`6.627 m`).
- **Regression tests:** `197` unique tests (`204` reported), `0` failures (`ROS_DOMAIN_ID=99` for `bot_navigation`).

## Task 22 Rolling DEM Geometry, Provenance, Reason Flags & Stop Verification (`1a3a234`, `c21e062`, `33fa14e`, **`PARTIALLY SUPPORTED`**)
**Artifacts:** `docs/validation/task22_dem_geometry_and_matching/` (44 PNGs + 19 CSV/JSON/MD deliverables)
- **P0 stop verification:** `watchdog_v3.py` now requires sustained final stationary streaks independently for wheels and chassis (`28/28` tests). Live P0 probe on the `25°` pitch / `-9°` roll `fresh_sw` slope reproduced passive downhill sliding (`FR=+3.49 rad/s` spinning freely while driven rear wheels locked at `BL=BR=0.00 rad/s`). All `11/11` clean Task 22 Gazebo runs achieved `verified_stopped`.
- **P1 rolling `LocalDEM` vertical registration & height-gate order:** Replacing constant `z=0` with local pitch-integrated elevation (`dz=-ds*sin(pitch)`, zero GT, zero global jumps) and moving gravity alignment before height-gating (`[-3,+3]`, `d=10 m`) cut real Gazebo `ho_n2_slope` `trim80` from `0.4810→0.1344 m` (`-72.1%`, within `3.8 mm` of GT-Z upper bound `0.1306 m`) and eliminated `qres` rejections on `ho_ne`, `ho_n2`, `fresh_sw`, `E_mixed`, `unseen_n_arc`, and `unseen_nw_serp` (`440→0`) without loosening any TRN gate.
- **P2 true measurement provenance (O(1) 256-bit bitset):** Actual `weighted_hist_frac` is **`97.4–97.5%`** (`96.2–99.8%` mixed cells, `185–199` unique scans/cell vs `96k–114k` voxel-point hits), adding only `~3%` CPU and `~7 MiB` RSS vs `std::vector` (`+61%` CPU / `+95 MiB`).
- **Live Gazebo results (11 clean runs, zero orphan processes):**
  - `T22_dev_ext_nw_480s` (`149.2 m`, completed): **`1.1188 m`** vs `T21` `1.5789 m` (**`-29.1%`**) and `filt_se2` `2.9646 m` (**`-62.3%`**).
  - `T22_rep_ext_nw_480s` (`149.4 m`, completed): **`1.0885 m`** vs `T21` `1.8175 m` (**`-40.1%`**) and `filt_se2` `2.6350 m` (**`-58.7%`**).
  - `T22_dev_ho_ne_420s` (`131.9 m`, completed): **`1.0612 m`** vs `T21` `1.3010 m` (`-18.4%`) and `T20` `4.5973 m` (**`-76.9%`**).
  - `T22_dev_ho_n2_360s` (`97.0 m`, snag halt): **`1.3623 m`** vs `T20` `2.6368 m` (**`-48.3%`**) and `filt_se2` `2.2614 m` (**`-39.8%`**).
  - **Frozen unseen routes (`3/3` beat `filt_se2`):** `unseen_n_arc_420s` (completed, `129.8 m`) **`1.1622 vs 1.8318 m` (`-36.6%`)**; `unseen_nw_serp_480s` (`370.4 s`, `120.9 m`) **`1.2819 vs 2.2274 m` (`-42.4%`)**; `unseen_ne_long_540s` (`330.5 s`, **`88.0 m` disp**) **`1.1898 vs 3.7468 m` (`-68.2%`)**.
  - **Honest trade-off / open items:** `E_mixed_600s` `0.3827→0.5852 m` (`fin 0.1676 m`, `max_min_res 0.0601→0.0341 m`); `fresh_sw` remains ridge-ambiguous (`93` `anisotropy_failure`); NEES lag-1 autocorr `+0.89–+0.99`; 4/11 halted on terrain snags.
- **Regression tests:** **`218` unique tests (`+21` vs T21), `0` failures, `0` skipped (`ROS_DOMAIN_ID=99`).** *(Note: Task 23 XML audit confirmed `2` `bot_navigation` CTest wrappers were included; true Task 22 unique count is `216`.)*

## Task 23 Independent Audit, Vertical Contract, True Paired Replay & Closed-Loop Nav2 Smoke (`PARTIALLY SUPPORTED`)
**Artifacts:** `docs/validation/task23_vertical_consistency_and_global_fusion/` (44 PNGs + compact CSV/JSON/MD deliverables)
- **Independent raw-data audit (Findings A–K):** All confirmed directly from raw JSONL/XML/NPZ — `7/9` T22 world RMSE, `0/9` exact 5/10 m RPE, `0/9` indep. start-aligned, `3/9` exact 50 m RPE; T22 `paired_ablation_results.csv` used T21 streams; `off_E` had `180` pub / `0` graph factors; `fig11`==`fig12` (both `idx=81`); `fig43` mixed `0.01 ms` skipped ticks with real **`35.9–40.0 ms`** p50 matching; true T22 unique tests = `216`.
- **Vertical coordinate contract (P0):** Proven `trn_core.cpp:855` outputs `mean_z_offset = median(G-L)` (datum error, `[+0.04, +0.27] m` on `ho_n2`), NOT robot elevation (`3.39 m` span). Added `use_trn_z_prior` / `use_trn_yaw_prior` + versioned `localization_profile` (`legacy_t21`/`task22`/`task23`) + explicit 256-bit provenance overflow flags.
- **Production C++ DEM ablation (`dem_replay_cli`):** `A_T21` `0.4885` → `B_zloc_only` `0.2409` → `F_T22_prod_200` `0.1530` (`F_max20`: `0.1278`, post-teleport `F`: `0.1466 m`, `ncc=0.9898`). Raw `ho_n2_slope` `fig07` `+1.063 m` jump proven to be a `set_pose` teleport (`i=1→2`, `vx=0`).
- **True Task 22 paired replay (`9×6`, `3×` SHA-256 identical `86ddecab305cb3a5`):** TRN ON beats common-KF OFF on **`8/9`** streams (`-8.2%` to `-77.4%`; `E_mixed`: `0.584` vs `0.388 m`). Dropping Z (`use_trn_z=0`) lets steep `ho_n2` Z drift (`0.61→1.52 m`, XY `1.363→1.609 m`).
- **Dependence & posterior policy (`n=1,263`):** Signed observation error lag-1 autocorr `0.94–0.997` (`N_eff ≈ 0.4–4.8` on wide routes); 95% 2D χ²₂ coverage `57–83%`. Weighted Mean (`1.0003 m`, `12` `≥2 m`) beats MAP (`0.9545 m`, `28` `≥2 m`, max `3.99 m`) on outlier safety.
- **Live Task 23 (`5/5 verified_stopped`, `bad: {}`) & Nav2 smoke:** Completed `T23_dev_ext_nw_480s` hit **`1.0373 m`** (`-62.6%` vs `filt_se2`); partial unseen NW runs beat `filt_se2` (`-46.2%`, `-43.1%`). Closed-loop Nav2+TRN smoke **`succeeded` in `22.53 s` (`0.8207 m` phys err, `0.0 rad/s` stop, `0` TF conflicts)**; flagged dual `/cmd_vel` publishers (`/behavior_server` + `/velocity_smoother`).
- **Unique tests:** **`224 / 224` passed** (`64` unique C++ GTests + `160` unique pytest; `7` CTest wrappers excluded).

## Task 24 Integrated Navigation, Single `/cmd_vel` Authority & SE(3) Vertical-State Consistency (`1ca524c`, **`PARTIALLY SUPPORTED`**)
**Artifacts:** `docs/validation/task24_integrated_navigation_and_vertical_state/` (22 non-empty PNGs + compact CSV/JSON/MD deliverables)
- **Single `/cmd_vel` authority & closed-loop supervisor:** Remapped `behavior_server` `('cmd_vel', 'cmd_vel_nav')` in `nav2_trn.launch.py` and replaced smoke script with read-only `nav_supervisor.py`. **`11 / 11`** closed-loop runs (`A1–A6`, `B1–B2`, `C1–C3`) recorded `publishers=["/velocity_smoother"]`, `authority_violation_count=0`, `tf_multi_parent_conflicts={}`.
- **Closed-loop Nav2 & SBLP:** Direct + sequential goals (`A1–A5`, `B1–B2`): **`11 / 11` `succeeded` (`100%`)**, **`10 / 11` ≤ `2.0 m` physical** (`B2:G2 = 2.0074 m`, mean `1.1969 m`), **`8 / 8` `verified_stopped`** (`sup_zero=False`). Mid-goal cancel (`A6`): `canceled` at `10.0 s`, stopped in `0.41 s` (`0.0 rad/s`). Seeded SBLP (`C1–C3`, `seed=42, 101, 2026`): `2` terrain-gated Lévy waypoints each (`6` total); `verify_sustained_stop()` honestly flagged `wheel_not_sustained` after `CancelGoal` because `sblp_goal_generator` re-dispatched WP #2 on its next `1.0 s` tick.
- **SE(3) RP-alignment breakthrough (`align_trn_rp_to_ahrs=true` + `use_trn_z_prior=false`, `localization_profile:=task24`):** Offline replay across all 9 T22 streams cut Z RMSE on **`7/9`** streams (`-28%` to `-84%`; `ho_n2`: **`1.5200 → 0.2412 m`**, XY **`1.6085 → 1.3851 m`**). Verified live in **`T24_dev_ext_nw_480s`** (`completed`, `480.02 s`, `verified_stopped`, `resid=3.23e-10 rad/s`, `bad: {}`): XY **`1.0738 m`** (`-61.9%` vs `filt_se2 2.8156 m`), live keyframe **`opt_xyzy[2]` Z RMSE `0.6290 m`** (`-41.2%` vs T22 `1.0705 m`, `-26.2%` vs T23 `0.8520 m`, matching offline `0.6174 m` within `1.16 cm`).
- **Sensor-only `LocalDEM` equivalence (`0` GT):** `180` `/scan/points` scans vs live `/elevation_map/local_dem` yielded **`mask_iou=1.0000`**, **`mean_abs_diff=0.00055 m`**, **`max_abs_diff=0.00132 m`**.
- **Unique tests:** **`230 / 230` passed** (`65` unique C++ GTests + `165` unique pytest; `7` CTest wrappers excluded; `0` failed, `0` skipped, `ROS_DOMAIN_ID=99`).

## Task 25 Integrated SBLP+APF Validation, Session Termination & Stop Hardening (`218c5c9`, **`PARTIALLY SUPPORTED`**)
**Artifacts:** `docs/validation/task25_integrated_sblp_apf_validation/` (25 non-empty PNGs + 15 compact CSV/JSON deliverables)
- **Task 24 independent audit (`12/12` confirmed):** Corrected hardcoded `8/9` vertical XY claim to **`7/9`** (`Z=7/9`, regressions `E_mixed`, `rep_ext_nw`); verified Task 24 SBLP had `3/6` in-window WPs, `0` succeeded, and `3/3` shutdown fallback violations; reproduced sparse/disjoint stop-verifier false positives and `set()` authority dedup bug.
- **Session termination & strict stop verifier:** `SBLPSessionManager` (`/sblp/terminate_session` vs `/sblp/cancel_goal`, `/sblp/event` with `wp_id`/`action_uuid`) achieved **`8 / 8` `TERMINATED` and `0` post-term dispatches** across Groups C & D. Hardened `verify_sustained_stop()` enforces fresh, finite, monotonic, gap-bounded, all-4-wheel overlapping stationary windows (`normal_stop` never overwritten by `fallback_stop`).
- **Live Gazebo results (`19` valid sessions, live plugin `bot_navigation::APFController`):**
  - **A+B (`11` goals):** **`11/11` `SUCCEEDED`**, **`11/11` ≤ `2.0 m` physical** (`5/11` ≤ `1.0 m`, mean `1.2408 m`), **`8/8` `normal_stop=True`**, `0` violations.
  - **Group C (`120 s` termination):** **`3/3` `TERMINATED`, `0` post-term**, `2/3` `normal_stop=True` (`C3`: wheel twitch `0.84 s`).
  - **Group D (5-seed completion):** **`4/5` `SUCCEEDED`** (`D1` `80 m` in `193.5 s`, `D2` `15.8 m` behind in `138.7 s`, `D4` `32.7 m` in `68.2 s`, `D5` `31.2 m` in `72.4 s`), `1/5` `CANCELED` (`D3` `80 m` behind at `360 s`, `remaining_m=0.0`, `map_dist_m=6.53 m` lateral overshoot).
  - **Group E (obstacles):** `E0` `SUCCEEDED`; `E1` avoided inline box (`+0.1305 m` clearance) then `ABORTED`; `E2` steered around 6 m wall & `SUCCEEDED` (`0.6056 m` center clearance, `-0.2006 m` vs circ. `0.806 m`).
- **Full-sequence sensor-only `LocalDEM` equivalence (`0` GT):** **`36 / 36`** live grids matched (`0` unmatched, `IoU min=0.9950`, `mean=0.9997`, `RMSE=0.75 mm`, `max=15.07 mm`).
- **Unique tests:** **`247 / 247` passed** (`65` unique C++ GTests + `182` unique pytest; `7` CTest wrappers excluded; `0` failed, `0` skipped, `ROS_DOMAIN_ID=99`).
