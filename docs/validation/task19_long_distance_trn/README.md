# Task 19 — Long-Distance Terrain-Aided Localization, Temporal Consistency & Fuser Validation

**Verdict:** **`PARTIALLY SUPPORTED`**  
*(Controlled terrain-OFF vs. terrain-ON ablation on identical factor graphs proves a large, repeatable terrain benefit on both calibration and wide-area routes (`-88.3%` on `E_mixed_600s`, `-81.2%` on `H2_wide_360s`), and the body-frame covariance rotation fix improved `T19_H2` and `T19_fresh_west_wide` substantially over `filt_se2` — however, `T19_H2` and `T19_fresh_west_wide` halted early on terrain snags, `T19_fresh_north` showed higher `RPE-10m` and `map_indep_se2` than `filt_se2`, `mean_res > 0.12 m` leaked 8/457 times, and consecutive `LocalDEM` updates remain `~99.4–99.8%` correlated.)*

## Key Deliverables
- **32 figures:** `01_task18_h2_frame_alignment.png` … `32_task17_task18_task19_summary.png`
- **Compact tables/JSON:** `comparison_table.csv`, `ablation_results.csv`, `holdout_results.csv`, `frame_alignment_audit.csv`, `correction_accounting.csv`, `persistent_error_analysis.csv`, `particle_mode_analysis.csv`, `terrain_observability.csv`, `covariance_calibration.csv`, `imu_gap_analysis.csv`, `localdem_overlap_summary.json`, `audit_report.json`, `metrics.json`, `resource_summary.json`, `runtime_params.json`, `experiment_manifest.json`, `regression_test_results.json`
- **Narrative reports:** `confirmed_defects.md`, `limitations.md`

## Core Task 19 Findings (10 Questions)
1. **Task 18 H2 frame alignment:** **YES** — `task18_report.py` mixed world `map` with spawn-aligned `gt_s` (`+4.4538°`, `2.409 m` max separation at `31.0 m`). True `H2`: `filt_se2 = 1.3830 m`, `map_world = 1.3912 m`, `map_buggy_mixed = 2.1948 m`, `map_indep_se2 = 2.1470 m`.
2. **Persistent false matches in live Task 18:** **YES** — `H1: 7/21 (35.3 s)`, `H2: 33/130 (33.64 s)`, `H3: 31/85 (87.25 s)` streaks `>=1.5 m`.
3. **Independent repeated terrain observations:** **NO** — real `20×20` `LocalDEM` snapshots overlap `~99.4–99.8%` (`cal_E`: `1207` pairs, `cal_ridge`: `608` pairs).
4. **Particle mode diagnostics validity:** **NO in T18 (`611/616 > 1.01`), FIXED in T19** — mutually exclusive `dom_m_ex + sec_m_ex + un_m_ex == 1.0` (`max err = 1e-4` JSON rounding).
5. **Published correction matches scored pose:** **NO** — `mean_res > 0.12 m` occurred `8/457` times in live T19 runs (`4/86` `T19_H2`, `4/130` `T19_fresh_N`, coinciding with the `-8.4°` yaw dip at `t=254 s`).
6. **Local estimator operational without terrain:** **NO before fix (crashed at `x10`/`x16`), YES after continuity fix** — unpatched `ablation_off_*` threw `IndeterminantLinearSystemException` (`exit code -6`); adding finite kinematic continuity sigmas on `imu_gap_too_long && !enable_trn_factors` enabled clean 600 s & 360 s completions.
7. **Moving IMU-gap stationarity bug:** **YES in T18, FIXED in T19** — T19 uses map-rotated wheel velocity (`gap_wvel = true`: `8/12` `T19_E`, `2/4` `T19_H2`, `4/6` `T19_fresh_N`, `1/2` `T19_fresh_W`).
8. **Covariance behavior at nonzero headings:** **NO before fix, FIXED in T19 (`1fa3bfa`)** — `gtsam::PriorFactor<Pose3>` expects body-frame covariance while `TRNCore` publishes world-frame XY covariance; rotating by `R_trn^T` fixed `0°/35°/90°` heading tests.
9. **Measurable terrain contribution vs. terrain-OFF factor graph:**
   - `E_mixed_600s` (600 s vs 600 s): `map_world` **`3.4362 → 0.4030 m` (`-88.3%`)**, max `4.3223 → 0.9227 m`, final `3.9600 → 0.1242 m`, `RPE-10m` `1.0739 → 0.2988 m`.
   - `H2_wide_360s` (360 s OFF vs 233.2 s ON prefix): `map_world` **`5.6094 → 1.0540 m` (`-81.2%`)**, max `7.4635 → 2.4436 m`, final `4.9893 → 0.2266 m`, `RPE-10m` `1.8471 → 1.1290 m`.
10. **Fresh unseen Gazebo routes (`n=2`):**
    - `T19_fresh_north_360s` (completed `360.0 s`, `111.01 m`, `max_disp = 27.56 m`): `map_world = 1.5718 m` vs `filt_se2 = 1.6242 m` (`-3.2%`), but `map_indep_se2 = 2.5387 m` and `RPE-10m = 1.2660 vs 0.8476 m`.
    - `T19_fresh_west_wide_420s` (snag halt `165.3 s`, `51.09 m`, `max_disp = 35.80 m`): `map_world = 1.8148 m` vs `filt_se2 = 2.2659 m` (`-19.9%`), `RPE-10m = 0.7996 vs 0.8671 m` (`-7.8%`).

## Reproduction Commands
```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
colcon test --packages-select ugv_trn ugv_estimation ugv_local_dem
python3 -m pytest -q tools/sim_test_supervisor/
bash tools/run_tests.sh
python3 tools/sim_test_supervisor/task19_audit.py
ENABLE_TRN_FACTORS=false bash tools/sim_test_supervisor/run_task17_run.sh E_mixed_600s docs/validation/task19_long_distance_trn/runs/ablation_off_E_fixed_600s
ENABLE_TRN_FACTORS=false bash tools/sim_test_supervisor/run_task17_run.sh F_wide_holdout_360s docs/validation/task19_long_distance_trn/runs/ablation_off_H2_fixed_360s
ENABLE_TRN_FACTORS=true  bash tools/sim_test_supervisor/run_task17_run.sh E_mixed_600s docs/validation/task19_long_distance_trn/runs/T19_E_mixed_600s
ENABLE_TRN_FACTORS=true  bash tools/sim_test_supervisor/run_task17_run.sh F_wide_holdout_360s docs/validation/task19_long_distance_trn/runs/T19_H2_wide_360s
ENABLE_TRN_FACTORS=true  bash tools/sim_test_supervisor/run_task17_run.sh T19_fresh_north_360s docs/validation/task19_long_distance_trn/runs/T19_fresh_north_360s
ENABLE_TRN_FACTORS=true  bash tools/sim_test_supervisor/run_task17_run.sh T19_fresh_west_wide_420s docs/validation/task19_long_distance_trn/runs/T19_fresh_west_wide_420s
python3 tools/sim_test_supervisor/task19_report.py
```
*(Large raw JSONLs/logs under `runs/` are kept local and excluded from Git.)*
