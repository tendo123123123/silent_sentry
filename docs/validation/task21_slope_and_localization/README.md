# Task 21 — Slope-Robust Local Estimation, Terrain Availability Diagnosis & Controlled Gazebo Validation

**Verdict:** **`PARTIALLY SUPPORTED`**
*(Task 21 resolved P0 canonical event identity (**`669/669` exact 1-to-1 match** across all 6 valid TRN-enabled live runs), eliminated slope-gravity false slips (`31→2` `trn_on`, `22→0` `trn_off` in C++ replay; **`0`** across all live Task 21 runs), fixed the Mahalanobis lockout (`T21:ho_ne` dropped **`4.5973 → 1.3010 m`, `-71.7%`**, `57→0` lockouts, beating `filt_se2` `1.8130 m` by **`-28.2%`**), delivered a **bit-for-bit deterministic** C++ replay harness (`fuser_replay_cli`), and improved completed extended-route localization (`T21:ext_nw`: **`1.5789 m`** vs `filt_se2 3.0895 m`, **`-48.9%`**; repeat `T21:rep_ext_nw`: **`1.8175 m`** vs `3.2914 m`, **`-44.8%`**). Honest remaining limits: terrain unavailability on unseen `T21:fresh_sw` (`17` TRN accepts, `1.8640 vs 1.5500 m`), physical terrain snags (`3/8` early halts), local `SE(2) RPE-10m` slightly tighter in `filt_odom`, and wide-area posterior overconfidence.)*

## Milestone Commits (`origin/main`)
- `adce828` — Canonical unique `corr_pub_ns` in `trn_node.cpp` + strict event association in `eval_se2.py` + 9 tests
- `85c5820` — Gravity-compensated slip gate (`gravity_removed_accel_x`, raw specific force preserved in GTSAM preint) + `odom_at_last_trn_kf_` distance accumulation + GTest suite
- `10502aa` — Pure C++ bit-for-bit deterministic `fuser_replay_cli` harness
- `c52c1d8` — Optional `LocalDEM` cell provenance JSON (`/elevation_map/local_dem_provenance`) + headless `launch_visualizer` flag
- `61fbb5d` — Fix `IfCondition` to gate **only** `odom_visualizer_node` + enforce `/terramechanic_odom` startup preflight

## Answers to the 15 Task 21 Questions
1. **Canonical event associations corrected?** **`SUPPORTED`** — Re-audit of Task 20 dropped false joins `10 → 0` and disabled joins `1 → 0`. Live Task 21: **`669/669` (`100.00%`) `exact_pub_stamp`**, `0` missing, `0` false joins, `0` unmatched.
2. **Does gravity projection cause false slip on slopes?** **`SUPPORTED`** — Verified Gazebo convention (`a_meas - R_wb^T*[0,0,+9.81] = [-0.0010, +0.0044, -0.0097] m/s²`). Raw `a_x` triggers false slip beyond `±8.8°` pitch (`25×` std-dev = `625×` variance).
3. **Corrected local estimator stable on stationary inclines?** **`SUPPORTED`** — `T21:stat_slope` (`180.04 s`): `0` slip, `0.0793 m` RMSE / `0.0794 m` max. `T21:on_E` stationary: `0` slip, `0.2567 m` RMSE; `T21:off_E`: `0` slip, `0.4130 m` RMSE.
4. **Genuine slip detector preserved?** **`SUPPORTED`** — `t21_slip_probe.cpp` + `GravityCompensatedSlip` GTest verify slopes clear to `0.0 m/s²` while genuine wheel slip (`±2.0–2.5 m/s²`) stays above `1.5 m/s²`.
5. **What caused Holdout NE graph divergence?** **`SUPPORTED`** — Slope-gravity false slip during `123.46–167.46 s` inflated wheel sigma `25×`, causing `~3 m` parked drift (`kf=101..114`), followed by permanent Mahalanobis lockout (`57/57` rejected because `dist_since_kf` reset every `2.0 s` local KF).
6. **Does fixing local estimation prevent the lockout sequence?** **`SUPPORTED`** — Live `T21:ho_ne` dropped **`4.5973 → 1.3010 m` (`-71.7%`)**, max `6.9519 → 2.0829 m`, final `6.0987 → 0.9196 m`, TRN factors **`61 → 123`**, Mahalanobis lockouts **`57 → 0`**, beating `filt_se2` (`1.8130 m`) by `-28.2%`.
7. **Why did Holdout N2 stop accepting after `99.33 s`?** **`SUPPORTED`** — `100.99–164.26 s`: genuine 1D dune-ridge anisotropy (`lam_maj=2.11–4.89`, `aniso=5.59–9.36`). `165.93–302.80 s`: `162` quality/residual rejections (`min_res=0.122–0.254 m` on steep relief `std=0.95–1.45 m`) + severe anisotropy (`30.9–46.9`). Post-end event at `303.46 s` occurred during shutdown drain.
8. **Are remaining matcher rejections justified?** **`PARTIALLY SUPPORTED`** — Anisotropic rejections (`5.6–46.9`) cleanly prevent ridge slides; steep-relief `min_res=0.12–0.25 m` rejections (`ho_n2`, `fresh_sw`) warrant future terrain-slope residual analysis without blindly loosening thresholds.
9. **Are replay results deterministic across repeated runs?** **`SUPPORTED`** — `fuser_replay_cli` produced **bit-for-bit identical SHA-256** across 3× repeats and `trn_off == no_trn_pub` on all 3 streams. Live ROS `paired_replay.py` exhibited wall-timer nondeterminism (`94/94 @ 20×`, `93 @ 40×`, `90/88 @ 80×` vs exact `99` sim-time KFs).
10. **Does terrain improve accuracy under common-timestamp evaluation?** **`SUPPORTED`** — Exact 10 Hz `fuser_replay_cli`: `E_mixed` **`0.4693 → 0.3947 m` (`-15.9%`)**; `fresh_N` **`2.7140 → 1.2673 m` (`-53.3%`)**; `ext_nw` **`4.9084 → 1.7931 m` (`-63.5%`)**.
11. **What proportion of LocalDEM actually reuses sensor measurements?** **`SUPPORTED` (with counter caveat)** — Mutually-exclusive per-cell tracking: **`0.00%` stationary**, **`0.91%` `E_mixed`**, **`6.85%–10.88%` mean (`28.4%–42.8%` max) on wide moving routes** — far lower than geometric footprint overlap (`~98%`). *(Note: `mean_scans_per_cell` counts accumulated voxel-point hits, not unique `scan_id`s.)*
12. **Are uncertainty estimates consistent with observed errors?** **`NOT SUPPORTED` on wide routes** — Calibrated on `E_mixed` (`NEES=1.168`, `100.0%` 95%-χ²), overconfident on wide routes (`NEES=3.827–6.19`, `59.5%–82.9%` 95%-χ²).
13. **Does global estimator preserve local odometry continuity?** **`SUPPORTED`** — Fig 26/28 show `odom→base` step stays smooth (`≤0.224 m`) completely isolated from `map→odom` jumps (`0.05–1.79 m`).
14. **Does candidate improve completed extended routes without unacceptable regressions?** **`PARTIALLY SUPPORTED`** — Completed `T21:ext_nw` (`149.48 m`, `65.16 m` disp): **`1.5789 m`** vs `filt_se2 3.0895 m` (`-48.9%`) and repeat `T21:rep_ext_nw` (`149.08 m`, `65.12 m` disp): **`1.8175 m`** vs `3.2914 m` (`-44.8%`). On fresh unseen routes: `T21:fresh_nw_ext` improved globally (`2.1704 vs 2.3492 m`, `-7.6%`), while `T21:fresh_sw` trailed due to low terrain availability (`17` accepts, `1.8640 vs 1.5500 m`). `10 m SE(2) RPE` favors `filt_odom`.
15. **Remaining limitations before reliable generalization:** Terrain unavailability on unseen SW/N2 ridges, physical terrain snags (`3/8` halts, 1 snag stop timeout), `SE(2) RPE` tradeoff, wide-area NEES overconfidence, unbounded iSAM2/DEM RSS growth (`+23.9–25.7 MiB`), and single simulation world (`thar_desert`).

## Tests (`regression_test_results.json`)
- **`197` unique tests (`204` reported entries incl. 7 CTest wrappers), `0` failures / `0` errors / `0` skipped** (`colcon` + `sblp_planner` pytest + `sim_test_supervisor` 59 + `silent_sentry_eval` 24 + `silent_sentry_recorder` 13).

## Key Reproduction Commands
```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
ROS_DOMAIN_ID=99 colcon test --packages-select bot_navigation ugv_estimation ugv_local_dem ugv_obstacle ugv_trn
python3 -m pytest -q src/2_ugv_fleet_brain/sblp_planner/test/ tools/sim_test_supervisor/
bash tools/run_tests.sh
python3 tools/sim_test_supervisor/task21_report.py
```
*(Large raw JSONLs/logs under `runs/`, `replays_cpp/`, `replays_ros_check/` remain local and excluded from Git.)*
