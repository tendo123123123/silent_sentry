# Task 38 — Dynamic Sensor Measurement Integrity, Experiment Lifecycle Closure & Reproducible Gazebo Perception Evaluation

- **Reference commit:** `984a7bf709d5a6d36f63a8abf8534e92a4fb56da`
- **Milestone 1 (strict validator, descendant-safe lifecycle, Mode B tests):** `69af632a55d66caaa1908962785186d3c4a207ca`
- **Cross-file consistency:** `all_passed = True` (`7/7` assertions)
- **Production perception/nav/localization/physics changes:** NONE

## 1. Controlled Moving-Sensor Fixtures (`361` Complete Groups / `9,241,600` Cell Obs)

| Fixture | Travel (m) | Groups (inc) | Dis A / B / A↔B | Max TF trans (m) | Max TF rot (°) | IMU (Hz) | Clean |
|---|---:|---:|---:|---:|---:|---:|---|
| `M0_stationary` | 0.01 | 58 (2) | 0 / 0 / 0 | 0.002671 | 0.1315 | 88.964 | True |
| `M1_straight` | 2.16 | 66 (4) | 0 / 0 / 0 | 0.061826 | 0.0421 | 80.176 | True |
| `M2_start_stop` | 1.77 | 70 (0) | 0 / 0 / 0 | 0.022792 | 0.1726 | 82.474 | True |
| `M3_reverse` | 1.59 | 58 (3) | 1 / 0 / 1 | 0.067212 | 0.1178 | 81.34 | True |
| `M4_curved` | 2.04 | 69 (1) | 0 / 0 / 0 | 0.048295 | 0.7723 | 82.622 | True |
| `M5_inclined_stationary` | 0.14 | 40 (0) | 0 / 0 / 0 | 0.0 | None | 90.155 | True |

## 2. Nine-Suite Regression Matrix (`ROS_DOMAIN_ID=99`)

| Suite | Kind | Passed | Failed | Skipped | Total |
|---|---|---:|---:|---:|---:|
| `ugv_estimation` | `gtest_xml` | 28 | 0 | 0 | 28 |
| `ugv_local_dem` | `gtest_xml` | 14 | 0 | 0 | 14 |
| `ugv_obstacle` | `gtest_xml` | 14 | 0 | 0 | 14 |
| `ugv_trn` | `gtest_xml` | 13 | 0 | 0 | 13 |
| `bot_navigation` | `gtest_xml` | 11 | 0 | 0 | 11 |
| `sim_test_supervisor` | `pytest` | 220 | 0 | 0 | 220 |
| `sblp_planner` | `pytest` | 54 | 0 | 0 | 54 |
| `silent_sentry_eval` | `pytest` | 24 | 0 | 0 | 24 |
| `silent_sentry_recorder` | `pytest` | 13 | 0 | 0 | 13 |
| **TOTAL** | **9 suites** | **391** | **0** | **0** | **391** |

## 3. Answers to the 14 Final Questions

1. **Which external Task 37 findings were reproduced?** **ALL 8/8** (`task37_targeted_audit.csv`), including #8 confirming pinned Task 36 source `7955985` already called `_stop_owned([sp])`.
2. **All invalid occupancy representations rejected?** **YES** — `12/12` invalid-code, non-integral, non-finite, and metadata cases rejected (`fig07`).
3. **Metadata failures enforced at campaign level?** **YES** — `mode_a_val_failures=1`, `mode_b_val_failures=0`.
4. **Can an owned child survive runner cleanup?** **NO** — `kill_pg_and_confirm_empty()` scans `/proc` PGIDs until zero non-zombie PIDs remain (`test_04_surviving_child_after_leader_exit_is_killed`, `6/6` live runs clean).
5. **Can a failed simulator query falsely confirm absence?** **NO** — `parse_gz_model_list_output()` rejects nonzero exit, wrong world, and missing header (`test_05`).
6. **Physical settling verified before acquisition?** **YES** — `6/6` verified live via `check_pose_settled()`.
7. **Mode B independent DEM registration agrees with production Mode A?** Measured across all `361` complete groups: `Mode A disagree = 1`, `Mode B disagree = 0`, `Mode A vs B disagree = 1` (`fig02`).
8. **Acquisition-time vs latest TF differences (stationary vs moving)?** Stationary: `0.000 m / 0.00°`; moving max: **`0.067212 m / 0.7723°`** (`fig03`, `fig04`).
9. **Sensor fields preserved vs discarded?** `/scan/points`: `x,y,z,intensity,ring` (`32 B`); `/scan/obstacles`: intentional `x,y,z` (`16 B`); `/obstacle/grid`: 7 layers incl. `evidence` & `NaN` `traversability`; `/obstacle/costmap`: `-1/0/100` (`sensor_field_contract.csv`).
10. **Configured vs measured sensor rates consistent?** LiDAR matched `~10 Hz` vs `10 Hz` configured; IMU **`~100 Hz`** vs `400 Hz` URDF (capped by `10 ms` physics step; `fig06`).
11. **Replayable from retained evidence?** Raw last-group arrays, diagnostics, TF/IMU stats, runtime logs, and `source_pose_samples.jsonl` are saved locally under `runs/` (excluded from Git).
12. **Remaining measurement limitations?** Active `TimePointZero` TF, `100 Hz` IMU cap, stripped `intensity`/`ring`, nominal `R=P=0` on `M5`.
13. **Earlier conclusions requiring qualification?** Task 36 root-cause narrative is qualified per P0.8 (pinned `7955985` called `_stop_owned([sp])`; earlier `task-4314` ran pre-edit script, `task-4321` risked leader/child exit race); Task 37 `limitations.md` placeholder & Mode-A-only override are explicitly qualified.
14. **Persistent Gazebo world demonstrably healthy?** Verified live with advancing `/world/thar_desert/stats`, `terrain_with_vegetation` only, `alpha` absent, and `ZERO_RESIDUAL_PROCS`.
