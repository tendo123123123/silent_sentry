# Task 36 — Obstacle Grid Consistency, Unknown-Space Representation & Sensor Measurement Correctness

- **Reference commit:** `42e32978c7e1b9831a5c8cb7649d8fd7e5432c19`
- **Milestone 1 (implementation + tests):** `097233e88e3a30029804fe2af8c56129234f07ec`
- **Cross-file consistency:** `all_passed = True` (`10/10` assertions)
- **Production APF/SBLP/TRN/localization/physics changes:** NONE

## 1. Live Gazebo Validation (`N0–N7` + `N7_sloped_sand_full_loc`)

| Viewpoint | Full Loc | `obs_pts` (`in_grid`) | T35 → **T36 `occ=100`** | Free (`0`) | Unknown (`-1`) | Disagree | `dem_offset` (support) |
|---|---|---:|---:|---:|---:|---:|---:|
| `N0_bare_sand` | True | 157 (148) | 0 → **62** | 1484 | 24054 | 0 | -7.229894 (n=1168) |
| `N1_boulders` | False | 1042 (869) | 0 → **232** | 915 | 24453 | 0 | -3.228589 (n=994) |
| `N2_bushes` | False | 1041 (1028) | 0 → **349** | 802 | 24449 | 0 | -9.547166 (n=985) |
| `N3_trees` | False | 869 (868) | 103 → **334** | 1055 | 24211 | 0 | -1.358061 (n=910) |
| `N4_succulents` | False | 1260 (1249) | 0 → **497** | 1257 | 23846 | 0 | -8.636686 (n=1330) |
| `N5_yucca_agave` | False | 820 (515) | 0 → **191** | 962 | 24447 | 0 | -8.976171 (n=978) |
| `N6_mixed_veg` | False | 923 (760) | 123 → **305** | 851 | 24444 | 0 | -2.283108 (n=989) |
| `N7_sloped_sand` | False | 1594 (1569) | 68 → **491** | 673 | 24436 | 0 | -3.512978 (n=977) |
| `N7_sloped_sand_full_loc` | True | 1532 (1524) | — → **665** | 1150 | 23785 | 0 | -6.626735 (n=1340) |

*Every single run achieved **`0 / 25,600` disagreements** (`0 / 230,400` total) between `/obstacle/grid` and `/obstacle/costmap`, **`traversability_all_nan = True`**, **`0` duplicate stamps**, and **`0` out-of-order stamps**.*

## 2. Nine-Suite Regression Matrix (`ROS_DOMAIN_ID=99`)

| Suite | Kind | Passed | Failed | Skipped | Total |
|---|---|---:|---:|---:|---:|
| `ugv_estimation` | `gtest_xml` | 28 | 0 | 0 | 28 |
| `ugv_local_dem` | `gtest_xml` | 14 | 0 | 0 | 14 |
| `ugv_obstacle` | `gtest_xml` | 11 | 0 | 0 | 11 |
| `ugv_trn` | `gtest_xml` | 13 | 0 | 0 | 13 |
| `bot_navigation` | `gtest_xml` | 11 | 0 | 0 | 11 |
| `sim_test_supervisor` | `pytest` | 197 | 0 | 0 | 197 |
| `sblp_planner` | `pytest` | 54 | 0 | 0 | 54 |
| `silent_sentry_eval` | `pytest` | 24 | 0 | 0 | 24 |
| `silent_sentry_recorder` | `pytest` | 13 | 0 | 0 | 13 |
| **TOTAL** | **9 suites** | **365** | **0** | **0** | **365** |

*(Task 35 baseline: `356`; Task 36 added `5` GTests in `test_obstacle_core.cpp` + `4` pytest cases in `test_task36_closure.py`. CTest wrappers excluded: `14`.)*

## 3. Answers to the 12 Final Questions

1. **Actual topic consumers?** `/scan/obstacles`: `apf_controller` (active) and `global_costmap` (config only, not launched). `/obstacle/grid`: **0** runtime subscribers. `/obstacle/costmap`: **`gz.rviz:264` only**.
2. **Was missing DEM offset the only grid discrepancy?** **NO** — `buildAndPublishGrid()` also lacked `min_points_per_cell`, `self_radius`, `min_height`/`max_height`, `max_range`, low-confidence fallback, hardcoded `traversability=0.0f`, and coded unobserved cells as free (`0`).
3. **Is classification now shared?** **YES** — `ObstacleCore::classify_detailed()` runs once; `/scan/obstacles` and `rasterize_grid()` strictly consume its output.
4. **Identical-input obstacle clouds preserved?** **YES** — `classify()` wraps `classify_detailed().obstacle` bit-for-bit (unit-tested in `PositiveAndNegativeDatumOffsetsAligned`).
5. **Unsupported cells represented as unknown?** **YES** — `-1` in `OccupancyGrid`, `NaN` in floating-point grid layers (`23,785–24,453 / 25,600` unknown across all 9 live runs).
6. **Independently rasterized and published grids agree?** **YES** — `0 / 230,400` disagreeing cells across all 9 runs.
7. **All compared snapshots acquisition-time matched?** **YES** — keyed strictly by exact integer-nanosecond `header.stamp` (`45–49` complete 5-stream groups per run).
8. **Actual measured DEM offset per viewpoint?** `N0: -7.230 m (n=1168)`, `N1: -3.229 m (n=994)`, `N2: -9.547 m (n=985)`, `N3: -1.358 m (n=910)`, `N4: -8.637 m (n=1330)`, `N5: -8.976 m (n=978)`, `N6: -2.283 m (n=989)`, `N7: -3.513 m (n=977)`, `N7_full_loc: -6.627 m (n=1340)`.
9. **Effect of nominal attitude?** On `N7` (`R=-15.4°, P=+6.0°`), static `R=P=0` produced `1,594` obstacle pts (`491` occ cells). `N7_full_loc` cannot isolate attitude because `terramechanic_localization` initialized `map` at `(0, 0)` instead of `(-2, 58)` (see `fig11` and [limitations.md](limitations.md)).
10. **Causal verification latency duration-independent?** **YES** — `_compute_stop_timeline()` returns `fault_to_earliest_verified_latency_s = 1.5 s` across `2.0`, `4.5`, and `7.5 s` windows (`fig13`).
11. **Unproven perception claims?** Semantic object classification, isolated attitude effect on `N7`, and live traversability accuracy remain unproven.
12. **Remaining defects for a separate task?** `tf2::TimePointZero` lookup in `obstacle_node.cpp`, stripped `intensity`/`ring` on `/scan/obstacles`, `100 Hz` IMU cap vs `400 Hz` URDF, single Gazebo collision entity, and non-`(0,0)` spawn map initialization.

## 4. Reproduction

```bash
colcon build --packages-select ugv_obstacle
python3 tools/sim_test_supervisor/task36_live_validation.py --capture-s 5.0
python3 tools/sim_test_supervisor/task36_report.py
```
