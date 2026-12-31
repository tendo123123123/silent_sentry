# Task 37 — Gazebo Viewpoint Integrity, Experiment Reproducibility & Independent Occupancy Measurement

- **Reference commit:** `7955985140e93dabb071f2120d87f12c84cd34ee`
- **Milestone 1 (partial-DEM fix, independent rasterizer, runner guards):** `81aee3ffa0f5e09e1eee18589501dcbdf77c2ed8`
- **Cross-file consistency:** `all_passed = True` (`13/13` data-derived assertions)
- **Task 37 campaign:** **`17/18` attempts VALID** (`1` spawn-timeout attempt `orderB_rev_N0_bare_sand_20261223T170236Z` caught live, orphan killed, despawned, explicitly rejected & archived; replaced by clean repeat `orderB_rev_N0_bare_sand_20261223T170330Z`), max settled XY error **`0.1378 m`** (tol `0.25 m`), max cross-order delta **`0.0001 m`**
- **Independent rasterization (ALL `572` complete groups, `14,643,200` cell obs):** `Exp vs GridMap = 0`, `Exp vs Costmap = 0`, `GridMap vs Costmap = 0`, intentional faults caught **`5/5`**

## 1. Cross-Order Repeatability (`orderA_fwd` vs `orderB_rev`)

| Viewpoint | Fwd err (m) | Rev err (m) | `|A - B|` XY (m) | Occ A / B | DEM off A / B (m) |
|---|---:|---:|---:|---:|---:|
| `N0_bare_sand` | 0.0142 | 0.0142 | 0.0000 | 87 / 89 | -7.235633 / -7.233303 |
| `N1_boulders` | 0.0289 | 0.0288 | 0.0001 | 238 / 232 | -3.226868 / -3.225739 |
| `N2_bushes` | 0.0129 | 0.0130 | 0.0000 | 600 / 603 | -9.528251 / -9.528702 |
| `N3_trees` | 0.0217 | 0.0217 | 0.0000 | 335 / 341 | -1.360307 / -1.359993 |
| `N4_succulents` | 0.0172 | 0.0172 | 0.0000 | 524 / 525 | -8.653983 / -8.653201 |
| `N5_yucca_agave` | 0.0142 | 0.0142 | 0.0000 | 311 / 313 | -8.952223 / -8.95278 |
| `N6_mixed_veg` | 0.0084 | 0.0085 | 0.0000 | 274 / 269 | -2.187746 / -2.185779 |
| `N7_sloped_sand` | 0.1378 | 0.1376 | 0.0001 | 470 / 482 | -3.480478 / -3.486534 |

## 2. Nine-Suite Regression Matrix (`ROS_DOMAIN_ID=99`)

| Suite | Kind | Passed | Failed | Skipped | Total |
|---|---|---:|---:|---:|---:|
| `ugv_estimation` | `gtest_xml` | 28 | 0 | 0 | 28 |
| `ugv_local_dem` | `gtest_xml` | 14 | 0 | 0 | 14 |
| `ugv_obstacle` | `gtest_xml` | 14 | 0 | 0 | 14 |
| `ugv_trn` | `gtest_xml` | 13 | 0 | 0 | 13 |
| `bot_navigation` | `gtest_xml` | 11 | 0 | 0 | 11 |
| `sim_test_supervisor` | `pytest` | 206 | 0 | 0 | 206 |
| `sblp_planner` | `pytest` | 54 | 0 | 0 | 54 |
| `silent_sentry_eval` | `pytest` | 24 | 0 | 0 | 24 |
| `silent_sentry_recorder` | `pytest` | 13 | 0 | 0 | 13 |
| **TOTAL** | **9 suites** | **377** | **0** | **0** | **377** |

*(Task 36 baseline: `365`; Task 37 added `3` C++ GTests in `test_obstacle_core.cpp` + `9` pytest cases in `test_task37_integrity.py`. CTest wrappers excluded: `14`.)*

## 3. Answers to the 14 Final Questions

1. **All 4 incorrect Task 36 positions reproduced?** **YES** — `N2: 164.0236 m`, `N5: 147.0819 m`, `N6: 41.7325 m`, `N7_full_loc: 146.7382 m` (`task36_independent_audit.csv`).
2. **Root cause of each incorrect position?** Orphaned `ros_gz_sim create` process groups from timed-out `N1 (78, 86)` (`task-4314`) and `N4 (42, -82)` (`task-4321`) creates stayed alive retrying `/world/thar_desert/create` and won the spawn race against subsequent runs (`spawn.log` confirmed `1798039541` execution even hours later).
3. **Wrong physical entity recorded?** No — same entity name `"alpha"`, wrong physical spawn location caused by orphan creates (plus `N5` captured residual `eid=8022` from `N4`, despawned, then spawned `eid=8064` at `N1`).
4. **Why did previous checks miss them?** `task36_live_validation.py` did not kill timed-out spawn process groups, did not check `sp.returncode`, did not validate physical XY against requested XY, appended to existing `source_pose_samples.jsonl`, and did not fail on `despawn/respawn > 0`.
5. **All accepted Task 37 viewpoints correct?** **YES** — `17/18` VALID, single entity ID each, max settled XY error `0.1378 m` (`<= 0.25 m`).
6. **Repeatable across acquisition order?** **YES** — max `|orderA_fwd - orderB_rev|` settled XY delta is `0.0001 m` (`fig06`).
7. **Partial-DEM Free-cell counterexample reproduced?** **YES** — exact C++ reproduction gave `conf=1.0: dem_covered=0, supported=1, local_obs=1 -> mask=0, occ=0` (`partial_dem_regression.csv`).
8. **Unavailable evidence distinguished from valid negative?** **YES** — `ClassificationResult::evidence_available` now requires active-rule evidence; cells lacking evidence emit `-1` / `NaN`. Obstacle-cloud mask unchanged.
9. **Independent rasterizer agrees with published outputs?** **YES** — `0` disagreements across ALL `572` matched groups (`14,643,200` cell obs) for all 3 pairs (`fig08`).
10. **Independent validator catches intentional corruption?** **YES** — **`5/5`** (`axis_reversal`, `one_cell_shift`, `wrong_origin`, `missing_occupied`, `unknown_to_free`) caught (`fig09`).
11. **Complete acquisition groups collected & evaluated?** **`572` collected / `572` evaluated** (`25` incomplete groups tracked separately; `fig12`).
12. **Task 36 conclusions that remain valid?** Single-source `classify_detailed()` architecture, `-1 / 0 / 100` tri-state serialization, `traversability = NaN`, `N0/N1/N3/N4/N7` physical viewpoints, causal stop timeline (`1.5 s` invariant), and topic consumer audit.
13. **Task 36 conclusions withdrawn or qualified?** Task 36 `N2, N5, N6, N7_full_loc` spatial results must be **WITHDRAWN** (wrong physical locations); Task 36 `limitations.md` claim that all 9 runs had 0 `/trn/match_quality` msgs is **WITHDRAWN** (`N0=0.978644`, `N7_full_loc=0.631039` received it); Task 36 `fp_raster_cells=fn_raster_cells=0` is **QUALIFIED** (self-comparison, replaced by Task 37 independent rasterizer).
14. **Persistent world demonstrably healthy?** Verified live with advancing `/world/thar_desert/stats` samples, `terrain_with_vegetation` present, `alpha` despawned, and `ZERO_RESIDUAL_PROCS`.
