# Task 35 — Natural Obstacle Perception Audit, Simulation Sensor Fidelity & Measurement Closure

- **Starting commit:** `acd7c5f139a82c4a35d05b4304e953622cb408cd`
- **Milestone 1 (P0 fixes + tests):** `097c14750646d5e94be06d4b0fd7aff8027a7ab2`
- **Environment:** ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone (`10 ms` / `100 Hz`) · `thar_desert` · `alpha` (headless, zero RViz)
- **Production changes:** NONE (perception, localization, TRN, SBLP, APF, GLB, and physics strictly frozen)
- **Cross-file consistency:** `all_passed = True` (`12/12` automated assertions)

## 1. Key Findings Summary

- **P0 Closure (Milestone 1 `097c147`):** Causal stop latency is invariant (`1.5 s`) across `2.0`, `4.5`, and `7.5 s` windows; stopping displacements are cleanly separated; all 6 new strict `Pose_V` parser defect cases reject cleanly; exact int64-ns bucket boundary fixes the IEEE-754 `1.01 - 1.00 > 0.010` bug; cancel response is strictly separated from terminal `CANCELED`; Task 35 persists `8/8` raw `source_pose_samples.jsonl` locally (`0/12` retained from Task 34).
- **Full Natural Contact Reconciliation (P5):** Evaluated **ALL `2,083/2,083`** positions in `contact_t33_contact_succulent.raw.txt`: **`2,083/2,083` (`100.00%`)** are closer to `desert_sand` (`median = 0.0 m`, `max = 0.0 m`), **`0/2,083`** closer to `succulents` (`min = 0.270314 m`, `median = 0.394039 m`). Reference sand probe (`1,616/1,616`): `max = 0.000054 m`. Task 13/14 static SAT (`2` chassis hits) remains a *reconstructed geometric intersection*, NOT a recorded physical contact. Task 31 `B1`/`C1` remain `INCONCLUSIVE`.
- **Live Natural-Object Perception Audit (P2–P4, 8/8 viewpoints):**
  - Unobserved grid cells (`91.2%–95.3%` `NaN` elevation) coded as **`0` (free)** on `/obstacle/costmap` in **8/8** viewpoints (`unknown_neg1_count = 0`).
  - `buildAndPublishGrid()` omits `dem_offset`, causing **`0`** obstacle grid cells on **5/8** viewpoints (`N0, N1, N2, N4, N5`) despite `212–1,549` obstacle points on `/scan/obstacles`.
  - `traversability` layer is hardcoded **`0.0`** in **8/8** viewpoints.
  - `imu` configured at `400 Hz` in URDF, measured at **`100.0 Hz`** (capped by `100 Hz` physics step).
  - `/scan/obstacles` strips `intensity` and `ring` (`point_step: 32 -> 16`) and uses `tf2::TimePointZero`.

## 2. Stationary Natural-Object Observations (`N0–N7`)

| Viewpoint | Full Loc | Settled (x, y, z) m | Settled (R, P, Y) | Nearest Non-Sand (GLB) | Raw Finite | `/scan/obstacles` | Grid `100` | Costmap `-1` |
|---|---|---|---|---|---:|---:|---:|---:|
| `N0_bare_sand` | True | (0.00, 0.01, 7.36) | (-5.0°, -2.4°, +0.7°) | bushes_shrubs (6.43 m) | 11,807 | 212 (1.8%) | 0 | 0 |
| `N1_boulders` | False | (78.02, 85.97, 3.03) | (+3.1°, -0.9°, -2.5°) | bushes_shrubs (5.32 m) | 11,547 | 1,016 (8.8%) | 0 | 0 |
| `N2_bushes` | False | (74.00, -77.99, 9.61) | (-4.3°, -1.9°, +0.3°) | bushes_shrubs (6.06 m) | 12,880 | 1,549 (12.0%) | 0 | 0 |
| `N3_trees` | False | (90.01, 58.02, 1.35) | (-2.7°, +0.1°, +1.2°) | unknown (3.84 m) | 12,011 | 870 (7.2%) | 103 | 0 |
| `N4_succulents` | False | (42.01, -81.98, 8.77) | (-4.2°, -1.6°, +0.7°) | boulders_rocks (8.78 m) | 13,370 | 1,263 (9.4%) | 0 | 0 |
| `N5_yucca_agave` | False | (-58.01, 29.99, 8.95) | (+2.6°, -5.2°, -2.8°) | yucca (3.94 m) | 11,582 | 933 (8.1%) | 0 | 0 |
| `N6_mixed_veg` | False | (90.00, 46.01, 2.21) | (-1.7°, +0.6°, -0.4°) | cholla (6.28 m) | 12,136 | 567 (4.7%) | 123 | 0 |
| `N7_sloped_sand` | False | (-1.92, 58.11, 4.16) | (-15.4°, +6.0°, +6.6°) | bushes_shrubs (17.23 m) | 11,460 | 1,680 (14.7%) | 68 | 0 |

## 3. Nine-Suite Regression Matrix (`ROS_DOMAIN_ID=99`)

| Suite | Kind | Passed | Failed | Skipped | Total |
|---|---|---:|---:|---:|---:|
| `ugv_estimation` | `gtest_xml` | 28 | 0 | 0 | 28 |
| `ugv_local_dem` | `gtest_xml` | 14 | 0 | 0 | 14 |
| `ugv_obstacle` | `gtest_xml` | 6 | 0 | 0 | 6 |
| `ugv_trn` | `gtest_xml` | 13 | 0 | 0 | 13 |
| `bot_navigation` | `gtest_xml` | 11 | 0 | 0 | 11 |
| `sim_test_supervisor` | `pytest` | 193 | 0 | 0 | 193 |
| `sblp_planner` | `pytest` | 54 | 0 | 0 | 54 |
| `silent_sentry_eval` | `pytest` | 24 | 0 | 0 | 24 |
| `silent_sentry_recorder` | `pytest` | 13 | 0 | 0 | 13 |
| **TOTAL** | **9 suites** | **356** | **0** | **0** | **356** |

*(Task 34 baseline: `342` unique tests; Task 35 added **`14`** new tests in `test_task35_closure.py`. Latest CTest wrappers excluded for the 5 GTest packages: `14`.)*

## 4. Answers to the 12 Final Questions

1. **Stopping verification independent of duration?** **YES** — causal evaluation yields identical `1.5 s` latency across `2.0`, `4.5`, and `7.5 s` synthetic windows (`fig02`).
2. **Post-zero displacement measured from the correct event?** **YES** — `stop_req→rest`, `first_zero_cmd→rest`, `post_settlement`, and `post_verified` are computed independently (`fig03`).
3. **Remaining strict parser defects reproduced & closed?** **YES** — all 6 malformed cases (`sec: junk`, dup vector coords, inline multi-field, int64 ns overflow, unexpected field, missing entity ID) now explicitly reject (`fig04`).
4. **Exact 10 ms event boundaries handled correctly?** **YES** — `bucket_post_term_dispatches_ns()` classifies `1.01 s - 1.00 s = 10,000,000 ns` as `within_10ms`, reproducing and eliminating the IEEE-754 float bug (`fig05`).
5. **Raw source-stamped measurements retained?** **NO for Task 34 (`0/12` JSONL); YES for Task 35 (`8/8` JSONL saved locally, excluded from Git)** (`fig22`).
6. **Which natural-object categories were observed?** All 9 non-sand categories exist within LiDAR range across `N0–N7` (`boulders_rocks`, `bushes_shrubs`, `dracaena_trees`, `succulents`, `yucca`, `agave`, `cholla`, `other_vegetation`, `unknown`), plus bare/sloped `desert_sand`; however, co-location prevents isolated single-category attribution without semantic LiDAR labels (`fig10–fig17`).
7. **Sensor frames consistent?** **YES** — `0` multi-parent TF conflicts; `scan/points` and `scan/obstacles` in `laser_link` (`+0.60 x, +0.8405 z` above `base_footprint`), `obstacle/grid` and `obstacle/costmap` in `map`, `imu` in `imu_link` (`fig08`).
8. **Raw and processed sensor timestamps preserved?** **YES** on message headers (`scan_points == scan_obstacles == grid == costmap` stamp), **NO** inside TF lookup (`obstacle_node` uses `tf2::TimePointZero`) (`fig09`, `fig20`).
9. **Simulator represents original natural geometry consistently?** **YES geometrically** (`baked_world` uses identical `terrain_with_vegetation.glb` for visual and collision; DEM matches GLB within `0.00–0.13 m` with `dem_flip_y=true`), **NO semantically** (single combined collision entity, `100 Hz` IMU cap vs `400 Hz` URDF) (`fig06`, `fig07`).
10. **Which object observations remain ambiguous?** `N0` (bushes at `6.43 m`), `N1` (bushes `5.32 m` closer than boulders `10.32 m`), `N3` (`unknown`/`other_veg`/`bushes`/`boulders` inside `5.1 m`), `N4` (boulders `8.78 m` closer than succulents `11.45 m`), `N6` (9 categories mixed), `N7` (nominal `R=P=0` TF artifact on `16.5°` slope), and Task 31 `B1`/`C1` (missing roll/pitch & contacts).
11. **Which natural contact claims are directly supported?** **All `2,083/2,083`** `t33_contact_succulent` positions and **`1,616/1,616`** `t33_contact_pos` positions lie on `desert_sand` (`0` closer to `succulents`; `min = 0.270314 m`). Task 13/14 static SAT (`2` chassis hits) is geometric overlap, not a logged physical contact (`fig21`).
12. **Unresolved measurement limitations?** See [limitations.md](limitations.md) and [confirmed_defects.md](confirmed_defects.md): `buildAndPublishGrid` missing `dem_offset`, costmap coding unobserved as `0`, hardcoded `traversability=0`, `TimePointZero` TF lookup, stripped `intensity`/`ring`, `100 Hz` IMU cap, single collision entity, and missing Task 34 raw JSONL.

## 5. Reproduction Commands

```bash
python3 tools/sim_test_supervisor/task35_contact_and_env.py
python3 tools/sim_test_supervisor/task35_live_perception_audit.py --capture-s 5.0
python3 tools/sim_test_supervisor/task35_report.py
```

## 6. Figures (24 PNGs in `figures/`)

All figures generated directly from saved measurements and unit tests; see `figures/fig01_*.png` through `figures/fig24_*.png`.
