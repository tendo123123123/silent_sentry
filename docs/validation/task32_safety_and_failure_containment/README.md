# Task 32 — Single-Robot Simulation Safety, Sensor Validity, Failure Containment and Measurement Correctness

- **Starting commit:** `892da85a5a51c7a2415cac1de2121a9bb081b367` (Task 31 Milestone 3)
- **Milestone 1 commit (C++ sensor freshness semantics, live fault-injection harness, exact-time SE(2) RPE):** `24586b8ddc3ccf0f086ff3d692fac909506a5b19`
- **Milestone 2 commit (Watchdog v3 supervisor integration, D6 centroid fix, geofence holds, exact polygon clearance, live fixtures):** `09d6d13b326811345c67d00e1f53294a7b3cfe62`
- **World / Robot:** Persistent headless Gazebo Harmonic `thar_desert` (Bullet-Featherstone 100 Hz, `RTF ≈ 1.0001`), robot `alpha`
- **ROS domains:** Live campaign `ROS_DOMAIN_ID=0` · Isolated regression & `fuser_node` fault-injection tests `ROS_DOMAIN_ID=99`

---

## 1. Headline Results

| Metric | Value |
| --- | --- |
| Task 32 live bounded Gazebo runs | **`12 / 12`** (`4` Group A + `4` Group C + `4` Group D) |
| Real compiled C++ `fuser_node` fault-injection (`ROS_DOMAIN_ID=99`) | **`9 / 9` PASS** (`B0` resurrection, `B1` wheel, `B2` IMU, `B3` both, `B4` invalid init/stale, `B5` recovery no jump) |
| D2 shrink-invalidates dispatches (Task 31 D6 = `6`) | **`1` dispatched, `1` accepted, `1` canceled (`TERMINATED`)** |
| D1 stationary invalid rollback / D3 centroid hold / D7 footprint hold | **`0` dispatches, `0.0 m` GT travel** (`D1` `geofence_update_rejected`, `D7` `geofence_footprint_hold`) |
| Post-termination dispatches / TF multi-parent conflicts | **`0` / `0`** across all 12 live runs |
| Stop verification (4 Group A sessions) | **`2 / 4` normal stops verified** (`A3`, `A4`); `2 / 4` fallback invoked & verified (`A1` `chassis_observer_clock_duplicate`, `A2` `wheel_not_sustained` `0.93 s`, bounded `17.29 / 17.26 Hz`) |
| Corrected artificial E1/E2 exact polygon clearance | `E1`: **`0.4920 m`** (old `0.4920 m`) · `E2`: **`0.2135 m`** (old `0.2179 m`) · `0` contacts (artificial fixtures only!) |
| Exact `5.0 s` SE(2) RPE regression (`0.0, 4.9, 5.2 s`) | Old `5.2 m` → New **`5.0 m`** (exact analytical match) |
| Isolated XML-backed functional regression suite (`ROS_DOMAIN_ID=99`) | **`312 / 312` passed, `0` failed, `0` skipped** (duplicate CTest wrappers excluded!) |
| Natural world GLB collision audit (`terrain_with_vegetation.glb`) | **`56,123,490` tris** (`VISUAL == COLLISION`, **no selective vegetation removal**) |

> See also [confirmed_defects.md](confirmed_defects.md) and [limitations.md](limitations.md).

---

## 2. Explicit Subsystem Verdicts

| Subsystem | Verdict | Evidence Basis |
| --- | --- | --- |
| Sensor validity | **SUPPORTED** | Pure-C++ `SensorFreshnessState` wired into `fuser_node.cpp`; `28/28` `ugv_estimation` GTests + `9/9` real compiled `fuser_node` fault-injection tests PASS |
| Stopping verification | **PARTIALLY SUPPORTED** | Explicit observer-clock vs source-timestamp vs contradictory classification verified fail-closed; passive front-wheel scrub (`A2`) and unstamped `/ground_truth/pose` duplicates (`A1`) remain open |
| Session termination | **SUPPORTED** | `WatchdogV3` integrated into `nav_supervisor.py`; `0` post-term dispatches across all 12 runs; `C1`–`C3`, `C6` all cleanly `TERMINATED` |
| Geometric containment | **SUPPORTED** | D6 centroid loop eliminated live (`6 → 1` dispatches), `D7` footprint-boundary hold verified live (`0` dispatches), exact polygon-polygon clearance catches `(0.68,0)` overlap |
| Measurement integrity | **PARTIALLY SUPPORTED** | Hardcoded `seed=0` recovered, exact-time RPE fixed (`5.2 → 5.0 m`), corner-only clearance replaced; natural world contact sensor remains absent |
| Reproducibility | **SUPPORTED** | `312/312` clean-checkout XML/pytest suite (`ROS_DOMAIN_ID=99`), strictly parseable runtime YAMLs, dynamic manifests, zero hardcoded results |

---

## 3. Existing Natural Obstacles Addendum Findings (`baked_world`)

- **`models/baked_world/model.sdf` uses the identical `2,326,167,712`-byte `terrain_with_vegetation.glb` (`56,123,490` triangles, `1` node `Terrain`, `1` mesh `Grid`, `37` materials) for BOTH `<visual>` and `<collision>`.**
- Triangle breakdown (`fig30`): `Draca_*` trees **`32.71M` (`58.29%`)**, boulders/rocks **`14.57M` (`25.96%`)**, succulents/agave/yucca/cholla **`5.28M` (`9.42%`)**, bushes/shrubs **`2.46M` (`4.39%`)**, other bark/obj **`0.55M` (`0.98%`)**, `DesertSand` terrain **`0.54M` (`0.96%`)**.
- **Zero selective vegetation collision removal** exists in the actual SDF asset.
- Prior zero-contact claims covered **only the artificial E1/E2 box/wall fixtures** (`natural_world_contact_monitored=False`).
- Streaming GLB proximity scan (`natural_obstacles_scan.json`, `natural_obstacle_audit.csv`, `fig29`, `fig31`) found collidable vegetation **directly inside/at Alpha's footprint at all three historical immobilization locations**:
  - `Task13_14_immob (15.605, 0.89, z=8.24)`: `cheiridopsis_succulent` at **`0.684 m`** (inside `0.685 m` front bumper) + flower at `0.945 m`.
  - `Task31_B1_end (137.227, -24.651, z=3.36)`: `yacca_leaf_01_3Mat` at **`0.133 m`** (`z=4.59 m`, `1.23 m` tall) + `yacca_leaf_02_4Mat` at `0.287 m`.
  - `Task31_C1_end (140.610, -24.358, z=3.46)`: `yacca_leaf_01_3Mat` at **`0.223 m`** (`z=4.51 m`, `1.05 m` tall) + `yacca_leaf_02_4Mat` at `0.759 m`.
  - Note: proximity establishes strong geometric coincidence with collidable vegetation; direct Bullet contact events against `terrain_with_vegetation_collision` remain unrecorded because `baked_world/model.sdf` has no contact sensor.

---

## 4. Answers to All 20 Mandatory Final Questions (P13)

1. **Were all Task 31 aggregate results reproduced?** Yes (`task31_targeted_audit.csv`, `fig01`): `10` sessions, `34` wps, `30 SUCCEEDED`, `25 <= 2.0 m`, `10 <= 1.0 m`, `967.4729 m` GT, `913` TRN, `6/10` full normal-stop sessions, sequence `10/10, 7/10, 6/10, 1/2, 1/2`.
2. **Why did C1 continue after prolonged immobilization?** `SBLPGoalGenerator` treats `goal_timeout` cancellations as single-goal cancels (clearing `busy=False` to pick the next waypoint), and `WatchdogV3` was NOT running in Task 31.
3. **Was an independent safety watchdog actually active?** No in Task 31 (`run_task31_campaign.sh` never imported `WatchdogV3`). Yes in Task 32 (`nav_supervisor.py --enable-watchdog`).
4. **Was stale wheel freshness resurrection reproduced?** Yes and eliminated in C++ (`fuser_node.cpp` / `SensorFreshnessState`, `fig06`): `t=3.02` & `3.06` stay `cov_vx=1e6, vx=0.0`.
5. **Does invalid telemetry remain invalid until recovery?** Yes (`B4`, `B0`, `B1`–`B3`, `fig05`–`fig10`).
6. **Can invalid sensors establish a valid initial state?** No (`B4_invalid_first_wheel` rejected in compiled `fuser_node` and GTest `InvalidFirstWheelObservationCannotInitialize`).
7. **Are unavailable measurements distinguishable from ZUPT?** Yes (`SensorFreshnessState::is_observed_zupt()` returns `false` unless fresh and valid; unavailable velocity publishes `cov=1e6`).
8. **Can a terminated session dispatch another waypoint?** No (`0` post-term dispatches across all 12 live runs; `SBLPSessionManager` latches `TERMINATED`).
9. **Are cancellation acknowledgements independently measured?** Yes (`cancel_req_t_s`, `cancel_resp_t_s`, `cancel_uuid_matched` recorded separately from terminal action status).
10. **Are all final stops verifiable?** No — `A1_stationary` tripped `chassis_observer_clock_duplicate` and `A2_short_straight` tripped `wheel_not_sustained` (`0.93 s`); both verified cleanly in bounded `17.3 Hz` emergency fallback.
11. **Are observer timestamp duplicates handled correctly?** Yes (`fig15`): classified explicitly as `chassis_observer_clock_duplicate`, `chassis_duplicate_identical_pose`, or `chassis_contradictory_duplicate_timestamp`, always fail-closed.
12. **Was the D6 centroid loop eliminated?** Yes (`fig18`): Task 32 `D2_shrink_invalidates` dispatched **`1`** goal (down from `6`), and `D3_centroid_hold` dispatched **`0`**.
13. **Are dynamic region changes evaluated consistently?** Yes (`fig20`–`fig21`): missing/stale TF or footprint outside polygon latches `_geofence_hold_reason` and cancels active/pending goals.
14. **Was the clearance counterexample reproduced and fixed?** Yes (`fig22`): `(0.68,0)` `0.10×0.10` old corner-only `+0.355 m`, new exact polygon `0.000 m, intersects=True`.
15. **What are the corrected historical E1/E2 clearances?** `E1`: `0.4920 m` (was `0.4920 m`); `E2`: `0.2135 m` (was `0.2179 m`), artificial fixtures only (`fig23`).
16. **Is the five-second SE(2) RPE genuinely time-exact?** Yes (`fig24`): interpolates both GT and map poses to exact `t_i + 5.0 s`, returning `5.0 m` on `0.0, 4.9, 5.2 s` (was `5.2 m`).
17. **Are all session seeds and configurations recoverable?** Yes — all `10` Task 31 continuous seeds recovered from `sblp_events.jsonl` (`metrics.json`), and `6/6` runtime YAMLs parse strictly via `yaml.safe_load()`.
18. **Which raw streams remain unavailable?** Natural-world `terrain_with_vegetation_collision` contacts (no sensor on `baked_world`), and source-stamped ROS `/ground_truth/pose` (bridged as unstamped `Pose`; `/world/thar_desert/dynamic_pose/info` holds source stamps).
19. **Which safety limitations remain unresolved?** See [limitations.md](limitations.md).
20. **Which claims are justified by the current evidence?** Sensor freshness, latched session termination, D6/footprint geofence integrity, exact clearance, and exact-time RPE are verified. Natural-world collision-free navigation and multi-robot readiness are **not** yet claimed.

---

## 5. Reproduction

```bash
cd <WORKSPACE>
source /opt/ros/jazzy/setup.bash && source install/setup.bash
ROS_DOMAIN_ID=99 colcon test --packages-select ugv_estimation ugv_local_dem ugv_obstacle ugv_trn bot_navigation
ROS_DOMAIN_ID=99 python3 tools/sim_test_supervisor/task32_fuser_live_fault_test.py
ROS_DOMAIN_ID=99 PYTHONPATH=".:src/2_ugv_fleet_brain/ugv_terramechanics:src/2_ugv_fleet_brain/sblp_planner:${PYTHONPATH:-}" python3 -m pytest -q tools/sim_test_supervisor
ROS_DOMAIN_ID=99 python3 -m pytest -q src/2_ugv_fleet_brain/sblp_planner/test
PYTHONPATH="tools/sim_test_supervisor:src/2_ugv_fleet_brain/sblp_planner:${PYTHONPATH:-}" python3 tools/sim_test_supervisor/task32_report.py
```
