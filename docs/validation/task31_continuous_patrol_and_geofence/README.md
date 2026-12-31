# Task 31 — Continuous SBLP + APF Patrol, Geofence Integrity, and Multi-Waypoint Gazebo Validation

- **Starting commit:** `160e267a9bb941f54f8a38910da65415e4be90e5` (Task 30 Milestone 2)
- **Milestone 1 commit (geofence G1/G2, fuser stale-wheel guard, bounded 20 Hz emergency stop, multi-wp metrics, tests):** `eff838e2985d23a0f66594a469ca28e51435e2ca`
- **Milestone 2 commit (fail-closed runner, frozen Group F seeds, live geofence fixtures):** `23d07cf68efa5aa2e7f64de7d755aa97f8c41583`
- **World / Robot:** Persistent headless Gazebo Harmonic `thar_desert` (Bullet-Featherstone 100 Hz, `RTF ≈ 1.0002`), robot `alpha`
- **ROS domains:** Live campaign `ROS_DOMAIN_ID=0` · Isolated regression tests `ROS_DOMAIN_ID=99`
- **Configuration:** `launch_rviz:=false`, `launch_visualizer:=false`, `localization_profile:=task24`, `timestamp_source:=header_stamp`, `enable_timing_diagnostics:=true`, `use_sim_time:=true`, `xy_goal_tolerance:=2.0 m`
- **Pre-registered Group F unseen seeds (frozen before execution):** `[314, 9001, 1337]`

---

## 1. Headline Results (`24 / 24` Live Gazebo Runs, Zero Resets Within Sessions)

| Metric | Value |
| --- | --- |
| Total live Gazebo runs | **`24`** (`5` Grp A + `5` Grp B + `2` Grp C + `5` Grp D + `4` Grp E + `3` Grp F unseen) |
| Continuous Group B (`5` seeds, `3` wp/run) | **`14 / 15` (`93.3%`) `SUCCEEDED`**, **`11 / 15` (`73.3%`) `<= 2.0 m`**, `3 / 5` full `3/3` sessions (`B2`, `B3`, `B4`) |
| Endurance Group C (`2` seeds, `5` wp/run) | **`7 / 10` (`70.0%`) `SUCCEEDED`**, **`6 / 10` (`60.0%`) `<= 2.0 m`** (`C2`: **`5/5` `<= 1.57 m`**; `C1`: dune immob `w003–w005`) |
| Frozen Unseen Group F (`3` seeds, `3` wp/run) | **`9 / 9` (`100%`) `SUCCEEDED`**, **`8 / 9` (`88.9%`) `<= 2.0 m`** (`3/3` normal stops) |
| All Continuous Waypoints (`B + C + F`) | **`30 / 34` (`88.2%`) `SUCCEEDED`**, **`25 / 34` (`73.5%`) `<= 2.0 m`** (`10 / 34 <= 1.0 m`) |
| Canonical TRN → Fuser conservation | **`1,287 / 1,287` matched, `0` unmatched** |
| Geofence violations (est & GT rotated URDF footprint) | **`0` estimated, `0` physical** across all runs |
| Obstacle contact hits (`E1`, `E2`, healthy zero-contact) | **`0` hits** (`E1` min surface clearance `0.49 m`, `E2` `0.22 m`) |
| Stop verification (`20` sessions with stop verifier) | **`17 / 20` normal stops verified**, `3 / 20` fallback invoked (`B1`, `C1` failed fallback on `chassis_duplicate_timestamp`; `E2` verified in fallback) |
| Emergency fallback command rate | Reduced **`1,076.4 / 1,000.3 Hz` → `18.1 / 17.6 Hz`** (`~60×`) |
| Post-termination SBLP dispatches / TF conflicts | **`0` / `0`** |
| Isolated XML-backed functional regression tests | **`288 / 288` passed, `0` failed, `0` skipped** (`65` GTest + `223` pytest, `ROS_DOMAIN_ID=99`) |

> See also [confirmed_defects.md](confirmed_defects.md) and [limitations.md](limitations.md).

---

## 2. Explicit Subsystem Verdicts

| Subsystem | Verdict | Evidence Basis |
| --- | --- | --- |
| Single-waypoint navigation | **SUPPORTED** | Task 30 Group D `7/7 <= 2.0 m`; Task 31 Group A `5/5` clean normal stops |
| Continuous SBLP patrol | **PARTIALLY SUPPORTED** | `30/34` `SUCCEEDED`, `25/34 <= 2.0 m`; unseen `9/9` `SUCCEEDED`, `8/9 <= 2.0 m`; dune immob in `B1` & `C1` |
| APF obstacle avoidance | **PARTIALLY SUPPORTED** | `0` obstacle contacts (`E1`, `E2`), clean detour around 6 m wall; tight 180° dune turns diverged (`B1 w003`) |
| Localization endurance | **PARTIALLY SUPPORTED** | `C2` (`5/5`, `98.6 m`) stayed `< 2.2 m`; `C1` wheel-spin + `560 s` TRN outage drifted to `45.86 m` |
| Geofence integrity | **SUPPORTED** | Defects G1/G2 fixed & verified live (`D1`, `D2`, `D5`, `D7`); `0` est/GT footprint violations (minor D6 recovery loop open) |
| Sensor and stop safety | **PARTIALLY SUPPORTED** | Fuser stale-wheel guard & `20 Hz` emergency cadence fixed; `17/20` normal stops; passive front-wheel scrub & stall detector unobservability remain open |
| Readiness for multi-robot simulation | **NOT SUPPORTED** | Resolve dune immobilization recovery, reverse-capable turnaround, TRN East-edge outages, D6 recovery short-circuit, and stall detector observability first |

---

## 3. Answers to All 20 Final Report Questions

1. **Were Task 30's seven physical Group D arrivals reproduced?** Yes (`18/18` P0 items in `task30_targeted_audit.csv`, `fig01`): `7/7 SUCCEEDED`, `7/7 <= 2.0 m`, `6/7 <= 2.0 m` with normal stop, `376.4610 m` GT 2D, `352.7550 m` terra, `430` TRN matched, `1.1118 m` mean settled physical error.
2. **How much accuracy came from localization/stopping-error cancellation?** Substantially. All `7/7` Task 30 Group D runs showed partial cancellation (`angle(loc, est) = 7.1°–30.0°`), with `4/7` having `loc > 2.6 m` (`2.604–3.470 m`) yet `phys <= 1.577 m`. Same pattern appears across Task 31 (`fig04`–`fig06`).
3. **Are action-result and settlement measurements now genuinely independent?** Yes (`fig03`). Intermediate waypoints keep `settled_gt = null` (`intermediate_no_settlement`); final waypoints store `result_pose`, `normal_stop_gt`, `fallback_stop_gt`, and `settled_gt` separately.
4. **Why did the Task 30 emergency fallbacks occur?** Direct evidence from `B1_patrol3_s42/raw_streams/wheel_stop_raw.jsonl` (`fig07`): chassis moved `0.2 mm` while **only passive front wheels** (`front_left -0.16 rad/s`, `front_right +0.44 rad/s`) scrubbed during steering recentering, breaking `min_sustained_s = 1.0 s`.
5. **Is emergency stop command publication properly bounded?** Yes (`fig08`). Bounded simulation-time cadence (`0.05 s`, `20 Hz`) reduced rate from `1,076.4 / 1,000.3 Hz` to **`18.1 Hz` (`B1`) and `17.6 Hz` (`C1`)** (`~60×` reduction).
6. **Does stale sensor validity propagate correctly through localization?** Yes (`fig09`). `terramechanic_odometry` bounds blackout drift to `0.250 m` with `is_zupt=False` and `vel_var=1e6`, and `FuserNode::wheel_callback()` now rejects `vel_var >= 1e5` without refreshing `last_wheel_time_` or feeding `accel_accum_`.
7. **Does the current stall detector distinguish immobilization from normal motion?** **No** (`fig10`, `fig11`). Aggregate time-weighted confusion matrix across all 24 runs: `TP = 58.0 s`, `FP = 1,914.7 s`, `FN = 754.0 s`, `TN = 1,640.3 s` (`precision_time = 2.9%`, `recall_time = 7.1%`). Constant-speed travel and wheel spinning are fundamentally unobservable from IMU+wheels alone.
8. **Was the concave geofence crossing reproduced and corrected?** Yes (`fig12`, `fig13`). Exact segment-polygon containment (`segment_in_polygon()`) rejects `(1,5)→(9,5)` across notch `[5.3, 5.7]×[4, 10]` regardless of CW/CCW orientation or sampling spacing.
9. **Are invalid configuration updates fully atomic?** Yes (`fig14`). `apply_micro_burst()` validates all fields before mutating state; rejected live in `D5_invalid_update` (`state unchanged`).
10. **Can APF deviation violate a geofence despite valid candidates?** Yes conceptually (documented in `fig15`); candidate validation is a selection filter, not a physical guarantee. An independent rotated-URDF footprint monitor (`1.37 × 0.81 m`, `fig16`) tracks estimated and GT boundary distances separately.
11. **How many continuous SBLP waypoints were generated, dispatched, completed, and physically reached?** Across `B + C + F` (`10` sessions): `34` dispatched & terminal outcomes (`30 SUCCEEDED`, `4 CANCELED`, `0 ABORTED`), `25/34` physically `<= 2.0 m` (`10/34 <= 1.0 m`).
12. **How many entire continuous patrol sessions succeeded (`all wps SUCCEEDED & <= 2.0 m`)?** Group B: `3/5` (`B2`, `B3`, `B4`); Group C: `1/2` (`C2`); Group F unseen: `2/3` (`F1`, `F2`, while `F3` had `3/3 SUCCEEDED` with `w003` slightly over `2.0 m`).
13. **Does localization degrade across successive waypoints without reset?** When mobile inside the well-mapped terrain basin (`B2`, `B4`, `C2`, `F1`, `F2`), error stayed bounded (`~0.7–2.3 m`, `fig26`). Under dune wheel-spin + TRN outage (`B1`, `C1`), error grew unbounded (`14.61 m`, `45.86 m`).
14. **Does TRN continue providing useful corrections during continuous operation?** Yes where terrain is observable (`1,287 / 1,287` matched, `0` unmatched across all 24 runs; `B2: 134`, `C2: 128`, `B4: 98`), with notable outages near `x ≈ 133 m` (`tail_outage_s` `220 s` in `B1`, `560 s` in `C1`, `fig27`).
15. **Were any estimated or physical geofence violations observed?** **`0`** estimated footprint violations and **`0`** GT footprint violations across all runs (`fig17`).
16. **Were any obstacle contacts observed?** **`0`** (`E1` & `E2`, healthy `observed_zero_contact`, min surface clearance `0.49 m` & `0.22 m`, `fig30`).
17. **Was normal stopping reliable without fallback?** **`17 / 20` (`85%`)** verified normal stops without fallback. The `3` fallback invocations were `B1_patrol3_s42` (`0.32 s` normal, fallback failed `chassis_duplicate_timestamp`, `18.09 Hz`), `C1_endure5_s42` (`0.36 s` normal, fallback failed `chassis_duplicate_timestamp`, `17.59 Hz`), and `E2_wall_blocked` (`0.93 s` normal `wheel_not_sustained`, fallback `verified_stopped`, `18.30 Hz`) (`fig07`, `stop_verification_results.csv`).
18. **What area coverage and revisit behavior were observed?** Descriptive fixed-grid coverage (`fig32`–`fig34`, `patrol_coverage_results.csv`): unique visited area scales cleanly with grid resolution (`2 m` vs `5 m`), with low revisit fraction (`0.0–0.014` in `B3`) over short 3–5 wp paths.
19. **Did the frozen configuration generalize to unseen seeds?** Strongly on mobility (`fig35`): `F1_s314`, `F2_s9001`, `F3_s1337` achieved **`9/9` (`100%`) `SUCCEEDED`**, **`8/9` (`88.9%`) `<= 2.0 m`**, **`3/3` verified normal stops**, `0` authority violations.
20. **What limitations remain before multi-robot Gazebo integration?** See [limitations.md](limitations.md): dune wheel-spin immobilization recovery, reverse-capable Ackermann turnaround, East-boundary TRN coverage, stall-detector observability, D6 centroid-recovery short-circuit, and unstamped `/ground_truth/pose` duplicate handling during fallback verification.

---

## 4. Committed Artifacts & Reproduction

- **CSVs:** `task30_targeted_audit.csv`, `waypoint_lifecycle.csv`, `physical_arrival_results.csv`, `arrival_error_decomposition.csv`, `session_results.csv`, `geofence_geometry_tests.csv`, `geofence_compliance.csv`, `continuous_patrol_results.csv`, `patrol_coverage_results.csv`, `stall_confusion_matrix.csv`, `sensor_freshness_results.csv`, `trn_correction_accounting.csv`, `stop_verification_results.csv`, `command_authority_results.csv`, `obstacle_contact_results.csv`, `holdout_results.csv`
- **JSONs:** `metrics.json`, `experiment_manifest.json`, `regression_test_results.json`, `resource_summary.json`, `stall_observability_synth.json`
- **Clean strictly parseable YAMLs:** `runtime_configs/runtime_params_*.yaml` (`6/6` pass `yaml.safe_load()`)
- **Figures:** `fig01_*.png` through `fig39_*.png` (`39` original visually verified PNGs)
- **Raw local streams (`runs/`):** excluded from Git by policy.

```bash
cd <WORKSPACE>
source /opt/ros/jazzy/setup.bash && source install/setup.bash
ROS_DOMAIN_ID=99 colcon test --packages-select ugv_estimation ugv_local_dem ugv_obstacle ugv_trn bot_navigation
ROS_DOMAIN_ID=99 PYTHONPATH=".:src/2_ugv_fleet_brain/ugv_terramechanics:src/2_ugv_fleet_brain/sblp_planner:${PYTHONPATH:-}" python3 -m pytest -q tools/sim_test_supervisor
ROS_DOMAIN_ID=99 python3 -m pytest -q src/2_ugv_fleet_brain/sblp_planner/test
(cd tools/silent_sentry_eval && ROS_DOMAIN_ID=99 python3 -m pytest -q)
(cd tools/silent_sentry_recorder && ROS_DOMAIN_ID=99 python3 -m pytest -q)
PYTHONPATH="tools/sim_test_supervisor:src/2_ugv_fleet_brain/ugv_terramechanics:src/2_ugv_fleet_brain/sblp_planner:${PYTHONPATH:-}" python3 tools/sim_test_supervisor/task31_report.py
```
