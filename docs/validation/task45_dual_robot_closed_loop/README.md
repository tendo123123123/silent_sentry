# Task 45 — Dual-Robot Closed-Loop Simulation, Localization Repeatability and Measurement Integrity

- **Baseline commit:** `030f922d8c4a1380efd581c048f54181454c64b0` (Task 44 M2)
- **Milestone 1 commit:** `5fedb13e8bcc8e1281941cd3c381c88cc8f270eb` (Nav2/SBLP namespace isolation, causal timeline, replay v4, P0 audit)
- **Configuration:** `localization_profile:=task24`, `zero_delta_debounce_s:=0.10` (production default kept `0.0`)
- **Dual-robot middleware config:** CycloneDDS `MaxAutoParticipantIndex=240` on `lo`, single global `/clock` publisher bridged on Alpha only

## Summary of Key Results

- **P0 Targeted Task 44 Audit (`independent_audit.csv`):** 10/10 findings `CONFIRMED` directly against Task 44 retained raw files.
- **P1 Causal Measurement Corrections (`task45_measurement.py`, `corrected_goal_timeline.csv`, `stop_verification_results.csv`):** Implemented strictly causal 14-event timelines, earliest causal sustained-stop verification (`verified_stop_sim_s > stop_request_sim_s`, `1.01–1.43 s` latency), and split TF provenance RMSE tracking (`exact` vs `fallback`).
- **P2 Localization Repeatability (`localization_repeatability.csv`, `wheel_odometry_decomposition.csv`):** Completed missing `r3` paired 80 m trials on both `seed42_eb80` and `seed2026_wb80`. Across **9 clean paired trials**:
  - `terra/GT` improved **9/9 (100%)** toward Bekker `0.9560` (`0.9216–0.9422 → 0.9555–0.9678`).
  - `map_rmse` improved **8/9 (88.9%)**.
  - All **6/6** 80 m candidate trials finished **`0.3326–0.5572 m`** vs baseline `0.7224–1.3155 m` (`seed42 r3`: `1.3155 → 0.4284 m`, `seed2026 r3`: `1.2560 → 0.3326 m`).
- **P3 Complete Dual-Robot Isolation (`dual_robot_interface_inventory.csv`):** Full independent stacks (`/alpha/*` and `/beta/*`, including `ugv_obstacle_node`, Nav2 lifecycle servers, APF controller, and SBLP) passed endpoint/GID auditing with **0 missing topics** and **0 overlapping GIDs**.
- **P4 Controlled Dual-Robot Closed-Loop Campaign (`R1–R10`, `dual_robot_navigation_results.csv`, `dual_robot_fault_isolation.csv`):** **10/10 PASS**:
  - `R1`: Both stationary with full Nav2 stacks (`0` missing endpoints, `0` GID overlap).
  - `R2`: Alpha `SUCCEEDED` (`1.851 m`, `stop=True`), Beta moved `0.0000 m`.
  - `R3`: Beta `SUCCEEDED` (`2.1257 m`, `stop=True`), Alpha moved `0.0000 m`.
  - `R4`/`R5`: Independent Nav2 cancel (`CANCELED`, `cancel_rc=0`, `stop=True`).
  - `R6`: Both accepted Nav2 SBLP actions (`acc=(True,True)`); terminating Beta yielded `states=(ACTIVE, TERMINATED)`.
  - `R7`: Beta bridge interrupted (`beta_imu=0`, `alpha_imu=312` undisturbed).
  - `R8`: Separate independent `D5` (`b_imu_post_remove=0`, `b_navsat_post_remove=9`) and `D6` (`d6_imu=(300,300)`, `gz={1,1}`).
  - `R9`: Simultaneous dual-robot navigation: Alpha `SUCCEEDED` (`1.9106 m`), Beta `SUCCEEDED` (`2.0071 m`), `min_sep=31.40 m` (initial run `22.78 m`), `0` crossings.
  - `R10`: Repeat simultaneous dual-robot navigation: Alpha `SUCCEEDED` (`1.7165 m`), Beta `SUCCEEDED` (`1.6980 m`), `min_sep=31.39 m`, `0` crossings.
- **Native Gazebo Sensor Post-Despawn:** `/alpha/imu = 0`, `/beta/imu = 0`, while **`/alpha/navsat = 63`** and **`/beta/navsat = 11`** stale native publishers persist across despawns.
- **P5 Natural Obstacle & Failure Diagnostics (`natural_obstacle_failure_analysis.csv`):** Documented `seed42_w003` (`WatchdogV3` `oscillating_no_progress`), `seed777_w002/w003` (`est_err ≤ 2.0 m` boundary vs `1.40–1.75 m` loc discrepancy), `heldout_ne` (reproducible `bt_navigator` abort at `(36.6–36.7, 26.4)`), and historical `B5_dracaena` (`ABORTED`, `0.01 m` moved).
- **P6 Strict Replay v4 & Regression (`replay_verification.json`, `regression_test_results.json`):** **10/10 deliberate corruptions rejected**; **456/456 tests passed** (`ROS_DOMAIN_ID=99`: `84` GTest + `281` `sim_test_supervisor` + `54` `sblp_planner` + `24` `silent_sentry_eval` + `13` `silent_sentry_recorder`).

## Mandatory 15 Final Verdict Answers

1. **Was the historical odometry discrepancy explained?** `SUPPORTED` — heavier synchronous SBLP/param-dump load produced more out-of-phase zero-delta `joint_states` ticks than controlled baseline runs (`0.8619–0.8862` vs `0.9216–0.9422`).
2. **Is `0.10 s` debounce repeatable across routes?** `SUPPORTED` — improved `terra/GT` on **9/9** pairs, `map_rmse` on **8/9** pairs, and beat baseline physical error on **6/6** 80 m trials (`0.3326–0.5572 m`).
3. **Were causal stop timestamps corrected?** `SUPPORTED` — `verified_stop_sim_s > stop_request_sim_s` on every recorded stop (`1.01–1.43 s` latency), never substituting `t_stop_req`.
4. **What percentage of TF measurements were exact?** `PARTIALLY SUPPORTED` — Task 44 P6 had `4,029 / 6,669 = 60.41%` exact TF lookups (`2,640` fallback).
5. **Are both complete navigation stacks isolated?** `SUPPORTED` — `0` missing required topics and `0` overlapping GIDs across `/alpha/*` and `/beta/*` (with `MaxAutoParticipantIndex=240` and single Alpha `/clock` bridge).
6. **Can either robot move independently?** `SUPPORTED` — `R2` (`beta_move=0.0000 m`) and `R3` (`alpha_move=0.0000 m`) both `SUCCEEDED`.
7. **Can either robot stop independently?** `SUPPORTED` — causal sustained-stop verification passed independently across `R2, R3, R4, R5, R9, R10`.
8. **Can either robot cancel an accepted navigation action without affecting its peer?** `SUPPORTED` — `R4`, `R5` (`cancel_rc=0, CANCELED`) and `R6` (accepted Nav2 SBLP actions: `alpha=ACTIVE, beta=TERMINATED`).
9. **Did sensor faults remain localized?** `SUPPORTED` — `R7` interrupted Beta's bridge (`beta_imu=0`) while Alpha received `312` healthy IMU msgs undisturbed.
10. **Was simultaneous navigation demonstrated?** `SUPPORTED` — `R9` and `R10` both achieved simultaneous `SUCCEEDED` for Alpha & Beta inside disjoint boxes (`min_sep ≥ 22.78 m` / `31.39 m`).
11. **Were any footprint containment violations observed?** `SUPPORTED` (zero violations) — `0` movement-induced crossings across all `R1–R10` stages.
12. **How many physical arrivals achieved 1 m and 2 m?** `SUPPORTED` — On P2 80 m candidate trials: **6/6 ≤ 1 m** (`0.33–0.56 m`). On Task 44 P6: `5/15 ≤ 1 m`, `12/15 ≤ 2 m`. On Task 45 `R9`/`R10` simultaneous runs: `3/4 ≤ 2 m` (`1.698–2.007 m`, `R9` Beta `0.007 m` over `2.0 m`).
13. **Which natural obstacle failures remain unresolved?** `SUPPORTED` — `seed42_w003` oscillation, `heldout_ne` reproducible abort at `(36.6–36.7, 26.4)`, and historical `B5_dracaena` rejection remain frozen by scope.
14. **Did strict replay reject every deliberate corruption?** `SUPPORTED` — **10/10** deliberate corruption cases rejected in `test_task45_integrity.py`.
15. **Is Silent Sentry ready for controlled continuous multi-robot simulation?** `PARTIALLY SUPPORTED` — Disjoint dual-robot closed-loop navigation is verified (`10/10` stages); native Gazebo NavSat leaks (`63`/`11`), shared-space collision avoidance, and cooperative planning remain to be resolved before unrestricted patrol.

## Artifacts

- CSVs: `independent_audit.csv`, `localization_repeatability.csv`, `wheel_odometry_decomposition.csv`, `corrected_goal_timeline.csv`, `tf_provenance.csv`, `dual_robot_interface_inventory.csv`, `dual_robot_navigation_results.csv`, `dual_robot_fault_isolation.csv`, `command_authority_results.csv`, `stop_verification_results.csv`, `natural_obstacle_failure_analysis.csv`
- JSONs & Docs: `metrics.json`, `experiment_manifest.json`, `replay_verification.json`, `regression_test_results.json`, `limitations.md`
- Figures: `figures/fig01_dual_architecture.png` through `figures/fig14_regression_and_replay.png`
