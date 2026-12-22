# Task 30 — Full-Stack Gazebo Navigation Validation, Sensor Freshness and Independent Safety Verification

- **Starting commit:** `32240e5c74fcc7201b0b491ca72bbc6ffb2128d2` (Task 29 Milestone 2)
- **Milestone 1 commit (implementation + safety runner + unit tests):** `b7fea1bb300f22381816646ddc070fe42486307a`
- **World / Robot:** Persistent headless Gazebo Harmonic `thar_desert` (Bullet-Featherstone 100 Hz, `RTF ≈ 1.0001`), robot `alpha`
- **ROS domains:** Live campaign `ROS_DOMAIN_ID=0` · Isolated regression tests `ROS_DOMAIN_ID=99`
- **Visualization:** Explicitly disabled (`launch_rviz:=false`, `launch_visualizer:=false`)
- **Scope:** Generic simulation software correctness, sensor freshness, measurement integrity, safety validation, and full-stack repeatability. TRN matching parameters, APF behavior, SBLP sampling, goal tolerances, vehicle geometry, simulation physics, and the research manuscript remain unchanged.

---

## 1. Key Numerical Summary

| Metric | Value |
| --- | --- |
| Total clean full-stack Gazebo runs | `16` (`A1`, `A4`, `B1`, `C_cancel`, `C1_term`, `7` Group D `header_stamp`, `E1`, `E2`, `2` legacy `reception_clock` controls) |
| Group D `header_stamp` physical arrivals `<= 2.0 m` | **`7 / 7`** (`mean = 1.1118 m`, `max = 1.5925 m`, `min = 0.6941 m`) |
| `B1_seq_3goal` individual goals `<= 2.0 m` | **`3 / 3 SUCCEEDED`** (`g01 = 0.8597 m`, `g02 = 1.8022 m`, `g03 = 1.6804 m` / settled `1.6599 m`) |
| Final verified simultaneous wheel+chassis stops | **`16 / 16`** (`14 / 16` normal stop, `2 / 16` emergency fallback: `D5_seed777`, `E1_box_inline`) |
| TF multi-parent conflicts | **`0 / 16`** runs (`publish_tf: false` verified in `runtime_configs/runtime_params_madgwick.yaml`) |
| Canonical TRN → Fuser conservation | **`692 / 692` matched, `0` unmatched** across all 16 runs |
| P2 production-event replay (`A1_goal_6_6`, `6,397` events) | `max_err = 7.0 µm`, `mean_err = 4.0 µm`, `determinism_max_diff = 0.0 m` |
| P2 production-event replay (`A1_goal_6_6_legacy`, `6,585` events) | `max_err = 7.0 µm`, `mean_err = 3.0 µm`, `determinism_max_diff = 0.0 m` |
| Defect A synthetic `2.0 s` `/joint_states` blackout | Pre-fix `+1.000 m` drift → Fixed `0.250 m` (bounded by `0.5 s` freshness timeout), `is_zupt=False` |
| Isolated XML-backed functional regression tests | **`278 / 278` passed, `0` failed, `0` skipped** (`65` GTest + `213` pytest, `ROS_DOMAIN_ID=99`) |

> Separate linter note: `fleet_bringup` passed `lint_cmake`, `pep257`, and `xmllint`; `flake8` reported `9` pre-existing `Q000` quote-style warnings in `scripts/generate_bridge_config.py` (untouched).

---

## 2. Full-Stack Campaign Results (`full_stack_accounting.csv`)

Compact tables committed in this directory:
- `full_stack_accounting.csv` — complete per-run accounting across all `16` runs (49 columns covering paths, errors, timing, stall agreement, TRN conservation, authority, stops, cancel UUID match, and contact health)
- `b1_individual_goals.csv` — individual `B1_seq_3goal` waypoint outcomes
- `repeatability_summary.csv` — paired `D1 rep1/rep2`, `D4 rep1/rep2`, `A1/A1_legacy`, and `D1/D1_legacy`
- `timing_observer_vs_prod.csv` — external observer vs production internal duplicate timestamps and max gaps
- `trn_canonical_accounting.csv` — TRN published vs fuser applied/gated vs unmatched counts
- `stall_agreement.csv` — `/terramechanic/stall_active` false-positive rate vs GT motion
- `p2_replay_summary.json`, `metrics.json`, `regression_test_results.json`, `experiment_manifest.json`
- `runtime_configs/runtime_params_*.yaml` — `6/6` validated active node YAML dumps (paths sanitized to `<WORKSPACE>/`)

---

## 3. Answers to the 17 Final Validation Questions

1. **Were global process-name-based kills eliminated?** Yes. `tools/sim_test_supervisor/run_task30_campaign.sh` records exact PID/PGID/SID and `/proc/<pid>/stat` `start_ticks` in `owned_procs.jsonl` and signals only verified owned process groups. Preflight checks are read-only.
2. **Are previous experiment directories preserved without overwrite?** Yes. `eval_helpers.allocate_unique_run_dir()` allocates unique non-overwriting run directories; all historical `task25`–`task29` directories remain untouched.
3. **Were both visualization mechanisms disabled?** Yes. Every run passed `launch_rviz:=false launch_visualizer:=false`.
4. **Was single-publisher command authority verified before motion?** Yes. Every run verified `/velocity_smoother` endpoint identity and GID (`active_topic_gids.txt`), with `0` duplicate node names and `0` unauthorized publishers before motion.
5. **Were Defect A (stale integration during `/joint_states` blackout) reproduced and fixed?** Yes. Pre-fix integrated `+1.000 m` during a `2.0 s` blackout at `0.5 m/s`. After adding `joint_state_stale_timeout_s=0.5` and `imu_stale_timeout_s=0.5`, drift is bounded at `0.250 m`, `last_odom_valid=False`, `is_zupt=False` (distinct from observed ZUPT), velocity output zeros with `1e6` variance, and recovery occurs on fresh data (`fig08`).
6. **Were Defect B (mixed clock domain and stale diagnostic retention) fixed?** Yes. `_select_timestamp()` now uses an explicit state machine: missing init → `reception_clock_fallback`, first valid header → `reanchor_to_header_stamp` (resetting core anchor), missing header after established `header_stamp` → rejected (`missing_header_after_header_domain`). Invalid/non-finite/missing joint samples clear `last_js_dt_s=None`, `last_js_wheel_complete=False`, and `last_accel_limited=False` (`fig09`).
7. **Does P2 production-event replay reproduce live `/terramechanic_odom`?** Yes. Across `6,397` events (`A1_goal_6_6`) and `6,585` events (`A1_goal_6_6_legacy`), max position error vs live output is `7.0 µm` (pure 5-decimal JSON rounding), with `0.0 m` bit-for-bit determinism across repeated runs (`fig06`, `fig07`). Note: on healthy zero-RViz `1.0×` RTF runs with `0` `prod_js_recv_dups`, `src_ns`, `sel_ns`, and `recv_sim_ns` replays agree closely.
8. **How do external-observer timestamps differ from production internal timestamps?** Substantially. Across all `16` runs, production `js_source` recorded **`0` duplicates** and **`10.0 ms` max gap**, and production `js_recv` recorded `0–5` duplicates. The external observer recorded **`33–843` duplicate `js_recv` stamps** and `20.0–40.0 ms` max gaps (`fig10`, `fig11`).
9. **Are all `6` runtime parameter dumps valid active YAML?** Yes. `validate_param_dump_yaml()` passed for `terramechanic_odometry_node`, `local_dem_builder`, `factor_graph_fuser`, `trn_slam_node`, `imu_filter_madgwick_node`, and `controller_server` on every run.
10. **Is TF ownership conflict-free?** Yes. `0 / 16` runs had multi-parent conflicts; `imu_filter_madgwick_node` ran with `publish_tf: false`.
11. **Does TRN → Fuser accounting conserve every published correction?** Yes. Across all `16` runs: **`692` published, `692` `/trn/global_correction` messages, `692` applied by fuser, `0` gated, `692` canonically matched, `0` unmatched** (`fig14`, `fig15`).
12. **How accurate and repeatable is full-stack autonomous navigation?** All **`7 / 7`** Group D `header_stamp` runs completed with `SUCCEEDED` and physically settled inside `2.0 m` (`mean = 1.1118 m`, `max = 1.5925 m`). Same-seed repeatability (`fig04`, `fig17`, `fig19`): `D1_seed42` (`80.9 m`) settled at `0.6941 m` vs `0.7859 m` (`Δ = 0.0918 m`), and `D4_seed7` (`31.6–31.9 m`) settled at `1.3237 m` vs `1.0519 m` (`Δ = 0.2718 m`). `B1_seq_3goal` passed `3/3` goals (`0.86`, `1.80`, `1.68 m`).
13. **How did `header_stamp` compare with legacy `reception_clock` controls?** On `D1_seed42` (`80.9 m`), `header_stamp` gave lower physical error (`0.6941 m` vs `1.6112 m`) and lower localization discrepancy RMSE (`1.6297 m` vs `1.7397 m`). On short `A1_goal_6_6` (`8 m`), `header_stamp` gave lower localization RMSE (`0.9794 m` vs `1.1705 m`), while legacy landed closer to the goal (`0.4837 m` vs `0.8156 m`) (`fig05`). With zero RViz jitter, `reception_clock` does not trigger Task 27's catastrophic failure mode.
14. **Were live `CancelGoal` UUID matching and session termination verified?** Yes (`fig25`). `C_cancel_mid` returned `CANCELED`, `return_code=0`, `goals_canceling=1`, `cancel_uuid_matched=True`, `0` authority violations, and verified normal stop (`3.67 s`). `C1_term_seed42` returned `terminate_srv_ok=True`, `final_session_state=TERMINATED` (last SBLP action event `CANCELED` on termination), `post_term_dispatch_count=0`, `0` authority violations, and verified normal stop (`3.57 s`).
15. **What happened in Group E obstacle runs?** Both contact recorders were healthy (`observation_status="observed_zero_contact"`, `alpha_contact_hits=0`, `fig26`). `E2_wall_blocked` navigated around the 6 m wall (`path = 12.86 m`, `settled_phys_err = 1.8691 m`, `SUCCEEDED`, normal stop `3.73 s`). `E1_box_inline` cleared the box (`min_center_dist = 1.7481 m`) and aborted cleanly on a natural terrain obstacle (`APF: no clear forward or permitted reverse arc`, `clearance=0.06 m`), then stopped via emergency fallback (`3.98 s`).
16. **Is `/terramechanic/stall_active` reliable during normal driving?** **No** — major open engineering finding (`fig13`). Across all `16` runs, `stall_active` fired **`23.3%–69.5%`** of ticks while moving, with `0–1` ticks agreeing with GT immobilization. It does not corrupt velocity because `terramechanic_core.py` intentionally does not zero velocity on `is_stalled`, but it should not be used as a physical stall gate without recalibration.
17. **Why did `D5_seed777` and `E1_box_inline` trigger emergency fallback stopping?** Both failed the `4.0 s` normal-stop window with `wheel_not_sustained` (`D5_seed777`: `0.78 s`; `E1_box_inline`: `0.47 s`), invoked fallback (`6` authority violations each solely during fallback takeover), and achieved verified simultaneous stops (`3.98 s`, `final_wheel_rad_s <= 7e-6 rad/s`, `post_zero_disp_m = 0.0 m`).

---

## 4. Visual Figures (`28` Original PNGs)

- `fig01_campaign_overview_outcomes.png` — Terminal action & stop verification across all 16 runs
- `fig02_physical_arrival_errors.png` — Physical vs estimated final goal error (2.0 m threshold)
- `fig03_closest_vs_final_vs_settled.png` — Closest approach vs action-end vs settled physical error
- `fig04_group_d_repeatability.png` — Same-seed repeatability (`D1` & `D4`)
- `fig05_header_vs_legacy_control.png` — Paired `header_stamp` vs `reception_clock` controls
- `fig06_p2_production_event_replay.png` — Live vs production-event vs legacy replay (`A1_goal_6_6`)
- `fig07_p2_replay_residual_error.png` — Micrometre replay residual & determinism
- `fig08_defect_a_stale_freshness.png` — Defect A bounded stale integration & `is_zupt=False`
- `fig09_defect_b_clock_domain_sm.png` — Defect B explicit clock-domain state machine
- `fig10_observer_vs_prod_duplicates.png` — Observer vs production duplicate timestamps
- `fig11_observer_vs_prod_max_dt.png` — Observer vs production max inter-sample gap
- `fig12_path_length_reconciliation.png` — GT 2D vs raw wheel arc vs terramechanic path length
- `fig13_stall_flag_vs_gt_motion.png` — `/terramechanic/stall_active` false-positive rate
- `fig14_trn_canonical_accounting.png` — TRN `/trn/eval_diag` outcome breakdown
- `fig15_trn_to_fuser_conservation.png` — Canonical TRN → fuser conservation (`692/692`)
- `fig16_traj_group_a_b.png` — 2D GT & Map trajectories (Groups A & B)
- `fig17_traj_group_d1_repeat.png` — 2D GT & Map trajectories (`D1` repeats vs legacy)
- `fig18_traj_group_d2_d3.png` — 2D GT & Map trajectories (`D2`, `D3`)
- `fig19_traj_group_d4_d5.png` — 2D GT & Map trajectories (`D4` repeats, `D5`)
- `fig20_traj_group_e_obstacles.png` — 2D GT & Map trajectories (`E1` box, `E2` wall)
- `fig21_loc_discrepancy_timeseries.png` — `||map - GT||` time series (all 7 Group D runs)
- `fig22_loc_discrepancy_rmse_bar.png` — Localization discrepancy RMSE & final (all 16 runs)
- `fig23_stop_verification_timeline.png` — Simultaneous stationary duration vs `3.0 s` requirement
- `fig24_command_authority_polls.png` — Authority violations (`D5` & `E1` fallback only) & command counts
- `fig25_cancel_and_terminate_lifecycle.png` — `C_cancel_mid` & `C1_term_seed42` lifecycle verification
- `fig26_obstacle_contact_health.png` — Group E clearance & healthy zero-contact observation
- `fig27_topic_completeness_heatmap.png` — 18-topic completeness matrix
- `fig28_regression_test_summary.png` — Full 9-suite XML-backed regression summary (`278/278`)

---

## 5. Reproduction Commands

```bash
cd <WORKSPACE>
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# Isolated 9-suite regression tests (ROS_DOMAIN_ID=99)
ROS_DOMAIN_ID=99 colcon test --packages-select ugv_estimation ugv_local_dem ugv_obstacle ugv_trn bot_navigation
ROS_DOMAIN_ID=99 PYTHONPATH=".:src/2_ugv_fleet_brain/ugv_terramechanics:${PYTHONPATH:-}" python3 -m pytest -q tools/sim_test_supervisor
ROS_DOMAIN_ID=99 python3 -m pytest -q src/2_ugv_fleet_brain/sblp_planner/test
(cd tools/silent_sentry_eval && ROS_DOMAIN_ID=99 python3 -m pytest -q)
(cd tools/silent_sentry_recorder && ROS_DOMAIN_ID=99 python3 -m pytest -q)

# Representative full-stack Gazebo runs (requires persistent thar_desert world running)
bash tools/sim_test_supervisor/run_task30_campaign.sh A1_goal_6_6 goals header_stamp "6,6" 65 "" yes
bash tools/sim_test_supervisor/run_task30_campaign.sh D1_seed42_rep1 sblp_observe header_stamp 42 260 1 no
bash tools/sim_test_supervisor/run_task30_campaign.sh E2_wall_blocked obstacle header_stamp E2_wall_blocked 70 "" no

# Replay, CSV accounting, manifest, and 28 figures
PYTHONPATH="tools/sim_test_supervisor:src/2_ugv_fleet_brain/ugv_terramechanics:${PYTHONPATH:-}" \
  python3 tools/sim_test_supervisor/task30_replay_and_report.py
```

Raw per-run recordings (`runs/`) are excluded from Git by policy.
