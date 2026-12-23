# Task 39 — IMU Timestamp Root-Cause Investigation & Acquisition-Time Transform Integrity

- **Milestone 1 commit:** `9812f1d0cd9e29610d8ccd0df667e99d7ac7d52a`
- **Starting commit (Task 38 M2):** `1b3c808d3184a4d654407788c69d398434e228ca`
- **Live fixtures executed:** `13` (`13` settled, `11` clean)
- **Matched acquisition groups / saved replayably:** `572` / `572` (`14,643,200` cell obs)
- **4-pair occupancy validation:** invalid=`0`, missing=`0`, disagreements=`0`
- **Exact full-transform TF A/B:** changed cells=`51202` / `14643200`, max trans err=`0.076909` m, max rot err=`0.8739` deg
- **9-suite XML-backed regression matrix (`ROS_DOMAIN_ID=99`):** `411` / `411` passed (`0` failed, `0` skipped)

## Mandatory Final Questions (1–15)

1. **Where do duplicate IMU timestamps first appear?** — **SUPPORTED:** Inside native **Gazebo transport `/alpha/imu`**, caused by a zombie/orphan `alpha::base_footprint::imu` publisher inside the long-lived `gz sim` server process (`pre_gz_imu_pubs=1` with `alpha` absent; `spawned_gz_imu_pubs=2` with `alpha` spawned). Clean `beta` control has `0` duplicates.
2. **Are their payloads identical or different?** — **SUPPORTED:** **100% different** (`same_payload_stamps=0` on every `alpha` run). The zombie publishes `a_z ~ +9.2e6 m/s^2` (growing `~+9.8 m/s^2` per 10 ms tick), `w ~ (-0.25, +0.01, -0.04)`, and near-identity denormalized `q`.
3. **How many actual publishers and bridge instances exist?** — **SUPPORTED:** On `alpha`, **2** native Gazebo publishers (`tcp://172.19.0.1:45961`) merged by **1** `ros_gz_bridge` into **1** ROS `/imu` publisher (`0` extra bridge instances). `/alpha/navsat` also carries `>=30` leaked native publishers. On `beta`, **1** native Gazebo IMU publisher and **1** ROS publisher.
4. **What is the native Gazebo IMU measurement frequency?** — **SUPPORTED:** **`100.000 Hz`** exact (`dt=10 ms` physics step), confirmed by `/alpha/imu/performance_metrics` (`nominal_update_rate=400`, `sim_update_rate=100.000 Hz`).
5. **What is the delivered frequency at each ROS stage?** — **SUPPORTED:** With `RELIABLE depth=400` in Task 39, `S0_raw_bridge_alpha`: unique `100.0` Hz / raw `200.2` Hz; `S0_raw_bridge_beta`: `100.0` Hz (1:1); `S3_reduced_load_alpha`: `100.0` Hz.
6. **Does Madgwick process repeated timestamps correctly?** — **NOT SUPPORTED:** On `dt==0`, `imu_filter_madgwick_node` keeps its previous orientation `q` but **republishes the corrupt zombie `linear_acceleration` and `angular_velocity`** onto `/imu/data_filtered`.
7. **Does any consumer integrate elapsed time twice?** — **NOT SUPPORTED:** Neither `SensorFreshnessState` (rejects `dt==0` -> `REJECTED_DUPLICATE_TIME`) nor `terramechanic_core.py` (integrates only when `0 < dt < 0.1`) double-integrates elapsed time. Synthetic `101`-sample fixture delivered `1x/2x/3x` yields exactly `1.00 s` / `100` intervals in all 3 cases. However, `terramechanic_core.py` previously **overwrote live gyro/accel/attitude on `dt<=0`** (fixed in `9812f1d`).
8. **Are historical odometry failures causally connected?** — **INCONCLUSIVE / NOT SUPPORTED for this zombie:** Task 27/28 failures predate `2026-12-23T16:58:17Z` (the estimated spawn time of this `seq~933k` zombie).
9. **What is the exact full-transform discrepancy?** — **SUPPORTED:** Measured across full `map -> laser_link` transforms (`tf_latest` vs `tf_exact`), max translation error = **`0.076909` m**, max normalized-quaternion rotation error = **`0.8739` deg** (see `exact_transform_comparison.csv`).
10. **How many obstacle classifications change solely because of transformation timestamp selection?** — **SUPPORTED:** Replaying identical recorded clouds through both transforms produced **`51202` changed cells out of `14643200`** total cell comparisons (see `transform_classification_effect.csv`).
11. **Was a production correction justified?** — **SUPPORTED:** Yes — (a) `terramechanic_core.py::process_imu()` duplicate/reversed rejection before state overwrite, (b) additive fuser IMU ingest diagnostics, (c) configurable `use_acquisition_time_tf` with bounded wait and NO silent fallback to latest TF (default kept `false` pending navigation regression; `M4_curved_acq_tf` drops = `8`).
12. **Was the Task 38 M3 discrepancy conclusively explained?** — **INCONCLUSIVE:** Historical earlier-group point clouds were not saved by Task 38. A separate synthetic boundary fixture (`runs/m3_boundary_synthetic.json`) demonstrates floating-point offset sensitivity only.
13. **Can every new acquisition group be replayed?** — **SUPPORTED:** `572/572` evaluated groups (`100%`) are saved locally in `all_groups.npz` + `all_groups_meta.json`.
14. **Are settling and validation failures enforced?** — **SUPPORTED:** `check_pose_settled_strict`, `run_guarded_motion_gate`, `parse_gz_model_list_strict`, and `evaluate_four_pairs_strict` are enforced in production runner code and verified by `18` deterministic regression tests.
15. **What remains before integrated natural-obstacle navigation testing can resume?** — Restarting the persistent `thar_desert` world in a dedicated maintenance window to clear the leaked zombie `/alpha/imu` and `/alpha/navsat` publishers (or running clean unique robot namespaces per episode), plus confirming `use_acquisition_time_tf:=true` under closed-loop Nav2 load.

## Artifacts
- CSVs: `targeted_audit.csv`, `imu_publisher_inventory.csv`, `imu_stage_accounting.csv`, `imu_duplicate_payload_analysis.csv`, `imu_consumer_integration.csv`, `sensor_rate_comparison.csv`, `exact_transform_comparison.csv`, `transform_classification_effect.csv`, `occupancy_validation_results.csv`, `settling_and_cleanup_results.csv`, `replay_completeness.csv`
- JSONs: `metrics.json`, `experiment_manifest.json`, `regression_test_results.json`, `cross_file_consistency.json`
- Figures: `figures/fig01_imu_pipeline_architecture.png` … `figures/fig12_regression_and_replay_completeness.png`
