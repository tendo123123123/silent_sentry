# Task 66 — Reproduction Commands

All scripts are committed under `tools/sim_test_supervisor/`. Raw recordings stay locally under `docs/validation/task66_sensor_integrity_and_motion_controls/runs/` (excluded from Git). Always source ROS 2 Jazzy and the workspace first, and set `CYCLONEDDS_URI=file:///tmp/ss_cyclone_fleet3.xml` for live multi-process Gazebo experiments.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export CYCLONEDDS_URI=file:///tmp/ss_cyclone_fleet3.xml
```

## 1. P0 Task 65 Targeted Audit & P4 Historical Four-Wheel Analysis

```bash
python3 tools/sim_test_supervisor/task66_audit_and_hygiene.py
```

Writes `task65_targeted_audit.csv`, `simulator_hygiene.csv`, and historical `four_wheel_validity.csv`. (Pass `--skip-hygiene` for offline-only execution without Gazebo.)

## 2. P2 Six-Stage Beta IMU Provenance

```bash
python3 tools/sim_test_supervisor/task66_imu_provenance.py \
  --tag after_cleanup --duration-s 12.0 \
  --out-dir docs/validation/task66_sensor_integrity_and_motion_controls/runs/p2_imu_provenance \
  --csv docs/validation/task66_sensor_integrity_and_motion_controls/imu_stream_provenance.csv
```

## 3. P3 Clean Filtered Odometry Timestamp Controls (`1bot_beta`, `2bot_beta_gamma`)

```bash
python3 tools/sim_test_supervisor/task66_odom_ts_control.py \
  --duration-s 15.0 \
  --out-dir docs/validation/task66_sensor_integrity_and_motion_controls/runs/p3_odom_ts \
  --ts-csv docs/validation/task66_sensor_integrity_and_motion_controls/filtered_odom_timestamp_integrity.csv \
  --dp-csv docs/validation/task66_sensor_integrity_and_motion_controls/duplicate_payload_analysis.csv
```

## 4. P5 Independent Healthy Moving Controls (`H0–H10 × 3 reps`)

```bash
python3 tools/sim_test_supervisor/task66_motion_controls.py \
  --reps 3 --flat-x 5.0 --flat-y 0.0 --flat-z 9.15 \
  --slope-x 7.0 --slope-y -1.0 --slope-z 9.15 \
  --out-dir docs/validation/task66_sensor_integrity_and_motion_controls/runs/p5_motion_controls \
  --csv docs/validation/task66_sensor_integrity_and_motion_controls/independent_motion_controls.csv
```

## 5. P6 Reanalysis & Live Aggregation (Reproducible from Retained `runs/`)

```bash
python3 tools/sim_test_supervisor/task66_p6_reanalysis.py
python3 tools/sim_test_supervisor/task66_aggregate_live.py
```

## 6. P8 Fresh XML-Backed 10-Suite Regression Matrix (`ROS_DOMAIN_ID=99`)

```bash
python3 tools/sim_test_supervisor/task66_run_regressions.py
```

## 7. P9 Regenerate All 14 Figures & Cross-File Consistency JSON

```bash
python3 tools/sim_test_supervisor/task66_report.py
```
