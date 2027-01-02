# Task 67 — Reproduction Commands

All scripts are committed under `tools/sim_test_supervisor/`. Raw recordings remain locally under excluded `docs/validation/task67_integrated_system_evaluation/runs/`. Always source ROS 2 Jazzy and the workspace first.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export CYCLONEDDS_URI=file:///tmp/ss_cyclone_fleet3.xml
```

## 1. HYG01–HYG20 & P0.1–P0.15 Unit Tests

```bash
python3 -m pytest -v tools/sim_test_supervisor/test_task67_hygiene_and_measurement.py
```

## 2. Authorized Clean Maintenance Restart (`thar_desert` only)

```bash
python3 tools/sim_test_supervisor/task67_maintenance_restart.py
```

## 3. Configuration Freeze Manifest

```bash
python3 tools/sim_test_supervisor/task67_freeze_config.py
```

## 4. P2 Short Measurement Acceptance Controls (`C0–C7` + `3BOT_short_motion`)

```bash
python3 tools/sim_test_supervisor/task67_acceptance_controls.py --world-pgid <WORLD_PGID>
```

## 5. P4 Integrated Whole-Map 6×600 s Campaign (`J1–J3`, `baseline` A0, `task24`, TRN ON)

```bash
python3 tools/sim_test_supervisor/task67_integrated_runner.py --world-pgid <WORLD_PGID> --duration-s 600.0
```

## 6. P7 Fresh-Process Replay & 11 Corruption Tests

```bash
python3 tools/sim_test_supervisor/task67_replay_verifier.py
```

## 7. P8 Fresh XML-Backed 10-Suite Regression Matrix (`ROS_DOMAIN_ID=99`)

```bash
python3 tools/sim_test_supervisor/task67_run_regressions.py
```

## 8. P8 Regenerate All 20 Evidence-Based Figures & Consistency JSON

```bash
python3 tools/sim_test_supervisor/task67_report.py
```
