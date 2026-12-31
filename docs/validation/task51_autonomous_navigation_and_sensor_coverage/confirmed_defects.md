# Task 51 — Confirmed Defects & Resolution Status

- **P0.4** (`sblp_session.py`): Missing `local_failure_anchor_xy` / `est_xy` accepted in recovery verification → **FIXED (M1)**.
- **P0.6** (`apf_controller.cpp`): Geofence lambda reference lifetime risk → **FIXED (M1)** by-value capture + GTest.
- **P0.7** (`apf_controller.cpp`): Fail-open geofence on missing polygon or TF exception → **FIXED (M1)** fail-closed `NoValidControl` + GTest.
- **P0.8** (`sblp_goal_generator.py`): `not is_rec` geofence bypass during recovery → **FIXED (M1)**.
- **P0.9** (`apf_controller.cpp`): Corner-only concave polygon containment → **FIXED (M1)** exact edge-crossing & vertex check.
- **P0.10** (`ackermann_avoidance.hpp`): Sparse arc sampling → **FIXED (M1)** `0.10 m` step.
- **P0.11/P0.12** (`task51_fleet_runner.py`): Unacknowledged watchdog enforcement & Group E divergence → **FIXED (M2)** explicit state chain + unified Group E.
- **P0.14** (`task51_fleet_runner.py` + `task51_report.py`): Conflated `total<=2m` vs `SUCCEEDED<=2m` → **FIXED (M2/M3)**.
- **P0.16** (`task51_report.py`): Hardcoded failure attribution → **FIXED (M3)** automated `nav.log` attribution.
- **P0.17** (`task51_replay_verify.py`): Subsampled clearance scan → **FIXED (M2)** full-resolution two-pointer SAT scan.
- **P0.18** (`task51_sensor_coverage.py`): Absent LiDAR-observed coverage → **FIXED (M2)** compressed source-stamped ray-traced evaluator.
