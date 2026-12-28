# Task 52 — Confirmed Defects & Fixes

- **P0.1–P0.20** independently reproduced in `independent_audit.csv`.
- **P2 Wheel-spin yaw-stall divergence** (`D1/α 16.60 m`, `U1/β 17.52 m`, `D1/β 6.59 m`): fixed in `fuser_node.cpp` via zero-ground-truth wheel-vs-IMU yaw stall gate (tightened to `0.12 / 3.0 s` after eliminating the `B1/β` false positive).
- **P0.2/P0.3/P0.4** false activity reporting: fixed via mutually exclusive 10-state `compute_operational_durations()`.
- **P0.6/P0.7** unbounded nearest-pose lookup: fixed via integer-ns `bracketed_pose_at_ns()`.
- **P0.11–P0.13** APF diagnostic keys & pre-`NoValidControl` throws: fixed in `apf_controller.cpp` (`emit_reject_diag`).
- **P0.17–P0.19** LiDAR coverage honesty, true absence-interval revisits, and dual-projection comparison: implemented in `task52_measurement.py`.
