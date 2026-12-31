# Task 53 — Limitations

- Simulation-only (`thar_desert` headless).
- Straight-line wheel spin (`|omega_kin| < 0.015 rad/s`) remains undetectable by a yaw-rate-only stall gate.
- Tight natural boulder/vegetation traps without verified free rear clearance remain bounded via `SAFE_HOLD`.
- Native Gazebo NavSat publisher count continues leaking `+1`/spawn externally; IMU remains `0/0/0`.
