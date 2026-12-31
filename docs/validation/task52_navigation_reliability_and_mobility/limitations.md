# Task 52 — Remaining Limitations

- Simulation-only (headless Gazebo Harmonic `thar_desert`).
- Tight natural trap mobility recovery remains bounded via `SAFE_HOLD` rather than guaranteed escape.
- Projected 2D LiDAR coverage is not complete 3D visibility.
- Native Gazebo NavSat publisher leak (`+1`/spawn) remains external to ROS node cleanup; IMU remains `0/0/0`.
- `B1`/`B2` `tf_provenance` showed elevated `fallback` counts (`signed_dt ≈ 0.14 s`) under 2-robot loop cadence.
