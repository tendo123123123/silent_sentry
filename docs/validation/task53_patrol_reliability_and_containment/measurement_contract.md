# Task 53 — Canonical Measurement Contract (P1)

- Exact common mission windows separated from startup/teardown.
- Exact event-boundary interval intersection (`compute_exact_fleet_patrol_availability`).
- Integer-ns bracketed endpoints written directly into `tr['actions']`.
- Separated RMSE families (exact ns / near-exact / interpolated / fallback / mission / moving / stationary).
- Extrinsic-aware (`(0.60, 0.0, 0.8405) m`) SLERP/yaw-unwrapped dual LiDAR projection.
- Replay v12 rejects 16/16 deliberate corruptions.
