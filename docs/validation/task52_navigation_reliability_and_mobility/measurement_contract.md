# Task 52 — Measurement Contract (P1/P7/P8)

- Integer-ns bracketed interpolation (`bracketed_pose_at_ns`), rejecting extrapolation and gaps `> 0.25 s`.
- GIL-free per-robot `PoseSubprocProxy` used on all Task 52 sessions.
- Mutually exclusive 10-state operational accounting + common-window fleet availability (`3/2/1/0`).
- Projected 2D LiDAR coverage (`projected_lidar_2d_raytrace`) with true absence-interval revisits (`>= 10 s`) and offline dual-projection IoU vs GT reference.
- Replay v11 (`task52_replay_verify.py`) independently verifies all artifacts.
