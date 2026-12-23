# Task 33 — Remaining Limitations & Inconclusive Findings

1. **Historical Task 31 B1/C1 roll/pitch & contacts unrecorded:** `traj.jsonl` stored yaw only (`roll/pitch` unavailable) and production Alpha URDF lacks contact sensors, so dynamic interaction with nearby `yacca` plants at `B1_end` / `C1_end` remains **`INCONCLUSIVE`**.
2. **Combined baked-world collision entity:** Gazebo Bullet reports `terrain_with_vegetation::terrain_with_vegetation_link::terrain_with_vegetation_collision` identically for sand, boulders, trees, shrubs, and succulents; contact messages alone cannot attribute material identity.
3. **Production `/ground_truth/pose` remains unstamped:** `gazebo_bridge.yaml` bridges `gz.msgs.Pose` to unstamped `geometry_msgs/msg/Pose`. Task 33 added the evaluation-only `GzDynamicPoseObserver` reading `/world/thar_desert/dynamic_pose/info` for genuine source timestamps.
4. **Passive front-wheel scrubbing & unobservable stall detector:** Unchanged from Tasks 31–32; IMU+wheel alone cannot distinguish constant-speed travel from flat wheel spin.
5. **Single-robot failure containment still needs:** production contact instrumentation on Alpha's diagnostic URDF, roll/pitch logging in `traj.jsonl`, and East-boundary TRN coverage fixes before fleet/EMCON simulation.
6. **C1–C5 reference sites:** Bare-sand (`0,0`) and succulent (`16.29,0.86`) sites were tested with direct Gazebo contact probes without driving Alpha into obstacles; boulder/bush/tree live collision probes were intentionally omitted per non-negotiable rule #15 (never force collisions).
