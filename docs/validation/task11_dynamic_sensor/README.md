# Task 11 — Dynamic Sensor Integration & TF Ownership Validation

- **TF conflict fixed (`70079bf`):** `imu_filter_madgwick_node` (`publish_tf: true`) previously broadcast `odom → imu_link` conflicting with static `lidar_base → imu_link`. Setting `publish_tf: False` eliminated all multi-parent conflicts (`conflicts: {}`) while preserving 100 Hz `/imu/data_filtered`.
- **Reconciled GT distance:** `13.5665 m` (within-phase) + `0.1790 m` (cross-boundary steps) = `13.7455 m` overall (`residual = 1.78e-15 m`).
- **Spawn-alignment correction:** Applying exact SE(2) spawn alignment (`+4.455°` yaw offset) shows continuous `/odometry/filtered` RMSE `0.656 m` vs. `map→base_footprint` TF RMSE `0.691 m` (unaligned odom was `1.204 m` solely due to initial yaw offset).
- **Plots:** [xy_trajectories.png](xy_trajectories.png), [orientation_rpy_vs_time.png](orientation_rpy_vs_time.png), [velocities_vs_time.png](velocities_vs_time.png), [discrepancies_vs_time.png](discrepancies_vs_time.png).
- **Metrics:** [metrics.json](metrics.json).
- **Large raw JSONL/logs:** kept local only.
