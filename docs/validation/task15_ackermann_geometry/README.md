# Task 15 — Ackermann Geometry Correction & Gazebo Regression Validation

## Summary

- **Base commit:** `0a1f008c92ac07e2dc4567af393c75063ffdc9fc`
- **World:** `thar_desert` (Gazebo Harmonic, Bullet-Featherstone, headless, reused persistent world)
- **Scope:** Focused solely on `ackermann_twist_controller.py`, its unit tests, and controlled before/after Gazebo validation. No changes to TRN, GTSAM, stall detection, navigation/planner, terrain, frozen eval package, historical evidence, or `gz.rviz`.

## 1. Key URDF Geometry & Double-Inversion Finding

Direct inspection of expanded `bot.urdf.xacro` (ROS `+X` forward, `+Y` left, `+Z` up):

| Dimension / Limit | URDF / `ros2_control` | Baseline Controller | Corrected Controller |
| --- | ---: | ---: | ---: |
| Wheelbase `L` | `0.900 m` | `0.900 m` | `0.900 m` |
| Front wheel-center track `T_front` | `0.680 m` (`y = ±0.340 m`) | `0.670 m` | **`0.680 m`** |
| Front steering pivot track | `0.530 m` (`y = ±0.265 m`) | — | documented |
| Rear wheel-center track `T_rear` | `0.670 m` (`y = ±0.335 m`) | `0.670 m` | `0.670 m` |
| Wheel radius `r` | `0.175 m` | `0.175 m` | `0.175 m` |
| Individual steering limit | `±0.2616 rad` (`±14.989°`) | **unclamped (`±16.561°`)** | **`±0.2616 rad` (`±14.989°`)** |
| Max center steering angle | — | `±0.2616 rad` | **`±0.2385 rad` (`±13.666°`)** |
| Rear wheel velocity limit | `±10.0 rad/s` | unclamped (`28.57 rad/s`) | **`±10.0 rad/s`** |

**Critical correction to Task 14's assumption:** In ROS `+X` forward / `+Y` left, `joint[0]` (`*_left_*`) is physically at **`y < 0` (RIGHT side)** and `joint[1]` (`*_right_*`) is physically at **`y > 0` (LEFT side)**. Steering axes (`rpy=(-pi/2,0,0), axis=(0,1,0)`) point along world `-Z`, so negative joint angle = LEFT (`+yaw`) turn. Because *both* the URDF names and the branch polarity were inverted, physical inner/outer steering sides and rear-wheel differential were **already physically correct**. The **confirmed defects fixed** are:
1. Individual inner steering exceeded `±0.2616 rad` (`±16.561°` commanded on Task 14 `w = ±0.10 rad/s` → clipped by Gazebo at `±14.989°`).
2. `front_track_width` used `0.670 m` instead of URDF `0.680 m`.
3. Non-finite `/cmd_vel` (`NaN`, `±Inf`) propagated directly into controller state.
4. Rear wheel velocity commands were not clamped to `ros2_control` `±10.0 rad/s`.

## 2. Before vs. After Gazebo Results (Equivalent Fresh Spawns)

| Phase | Metric | Baseline | Corrected |
| --- | --- | ---: | ---: |
| `stationary` | `cmd_steer` / `cmd_wheel` | `0.00° / 0.000` | `0.00° / 0.000` |
| `straight` | `cmd_wheel j0 / j1` | `1.429 / 1.429` | `1.429 / 1.429` |
| `left_gentle` (`w=+0.04`) | `cmd_steer j0 / j1` | `-7.783° / -8.652°` | `-7.777° / -8.659°` |
| `left_saturate` (`w=+0.10`) | `cmd_steer j0 / j1` | `-13.684° / -16.561°` | **`-12.554° / -14.989°`** |
| `left_saturate` (`w=+0.10`) | `meas_steer j0 / j1` | `-12.854° / -14.989°` (clipped) | **`-12.179° / -14.926°`** |
| `left_saturate` (`w=+0.10`) | `cmd_wheel j0 / j1` | `1.571 / 1.286` | **`1.558 / 1.299`** |
| `right_saturate` (`w=-0.10`) | `cmd_steer j0 / j1` | `+16.561° / +13.684°` | **`+14.989° / +12.554°`** |
| `reverse_left_wz` (`v=-0.25, w=+0.05`) | `gt_dyaw / imu_gz` | `+4.844° / +0.050` | `+4.810° / +0.050` |

**Preserved run note:** Both `baseline` (`19.95 s`) and `corrected` (`19.91 s`) tripped Watchdog v2 `immobilized` immediately after switching from forward (`+0.25`) to reverse (`-0.25`), because net displacement over `4 s` crossed back within `0.10 m`. Consequently, `wheel_stop` reported `wheels_still_moving` because `max(|vel|)` spanned all `20` post-stop samples including the initial `0.1 s` deceleration tick (`1.52–1.54 rad/s`). Both runs are preserved unmodified.

## 3. Regression Tests

- **Before fix (`test_ackermann_geometry.py`):** **`4 failed, 4 passed`** (failed on front track `0.68 m`, individual limit `-16.56°`, non-finite `cmd_vel` `NaN`, and wheel limit `28.57 rad/s`).
- **After fix:** **`30 passed, 0 failed, 0 skipped`** (`test_ackermann_geometry.py`: `8/8`, `test_shutdown.py`: `6/6`, Watchdog v1+v2: `16/16`).
- **Live teardown:** `ackermann_twist_controller-8`, `terramechanic_odometry-2`, and `odom_visualizer-3` all finished cleanly.

## 4. Artifacts & Reproduction

- Plots: [steering_angles_before_after.png](steering_angles_before_after.png), [wheel_velocities_before_after.png](wheel_velocities_before_after.png), [steering_limits.png](steering_limits.png), [physical_yaw_response.png](physical_yaw_response.png)
- Data: [metrics.json](metrics.json), [geometry_audit.json](geometry_audit.json), [regression_test_results.json](regression_test_results.json), [baseline_vs_corrected.csv](baseline_vs_corrected.csv)
- Scripts: [run_ackermann_exp.py](run_ackermann_exp.py), [plot_task15.py](plot_task15.py)
- Raw logs/PIDs/intermediate CSVs kept local only.
