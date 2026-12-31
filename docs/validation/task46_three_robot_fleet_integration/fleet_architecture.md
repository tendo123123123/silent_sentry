# Silent Sentry Three-Robot Fleet Architecture

## Fleet Scope Decision
Maximum experimental fleet size is strictly **three robots**: `alpha`, `beta`, and `gamma`. All fleet launch tooling supports 1 (`alpha`), 2 (`alpha,beta`), or 3 (`alpha,beta,gamma`) robots using a single parameterized configuration (`FLEET_CONFIG` in `tools/sim_test_supervisor/task46_fleet_runner.py`).

## Shared vs Isolated Interfaces

| Interface | Scope | Owner |
|---|---|---|
| `/clock` | Global shared (1 publisher) | Independent `fleet_clock_bridge` (no robot owns `/clock`) |
| `/{bot}/tf`, `/{bot}/tf_static` | Per-robot isolated | `robot_state_publisher`, `ros_gz_bridge`, `factor_graph_fuser`, `trn_slam_node` |
| `/{bot}/imu`, `/{bot}/imu/data_filtered` | Per-robot isolated | `ros_gz_bridge`, `imu_filter_madgwick_node` |
| `/{bot}/scan`, `/{bot}/scan/points`, `/{bot}/scan/obstacles` | Per-robot isolated | `ros_gz_bridge`, `ugv_obstacle_node` |
| `/{bot}/joint_states`, `/{bot}/controller_manager` | Per-robot isolated | `ros2_control_node` + `EmconSystemInterface` |
| `/{bot}/terramechanic_odom`, `/{bot}/odometry/filtered` | Per-robot isolated | `terramechanic_odometry_node`, `factor_graph_fuser` |
| `/{bot}/elevation_map/*`, `/{bot}/trn/*` | Per-robot isolated | `local_dem_builder`, `trn_slam_node` |
| `/{bot}/cmd_vel`, `/{bot}/navigate_to_pose` | Per-robot isolated | Nav2 `velocity_smoother` / `bt_navigator` |
| `/{bot}/sblp/*` | Per-robot isolated | `sblp_goal_generator` |

## Disjoint Verified Spawn Regions (`thar_desert`)

| Robot | Spawn `(x, y)` | Disjoint Allowed Box | Primary Goal |
|---|---|---|---|
| `alpha` | `(0.0, 0.0)` | `[-12, 18] × [-12, 12]` | `(8.0, -2.5)` |
| `beta` | `(30.0, -10.0)` | `[20, 50] × [-24, 2]` | `(38.0, -12.5)` |
| `gamma` | `(60.0, -20.0)` | `[52, 82] × [-34, -8]` | `(68.0, -22.5)` |

All three regions lie along the verified clear `seed=42` corridor with `31.62 m` center spacing (`Alpha–Beta`, `Beta–Gamma`) and `2.0 m` inter-box gaps.

## Middleware Configuration
- `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
- `CYCLONEDDS_URI` configured with `MaxAutoParticipantIndex=400` on loopback `lo` (`AllowMulticast=spdp`) to accommodate three complete Nav2 + localization + control + observer stacks.
- Localization explicitly configured on all three robots: `localization_profile:=task24`, `zero_delta_debounce_s:=0.10`.
