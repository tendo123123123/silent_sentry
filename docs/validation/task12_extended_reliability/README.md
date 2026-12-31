# Task 12 — Extended Gazebo Integration & Reliability Evaluation

## Experiment Summary

- **World:** `thar_desert` (Gazebo Harmonic, Bullet-Featherstone, headless, reused persistent world)
- **Robot:** `alpha`
- **Duration:** `179.82 s` simulated time (`sim_s ≈ 16097.6 → 16275.7 s`, RTF `~1.000`)
- **Command profile (open-loop `/cmd_vel`, no Nav2 / obstacle avoidance):**
  - `stat_1`: `0–20 s`, `v = 0.00 m/s`, `w = 0.00 rad/s`
  - `straight_1`: `20–55 s`, `v = 0.45 m/s`, `w = 0.00 rad/s`
  - `turn_left`: `55–85 s`, `v = 0.40 m/s`, `w = +0.08 rad/s`
  - `stat_mid`: `85–115 s`, `v = 0.00 m/s`, `w = 0.00 rad/s`
  - `straight_2`: `115–145 s`, `v = 0.40 m/s`, `w = 0.00 rad/s`
  - `turn_right`: `145–160 s`, `v = 0.35 m/s`, `w = -0.08 rad/s`
  - `stat_end`: `160–180 s`, `v = 0.00 m/s`, `w = 0.00 rad/s`
- **Estimator / controller parameters:** unchanged from checkpoint `70079bf`.
- **TF ownership & data integrity:** `tf_conflicts: {}`, `bad_counts: {}` (no NaN/Inf/invalid quaternions observed).

## Key Measurements

| Metric | Free motion (`0–54.6 s`, `n=110`) | Full recording (`0–179.82 s`, `n=360`) |
| --- | ---: | ---: |
| GT distance (m) | `15.418` | `15.697` |
| `map → base_footprint` vs GT RMSE / max / final (m) | `0.2461` / `0.4290` / `0.2614` | `14.642` / `27.369` / `27.341` |
| `odom` SE(2) spawn-aligned vs GT RMSE / max / final (m) | `0.4417` / `0.9930` / `0.9930` | `13.877` / `26.329` / `26.329` |
| `odom` unaligned vs GT RMSE / max / final (m) | `0.7717` / `1.6502` / `1.6502` | `14.091` / `26.629` / `26.629` |

### Critical observation: blind open-loop stall at `t ≈ 55.1 s`

At `t = 55.10 s` (transition from `straight_1` to `turn_left`, near `GT = (15.605, 0.867)`), the robot physically stopped advancing and remained pinned for the remaining `~125 s`:
- Post-stall GT range (`t ≥ 55.1 s`): `x ∈ [15.6032, 15.6065]` (span `0.0033 m`), `y ∈ [0.8667, 0.9636]` (span `0.0969 m`), including during `straight_2` (`v = 0.40 m/s, w = 0.0`).
- Open-loop wheels continued spinning, integrating `~26–27 m` of fictitious displacement in `odom` and `map` (ending at `odom=(41.28, -6.11)` and `map=(42.24, -5.20)`).
- TRN accepted `45` additional corrections during the stall (`trn=23 → 68`; log total: `69 accepted, 0 withheld`), highlighting the lack of a wheel-slip / stall gate in open-loop operation.
- Largest `map` TF step above `odom`: `+0.691 m` at `t=116.69 s` (`trn=42`), `+0.482 m` at `t=118.20 s` (`trn=43`), `+0.416 m` at `t=119.70 s` (`trn=44`).

## Message Counts & Timing Skew (`sim_time - header.stamp`)

| Stream | Count | Mean (ms) | Min (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `/imu/data` | `18001` | `1.03` | `0.0` | `10.0` |
| `/imu/data_filtered` | `18001` | — | — | — |
| wheel odom | `9001` | `7.21` | `0.0` | `20.0` |
| `/odometry/filtered` | `9001` | `8.38` | `0.0` | `20.0` |
| ground truth (eval only) | `9000` | — | — | — |
| TRN corrections topic | `68` | — | — | — |

## Resource & Memory Growth Findings

| Node | RSS start → end (MiB) | Max RSS (MiB) | `stat_mid` Δ (MiB) | `stat_end` Δ (MiB) | Avg CPU (1 core) | `corr(RSS, TRN KF)` | Slope (MiB / KF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dem_builder_node` | `55.78 → 77.34` | `79.73` | `+0.08` | `-1.75` | `21.41%` | `0.455` | `+0.0683` |
| `fuser_node` | `31.56 → 44.73` | `45.32` | `+0.08` | `+0.18` | `8.05%` | `0.862` | `+0.1654` |
| `trn_node` | `67.59 → 68.12` | `68.12` | `+0.08` | `+0.05` | `4.19%` | `0.988` | `+0.0069` |

- `fuser_node` RSS is flat during both stationary windows (`+0.08 MiB` in `stat_mid`, `+0.18 MiB` in `stat_end`) and correlates strongly with TRN/iSAM2 keyframes (`r = 0.862`, `+0.165 MiB/KF`). This is consistent with retained factor-graph state rather than an unbounded stationary leak; very long missions may eventually benefit from fixed-lag smoothing / marginalization.
- `dem_builder_node` remains bounded by `max_submap_chunks = 200` (and decreased by `1.75 MiB` during `stat_end`).

## Shutdown Verification

- Fixed recurring `terramechanic_odometry` exit code 1 caused by `rclpy._rclpy_pybind11.RCLError` during `SIGINT` wait-set race (`rcl/wait.c:130`). Verified `3/3` standalone `SIGINT` exits with code `0` and clean teardown inside the 180 s Gazebo run (`[INFO] [terramechanic_odometry-2]: process has finished cleanly`).
- All 6 localization nodes exited cleanly (`process has finished cleanly`).
- Remaining minor defect: `odom_visualizer-3` raised `rclpy.executors.ExternalShutdownException` inside its background `Thread-1 (spin)` thread during `SIGINT` teardown (3 error lines in raw log).

## Artifacts

- Plots:
  - [xy_trajectories.png](xy_trajectories.png)
  - [horizontal_error_vs_time.png](horizontal_error_vs_time.png)
  - [orientation_comparison.png](orientation_comparison.png)
  - [cpu_memory_vs_time.png](cpu_memory_vs_time.png)
  - [timing_discrepancies.png](timing_discrepancies.png)
- Summaries:
  - [metrics.json](metrics.json)
  - [summary_trajectory.csv](summary_trajectory.csv)
  - [resource_timeline.csv](resource_timeline.csv)
  - [tf_and_counts.json](tf_and_counts.json)
- Raw JSONL and launch logs (`raw_samples.jsonl`, `02_robot.log`, `03_localization.log`, etc.) are kept local only.

## Reproduction Commands

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# 1. Start persistent Gazebo world if not already running
ros2 launch base_station_bringup world_only.launch.xml

# 2. Spawn robot and localization stack
ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha
ros2 launch ugv_localization terramechanic_localization.launch.py bot_name:=alpha use_sim_time:=true

# 3. Publish the finite open-loop /cmd_vel profile above for 180 s while recording
#    /imu/data, /imu/data_filtered, wheel odom, /odometry/filtered, TF, TRN corrections,
#    evaluation-only ground truth, and /proc/<pid>/{status,stat} for dem_builder/fuser/trn.

# 4. Graceful shutdown (SIGINT localization -> robot), then despawn alpha (leave world running)
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL'
```
