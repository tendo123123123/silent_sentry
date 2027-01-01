# Task 66 P2 — Root Cause of Beta IMU Duplicates (`16,160`) and Reversals (`318`)

## Executive Conclusion

**Root cause (100% reproduced and eliminated):** A leftover **`/beta/ros_gz_bridge` (`parameter_bridge`, `PID 4023450`, `GID 01.10.9d.9f.fa.ca.8d.15.f2.69.e0.23.00.00.1a.03`)** from Task 65 P4 (`1bot_beta/beta`) remained alive inside `CYCLONEDDS_URI=file:///tmp/ss_cyclone_fleet3.xml` alongside a leftover `/beta/robot_state_publisher` (`PID 4023445`) and a hung Task 64 `ros_gz_sim create` (`PID 2642115`).

When Task 65 P6 launched its own `/beta/ros_gz_bridge`, **both** bridge processes simultaneously bridged native Gazebo `/beta/imu` (`100 Hz`, clean, single publisher) onto ROS `/beta/imu`, producing:
1. **Exactly 2× message count** (`32,321 = 16,161 + 16,160` in Task 65 `stream_completeness.csv`, reproduced live as `1,358 = 679 × 2` in `before_cleanup_cyclone`).
2. **Inter-publisher timestamp reversals** (`318` in Task 65 `stream_completeness.csv` over `161.60 s`, reproduced live as `6` reversals over `6.78 s` in `before_cleanup_cyclone`) as the two independent DDS bridge processes delivered messages out of strict order.
3. **Downstream `imu_filter_madgwick_node` orientation perturbation:** All `1,358` raw messages passed into Madgwick and exited on `/beta/imu/data_filtered`. Every reversal timestamp (`6/6`) produced an immediate conflicting orientation payload, propagating into **`17/679` conflicting duplicate groups** (max orientation discrepancy **`0.7563°`**, `0.225–0.229°` right on the reversal stamps; `max_la_diff = 0.0`, `max_av_diff = 0.0`).
4. **Production `fuser_node` protection:** `FuserNode::imu_callback` calls `SensorFreshnessState::ingest()`, which rejects duplicate (`dt == 0`) and reversed (`dt < 0`) IMU stamps before preintegration. However, Madgwick's filtered **orientation** was still slightly perturbed (`≤ 0.756°`) on Task 65 P6 before the duplicate bridge was removed.

## Controlled Before vs. After Measurement (`imu_stream_provenance.csv`)

| Run Tag | Stage | Topic | `n` | `distinct_ts` | `dup_msgs` | `dup_ident` | `dup_conf` | `revs_total` | `pub_count` | `rate_sim_hz` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `before_cleanup_cyclone` | `1_native_gz_imu` | `/beta/imu` | 740 | 740 | **0** | 0 | 0 | **0** | 1 | 100.0 |
| `before_cleanup_cyclone` | `2_ros_raw_imu` | `/beta/imu` | **1,358** | **679** | **679** | 679 | 0 | **6** | **2** | 100.0 |
| `before_cleanup_cyclone` | `3_ros_filtered_imu` | `/beta/imu/data_filtered` | **1,358** | **679** | **679** | 662 | **17** | **6** | 1 | 100.0 |
| `after_cleanup` | `1_native_gz_imu` | `/beta/imu` | 926 | 926 | **0** | 0 | 0 | **0** | 1 | 100.0 |
| `after_cleanup` | `2_ros_raw_imu` | `/beta/imu` | 858 | 858 | **0** | 0 | 0 | **0** | **1** | 100.0 |
| `after_cleanup` | `3_ros_filtered_imu` | `/beta/imu/data_filtered` | 858 | 858 | **0** | 0 | 0 | **0** | 1 | 100.0 |
| `after_cleanup` | `4_fuser_imu_stats` | `/beta/fuser/imu_stats` | 821 | 821 | **0** | — | — | **0** | — | 100.0 |

In `after_cleanup`, `fuser_node` reported cumulative `rx=1377, init=1, integrate=1376, dup=0, rev=0, invalid=0, reanchor=0, clock_reset=0, sum_dt_s=13.760, elapsed_valid_s=13.760`.

## Note on Per-Message DDS GID Visibility

On ROS 2 Jazzy + CycloneDDS, `rclpy` `handle.take_message()` populates `source_timestamp` and `received_timestamp` in `msg_info`, not per-message `publisher_gid`. Consequently, `revs_intra_gid` in `imu_stream_provenance.csv` reflects the concatenated discovered-publisher label on `2_ros_raw_imu`; cross-publisher attribution is established conclusively by:
- `ros2 topic info -v --no-daemon /beta/imu` showing exactly **2** publisher GIDs (`01.10.9d.9f.fa.ca.8d.15.f2.69.e0.23.00.00.1a.03` = leftover `PID 4023450` + new `t66_imu_bridge`),
- `1_native_gz_imu` having **0** duplicates and **0** reversals,
- eliminating `PID 4023450` immediately reducing all stages (`1–4`) to **0** duplicates and **0** reversals.

## Other Native Notes

- `bot.urdf.xacro` configures `<update_rate>400</update_rate>`, which is capped by `thar_desert`'s `0.01 s` physics step to **`100.0 Hz`** (`max_gap_s = 0.01 s`). This rate cap does **not** cause duplicates or reversals.
- **No production estimator code change was needed** for IMU ingestion — the defect was leftover bridge process hygiene. Removing the 6 leftover Task 64/65 PIDs (`4023414/4023445`, `4023415/4023450`, `2641902/2642115`) resolved it completely without touching `thar_desert`.
- Task 66 live scripts check `ros2 topic info -v --no-daemon` publisher counts and clean up spawned process groups explicitly.
