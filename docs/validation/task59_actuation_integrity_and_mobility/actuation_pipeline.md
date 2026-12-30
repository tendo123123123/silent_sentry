# Task 59 — Actuation Pipeline

## End-to-End Command and Feedback Path

1. **Navigation / velocity source:** `/{bot}/velocity_smoother` publishes `geometry_msgs/Twist` on `/{bot}/cmd_vel` (single publisher verified via `cmd_auth_hist`).
2. **Ackermann kinematics:** `ackermann_twist_controller` converts `cmd_vel` (at 50 Hz timer) into rear wheel angular velocities and front steering angles, publishing `std_msgs/Float64MultiArray` on:
   - `/{bot}/forward_velocity_controller/commands` (`base_back_left_wheel_joint`, `base_back_right_wheel_joint`)
   - `/{bot}/forward_position_controller/commands` (`base_front_left_steering_joint`, `base_front_right_steering_joint`)
3. **ros2_control hardware plugin (`EmconSystemInterface`):**
   - `read()` copies inbound gz-transport `/world/thar_desert/model/{bot}/joint_state` frames validated by `EmconFeedbackHealth` (6 required joints, finite axis data, monotonic sim timestamps).
   - `write()` validates `std::isfinite(joint.command)` (rejects `NaN`, `+inf`, `-inf`), tracks per-joint `pub.Valid()`, `pub.Publish()`, `pub.HasConnections()`, `actual_vel_clamps`, and `readvertise_count`, runs `EmconActuationHealth`, and publishes `gz::msgs::Double` on `/model/{bot}/joint/{joint}/{cmd_vel|cmd_pos}`.
4. **Gazebo transport & physics plugins:**
   - `gz::sim::systems::JointController` on both rear drive wheels (`max_velocity=3.0 rad/s`, `max_effort=2000`, `p_gain=20`, `i_gain=0.5`).
   - `gz::sim::systems::JointPositionController` on both front steering joints (`p_gain=50`, `i_gain=0.1`, `d_gain=1.0`).
   - `gz::sim::systems::JointStatePublisher` publishes all 6 joint states back to gz-transport.

## Task 59 Instrumentation & Safeguards

- **Per-joint low-overhead counters** emitted periodically via `[EMCON_DIAG]` (`valid_writes`, `skipped_invalid_pub`, `failed_publish`, `nonfinite_cmd_rejected`, `actual_vel_clamps`, `nonzero_cmd_cycles`, `nonzero_pub_cycles`, `has_conn`, `readvertise_count`, `pub_node_recreate_count`).
- **Actuation-health state machine** (`actuation_health.hpp` and Python mirror `task59_actuation_health.py`):
  `INITIALIZING -> READY -> COMMAND_PENDING -> RESPONDING -> ACTUATION_SUSPECT -> ACTUATION_FAULT -> SAFE_HOLD`.
- **Fail-safe asymmetric-drive guard:** holds rear `cmd_vel = 0.0` whenever inbound feedback is unhealthy or any of the 4 commanded publishers reports `!Valid() || !HasConnections()`.
- **Active 4-joint preflight check** (`preflight_verify_and_recover_controller` in `task59_runner.py`): sends a bounded gentle pulse (`0.20 m/s`, `0.04 rad/s`, `1.6 s`) and verifies `bl_wheel >= 0.30 rad/s`, `br_wheel >= 0.30 rad/s`, `fl_steer >= 0.04 rad`, and `fr_steer >= 0.04 rad` before patrol starts. If any joint fails, restarts ONLY that robot's `bot_controller.launch.py` process (up to 4 attempts).
