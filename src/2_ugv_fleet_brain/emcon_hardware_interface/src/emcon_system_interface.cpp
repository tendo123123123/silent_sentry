// Copyright 2026 Silent Sentry Project
// SPDX-License-Identifier: Apache-2.0
//
// EMCON — ros2_control SystemInterface implementation.
// Uses gz-transport to communicate joint commands/states directly with
// the Gazebo physics engine, bypassing ROS 2 DDS entirely.

#include "emcon_hardware_interface/emcon_system_interface.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace emcon_hardware_interface
{

//  on_init — Parse joint configuration from URDF HardwareInfo
hardware_interface::CallbackReturn EmconSystemInterface::on_init(
  const hardware_interface::HardwareInfo & hardware_info)
{
  // Call the parent on_init (stores hardware_info into info_)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  if (hardware_interface::SystemInterface::on_init(hardware_info) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }
#pragma GCC diagnostic pop

  // Read custom hardware parameters from URDF <ros2_control><hardware><param>
  auto it_bot = info_.hardware_parameters.find("bot_name");
  bot_name_ = (it_bot != info_.hardware_parameters.end()) ? it_bot->second : "autobot";

  auto it_world = info_.hardware_parameters.find("world_name");
  world_name_ = (it_world != info_.hardware_parameters.end()) ? it_world->second : "thar_desert";

  RCLCPP_INFO(
    get_logger(),
    "[EMCON] Initializing Data Diode for model='%s' in world='%s'",
    bot_name_.c_str(), world_name_.c_str());

  // Parse joints from the URDF <ros2_control> block
  joints_.resize(info_.joints.size());
  for (size_t i = 0; i < info_.joints.size(); ++i) {
    joints_[i].name = info_.joints[i].name;
    joints_[i].position = 0.0;
    joints_[i].velocity = 0.0;
    joints_[i].command  = 0.0;

    // Determine command type from the URDF command interfaces
    if (!info_.joints[i].command_interfaces.empty()) {
      joints_[i].command_interface_type = info_.joints[i].command_interfaces[0].name;
    } else {
      // Read-only joint (e.g. front wheel encoders)
      joints_[i].command_interface_type = "";
    }

    RCLCPP_INFO(
      get_logger(),
      "[EMCON]   Joint[%zu]: '%s'  cmd_type='%s'",
      i, joints_[i].name.c_str(), joints_[i].command_interface_type.c_str());
  }

  return hardware_interface::CallbackReturn::SUCCESS;
}

//  on_configure — Stand up the gz-transport node and subscribe to joint states
hardware_interface::CallbackReturn EmconSystemInterface::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  RCLCPP_INFO(get_logger(), "[EMCON] Creating gz-transport nodes (sub + pub)...");
  gz_node_ = std::make_unique<gz::transport::Node>();
  gz_pub_node_ = std::make_unique<gz::transport::Node>();
  pub_node_recreate_count_ = 0;
  last_pub_node_recreate_wall_s_ = -1.0;

  // Subscribe to the Gazebo joint state topic for this model
  // Gazebo publishes Model messages at: /world/<world>/model/<model>/joint_state
  const std::string joint_state_topic =
    "/world/" + world_name_ + "/model/" + bot_name_ + "/joint_state";

  if (!gz_node_->Subscribe(joint_state_topic, &EmconSystemInterface::on_gz_joint_state, this)) {
    RCLCPP_ERROR(
      get_logger(),
      "[EMCON] Failed to subscribe to gz-transport topic: %s",
      joint_state_topic.c_str());
    return hardware_interface::CallbackReturn::ERROR;
  }

  RCLCPP_INFO(
    get_logger(),
    "[EMCON] Subscribed to gz-transport: %s", joint_state_topic.c_str());

  // Advertise joint command topics
  for (auto & joint : joints_) {
    if (joint.command_interface_type.empty()) {
      continue;
    }

    std::string cmd_suffix;
    if (joint.command_interface_type == hardware_interface::HW_IF_POSITION) {
      cmd_suffix = "cmd_pos";
    } else if (joint.command_interface_type == hardware_interface::HW_IF_VELOCITY) {
      cmd_suffix = "cmd_vel";
    } else {
      continue;
    }

    const std::string topic =
      "/model/" + bot_name_ + "/joint/" + joint.name + "/" + cmd_suffix;

    joint.cmd_topic = topic;
    joint.pub = gz_pub_node_->Advertise<gz::msgs::Double>(topic);
    joint.last_readvertise_wall_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
    joint.readvertise_count = 0;
    RCLCPP_INFO(
      get_logger(),
      "[EMCON] Advertised command topic: %s (valid=%d)",
      topic.c_str(), joint.pub.Valid() ? 1 : 0);
  }
  actuation_health_.reset();
  last_logged_act_state_ = ActuationState::INITIALIZING;
  warned_act_fault_ = false;

  return hardware_interface::CallbackReturn::SUCCESS;
}

//  on_activate — Ready for real-time loop
hardware_interface::CallbackReturn EmconSystemInterface::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  RCLCPP_INFO(get_logger(), "[EMCON] Activating — Data Diode is live.");

  // Initialise commands to current state so there's no jerk on activation
  std::lock_guard<std::mutex> lock(state_mutex_);
  for (auto & joint : joints_) {
    if (joint.command_interface_type == hardware_interface::HW_IF_POSITION) {
      joint.command = joint.position;
    } else if (joint.command_interface_type == hardware_interface::HW_IF_VELOCITY) {
      joint.command = 0.0;
    }
  }

  return hardware_interface::CallbackReturn::SUCCESS;
}

//  on_deactivate
hardware_interface::CallbackReturn EmconSystemInterface::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  RCLCPP_INFO(get_logger(), "[EMCON] Deactivating — stopping commands.");
  return hardware_interface::CallbackReturn::SUCCESS;
}

//  on_cleanup — Tear down gz-transport
hardware_interface::CallbackReturn EmconSystemInterface::on_cleanup(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  RCLCPP_INFO(get_logger(), "[EMCON] Cleaning up gz-transport nodes.");
  for (auto & joint : joints_) {
    joint.pub = gz::transport::Node::Publisher();
  }
  gz_pub_node_.reset();
  gz_node_.reset();
  return hardware_interface::CallbackReturn::SUCCESS;
}

void EmconSystemInterface::recreate_pub_node(double now_wall_s, const char * reason)
{
  for (auto & joint : joints_) {
    joint.pub = gz::transport::Node::Publisher();
  }
  gz_pub_node_.reset();
  gz_pub_node_ = std::make_unique<gz::transport::Node>();
  ++pub_node_recreate_count_;
  last_pub_node_recreate_wall_s_ = now_wall_s;
  for (auto & joint : joints_) {
    if (joint.command_interface_type.empty() || joint.cmd_topic.empty()) {
      continue;
    }
    joint.pub = gz_pub_node_->Advertise<gz::msgs::Double>(joint.cmd_topic);
    joint.last_readvertise_wall_s = now_wall_s;
    ++joint.readvertise_count;
  }
  RCLCPP_WARN(
    get_logger(),
    "[EMCON_DIAG] Recreated gz_pub_node_ for '%s' (attempt=%lu, reason=%s)",
    bot_name_.c_str(),
    static_cast<unsigned long>(pub_node_recreate_count_),
    reason ? reason : "unknown");
}

//  read — Copy latest gz-transport state into ros2_control state interfaces
hardware_interface::return_type EmconSystemInterface::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  bool need_resub = false;
  uint64_t zero_ticks_snapshot = 0;
  const double now_wall_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const auto hsnap = feedback_health_.evaluate(now_wall_s, false);

    for (size_t i = 0; i < joints_.size(); ++i) {
      const auto & joint = joints_[i];
      const std::string pos_key = joint.name + "/" + hardware_interface::HW_IF_POSITION;
      const std::string vel_key = joint.name + "/" + hardware_interface::HW_IF_VELOCITY;

      if (has_state(pos_key)) {
        set_state(pos_key, joint.position);
      }
      if (has_state(vel_key)) {
        set_state(vel_key, joint.velocity);
      }
    }

    if (!hsnap.ever_valid) {
      ++nonzero_cmd_while_zero_state_ticks_;
      zero_ticks_snapshot = nonzero_cmd_while_zero_state_ticks_;
      if (nonzero_cmd_while_zero_state_ticks_ % 100 == 0 && gz_node_) {
        need_resub = true;
      }
      if (nonzero_cmd_while_zero_state_ticks_ >= 500 && !warned_zero_joint_state_) {
        warned_zero_joint_state_ = true;
        RCLCPP_ERROR(
          get_logger(),
          "[EMCON] ZERO valid complete inbound gz-transport joint_state messages on '/world/%s/model/%s/joint_state' after %lu ticks (reason=%s)! Holding wheel cmd_vel=0 (fail-safe).",
          world_name_.c_str(), bot_name_.c_str(),
          static_cast<unsigned long>(nonzero_cmd_while_zero_state_ticks_),
          hsnap.fault_reason.c_str());
      }
    } else if (!hsnap.healthy) {
      if (!warned_fault_active_) {
        warned_fault_active_ = true;
        RCLCPP_ERROR(
          get_logger(),
          "[EMCON] Continuous wheel-feedback fault active for '%s': %s (rejected=%lu, missing_wheel=%lu, nonfinite=%lu). Holding wheel cmd_vel=0.",
          bot_name_.c_str(), hsnap.fault_reason.c_str(),
          static_cast<unsigned long>(hsnap.rejected_msgs),
          static_cast<unsigned long>(hsnap.missing_wheel_msgs),
          static_cast<unsigned long>(hsnap.nonfinite_msgs));
      }
    } else {
      if (warned_fault_active_ || warned_zero_joint_state_) {
        RCLCPP_INFO(
          get_logger(),
          "[EMCON] Wheel-feedback healthy again for '%s' (valid_msgs=%lu, rejected=%lu).",
          bot_name_.c_str(),
          static_cast<unsigned long>(hsnap.valid_complete_msgs),
          static_cast<unsigned long>(hsnap.rejected_msgs));
      }
      nonzero_cmd_while_zero_state_ticks_ = 0;
      warned_zero_joint_state_ = false;
      warned_fault_active_ = false;
    }
  }
  if (need_resub && gz_node_) {
    const std::string joint_state_topic =
      "/world/" + world_name_ + "/model/" + bot_name_ + "/joint_state";
    gz_node_->Unsubscribe(joint_state_topic);
    const bool ok = gz_node_->Subscribe(
      joint_state_topic, &EmconSystemInterface::on_gz_joint_state, this);
    RCLCPP_WARN(
      get_logger(),
      "[EMCON] Retrying gz-transport subscribe '%s' after %lu ticks (ok=%s)",
      joint_state_topic.c_str(),
      static_cast<unsigned long>(zero_ticks_snapshot),
      ok ? "true" : "false");
  }

  return hardware_interface::return_type::OK;
}

//  write — Beam commands to Gazebo via gz-transport
hardware_interface::return_type EmconSystemInterface::write(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  ++write_cycle_count_;
  const double now_wall_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  FeedbackHealthSnapshot hsnap;
  double bl_vel = 0.0, br_vel = 0.0, fl_pos = 0.0, fr_pos = 0.0, sim_s = -1.0;
  uint64_t msg_cnt = 0;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    hsnap = feedback_health_.evaluate(now_wall_s, false);
    sim_s = last_gz_state_sim_s_;
    msg_cnt = gz_state_msg_count_;
    for (const auto & j : joints_) {
      if (j.name == "base_back_left_wheel_joint") {
        bl_vel = j.velocity;
      } else if (j.name == "base_back_right_wheel_joint") {
        br_vel = j.velocity;
      } else if (j.name == "base_front_left_steering_joint") {
        fl_pos = j.position;
      } else if (j.name == "base_front_right_steering_joint") {
        fr_pos = j.position;
      }
    }
  }

  // Task 59 P4: Verify gz-transport publisher discovery on ALL commanded joints.
  // If any publisher stays invalid or disconnected (>= 1.0 s), destroy the old handle
  // first (unadvertising per gz-transport Node.hh) and re-advertise to re-trigger discovery.
  bool all_drive_conn = true;
  bool all_steer_conn = true;
  double cmd_bl_finite = 0.0;
  double cmd_br_finite = 0.0;
  for (auto & joint : joints_) {
    if (joint.command_interface_type.empty()) {
      continue;
    }
    const bool valid = joint.pub.Valid();
    const bool conn = valid && joint.pub.HasConnections();
    if (!conn && gz_pub_node_ && !joint.cmd_topic.empty()) {
      if (joint.last_readvertise_wall_s < 0.0 ||
        (now_wall_s - joint.last_readvertise_wall_s) >= 1.0)
      {
        const bool prev_valid = valid;
        // Destroy old PublisherPrivate FIRST so gz-transport allows re-advertising.
        joint.pub = gz::transport::Node::Publisher();
        joint.pub = gz_pub_node_->Advertise<gz::msgs::Double>(joint.cmd_topic);
        joint.last_readvertise_wall_s = now_wall_s;
        ++joint.readvertise_count;
        RCLCPP_WARN(
          get_logger(),
          "[EMCON_DIAG] Re-advertising disconnected topic '%s' (attempt=%lu, prev_valid=%d, new_valid=%d, new_conn=%d)",
          joint.cmd_topic.c_str(),
          static_cast<unsigned long>(joint.readvertise_count),
          prev_valid ? 1 : 0,
          joint.pub.Valid() ? 1 : 0,
          joint.pub.HasConnections() ? 1 : 0);
      }
    }
    const bool conn_after = joint.pub.Valid() && joint.pub.HasConnections();
    if (joint.command_interface_type == hardware_interface::HW_IF_VELOCITY) {
      if (!conn_after) {
        all_drive_conn = false;
      }
    } else if (joint.command_interface_type == hardware_interface::HW_IF_POSITION) {
      if (!conn_after) {
        all_steer_conn = false;
      }
    }

    const std::string cmd_key = joint.name + "/" + joint.command_interface_type;
    if (has_command(cmd_key)) {
      joint.command = get_command<double>(cmd_key);
    }
    joint.last_raw_cmd = joint.command;
    if (std::isfinite(joint.command)) {
      if (joint.name == "base_back_left_wheel_joint") {
        cmd_bl_finite = joint.command;
      } else if (joint.name == "base_back_right_wheel_joint") {
        cmd_br_finite = joint.command;
      }
    }
  }

  const bool all_pubs_conn = all_drive_conn && all_steer_conn;
  ActuationInput ain;
  ain.now_wall_s = now_wall_s;
  ain.sim_paused = false;
  ain.feedback_healthy = hsnap.healthy;
  ain.all_drive_pubs_connected = all_drive_conn;
  ain.all_steer_pubs_connected = all_steer_conn;
  ain.cmd_bl_rad_s = cmd_bl_finite;
  ain.cmd_br_rad_s = cmd_br_finite;
  ain.vel_bl_rad_s = bl_vel;
  ain.vel_br_rad_s = br_vel;
  const ActuationSnapshot asnap = actuation_health_.update(ain);

  if (asnap.state != last_logged_act_state_) {
    RCLCPP_INFO(
      get_logger(),
      "[EMCON_DIAG] Actuation state '%s': %s -> %s (reason=%s, drive_conn=%d, steer_conn=%d, fb_healthy=%d)",
      bot_name_.c_str(),
      actuationStateName(last_logged_act_state_),
      actuationStateName(asnap.state),
      asnap.reason.c_str(),
      all_drive_conn ? 1 : 0,
      all_steer_conn ? 1 : 0,
      hsnap.healthy ? 1 : 0);
    last_logged_act_state_ = asnap.state;
  }
  if (asnap.state == ActuationState::ACTUATION_FAULT && !warned_act_fault_) {
    warned_act_fault_ = true;
    RCLCPP_ERROR(
      get_logger(),
      "[EMCON_DIAG] ACTUATION_FAULT on '%s': %s (drive_conn=%d, steer_conn=%d, fb_healthy=%d, elapsed=%.2fs)",
      bot_name_.c_str(), asnap.reason.c_str(),
      all_drive_conn ? 1 : 0, all_steer_conn ? 1 : 0, hsnap.healthy ? 1 : 0,
      asnap.fault_elapsed_s);
  } else if (asnap.state == ActuationState::RESPONDING || asnap.state == ActuationState::READY) {
    warned_act_fault_ = false;
  }

  // Task 59 P4: Recover from false-positive HasConnections()==1 blackholed ZMQ_PUB
  // sockets by destroying and recreating the dedicated outbound gz_pub_node_.
  const bool zero_wheel_fault =
    (asnap.state == ActuationState::ACTUATION_SUSPECT ||
    asnap.state == ActuationState::ACTUATION_FAULT) &&
    (asnap.reason.find("no_response_yet") != std::string::npos ||
    asnap.reason.find("zero_response") != std::string::npos);
  if (zero_wheel_fault && pub_node_recreate_count_ < 5 &&
    (last_pub_node_recreate_wall_s_ < 0.0 ||
    (now_wall_s - last_pub_node_recreate_wall_s_) >= 2.5))
  {
    recreate_pub_node(now_wall_s, asnap.reason.c_str());
  }

  for (size_t i = 0; i < joints_.size(); ++i) {
    auto & joint = joints_[i];

    // Skip read-only joints (no command interface)
    if (joint.command_interface_type.empty()) {
      continue;
    }

    if (!std::isfinite(joint.command)) {
      ++joint.nonfinite_cmd_rejected;
      if (joint.ever_finite_cmd) {
        ++joint.runtime_nonfinite_rejected;
        joint.last_clamp_reason = "runtime_nonfinite_cmd";
        // Task 60 P3: Never allow a previous nonzero command to persist after a runtime NaN/Inf.
        if (joint.pub.Valid() && joint.command_interface_type == hardware_interface::HW_IF_VELOCITY) {
          gz::msgs::Double zmsg;
          zmsg.set_data(0.0);
          joint.pub.Publish(zmsg);
          joint.last_out_cmd = 0.0;
        }
      } else {
        ++joint.pre_act_nonfinite_rejected;
        joint.last_clamp_reason = "pre_act_nonfinite_cmd";
      }
      if (!warned_nonfinite_cmd_) {
        warned_nonfinite_cmd_ = true;
        RCLCPP_ERROR(
          get_logger(),
          "[EMCON_DIAG] Rejected non-finite command on '%s/%s' (count=%lu, pre_act=%lu, runtime=%lu)",
          bot_name_.c_str(), joint.name.c_str(),
          static_cast<unsigned long>(joint.nonfinite_cmd_rejected),
          static_cast<unsigned long>(joint.pre_act_nonfinite_rejected),
          static_cast<unsigned long>(joint.runtime_nonfinite_rejected));
      }
      continue;
    }
    joint.ever_finite_cmd = true;

    if (std::abs(joint.command) > 1e-3) {
      ++joint.nonzero_cmd_cycles;
      joint.last_nonzero_cmd = joint.command;
    }

    if (!joint.pub.Valid()) {
      ++joint.skipped_invalid_pub;
      joint.last_clamp_reason = "invalid_pub";
      if (!warned_invalid_pub_) {
        warned_invalid_pub_ = true;
        RCLCPP_ERROR(
          get_logger(),
          "[EMCON_DIAG] Publisher INVALID on '%s/%s' (skipped=%lu)",
          bot_name_.c_str(), joint.name.c_str(),
          static_cast<unsigned long>(joint.skipped_invalid_pub));
      }
      continue;
    }

    // Task 60 P3 (fixes P0.12): Directly enforce asnap.drive_permitted on final output!
    // Never drive rear wheels when feedback is unhealthy, any commanded pub is disconnected,
    // a zero-cmd re-arm is pending, or ACTUATION_FAULT / SAFE_HOLD is latched.
    double out_cmd = joint.command;
    if ((!hsnap.healthy || !all_pubs_conn || !asnap.drive_permitted) &&
      joint.command_interface_type == hardware_interface::HW_IF_VELOCITY)
    {
      ++joint.actual_vel_clamps;
      joint.last_clamp_reason = !hsnap.healthy ? hsnap.fault_reason :
        (!all_drive_conn ? "drive_pub_disconnected" :
        (!all_steer_conn ? "steer_pub_disconnected" : asnap.reason));
      if (std::abs(joint.command) > 1e-3) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "[EMCON] Clamping nonzero cmd=%.3f to 0 on '%s/%s' (reason=%s, ever_valid=%s, valid_msgs=%lu, rejected=%lu, total_clamps=%lu, drive_conn=%d, steer_conn=%d)",
          joint.command, bot_name_.c_str(), joint.name.c_str(),
          joint.last_clamp_reason.c_str(), hsnap.ever_valid ? "true" : "false",
          static_cast<unsigned long>(hsnap.valid_complete_msgs),
          static_cast<unsigned long>(hsnap.rejected_msgs),
          static_cast<unsigned long>(joint.actual_vel_clamps),
          all_drive_conn ? 1 : 0, all_steer_conn ? 1 : 0);
      }
      out_cmd = 0.0;
    } else {
      joint.last_clamp_reason = "none";
    }

    gz::msgs::Double msg;
    msg.set_data(out_cmd);
    joint.last_out_cmd = out_cmd;

    const bool pub_ok = joint.pub.Publish(msg);
    if (!pub_ok) {
      ++joint.failed_publish;
      joint.last_clamp_reason = "publish_failed";
      if (!warned_failed_pub_) {
        warned_failed_pub_ = true;
        RCLCPP_ERROR(
          get_logger(),
          "[EMCON_DIAG] gz-transport Publish() returned FALSE on '%s/%s' (failed=%lu)",
          bot_name_.c_str(), joint.name.c_str(),
          static_cast<unsigned long>(joint.failed_publish));
      }
    } else {
      ++joint.valid_writes;
      if (std::abs(out_cmd) > 1e-3) {
        ++joint.nonzero_pub_cycles;
      }
    }
  }

  // Periodic low-overhead summary every 2.0 s wall time
  if (last_diag_log_wall_s_ < 0.0 || (now_wall_s - last_diag_log_wall_s_) >= 2.0) {
    last_diag_log_wall_s_ = now_wall_s;
    const JointData * bl = nullptr;
    const JointData * br = nullptr;
    const JointData * fls = nullptr;
    const JointData * frs = nullptr;
    for (const auto & j : joints_) {
      if (j.name == "base_back_left_wheel_joint") {
        bl = &j;
      } else if (j.name == "base_back_right_wheel_joint") {
        br = &j;
      } else if (j.name == "base_front_left_steering_joint") {
        fls = &j;
      } else if (j.name == "base_front_right_steering_joint") {
        frs = &j;
      }
    }
    if (bl && br && fls && frs) {
      RCLCPP_INFO(
        get_logger(),
        "[EMCON_DIAG] bot=%s act=%s pnode_rv=%lu cycles=%lu sim_s=%.2f healthy=%d ever_valid=%d gz_msgs=%lu rej=%lu "
        "bl(raw=%.3f out=%.3f vel=%.4f ok=%lu inv=%lu fail=%lu nf=%lu clp=%lu nz_c=%lu nz_p=%lu has_conn=%d readv=%lu rsn=%s) "
        "br(raw=%.3f out=%.3f vel=%.4f ok=%lu inv=%lu fail=%lu nf=%lu clp=%lu nz_c=%lu nz_p=%lu has_conn=%d readv=%lu rsn=%s) "
        "steer(fl=%.4f hc=%d rv=%lu fr=%.4f hc=%d rv=%lu)",
        bot_name_.c_str(),
        actuationStateName(asnap.state),
        static_cast<unsigned long>(pub_node_recreate_count_),
        static_cast<unsigned long>(write_cycle_count_),
        sim_s,
        hsnap.healthy ? 1 : 0,
        hsnap.ever_valid ? 1 : 0,
        static_cast<unsigned long>(msg_cnt),
        static_cast<unsigned long>(hsnap.rejected_msgs),
        bl->last_raw_cmd, bl->last_out_cmd, bl_vel,
        static_cast<unsigned long>(bl->valid_writes),
        static_cast<unsigned long>(bl->skipped_invalid_pub),
        static_cast<unsigned long>(bl->failed_publish),
        static_cast<unsigned long>(bl->nonfinite_cmd_rejected),
        static_cast<unsigned long>(bl->actual_vel_clamps),
        static_cast<unsigned long>(bl->nonzero_cmd_cycles),
        static_cast<unsigned long>(bl->nonzero_pub_cycles),
        bl->pub.HasConnections() ? 1 : 0,
        static_cast<unsigned long>(bl->readvertise_count),
        bl->last_clamp_reason.c_str(),
        br->last_raw_cmd, br->last_out_cmd, br_vel,
        static_cast<unsigned long>(br->valid_writes),
        static_cast<unsigned long>(br->skipped_invalid_pub),
        static_cast<unsigned long>(br->failed_publish),
        static_cast<unsigned long>(br->nonfinite_cmd_rejected),
        static_cast<unsigned long>(br->actual_vel_clamps),
        static_cast<unsigned long>(br->nonzero_cmd_cycles),
        static_cast<unsigned long>(br->nonzero_pub_cycles),
        br->pub.HasConnections() ? 1 : 0,
        static_cast<unsigned long>(br->readvertise_count),
        br->last_clamp_reason.c_str(),
        fl_pos, fls->pub.HasConnections() ? 1 : 0, static_cast<unsigned long>(fls->readvertise_count),
        fr_pos, frs->pub.HasConnections() ? 1 : 0, static_cast<unsigned long>(frs->readvertise_count));
    }
  }

  return hardware_interface::return_type::OK;
}

//  gz-transport callback — Runs on gz-transport's I/O thread
void EmconSystemInterface::on_gz_joint_state(const gz::msgs::Model & msg)
{
  const double wall_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  std::vector<EmconFeedbackHealth::JointObs> obs;
  obs.reserve(msg.joint_size());
  for (int j = 0; j < msg.joint_size(); ++j) {
    const auto & gz_joint = msg.joint(j);
    EmconFeedbackHealth::JointObs jo;
    jo.name = gz_joint.name();
    jo.has_axis = gz_joint.has_axis1();
    if (jo.has_axis) {
      jo.position = gz_joint.axis1().position();
      jo.velocity = gz_joint.axis1().velocity();
    }
    obs.push_back(std::move(jo));
  }
  const bool has_stamp = msg.has_header() && msg.header().has_stamp();
  const double src_sim_s = has_stamp
    ? (static_cast<double>(msg.header().stamp().sec()) +
       static_cast<double>(msg.header().stamp().nsec()) * 1e-9)
    : -1.0;

  std::lock_guard<std::mutex> lock(state_mutex_);
  // Validate BEFORE counting or updating live joint state!
  if (!feedback_health_.ingestFrame(obs, wall_s, src_sim_s, has_stamp)) {
    return;
  }
  ++gz_state_msg_count_;
  if (has_stamp && std::isfinite(src_sim_s)) {
    last_gz_state_sim_s_ = src_sim_s;
  }

  for (const auto & jo : obs) {
    for (auto & joint : joints_) {
      if (joint.name == jo.name) {
        joint.position = jo.position;
        joint.velocity = jo.velocity;
        break;
      }
    }
  }
}

}  // namespace emcon_hardware_interface

// pluginlib registration 
PLUGINLIB_EXPORT_CLASS(
  emcon_hardware_interface::EmconSystemInterface,
  hardware_interface::SystemInterface)
