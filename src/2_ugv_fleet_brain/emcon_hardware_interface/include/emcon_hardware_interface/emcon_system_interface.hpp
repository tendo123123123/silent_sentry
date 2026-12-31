// Copyright 2026 Silent Sentry Project
// SPDX-License-Identifier: Apache-2.0
//
// EMCON — ros2_control SystemInterface
// Bridges joint commands across ROS_DOMAIN_IDs via gz-transport.

#ifndef EMCON_HARDWARE_INTERFACE__EMCON_SYSTEM_INTERFACE_HPP_
#define EMCON_HARDWARE_INTERFACE__EMCON_SYSTEM_INTERFACE_HPP_

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "rclcpp/macros.hpp"
#include "rclcpp_lifecycle/state.hpp"

// gz-transport — must be fully included (no forward decl due to inline templates)
#include <gz/transport/Node.hh>
#include <gz/msgs/model.pb.h>
#include <gz/msgs/double.pb.h>
#include "emcon_hardware_interface/actuation_health.hpp"
#include "emcon_hardware_interface/feedback_health.hpp"

namespace emcon_hardware_interface
{

/// Joint data holder for internal bookkeeping
struct JointData
{
  std::string name;
  double position = 0.0;
  double velocity = 0.0;
  double command  = 0.0;
  /// "position" or "velocity"
  std::string command_interface_type;

  /// gz-transport command topic name (kept for safe unadvertise + re-advertise)
  std::string cmd_topic;

  /// Publisher for this joint's commands
  gz::transport::Node::Publisher pub;

  /// Task 59 P2/P4 per-joint write & discovery diagnostics (low-overhead counters)
  uint64_t valid_writes = 0;
  uint64_t skipped_invalid_pub = 0;
  uint64_t failed_publish = 0;
  uint64_t nonfinite_cmd_rejected = 0;
  uint64_t pre_act_nonfinite_rejected = 0;
  uint64_t runtime_nonfinite_rejected = 0;
  bool ever_finite_cmd = false;
  uint64_t actual_vel_clamps = 0;
  uint64_t nonzero_cmd_cycles = 0;
  uint64_t nonzero_pub_cycles = 0;
  uint64_t readvertise_count = 0;
  double last_readvertise_wall_s = -1.0;
  double last_raw_cmd = 0.0;
  double last_out_cmd = 0.0;
  double last_nonzero_cmd = 0.0;
  std::string last_clamp_reason = "none";
};

class EmconSystemInterface : public hardware_interface::SystemInterface
{
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(EmconSystemInterface)

  // lifecycle callbacks
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & hardware_info) override;

  hardware_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_cleanup(
    const rclcpp_lifecycle::State & previous_state) override;

  // realtime loop
  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  // gz-transport callback
  void on_gz_joint_state(const gz::msgs::Model & msg);
  // Task 59 P4: Tear down and recreate outbound gz_pub_node_ on suspected blackhole
  void recreate_pub_node(double now_wall_s, const char * reason);

  // data
  std::vector<JointData> joints_;

  /// Gazebo model name (set from URDF hardware param "bot_name")
  std::string bot_name_;

  /// Gazebo world name (set from URDF hardware param "world_name")
  std::string world_name_;

  /// gz-transport node for inbound joint_state subscription (kept stable)
  std::unique_ptr<gz::transport::Node> gz_node_;
  /// Separate gz-transport node for outbound joint commands (recreated on blackhole fault)
  std::unique_ptr<gz::transport::Node> gz_pub_node_;
  uint64_t pub_node_recreate_count_ = 0;
  double last_pub_node_recreate_wall_s_ = -1.0;

  /// Protects joints_ state data written by the gz-transport callback thread
  std::mutex state_mutex_;

  /// Task 53 P4.2 / Task 54 P1.4: Continuous per-required-joint health validation
  EmconFeedbackHealth feedback_health_;
  /// Task 59 P4: Publisher discovery & wheel-response actuation health monitor
  EmconActuationHealth actuation_health_;
  ActuationState last_logged_act_state_ = ActuationState::INITIALIZING;
  uint64_t gz_state_msg_count_ = 0;
  uint64_t nonzero_cmd_while_zero_state_ticks_ = 0;
  uint64_t write_cycle_count_ = 0;
  double last_diag_log_wall_s_ = -1.0;
  double last_gz_state_sim_s_ = -1.0;
  bool warned_zero_joint_state_ = false;
  bool warned_fault_active_ = false;
  bool warned_invalid_pub_ = false;
  bool warned_failed_pub_ = false;
  bool warned_nonfinite_cmd_ = false;
  bool warned_act_fault_ = false;
};

}  // namespace emcon_hardware_interface

#endif  // EMCON_HARDWARE_INTERFACE__EMCON_SYSTEM_INTERFACE_HPP_
