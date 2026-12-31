// Copyright 2026 Silent Sentry Project
// SPDX-License-Identifier: Apache-2.0
//
// Task 60 P2/P3 (upgrading Task 59 P4): Zero-GT actuation-health state machine.
// Fixes Task 59 P0.12 (drive_permitted enforcement) and P0.13:
//   - Fault latching: ACTUATION_FAULT does NOT clear on zero command.
//   - Direction agreement: opposite-sign wheel velocity is rejected.
//   - Re-arm guard: after feedback/pub interruption, requires a zero command
//     before authorizing fresh nonzero drive commands.

#ifndef EMCON_HARDWARE_INTERFACE__ACTUATION_HEALTH_HPP_
#define EMCON_HARDWARE_INTERFACE__ACTUATION_HEALTH_HPP_

#include <cmath>
#include <cstdint>
#include <string>

namespace emcon_hardware_interface
{

enum class ActuationState
{
  INITIALIZING,
  READY,
  COMMAND_PENDING,
  RESPONDING,
  ACTUATION_SUSPECT,
  ACTUATION_FAULT,
  SAFE_HOLD,
};

inline const char * actuationStateName(ActuationState s)
{
  switch (s) {
    case ActuationState::INITIALIZING: return "INITIALIZING";
    case ActuationState::READY: return "READY";
    case ActuationState::COMMAND_PENDING: return "COMMAND_PENDING";
    case ActuationState::RESPONDING: return "RESPONDING";
    case ActuationState::ACTUATION_SUSPECT: return "ACTUATION_SUSPECT";
    case ActuationState::ACTUATION_FAULT: return "ACTUATION_FAULT";
    case ActuationState::SAFE_HOLD: return "SAFE_HOLD";
  }
  return "UNKNOWN";
}

struct ActuationHealthConfig
{
  double nonzero_cmd_thresh_rad_s = 0.05;
  double responding_vel_thresh_rad_s = 0.02;
  double disconnected_readv_interval_s = 1.0;
  double disconnected_fault_timeout_s = 8.0;
  double no_response_suspect_s = 2.0;
  double no_response_fault_s = 6.0;
};

struct ActuationInput
{
  double now_wall_s = 0.0;
  bool sim_paused = false;
  bool feedback_healthy = false;
  bool all_drive_pubs_connected = false;
  bool all_steer_pubs_connected = false;
  double cmd_bl_rad_s = 0.0;
  double cmd_br_rad_s = 0.0;
  double vel_bl_rad_s = 0.0;
  double vel_br_rad_s = 0.0;
};

struct ActuationSnapshot
{
  ActuationState state = ActuationState::INITIALIZING;
  std::string reason = "awaiting_init";
  bool drive_permitted = false;
  bool fault_latched = false;
  bool awaiting_zero_rearm = false;
  double fault_elapsed_s = 0.0;
};

class EmconActuationHealth
{
public:
  EmconActuationHealth() = default;
  explicit EmconActuationHealth(const ActuationHealthConfig & cfg) : cfg_(cfg) {}

  void reset()
  {
    state_ = ActuationState::INITIALIZING;
    reason_ = "awaiting_init";
    ever_ready_ = false;
    disconn_since_s_ = -1.0;
    pending_since_s_ = -1.0;
    fault_latched_ = false;
    safe_hold_latched_ = false;
    awaiting_zero_rearm_ = false;
  }

  void clearFaultAfterVerification()
  {
    if (safe_hold_latched_) {
      return;  // SAFE_HOLD requires full reset()
    }
    fault_latched_ = false;
    awaiting_zero_rearm_ = true;
    pending_since_s_ = -1.0;
    state_ = ActuationState::READY;
    reason_ = "cleared_awaiting_zero_rearm";
  }

  void latchSafeHold(const std::string & why)
  {
    safe_hold_latched_ = true;
    fault_latched_ = true;
    state_ = ActuationState::SAFE_HOLD;
    reason_ = why;
  }

  ActuationSnapshot update(const ActuationInput & in)
  {
    ActuationSnapshot out;
    if (safe_hold_latched_) {
      out.state = ActuationState::SAFE_HOLD;
      out.reason = reason_;
      out.drive_permitted = false;
      out.fault_latched = true;
      return out;
    }

    if (fault_latched_) {
      out.state = ActuationState::ACTUATION_FAULT;
      out.reason = reason_;
      out.drive_permitted = false;
      out.fault_latched = true;
      return out;
    }

    if (in.sim_paused) {
      out.state = state_;
      out.reason = "sim_paused";
      out.drive_permitted = false;
      out.awaiting_zero_rearm = awaiting_zero_rearm_;
      return out;
    }

    const bool pubs_ready = in.all_drive_pubs_connected && in.all_steer_pubs_connected;
    if (!in.feedback_healthy || !pubs_ready) {
      if (ever_ready_) {
        // Require a fresh zero command after reconnection so stale nonzero cmds cannot resume!
        awaiting_zero_rearm_ = true;
      }
      if (disconn_since_s_ < 0.0) {
        disconn_since_s_ = in.now_wall_s;
      }
      const double elapsed = in.now_wall_s - disconn_since_s_;
      out.fault_elapsed_s = elapsed;
      if (!ever_ready_) {
        if (elapsed >= cfg_.disconnected_fault_timeout_s) {
          state_ = ActuationState::ACTUATION_FAULT;
          fault_latched_ = true;
          reason_ = !pubs_ready ? "pub_discovery_timeout" : "feedback_init_timeout";
        } else {
          state_ = ActuationState::INITIALIZING;
          reason_ = !pubs_ready ? "awaiting_pub_connections" : "awaiting_feedback_health";
        }
      } else {
        if (elapsed >= cfg_.disconnected_fault_timeout_s) {
          state_ = ActuationState::ACTUATION_FAULT;
          fault_latched_ = true;
          reason_ = !pubs_ready ? "pub_connection_lost" : "feedback_lost";
        } else {
          state_ = ActuationState::ACTUATION_SUSPECT;
          reason_ = !pubs_ready ? "pub_connection_interrupted" : "feedback_interrupted";
        }
      }
      pending_since_s_ = -1.0;
      out.state = state_;
      out.reason = reason_;
      out.drive_permitted = false;
      out.fault_latched = fault_latched_;
      out.awaiting_zero_rearm = awaiting_zero_rearm_;
      return out;
    }

    // All publishers connected and feedback healthy!
    disconn_since_s_ = -1.0;
    ever_ready_ = true;

    const bool finite_cmds = std::isfinite(in.cmd_bl_rad_s) && std::isfinite(in.cmd_br_rad_s);
    const bool nonzero_cmd =
      finite_cmds &&
      (std::abs(in.cmd_bl_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s ||
      std::abs(in.cmd_br_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s);

    if (!finite_cmds) {
      state_ = ActuationState::ACTUATION_FAULT;
      fault_latched_ = true;
      reason_ = "runtime_nonfinite_cmd";
      out.state = state_;
      out.reason = reason_;
      out.drive_permitted = false;
      out.fault_latched = true;
      return out;
    }

    if (!nonzero_cmd) {
      awaiting_zero_rearm_ = false;
      pending_since_s_ = -1.0;
      state_ = ActuationState::READY;
      reason_ = "ok";
      out.state = state_;
      out.reason = reason_;
      out.drive_permitted = true;
      return out;
    }

    if (awaiting_zero_rearm_) {
      state_ = ActuationState::ACTUATION_SUSPECT;
      reason_ = "awaiting_zero_cmd_rearm";
      out.state = state_;
      out.reason = reason_;
      out.drive_permitted = false;
      out.awaiting_zero_rearm = true;
      return out;
    }

    // Nonzero drive command active — verify BOTH magnitude AND sign agreement!
    const bool bl_needed = std::abs(in.cmd_bl_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s;
    const bool br_needed = std::abs(in.cmd_br_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s;
    const bool bl_dir_bad = bl_needed &&
      std::abs(in.vel_bl_rad_s) >= cfg_.responding_vel_thresh_rad_s &&
      (in.cmd_bl_rad_s * in.vel_bl_rad_s < 0.0);
    const bool br_dir_bad = br_needed &&
      std::abs(in.vel_br_rad_s) >= cfg_.responding_vel_thresh_rad_s &&
      (in.cmd_br_rad_s * in.vel_br_rad_s < 0.0);
    const bool bl_ok = !bl_needed || (!bl_dir_bad && std::abs(in.vel_bl_rad_s) >= cfg_.responding_vel_thresh_rad_s);
    const bool br_ok = !br_needed || (!br_dir_bad && std::abs(in.vel_br_rad_s) >= cfg_.responding_vel_thresh_rad_s);

    if (bl_ok && br_ok) {
      pending_since_s_ = -1.0;
      state_ = ActuationState::RESPONDING;
      reason_ = "ok";
      out.state = state_;
      out.reason = reason_;
      out.drive_permitted = true;
      return out;
    }

    if (pending_since_s_ < 0.0) {
      pending_since_s_ = in.now_wall_s;
    }
    const double pend = in.now_wall_s - pending_since_s_;
    out.fault_elapsed_s = pend;
    const bool any_dir_bad = bl_dir_bad || br_dir_bad;
    if (pend >= cfg_.no_response_fault_s) {
      state_ = ActuationState::ACTUATION_FAULT;
      fault_latched_ = true;
      if (any_dir_bad) {
        reason_ = (bl_dir_bad && br_dir_bad) ? "both_wheels_wrong_direction" :
          (bl_dir_bad ? "bl_wheel_wrong_direction" : "br_wheel_wrong_direction");
      } else {
        reason_ = (!bl_ok && !br_ok) ? "both_wheels_zero_response" :
          (!bl_ok ? "bl_wheel_zero_response" : "br_wheel_zero_response");
      }
    } else if (pend >= cfg_.no_response_suspect_s) {
      state_ = ActuationState::ACTUATION_SUSPECT;
      if (any_dir_bad) {
        reason_ = (bl_dir_bad && br_dir_bad) ? "both_wheels_wrong_direction_yet" :
          (bl_dir_bad ? "bl_wheel_wrong_direction_yet" : "br_wheel_wrong_direction_yet");
      } else {
        reason_ = (!bl_ok && !br_ok) ? "both_wheels_no_response_yet" :
          (!bl_ok ? "bl_wheel_no_response_yet" : "br_wheel_no_response_yet");
      }
    } else {
      state_ = ActuationState::COMMAND_PENDING;
      reason_ = "awaiting_wheel_response";
    }
    out.state = state_;
    out.reason = reason_;
    out.drive_permitted = !fault_latched_;
    out.fault_latched = fault_latched_;
    return out;
  }

  ActuationState state() const { return state_; }
  const std::string & reason() const { return reason_; }
  bool isFaultLatched() const { return fault_latched_; }

private:
  ActuationHealthConfig cfg_;
  ActuationState state_ = ActuationState::INITIALIZING;
  std::string reason_ = "awaiting_init";
  bool ever_ready_ = false;
  double disconn_since_s_ = -1.0;
  double pending_since_s_ = -1.0;
  bool fault_latched_ = false;
  bool safe_hold_latched_ = false;
  bool awaiting_zero_rearm_ = false;
};

}  // namespace emcon_hardware_interface

#endif  // EMCON_HARDWARE_INTERFACE__ACTUATION_HEALTH_HPP_
