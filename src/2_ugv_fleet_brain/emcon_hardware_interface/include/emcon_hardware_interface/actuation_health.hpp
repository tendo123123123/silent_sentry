// Copyright 2026 Silent Sentry Project
// SPDX-License-Identifier: Apache-2.0
//
// Task 59 P4: Lightweight, zero-GT actuation-health & publisher-discovery
// state machine for EMCON. Tracks per-commanded-joint gz-transport publisher
// connection status and rear-wheel velocity response under nonzero commands.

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
    safe_hold_latched_ = false;
  }

  void latchSafeHold(const std::string & why)
  {
    safe_hold_latched_ = true;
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
      return out;
    }

    if (in.sim_paused) {
      out.state = state_;
      out.reason = "sim_paused";
      out.drive_permitted = false;
      return out;
    }

    const bool pubs_ready = in.all_drive_pubs_connected && in.all_steer_pubs_connected;
    if (!in.feedback_healthy || !pubs_ready) {
      if (disconn_since_s_ < 0.0) {
        disconn_since_s_ = in.now_wall_s;
      }
      const double elapsed = in.now_wall_s - disconn_since_s_;
      out.fault_elapsed_s = elapsed;
      if (!ever_ready_) {
        if (elapsed >= cfg_.disconnected_fault_timeout_s) {
          state_ = ActuationState::ACTUATION_FAULT;
          reason_ = !pubs_ready ? "pub_discovery_timeout" : "feedback_init_timeout";
        } else {
          state_ = ActuationState::INITIALIZING;
          reason_ = !pubs_ready ? "awaiting_pub_connections" : "awaiting_feedback_health";
        }
      } else {
        if (elapsed >= cfg_.disconnected_fault_timeout_s) {
          state_ = ActuationState::ACTUATION_FAULT;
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
      return out;
    }

    // All publishers connected and feedback healthy!
    disconn_since_s_ = -1.0;
    ever_ready_ = true;

    const bool nonzero_cmd =
      std::isfinite(in.cmd_bl_rad_s) && std::isfinite(in.cmd_br_rad_s) &&
      (std::abs(in.cmd_bl_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s ||
      std::abs(in.cmd_br_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s);

    if (!nonzero_cmd) {
      pending_since_s_ = -1.0;
      state_ = ActuationState::READY;
      reason_ = "ok";
      out.state = state_;
      out.reason = reason_;
      out.drive_permitted = true;
      return out;
    }

    // Nonzero drive command active — verify BOTH commanded rear wheels respond!
    const bool bl_needed = std::abs(in.cmd_bl_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s;
    const bool br_needed = std::abs(in.cmd_br_rad_s) >= cfg_.nonzero_cmd_thresh_rad_s;
    const bool bl_ok = !bl_needed || (std::abs(in.vel_bl_rad_s) >= cfg_.responding_vel_thresh_rad_s);
    const bool br_ok = !br_needed || (std::abs(in.vel_br_rad_s) >= cfg_.responding_vel_thresh_rad_s);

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
    if (pend >= cfg_.no_response_fault_s) {
      state_ = ActuationState::ACTUATION_FAULT;
      reason_ = (!bl_ok && !br_ok) ? "both_wheels_zero_response" :
        (!bl_ok ? "bl_wheel_zero_response" : "br_wheel_zero_response");
    } else if (pend >= cfg_.no_response_suspect_s) {
      state_ = ActuationState::ACTUATION_SUSPECT;
      reason_ = (!bl_ok && !br_ok) ? "both_wheels_no_response_yet" :
        (!bl_ok ? "bl_wheel_no_response_yet" : "br_wheel_no_response_yet");
    } else {
      state_ = ActuationState::COMMAND_PENDING;
      reason_ = "awaiting_wheel_response";
    }
    out.state = state_;
    out.reason = reason_;
    out.drive_permitted = (state_ != ActuationState::ACTUATION_FAULT);
    return out;
  }

  ActuationState state() const { return state_; }
  const std::string & reason() const { return reason_; }

private:
  ActuationHealthConfig cfg_;
  ActuationState state_ = ActuationState::INITIALIZING;
  std::string reason_ = "awaiting_init";
  bool ever_ready_ = false;
  double disconn_since_s_ = -1.0;
  double pending_since_s_ = -1.0;
  bool safe_hold_latched_ = false;
};

}  // namespace emcon_hardware_interface

#endif  // EMCON_HARDWARE_INTERFACE__ACTUATION_HEALTH_HPP_
