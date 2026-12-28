#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace emcon_hardware_interface {

// Task 54 P1.4: Continuous per-required-joint feedback health tracker (zero GT).
// NEVER infers health from zero physical velocity (stationary robots legitimately read 0).
// NEVER counts empty, unrecognized, missing-wheel, missing-axis, or non-finite messages.
struct JointFeedbackRecord {
  bool seen_valid = false;
  double last_pos = 0.0;
  double last_vel = 0.0;
  double last_valid_wall_s = -1.0;
  double last_valid_sim_s = -1.0;
  uint64_t valid_count = 0;
  uint64_t invalid_count = 0;
};

struct FeedbackHealthConfig {
  std::vector<std::string> required_joints = {
      "base_front_left_steering_joint",
      "base_front_right_steering_joint",
      "base_front_left_wheel_joint",
      "base_front_right_wheel_joint",
      "base_back_left_wheel_joint",
      "base_back_right_wheel_joint",
  };
  double stale_timeout_s = 1.0;
  uint64_t recovery_valid_msgs = 3;  // require consecutive valid complete frames to clear fault
};

struct FeedbackHealthSnapshot {
  bool healthy = false;
  bool ever_valid = false;
  uint64_t valid_complete_msgs = 0;
  uint64_t rejected_msgs = 0;
  uint64_t missing_wheel_msgs = 0;
  uint64_t missing_axis_msgs = 0;
  uint64_t nonfinite_msgs = 0;
  uint64_t frozen_stamp_msgs = 0;
  uint64_t timestamp_reversals = 0;
  std::string fault_reason;
};

class EmconFeedbackHealth {
 public:
  EmconFeedbackHealth() = default;
  explicit EmconFeedbackHealth(const FeedbackHealthConfig & cfg) : cfg_(cfg) {}

  void reset() {
    records_.clear();
    valid_complete_msgs_ = 0;
    rejected_msgs_ = 0;
    missing_wheel_msgs_ = 0;
    missing_axis_msgs_ = 0;
    nonfinite_msgs_ = 0;
    frozen_stamp_msgs_ = 0;
    timestamp_reversals_ = 0;
    ever_valid_ = false;
    last_complete_wall_s_ = -1.0;
    last_src_sim_s_ = -1.0;
    consecutive_valid_recovery_ = 0;
    fault_active_ = true;
    fault_reason_ = "awaiting_initial_valid_feedback";
  }

  struct JointObs {
    std::string name;
    bool has_axis = false;
    double position = 0.0;
    double velocity = 0.0;
  };

  // Validate a complete inbound Model joint_state frame.
  // Returns true iff ALL required joints are present with finite axis data and valid monotonic stamp.
  bool ingestFrame(const std::vector<JointObs> & obs, double wall_s, double src_sim_s = -1.0, bool has_src_stamp = false) {
    if (obs.empty()) {
      ++rejected_msgs_;
      consecutive_valid_recovery_ = 0;
      fault_active_ = true;
      fault_reason_ = "empty_model_message";
      return false;
    }
    if (has_src_stamp && std::isfinite(src_sim_s) && last_src_sim_s_ >= 0.0) {
      if (src_sim_s < last_src_sim_s_) {
        ++timestamp_reversals_;
        ++rejected_msgs_;
        consecutive_valid_recovery_ = 0;
        fault_active_ = true;
        fault_reason_ = "timestamp_reversal";
        return false;
      }
      if (src_sim_s == last_src_sim_s_) {
        ++frozen_stamp_msgs_;
        ++rejected_msgs_;
        consecutive_valid_recovery_ = 0;
        fault_active_ = true;
        fault_reason_ = "frozen_timestamp";
        return false;
      }
    }

    std::unordered_map<std::string, const JointObs *> by_name;
    for (const auto & j : obs) {
      by_name[j.name] = &j;
    }

    for (const auto & req : cfg_.required_joints) {
      auto it = by_name.find(req);
      if (it == by_name.end()) {
        ++missing_wheel_msgs_;
        ++rejected_msgs_;
        consecutive_valid_recovery_ = 0;
        fault_active_ = true;
        fault_reason_ = "missing_required_joint:" + req;
        return false;
      }
      const auto * jo = it->second;
      if (!jo->has_axis) {
        ++missing_axis_msgs_;
        ++rejected_msgs_;
        ++records_[req].invalid_count;
        consecutive_valid_recovery_ = 0;
        fault_active_ = true;
        fault_reason_ = "missing_axis_data:" + req;
        return false;
      }
      if (!std::isfinite(jo->position) || !std::isfinite(jo->velocity)) {
        ++nonfinite_msgs_;
        ++rejected_msgs_;
        ++records_[req].invalid_count;
        consecutive_valid_recovery_ = 0;
        fault_active_ = true;
        fault_reason_ = "nonfinite_joint_value:" + req;
        return false;
      }
    }

    // All required joints valid! Commit atomically.
    for (const auto & req : cfg_.required_joints) {
      const auto * jo = by_name[req];
      auto & r = records_[req];
      r.seen_valid = true;
      r.last_pos = jo->position;
      r.last_vel = jo->velocity;
      r.last_valid_wall_s = wall_s;
      if (has_src_stamp && std::isfinite(src_sim_s)) r.last_valid_sim_s = src_sim_s;
      ++r.valid_count;
    }
    ++valid_complete_msgs_;
    ever_valid_ = true;
    last_complete_wall_s_ = wall_s;
    if (has_src_stamp && std::isfinite(src_sim_s)) last_src_sim_s_ = src_sim_s;
    ++consecutive_valid_recovery_;
    if (consecutive_valid_recovery_ >= cfg_.recovery_valid_msgs) {
      fault_active_ = false;
      fault_reason_ = "ok";
    }
    return true;
  }

  FeedbackHealthSnapshot evaluate(double now_wall_s, bool sim_paused = false) const {
    FeedbackHealthSnapshot s;
    s.ever_valid = ever_valid_;
    s.valid_complete_msgs = valid_complete_msgs_;
    s.rejected_msgs = rejected_msgs_;
    s.missing_wheel_msgs = missing_wheel_msgs_;
    s.missing_axis_msgs = missing_axis_msgs_;
    s.nonfinite_msgs = nonfinite_msgs_;
    s.frozen_stamp_msgs = frozen_stamp_msgs_;
    s.timestamp_reversals = timestamp_reversals_;
    if (!ever_valid_) {
      s.healthy = false;
      s.fault_reason = fault_reason_;
      return s;
    }
    if (!sim_paused && last_complete_wall_s_ >= 0.0 &&
        (now_wall_s - last_complete_wall_s_) > cfg_.stale_timeout_s) {
      s.healthy = false;
      s.fault_reason = "feedback_stale_interrupted";
      return s;
    }
    s.healthy = !fault_active_;
    s.fault_reason = s.healthy ? "ok" : fault_reason_;
    return s;
  }

 private:
  FeedbackHealthConfig cfg_;
  std::unordered_map<std::string, JointFeedbackRecord> records_;
  uint64_t valid_complete_msgs_ = 0;
  uint64_t rejected_msgs_ = 0;
  uint64_t missing_wheel_msgs_ = 0;
  uint64_t missing_axis_msgs_ = 0;
  uint64_t nonfinite_msgs_ = 0;
  uint64_t frozen_stamp_msgs_ = 0;
  uint64_t timestamp_reversals_ = 0;
  bool ever_valid_ = false;
  double last_complete_wall_s_ = -1.0;
  double last_src_sim_s_ = -1.0;
  uint64_t consecutive_valid_recovery_ = 0;
  bool fault_active_ = true;
  std::string fault_reason_ = "awaiting_initial_valid_feedback";
};

}  // namespace emcon_hardware_interface
