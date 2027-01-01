#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ugv_estimation {

// Pure physics-based wheel-vs-IMU yaw-rate stall gate (ZERO ground truth).
// Shared between FuserNode::wheel_callback and unit tests so thresholds can never drift.
struct StallGateConfig {
    double min_wheel_speed_mps = 0.05;
    double min_kin_yaw_rad_s = 0.015;
    double trigger_ratio = 0.12;        // |omega_imu| < 0.12 * |omega_kin|
    double clear_ratio = 0.25;          // |omega_imu| >= 0.25 * |omega_kin|
    double clear_speed_mps = 0.03;      // |vx| < 0.03 starts clearing
    double trigger_accum_s = 3.0;       // sustained disagreement before suppression
    double max_accum_s = 10.0;
    double decay_rate = 2.0;            // faster recovery once real motion resumes
    double ambiguous_decay_rate = 0.5;  // finite decay when evidence is ambiguous/non-stall (no indefinite latch!)
    double stale_imu_decay_rate = 1.0;
    double stale_imu_clear_accum_s = 0.5;
};

struct StallGateResult {
    double effective_vx = 0.0;
    bool active = false;
    bool transitioned_active = false;
    bool transitioned_cleared = false;
    double accum_s = 0.0;
};

class WheelImuStallGate {
public:
    WheelImuStallGate() = default;
    explicit WheelImuStallGate(const StallGateConfig& cfg) : cfg_(cfg) {}

    void reset() {
        accum_s_ = 0.0;
        active_ = false;
        active_steps_ = 0;
        activations_ = 0;
        suppressed_duration_s_ = 0.0;
        suppressed_displacement_m_ = 0.0;
    }

    StallGateResult update(double vx, double omega_kin, double omega_imu, double dt, bool imu_fresh, bool enabled = true) {
        StallGateResult res;
        res.effective_vx = vx;
        if (!enabled) {
            const bool was_active = active_;
            accum_s_ = 0.0;
            active_ = false;
            res.active = false;
            res.accum_s = 0.0;
            res.transitioned_cleared = was_active;
            return res;
        }
        if (!std::isfinite(vx) || !std::isfinite(omega_kin) || !std::isfinite(dt) || dt <= 0.0) {
            res.active = active_;
            res.accum_s = accum_s_;
            return res;
        }
        const bool was_active = active_;
        if (imu_fresh && std::isfinite(omega_imu)) {
            const double abs_wk = std::abs(omega_kin);
            const double abs_wi = std::abs(omega_imu);
            if (std::abs(vx) >= cfg_.min_wheel_speed_mps && abs_wk >= cfg_.min_kin_yaw_rad_s && abs_wi < cfg_.trigger_ratio * abs_wk) {
                accum_s_ = std::min(cfg_.max_accum_s, accum_s_ + dt);
            } else if (std::abs(vx) < cfg_.clear_speed_mps || abs_wi >= cfg_.clear_ratio * abs_wk) {
                accum_s_ = std::max(0.0, accum_s_ - cfg_.decay_rate * dt);
            } else {
                // Ambiguous or near-straight non-stall band: decay at bounded rate to prevent indefinite latching.
                accum_s_ = std::max(0.0, accum_s_ - cfg_.ambiguous_decay_rate * dt);
            }
            active_ = (accum_s_ >= cfg_.trigger_accum_s);
        } else {
            accum_s_ = std::max(0.0, accum_s_ - cfg_.stale_imu_decay_rate * dt);
            if (accum_s_ < cfg_.stale_imu_clear_accum_s) {
                active_ = false;
            }
        }
        if (active_) {
            res.effective_vx = 0.0;
            ++active_steps_;
            suppressed_duration_s_ += dt;
            suppressed_displacement_m_ += std::abs(vx) * dt;
            if (!was_active) {
                ++activations_;
                res.transitioned_active = true;
            }
        } else if (was_active) {
            res.transitioned_cleared = true;
        }
        res.active = active_;
        res.accum_s = accum_s_;
        return res;
    }

    bool active() const { return active_; }
    double accum_s() const { return accum_s_; }
    uint64_t activations() const { return activations_; }
    uint64_t active_steps() const { return active_steps_; }
    double suppressed_duration_s() const { return suppressed_duration_s_; }
    double suppressed_displacement_m() const { return suppressed_displacement_m_; }

private:
    StallGateConfig cfg_;
    double accum_s_ = 0.0;
    bool active_ = false;
    uint64_t active_steps_ = 0;
    uint64_t activations_ = 0;
    double suppressed_duration_s_ = 0.0;
    double suppressed_displacement_m_ = 0.0;
};

}  // namespace ugv_estimation
