#ifndef UGV_ESTIMATION__FUSER_STATS_HPP_
#define UGV_ESTIMATION__FUSER_STATS_HPP_

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ugv_estimation {

/// Remove gravity specific-force projection from a body-frame IMU acceleration vector.
/// Verified against Gazebo Harmonic + Madgwick ROS convention:
///   stationary body accelerometer reads a_meas_body = R_wb^T * [0, 0, +g],
///   where R_wb maps body -> world (ENU/Z-up).
/// Returns gravity-removed body linear acceleration, or quiet NaN vector if inputs are invalid.
/// NEVER pass this output into GTSAM PreintegratedImuMeasurements (which expects raw specific force).
inline Eigen::Vector3d gravity_removed_accel(
    const Eigen::Vector3d& accel_body,
    const Eigen::Quaterniond& q_wb,
    double gravity_mps2 = 9.81,
    bool* out_valid = nullptr)
{
    const double q_norm_sq = q_wb.squaredNorm();
    if (!accel_body.allFinite() || !std::isfinite(q_norm_sq) || q_norm_sq < 0.5 ||
        !std::isfinite(gravity_mps2) || gravity_mps2 < 0.0) {
        if (out_valid) *out_valid = false;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return Eigen::Vector3d(nan, nan, nan);
    }
    const Eigen::Quaterniond qn = q_wb.normalized();
    const Eigen::Vector3d g_world(0.0, 0.0, gravity_mps2);
    const Eigen::Vector3d g_body = qn.conjugate() * g_world;
    if (out_valid) *out_valid = true;
    return accel_body - g_body;
}

inline double gravity_removed_accel_x(
    const Eigen::Vector3d& accel_body,
    const Eigen::Quaterniond& q_wb,
    double gravity_mps2 = 9.81,
    bool* out_valid = nullptr)
{
    return gravity_removed_accel(accel_body, q_wb, gravity_mps2, out_valid).x();
}

enum class AccelStreamStatus {
    MISSING,
    NON_FINITE_ONLY,
    VALID_ZERO,
    VALID_NONZERO
};

inline const char* accel_status_label(AccelStreamStatus s) {
    switch (s) {
        case AccelStreamStatus::MISSING:         return "missing";
        case AccelStreamStatus::NON_FINITE_ONLY: return "non_finite_only";
        case AccelStreamStatus::VALID_ZERO:      return "valid_zero";
        case AccelStreamStatus::VALID_NONZERO:   return "valid_nonzero";
    }
    return "unknown";
}

/// Independent rolling acceleration accumulators for IMU and wheel streams.
/// Non-finite samples are counted separately and never poison sums or valid counts.
struct AccelerationAccumulator {
    double wheel_accel_sum = 0.0;
    uint64_t wheel_accel_count = 0;
    uint64_t wheel_nonfinite_count = 0;
    double imu_accel_sum = 0.0;
    uint64_t imu_accel_count = 0;
    uint64_t imu_nonfinite_count = 0;

    bool add_wheel_accel(double ax) {
        if (!std::isfinite(ax)) {
            ++wheel_nonfinite_count;
            return false;
        }
        wheel_accel_sum += ax;
        ++wheel_accel_count;
        return true;
    }

    bool add_imu_accel(double ax) {
        if (!std::isfinite(ax)) {
            ++imu_nonfinite_count;
            return false;
        }
        imu_accel_sum += ax;
        ++imu_accel_count;
        return true;
    }

    double mean_wheel_accel() const {
        return wheel_accel_count > 0
            ? wheel_accel_sum / static_cast<double>(wheel_accel_count)
            : 0.0;
    }

    double mean_imu_accel() const {
        return imu_accel_count > 0
            ? imu_accel_sum / static_cast<double>(imu_accel_count)
            : 0.0;
    }

    AccelStreamStatus wheel_status() const {
        if (wheel_accel_count == 0) {
            return wheel_nonfinite_count > 0
                ? AccelStreamStatus::NON_FINITE_ONLY
                : AccelStreamStatus::MISSING;
        }
        return mean_wheel_accel() == 0.0
            ? AccelStreamStatus::VALID_ZERO
            : AccelStreamStatus::VALID_NONZERO;
    }

    AccelStreamStatus imu_status() const {
        if (imu_accel_count == 0) {
            return imu_nonfinite_count > 0
                ? AccelStreamStatus::NON_FINITE_ONLY
                : AccelStreamStatus::MISSING;
        }
        return mean_imu_accel() == 0.0
            ? AccelStreamStatus::VALID_ZERO
            : AccelStreamStatus::VALID_NONZERO;
    }

    void reset() {
        wheel_accel_sum = 0.0;
        wheel_accel_count = 0;
        wheel_nonfinite_count = 0;
        imu_accel_sum = 0.0;
        imu_accel_count = 0;
        imu_nonfinite_count = 0;
    }
};

enum class SensorIngestStatus {
    ACCEPTED_INIT,
    ACCEPTED_INTEGRATE,
    ACCEPTED_REANCHOR_AFTER_GAP,
    REJECTED_INVALID_PAYLOAD,
    REJECTED_NON_FINITE_TIME,
    REJECTED_DUPLICATE_TIME,
    REJECTED_REVERSED_TIME,
    REJECTED_CLOCK_RESET
};

inline const char* sensor_ingest_label(SensorIngestStatus s) {
    switch (s) {
        case SensorIngestStatus::ACCEPTED_INIT:               return "accepted_init";
        case SensorIngestStatus::ACCEPTED_INTEGRATE:          return "accepted_integrate";
        case SensorIngestStatus::ACCEPTED_REANCHOR_AFTER_GAP: return "accepted_reanchor_after_gap";
        case SensorIngestStatus::REJECTED_INVALID_PAYLOAD:    return "rejected_invalid_payload";
        case SensorIngestStatus::REJECTED_NON_FINITE_TIME:    return "rejected_non_finite_time";
        case SensorIngestStatus::REJECTED_DUPLICATE_TIME:     return "rejected_duplicate_time";
        case SensorIngestStatus::REJECTED_REVERSED_TIME:      return "rejected_reversed_time";
        case SensorIngestStatus::REJECTED_CLOCK_RESET:        return "rejected_clock_reset";
    }
    return "unknown";
}

struct SensorIngestResult {
    SensorIngestStatus status = SensorIngestStatus::REJECTED_INVALID_PAYLOAD;
    bool accepted = false;
    bool integrate = false;
    double dt_s = 0.0;
};

/// Explicit separation of message reception, last valid observation,
/// integration time anchor, blackout state, and observed-zero (ZUPT) semantics.
/// Invalid/stale/non-finite observations NEVER initialize state, refresh
/// last_valid_time_s, restore freshness during blackout, or fabricate a ZUPT.
struct SensorFreshnessState {
    double last_rx_time_s = std::numeric_limits<double>::quiet_NaN();
    double last_valid_time_s = std::numeric_limits<double>::quiet_NaN();
    double integration_anchor_s = std::numeric_limits<double>::quiet_NaN();
    double last_valid_value = std::numeric_limits<double>::quiet_NaN();
    double last_valid_var = std::numeric_limits<double>::quiet_NaN();
    bool has_valid_init = false;
    bool blackout_active = false;
    bool last_valid_is_zero = false;
    uint64_t rx_count = 0;
    uint64_t valid_count = 0;
    uint64_t invalid_count = 0;
    uint64_t dup_or_rev_count = 0;
    uint64_t dup_count = 0;
    uint64_t rev_count = 0;
    uint64_t init_count = 0;
    uint64_t integrate_count = 0;
    uint64_t reanchor_count = 0;
    uint64_t clock_reset_count = 0;
    double first_valid_time_s = std::numeric_limits<double>::quiet_NaN();
    double sum_integrated_dt_s = 0.0;

    void reset() {
        last_rx_time_s = std::numeric_limits<double>::quiet_NaN();
        last_valid_time_s = std::numeric_limits<double>::quiet_NaN();
        integration_anchor_s = std::numeric_limits<double>::quiet_NaN();
        last_valid_value = std::numeric_limits<double>::quiet_NaN();
        last_valid_var = std::numeric_limits<double>::quiet_NaN();
        has_valid_init = false;
        blackout_active = false;
        last_valid_is_zero = false;
        rx_count = 0;
        valid_count = 0;
        invalid_count = 0;
        dup_or_rev_count = 0;
        dup_count = 0;
        rev_count = 0;
        init_count = 0;
        integrate_count = 0;
        reanchor_count = 0;
        clock_reset_count = 0;
        first_valid_time_s = std::numeric_limits<double>::quiet_NaN();
        sum_integrated_dt_s = 0.0;
    }

    SensorIngestResult ingest(
        double timestamp_s,
        double value,
        bool payload_valid,
        double var,
        double max_dt_s,
        double clock_reset_drop_s = 1.0)
    {
        SensorIngestResult res;
        ++rx_count;
        if (!std::isfinite(timestamp_s)) {
            ++invalid_count;
            res.status = SensorIngestStatus::REJECTED_NON_FINITE_TIME;
            return res;
        }

        // Detect simulation clock jump backwards beyond reset threshold.
        if (std::isfinite(last_rx_time_s) && (timestamp_s < last_rx_time_s - clock_reset_drop_s)) {
            ++clock_reset_count;
            last_rx_time_s = timestamp_s;
            last_valid_time_s = std::numeric_limits<double>::quiet_NaN();
            integration_anchor_s = std::numeric_limits<double>::quiet_NaN();
            last_valid_value = std::numeric_limits<double>::quiet_NaN();
            last_valid_var = std::numeric_limits<double>::quiet_NaN();
            has_valid_init = false;
            blackout_active = true;
            last_valid_is_zero = false;
            res.status = SensorIngestStatus::REJECTED_CLOCK_RESET;
            return res;
        }

        last_rx_time_s = timestamp_s;

        // Validate payload BEFORE initializing state or modifying last_valid_time_s
        // or integration_anchor_s! Invalid/stale samples can NEVER refresh freshness.
        if (!payload_valid || !std::isfinite(value)) {
            ++invalid_count;
            blackout_active = true;
            res.status = SensorIngestStatus::REJECTED_INVALID_PAYLOAD;
            return res;
        }

        if (!has_valid_init) {
            has_valid_init = true;
            blackout_active = false;
            last_valid_time_s = timestamp_s;
            first_valid_time_s = timestamp_s;
            integration_anchor_s = timestamp_s;
            last_valid_value = value;
            last_valid_var = var;
            last_valid_is_zero = (std::abs(value) <= 1e-6);
            ++valid_count;
            ++init_count;
            res.status = SensorIngestStatus::ACCEPTED_INIT;
            res.accepted = true;
            res.integrate = false;
            return res;
        }

        const double dt = timestamp_s - integration_anchor_s;
        if (!std::isfinite(dt)) {
            ++invalid_count;
            blackout_active = true;
            res.status = SensorIngestStatus::REJECTED_NON_FINITE_TIME;
            return res;
        }
        if (dt == 0.0) {
            ++dup_or_rev_count;
            ++dup_count;
            res.status = SensorIngestStatus::REJECTED_DUPLICATE_TIME;
            return res;
        }
        if (dt < 0.0) {
            ++dup_or_rev_count;
            ++rev_count;
            res.status = SensorIngestStatus::REJECTED_REVERSED_TIME;
            return res;
        }

        const bool reanchor = (dt > max_dt_s) || blackout_active;
        last_valid_time_s = timestamp_s;
        integration_anchor_s = timestamp_s;
        last_valid_value = value;
        last_valid_var = var;
        last_valid_is_zero = (std::abs(value) <= 1e-6);
        blackout_active = false;
        ++valid_count;
        res.accepted = true;
        res.dt_s = dt;
        if (reanchor) {
            ++reanchor_count;
            res.status = SensorIngestStatus::ACCEPTED_REANCHOR_AFTER_GAP;
            res.integrate = false;
        } else {
            ++integrate_count;
            sum_integrated_dt_s += dt;
            res.status = SensorIngestStatus::ACCEPTED_INTEGRATE;
            res.integrate = true;
        }
        return res;
    }

    bool is_fresh(double now_s, double timeout_s) const {
        if (!has_valid_init || blackout_active) return false;
        if (!std::isfinite(now_s) || !std::isfinite(last_valid_time_s) || !std::isfinite(timeout_s)) return false;
        const double age = now_s - last_valid_time_s;
        return age >= 0.0 && age <= timeout_s;
    }

    bool is_observed_zupt(double now_s, double timeout_s, double zero_thresh = 1e-3) const {
        if (!is_fresh(now_s, timeout_s) || !std::isfinite(last_valid_value)) return false;
        return std::abs(last_valid_value) <= zero_thresh;
    }
};

}  // namespace ugv_estimation

#endif  // UGV_ESTIMATION__FUSER_STATS_HPP_
