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

}  // namespace ugv_estimation

#endif  // UGV_ESTIMATION__FUSER_STATS_HPP_
