#ifndef UGV_ESTIMATION__FUSER_STATS_HPP_
#define UGV_ESTIMATION__FUSER_STATS_HPP_

#include <cmath>
#include <cstdint>

namespace ugv_estimation {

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
