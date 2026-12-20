#ifndef UGV_ESTIMATION__FUSER_STATS_HPP_
#define UGV_ESTIMATION__FUSER_STATS_HPP_

#include <cmath>
#include <cstdint>

namespace ugv_estimation {

/// Independent rolling acceleration accumulators for IMU and wheel streams.
/// Non-finite samples are ignored without poisoning sums or sample counts.
struct AccelerationAccumulator {
    double wheel_accel_sum = 0.0;
    uint64_t wheel_accel_count = 0;
    double imu_accel_sum = 0.0;
    uint64_t imu_accel_count = 0;

    bool add_wheel_accel(double ax) {
        if (!std::isfinite(ax)) {
            return false;
        }
        wheel_accel_sum += ax;
        ++wheel_accel_count;
        return true;
    }

    bool add_imu_accel(double ax) {
        if (!std::isfinite(ax)) {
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

    void reset() {
        wheel_accel_sum = 0.0;
        wheel_accel_count = 0;
        imu_accel_sum = 0.0;
        imu_accel_count = 0;
    }
};

}  // namespace ugv_estimation

#endif  // UGV_ESTIMATION__FUSER_STATS_HPP_
