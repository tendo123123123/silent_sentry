#include <gtest/gtest.h>
#include <limits>
#include "ugv_estimation/fuser_stats.hpp"

using ugv_estimation::AccelerationAccumulator;

TEST(AccelerationAccumulator, DefaultStateIsZeroAndMissingSafe) {
    AccelerationAccumulator acc;
    EXPECT_EQ(acc.wheel_accel_count, 0u);
    EXPECT_EQ(acc.imu_accel_count, 0u);
    EXPECT_DOUBLE_EQ(acc.mean_wheel_accel(), 0.0);
    EXPECT_DOUBLE_EQ(acc.mean_imu_accel(), 0.0);
}

TEST(AccelerationAccumulator, EqualSamplingRatesComputeExactMeans) {
    AccelerationAccumulator acc;
    for (double a : {1.0, 3.0, 5.0}) {
        EXPECT_TRUE(acc.add_imu_accel(a));
    }
    for (double a : {2.0, 4.0, 6.0}) {
        EXPECT_TRUE(acc.add_wheel_accel(a));
    }
    EXPECT_EQ(acc.imu_accel_count, 3u);
    EXPECT_EQ(acc.wheel_accel_count, 3u);
    EXPECT_NEAR(acc.mean_imu_accel(), 3.0, 1e-12);
    EXPECT_NEAR(acc.mean_wheel_accel(), 4.0, 1e-12);
}

TEST(AccelerationAccumulator, UnequalSamplingRatesUseIndependentDenominators) {
    // Mirrors 400 Hz IMU vs 50 Hz wheel (8:1 ratio).
    // Shared wheel denominator previously inflated IMU mean by 8x (16.0 instead of 2.0).
    AccelerationAccumulator acc;
    for (int i = 0; i < 8; ++i) {
        EXPECT_TRUE(acc.add_imu_accel(2.0));
    }
    EXPECT_TRUE(acc.add_wheel_accel(0.5));
    EXPECT_EQ(acc.imu_accel_count, 8u);
    EXPECT_EQ(acc.wheel_accel_count, 1u);
    EXPECT_NEAR(acc.mean_imu_accel(), 2.0, 1e-12);
    EXPECT_NEAR(acc.mean_wheel_accel(), 0.5, 1e-12);
}

TEST(AccelerationAccumulator, MissingOneStreamReturnsZeroWithoutNaN) {
    AccelerationAccumulator acc;
    EXPECT_TRUE(acc.add_imu_accel(1.25));
    EXPECT_TRUE(acc.add_imu_accel(2.75));
    EXPECT_EQ(acc.wheel_accel_count, 0u);
    EXPECT_NEAR(acc.mean_imu_accel(), 2.0, 1e-12);
    EXPECT_DOUBLE_EQ(acc.mean_wheel_accel(), 0.0);

    acc.reset();
    EXPECT_TRUE(acc.add_wheel_accel(-1.5));
    EXPECT_EQ(acc.imu_accel_count, 0u);
    EXPECT_DOUBLE_EQ(acc.mean_imu_accel(), 0.0);
    EXPECT_NEAR(acc.mean_wheel_accel(), -1.5, 1e-12);
}

TEST(AccelerationAccumulator, NonFiniteSamplesAreIgnored) {
    AccelerationAccumulator acc;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    EXPECT_FALSE(acc.add_imu_accel(nan));
    EXPECT_FALSE(acc.add_imu_accel(inf));
    EXPECT_FALSE(acc.add_imu_accel(-inf));
    EXPECT_TRUE(acc.add_imu_accel(4.0));
    EXPECT_TRUE(acc.add_imu_accel(6.0));

    EXPECT_FALSE(acc.add_wheel_accel(nan));
    EXPECT_FALSE(acc.add_wheel_accel(inf));
    EXPECT_FALSE(acc.add_wheel_accel(-inf));
    EXPECT_TRUE(acc.add_wheel_accel(-2.0));

    EXPECT_EQ(acc.imu_accel_count, 2u);
    EXPECT_EQ(acc.wheel_accel_count, 1u);
    EXPECT_NEAR(acc.mean_imu_accel(), 5.0, 1e-12);
    EXPECT_NEAR(acc.mean_wheel_accel(), -2.0, 1e-12);
}

TEST(AccelerationAccumulator, ResetClearsSumsAndCounts) {
    AccelerationAccumulator acc;
    acc.add_imu_accel(3.0);
    acc.add_wheel_accel(7.0);
    acc.reset();
    EXPECT_EQ(acc.imu_accel_count, 0u);
    EXPECT_EQ(acc.wheel_accel_count, 0u);
    EXPECT_DOUBLE_EQ(acc.mean_imu_accel(), 0.0);
    EXPECT_DOUBLE_EQ(acc.mean_wheel_accel(), 0.0);
}

TEST(AccelerationAccumulator, StationaryMeasurementsProduceZeroMean) {
    AccelerationAccumulator acc;
    for (int i = 0; i < 10; ++i) {
        acc.add_imu_accel(0.0);
    }
    for (int i = 0; i < 2; ++i) {
        acc.add_wheel_accel(0.0);
    }
    EXPECT_EQ(acc.imu_accel_count, 10u);
    EXPECT_EQ(acc.wheel_accel_count, 2u);
    EXPECT_DOUBLE_EQ(acc.mean_imu_accel(), 0.0);
    EXPECT_DOUBLE_EQ(acc.mean_wheel_accel(), 0.0);
}
