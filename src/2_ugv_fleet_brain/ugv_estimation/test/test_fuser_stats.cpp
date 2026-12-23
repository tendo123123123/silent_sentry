#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <gtsam/geometry/Rot3.h>
#include "ugv_estimation/fuser_stats.hpp"

using ugv_estimation::AccelerationAccumulator;
using ugv_estimation::AccelStreamStatus;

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

TEST(AccelerationAccumulator, DistinguishesMissingNonFiniteValidZeroAndValidNonzero) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    AccelerationAccumulator acc;

    EXPECT_EQ(acc.imu_status(), AccelStreamStatus::MISSING);
    EXPECT_EQ(acc.wheel_status(), AccelStreamStatus::MISSING);

    EXPECT_FALSE(acc.add_imu_accel(nan));
    EXPECT_FALSE(acc.add_imu_accel(-inf));
    EXPECT_EQ(acc.imu_status(), AccelStreamStatus::NON_FINITE_ONLY);
    EXPECT_EQ(acc.imu_nonfinite_count, 2u);
    EXPECT_EQ(acc.wheel_status(), AccelStreamStatus::MISSING);

    EXPECT_TRUE(acc.add_wheel_accel(0.0));
    EXPECT_EQ(acc.wheel_status(), AccelStreamStatus::VALID_ZERO);
    EXPECT_DOUBLE_EQ(acc.mean_wheel_accel(), 0.0);

    EXPECT_TRUE(acc.add_imu_accel(2.5));
    EXPECT_FALSE(acc.add_imu_accel(inf));
    EXPECT_EQ(acc.imu_status(), AccelStreamStatus::VALID_NONZERO);
    EXPECT_EQ(acc.imu_accel_count, 1u);
    EXPECT_EQ(acc.imu_nonfinite_count, 3u);
    EXPECT_NEAR(acc.mean_imu_accel(), 2.5, 1e-12);

    acc.reset();
    EXPECT_EQ(acc.imu_status(), AccelStreamStatus::MISSING);
    EXPECT_EQ(acc.wheel_status(), AccelStreamStatus::MISSING);
    EXPECT_EQ(acc.imu_nonfinite_count, 0u);
    EXPECT_EQ(acc.wheel_nonfinite_count, 0u);
}

TEST(QuaternionReporting, WarmStartAndTfEchoConversionsAgree) {
    constexpr double kRadToDeg = 180.0 / M_PI;
    // Task 08 warm-start IMU quaternion (w, x, y, z)
    const gtsam::Rot3 q_imu = gtsam::Rot3::Quaternion(-0.459440, 0.048703, -0.420857, -0.780655);
    EXPECT_NEAR(q_imu.roll() * kRadToDeg, 43.689, 0.05);
    EXPECT_NEAR(q_imu.pitch() * kRadToDeg, 27.565, 0.05);
    EXPECT_NEAR(q_imu.yaw() * kRadToDeg, 130.276, 0.05);

    // After fuser_node zeroes initial yaw
    const gtsam::Rot3 q_zero_yaw = gtsam::Rot3::Ypr(0.0, q_imu.pitch(), q_imu.roll());
    EXPECT_NEAR(q_zero_yaw.roll() * kRadToDeg, 43.689, 0.05);
    EXPECT_NEAR(q_zero_yaw.pitch() * kRadToDeg, 27.565, 0.05);
    EXPECT_NEAR(q_zero_yaw.yaw() * kRadToDeg, 0.0, 1e-9);

    // Task 08 tf2_echo quaternion (3-decimal rounded printout: xyzw=[0.338, 0.208, -0.048, 0.916])
    const gtsam::Rot3 q_tf = gtsam::Rot3::Quaternion(0.916, 0.338, 0.208, -0.048);
    EXPECT_NEAR(q_tf.roll() * kRadToDeg, 41.231, 0.1);
    EXPECT_NEAR(q_tf.pitch() * kRadToDeg, 24.463, 0.1);
    EXPECT_NEAR(q_tf.yaw() * kRadToDeg, 3.294, 0.1);
}

TEST(GravityCompensatedSlip, StaticAttitudesConstantSpeedAccelSlipAndInvalidInputs) {
    using ugv_estimation::gravity_removed_accel;
    using ugv_estimation::gravity_removed_accel_x;
    constexpr double kG = 9.81;
    constexpr double kDeg = M_PI / 180.0;
    constexpr double kSlipThresh = 1.5;

    auto q_from_rpy = [](double roll_deg, double pitch_deg, double yaw_deg = 0.0) {
        const auto r = gtsam::Rot3::Ypr(yaw_deg * kDeg, pitch_deg * kDeg, roll_deg * kDeg);
        return r.toQuaternion();
    };
    auto stationary_specific_force = [&](const Eigen::Quaterniond& q_wb) {
        return q_wb.conjugate() * Eigen::Vector3d(0.0, 0.0, kG);
    };

    // 1. Horizontal stationary
    {
        auto q = q_from_rpy(0.0, 0.0);
        bool ok = false;
        double ax = gravity_removed_accel_x(stationary_specific_force(q), q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_NEAR(ax, 0.0, 1e-12);
    }
    // 2-3. Positive & negative pitch (+15 deg, -15 deg) — raw triggers false slip (>1.5), compensated is 0!
    for (double pdeg : {10.0, 15.0, -10.0, -15.0, 25.0, -25.0}) {
        auto q = q_from_rpy(0.0, pdeg, 37.0);
        auto a_raw = stationary_specific_force(q);
        bool ok = false;
        double ax_comp = gravity_removed_accel_x(a_raw, q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_GT(std::abs(a_raw.x()), kSlipThresh) << "raw pitch=" << pdeg;
        EXPECT_NEAR(ax_comp, 0.0, 1e-12) << "comp pitch=" << pdeg;
    }
    // 4. Positive & negative roll (+20 deg, -20 deg)
    for (double rdeg : {20.0, -20.0}) {
        auto q = q_from_rpy(rdeg, 0.0);
        bool ok = false;
        auto a_lin = gravity_removed_accel(stationary_specific_force(q), q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_NEAR(a_lin.norm(), 0.0, 1e-12);
    }
    // 5. Combined roll + pitch (18 deg roll, -16 deg pitch, 125 deg yaw)
    {
        auto q = q_from_rpy(18.0, -16.0, 125.0);
        bool ok = false;
        auto a_lin = gravity_removed_accel(stationary_specific_force(q), q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_NEAR(a_lin.norm(), 0.0, 1e-12);
    }
    // 6. Constant-speed inclined motion (body linear accel = 0, wheel accel = 0)
    {
        auto q = q_from_rpy(5.0, 14.0);
        bool ok = false;
        double ax = gravity_removed_accel_x(stationary_specific_force(q), q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_LT(std::abs(0.0 - ax), kSlipThresh);
    }
    // 7. Forward acceleration & deceleration on a 14 deg slope
    for (double a_true : {1.2, -1.2}) {
        auto q = q_from_rpy(0.0, 14.0);
        Eigen::Vector3d a_raw = stationary_specific_force(q) + Eigen::Vector3d(a_true, 0.0, 0.0);
        bool ok = false;
        double ax = gravity_removed_accel_x(a_raw, q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_NEAR(ax, a_true, 1e-12);
        EXPECT_LT(std::abs(a_true - ax), kSlipThresh);
    }
    // 8. Reverse motion (constant speed & braking on slope)
    {
        auto q = q_from_rpy(-4.0, -12.0);
        Eigen::Vector3d a_raw = stationary_specific_force(q) + Eigen::Vector3d(-0.8, 0.0, 0.0);
        bool ok = false;
        double ax = gravity_removed_accel_x(a_raw, q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_NEAR(ax, -0.8, 1e-12);
    }
    // 9. Genuine wheel slip (wheel accelerates at +2.5 m/s^2 while robot stays stationary on 12 deg slope)
    {
        auto q = q_from_rpy(0.0, 12.0);
        bool ok = false;
        double ax = gravity_removed_accel_x(stationary_specific_force(q), q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_GT(std::abs(2.5 - ax), kSlipThresh);
    }
    // 10. Invalid orientation quaternion (zero norm & NaN) -> returns NaN and ok=false
    {
        bool ok = true;
        double ax0 = gravity_removed_accel_x(Eigen::Vector3d(0, 0, kG), Eigen::Quaterniond(0, 0, 0, 0), kG, &ok);
        EXPECT_FALSE(ok);
        EXPECT_TRUE(std::isnan(ax0));

        ok = true;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        double axn = gravity_removed_accel_x(Eigen::Vector3d(0, 0, kG), Eigen::Quaterniond(nan, 0, 0, 1), kG, &ok);
        EXPECT_FALSE(ok);
        EXPECT_TRUE(std::isnan(axn));
    }
    // 11. Recorded Gazebo stationary verification (T20:on_E 2..20s: pitch=-1.96, roll=-5.54)
    {
        auto q = q_from_rpy(-5.54, -1.96);
        Eigen::Vector3d a_obs(0.3345, -0.9425, 9.7488);
        bool ok = false;
        auto a_lin = gravity_removed_accel(a_obs, q, kG, &ok);
        EXPECT_TRUE(ok);
        EXPECT_LT(a_lin.norm(), 0.05);
    }
}

// ─── Task 32 P1: Production C++ SensorFreshnessState Regression Suite ────────
using ugv_estimation::SensorFreshnessState;
using ugv_estimation::SensorIngestStatus;

TEST(SensorFreshness, Task32ExactStaleResurrectionFixture) {
    SensorFreshnessState ws;
    auto r0 = ws.ingest(2.00, 0.5, true, 0.01, 1.0);
    EXPECT_TRUE(r0.accepted);
    EXPECT_EQ(r0.status, SensorIngestStatus::ACCEPTED_INIT);
    EXPECT_TRUE(ws.is_fresh(2.00, 0.5));
    EXPECT_DOUBLE_EQ(ws.last_valid_value, 0.5);

    auto r1 = ws.ingest(2.60, 0.0, false, 1e6, 1.0);
    EXPECT_FALSE(r1.accepted);
    EXPECT_EQ(r1.status, SensorIngestStatus::REJECTED_INVALID_PAYLOAD);
    EXPECT_FALSE(ws.is_fresh(2.60, 0.5));
    EXPECT_DOUBLE_EQ(ws.last_valid_time_s, 2.00);

    // Previously dt = 3.02 - 2.00 = 1.02 > 1.0 refreshed last_wheel_time_ BEFORE checking vel_var!
    auto r2 = ws.ingest(3.02, 0.0, false, 1e6, 1.0);
    EXPECT_FALSE(r2.accepted);
    EXPECT_FALSE(ws.is_fresh(3.02, 0.5));
    EXPECT_DOUBLE_EQ(ws.last_valid_time_s, 2.00);
    EXPECT_DOUBLE_EQ(ws.integration_anchor_s, 2.00);

    auto r3 = ws.ingest(3.06, 0.0, false, 1e6, 1.0);
    EXPECT_FALSE(r3.accepted);
    EXPECT_FALSE(ws.is_fresh(3.06, 0.5));
    EXPECT_DOUBLE_EQ(ws.last_valid_time_s, 2.00);
    EXPECT_EQ(ws.invalid_count, 3u);
    EXPECT_FALSE(ws.is_observed_zupt(3.06, 0.5));
}

TEST(SensorFreshness, InvalidFirstWheelObservationCannotInitialize) {
    SensorFreshnessState ws;
    auto r = ws.ingest(1.00, 0.5, false, 1e6, 1.0);
    EXPECT_FALSE(r.accepted);
    EXPECT_FALSE(ws.has_valid_init);
    EXPECT_FALSE(ws.is_fresh(1.00, 0.5));
    EXPECT_TRUE(std::isnan(ws.last_valid_time_s));
    EXPECT_TRUE(std::isnan(ws.last_valid_value));

    auto r_nan = ws.ingest(1.02, std::numeric_limits<double>::quiet_NaN(), true, 0.01, 1.0);
    EXPECT_FALSE(r_nan.accepted);
    EXPECT_FALSE(ws.has_valid_init);

    auto r_ok = ws.ingest(1.04, 0.25, true, 0.01, 1.0);
    EXPECT_TRUE(r_ok.accepted);
    EXPECT_EQ(r_ok.status, SensorIngestStatus::ACCEPTED_INIT);
    EXPECT_TRUE(ws.has_valid_init);
    EXPECT_TRUE(ws.is_fresh(1.04, 0.5));
}

TEST(SensorFreshness, ContinuousInvalidExceedingOneSecondNeverRestoresFreshness) {
    SensorFreshnessState ws;
    ws.ingest(10.0, 0.4, true, 0.01, 1.0);
    for (int i = 1; i <= 40; ++i) {
        const double t = 10.0 + 0.05 * i;
        auto r = ws.ingest(t, 0.0, false, 1e6, 1.0);
        EXPECT_FALSE(r.accepted);
        EXPECT_FALSE(ws.is_fresh(t, 0.5));
        EXPECT_DOUBLE_EQ(ws.last_valid_time_s, 10.0);
    }
    EXPECT_EQ(ws.invalid_count, 40u);
    EXPECT_EQ(ws.valid_count, 1u);
}

TEST(SensorFreshness, TwoSecondWheelImuAndCombinedBlackouts) {
    SensorFreshnessState ws, ims;
    ws.ingest(5.0, 0.5, true, 0.01, 1.0);
    ims.ingest(5.0, 0.1, true, 0.01, 0.5);
    EXPECT_TRUE(ws.is_fresh(5.4, 0.5));
    EXPECT_TRUE(ims.is_fresh(5.4, 0.5));
    // 2.0 s silence (both stale)
    EXPECT_FALSE(ws.is_fresh(7.0, 0.5));
    EXPECT_FALSE(ims.is_fresh(7.0, 0.5));
    // Wheel-only blackout vs IMU-only blackout
    ws.ingest(7.0, 0.3, true, 0.01, 1.0);
    EXPECT_TRUE(ws.is_fresh(7.1, 0.5));
    EXPECT_FALSE(ims.is_fresh(7.1, 0.5));
    // Recover IMU
    auto ir = ims.ingest(7.1, 0.02, true, 0.01, 0.5);
    EXPECT_TRUE(ir.accepted);
    EXPECT_FALSE(ir.integrate);
    EXPECT_EQ(ir.status, SensorIngestStatus::ACCEPTED_REANCHOR_AFTER_GAP);
    EXPECT_TRUE(ims.is_fresh(7.1, 0.5));
}

TEST(SensorFreshness, DuplicateReversedAndNonFiniteCov) {
    SensorFreshnessState ws;
    EXPECT_TRUE(ws.ingest(10.0, 0.3, true, 0.01, 1.0).accepted);
    auto r_dup = ws.ingest(10.0, 0.4, true, 0.01, 1.0);
    EXPECT_FALSE(r_dup.accepted);
    EXPECT_EQ(r_dup.status, SensorIngestStatus::REJECTED_DUPLICATE_TIME);
    auto r_rev = ws.ingest(9.9, 0.4, true, 0.01, 1.0);
    EXPECT_FALSE(r_rev.accepted);
    EXPECT_EQ(r_rev.status, SensorIngestStatus::REJECTED_REVERSED_TIME);
    // Non-finite covariance sentinel (payload_valid=false)
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(ws.ingest(10.1, 0.3, std::isfinite(nan), nan, 1.0).accepted);
    EXPECT_FALSE(ws.ingest(10.2, 0.3, std::isfinite(inf), inf, 1.0).accepted);
    EXPECT_EQ(ws.dup_or_rev_count, 2u);
    EXPECT_EQ(ws.invalid_count, 2u);
    EXPECT_FALSE(ws.is_fresh(10.2, 0.5));
}

TEST(SensorFreshness, ClockResetClearsStateAndRequiresValidReinit) {
    SensorFreshnessState ws;
    ws.ingest(100.0, 0.5, true, 0.01, 1.0);
    EXPECT_TRUE(ws.is_fresh(100.1, 0.5));
    auto rr = ws.ingest(1.0, 0.5, true, 0.01, 1.0);
    EXPECT_FALSE(rr.accepted);
    EXPECT_EQ(rr.status, SensorIngestStatus::REJECTED_CLOCK_RESET);
    EXPECT_EQ(ws.clock_reset_count, 1u);
    EXPECT_FALSE(ws.has_valid_init);
    EXPECT_FALSE(ws.is_fresh(1.0, 0.5));
    auto ri = ws.ingest(1.02, 0.0, true, 0.01, 1.0);
    EXPECT_TRUE(ri.accepted);
    EXPECT_EQ(ri.status, SensorIngestStatus::ACCEPTED_INIT);
    EXPECT_TRUE(ws.is_observed_zupt(1.05, 0.5));
}

TEST(SensorFreshness, RecoveryAfterBlackoutReanchorsWithoutJumpAndDistinguishesZupt) {
    SensorFreshnessState ws;
    ws.ingest(2.00, 0.5, true, 0.01, 1.0);
    ws.ingest(3.02, 0.0, false, 1e6, 1.0);
    EXPECT_FALSE(ws.is_fresh(3.02, 0.5));
    EXPECT_FALSE(ws.is_observed_zupt(3.02, 0.5));

    // Valid recovery after blackout: MUST re-anchor without integrating 2.0->4.0!
    auto rec = ws.ingest(4.00, 0.0, true, 0.01, 1.0);
    EXPECT_TRUE(rec.accepted);
    EXPECT_FALSE(rec.integrate);
    EXPECT_EQ(rec.status, SensorIngestStatus::ACCEPTED_REANCHOR_AFTER_GAP);
    EXPECT_TRUE(ws.is_fresh(4.00, 0.5));
    EXPECT_TRUE(ws.is_observed_zupt(4.05, 0.5));

    // Next normal sample integrates cleanly with dt=0.02s
    auto nxt = ws.ingest(4.02, 0.0, true, 0.01, 1.0);
    EXPECT_TRUE(nxt.accepted);
    EXPECT_TRUE(nxt.integrate);
    EXPECT_NEAR(nxt.dt_s, 0.02, 1e-12);
    EXPECT_EQ(nxt.status, SensorIngestStatus::ACCEPTED_INTEGRATE);
}

// ─── Task 39 P3: Exact Duplicate-Timestamp Integration Fixture ────────────────
TEST(SensorFreshness, Task39DuplicateTimestampIntegration1x2x3x) {
    // 101 distinct samples at 10 ms spacing over 1.00 s, delivered 1x / 2x / 3x each.
    for (int mult : {1, 2, 3}) {
        SensorFreshnessState ims;
        double sum_dt = 0.0;
        int n_init = 0;
        int n_integrate = 0;
        int n_dup = 0;
        int n_rev = 0;
        int n_invalid = 0;
        int n_reanchor = 0;

        for (int i = 0; i <= 100; ++i) {
            const double t = 10.0 + 0.01 * i;
            for (int k = 0; k < mult; ++k) {
                const double val = 0.1 * i + 0.001 * k;  // even with differing payload
                auto r = ims.ingest(t, val, true, 0.01, 0.5);
                if (r.status == SensorIngestStatus::ACCEPTED_INIT) ++n_init;
                else if (r.status == SensorIngestStatus::ACCEPTED_INTEGRATE) {
                    ++n_integrate;
                    sum_dt += r.dt_s;
                } else if (r.status == SensorIngestStatus::ACCEPTED_REANCHOR_AFTER_GAP) {
                    ++n_reanchor;
                } else if (r.status == SensorIngestStatus::REJECTED_DUPLICATE_TIME) {
                    ++n_dup;
                } else if (r.status == SensorIngestStatus::REJECTED_REVERSED_TIME) {
                    ++n_rev;
                } else {
                    ++n_invalid;
                }
            }
        }
        EXPECT_EQ(n_init, 1);
        EXPECT_EQ(n_integrate, 100);
        EXPECT_EQ(n_dup, 101 * (mult - 1));
        EXPECT_EQ(n_rev, 0);
        EXPECT_EQ(n_invalid, 0);
        EXPECT_EQ(n_reanchor, 0);
        EXPECT_NEAR(sum_dt, 1.00, 1e-12);
        EXPECT_EQ(ims.rx_count, static_cast<uint64_t>(101 * mult));
        EXPECT_EQ(ims.valid_count, 101u);
        EXPECT_EQ(ims.dup_or_rev_count, static_cast<uint64_t>(101 * (mult - 1)));
    }
}

TEST(SensorFreshness, Task39EqualTimestampDifferentPayloadFirstWins) {
    SensorFreshnessState ims;
    auto r0 = ims.ingest(5.00, 0.25, true, 0.01, 0.5);
    EXPECT_TRUE(r0.accepted);
    EXPECT_DOUBLE_EQ(ims.last_valid_value, 0.25);

    // Same timestamp, radically different payload: MUST be rejected, first value retained.
    auto r_dup = ims.ingest(5.00, 999.0, true, 0.01, 0.5);
    EXPECT_FALSE(r_dup.accepted);
    EXPECT_EQ(r_dup.status, SensorIngestStatus::REJECTED_DUPLICATE_TIME);
    EXPECT_DOUBLE_EQ(ims.last_valid_value, 0.25);

    // Order reversed: if corrupt payload arrives FIRST at same stamp, corrupt value wins!
    SensorFreshnessState ims2;
    auto c0 = ims2.ingest(5.00, 999.0, true, 0.01, 0.5);
    EXPECT_TRUE(c0.accepted);
    EXPECT_DOUBLE_EQ(ims2.last_valid_value, 999.0);
    auto c1 = ims2.ingest(5.00, 0.25, true, 0.01, 0.5);
    EXPECT_FALSE(c1.accepted);
    EXPECT_EQ(c1.status, SensorIngestStatus::REJECTED_DUPLICATE_TIME);
    EXPECT_DOUBLE_EQ(ims2.last_valid_value, 999.0);
}
