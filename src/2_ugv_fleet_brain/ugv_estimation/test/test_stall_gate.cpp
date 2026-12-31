#include <gtest/gtest.h>
#include "ugv_estimation/stall_gate.hpp"

using ugv_estimation::WheelImuStallGate;

static ugv_estimation::StallGateResult stepN(WheelImuStallGate& g, int n, double vx, double wk, double wi, double dt, bool imu_fresh = true, bool enabled = true) {
    ugv_estimation::StallGateResult r;
    for (int i = 0; i < n; ++i) r = g.update(vx, wk, wi, dt, imu_fresh, enabled);
    return r;
}

TEST(StallGate, P41_StationaryAndStraightForwardAndReverse) {
    WheelImuStallGate g;
    EXPECT_FALSE(stepN(g, 100, 0.0, 0.0, 0.0, 0.05).active);
    EXPECT_FALSE(stepN(g, 100, 0.50, 0.002, 0.0, 0.05).active);
    EXPECT_FALSE(stepN(g, 100, -0.15, 0.002, 0.0, 0.05).active);
}

TEST(StallGate, P41_GentleAndSharpTurnsNoFalsePositive) {
    WheelImuStallGate g;
    // B1/beta cruising calibration case: vx=0.469, wk=-0.0208, wi=-0.0048 (ratio=0.23 >= 0.12)
    EXPECT_FALSE(stepN(g, 200, 0.469, -0.0208, -0.0048, 0.05).active);
    // Sharp turn: wk=0.15, wi=0.14
    EXPECT_FALSE(stepN(g, 200, 0.50, 0.15, 0.14, 0.05).active);
}

TEST(StallGate, P41_UphillDownhillCrossSlopeAndLowSpeed) {
    WheelImuStallGate g;
    EXPECT_FALSE(stepN(g, 100, 0.30, 0.02, 0.018, 0.05).active);   // uphill
    EXPECT_FALSE(stepN(g, 100, 0.40, -0.02, -0.018, 0.05).active); // downhill
    EXPECT_FALSE(stepN(g, 100, 0.35, 0.03, 0.025, 0.05).active);   // cross-slope
    EXPECT_FALSE(stepN(g, 100, 0.04, 0.05, 0.0, 0.05).active);     // low speed < 0.05
}

TEST(StallGate, P41_TemporaryWheelSpinDoesNotTrigger) {
    WheelImuStallGate g;
    auto r = stepN(g, 40, 0.20, 0.04, 0.0, 0.05);  // 2.0 s < 3.0 s
    EXPECT_FALSE(r.active);
    EXPECT_DOUBLE_EQ(r.effective_vx, 0.20);
}

TEST(StallGate, P41_GenuineSteeringStallTriggersAndSuppressesPairedControl) {
    WheelImuStallGate g_on, g_off;
    auto r_on = stepN(g_on, 80, 0.20, 0.04, 0.001, 0.05, true, true);   // 4.0 s
    auto r_off = stepN(g_off, 80, 0.20, 0.04, 0.001, 0.05, true, false);
    EXPECT_TRUE(r_on.active);
    EXPECT_DOUBLE_EQ(r_on.effective_vx, 0.0);
    EXPECT_EQ(g_on.activations(), 1u);
    EXPECT_GT(g_on.active_steps(), 1u);
    EXPECT_FALSE(r_off.active);
    EXPECT_DOUBLE_EQ(r_off.effective_vx, 0.20);
}

TEST(StallGate, P41_StraightLineWheelSpinKnownLimitation) {
    // Documented limitation: with |omega_kin| < 0.015 rad/s, yaw-rate gate CANNOT detect pure straight-line spin!
    WheelImuStallGate g;
    auto r = stepN(g, 200, 0.25, 0.005, 0.0, 0.05);
    EXPECT_FALSE(r.active);
    EXPECT_DOUBLE_EQ(r.effective_vx, 0.25);
}

TEST(StallGate, P41_StaleImuInterruptAndDuplicateDtAndResumedMotion) {
    WheelImuStallGate g;
    stepN(g, 80, 0.20, 0.04, 0.0, 0.05, true);  // trigger active (accum=4.0s)
    EXPECT_TRUE(g.active());
    // Duplicate / zero dt ignored
    auto rd = g.update(0.20, 0.04, 0.0, 0.0, true);
    EXPECT_TRUE(rd.active);
    // Stale IMU decays accumulator & eventually clears
    auto rs = stepN(g, 80, 0.20, 0.04, 0.0, 0.05, false);
    EXPECT_FALSE(rs.active);
    // Re-trigger and verify resumed genuine motion clears cleanly
    stepN(g, 80, 0.20, 0.04, 0.0, 0.05, true);
    EXPECT_TRUE(g.active());
    auto rr = stepN(g, 40, 0.30, 0.04, 0.038, 0.05, true);
    EXPECT_FALSE(rr.active);
    EXPECT_DOUBLE_EQ(rr.effective_vx, 0.30);
    // Clock reset
    g.reset();
    EXPECT_FALSE(g.active());
    EXPECT_DOUBLE_EQ(g.accum_s(), 0.0);
}
