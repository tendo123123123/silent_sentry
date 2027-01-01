#include <gtest/gtest.h>
#include <limits>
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

TEST(StallGate, T64_GentleTurnAfterConfirmedStallClearsInFiniteTime) {
    // P1.1 ExpA vs ExpB: identical B1 gentle-turn input must NOT latch indefinitely after a stall.
    WheelImuStallGate g_fresh, g_primed;
    auto r_fresh = stepN(g_fresh, 880, 0.469, -0.0208, -0.0048, 0.05, true);
    EXPECT_FALSE(r_fresh.active);
    EXPECT_EQ(g_fresh.active_steps(), 0u);

    stepN(g_primed, 80, 0.20, 0.04, 0.001, 0.05, true);  // prime accum=4.0s
    ASSERT_TRUE(g_primed.active());
    int sup = 0;
    double int_d = 0.0;
    ugv_estimation::StallGateResult r;
    for (int i = 0; i < 880; ++i) {
        r = g_primed.update(0.469, -0.0208, -0.0048, 0.05, true);
        if (r.active) ++sup;
        int_d += r.effective_vx * 0.05;
    }
    EXPECT_FALSE(r.active);
    EXPECT_DOUBLE_EQ(r.accum_s, 0.0);
    EXPECT_LT(sup, 60);        // clears in ~41 steps (2.05s) at 0.5x ambiguous decay
    EXPECT_GT(int_d, 19.0);    // integrates >19 m out of 20.636 m instead of 0.000 m!
}

TEST(StallGate, T64_NearStraightAfterConfirmedStallClearsInFiniteTime) {
    // P1.2: near-straight cruising after a confirmed stall must clear in finite time.
    WheelImuStallGate g;
    stepN(g, 80, 0.20, 0.04, 0.001, 0.05, true);
    ASSERT_TRUE(g.active());
    int sup = 0;
    ugv_estimation::StallGateResult r;
    for (int i = 0; i < 880; ++i) {
        r = g.update(0.469, 0.002, 0.0, 0.05, true);
        if (r.active) ++sup;
    }
    EXPECT_FALSE(r.active);
    EXPECT_DOUBLE_EQ(r.accum_s, 0.0);
    EXPECT_LT(sup, 60);
}

TEST(StallGate, T64_ReactivationAfterClearingAndDisableReenable) {
    WheelImuStallGate g;
    stepN(g, 80, 0.20, 0.04, 0.001, 0.05, true);
    ASSERT_TRUE(g.active());
    // Clear via ambiguous gentle turn
    auto rc = stepN(g, 200, 0.469, -0.0208, -0.0048, 0.05, true);
    EXPECT_FALSE(rc.active);
    // Re-trigger confirmed stall
    auto ra = stepN(g, 80, 0.20, 0.04, 0.001, 0.05, true);
    EXPECT_TRUE(ra.active);
    EXPECT_EQ(g.activations(), 2u);
    // Disable clears active state & accumulator immediately and passes vx through
    auto rd = g.update(0.40, 0.04, 0.001, 0.05, true, false);
    EXPECT_FALSE(rd.active);
    EXPECT_TRUE(rd.transitioned_cleared);
    EXPECT_DOUBLE_EQ(rd.accum_s, 0.0);
    EXPECT_DOUBLE_EQ(rd.effective_vx, 0.40);
    // Re-enable starts cleanly unprimed
    auto re = g.update(0.40, 0.04, 0.001, 0.05, true, true);
    EXPECT_FALSE(re.active);
    EXPECT_DOUBLE_EQ(re.effective_vx, 0.40);
}

TEST(StallGate, T64_IndependentInstancesAndNonFiniteInputs) {
    WheelImuStallGate ga, gb;
    stepN(ga, 80, 0.20, 0.04, 0.001, 0.05, true);
    EXPECT_TRUE(ga.active());
    EXPECT_FALSE(gb.active());
    // Invalid / non-finite / negative dt must not mutate state
    auto r_nan = ga.update(std::numeric_limits<double>::quiet_NaN(), 0.04, 0.001, 0.05, true);
    EXPECT_TRUE(r_nan.active);
    auto r_neg = ga.update(0.20, 0.04, 0.001, -0.05, true);
    EXPECT_TRUE(r_neg.active);
    // Diagnostic counters track suppressed duration and displacement accurately
    EXPECT_GT(ga.suppressed_duration_s(), 0.5);
    EXPECT_GT(ga.suppressed_displacement_m(), 0.1);
}

TEST(StallGate, T64_ReverseVelocityStaleAndPoseTwistConsistency) {
    WheelImuStallGate g;
    // Reverse cruising with matching yaw stays inactive and passes negative velocity
    auto rr = stepN(g, 100, -0.20, -0.04, -0.038, 0.05, true);
    EXPECT_FALSE(rr.active);
    EXPECT_DOUBLE_EQ(rr.effective_vx, -0.20);
    // Sustained reverse stall triggers and zeroes effective_vx (pose/twist consistent)
    auto rs = stepN(g, 80, -0.20, -0.04, 0.0, 0.05, true);
    EXPECT_TRUE(rs.active);
    EXPECT_DOUBLE_EQ(rs.effective_vx, 0.0);
    // Every single step satisfies active == (effective_vx == 0.0)
    auto r_stale = g.update(-0.20, -0.04, 0.0, 0.05, false);
    EXPECT_EQ(r_stale.active, (r_stale.effective_vx == 0.0));
}
