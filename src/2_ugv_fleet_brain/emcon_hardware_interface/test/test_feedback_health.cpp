#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include "emcon_hardware_interface/feedback_health.hpp"

using emcon_hardware_interface::EmconFeedbackHealth;

static std::vector<EmconFeedbackHealth::JointObs> makeValidFrame(double vel = 0.0) {
  return {
      {"base_front_left_steering_joint", true, 0.0, 0.0},
      {"base_front_right_steering_joint", true, 0.0, 0.0},
      {"base_front_left_wheel_joint", true, 0.0, vel},
      {"base_front_right_wheel_joint", true, 0.0, vel},
      {"base_back_left_wheel_joint", true, 0.0, vel},
      {"base_back_right_wheel_joint", true, 0.0, vel},
  };
}

TEST(FeedbackHealth, J1_CleanStartupBecomesHealthyAfterRecoveryDwell) {
  EmconFeedbackHealth h;
  EXPECT_FALSE(h.evaluate(0.0).healthy);
  EXPECT_TRUE(h.ingestFrame(makeValidFrame(0.5), 1.0, 10.0, true));
  EXPECT_FALSE(h.evaluate(1.0).healthy);
  EXPECT_TRUE(h.ingestFrame(makeValidFrame(0.5), 1.1, 10.1, true));
  EXPECT_TRUE(h.ingestFrame(makeValidFrame(0.5), 1.2, 10.2, true));
  EXPECT_TRUE(h.evaluate(1.2).healthy);
  EXPECT_EQ(h.evaluate(1.2).valid_complete_msgs, 3u);
}

TEST(FeedbackHealth, J2_DelayedAndJ3_ZeroFeedbackHoldMotion) {
  EmconFeedbackHealth h;
  EXPECT_FALSE(h.evaluate(10.0).healthy);
  EXPECT_FALSE(h.evaluate(10.0).ever_valid);
  // Empty message must NOT count as valid
  EXPECT_FALSE(h.ingestFrame({}, 11.0, 11.0, true));
  EXPECT_EQ(h.evaluate(11.0).valid_complete_msgs, 0u);
}

TEST(FeedbackHealth, J4_ValidFollowedByInterruptionTripsStale) {
  EmconFeedbackHealth h;
  h.ingestFrame(makeValidFrame(1.0), 1.0, 1.0, true);
  h.ingestFrame(makeValidFrame(1.0), 1.1, 1.1, true);
  h.ingestFrame(makeValidFrame(1.0), 1.2, 1.2, true);
  EXPECT_TRUE(h.evaluate(1.5).healthy);
  EXPECT_FALSE(h.evaluate(3.0).healthy);
  EXPECT_EQ(h.evaluate(3.0).fault_reason, "feedback_stale_interrupted");
  // Pause must NOT falsely trip staleness
  EXPECT_TRUE(h.evaluate(3.0, true).healthy);
}

TEST(FeedbackHealth, J5_MissingWheelAndMissingAxisRejected) {
  EmconFeedbackHealth h;
  auto missing = makeValidFrame(0.0);
  missing.pop_back();
  EXPECT_FALSE(h.ingestFrame(missing, 1.0, 1.0, true));
  EXPECT_EQ(h.evaluate(1.0).missing_wheel_msgs, 1u);

  auto no_axis = makeValidFrame(0.0);
  no_axis[2].has_axis = false;
  EXPECT_FALSE(h.ingestFrame(no_axis, 1.1, 1.1, true));
  EXPECT_EQ(h.evaluate(1.1).missing_axis_msgs, 1u);
}

TEST(FeedbackHealth, J6_FrozenStampAndTimestampReversalRejected) {
  EmconFeedbackHealth h;
  EXPECT_TRUE(h.ingestFrame(makeValidFrame(0.0), 1.0, 10.0, true));
  EXPECT_FALSE(h.ingestFrame(makeValidFrame(0.0), 1.1, 10.0, true));
  EXPECT_EQ(h.evaluate(1.1).frozen_stamp_msgs, 1u);
  EXPECT_FALSE(h.ingestFrame(makeValidFrame(0.0), 1.2, 9.5, true));
  EXPECT_EQ(h.evaluate(1.2).timestamp_reversals, 1u);
}

TEST(FeedbackHealth, J7_NonFinitePayloadRejected) {
  EmconFeedbackHealth h;
  auto nf = makeValidFrame(0.0);
  nf[4].velocity = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(h.ingestFrame(nf, 1.0, 1.0, true));
  EXPECT_EQ(h.evaluate(1.0).nonfinite_msgs, 1u);
}

TEST(FeedbackHealth, J8_ReconnectAndJ9_StationaryZeroVelocityHealthy) {
  EmconFeedbackHealth h;
  h.ingestFrame(makeValidFrame(0.0), 1.0, 1.0, true);
  h.ingestFrame(makeValidFrame(0.0), 1.1, 1.1, true);
  h.ingestFrame(makeValidFrame(0.0), 1.2, 1.2, true);
  // Stationary zero wheel velocity with fresh monotonic timestamps MUST be healthy!
  EXPECT_TRUE(h.evaluate(1.2).healthy);
  // Interrupt via missing wheel then require 3 consecutive valid frames to recover
  auto bad = makeValidFrame(0.0);
  bad.pop_back();
  EXPECT_FALSE(h.ingestFrame(bad, 1.3, 1.3, true));
  EXPECT_FALSE(h.evaluate(1.3).healthy);
  h.ingestFrame(makeValidFrame(0.0), 1.4, 1.4, true);
  h.ingestFrame(makeValidFrame(0.0), 1.5, 1.5, true);
  EXPECT_FALSE(h.evaluate(1.5).healthy);
  h.ingestFrame(makeValidFrame(0.0), 1.6, 1.6, true);
  EXPECT_TRUE(h.evaluate(1.6).healthy);
}
