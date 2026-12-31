#include <gtest/gtest.h>
#include <cmath>
#include "bot_navigation/geofence_supervisor.hpp"

using bot_navigation::GeofenceSupervisor;
using bot_navigation::ObstaclePoint;

static std::vector<ObstaclePoint> squarePoly(double s = 10.0) {
  return {{-s, -s}, {s, -s}, {s, s}, {-s, s}};
}

static GeofenceSupervisor::Inputs baseIn(double x, double y, double yaw = 0.0) {
  GeofenceSupervisor::Inputs in;
  in.now_s = 10.0;
  in.tf_available = true;
  in.tf_age_s = 0.02;
  in.pose_finite = true;
  in.est_x = x;
  in.est_y = y;
  in.est_yaw = yaw;
  in.speed_mps = 0.5;
  in.yaw_sigma_rad = 0.05;
  in.pos_sigma_m = 0.0;
  in.trn_age_s = 5.0;
  in.last_trn_jump_m = 0.0;
  in.obs_fresh = true;
  in.poly_version = 0;
  in.poly = squarePoly(10.0);
  return in;
}

TEST(GeofenceSupervisor, P24_StraightApproachTransitionsSmoothly) {
  GeofenceSupervisor sup;
  auto d_norm = sup.update(baseIn(0.0, 0.0));
  EXPECT_EQ(d_norm.state, GeofenceSupervisor::State::NORMAL);
  EXPECT_TRUE(d_norm.motion_allowed);

  auto d_app = sup.update(baseIn(5.0, 0.0));
  EXPECT_EQ(d_app.state, GeofenceSupervisor::State::BOUNDARY_APPROACH);
  EXPECT_LE(d_app.max_allowed_speed_mps, 0.35 + 1e-6);

  auto d_lim = sup.update(baseIn(6.5, 0.0));
  EXPECT_EQ(d_lim.state, GeofenceSupervisor::State::BOUNDARY_LIMITED);
  EXPECT_LE(d_lim.max_allowed_speed_mps, 0.20 + 1e-6);

  auto d_hold = sup.update(baseIn(8.0, 0.0));
  EXPECT_EQ(d_hold.state, GeofenceSupervisor::State::BOUNDARY_HOLD);
  EXPECT_TRUE(d_hold.inward_only);
}

TEST(GeofenceSupervisor, P24_ObliqueAndCurvedApproachBlockedWhenWorsening) {
  GeofenceSupervisor sup;
  auto in = baseIn(7.5, 7.5, M_PI / 4.0);
  auto d = sup.update(in);
  EXPECT_EQ(d.state, GeofenceSupervisor::State::BOUNDARY_HOLD);
  EXPECT_FALSE(sup.poseAllowedInMap(7.8, 7.8, M_PI / 4.0, in.poly, d.margin, d.conservative_clearance_m));
  EXPECT_TRUE(sup.poseAllowedInMap(7.0, 7.0, M_PI / 4.0, in.poly, d.margin, d.conservative_clearance_m));
}

TEST(GeofenceSupervisor, P24_ReverseApproachAndConvexCorner) {
  GeofenceSupervisor sup;
  auto in = baseIn(-8.0, -8.0, 0.0);  // rear bumper at -8.685
  auto d = sup.update(in);
  EXPECT_EQ(d.state, GeofenceSupervisor::State::BOUNDARY_HOLD);
  EXPECT_FALSE(sup.poseAllowedInMap(-8.3, -8.0, 0.0, in.poly, d.margin, d.conservative_clearance_m));
  EXPECT_TRUE(sup.poseAllowedInMap(-7.5, -8.0, 0.0, in.poly, d.margin, d.conservative_clearance_m));
}

TEST(GeofenceSupervisor, P24_ConcavePolygonEdgeRejected) {
  // L-shaped notch entering [0,5]x[0,5]
  std::vector<ObstaclePoint> lpoly = {{-10, -10}, {10, -10}, {10, 0}, {0, 0}, {0, 10}, {-10, 10}};
  GeofenceSupervisor sup;
  double sd = sup.footprintSignedDistance(-0.2, 0.2, 0.0, lpoly, 0.0);
  EXPECT_LT(sd, 0.0);  // front bumper +0.700 crosses concave corner (0,0)!
}

TEST(GeofenceSupervisor, P24_CameraBumperBoundaryCounterexample) {
  GeofenceSupervisor sup;
  // Center at x=9.305 is inside [-10,10], but rgb_camera extends to x=10.005!
  double sd_cam = sup.footprintSignedDistance(9.305, 0.0, 0.0, squarePoly(10.0), 0.0);
  EXPECT_LT(sd_cam, 0.0);
  // Bare chassis (+0.685) would falsely read inside (+0.010 m).
  EXPECT_GT(10.0 - (9.305 + 0.685), 0.0);
}

TEST(GeofenceSupervisor, P24_MissingTfAndStaleLocalization) {
  GeofenceSupervisor sup;
  auto in = baseIn(0.0, 0.0);
  in.tf_available = false;
  auto d_miss = sup.update(in);
  EXPECT_EQ(d_miss.state, GeofenceSupervisor::State::LOCALIZATION_UNCERTAIN);
  EXPECT_FALSE(d_miss.motion_allowed);

  auto in2 = baseIn(0.0, 0.0);
  in2.tf_age_s = 1.5;
  auto d_stale = sup.update(in2);
  EXPECT_EQ(d_stale.state, GeofenceSupervisor::State::LOCALIZATION_UNCERTAIN);
  EXPECT_FALSE(d_stale.motion_allowed);
}

TEST(GeofenceSupervisor, P24_ArtificialOffsetAndSuddenTrnJumpExpandMargin) {
  GeofenceSupervisor sup;
  auto in_calm = baseIn(5.0, 0.0);
  auto in_jump = baseIn(5.0, 0.0);
  in_jump.last_trn_jump_m = 4.0;  // +2.0 m pad!
  auto dc = sup.update(in_calm);
  auto dj = sup.update(in_jump);
  EXPECT_GT(dj.margin.total_m, dc.margin.total_m + 1.5);
  EXPECT_LT(dj.conservative_clearance_m, dc.conservative_clearance_m);
}

TEST(GeofenceSupervisor, P24_PolygonShrinkTriggersImmediateHold) {
  GeofenceSupervisor sup;
  auto in = baseIn(6.0, 0.0);
  in.poly = squarePoly(20.0);
  EXPECT_EQ(sup.update(in).state, GeofenceSupervisor::State::NORMAL);

  in.poly = squarePoly(5.0);
  in.poly_version = 1;
  in.now_s = 11.0;
  auto d = sup.update(in);
  EXPECT_EQ(d.state, GeofenceSupervisor::State::INWARD_RECOVERY);
  EXPECT_TRUE(d.inward_only);
}

TEST(GeofenceSupervisor, P24_RepeatedMicroUpdatesObeyHysteresis) {
  GeofenceSupervisor sup;
  auto in = baseIn(8.0, 0.0);
  EXPECT_EQ(sup.update(in).state, GeofenceSupervisor::State::BOUNDARY_HOLD);
  // Stepping barely across threshold before min_hold_dwell_s MUST stay in hold!
  in.now_s = 10.5;
  in.est_x = 7.2;
  EXPECT_EQ(sup.update(in).state, GeofenceSupervisor::State::BOUNDARY_HOLD);
  // Stepping well clear AND past dwell releases hold cleanly.
  in.now_s = 13.0;
  in.est_x = 0.0;
  EXPECT_EQ(sup.update(in).state, GeofenceSupervisor::State::NORMAL);
}

TEST(GeofenceSupervisor, P24_EstimatedInsidePhysicalOutsideBlockedByStaleTrn) {
  // Mirrors B1/beta (trn_age=100s, est_sd=+8.96m, phys=-5.50m) -> hold via stale TRN near boundary!
  GeofenceSupervisor sup;
  auto in = baseIn(63.31, -31.07);
  in.poly = {{60, -55}, {140, -55}, {140, 20}, {60, 20}};
  in.trn_age_s = 120.0;
  auto d = sup.update(in);
  EXPECT_EQ(d.state, GeofenceSupervisor::State::LOCALIZATION_UNCERTAIN);
  EXPECT_FALSE(d.motion_allowed);
}

TEST(GeofenceSupervisor, P24_ZeroWheelFeedbackFaultHolds) {
  // Mirrors C3/gamma silent inbound joint_state drop!
  GeofenceSupervisor sup;
  auto in = baseIn(0.0, 0.0);
  in.zero_wheel_feedback_fault = true;
  auto d = sup.update(in);
  EXPECT_EQ(d.state, GeofenceSupervisor::State::LOCALIZATION_UNCERTAIN);
  EXPECT_FALSE(d.motion_allowed);
}

TEST(GeofenceSupervisor, P24_InwardRecoveryChecksClearanceAndFreshObs) {
  GeofenceSupervisor sup;
  auto in = baseIn(9.8, 0.0, 0.0);
  EXPECT_TRUE(sup.canAttemptInwardRecovery(in, 9.0, 0.0, 0.0));
  EXPECT_FALSE(sup.canAttemptInwardRecovery(in, 10.2, 0.0, 0.0));
  in.obs_fresh = false;
  EXPECT_FALSE(sup.canAttemptInwardRecovery(in, 9.0, 0.0, 0.0));
}

TEST(GeofenceSupervisor, P12_InwardOnlyRejectsOutwardEvenWithPositiveMargin) {
  GeofenceSupervisor sup;
  auto in = baseIn(5.0, 0.0, 0.0);
  auto d = sup.update(in);
  ASSERT_GT(d.conservative_clearance_m, 0.0);
  // With inward_only=true, moving outward (5.0 -> 5.5) MUST be rejected even though sd > 0!
  EXPECT_FALSE(sup.poseAllowedInMap(5.5, 0.0, 0.0, in.poly, d.margin, d.conservative_clearance_m, true));
  // Moving inward (5.0 -> 4.5) MUST be allowed!
  EXPECT_TRUE(sup.poseAllowedInMap(4.5, 0.0, 0.0, in.poly, d.margin, d.conservative_clearance_m, true));
}
