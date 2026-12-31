#include <gtest/gtest.h>
#include "emcon_hardware_interface/actuation_health.hpp"

using emcon_hardware_interface::ActuationHealthConfig;
using emcon_hardware_interface::ActuationInput;
using emcon_hardware_interface::ActuationState;
using emcon_hardware_interface::EmconActuationHealth;

TEST(ActuationHealth, DisconnectedPubBlocksDriveAndFaultsAfterTimeout) {
  ActuationHealthConfig cfg;
  cfg.disconnected_fault_timeout_s = 5.0;
  EmconActuationHealth h(cfg);

  ActuationInput in;
  in.now_wall_s = 1.0;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = false;
  in.all_steer_pubs_connected = true;
  in.cmd_bl_rad_s = 2.0;
  in.cmd_br_rad_s = 2.0;

  auto s1 = h.update(in);
  EXPECT_EQ(s1.state, ActuationState::INITIALIZING);
  EXPECT_FALSE(s1.drive_permitted);

  in.now_wall_s = 6.5;
  auto s2 = h.update(in);
  EXPECT_EQ(s2.state, ActuationState::ACTUATION_FAULT);
  EXPECT_EQ(s2.reason, "pub_discovery_timeout");
  EXPECT_FALSE(s2.drive_permitted);
}

TEST(ActuationHealth, StationaryZeroCmdStaysReady) {
  EmconActuationHealth h;
  ActuationInput in;
  in.now_wall_s = 10.0;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = true;
  in.all_steer_pubs_connected = true;
  auto s = h.update(in);
  EXPECT_EQ(s.state, ActuationState::READY);
  EXPECT_TRUE(s.drive_permitted);

  in.now_wall_s = 100.0;
  auto s2 = h.update(in);
  EXPECT_EQ(s2.state, ActuationState::READY);
  EXPECT_TRUE(s2.drive_permitted);
}

TEST(ActuationHealth, SingleWheelZeroResponseCaughtAndFaults) {
  ActuationHealthConfig cfg;
  cfg.no_response_suspect_s = 2.0;
  cfg.no_response_fault_s = 6.0;
  EmconActuationHealth h(cfg);

  ActuationInput in;
  in.now_wall_s = 1.0;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = true;
  in.all_steer_pubs_connected = true;
  in.cmd_bl_rad_s = 2.0;
  in.cmd_br_rad_s = 1.9;
  in.vel_bl_rad_s = 2.0;
  in.vel_br_rad_s = 0.0;  // mimics F5_3bot_rev/alpha!

  EXPECT_EQ(h.update(in).state, ActuationState::COMMAND_PENDING);
  in.now_wall_s = 3.5;
  auto s2 = h.update(in);
  EXPECT_EQ(s2.state, ActuationState::ACTUATION_SUSPECT);
  EXPECT_EQ(s2.reason, "br_wheel_no_response_yet");
  in.now_wall_s = 7.5;
  auto s3 = h.update(in);
  EXPECT_EQ(s3.state, ActuationState::ACTUATION_FAULT);
  EXPECT_EQ(s3.reason, "br_wheel_zero_response");
  EXPECT_FALSE(s3.drive_permitted);
}

TEST(ActuationHealth, BothWheelsRespondingClearsPending) {
  EmconActuationHealth h;
  ActuationInput in;
  in.now_wall_s = 1.0;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = true;
  in.all_steer_pubs_connected = true;
  in.cmd_bl_rad_s = 2.0;
  in.cmd_br_rad_s = 1.9;
  in.vel_bl_rad_s = 0.0;
  in.vel_br_rad_s = 0.0;
  EXPECT_EQ(h.update(in).state, ActuationState::COMMAND_PENDING);

  in.now_wall_s = 1.4;
  in.vel_bl_rad_s = 1.95;
  in.vel_br_rad_s = 1.85;
  auto s = h.update(in);
  EXPECT_EQ(s.state, ActuationState::RESPONDING);
  EXPECT_TRUE(s.drive_permitted);
}

TEST(ActuationHealth, SimPausedNeverFaultsAndSafeHoldLatches) {
  ActuationHealthConfig cfg;
  cfg.no_response_fault_s = 1.0;
  EmconActuationHealth h(cfg);

  ActuationInput in;
  in.now_wall_s = 1.0;
  in.sim_paused = true;
  EXPECT_EQ(h.update(in).reason, "sim_paused");

  h.latchSafeHold("supervisor_actuation_fault");
  in.sim_paused = false;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = true;
  in.all_steer_pubs_connected = true;
  auto s = h.update(in);
  EXPECT_EQ(s.state, ActuationState::SAFE_HOLD);
  EXPECT_FALSE(s.drive_permitted);
  EXPECT_TRUE(s.fault_latched);
}

TEST(ActuationHealth, FaultLatchesAcrossZeroCmdAndOppositeDirectionDetected) {
  ActuationHealthConfig cfg;
  cfg.no_response_suspect_s = 2.0;
  cfg.no_response_fault_s = 6.0;
  EmconActuationHealth h(cfg);

  ActuationInput in;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = true;
  in.all_steer_pubs_connected = true;
  in.now_wall_s = 0.0;
  in.cmd_bl_rad_s = 2.0;
  in.cmd_br_rad_s = 2.0;
  in.vel_bl_rad_s = -2.0;  // opposite direction!
  in.vel_br_rad_s = 2.0;

  EXPECT_EQ(h.update(in).state, ActuationState::COMMAND_PENDING);
  in.now_wall_s = 3.0;
  auto s_sus = h.update(in);
  EXPECT_EQ(s_sus.state, ActuationState::ACTUATION_SUSPECT);
  EXPECT_EQ(s_sus.reason, "bl_wheel_wrong_direction_yet");

  in.now_wall_s = 7.0;
  auto s_flt = h.update(in);
  EXPECT_EQ(s_flt.state, ActuationState::ACTUATION_FAULT);
  EXPECT_EQ(s_flt.reason, "bl_wheel_wrong_direction");
  EXPECT_FALSE(s_flt.drive_permitted);
  EXPECT_TRUE(s_flt.fault_latched);

  // Zero command MUST NOT clear latched fault (fixes P0.13)!
  in.now_wall_s = 8.0;
  in.cmd_bl_rad_s = 0.0;
  in.cmd_br_rad_s = 0.0;
  auto s_z = h.update(in);
  EXPECT_EQ(s_z.state, ActuationState::ACTUATION_FAULT);
  EXPECT_FALSE(s_z.drive_permitted);

  // Explicit clear requires zero command before re-arming nonzero drive
  h.clearFaultAfterVerification();
  in.now_wall_s = 9.0;
  in.cmd_bl_rad_s = 1.5;
  in.cmd_br_rad_s = 1.5;
  in.vel_bl_rad_s = 1.5;
  in.vel_br_rad_s = 1.5;
  auto s_rearm = h.update(in);
  EXPECT_FALSE(s_rearm.drive_permitted);
  EXPECT_TRUE(s_rearm.awaiting_zero_rearm);

  in.now_wall_s = 9.5;
  in.cmd_bl_rad_s = 0.0;
  in.cmd_br_rad_s = 0.0;
  EXPECT_TRUE(h.update(in).drive_permitted);
  in.now_wall_s = 10.0;
  in.cmd_bl_rad_s = 1.5;
  in.cmd_br_rad_s = 1.5;
  EXPECT_EQ(h.update(in).state, ActuationState::RESPONDING);
}

TEST(ActuationHealth, ReconnectBlocksStaleNonzeroCommandUntilZeroSeen) {
  EmconActuationHealth h;
  ActuationInput in;
  in.now_wall_s = 0.0;
  in.feedback_healthy = true;
  in.all_drive_pubs_connected = true;
  in.all_steer_pubs_connected = true;
  EXPECT_EQ(h.update(in).state, ActuationState::READY);

  // Interrupt
  in.now_wall_s = 1.0;
  in.all_drive_pubs_connected = false;
  EXPECT_FALSE(h.update(in).drive_permitted);

  // Reconnect with stale nonzero cmd -> blocked!
  in.now_wall_s = 2.0;
  in.all_drive_pubs_connected = true;
  in.cmd_bl_rad_s = 2.0;
  in.cmd_br_rad_s = 2.0;
  in.vel_bl_rad_s = 2.0;
  in.vel_br_rad_s = 2.0;
  auto s = h.update(in);
  EXPECT_FALSE(s.drive_permitted);
  EXPECT_TRUE(s.awaiting_zero_rearm);

  // Zero clears rearm -> fresh cmd allowed!
  in.now_wall_s = 2.5;
  in.cmd_bl_rad_s = 0.0;
  in.cmd_br_rad_s = 0.0;
  EXPECT_TRUE(h.update(in).drive_permitted);
  in.now_wall_s = 3.0;
  in.cmd_bl_rad_s = 1.0;
  in.cmd_br_rad_s = 1.0;
  in.vel_bl_rad_s = 1.0;
  in.vel_br_rad_s = 1.0;
  EXPECT_EQ(h.update(in).state, ActuationState::RESPONDING);
}
