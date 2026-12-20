#include <gtest/gtest.h>
#include "ugv_estimation/frame_geometry.hpp"
#include "ugv_estimation/se3_fuser_core.hpp"
TEST(LocalizationFrames, PublishedChainEqualsFusedPoseOnTiltedTerrain) {
    const gtsam::Pose3 global(gtsam::Rot3::Ypr(.8,-.2,.15),gtsam::Point3(10,7,2));
    const gtsam::Pose3 wheel(gtsam::Rot3::Yaw(.6),gtsam::Point3(12,5,0));
    const auto frames=ugv_estimation::localization_frames(global,wheel);
    EXPECT_LT(gtsam::Pose3::Logmap(global.between(frames.map_to_odom.compose(frames.odom_to_base))).norm(),1e-10);
    EXPECT_LT((frames.odom_to_base.translation()-wheel.translation()).norm(),1e-10);
    EXPECT_NEAR(frames.odom_to_base.rotation().yaw(),.6,1e-10);
    EXPECT_NEAR(frames.map_to_odom.rotation().roll(),0,1e-10);
    EXPECT_NEAR(frames.map_to_odom.rotation().pitch(),0,1e-10);
}

TEST(FuserPrediction, WheelDisplacementAnchorsPositionBetweenTerrainMatches) {
    ugv_estimation::FuserConfig config{};
    config.imu_accel_noise=.1;
    config.imu_gyro_noise=.01;
    config.imu_integration_noise=.01;
    config.imu_accel_bias_noise=.001;
    config.imu_gyro_bias_noise=.001;
    config.initial_pose_sigma=.01;
    config.initial_vel_sigma=.01;
    config.initial_bias_sigma=.01;
    config.slip_accel_threshold=1;
    config.slip_cov_multiplier=10;
    config.odom_sigmas.setConstant(.1);
    ugv_estimation::SE3FuserCore core(config);
    core.initialize_graph();
    // Horizontal IMU acceleration must not move the published position when
    // the wheels report that the robot remains stationary.
    core.add_imu_measurement(.5,Eigen::Vector3d(2,0,9.81),Eigen::Vector3d::Zero());
    EXPECT_NEAR(core.get_current_pose(gtsam::Pose3()).x(),0,1e-10);
    EXPECT_NEAR(core.get_current_pose(gtsam::Pose3()).y(),0,1e-10);
    gtsam::Pose3 wheel_delta(gtsam::Rot3::Yaw(.2),gtsam::Point3(2,1,0));
    const auto predicted=core.get_current_pose(wheel_delta);
    EXPECT_NEAR(predicted.x(),2,1e-10);
    EXPECT_NEAR(predicted.y(),1,1e-10);
    EXPECT_NEAR(predicted.rotation().yaw(),.2,1e-10);
}

TEST(FuserPrediction, LongImuGapSkipsFactorAndPreventsQuadraticSpike) {
    ugv_estimation::FuserConfig config{};
    config.imu_accel_noise = 0.35;
    config.imu_gyro_noise = 0.08;
    config.imu_integration_noise = 0.01;
    config.imu_accel_bias_noise = 0.005;
    config.imu_gyro_bias_noise = 0.001;
    config.initial_pose_sigma = 1.0;
    config.initial_vel_sigma = 1e-4;
    config.initial_bias_sigma = 1e-4;
    config.slip_accel_threshold = 1.5;
    config.slip_cov_multiplier = 25.0;
    config.max_imu_preint_dt_s = 5.0;
    config.odom_sigmas << 1000.0, 1000.0, 1000.0, 0.25, 1000.0, 1000.0;

    ugv_estimation::SE3FuserCore core(config);
    core.initialize_graph();
    // Simulate a 63 s stationary gap with a small 0.10 m/s^2 residual accel bias
    // (0.5 * 0.10 * 63^2 = ~198 m quadratic prediction error, matching Task 17 seq=107!).
    for (int i = 0; i < 630; ++i) {
        core.add_imu_measurement(0.1, Eigen::Vector3d(0.10, 0.0, 9.81), Eigen::Vector3d::Zero());
    }
    const gtsam::Pose3 trn_pose(gtsam::Rot3::Yaw(0.0), gtsam::Point3(0.5, 0.0, 0.0));
    Eigen::Matrix<double, 6, 6> trn_cov = Eigen::Matrix<double, 6, 6>::Zero();
    trn_cov(0, 0) = 1e6;
    trn_cov(1, 1) = 1e6;
    trn_cov(2, 2) = 0.01;
    trn_cov(3, 3) = 1.6;
    trn_cov(4, 4) = 1.6;
    trn_cov(5, 5) = 0.5;
    const gtsam::Pose3 wheel_delta(gtsam::Rot3::Yaw(0.0), gtsam::Point3(0.4, 0.0, 0.0));

    const gtsam::Pose3 opt = core.add_global_correction(
        trn_pose, trn_cov, wheel_delta, 0.0, 0.10, gtsam::Rot3());
    const auto cd = core.get_last_correction_diagnostics();
    EXPECT_TRUE(cd.imu_gap_guarded);
    EXPECT_GT(std::hypot(cd.pred_x, cd.pred_y), 100.0);   // unguarded IMU prediction blew up >100 m
    EXPECT_NEAR(opt.x(), 0.4, 0.25);                      // guarded iSAM2 stays anchored near wheel/TRN
    EXPECT_NEAR(opt.y(), 0.0, 0.25);
    EXPECT_LT(std::abs(cd.opt_vx), 1.0);                  // velocity remains physically bounded
    EXPECT_TRUE(cd.all_finite);
}
