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
