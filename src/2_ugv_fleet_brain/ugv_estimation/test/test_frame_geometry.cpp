#include <gtest/gtest.h>
#include "ugv_estimation/frame_geometry.hpp"
#include "ugv_estimation/se3_fuser_core.hpp"

TEST(LocalizationFrames, NonOriginMapPriorAndHeadingRoundTripWithoutDoubleTranslation) {
    // Task 41 P0: Configured startup map prior (sx=74, sy=86, sz=2.85, yaw=pi/4).
    ugv_estimation::FuserConfig config{};
    config.imu_accel_noise = 0.1;
    config.imu_gyro_noise = 0.01;
    config.imu_integration_noise = 0.01;
    config.imu_accel_bias_noise = 0.001;
    config.imu_gyro_bias_noise = 0.001;
    config.initial_pose_sigma = 0.01;
    config.initial_vel_sigma = 0.01;
    config.initial_bias_sigma = 0.01;
    config.slip_accel_threshold = 1.0;
    config.slip_cov_multiplier = 10.0;
    config.odom_sigmas.setConstant(0.1);

    const double yaw0 = M_PI / 4.0;
    const gtsam::Point3 p0(74.0, 86.0, 2.85);
    ugv_estimation::SE3FuserCore core(config);
    core.initialize_graph(gtsam::Rot3::Yaw(yaw0), p0);

    // At startup, wheel odom is (0,0,0), so map->odom MUST equal (74, 86, 2.85, yaw0).
    const gtsam::Pose3 p_start = core.get_current_pose(gtsam::Pose3());
    EXPECT_NEAR(p_start.x(), 74.0, 1e-10);
    EXPECT_NEAR(p_start.y(), 86.0, 1e-10);
    EXPECT_NEAR(p_start.z(), 2.85, 1e-10);
    EXPECT_NEAR(p_start.rotation().yaw(), yaw0, 1e-10);

    const auto f0 = ugv_estimation::localization_frames(p_start, gtsam::Pose3());
    EXPECT_NEAR(f0.map_to_odom.x(), 74.0, 1e-10);
    EXPECT_NEAR(f0.map_to_odom.y(), 86.0, 1e-10);
    EXPECT_NEAR(f0.map_to_odom.rotation().yaw(), yaw0, 1e-10);
    EXPECT_NEAR(f0.odom_to_base.x(), 0.0, 1e-10);
    EXPECT_NEAR(f0.odom_to_base.y(), 0.0, 1e-10);

    // After moving 2.0 m forward in local odom, map->base moves by 2.0*[cos(yaw0), sin(yaw0)].
    const gtsam::Pose3 wheel_fwd(gtsam::Rot3::Identity(), gtsam::Point3(2.0, 0.0, 0.0));
    const gtsam::Pose3 p_fwd = core.get_current_pose(wheel_fwd);
    EXPECT_NEAR(p_fwd.x(), 74.0 + 2.0 * std::cos(yaw0), 1e-10);
    EXPECT_NEAR(p_fwd.y(), 86.0 + 2.0 * std::sin(yaw0), 1e-10);
    const auto f1 = ugv_estimation::localization_frames(p_fwd, wheel_fwd);
    EXPECT_LT(gtsam::Pose3::Logmap(p_fwd.between(f1.map_to_odom.compose(f1.odom_to_base))).norm(), 1e-10);
    // Double-translation check: map->odom MUST remain anchored at (74, 86, 2.85), NOT jump!
    EXPECT_NEAR(f1.map_to_odom.x(), 74.0, 1e-10);
    EXPECT_NEAR(f1.map_to_odom.y(), 86.0, 1e-10);
}

TEST(LocalizationFrames, DefaultOriginInitializationPreservesLegacyContract) {
    ugv_estimation::FuserConfig config{};
    config.imu_accel_noise = 0.1;
    config.imu_gyro_noise = 0.01;
    config.imu_integration_noise = 0.01;
    config.imu_accel_bias_noise = 0.001;
    config.imu_gyro_bias_noise = 0.001;
    config.initial_pose_sigma = 0.01;
    config.initial_vel_sigma = 0.01;
    config.initial_bias_sigma = 0.01;
    config.slip_accel_threshold = 1.0;
    config.slip_cov_multiplier = 10.0;
    config.odom_sigmas.setConstant(0.1);
    ugv_estimation::SE3FuserCore core(config);
    core.initialize_graph();
    const gtsam::Pose3 p = core.get_current_pose(gtsam::Pose3());
    EXPECT_NEAR(p.x(), 0.0, 1e-10);
    EXPECT_NEAR(p.y(), 0.0, 1e-10);
    EXPECT_NEAR(p.z(), 0.0, 1e-10);
    EXPECT_NEAR(p.rotation().yaw(), 0.0, 1e-10);
}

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

namespace {
ugv_estimation::FuserConfig make_aniso_cfg(double ahrs_yaw_sigma = 1e6) {
    ugv_estimation::FuserConfig c{};
    c.imu_accel_noise = 0.35;
    c.imu_gyro_noise = 0.08;
    c.imu_integration_noise = 0.01;
    c.imu_accel_bias_noise = 0.005;
    c.imu_gyro_bias_noise = 0.001;
    c.initial_pose_sigma = 1.0;
    c.initial_vel_sigma = 1e-4;
    c.initial_bias_sigma = 1e-4;
    c.slip_accel_threshold = 1.5;
    c.slip_cov_multiplier = 25.0;
    c.max_imu_preint_dt_s = 5.0;
    c.ahrs_yaw_sigma = ahrs_yaw_sigma;
    c.odom_sigmas << 1000.0, 1000.0, 1000.0, 0.25, 1000.0, 1000.0;
    return c;
}

Eigen::Matrix<double, 6, 6> make_gtsam_cov(double vx, double vy, double vxy, double vyaw) {
    Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
    cov(0, 0) = 1e6; cov(1, 1) = 1e6; cov(2, 2) = vyaw;
    cov(3, 3) = vx;  cov(4, 4) = vy;  cov(3, 4) = vxy; cov(4, 3) = vxy;
    cov(5, 5) = 0.25;
    return cov;
}
} // namespace

TEST(FuserAnisotropic, ElongatedAndRotatedCovariancesRespectConstrainedAxis) {
    const gtsam::Pose3 trn(gtsam::Rot3::Yaw(0.0), gtsam::Point3(2.0, 2.0, 0.0));
    const gtsam::Pose3 whl;

    // 1. Small isotropic pulls closer than 2. Large isotropic
    auto solve_with = [&](const Eigen::Matrix<double, 6, 6>& cov) {
        ugv_estimation::SE3FuserCore core(make_aniso_cfg());
        core.initialize_graph();
        core.add_imu_measurement(0.1, Eigen::Vector3d(0, 0, 9.81), Eigen::Vector3d::Zero());
        return core.add_global_correction(trn, cov, whl, 0.0, 0.0, gtsam::Rot3());
    };
    const auto p_small = solve_with(make_gtsam_cov(0.04, 0.04, 0.0, 0.01));
    const auto p_large = solve_with(make_gtsam_cov(4.00, 4.00, 0.0, 0.01));
    EXPECT_GT(p_small.x(), p_large.x());

    // 3. Elongated along X: Y moves strongly toward 2.0, X moves much less
    const auto p_ex = solve_with(make_gtsam_cov(16.0, 0.04, 0.0, 0.01));
    EXPECT_GT(p_ex.y(), p_ex.x());
    EXPECT_GT(p_ex.y(), 1.5);

    // 4. Elongated along Y: X moves strongly toward 2.0, Y moves much less
    const auto p_ey = solve_with(make_gtsam_cov(0.04, 16.0, 0.0, 0.01));
    EXPECT_GT(p_ey.x(), p_ey.y());
    EXPECT_GT(p_ey.x(), 1.5);

    // 5. Rotated 45-degree covariance (major along +x/+y, minor along -x/+y)
    Eigen::Matrix2d R;
    const double c45 = std::cos(M_PI / 4.0), s45 = std::sin(M_PI / 4.0);
    R << c45, -s45, s45, c45;
    Eigen::Matrix2d D; D << 16.0, 0.0, 0.0, 0.04;
    Eigen::Matrix2d C45 = R * D * R.transpose();
    // Apply TRN offset purely along minor axis (-1, +1) -> strong pull; vs major (+1, +1) -> weak pull
    auto solve_pose = [&](const gtsam::Pose3& tp) {
        ugv_estimation::SE3FuserCore core(make_aniso_cfg());
        core.initialize_graph();
        core.add_imu_measurement(0.1, Eigen::Vector3d(0, 0, 9.81), Eigen::Vector3d::Zero());
        return core.add_global_correction(tp, make_gtsam_cov(C45(0,0), C45(1,1), C45(0,1), 0.01), whl, 0.0, 0.0, gtsam::Rot3());
    };
    const auto p_minor = solve_pose(gtsam::Pose3(gtsam::Rot3::Yaw(0.0), gtsam::Point3(-1.4, 1.4, 0.0)));
    const auto p_major = solve_pose(gtsam::Pose3(gtsam::Rot3::Yaw(0.0), gtsam::Point3(1.4, 1.4, 0.0)));
    EXPECT_GT(std::hypot(p_minor.x(), p_minor.y()), std::hypot(p_major.x(), p_major.y()));

    // 6. High yaw uncertainty vs 7. Strong XY + weak yaw stay finite and preserve XY pull
    const auto p_hyaw = solve_with(make_gtsam_cov(0.04, 0.04, 0.0, 100.0));
    EXPECT_TRUE(std::isfinite(p_hyaw.x()) && std::isfinite(p_hyaw.y()));
    EXPECT_GT(p_hyaw.x(), 1.5);
}

TEST(FuserAnisotropic, DecoupledAhrsYawAllowsWorldYawAlignmentWithoutFighting) {
    const double trn_yaw = 4.454 * M_PI / 180.0;
    const gtsam::Pose3 trn(gtsam::Rot3::Yaw(trn_yaw), gtsam::Point3(0.0, 0.0, 0.0));
    const auto cov = make_gtsam_cov(0.2, 0.2, 0.0, 0.0004); // sigma_yaw = 0.02 rad (~1.1 deg)

    // Legacy coupled ahrs_yaw_sigma = 0.05 fights TRN world yaw back toward 0 deg
    ugv_estimation::SE3FuserCore coupled(make_aniso_cfg(0.05));
    coupled.initialize_graph();
    coupled.add_imu_measurement(0.1, Eigen::Vector3d(0, 0, 9.81), Eigen::Vector3d::Zero());
    const auto p_coupled = coupled.add_global_correction(trn, cov, gtsam::Pose3(), 0.0, 0.0, gtsam::Rot3());

    // Fixed decoupled ahrs_yaw_sigma = 1e6 lets map yaw align cleanly to TRN world yaw
    ugv_estimation::SE3FuserCore decoupled(make_aniso_cfg(1e6));
    decoupled.initialize_graph();
    decoupled.add_imu_measurement(0.1, Eigen::Vector3d(0, 0, 9.81), Eigen::Vector3d::Zero());
    const auto p_decoupled = decoupled.add_global_correction(trn, cov, gtsam::Pose3(), 0.0, 0.0, gtsam::Rot3());

    EXPECT_LT(std::abs(p_decoupled.rotation().yaw() - trn_yaw),
              std::abs(p_coupled.rotation().yaw() - trn_yaw));
    EXPECT_NEAR(p_decoupled.rotation().yaw() * 180.0 / M_PI, 4.454, 0.2);
}

TEST(FuserGapAndAblation, MovingGapUsesWheelVelocityAndTerrainOffDisablesPrior) {
    // Moving robot without terrain corrections for 10 s must NOT assume stationarity (v=0)!
    auto cfg = make_aniso_cfg(1e6);
    cfg.max_imu_preint_dt_s = 5.0;
    ugv_estimation::SE3FuserCore core(cfg);
    core.initialize_graph();
    for (int i = 0; i < 100; ++i) {
        core.add_imu_measurement(0.1, Eigen::Vector3d(0.05, 0.0, 9.81), Eigen::Vector3d::Zero());
    }
    const gtsam::Pose3 wheel_delta(gtsam::Rot3::Yaw(0.0), gtsam::Point3(4.0, 0.0, 0.0)); // 0.4 m/s terminal
    const gtsam::Pose3 trn_pose(gtsam::Rot3::Yaw(0.0), gtsam::Point3(4.2, 0.0, 0.0));
    core.add_global_correction(trn_pose, make_gtsam_cov(0.2, 0.2, 0.0, 0.01), wheel_delta, 0.0, 0.05, gtsam::Rot3(), 0.4, true);
    const auto cd = core.get_last_correction_diagnostics();
    EXPECT_TRUE(cd.imu_gap_guarded);
    EXPECT_TRUE(cd.imu_gap_vel_from_wheel);
    EXPECT_EQ(cd.gap_vel_source, "terminal_wheel");
    EXPECT_GT(cd.opt_vx, 0.15); // NOT forced to zero!

    // Terrain-disabled ablation mode completely ignores a distant 50 m TRN pose
    const gtsam::Pose3 far_trn(gtsam::Rot3::Yaw(0.5), gtsam::Point3(50.0, 50.0, 0.0));
    auto cfg_on = make_aniso_cfg(1e6);
    cfg_on.enable_trn_factors = true;
    ugv_estimation::SE3FuserCore core_on(cfg_on);
    core_on.initialize_graph();
    core_on.add_imu_measurement(0.1, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero());
    const gtsam::Pose3 opt_on = core_on.add_global_correction(
        far_trn, make_gtsam_cov(0.04, 0.04, 0.0, 0.001), gtsam::Pose3(),
        0.0, 0.0, gtsam::Rot3());

    auto cfg_off = make_aniso_cfg(1e6);
    cfg_off.enable_trn_factors = false;
    ugv_estimation::SE3FuserCore core_off(cfg_off);
    core_off.initialize_graph();
    core_off.add_imu_measurement(0.1, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero());
    const gtsam::Pose3 opt_off = core_off.add_global_correction(
        far_trn, make_gtsam_cov(0.04, 0.04, 0.0, 0.001), gtsam::Pose3(),
        0.0, 0.0, gtsam::Rot3());

    EXPECT_TRUE(core_on.get_last_correction_diagnostics().trn_factor_enabled);
    EXPECT_FALSE(core_off.get_last_correction_diagnostics().trn_factor_enabled);
    EXPECT_GT(std::hypot(opt_on.x(), opt_on.y()), 40.0);
    EXPECT_NEAR(opt_off.x(), 0.0, 0.05);
    EXPECT_NEAR(opt_off.y(), 0.0, 0.05);
    EXPECT_NEAR(opt_off.rotation().yaw(), 0.0, 0.05);

    // Moving gap with terrain-disabled follows wheel displacement (4.0 m), not far_trn (50 m)
    auto cfg_off_gap = make_aniso_cfg(1e6);
    cfg_off_gap.max_imu_preint_dt_s = 5.0;
    cfg_off_gap.enable_trn_factors = false;
    ugv_estimation::SE3FuserCore core_off_gap(cfg_off_gap);
    core_off_gap.initialize_graph();
    for (int i = 0; i < 100; ++i) {
        core_off_gap.add_imu_measurement(0.1, Eigen::Vector3d(0.05, 0.0, 9.81), Eigen::Vector3d::Zero());
    }
    const gtsam::Pose3 opt_off_gap = core_off_gap.add_global_correction(
        far_trn, make_gtsam_cov(0.04, 0.04, 0.0, 0.001), wheel_delta,
        0.0, 0.05, gtsam::Rot3(), 0.4, true);
    EXPECT_FALSE(core_off_gap.get_last_correction_diagnostics().trn_factor_enabled);
    EXPECT_TRUE(core_off_gap.get_last_correction_diagnostics().imu_gap_vel_from_wheel);
    EXPECT_NEAR(opt_off_gap.x(), 4.0, 0.2);
    EXPECT_NEAR(opt_off_gap.y(), 0.0, 0.2);
    EXPECT_NEAR(opt_off_gap.z(), 0.0, 0.2);
    EXPECT_NEAR(opt_off_gap.rotation().yaw(), 0.0, 0.2);
    EXPECT_TRUE(core_off_gap.get_last_correction_diagnostics().all_finite);
}

TEST(FuserAnisotropic, NonZeroRobotHeadingPreservesRotatedCovarianceTransformation) {
    // Test across 0, +35, and +90 deg robot headings with world-X elongated 16:0.04 covariance.
    for (double deg : {0.0, 35.0, 90.0}) {
        const gtsam::Rot3 r0 = gtsam::Rot3::Yaw(deg * M_PI / 180.0);
        auto solve = [&](const gtsam::Point3& trn_pt) {
            ugv_estimation::SE3FuserCore core(make_aniso_cfg(1e6));
            core.initialize_graph(r0);
            core.add_imu_measurement(0.1, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero());
            return core.add_global_correction(
                gtsam::Pose3(r0, trn_pt), make_gtsam_cov(16.0, 0.04, 0.0, 0.01),
                gtsam::Pose3(), 0.0, 0.0, r0);
        };
        const auto p_ambig = solve(gtsam::Point3(2.0, 0.0, 0.0)); // high-var world X -> small pull
        const auto p_tight = solve(gtsam::Point3(0.0, 2.0, 0.0)); // low-var world Y -> strong pull
        EXPECT_GT(std::abs(p_tight.y()), std::abs(p_ambig.x())) << "deg=" << deg;
        EXPECT_GT(std::abs(p_tight.y()), 1.5) << "deg=" << deg;
        EXPECT_LT(std::abs(p_tight.x()), 0.15) << "deg=" << deg;
        EXPECT_LT(std::abs(p_ambig.y()), 0.15) << "deg=" << deg;
    }
}

TEST(FuserOutageAndTerminalVel, LocalKeyframesMatchTerrainOffAndHandleImuDropout) {
    // Identical-graph symmetry: enable_trn_factors=false with add_global_correction matches add_local_keyframe bit-for-bit
    auto c_off = make_aniso_cfg(1e6);
    c_off.enable_trn_factors = false;
    c_off.nonholonomic_sigma_y = 0.50;
    c_off.continuity_sigma_yaw = 0.25;
    c_off.continuity_sigma_z = 0.50;

    auto c_loc = c_off;
    c_loc.enable_trn_factors = true;

    ugv_estimation::SE3FuserCore core_off(c_off);
    ugv_estimation::SE3FuserCore core_loc(c_loc);
    core_off.initialize_graph();
    core_loc.initialize_graph();
    for (int i = 0; i < 20; ++i) {
        core_off.add_imu_measurement(0.1, Eigen::Vector3d(0.0, 0.25, 9.81), Eigen::Vector3d::Zero());
        core_loc.add_imu_measurement(0.1, Eigen::Vector3d(0.0, 0.25, 9.81), Eigen::Vector3d::Zero());
    }
    const gtsam::Pose3 wd(gtsam::Rot3::Yaw(0.05), gtsam::Point3(0.8, 0.0, 0.0));
    const gtsam::Pose3 far_trn(gtsam::Rot3::Yaw(0.5), gtsam::Point3(50.0, 50.0, 0.0));
    const auto p_off = core_off.add_global_correction(far_trn, make_gtsam_cov(0.04, 0.04, 0.0, 0.001), wd, 0.0, 0.0, gtsam::Rot3(), 0.4, true);
    const auto p_loc = core_loc.add_local_keyframe(wd, 0.0, 0.0, gtsam::Rot3(), 0.4, true);
    EXPECT_NEAR((p_off.translation() - p_loc.translation()).norm(), 0.0, 1e-10);
    EXPECT_NEAR(p_off.rotation().yaw(), p_loc.rotation().yaw(), 1e-10);
    // Lateral non-holonomic constraint keeps lateral drift bounded under noisy accel_y=0.25 m/s^2
    EXPECT_LT(std::abs(p_loc.y()), 0.35);

    // Actual IMU dropout (0 IMU samples) stays full-rank, finite, and uses terminal wheel velocity
    const auto p_drop = core_loc.add_local_keyframe(
        gtsam::Pose3(gtsam::Rot3::Yaw(0.0), gtsam::Point3(0.8, 0.0, 0.0)), 0.0, 0.0, gtsam::Rot3(), 0.4, true);
    const auto cd_drop = core_loc.get_last_correction_diagnostics();
    EXPECT_TRUE(cd_drop.imu_gap_guarded);
    EXPECT_EQ(cd_drop.gap_vel_source, "terminal_wheel");
    EXPECT_TRUE(cd_drop.all_finite);
    EXPECT_GT(p_drop.x(), 1.2);
}

TEST(FuserOutageAndTerminalVel, TerminalWheelVelocityCoversStopAccelReversalAndStale) {
    auto run_case = [](double delta_x, double term_vx, bool valid_vx, double yaw_rad = 0.0) {
        auto cfg = make_aniso_cfg(1e6);
        cfg.max_imu_preint_dt_s = 5.0;
        cfg.enable_trn_factors = false;
        ugv_estimation::SE3FuserCore core(cfg);
        core.initialize_graph(gtsam::Rot3::Yaw(yaw_rad));
        for (int i = 0; i < 100; ++i) {
            core.add_imu_measurement(0.1, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero());
        }
        core.add_local_keyframe(
            gtsam::Pose3(gtsam::Rot3::Yaw(0.0), gtsam::Point3(delta_x, 0.0, 0.0)),
            0.0, 0.0, gtsam::Rot3::Yaw(yaw_rad), term_vx, valid_vx);
        return core.get_last_correction_diagnostics();
    };
    // 1. Constant forward (delta=+4.0, terminal=+0.4)
    auto c_fwd = run_case(4.0, 0.4, true);
    EXPECT_EQ(c_fwd.gap_vel_source, "terminal_wheel");
    EXPECT_NEAR(c_fwd.opt_vx, 0.4, 0.05);
    // 2. Constant reverse (delta=-4.0, terminal=-0.4)
    auto c_rev = run_case(-4.0, -0.4, true);
    EXPECT_EQ(c_rev.gap_vel_source, "terminal_wheel");
    EXPECT_NEAR(c_rev.opt_vx, -0.4, 0.05);
    // 3. Forward then stop (delta=+4.0, terminal=0.0) -> MUST be 0, NOT +0.4!
    auto c_stop = run_case(4.0, 0.0, true);
    EXPECT_EQ(c_stop.gap_vel_source, "zero_wheel");
    EXPECT_NEAR(c_stop.opt_vx, 0.0, 0.05);
    // 4. Stationary then accelerate (delta=+0.2, terminal=+0.4) -> MUST be +0.4, NOT 0!
    auto c_acc = run_case(0.2, 0.4, true);
    EXPECT_EQ(c_acc.gap_vel_source, "terminal_wheel");
    EXPECT_NEAR(c_acc.opt_vx, 0.4, 0.05);
    // 5. Out-and-back net-zero displacement while reversing (delta=0.0, terminal=-0.35)
    auto c_net0 = run_case(0.0, -0.35, true);
    EXPECT_EQ(c_net0.gap_vel_source, "terminal_wheel");
    EXPECT_NEAR(c_net0.opt_vx, -0.35, 0.05);
    // 6. Stale wheel velocity -> MUST NOT claim stationarity or terminal_wheel!
    auto c_stale = run_case(2.0, 0.4, false);
    EXPECT_EQ(c_stale.gap_vel_source, "stale_wheel_loose");
    EXPECT_FALSE(c_stale.imu_gap_vel_from_wheel);
}

TEST(PartialTrnDimensions, RelaxingZAndYawPreservesSPDAndPreventsDatumOffsetPull) {
    auto cfg = make_aniso_cfg(1e6);
    cfg.initial_pose_sigma = 1e-3;
    cfg.initial_vel_sigma = 1e-3;
    cfg.initial_bias_sigma = 1e-3;
    cfg.max_imu_preint_dt_s = 5.0;
    cfg.enable_trn_factors = true;

    auto run_case = [&](bool use_z, bool use_yaw) {
        ugv_estimation::SE3FuserCore core(cfg);
        core.initialize_graph(gtsam::Rot3::Identity());
        for (int i = 0; i < 20; ++i) {
            core.add_imu_measurement(0.05, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero());
        }
        Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
        cov(0, 0) = 1e6;
        cov(1, 1) = 1e6;
        cov(2, 2) = use_yaw ? 0.02 : 1e6;
        cov(3, 3) = 0.04;
        cov(4, 4) = 0.04;
        cov(5, 5) = use_z ? 0.04 : 1e6;
        Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(cov);
        EXPECT_EQ(llt.info(), Eigen::Success);
        // Bogus datum-offset Z = +2.5 m while robot moved flat at Z = 0.0 m; yaw = +0.2 rad
        const gtsam::Pose3 trn(gtsam::Rot3::Yaw(0.2), gtsam::Point3(1.0, 0.0, 2.5));
        const gtsam::Pose3 wd(gtsam::Rot3::Identity(), gtsam::Point3(1.0, 0.0, 0.0));
        return core.add_global_correction(trn, cov, wd, 0.0, 0.0, gtsam::Rot3::Identity(), 1.0, true);
    };

    const auto p_legacy = run_case(true, true);
    const auto p_noz = run_case(false, true);
    const auto p_xy_only = run_case(false, false);
    // Legacy Z factor pulls robot Z > 1.0 m toward bogus datum offset +2.5 m
    EXPECT_GT(p_legacy.z(), 1.0);
    // Relaxing Z prevents the datum offset from corrupting robot elevation
    EXPECT_LT(std::abs(p_noz.z()), 0.05);
    EXPECT_GT(p_noz.x(), 0.5);
    EXPECT_GT(p_noz.rotation().yaw(), p_xy_only.rotation().yaw() + 0.03);
    // XY-only keeps Z flat AND ignores TRN yaw
    EXPECT_LT(std::abs(p_xy_only.z()), 0.05);
    EXPECT_LT(std::abs(p_xy_only.rotation().yaw()), 0.01);
}

TEST(PartialTrnDimensions, Se3PitchCouplingEliminatedWhenAlignedToAhrs) {
    auto run_slope = [&](bool align_rp) {
        auto cfg = make_aniso_cfg(1e6);
        cfg.initial_pose_sigma = 1e-3;
        cfg.initial_vel_sigma = 1e-3;
        cfg.initial_bias_sigma = 1e-3;
        cfg.align_trn_rp_to_ahrs = align_rp;
        const gtsam::Rot3 slope_rot = gtsam::Rot3::Ypr(0.0, 0.35, -0.15); // ~20 deg pitch, -8.6 deg roll
        ugv_estimation::SE3FuserCore core(cfg);
        core.initialize_graph(slope_rot);
        const Eigen::Vector3d a_stat = slope_rot.matrix().transpose() * Eigen::Vector3d(0.0, 0.0, 9.81);
        for (int i = 0; i < 20; ++i) {
            core.add_imu_measurement(0.05, a_stat, Eigen::Vector3d::Zero());
        }
        Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
        cov(0, 0) = 1e6; cov(1, 1) = 1e6; cov(2, 2) = 0.02;
        cov(3, 3) = 0.04; cov(4, 4) = 0.04; cov(5, 5) = 1e6;
        // Planar TRN pose with zero roll/pitch and a 2.0 m horizontal correction on a 20 deg slope
        const gtsam::Pose3 trn(gtsam::Rot3::Yaw(0.0), gtsam::Point3(2.0, 0.5, 0.0));
        return core.add_global_correction(trn, cov, gtsam::Pose3(), 0.0, 0.0, slope_rot, 0.0, true);
    };
    const auto p_raw = run_slope(false);
    const auto p_aligned = run_slope(true);
    // Aligning TRN roll/pitch to AHRS suppresses the spurious SE(3) Logmap Z excursion
    EXPECT_LT(std::abs(p_aligned.z()), std::abs(p_raw.z()));
    EXPECT_LT(std::abs(p_aligned.z()), 0.12);
    EXPECT_GT(p_aligned.x(), 0.7);
}
