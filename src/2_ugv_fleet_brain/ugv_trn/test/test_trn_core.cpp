#include <gtest/gtest.h>
#include "ugv_trn/trn_core.hpp"
#include <fstream>
#include <filesystem>
#include <unistd.h>

namespace ugv_trn {
class TRNCoreTestPeer {
public:
    static void particles(TRNCore& core, std::vector<Particle> p) {
        core.particles_ = std::move(p); core.is_initialized_ = true;
    }
    static double score(TRNCore& core, Particle p, const Eigen::MatrixXf& local,
                        double& z) {
        return core.evaluate_particle_likelihood(p, local, gtsam::Pose3(), z);
    }
};
namespace {
TRNConfig config() {
    TRNConfig c{};
    c.num_particles=2; c.min_peak_quality=.5; c.flatness_std_threshold=.01;
    c.entropy_threshold=0; c.ess_threshold=.99;
    c.base_search_radius=5; c.max_search_radius=30; c.initial_search_radius=5;
    c.motion_noise_xy_frac=.15; c.motion_noise_yaw_frac=.1;
    c.amcl_random_fraction=.5;
    return c;
}
class TerrainTest : public testing::Test {
protected:
    std::string path;
    Eigen::MatrixXf grid;
    void SetUp() override {
        path = "/tmp/trn_test_"+std::to_string(getpid())+".bin";
        grid.resize(40, 40);
        for (int r=0; r<40; ++r) for(int c=0;c<40;++c)
            grid(r,c)=std::sin(c*.41)+std::cos(r*.29)+.003*c*r;
    }
    void write(bool flip=false) {
        Eigen::MatrixXf data=grid;
        if(flip) data=grid.colwise().reverse().eval();
        std::ofstream f(path,std::ios::binary);
        uint32_t n=40; f.write(reinterpret_cast<char*>(&n),4); f.write(reinterpret_cast<char*>(&n),4);
        f.write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(float));
    }
    Eigen::MatrixXf patch() {
        Eigen::MatrixXf local(12,12);
        for(int r=0;r<12;++r) for(int c=0;c<12;++c)
            local(r,c)=.25*(grid(r+10,c+10)+grid(r+11,c+10)+grid(r+10,c+11)+grid(r+11,c+11))-7;
        return local;
    }
    void TearDown() override {std::filesystem::remove(path);}
};
TEST_F(TerrainTest, MirroredFileAndCellCentersRecoverExactTerrain) {
    write(true); auto c=config(); c.global_dem_flip_y=true; TRNCore core(c);
    ASSERT_TRUE(core.load_global_dem(path,1,0,0));
    auto local=patch(); core.update_local_dem(local,1,10,10); double z=0;
    EXPECT_NEAR(TRNCoreTestPeer::score(core,{0,0,0,1},local,z),1,1e-6);
    EXPECT_NEAR(z,7,1e-6);
    c.global_dem_flip_y=false; TRNCore mirrored(c);
    ASSERT_TRUE(mirrored.load_global_dem(path,1,0,0)); mirrored.update_local_dem(local,1,10,10);
    EXPECT_LT(TRNCoreTestPeer::score(mirrored,{0,0,0,1},local,z),.95);
}
TEST_F(TerrainTest, MissingAndTruncatedMapsFailClosed) {
    TRNCore core(config()); EXPECT_FALSE(core.load_global_dem(path,1,0,0));
    {std::ofstream f(path,std::ios::binary); uint32_t n=40;
     f.write(reinterpret_cast<char*>(&n),4);f.write(reinterpret_cast<char*>(&n),4);}
    EXPECT_FALSE(core.load_global_dem(path,1,0,0));
}
TEST(TRNMotion, StationaryCallbacksDoNotDiffuseParticles) {
    TRNCore core(config()); TRNCoreTestPeer::particles(core,{{1,2,.3,1}});
    for(int i=0;i<5000;++i) core.propagate_particles(0,0,0);
    auto p=core.get_particles()[0]; EXPECT_DOUBLE_EQ(p.x,1); EXPECT_DOUBLE_EQ(p.y,2); EXPECT_DOUBLE_EQ(p.yaw,.3);
}
TEST(TRNMotion, IntegratedTurningChordIsComposedExactlyOnce) {
    auto c=config(); c.motion_noise_xy_frac=0;c.motion_noise_yaw_frac=0;
    TRNCore core(c); TRNCoreTestPeer::particles(core,{{0,0,0,1}});
    core.propagate_particles(2,2,M_PI/2);
    auto p=core.get_particles()[0]; EXPECT_DOUBLE_EQ(p.x,2); EXPECT_DOUBLE_EQ(p.y,2); EXPECT_DOUBLE_EQ(p.yaw,M_PI/2);
}
TEST_F(TerrainTest, OutputPrecedesRecoveryAndGridIsConsumedOnce) {
    write(); auto c=config(); TRNCore core(c); ASSERT_TRUE(core.load_global_dem(path,1,0,0));
    auto local=patch(); core.update_local_dem(local,1,10,10);
    TRNCoreTestPeer::particles(core,{{0,0,0,.5},{1000,1000,0,.5}});
    gtsam::Pose3 out; Eigen::Matrix<double,6,6> cov; double quality;
    ASSERT_TRUE(core.execute_match_cycle(gtsam::Pose3(),gtsam::Pose3(),out,cov,quality));
    EXPECT_NEAR(out.x(),0,1e-6); EXPECT_NEAR(out.y(),0,1e-6); EXPECT_NEAR(out.z(),7,1e-6);
    EXPECT_NEAR(cov(3,3),.04,1e-6);
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(),gtsam::Pose3(),out,cov,quality));
    EXPECT_TRUE(std::isnan(quality));
}
TEST_F(TerrainTest, MotionSpacedObservationsRetainPosteriorEvidence) {
    write(); auto c=config(); c.ess_threshold=0; c.amcl_random_fraction=0;
    c.motion_noise_xy_frac=0; c.motion_noise_yaw_frac=0;
    c.terrain_residual_sigma_m=.3; c.max_match_residual_m=10;
    c.min_mode_mass=0;
    TRNCore core(c); ASSERT_TRUE(core.load_global_dem(path,1,0,0));
    const auto local=patch();
    TRNCoreTestPeer::particles(core,{{0,0,0,.2},{2,0,0,.8}});
    gtsam::Pose3 out; Eigen::Matrix<double,6,6> cov; double quality;
    core.update_local_dem(local,1,10,10);
    ASSERT_TRUE(core.execute_match_cycle(gtsam::Pose3(),gtsam::Pose3(),out,cov,quality));
    const double first_ratio=core.get_particles()[0].weight/core.get_particles()[1].weight;
    EXPECT_GT(first_ratio,.2/.8);

    core.update_local_dem(local,1,10,10);
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(),gtsam::Pose3(),out,cov,quality));
    EXPECT_TRUE(std::isnan(quality));
    EXPECT_DOUBLE_EQ(core.get_particles()[0].weight/core.get_particles()[1].weight,first_ratio);

    core.propagate_particles(.6,0,0);
    core.update_local_dem(local,1,10,10);
    const gtsam::Pose3 moved(gtsam::Rot3::Yaw(0),gtsam::Point3(.6,0,0));
    ASSERT_TRUE(core.execute_match_cycle(moved,gtsam::Pose3(),out,cov,quality));
    EXPECT_GT(core.get_particles()[0].weight/core.get_particles()[1].weight,first_ratio);
}
TEST_F(TerrainTest, EquallyPlausibleDistantModesDoNotPublishMean) {
    for(int r=0;r<40;++r) for(int c=0;c<40;++c)
        grid(r,c)=std::sin(2*M_PI*c/10)+std::cos(r*.29);
    write(); auto c=config(); c.ess_threshold=0; c.amcl_random_fraction=0;
    TRNCore core(c); ASSERT_TRUE(core.load_global_dem(path,1,0,0));
    auto local=patch(); core.update_local_dem(local,1,10,10);
    TRNCoreTestPeer::particles(core,{{0,0,0,.5},{10,0,0,.5}});
    gtsam::Pose3 out; Eigen::Matrix<double,6,6> cov; double quality;
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(),gtsam::Pose3(),out,cov,quality));
    EXPECT_GT(quality,.99);
    auto particles=core.get_particles();
    EXPECT_NEAR(particles[0].weight,.5,1e-5);
    EXPECT_NEAR(particles[1].weight,.5,1e-5);
    const auto diag = core.get_last_match_diagnostics();
    EXPECT_EQ(diag.outcome, TRNMatchOutcome::REJECTED_AMBIGUOUS_MODE);
    EXPECT_TRUE(diag.residual_evaluated);
    EXPECT_TRUE(diag.ess_evaluated);
    EXPECT_TRUE(diag.mode_mass_evaluated);
}
TEST_F(TerrainTest, EarlyResidualRejectionMarksLaterDiagnosticsNotEvaluated) {
    write(); auto c=config(); c.ess_threshold=0; c.amcl_random_fraction=0;
    c.max_match_residual_m=0.001; // force rejection before ESS/mode_mass
    TRNCore core(c); ASSERT_TRUE(core.load_global_dem(path,1,0,0));
    auto local=patch();
    // Corrupt height shape so residual exceeds 0.001 m.
    for(int r=0;r<local.rows();++r) for(int col=0;col<local.cols();++col) local(r,col)*=2.0f;
    core.update_local_dem(local,1,10,10);
    TRNCoreTestPeer::particles(core,{{0,0,0,1.0}});
    gtsam::Pose3 out; Eigen::Matrix<double,6,6> cov; double quality;
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(),gtsam::Pose3(),out,cov,quality));
    const auto diag = core.get_last_match_diagnostics();
    EXPECT_EQ(diag.outcome, TRNMatchOutcome::REJECTED_QUALITY_OR_RESIDUAL);
    EXPECT_TRUE(diag.residual_evaluated);
    EXPECT_FALSE(diag.mode_mass_evaluated);
    EXPECT_FALSE(diag.ess_evaluated);
}
TEST_F(TerrainTest, RobustTrimmedResidualIgnoresLocalOutlierSpikes) {
    write();
    auto local = patch();
    // Corrupt 12% of cells with +3.0 m obstacle/shadow spikes.
    int corrupted = 0;
    for (int r = 0; r < 2; ++r) {
        for (int col = 0; col < 9; ++col) {
            local(r, col) += 3.0f;
            corrupted++;
        }
    }
    ASSERT_EQ(corrupted, 18); // 18 / 144 = 12.5%

    double z_l2 = 0.0, res_l2 = 0.0;
    double z_trim = 0.0, res_trim = 0.0;
    auto c_l2 = config();
    c_l2.robust_trim_fraction = 1.0;
    TRNCore core_l2(c_l2);
    ASSERT_TRUE(core_l2.load_global_dem(path, 1, 0, 0));
    core_l2.update_local_dem(local, 1, 10, 10);
    // Use evaluate_particle_likelihood directly via execute_match_cycle diagnostics
    TRNCoreTestPeer::particles(core_l2, {{0, 0, 0, 1.0}});
    c_l2.max_match_residual_m = 10.0;
    c_l2.min_peak_quality = 0.0;
    c_l2.min_mode_mass = 0.0;
    core_l2.update_config(c_l2);
    gtsam::Pose3 out; Eigen::Matrix<double, 6, 6> cov; double q;
    ASSERT_TRUE(core_l2.execute_match_cycle(gtsam::Pose3(), gtsam::Pose3(), out, cov, q));
    res_l2 = core_l2.get_last_match_diagnostics().best_residual_m;
    z_l2 = out.z();

    auto c_trim = c_l2;
    c_trim.robust_trim_fraction = 0.80;
    TRNCore core_trim(c_trim);
    ASSERT_TRUE(core_trim.load_global_dem(path, 1, 0, 0));
    core_trim.update_local_dem(local, 1, 10, 10);
    TRNCoreTestPeer::particles(core_trim, {{0, 0, 0, 1.0}});
    ASSERT_TRUE(core_trim.execute_match_cycle(gtsam::Pose3(), gtsam::Pose3(), out, cov, q));
    res_trim = core_trim.get_last_match_diagnostics().best_residual_m;
    z_trim = out.z();

    EXPECT_GT(res_l2, 0.9);        // L2 explodes on 12.5% +3.0 m spikes
    EXPECT_LT(res_trim, 0.05);     // Trimmed 80% recovers exact surface
    EXPECT_NEAR(z_trim, 7.0, 0.05);
    EXPECT_GT(std::abs(z_l2 - 7.0), 0.3);
}
TEST_F(TerrainTest, AnisotropicRidgeRejectsAndPreservesPriorWeights) {
    // 1D ridge varying only in Y so X is completely ambiguous.
    for (int r = 0; r < 40; ++r) {
        for (int c = 0; c < 40; ++c) {
            grid(r, c) = std::sin(r * 0.45);
        }
    }
    write();
    auto local = patch();
    auto c = config();
    c.num_particles = 4;
    c.ess_threshold = 0.99;
    c.amcl_random_fraction = 0.0;
    c.min_mode_mass = 0.0; // isolate anisotropy gate
    c.min_peak_quality = 0.5;
    c.max_match_residual_m = 0.5;
    c.max_posterior_lambda_major = 2.0;
    c.max_posterior_anisotropy = 5.0;
    TRNCore core(c);
    ASSERT_TRUE(core.load_global_dem(path, 1, 0, 0));
    core.update_local_dem(local, 1, 10, 10);
    // Spread particles along X (ambiguous ridge axis) with unequal prior weights.
    TRNCoreTestPeer::particles(core, {
        {-2.5, 0.0, 0.0, 0.10},
        {-1.0, 0.0, 0.0, 0.20},
        { 1.0, 0.0, 0.0, 0.30},
        { 2.5, 0.0, 0.0, 0.40},
    });
    gtsam::Pose3 out; Eigen::Matrix<double, 6, 6> cov; double q;
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(), gtsam::Pose3(), out, cov, q));
    const auto d = core.get_last_match_diagnostics();
    EXPECT_EQ(d.outcome, TRNMatchOutcome::REJECTED_AMBIGUOUS_MODE);
    EXPECT_GT(d.lam_major, 2.0);
    EXPECT_GT(d.anisotropy, 5.0);
    EXPECT_NEAR(std::abs(d.major_axis_deg), 0.0, 1.0);
    EXPECT_FALSE(d.resampled);
    // Prior weights must remain intact after rejection.
    const auto ps = core.get_particles();
    ASSERT_EQ(ps.size(), 4u);
    EXPECT_NEAR(ps[0].weight, 0.10, 1e-12);
    EXPECT_NEAR(ps[1].weight, 0.20, 1e-12);
    EXPECT_NEAR(ps[2].weight, 0.30, 1e-12);
    EXPECT_NEAR(ps[3].weight, 0.40, 1e-12);
}
TEST_F(TerrainTest, ExclusiveModePartitionSumsToOneAndScoresMeanPose) {
    write();
    auto local = patch();
    auto c = config();
    c.num_particles = 5;
    c.ess_threshold = 0.0;
    c.amcl_random_fraction = 0.0;
    c.mode_radius_m = 3.0;
    c.min_mode_mass = 0.0;
    c.min_peak_quality = 0.0;
    c.max_match_residual_m = 5.0;
    TRNCore core(c);
    ASSERT_TRUE(core.load_global_dem(path, 1, 0, 0));
    core.update_local_dem(local, 1, 10, 10);
    // Partially overlapping clusters: MAP at (0,0), neighbor at (3.5,0) shares particles near (1.8,0)
    TRNCoreTestPeer::particles(core, {
        {0.0, 0.0, 0.0, 0.35},
        {1.8, 0.0, 0.0, 0.20},
        {3.5, 0.0, 0.0, 0.25},
        {8.0, 0.0, 0.0, 0.15},
        {9.5, 0.0, 0.0, 0.05},
    });
    gtsam::Pose3 out; Eigen::Matrix<double, 6, 6> cov; double q;
    ASSERT_TRUE(core.execute_match_cycle(gtsam::Pose3(), gtsam::Pose3(), out, cov, q));
    const auto d = core.get_last_match_diagnostics();
    // Mutually exclusive partition MUST sum strictly to 1.0
    EXPECT_NEAR(d.dom_mode_mass_excl + d.sec_mode_mass_excl + d.unassigned_mode_mass, 1.0, 1e-9);
    // Published-pose score is finite and evaluated directly at mean pose
    EXPECT_TRUE(std::isfinite(d.mean_pose_residual_m));
    EXPECT_TRUE(std::isfinite(d.mean_pose_ncc));
    // Published covariance eigenvalues obey the 0.04 m^2 floor
    EXPECT_GE(d.lam_minor_pub, 0.04 - 1e-9);
}
TEST_F(TerrainTest, ExplicitReasonFlagsDistinguishMultipleFailures) {
    // 1D ridge triggers eigenvalue + anisotropy + multiple simultaneous failure flags
    for (int r = 0; r < 40; ++r)
        for (int col = 0; col < 40; ++col)
            grid(r, col) = std::sin(r * 0.45);
    write();
    auto local = patch();
    auto c = config();
    c.num_particles = 4;
    c.ess_threshold = 0.0;
    c.amcl_random_fraction = 0.0;
    c.min_mode_mass = 0.85;
    c.min_peak_quality = 0.5;
    c.max_match_residual_m = 0.5;
    c.max_posterior_lambda_major = 2.0;
    c.max_posterior_anisotropy = 5.0;
    TRNCore core(c);
    ASSERT_TRUE(core.load_global_dem(path, 1, 0, 0));
    core.update_local_dem(local, 1, 10, 10);
    TRNCoreTestPeer::particles(core, {
        {-2.5, 0.0, 0.0, 0.25},
        {-1.0, 0.0, 0.0, 0.25},
        { 1.0, 0.0, 0.0, 0.25},
        { 2.5, 0.0, 0.0, 0.25},
    });
    gtsam::Pose3 out; Eigen::Matrix<double, 6, 6> cov; double q;
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(), gtsam::Pose3(), out, cov, q));
    const auto d = core.get_last_match_diagnostics();
    EXPECT_EQ(d.outcome, TRNMatchOutcome::REJECTED_AMBIGUOUS_MODE);
    EXPECT_NE(d.reason_flags & trn_reason::MAJOR_EIGENVALUE_FAILURE, 0u);
    EXPECT_NE(d.reason_flags & trn_reason::ANISOTROPY_FAILURE, 0u);
    EXPECT_NE(d.reason_flags & trn_reason::MULTIPLE_SIMULTANEOUS_FAIL, 0u);
    EXPECT_GE(d.reason_labels.size(), 3u);
}
TEST_F(TerrainTest, EarlyRejectionKeepsPosteriorStatsNaNAndSetsExactFlag) {
    write();
    auto c = config();
    c.max_match_residual_m = 0.001;
    c.min_peak_quality = 0.9999;
    TRNCore core(c);
    ASSERT_TRUE(core.load_global_dem(path, 1, 0, 0));
    auto local = patch();
    for (int r = 0; r < local.rows(); ++r)
        for (int col = 0; col < local.cols(); ++col)
            local(r, col) *= -2.5f;  // Invert shape so BOTH residual AND NCC fail
    core.update_local_dem(local, 1, 10, 10);
    TRNCoreTestPeer::particles(core, {{0.0, 0.0, 0.0, 1.0}});
    gtsam::Pose3 out; Eigen::Matrix<double, 6, 6> cov; double q;
    EXPECT_FALSE(core.execute_match_cycle(gtsam::Pose3(), gtsam::Pose3(), out, cov, q));
    const auto d = core.get_last_match_diagnostics();
    EXPECT_EQ(d.outcome, TRNMatchOutcome::REJECTED_QUALITY_OR_RESIDUAL);
    EXPECT_NE(d.reason_flags & trn_reason::BEST_RESIDUAL_FAILURE, 0u);
    EXPECT_NE(d.reason_flags & trn_reason::PEAK_QUALITY_FAILURE, 0u);
    EXPECT_NE(d.reason_flags & trn_reason::MULTIPLE_SIMULTANEOUS_FAIL, 0u);
    EXPECT_TRUE(std::isnan(d.mode_mass));
    EXPECT_TRUE(std::isnan(d.ess_ratio));
    EXPECT_TRUE(std::isnan(d.lam_major));
}
} // namespace
} // namespace ugv_trn
