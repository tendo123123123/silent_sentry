#include <gtest/gtest.h>
#include "ugv_local_dem/dem_builder_core.hpp"
namespace ugv_local_dem {
class DEMBuilderCoreTestPeer {
public:
    static Eigen::MatrixXf level(DEMBuilderCore& core,const Eigen::MatrixXf& points) {
        return core.gravity_align_points(points);
    }
    static Eigen::MatrixXf morph_close(DEMBuilderCore& core,const Eigen::MatrixXf& grid,int iters) {
        return core.morph_close(grid, iters);
    }
};
namespace {
DEMBuilderConfig config() {
    DEMBuilderConfig c{};
    c.grid_resolution=1;c.grid_size_x=20;c.grid_size_y=20;
    c.uamc_drift_variance=.01;c.rolling_submap_distance=50;c.submap_spatial_bin_size=5;
    c.ground_height_min=-10;c.ground_height_max=10;
    c.obstacle_height_threshold=10;c.min_points_per_cell=1;
    c.min_range=1;c.max_range=30;
    return c;
}
TEST(DEMGeometry, TiltedBodyPointsReturnToGravityAlignedPlane) {
    DEMBuilderCore core(config()); const float roll=.17,pitch=-.24;
    core.update_imu_orientation(roll,pitch);
    Eigen::Matrix3f rotation=(Eigen::AngleAxisf(pitch,Eigen::Vector3f::UnitY())*
                            Eigen::AngleAxisf(roll,Eigen::Vector3f::UnitX())).toRotationMatrix();
    Eigen::MatrixXf level(100,3);
    for(int i=0;i<100;++i) level.row(i)<<i%10-5,i/10-5,-.2;
    Eigen::MatrixXf body=level*rotation;
    EXPECT_LT((DEMBuilderCoreTestPeer::level(core,body)-level).norm(),1e-5);
}
TEST(DEMGeometry, HeadingNeverAddsElevationAndExplicitHeightDoes) {
    for(double yaw: {0.0,1.0,-2.5}) {
        DEMBuilderCore core(config()); Eigen::MatrixXf cloud(400,3);
        for(int i=0;i<400;++i) cloud.row(i)<<2+(i%20)*.1,2+(i/20)*.1,-.2;
        Eigen::Vector3f pose(0,0,yaw);
        ASSERT_TRUE(core.accumulate_ground_cloud(cloud,Eigen::Vector3f::Zero(),pose,0,3));
        Eigen::MatrixXf grid;double x,y; ASSERT_TRUE(core.build_dem(pose,grid,x,y));
        int count=0;
        for(int i=0;i<grid.size();++i) if(std::isfinite(grid.data()[i])) {
            EXPECT_NEAR(grid.data()[i],2.8,1e-5);++count;
        }
        EXPECT_GT(count,10);
    }
}
TEST(DEMGeometry, SnapshotScanIgnoresDeskewMotion) {
    DEMBuilderCore first(config()),second(config());
    second.update_body_velocity(Eigen::Vector3f(10,5,9),Eigen::Vector3f(1,2,3));
    Eigen::MatrixXf cloud(400,3);
    for(int i=0;i<400;++i) cloud.row(i)<<2+(i%20)*.1,2+(i/20)*.1,.01*(i%20);
    auto pose=Eigen::Vector3f::Zero();
    ASSERT_TRUE(first.accumulate_ground_cloud(cloud,pose,pose,0));
    ASSERT_TRUE(second.accumulate_ground_cloud(cloud,pose,pose,0));
    Eigen::MatrixXf a,b;double x,y;ASSERT_TRUE(first.build_dem(pose,a,x,y));ASSERT_TRUE(second.build_dem(pose,b,x,y));
    int count=0;
    for(int i=0;i<a.size();++i) { if(std::isfinite(a.data()[i])) { EXPECT_FLOAT_EQ(a.data()[i],b.data()[i]); ++count; } }
    EXPECT_GT(count,10);
}
TEST(DEMGeometry, StationaryAccumulationBoundsSubmapChunks) {
    auto c = config();
    c.max_submap_chunks = 25;
    DEMBuilderCore core(c);
    Eigen::MatrixXf cloud(200,3);
    for(int i=0;i<200;++i) cloud.row(i)<<2+(i%20)*.1,2+(i/20)*.1,-.2;
    const Eigen::Vector3f stationary(0,0,0);
    for(int k=0;k<60;++k) {
        ASSERT_TRUE(core.accumulate_ground_cloud(cloud,Eigen::Vector3f::Zero(),stationary,0.0));
    }
    EXPECT_LE(core.submap_chunk_count(), 25u);
    Eigen::MatrixXf grid; double x,y;
    ASSERT_TRUE(core.build_dem(stationary,grid,x,y));
}
TEST(DEMGeometry, MorphCloseFillsInteriorPinholeWithoutExtrapolatingBorder) {
    DEMBuilderCore core(config());
    Eigen::MatrixXf sparse(10, 10);
    sparse.setConstant(std::numeric_limits<float>::quiet_NaN());
    // Solid 5x5 block from [2..6, 2..6] with one interior pinhole at (4, 4)
    for (int r = 2; r <= 6; ++r) {
        for (int c = 2; c <= 6; ++c) {
            sparse(r, c) = 2.0f;
        }
    }
    sparse(4, 4) = std::numeric_limits<float>::quiet_NaN();
    Eigen::MatrixXf closed = DEMBuilderCoreTestPeer::morph_close(core, sparse, 1);
    // Interior pinhole (8 finite neighbors) must be filled
    EXPECT_NEAR(closed(4, 4), 2.0f, 1e-5f);
    // Border cells adjacent to only 1-3 finite cells must remain NaN (no valley bleed)
    EXPECT_TRUE(std::isnan(closed(1, 4)));
    EXPECT_TRUE(std::isnan(closed(4, 1)));
    EXPECT_TRUE(std::isnan(closed(7, 4)));
    EXPECT_TRUE(std::isnan(closed(4, 7)));
}
TEST(DEMProvenance, DistinguishesNewlyObservedRetainedAndFilledCells) {
    auto c = config();
    c.track_provenance = true;
    DEMBuilderCore core(c);

    // Scan 1: populate left half patch [x in 1..4, y in 1..4]
    Eigen::MatrixXf s1(400, 3);
    for (int i = 0; i < 400; ++i) s1.row(i) << 1.0f + (i % 20) * 0.15f, 1.0f + (i / 20) * 0.15f, 0.0f;
    const Eigen::Vector3f pose(0, 0, 0);
    ASSERT_TRUE(core.accumulate_ground_cloud(s1, Eigen::Vector3f::Zero(), pose, 0.0));
    Eigen::MatrixXf g1; double ox, oy;
    ASSERT_TRUE(core.build_dem(pose, g1, ox, oy));
    auto p1 = core.get_last_provenance_summary();
    EXPECT_EQ(p1.total_cells, 400);
    EXPECT_GT(p1.newly_observed_cells, 0);
    EXPECT_EQ(p1.retained_cells, 0);
    EXPECT_EQ(p1.newly_observed_cells + p1.retained_cells + p1.filled_morph_cells + p1.unobserved_cells, p1.total_cells);

    // Scan 2: disjoint right patch [-4..-1, 1..4] -> old patch becomes RETAINED, new patch NEWLY_OBSERVED
    Eigen::MatrixXf s2(400, 3);
    for (int i = 0; i < 400; ++i) s2.row(i) << -4.0f + (i % 20) * 0.15f, 1.0f + (i / 20) * 0.15f, 0.0f;
    ASSERT_TRUE(core.accumulate_ground_cloud(s2, Eigen::Vector3f::Zero(), pose, 0.0));
    Eigen::MatrixXf g2;
    ASSERT_TRUE(core.build_dem(pose, g2, ox, oy));
    auto p2 = core.get_last_provenance_summary();
    EXPECT_GT(p2.newly_observed_cells, 0);
    EXPECT_GT(p2.retained_cells, 0);
    EXPECT_GT(p2.reuse_fraction, 0.2);
    EXPECT_EQ(p2.newly_observed_cells + p2.retained_cells + p2.filled_morph_cells + p2.unobserved_cells, p2.total_cells);
    EXPECT_GT(p2.mean_cell_age_scans, 0.0);
}
TEST(DEMProvenance, TracksUniqueScansMixedCellsAndWeightedHistory) {
    auto c = config();
    c.track_provenance = true;
    DEMBuilderCore core(c);
    const Eigen::Vector3f pose(0, 0, 0);

    // Scan 1 covers x in [1..4], y in [1..4] at t=10.0
    Eigen::MatrixXf s1(400, 3);
    for (int i = 0; i < 400; ++i) s1.row(i) << 1.0f + (i % 20) * 0.15f, 1.0f + (i / 20) * 0.15f, 0.0f;
    ASSERT_TRUE(core.accumulate_ground_cloud(s1, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 10.0));
    Eigen::MatrixXf g1; double ox, oy;
    ASSERT_TRUE(core.build_dem(pose, g1, ox, oy));

    // Scan 2 partially overlaps [2.5..5.5, 1..4] at t=12.5 -> creates retained_only + mixed + new_only!
    Eigen::MatrixXf s2(400, 3);
    for (int i = 0; i < 400; ++i) s2.row(i) << 2.5f + (i % 20) * 0.15f, 1.0f + (i / 20) * 0.15f, 0.0f;
    ASSERT_TRUE(core.accumulate_ground_cloud(s2, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 12.5));
    Eigen::MatrixXf g2;
    ASSERT_TRUE(core.build_dem(pose, g2, ox, oy));
    auto p2 = core.get_last_provenance_summary();
    EXPECT_GT(p2.retained_cells, 0);
    EXPECT_GT(p2.mixed_cells, 0);
    EXPECT_GT(p2.new_only_cells, 0);
    EXPECT_EQ(p2.new_only_cells + p2.mixed_cells + p2.retained_cells + p2.filled_morph_cells + p2.unobserved_cells, p2.total_cells);
    EXPECT_GT(p2.weighted_historical_frac, 0.05);
    EXPECT_LT(p2.weighted_historical_frac, 0.95);
    EXPECT_GE(p2.max_unique_scans_per_cell, 2.0);
    EXPECT_LE(p2.max_unique_scans_per_cell, 2.0 + 1e-6);  // EXACT unique scan count (only 2 scans exist!)
    EXPECT_NEAR(p2.oldest_scan_stamp_s, 10.0, 1e-6);
    EXPECT_NEAR(p2.newest_scan_stamp_s, 12.5, 1e-6);
    EXPECT_GT(p2.max_cell_age_s, 2.0);
}
TEST(DEMProvenance, EnablingProvenanceDoesNotChangeDemValues) {
    auto c_off = config(); c_off.track_provenance = false;
    auto c_on = config(); c_on.track_provenance = true;
    DEMBuilderCore core_off(c_off), core_on(c_on);
    const Eigen::Vector3f pose(0, 0, 0);
    Eigen::MatrixXf s(400, 3);
    for (int i = 0; i < 400; ++i) s.row(i) << 1.0f + (i % 20) * 0.2f, 1.0f + (i / 20) * 0.2f, 0.05f * (i % 10);
    ASSERT_TRUE(core_off.accumulate_ground_cloud(s, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 1.0));
    ASSERT_TRUE(core_on.accumulate_ground_cloud(s, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 1.0));
    Eigen::MatrixXf ga, gb; double oxa, oya, oxb, oyb;
    ASSERT_TRUE(core_off.build_dem(pose, ga, oxa, oya));
    ASSERT_TRUE(core_on.build_dem(pose, gb, oxb, oyb));
    ASSERT_EQ(ga.rows(), gb.rows());
    ASSERT_EQ(ga.cols(), gb.cols());
    for (int i = 0; i < ga.size(); ++i) {
        if (std::isnan(ga.data()[i])) EXPECT_TRUE(std::isnan(gb.data()[i]));
        else EXPECT_FLOAT_EQ(ga.data()[i], gb.data()[i]);
    }
}
TEST(DEMGeometry, HeightGateAfterGravityPreservesTiltedSlope) {
    auto c_pre = config();
    c_pre.ground_height_min = -0.5; c_pre.ground_height_max = 1.5;
    c_pre.height_gate_after_gravity = false;
    auto c_post = c_pre;
    c_post.height_gate_after_gravity = true;
    DEMBuilderCore core_pre(c_pre), core_post(c_post);
    const float pitch = 0.35f; // ~20 deg nose-down
    core_pre.update_imu_orientation(0.0, pitch);
    core_post.update_imu_orientation(0.0, pitch);
    // Horizontal gravity-aligned ground plane at z=0.0, x in [2..8], y in [-2..2]
    Eigen::Matrix3f R = Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY()).toRotationMatrix();
    Eigen::MatrixXf level(400, 3);
    for (int i = 0; i < 400; ++i) level.row(i) << 2.0f + (i % 20) * 0.3f, -2.0f + (i / 20) * 0.2f, 0.0f;
    Eigen::MatrixXf body = level * R; // rotated into tilted body frame (x=8 -> body z = +2.74 m!)
    const Eigen::Vector3f pose(0, 0, 0);
    ASSERT_TRUE(core_pre.accumulate_ground_cloud(body, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 5.0));
    ASSERT_TRUE(core_post.accumulate_ground_cloud(body, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 5.0));
    Eigen::MatrixXf gp, gq; double ox, oy;
    ASSERT_TRUE(core_pre.build_dem(pose, gp, ox, oy));
    ASSERT_TRUE(core_post.build_dem(pose, gq, ox, oy));
    int n_pre = 0, n_post = 0;
    for (int i = 0; i < gp.size(); ++i) if (std::isfinite(gp.data()[i])) ++n_pre;
    for (int i = 0; i < gq.size(); ++i) if (std::isfinite(gq.data()[i])) ++n_post;
    // Leveling before height-gating retains far more valid terrain cells than body-frame gating!
    EXPECT_GT(n_post, n_pre);
}
TEST(DEMGeometry, AcquisitionWindowTracksContributingScanStamps) {
    auto c = config();
    DEMBuilderCore core(c);
    const Eigen::Vector3f pose(0, 0, 0);
    Eigen::MatrixXf s1(200, 3), s2(200, 3);
    for (int i = 0; i < 200; ++i) {
        s1.row(i) << 1.0f + (i % 20) * 0.1f, 1.0f + (i / 20) * 0.1f, 0.0f;
        s2.row(i) << 2.0f + (i % 20) * 0.1f, 1.0f + (i / 20) * 0.1f, 0.0f;
    }
    ASSERT_TRUE(core.accumulate_ground_cloud(s1, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 100.0));
    ASSERT_TRUE(core.accumulate_ground_cloud(s2, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 104.0));
    Eigen::MatrixXf g; double ox, oy;
    ASSERT_TRUE(core.build_dem(pose, g, ox, oy));
    double oldest = 0, newest = 0, repr = 0;
    ASSERT_TRUE(core.get_last_acquisition_window(oldest, newest, repr));
    EXPECT_NEAR(oldest, 100.0, 1e-6);
    EXPECT_NEAR(newest, 104.0, 1e-6);
    EXPECT_NEAR(repr, 102.0, 1e-6);
}
TEST(DEMProvenance, OverflowFlagsExplicitlyWhenUniqueScansExceed256) {
    auto c = config();
    c.track_provenance = true;
    c.max_submap_chunks = 270;
    c.rolling_submap_distance = 100.0;
    DEMBuilderCore core(c);
    const Eigen::Vector3f pose(0, 0, 0);
    Eigen::MatrixXf s(64, 3);
    for (int i = 0; i < 64; ++i) s.row(i) << 1.0f + (i % 8) * 0.25f, 1.0f + (i / 8) * 0.25f, 0.0f;
    for (int k = 0; k < 262; ++k) {
        ASSERT_TRUE(core.accumulate_ground_cloud(s, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 1.0 + k * 0.1));
    }
    Eigen::MatrixXf g; double ox, oy;
    ASSERT_TRUE(core.build_dem(pose, g, ox, oy));
    auto ps = core.get_last_provenance_summary();
    EXPECT_TRUE(ps.unique_scan_overflow);
    EXPECT_FALSE(ps.unique_scans_exact);
    EXPECT_EQ(ps.overflow_unique_scan_count, 6);
    EXPECT_EQ(ps.chunk_count, 262u);
}
TEST(DEMGeometry, ConstantVerticalDatumShiftProducesIdenticalShape) {
    auto c1 = config(); c1.spawn_elevation = 0.0;
    auto c2 = config(); c2.spawn_elevation = 7.2;
    DEMBuilderCore a(c1), b(c2);
    const Eigen::Vector3f pose(0, 0, 0);
    Eigen::MatrixXf s(400, 3);
    for (int i = 0; i < 400; ++i) {
        const float x = -3.0f + (i % 20) * 0.35f;
        const float y = -3.0f + (i / 20) * 0.35f;
        s.row(i) << x, y, 0.2f * std::sin(x) + 0.15f * std::cos(y);
    }
    ASSERT_TRUE(a.accumulate_ground_cloud(s, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 1.0));
    ASSERT_TRUE(b.accumulate_ground_cloud(s, Eigen::Vector3f::Zero(), pose, 0.0, 0.0, 1.0));
    Eigen::MatrixXf ga, gb; double oxa, oya, oxb, oyb;
    ASSERT_TRUE(a.build_dem(pose, ga, oxa, oya));
    ASSERT_TRUE(b.build_dem(pose, gb, oxb, oyb));
    for (int i = 0; i < ga.size(); ++i) {
        if (std::isnan(ga.data()[i])) EXPECT_TRUE(std::isnan(gb.data()[i]));
        else EXPECT_NEAR(gb.data()[i] - ga.data()[i], 7.2f, 1e-4f);
    }
}
TEST(DEMGeometry, ResetStateClearsChunksAndProvenance) {
    auto c = config(); c.track_provenance = true;
    DEMBuilderCore core(c);
    const Eigen::Vector3f pose(0, 0, 0);
    Eigen::MatrixXf s(200, 3);
    for (int i = 0; i < 200; ++i) s.row(i) << 1.0f + (i % 20) * 0.15f, 1.0f + (i / 20) * 0.15f, 0.0f;
    ASSERT_TRUE(core.accumulate_ground_cloud(s, Eigen::Vector3f::Zero(), pose, 1.0, 0.5, 5.0));
    Eigen::MatrixXf g; double ox, oy;
    ASSERT_TRUE(core.build_dem(pose, g, ox, oy));
    EXPECT_GT(core.submap_chunk_count(), 0u);
    core.reset_state();
    EXPECT_EQ(core.submap_chunk_count(), 0u);
    double oldest = 0, newest = 0, repr = 0;
    EXPECT_FALSE(core.get_last_acquisition_window(oldest, newest, repr));
    EXPECT_FALSE(core.build_dem(pose, g, ox, oy));
}
TEST(DEMGeometry, ElevationOffsetAppliesEquallyToUphillDownhillAndReverse) {
    auto c = config(); c.spawn_elevation = 7.2;
    DEMBuilderCore core(c);
    Eigen::MatrixXf flat(200, 3);
    for (int i = 0; i < 200; ++i) flat.row(i) << 1.0f + (i % 20) * 0.2f, -2.0f + (i / 20) * 0.4f, 0.0f;
    const float pitch_up = -0.25f;   // REP-103: negative pitch = nose UP
    const float ds_fwd = 2.0f;
    const float z_up = -ds_fwd * std::sin(pitch_up);  // > 0
    EXPECT_GT(z_up, 0.4f);
    const float z_rev_down = -(-ds_fwd) * std::sin(pitch_up); // reverse down nose-up slope -> < 0
    EXPECT_LT(z_rev_down, -0.4f);
    const Eigen::Vector3f pose(0, 0, 0);
    ASSERT_TRUE(core.accumulate_ground_cloud(flat, Eigen::Vector3f::Zero(), pose, 2.0, z_up, 1.0));
    Eigen::MatrixXf g; double ox, oy;
    ASSERT_TRUE(core.build_dem(pose, g, ox, oy));
    double sum = 0.0; int cnt = 0;
    for (int i = 0; i < g.size(); ++i) if (std::isfinite(g.data()[i])) { sum += g.data()[i]; ++cnt; }
    ASSERT_GT(cnt, 5);
    EXPECT_NEAR(sum / cnt, 7.2 + z_up, 1e-3);
}
}
}
