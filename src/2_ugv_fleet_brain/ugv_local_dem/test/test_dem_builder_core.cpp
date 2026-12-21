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
}
}
