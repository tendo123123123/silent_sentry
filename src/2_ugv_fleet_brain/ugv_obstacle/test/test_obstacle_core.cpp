#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include <Eigen/Dense>

#include "ugv_obstacle/obstacle_core.hpp"

using ugv_obstacle::ObstacleConfig;
using ugv_obstacle::ObstacleCore;

namespace {

// Build a DEM (rows=Y, cols=X) of a planar slope: h = x * tan(deg), with
// origin (0,0), 1 m/px, covering x,y in [0, size).
Eigen::MatrixXf slope_dem(int size, double slope_deg) {
  Eigen::MatrixXf dem(size, size);
  const double m = std::tan(slope_deg * M_PI / 180.0);
  for (int r = 0; r < size; ++r) {      // r = y
    for (int c = 0; c < size; ++c) {    // c = x
      dem(r, c) = static_cast<float>(c * m);
    }
  }
  return dem;
}

ObstacleCore make_core(const Eigen::MatrixXf& dem) {
  ObstacleConfig cfg;
  cfg.tau_prior = 0.4;
  cfg.tau_local = 0.4;
  cfg.self_radius = 0.5;
  cfg.max_range = 200.0;
  cfg.cell_size = 0.4;
  // Synthetic slope DEMs reach large absolute z; disable the map-z band so it
  // does not reject the (physically valid) test points.
  cfg.min_height = -1.0e6;
  cfg.max_height = 1.0e6;
  ObstacleCore core(cfg);
  core.set_global_dem(dem, 1.0, 0.0, 0.0);
  return core;
}

}  // namespace

TEST(ObstacleCore, BilinearDemLookup) {
  auto core = make_core(slope_dem(50, 20.0));
  const double m = std::tan(20.0 * M_PI / 180.0);
  EXPECT_NEAR(core.dem_at(10.0, 5.0), 10.0 * m, 1e-3);
  EXPECT_NEAR(core.dem_at(10.5, 5.0), 10.5 * m, 1e-3);  // interpolated
  EXPECT_TRUE(std::isnan(core.dem_at(-5.0, 5.0)));       // out of bounds
}

TEST(ObstacleCore, FlippedRasterMatchesMapYAndInterpolates) {
  Eigen::MatrixXf dem(3, 3);
  dem << 20, 21, 22, 10, 11, 12, 0, 1, 2;
  ObstacleConfig cfg;
  cfg.dem_flip_y = true;
  ObstacleCore core(cfg);
  core.set_global_dem(dem, 1.0, -1.0, -1.0);
  EXPECT_FLOAT_EQ(core.dem_at(-1, -1), 0);
  EXPECT_FLOAT_EQ(core.dem_at(1, 1), 22);
  EXPECT_FLOAT_EQ(core.dem_at(-0.5, -0.5), 5.5);
  EXPECT_TRUE(std::isnan(core.dem_at(0, -1.01)));
  EXPECT_TRUE(std::isnan(core.dem_at(0, 1.01)));
  EXPECT_TRUE(std::isnan(core.dem_at(NAN, 0)));
}

TEST(ObstacleCore, SteepSlopeNotFlagged) {
  // 35-degree slope: DEM-diff must stay ~0 (points lie on the DEM surface),
  // proving slope-invariance where the old grid-min-z method failed.
  const double deg = 35.0;
  auto core = make_core(slope_dem(60, deg));
  const double m = std::tan(deg * M_PI / 180.0);

  std::vector<Eigen::Vector3f> v;
  for (int k = 0; k < 400; ++k) {
    double x = 5.0 + (k % 40) * 1.0;
    double y = 5.0 + (k / 40) * 1.0;
    v.emplace_back(x, y, x * m);  // exactly on the slope surface
  }
  Eigen::MatrixXf pts(v.size(), 3);
  for (size_t i = 0; i < v.size(); ++i) pts.row(i) = v[i];

  auto mask = core.classify(pts, /*sensor*/ 0.0, 0.0, /*conf*/ 1.0);
  int flagged = 0;
  for (auto m8 : mask) flagged += m8;
  EXPECT_LT(flagged, static_cast<int>(mask.size()) / 50);  // <2%
}

TEST(ObstacleCore, RockOnSlopeFlagged) {
  const double deg = 30.0;
  auto core = make_core(slope_dem(60, deg));
  const double m = std::tan(deg * M_PI / 180.0);

  std::vector<Eigen::Vector3f> v;
  // Slope surface points.
  for (int k = 0; k < 400; ++k) {
    double x = 5.0 + (k % 40) * 1.0;
    double y = 5.0 + (k / 40) * 1.0;
    v.emplace_back(x, y, x * m);
  }
  const size_t rock_start = v.size();
  // Rock: 0.8 m above the slope at (20, 20), dense cluster.
  for (int k = 0; k < 40; ++k) {
    double x = 20.0 + (k % 6) * 0.05;
    double y = 20.0 + (k / 6) * 0.05;
    v.emplace_back(x, y, 20.0 * m + 0.8);
  }
  Eigen::MatrixXf pts(v.size(), 3);
  for (size_t i = 0; i < v.size(); ++i) pts.row(i) = v[i];

  auto mask = core.classify(pts, 0.0, 0.0, 1.0);
  int rock_flagged = 0;
  for (size_t i = rock_start; i < mask.size(); ++i) rock_flagged += mask[i];
  int slope_flagged = 0;
  for (size_t i = 0; i < rock_start; ++i) slope_flagged += mask[i];

  EXPECT_GE(rock_flagged, 25);                 // rock detected
  EXPECT_LT(slope_flagged, static_cast<int>(rock_start) / 50);  // slope clean
}

TEST(ObstacleCore, SelfHitsDropped) {
  auto core = make_core(slope_dem(50, 10.0));
  // A tall return right at the sensor (self-hit) must be ignored.
  Eigen::MatrixXf pts(1, 3);
  pts << 0.2, 0.0, 1.5;  // within self_radius 0.5
  auto mask = core.classify(pts, 0.0, 0.0, 1.0);
  EXPECT_EQ(mask[0], 0);
}

TEST(ObstacleCore, LowConfidenceWidensPriorThreshold) {
  // A 0.5 m bump: flagged at high confidence, ignored at low confidence
  // (threshold widened by low_conf_relax=0.6 -> 1.0 m).
  auto core = make_core(slope_dem(50, 0.0));  // flat, DEM h=0
  std::vector<Eigen::Vector3f> v;
  for (int k = 0; k < 20; ++k) v.emplace_back(10.0 + (k % 5) * 0.05, 10.0 + (k / 5) * 0.05, 0.5);
  Eigen::MatrixXf pts(v.size(), 3);
  for (size_t i = 0; i < v.size(); ++i) pts.row(i) = v[i];

  auto hi = core.classify(pts, 0.0, 0.0, 1.0);
  auto lo = core.classify(pts, 0.0, 0.0, 0.0);
  int hi_n = 0, lo_n = 0;
  for (auto m8 : hi) hi_n += m8;
  for (auto m8 : lo) lo_n += m8;
  EXPECT_GT(hi_n, 0);   // detected when confident
  // Note: local-jump may still catch it; this checks DEM-prior relaxation only
  // is consistent (lo <= hi).
  EXPECT_LE(lo_n, hi_n);
}

TEST(ObstacleCore, PositiveAndNegativeDatumOffsetsAligned) {
  auto core = make_core(slope_dem(50, 0.0));  // DEM h=0 everywhere
  for (double offset : {-7.12, 6.25}) {
    std::vector<Eigen::Vector3f> v;
    // 12 well-spaced ground cells (>8 cells required for dem_offset_available)
    for (int k = 0; k < 12; ++k) {
      const double x = 5.0 + (k % 4) * 1.5;
      const double y = 5.0 + (k / 4) * 1.5;
      v.emplace_back(x, y, offset);
      v.emplace_back(x + 0.05, y, offset);
    }
    // Obstacle cluster 0.9 m above the shifted ground at (20, 20)
    for (int k = 0; k < 4; ++k) {
      v.emplace_back(20.0 + (k % 2) * 0.05, 20.0 + (k / 2) * 0.05, offset + 0.9);
    }
    Eigen::MatrixXf pts(v.size(), 3);
    for (size_t i = 0; i < v.size(); ++i) pts.row(i) = v[i];

    auto det = core.classify_detailed(pts, 0.0, 0.0, 1.0);
    EXPECT_TRUE(det.dem_offset_available);
    EXPECT_NEAR(det.dem_offset, offset, 0.05);
    EXPECT_GE(det.dem_offset_support, 8u);
    EXPECT_EQ(det.obstacle, core.classify(pts, 0.0, 0.0, 1.0));

    auto grid = core.rasterize_grid(pts, det, 12.0, 12.0, 24.0, 0.5);
    EXPECT_GE(grid.occupied_cells, 1u);
    EXPECT_GE(grid.supported_free_cells, 1u);
    EXPECT_GT(grid.unknown_cells, 0u);
    EXPECT_EQ(grid.occupied_cells + grid.supported_free_cells + grid.unknown_cells,
              static_cast<size_t>(grid.width * grid.height));
  }
}

TEST(ObstacleCore, EmptyAndNonFinitePointCloud) {
  auto core = make_core(slope_dem(50, 0.0));
  Eigen::MatrixXf empty(0, 3);
  auto det_e = core.classify_detailed(empty, 0.0, 0.0, 1.0);
  EXPECT_EQ(det_e.valid_count, 0u);
  EXPECT_EQ(det_e.obstacle_count, 0u);
  auto grid_e = core.rasterize_grid(empty, det_e, 0.0, 0.0, 10.0, 0.5);
  EXPECT_EQ(grid_e.occupied_cells, 0u);
  EXPECT_EQ(grid_e.supported_free_cells, 0u);
  EXPECT_EQ(grid_e.unknown_cells, static_cast<size_t>(grid_e.width * grid_e.height));
  for (int8_t c : grid_e.occupancy) EXPECT_EQ(c, -1);
  for (float t : grid_e.traversability) EXPECT_TRUE(std::isnan(t));

  Eigen::MatrixXf nf(3, 3);
  nf << NAN, 1.0f, 0.0f,
        1.0f, INFINITY, 0.0f,
        1.0f, 1.0f, -INFINITY;
  auto det_nf = core.classify_detailed(nf, 0.0, 0.0, 1.0);
  EXPECT_EQ(det_nf.valid_count, 0u);
  EXPECT_EQ(det_nf.obstacle_count, 0u);
}

TEST(ObstacleCore, UnsupportedIsolatedAndMixedCellOccupancy) {
  auto core = make_core(slope_dem(50, 0.0));
  Eigen::MatrixXf pts(5, 3);
  // 1 isolated point (unsupported, cell_size=0.4, min_points_per_cell=2)
  pts << 5.1f, 5.1f, 1.2f,
  // 4 points in ONE output grid cell at (10.1, 10.1): 2 ground + 2 obstacle (mixed!)
         10.10f, 10.10f, 0.0f,
         10.12f, 10.10f, 0.0f,
         10.11f, 10.12f, 1.0f,
         10.13f, 10.12f, 1.0f;
  auto det = core.classify_detailed(pts, 0.0, 0.0, 1.0);
  EXPECT_EQ(det.supported[0], 0);
  EXPECT_EQ(det.obstacle[0], 0);
  auto grid = core.rasterize_grid(pts, det, 10.0, 10.0, 12.0, 0.5);
  // Isolated cell must remain UNKNOWN (-1), NOT free (0)!
  const int ix_iso = static_cast<int>(std::floor((5.1 - grid.origin_x) / grid.resolution));
  const int iy_iso = static_cast<int>(std::floor((5.1 - grid.origin_y) / grid.resolution));
  EXPECT_EQ(grid.occupancy[iy_iso * grid.width + ix_iso], -1);
  // Mixed cell MUST be occupied (100), not free (0)!
  const int ix_mix = static_cast<int>(std::floor((10.1 - grid.origin_x) / grid.resolution));
  const int iy_mix = static_cast<int>(std::floor((10.1 - grid.origin_y) / grid.resolution));
  EXPECT_EQ(grid.occupancy[iy_mix * grid.width + ix_mix], 100);
  EXPECT_FLOAT_EQ(grid.obstacle[iy_mix * grid.width + ix_mix], 100.0f);
  EXPECT_TRUE(std::isnan(grid.traversability[iy_mix * grid.width + ix_mix]));
}

TEST(ObstacleCore, MissingAndPartialDemCoverageFallback) {
  ObstacleConfig cfg;
  cfg.self_radius = 0.5;
  cfg.max_range = 100.0;
  cfg.min_height = -1e5;
  cfg.max_height = 1e5;
  ObstacleCore no_dem(cfg);
  Eigen::MatrixXf pts(4, 3);
  pts << 5.0f, 5.0f, 0.0f,
         5.05f, 5.0f, 0.0f,
         5.0f, 5.05f, 0.9f,
         5.05f, 5.05f, 0.9f;
  auto det_nd = no_dem.classify_detailed(pts, 0.0, 0.0, 1.0);
  EXPECT_FALSE(det_nd.has_dem);
  EXPECT_FALSE(det_nd.dem_offset_available);
  EXPECT_FALSE(det_nd.used_dem_only);
  EXPECT_GT(det_nd.obstacle_count, 0u);  // local-jump fallback active!
  auto g_nd = no_dem.rasterize_grid(pts, det_nd, 5.0, 5.0, 8.0, 0.5);
  for (float p : g_nd.elevation_prior) EXPECT_TRUE(std::isnan(p));

  // Partial DEM: point inside [0, 10] covered, point at (20, 20) uncovered
  ObstacleCore part(cfg);
  part.set_global_dem(slope_dem(11, 0.0), 1.0, 0.0, 0.0);
  Eigen::MatrixXf pts_p(2, 3);
  pts_p << 5.0f, 5.0f, 0.0f,
           20.0f, 20.0f, 0.0f;
  auto det_p = part.classify_detailed(pts_p, 0.0, 0.0, 1.0);
  EXPECT_EQ(det_p.dem_covered[0], 1);
  EXPECT_EQ(det_p.dem_covered[1], 0);
}

TEST(ObstacleCore, OutOfGridAndBoundaryAccounting) {
  auto core = make_core(slope_dem(60, 0.0));
  Eigen::MatrixXf pts(4, 3);
  pts << 2.0f, 2.0f, 0.0f,   // inside [0, 10]
         2.05f, 2.0f, 0.0f,  // inside
         40.0f, 40.0f, 0.0f, // outside auxiliary grid, inside max_range
         40.05f, 40.0f, 0.0f;
  auto det = core.classify_detailed(pts, 0.0, 0.0, 1.0);
  auto grid = core.rasterize_grid(pts, det, 5.0, 5.0, 10.0, 0.5);
  EXPECT_EQ(grid.in_grid_valid_points, 2u);
  EXPECT_EQ(grid.out_of_grid_valid_points, 2u);
  EXPECT_EQ(grid.in_grid_valid_points + grid.out_of_grid_valid_points, det.valid_count);
}

TEST(ObstacleCore, PartialDemOutsideCoverageIsUnknownAtHighConfidence) {
  // Exact Task 37 P3 external-review counterexample:
  //   - Partial DEM covers [0, 10] x [0, 10] with 8 valid support cells
  //   - 2 supported points lie OUTSIDE DEM at (20, 20) with 0.9 m vertical jump
  //   - Obstacle cloud mask MUST remain unchanged (0 at conf=1.0, 1 at conf=0.5)
  //   - Auxiliary occupancy MUST be UNKNOWN (-1) at conf=1.0 (NO classification evidence!)
  //     and OCCUPIED (100) at conf=0.5 (local-jump fallback active!).
  ObstacleConfig cfg;
  cfg.tau_prior = 0.4;
  cfg.tau_local = 0.4;
  cfg.self_radius = 0.5;
  cfg.max_range = 100.0;
  cfg.min_height = -1.0e5;
  cfg.max_height = 1.0e5;
  cfg.cell_size = 0.4;
  cfg.min_points_per_cell = 2;
  cfg.low_conf_relax = 0.6;
  ObstacleCore core(cfg);
  core.set_global_dem(Eigen::MatrixXf::Zero(11, 11), 1.0, 0.0, 0.0);

  Eigen::MatrixXf pts(18, 3);
  int r = 0;
  for (int i = 0; i < 8; ++i) {
    const float x = 2.0f + (i % 4) * 1.5f;
    const float y = 2.0f + (i / 4) * 1.5f;
    pts.row(r++) << x, y, 0.0f;
    pts.row(r++) << x + 0.05f, y, 0.0f;
  }
  pts.row(r++) << 20.10f, 20.10f, 0.0f;
  pts.row(r++) << 20.15f, 20.10f, 0.9f;

  // High confidence (DEM-only rule): outside DEM -> NO evidence -> occupancy = -1!
  auto hi = core.classify_detailed(pts, 0.0, 0.0, 1.0);
  EXPECT_TRUE(hi.dem_offset_available);
  EXPECT_EQ(hi.dem_offset_support, 8u);
  EXPECT_EQ(hi.supported[17], 1);
  EXPECT_EQ(hi.dem_covered[17], 0);
  EXPECT_EQ(hi.local_obs[17], 1);
  EXPECT_EQ(hi.evidence_available[17], 0);
  EXPECT_EQ(hi.obstacle[17], 0);  // legacy obstacle-cloud mask preserved!
  auto g_hi = core.rasterize_grid(pts, hi, 20.0, 20.0, 4.0, 0.5);
  const int ix = static_cast<int>(std::floor((20.15 - g_hi.origin_x) / g_hi.resolution));
  const int iy = static_cast<int>(std::floor((20.10 - g_hi.origin_y) / g_hi.resolution));
  EXPECT_EQ(g_hi.occupancy[iy * g_hi.width + ix], -1);
  EXPECT_TRUE(std::isnan(g_hi.obstacle[iy * g_hi.width + ix]));
  EXPECT_TRUE(std::isnan(g_hi.evidence[iy * g_hi.width + ix]));

  // Low confidence (local-jump fallback active): obstacle=1, evidence=1, occupancy=100!
  auto lo = core.classify_detailed(pts, 0.0, 0.0, 0.5);
  EXPECT_EQ(lo.evidence_available[17], 1);
  EXPECT_EQ(lo.obstacle[17], 1);
  auto g_lo = core.rasterize_grid(pts, lo, 20.0, 20.0, 4.0, 0.5);
  EXPECT_EQ(g_lo.occupancy[iy * g_lo.width + ix], 100);
  EXPECT_FLOAT_EQ(g_lo.obstacle[iy * g_lo.width + ix], 100.0f);
  EXPECT_GT(g_lo.evidence[iy * g_lo.width + ix], 0.0f);
}

TEST(ObstacleCore, NanInLoadedDemAndInsufficientRegistrationSupportAreUnknown) {
  ObstacleConfig cfg;
  cfg.tau_prior = 0.4;
  cfg.tau_local = 0.4;
  cfg.self_radius = 0.5;
  cfg.max_range = 100.0;
  cfg.min_height = -1.0e5;
  cfg.max_height = 1.0e5;
  cfg.cell_size = 0.4;
  cfg.min_points_per_cell = 2;

  // 1. DEM with internal NaN patch at (5,5): supported points there -> UNKNOWN (-1)
  Eigen::MatrixXf dem = Eigen::MatrixXf::Zero(20, 20);
  dem(5, 5) = std::numeric_limits<float>::quiet_NaN();
  ObstacleCore c_nan(cfg);
  c_nan.set_global_dem(dem, 1.0, 0.0, 0.0);
  Eigen::MatrixXf pts(20, 3);
  int r = 0;
  for (int i = 0; i < 9; ++i) {
    const float x = 10.0f + (i % 3) * 1.5f;
    const float y = 10.0f + (i / 3) * 1.5f;
    pts.row(r++) << x, y, 0.0f;
    pts.row(r++) << x + 0.05f, y, 0.0f;
  }
  pts.row(r++) << 5.10f, 5.10f, 0.0f;
  pts.row(r++) << 5.15f, 5.10f, 0.0f;
  auto det_n = c_nan.classify_detailed(pts, 0.0, 0.0, 1.0);
  EXPECT_TRUE(det_n.dem_offset_available);
  EXPECT_EQ(det_n.dem_covered[18], 0);
  EXPECT_EQ(det_n.evidence_available[18], 0);
  auto gn = c_nan.rasterize_grid(pts, det_n, 5.0, 5.0, 4.0, 0.5);
  const int ix = static_cast<int>(std::floor((5.12 - gn.origin_x) / gn.resolution));
  const int iy = static_cast<int>(std::floor((5.10 - gn.origin_y) / gn.resolution));
  EXPECT_EQ(gn.occupancy[iy * gn.width + ix], -1);

  // 2. Insufficient registration support (<8 cells) at conf=1.0 -> UNKNOWN (-1), NOT free (0)!
  ObstacleCore c_few(cfg);
  c_few.set_global_dem(Eigen::MatrixXf::Zero(20, 20), 1.0, 0.0, 0.0);
  Eigen::MatrixXf pts_few(4, 3);
  pts_few << 4.10f, 4.10f, 0.0f,
             4.15f, 4.10f, 0.0f,
             8.10f, 8.10f, 0.0f,
             8.15f, 8.10f, 0.0f;
  auto det_f = c_few.classify_detailed(pts_few, 0.0, 0.0, 1.0);
  EXPECT_FALSE(det_f.dem_offset_available);
  EXPECT_EQ(det_f.evidence_available_count, 0u);
  auto gf = c_few.rasterize_grid(pts_few, det_f, 6.0, 6.0, 8.0, 0.5);
  EXPECT_EQ(gf.supported_free_cells, 0u);
  EXPECT_EQ(gf.occupied_cells, 0u);
  EXPECT_EQ(gf.unknown_cells, static_cast<size_t>(gf.width * gf.height));
}

TEST(ObstacleCore, MixedClassifiedNegativeAndUnavailableCellIsUnknown) {
  // Cell (9.9..10.4, 9.9..10.4) straddles the DEM edge at x = 10.0!
  // 2 supported points at x=9.92 (inside DEM, negative) + 2 supported points at x=10.12 (outside DEM, no evidence).
  // Conservative contract: must NOT mark cell FREE (0) -> MUST be UNKNOWN (-1)!
  ObstacleConfig cfg;
  cfg.tau_prior = 0.4;
  cfg.tau_local = 0.4;
  cfg.self_radius = 0.5;
  cfg.max_range = 100.0;
  cfg.min_height = -1.0e5;
  cfg.max_height = 1.0e5;
  cfg.cell_size = 0.4;
  cfg.min_points_per_cell = 2;
  ObstacleCore core(cfg);
  core.set_global_dem(Eigen::MatrixXf::Zero(11, 11), 1.0, 0.0, 0.0); // x,y in [0, 10]

  Eigen::MatrixXf pts(20, 3);
  int r = 0;
  for (int i = 0; i < 8; ++i) {
    const float x = 2.0f + (i % 4) * 1.5f;
    const float y = 2.0f + (i / 4) * 1.5f;
    pts.row(r++) << x, y, 0.0f;
    pts.row(r++) << x + 0.05f, y, 0.0f;
  }
  // Inside DEM negative (x=9.92, 9.95, y=5.1) -> 1 cell inside [9.75, 10.25)
  pts.row(r++) << 9.92f, 5.10f, 0.0f;
  pts.row(r++) << 9.95f, 5.10f, 0.0f;
  // Outside DEM no-evidence (x=10.12, 10.15, y=5.1) -> SAME grid cell!
  pts.row(r++) << 10.12f, 5.10f, 0.0f;
  pts.row(r++) << 10.15f, 5.10f, 0.0f;

  auto det = core.classify_detailed(pts, 0.0, 0.0, 1.0);
  EXPECT_TRUE(det.dem_offset_available);
  EXPECT_EQ(det.evidence_available[16], 1);
  EXPECT_EQ(det.evidence_available[18], 0);
  auto g = core.rasterize_grid(pts, det, 10.0, 5.0, 4.0, 0.5);
  const int ix = static_cast<int>(std::floor((10.0 - g.origin_x) / g.resolution));
  const int iy = static_cast<int>(std::floor((5.1 - g.origin_y) / g.resolution));
  EXPECT_EQ(g.occupancy[iy * g.width + ix], -1);
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
