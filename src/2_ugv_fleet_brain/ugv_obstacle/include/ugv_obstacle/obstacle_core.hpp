// DEM-prior obstacle detection core (ROS-free, Eigen-only).
//
// An obstacle is a LiDAR return that rises above the KNOWN terrain surface.
// We use two complementary signals:
//   1. DEM-prior differencing (slope-invariant): the a-priori global DEM
//      already contains the dune shape, so a point on any slope matches it
//      (diff ~ 0). Only rocks/vegetation rise above -> obstacle. Requires a
//      reasonable map->base pose; its threshold is widened when localization
//      confidence is low.
//   2. Local-jump (localization-free): a point far above the local
//      neighbourhood minimum indicates a vertical structure regardless of the
//      prior or pose drift.
// A point is an obstacle if EITHER fires. Points within self_radius of the
// sensor (robot body/near ground) are dropped.
//
// Task 36 P2/P3: Single-source classification contract.
//   `classify_detailed()` returns the exact obstacle mask TOGETHER WITH per-point
//   validity/support/DEM-coverage flags and the computed vertical datum offset.
//   `rasterize_grid()` strictly consumes that result without implementing a
//   second classifier, and preserves unknown space (-1 in OccupancyGrid, NaN in
//   floating-point layers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace ugv_obstacle {

struct ObstacleConfig {
  double dem_res = 1.0;          // global DEM resolution (m/px)
  double dem_origin_x = -450.0;  // DEM bottom-left corner X (m, map frame)
  double dem_origin_y = -150.0;  // DEM bottom-left corner Y (m, map frame)
  bool dem_flip_y = false;       // raster row zero is at maximum map Y
  double tau_prior = 0.4;        // height above DEM prior -> obstacle (m)
  double tau_local = 0.4;        // local neighbourhood jump -> obstacle (m)
  double self_radius = 1.2;      // drop returns within this of sensor (m)
  double max_range = 30.0;       // drop returns beyond this (m)
  double min_height = -2.0;      // map-frame z band, low cut (m)
  double max_height = 4.0;       // map-frame z band, high cut (m)
  double cell_size = 0.4;        // local-jump grid cell (m)
  int min_points_per_cell = 2;   // sparse cells not classified as obstacle
  double low_conf_relax = 0.6;   // extra tau_prior added when confidence = 0
};

struct ClassificationResult {
  std::vector<uint8_t> obstacle;           // 1 = classified obstacle (exact legacy mask)
  std::vector<uint8_t> valid;              // 1 = finite & passed self/range/z-band gates
  std::vector<uint8_t> supported;          // 1 = valid & cell_count >= min_points_per_cell
  std::vector<uint8_t> evidence_available; // 1 = supported & active rule had valid evidence
  std::vector<uint8_t> dem_obs;            // 1 = valid & DEM-prior signal fired
  std::vector<uint8_t> local_obs;          // 1 = valid & local-jump signal fired
  std::vector<uint8_t> dem_covered;        // 1 = valid & finite DEM prior at (x, y)
  std::vector<int> cell_count;             // support count in classifier cell_size bin

  bool has_dem = false;
  bool dem_offset_available = false;
  double dem_offset = 0.0;
  size_t dem_offset_support = 0;
  double confidence_used = 0.0;
  double tau_prior_eff = 0.0;
  bool used_dem_only = false;

  size_t valid_count = 0;
  size_t supported_count = 0;
  size_t evidence_available_count = 0;
  size_t supported_no_evidence_count = 0;
  size_t obstacle_count = 0;
};

struct AuxiliaryGrid {
  int width = 0;
  int height = 0;
  double resolution = 0.25;
  double center_x = 0.0;
  double center_y = 0.0;
  double origin_x = 0.0;  // bottom-left corner X (center_x - 0.5*width*res)
  double origin_y = 0.0;  // bottom-left corner Y (center_y - 0.5*height*res)

  // Row-major arrays of length (width * height), index = iy * width + ix.
  // Cell (ix, iy) covers [origin_x + ix*res, origin_x + (ix+1)*res) x
  //                      [origin_y + iy*res, origin_y + (iy+1)*res).
  std::vector<float> elevation;               // max valid z, NaN if unobserved
  std::vector<float> elevation_prior;         // raw DEM prior, NaN if uncovered
  std::vector<float> elevation_prior_aligned; // DEM prior + dem_offset, NaN if unavailable
  std::vector<float> support;                 // supported point count, NaN if unobserved
  std::vector<float> evidence;                // supported points with valid evidence, NaN if 0
  std::vector<float> obstacle;                // NaN=unknown, 0=supported free, 100=occupied
  std::vector<float> traversability;          // NaN everywhere (unavailable)
  std::vector<int8_t> occupancy;              // -1=unknown, 0=supported free, 100=occupied

  size_t in_grid_valid_points = 0;
  size_t out_of_grid_valid_points = 0;
  size_t in_grid_supported_points = 0;
  size_t out_of_grid_supported_points = 0;
  size_t in_grid_evidence_points = 0;
  size_t out_of_grid_evidence_points = 0;
  size_t in_grid_obstacle_points = 0;
  size_t out_of_grid_obstacle_points = 0;
  size_t occupied_cells = 0;
  size_t supported_free_cells = 0;
  size_t unknown_cells = 0;
};

class ObstacleCore {
 public:
  ObstacleCore() = default;
  explicit ObstacleCore(const ObstacleConfig& cfg) : cfg_(cfg) {}

  const ObstacleConfig& config() const { return cfg_; }

  // Load global DEM from the TRN binary format:
  //   uint32 cols, uint32 rows, then rows*cols float32 (column-major).
  bool load_global_dem(const std::string& path, double res,
                       double origin_x, double origin_y);

  // Inject a DEM directly (rows=Y index, cols=X index). Used by tests.
  void set_global_dem(const Eigen::MatrixXf& dem, double res,
                      double origin_x, double origin_y);

  bool has_dem() const { return dem_.size() > 0; }

  // Bilinear DEM elevation at map (x, y). Returns NaN if out of bounds / no DEM.
  float dem_at(double x, double y) const;

  // Single-source detailed classification (exact semantics + metadata).
  ClassificationResult classify_detailed(const Eigen::MatrixXf& pts_map,
                                         double sensor_x, double sensor_y,
                                         double confidence) const;

  // Legacy mask-only wrapper (guaranteed identical to classify_detailed().obstacle).
  std::vector<uint8_t> classify(const Eigen::MatrixXf& pts_map,
                                double sensor_x, double sensor_y,
                                double confidence) const;

  // Rasterize an existing ClassificationResult into an auxiliary grid WITHOUT
  // implementing a second classifier.
  AuxiliaryGrid rasterize_grid(const Eigen::MatrixXf& pts_map,
                               const ClassificationResult& res,
                               double center_x, double center_y,
                               double grid_size, double grid_res) const;

 private:
  ObstacleConfig cfg_;
  Eigen::MatrixXf dem_;  // rows(Y) x cols(X)
  double res_ = 1.0;
  double origin_x_ = 0.0;
  double origin_y_ = 0.0;
  int rows_ = 0;
  int cols_ = 0;
};

}  // namespace ugv_obstacle
