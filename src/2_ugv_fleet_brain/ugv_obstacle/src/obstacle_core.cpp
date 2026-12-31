#include "ugv_obstacle/obstacle_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <vector>

namespace ugv_obstacle {

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr size_t kMinDemOffsetSupport = 8;

// Encode integer cell coords into one 64-bit key.
inline int64_t cell_key(int ix, int iy) {
  return (static_cast<int64_t>(ix) << 32) ^ (static_cast<int64_t>(iy) & 0xffffffff);
}
}  // namespace

void ObstacleCore::set_global_dem(const Eigen::MatrixXf& dem, double res,
                                  double origin_x, double origin_y) {
  dem_ = dem;
  res_ = res;
  origin_x_ = origin_x;
  origin_y_ = origin_y;
  rows_ = static_cast<int>(dem.rows());
  cols_ = static_cast<int>(dem.cols());
}

bool ObstacleCore::load_global_dem(const std::string& path, double res,
                                   double origin_x, double origin_y) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return false;
  }
  uint32_t cols = 0, rows = 0;
  file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
  file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
  if (cols == 0 || rows == 0 || cols > 100000 || rows > 100000) {
    return false;
  }
  // TRN binary is column-major float32; Eigen default is column-major.
  Eigen::MatrixXf dem(rows, cols);
  file.read(reinterpret_cast<char*>(dem.data()),
            static_cast<std::streamsize>(rows) * cols * sizeof(float));
  if (!file) {
    return false;
  }
  set_global_dem(dem, res, origin_x, origin_y);
  return true;
}

float ObstacleCore::dem_at(double x, double y) const {
  if (rows_ < 2 || cols_ < 2) {
    return kNaN;
  }
  const double col = (x - origin_x_) / res_;  // X index
  const double iy = (y - origin_y_) / res_;
  const double row = cfg_.dem_flip_y ? rows_ - 1 - iy : iy;
  if (!std::isfinite(col) || !std::isfinite(row)) return kNaN;
  if (col < 0.0 || row < 0.0 || col > cols_ - 1 || row > rows_ - 1) {
    return kNaN;
  }
  const int c0 = static_cast<int>(std::floor(col));
  const int r0 = static_cast<int>(std::floor(row));
  const int c1 = std::min(c0 + 1, cols_ - 1);
  const int r1 = std::min(r0 + 1, rows_ - 1);
  const double fc = col - c0;
  const double fr = row - r0;
  const float v00 = dem_(r0, c0);
  const float v01 = dem_(r0, c1);
  const float v10 = dem_(r1, c0);
  const float v11 = dem_(r1, c1);
  const double top = v00 * (1.0 - fc) + v01 * fc;
  const double bot = v10 * (1.0 - fc) + v11 * fc;
  return static_cast<float>(top * (1.0 - fr) + bot * fr);
}

ClassificationResult ObstacleCore::classify_detailed(
    const Eigen::MatrixXf& pts_map, double sensor_x, double sensor_y,
    double confidence) const {
  const int n = static_cast<int>(pts_map.rows());
  ClassificationResult res;
  res.obstacle.assign(n, 0);
  res.valid.assign(n, 0);
  res.supported.assign(n, 0);
  res.evidence_available.assign(n, 0);
  res.dem_obs.assign(n, 0);
  res.local_obs.assign(n, 0);
  res.dem_covered.assign(n, 0);
  res.cell_count.assign(n, 0);
  res.has_dem = has_dem();

  const double conf = std::isfinite(confidence)
                          ? std::max(0.0, std::min(1.0, confidence))
                          : 0.0;
  res.confidence_used = conf;
  res.tau_prior_eff = cfg_.tau_prior + (1.0 - conf) * cfg_.low_conf_relax;
  res.used_dem_only = (res.has_dem && conf > 0.5);

  if (n == 0) {
    return res;
  }

  const double self_r2 = cfg_.self_radius * cfg_.self_radius;
  const double max_r2 = cfg_.max_range * cfg_.max_range;
  const double inv_cell = 1.0 / cfg_.cell_size;

  // Pass 1: per-cell minimum z and point count (for the local-jump signal).
  std::unordered_map<int64_t, float> cell_min;
  std::unordered_map<int64_t, int> cell_cnt;
  cell_min.reserve(n);
  cell_cnt.reserve(n);

  for (int i = 0; i < n; ++i) {
    const double x = pts_map(i, 0);
    const double y = pts_map(i, 1);
    const double z = pts_map(i, 2);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    const double dx = x - sensor_x;
    const double dy = y - sensor_y;
    const double r2 = dx * dx + dy * dy;
    if (r2 < self_r2 || r2 > max_r2) continue;
    if (z < cfg_.min_height || z > cfg_.max_height) continue;
    res.valid[i] = 1;
    res.valid_count += 1;
    const int ix = static_cast<int>(std::floor(x * inv_cell));
    const int iy = static_cast<int>(std::floor(y * inv_cell));
    const int64_t key = cell_key(ix, iy);
    auto it = cell_min.find(key);
    if (it == cell_min.end()) {
      cell_min.emplace(key, static_cast<float>(z));
      cell_cnt.emplace(key, 1);
    } else {
      if (z < it->second) it->second = static_cast<float>(z);
      cell_cnt[key] += 1;
    }
  }

  // Estimate the constant z-datum offset between map-frame LiDAR z and the
  // a-priori DEM using the median of (cell_min - dem).
  if (rows_ >= 2 && cols_ >= 2) {
    std::vector<double> offs;
    offs.reserve(cell_min.size());
    for (const auto& kv : cell_min) {
      const int cx_i = static_cast<int>(kv.first >> 32);
      const int cy_i = static_cast<int>(static_cast<int32_t>(kv.first & 0xffffffff));
      const double cx = (cx_i + 0.5) * cfg_.cell_size;
      const double cy = (cy_i + 0.5) * cfg_.cell_size;
      const float h = dem_at(cx, cy);
      if (std::isfinite(h)) offs.push_back(static_cast<double>(kv.second) - h);
    }
    res.dem_offset_support = offs.size();
    if (offs.size() >= kMinDemOffsetSupport) {
      const size_t mid = offs.size() / 2;
      std::nth_element(offs.begin(), offs.begin() + mid, offs.end());
      res.dem_offset = offs[mid];
      res.dem_offset_available = true;
    }
  }

  // Pass 2: classify (exact single-source semantics).
  for (int i = 0; i < n; ++i) {
    if (!res.valid[i]) continue;
    const double x = pts_map(i, 0);
    const double y = pts_map(i, 1);
    const double z = pts_map(i, 2);
    const int ix = static_cast<int>(std::floor(x * inv_cell));
    const int iy = static_cast<int>(std::floor(y * inv_cell));

    // Local-jump: min z over the 3x3 cell neighbourhood.
    float ground = std::numeric_limits<float>::infinity();
    int cnt = 0;
    for (int a = -1; a <= 1; ++a) {
      for (int b = -1; b <= 1; ++b) {
        auto it = cell_min.find(cell_key(ix + a, iy + b));
        if (it != cell_min.end()) {
          ground = std::min(ground, it->second);
          if (a == 0 && b == 0) cnt = cell_cnt.at(cell_key(ix, iy));
        }
      }
    }
    res.cell_count[i] = cnt;
    const bool enough = (cnt >= cfg_.min_points_per_cell);
    if (enough) {
      res.supported[i] = 1;
      res.supported_count += 1;
    }
    const bool local_obs =
        enough && std::isfinite(ground) && (z - ground > cfg_.tau_local);

    bool dem_obs = false;
    const float h = dem_at(x, y);
    if (std::isfinite(h)) {
      res.dem_covered[i] = 1;
      dem_obs = enough && (z - (h + res.dem_offset) > res.tau_prior_eff);
    }

    res.local_obs[i] = local_obs ? 1 : 0;
    res.dem_obs[i] = dem_obs ? 1 : 0;

    // Task 37 P3: Track whether the ACTIVE decision rule actually had valid
    // classification evidence for this supported point.
    //   - used_dem_only (has_dem && conf > 0.5): requires finite DEM prior
    //     AND calibrated datum offset (dem_offset_available).
    //   - local+DEM fallback (!has_dem || conf <= 0.5): local-jump always has
    //     evidence for any supported point.
    const bool has_evidence =
        enough && (res.used_dem_only
                       ? (res.dem_covered[i] != 0 && res.dem_offset_available)
                       : true);
    if (has_evidence) {
      res.evidence_available[i] = 1;
      res.evidence_available_count += 1;
    } else if (enough) {
      res.supported_no_evidence_count += 1;
    }

    const bool is_obs = res.used_dem_only ? dem_obs : (local_obs || dem_obs);
    if (is_obs) {
      res.obstacle[i] = 1;
      res.obstacle_count += 1;
    }
  }
  return res;
}

std::vector<uint8_t> ObstacleCore::classify(const Eigen::MatrixXf& pts_map,
                                            double sensor_x, double sensor_y,
                                            double confidence) const {
  return classify_detailed(pts_map, sensor_x, sensor_y, confidence).obstacle;
}

AuxiliaryGrid ObstacleCore::rasterize_grid(
    const Eigen::MatrixXf& pts_map, const ClassificationResult& res,
    double center_x, double center_y, double grid_size, double grid_res) const {
  AuxiliaryGrid g;
  g.resolution = grid_res;
  g.center_x = center_x;
  g.center_y = center_y;
  if (!(grid_size > 0.0) || !(grid_res > 0.0) ||
      !std::isfinite(center_x) || !std::isfinite(center_y)) {
    return g;
  }
  g.width = std::max(1, static_cast<int>(std::lround(grid_size / grid_res)));
  g.height = g.width;
  g.origin_x = center_x - 0.5 * g.width * grid_res;
  g.origin_y = center_y - 0.5 * g.height * grid_res;

  const size_t total_cells = static_cast<size_t>(g.width) * static_cast<size_t>(g.height);
  g.elevation.assign(total_cells, kNaN);
  g.elevation_prior.assign(total_cells, kNaN);
  g.elevation_prior_aligned.assign(total_cells, kNaN);
  g.support.assign(total_cells, kNaN);
  g.evidence.assign(total_cells, kNaN);
  g.obstacle.assign(total_cells, kNaN);
  g.traversability.assign(total_cells, kNaN);  // Unavailable until validated!
  g.occupancy.assign(total_cells, static_cast<int8_t>(-1));

  // Populate DEM prior (raw and datum-aligned) at each cell center.
  const bool has_d = has_dem();
  for (int iy = 0; iy < g.height; ++iy) {
    const double cy = g.origin_y + (iy + 0.5) * grid_res;
    for (int ix = 0; ix < g.width; ++ix) {
      const double cx = g.origin_x + (ix + 0.5) * grid_res;
      const size_t idx = static_cast<size_t>(iy) * g.width + ix;
      if (has_d) {
        const float h = dem_at(cx, cy);
        g.elevation_prior[idx] = h;
        if (std::isfinite(h) && res.dem_offset_available) {
          g.elevation_prior_aligned[idx] = static_cast<float>(h + res.dem_offset);
        }
      }
    }
  }

  // Strictly rasterize the single-source ClassificationResult (NO second classifier!).
  const int n = static_cast<int>(pts_map.rows());
  const bool aligned = (static_cast<int>(res.obstacle.size()) == n &&
                        static_cast<int>(res.valid.size()) == n &&
                        static_cast<int>(res.supported.size()) == n &&
                        static_cast<int>(res.evidence_available.size()) == n);
  std::vector<int> sup_cnt(total_cells, 0);
  std::vector<int> evid_cnt(total_cells, 0);
  std::vector<int> unclass_sup_cnt(total_cells, 0);
  std::vector<uint8_t> any_obs(total_cells, 0);

  if (aligned) {
    const double inv_res = 1.0 / grid_res;
    for (int i = 0; i < n; ++i) {
      if (!res.valid[i]) continue;
      const double x = pts_map(i, 0);
      const double y = pts_map(i, 1);
      const double z = pts_map(i, 2);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      const int ix = static_cast<int>(std::floor((x - g.origin_x) * inv_res));
      const int iy = static_cast<int>(std::floor((y - g.origin_y) * inv_res));
      if (ix < 0 || ix >= g.width || iy < 0 || iy >= g.height) {
        g.out_of_grid_valid_points += 1;
        if (res.supported[i]) g.out_of_grid_supported_points += 1;
        if (res.evidence_available[i]) g.out_of_grid_evidence_points += 1;
        if (res.obstacle[i]) g.out_of_grid_obstacle_points += 1;
        continue;
      }
      g.in_grid_valid_points += 1;
      const size_t idx = static_cast<size_t>(iy) * g.width + ix;
      if (std::isnan(g.elevation[idx]) || static_cast<float>(z) > g.elevation[idx]) {
        g.elevation[idx] = static_cast<float>(z);
      }
      if (res.supported[i]) {
        g.in_grid_supported_points += 1;
        sup_cnt[idx] += 1;
        if (res.evidence_available[i]) {
          g.in_grid_evidence_points += 1;
          evid_cnt[idx] += 1;
        } else {
          unclass_sup_cnt[idx] += 1;
        }
      }
      if (res.obstacle[i]) {
        g.in_grid_obstacle_points += 1;
        any_obs[idx] = 1;
      }
    }
  }

  // Finalize tri-state occupancy: -1 unknown, 0 supported non-obstacle with
  // complete classification evidence, 100 occupied.
  // Conservative rules:
  //   - Mixed obstacle + free -> 100 (occupied).
  //   - Missing evidence (or mixed classified-free + no-evidence supported) -> -1 (unknown).
  for (size_t idx = 0; idx < total_cells; ++idx) {
    if (sup_cnt[idx] > 0) {
      g.support[idx] = static_cast<float>(sup_cnt[idx]);
    }
    if (evid_cnt[idx] > 0) {
      g.evidence[idx] = static_cast<float>(evid_cnt[idx]);
    }
    if (any_obs[idx]) {
      g.obstacle[idx] = 100.0f;
      g.occupancy[idx] = 100;
      g.occupied_cells += 1;
    } else if (evid_cnt[idx] > 0 && unclass_sup_cnt[idx] == 0) {
      g.obstacle[idx] = 0.0f;
      g.occupancy[idx] = 0;
      g.supported_free_cells += 1;
    } else {
      g.obstacle[idx] = kNaN;
      g.occupancy[idx] = -1;
      g.unknown_cells += 1;
    }
  }
  return g;
}

}  // namespace ugv_obstacle
