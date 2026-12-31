/**
 * @file trn_core.cpp
 * @brief High-performance, ROS-independent Terrain-Referenced Navigation (TRN) core implementation.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#include "ugv_trn/trn_core.hpp"

#include <gtsam/geometry/Pose2.h>

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>

namespace ugv_trn {

// Helper to wrap angle between [-pi, pi]
static double wrap_angle(double angle) {
    return std::remainder(angle, 2.0 * M_PI);
}

TRNCore::TRNCore(const TRNConfig& config)
    : config_(config),
      is_initialized_(false),
      global_res_(1.0),
      global_origin_x_(0.0),
      global_origin_y_(0.0),
      local_res_(1.0),
      local_origin_x_(0.0),
      local_origin_y_(0.0),
      local_dem_ready_(false)
{
    // Initialize random engine with deterministic seed for reproducibility in defense trials
    std::random_device rd;
    rand_engine_.seed(12345); // Fixed seed for deterministic execution
}

bool TRNCore::load_global_dem(const std::string& filepath, double resolution, double origin_x, double origin_y)
{
    std::lock_guard<std::mutex> lock(mtx_);
    global_res_ = resolution;
    global_origin_x_ = origin_x;
    global_origin_y_ = origin_y;

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "TRN: Global DEM file not found: " << filepath << std::endl;
        global_dem_.resize(0, 0);
        return false;
    }
    if (!std::isfinite(resolution) || resolution <= 0.0) return false;

    // Binary height format: expects 2D raw float array
    // Read width, height, then raw data
    uint32_t cols = 0, rows = 0;
    file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    file.read(reinterpret_cast<char*>(&rows), sizeof(rows));

    if (cols == 0 || rows == 0 || cols > 10000 || rows > 10000) {
        std::cerr << "TRN: Invalid DEM dimension binary headers! Cols: " << cols << ", Rows: " << rows << std::endl;
        return false;
    }

    global_dem_ = Eigen::MatrixXf(rows, cols);
    file.read(reinterpret_cast<char*>(global_dem_.data()), rows * cols * sizeof(float));
    if (!file) {
        global_dem_.resize(0, 0);
        std::cerr << "TRN: Truncated DEM payload." << std::endl;
        return false;
    }
    file.close();
    // Binary heightmaps are column-major; row zero can represent maximum Y.
    if (config_.global_dem_flip_y) global_dem_ = global_dem_.colwise().reverse().eval();

    std::cout << "TRN: Successfully loaded Global DEM grid (" << cols << "x" << rows << ") from binary file." << std::endl;
    return true;
}

void TRNCore::update_local_dem(const Eigen::MatrixXf& local_grid, double resolution, double origin_x, double origin_y)
{
    std::lock_guard<std::mutex> lock(mtx_);
    latest_local_dem_ = local_grid;
    local_res_ = resolution;
    local_origin_x_ = origin_x;
    local_origin_y_ = origin_y;
    local_dem_ready_ = local_grid.size() > 0 && std::isfinite(resolution) && resolution > 0.0;
}

void TRNCore::propagate_particles(double local_dx, double local_dy, double dyaw)
{
    std::lock_guard<std::mutex> lock(mtx_);
    if (particles_.empty()) {
        return;
    }

    const double dist = std::hypot(local_dx, local_dy);
    const double std_dev_xy = std::sqrt(dist) * config_.motion_noise_xy_frac;
    const double std_dev_yaw = std::sqrt(std::abs(dyaw)) * config_.motion_noise_yaw_frac;

    std::normal_distribution<double> noise_x(0.0, std_dev_xy);
    std::normal_distribution<double> noise_y(0.0, std_dev_xy);
    std::normal_distribution<double> noise_yaw(0.0, std_dev_yaw);

    // The node supplies an integrated relative pose displacement, not a twist.
    // Compose that chord once; applying Expmap again bends it a second time.
    const double dx_eff = local_dx;
    const double dy_eff = local_dy;

    // local_dx, local_dy are in the robot's base frame.
    // We project them into the map frame using each particle's own map->base yaw.
    for (auto& p : particles_) {
        double cos_p = std::cos(p.yaw);
        double sin_p = std::sin(p.yaw);
        
        p.x += dx_eff * cos_p - dy_eff * sin_p + noise_x(rand_engine_);
        p.y += dx_eff * sin_p + dy_eff * cos_p + noise_y(rand_engine_);
        p.yaw = wrap_angle(p.yaw + dyaw + noise_yaw(rand_engine_));
    }
}

Eigen::MatrixXf TRNCore::bilateral_filter(const Eigen::MatrixXf& input) const
{
    // Reformat Eigen Matrix to OpenCV float matrix
    cv::Mat cv_input(input.rows(), input.cols(), CV_32FC1, const_cast<float*>(input.data()));

    // Bilateral filter cannot process NaNs directly.
    // We create a valid mask, temporarily replace NaNs with the mean value, and restore NaNs in output.
    cv::Mat mask = (cv_input == cv_input); // NaN check: NaN != NaN
    double mean_val = 0.0;
    
    cv::Scalar mean_scalar = cv::mean(cv_input, mask);
    mean_val = mean_scalar[0];

    cv::Mat cv_filled = cv_input.clone();
    cv_filled.setTo(mean_val, ~mask);

    cv::Mat cv_filtered;
    // Apply OpenCV high-speed bilateral filter
    cv::bilateralFilter(
        cv_filled, 
        cv_filtered, 
        config_.bilateral_d, 
        config_.bilateral_sigma_color, 
        config_.bilateral_sigma_space
    );

    Eigen::MatrixXf output(input.rows(), input.cols());
    std::memcpy(output.data(), cv_filtered.data, input.rows() * input.cols() * sizeof(float));

    // Restore NaNs for cell validity tracking
    for (int r = 0; r < input.rows(); ++r) {
        for (int c = 0; c < input.cols(); ++c) {
            if (std::isnan(input(r, c))) {
                output(r, c) = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }

    return output;
}

double TRNCore::compute_spatial_entropy(const Eigen::MatrixXf& grid) const
{
    std::vector<float> heights;
    heights.reserve(grid.size());

    float min_h = std::numeric_limits<float>::max();
    float max_h = std::numeric_limits<float>::lowest();

    for (int i = 0; i < grid.size(); ++i) {
        float val = grid.data()[i];
        if (std::isfinite(val)) {
            heights.push_back(val);
            min_h = std::min(min_h, val);
            max_h = std::max(max_h, val);
        }
    }

    if (heights.size() < 100 || min_h >= max_h) {
        return 0.0;
    }

    // Classify observed terrain heights into 50 histogram bins
    const int num_bins = 50;
    std::vector<double> hist(num_bins, 0.0);
    const double range = max_h - min_h;

    for (float h : heights) {
        int bin = static_cast<int>((h - min_h) / range * (num_bins - 1));
        bin = std::clamp(bin, 0, num_bins - 1);
        hist[bin] += 1.0;
    }

    // Compute Shannon Entropy
    double entropy = 0.0;
    const double total_samples = static_cast<double>(heights.size());
    for (double count : hist) {
        if (count > 0.0) {
            double p = count / total_samples;
            entropy -= p * std::log2(p);
        }
    }

    return entropy;
}

double TRNCore::evaluate_particle_likelihood(const Particle& p, const Eigen::MatrixXf& local_dem_filtered,
    const gtsam::Pose3& odom_prior, double& out_z_offset, double* out_residual_rms) const
{
    const int local_rows = local_dem_filtered.rows();
    const int local_cols = local_dem_filtered.cols();

    // The particle p represents the robot's base_footprint pose in the map frame (map->base).
    // The grid cells are aligned to the odom frame.
    // To transform an odom coordinate to the map frame using the particle's hypothesis,
    // we compute the implied map->odom transform: T_{map->odom} = T_{map->base} * (T_{odom->base})^-1
    
    gtsam::Pose2 map_to_base(p.x, p.y, p.yaw);
    gtsam::Pose2 odom_to_base(odom_prior.x(), odom_prior.y(), odom_prior.rotation().yaw());
    gtsam::Pose2 map_to_odom = map_to_base.compose(odom_to_base.inverse());

    const double cos_yaw = std::cos(map_to_odom.theta());
    const double sin_yaw = std::sin(map_to_odom.theta());
    const double tx = map_to_odom.x();
    const double ty = map_to_odom.y();

    // === SINGLE-PASS NCC (Normalized Cross-Correlation) ===
    // Compute running sums: ΣL, ΣG, ΣL², ΣG², ΣLG, N, and total_valid_local
    // in one traversal. NCC is invariant to both Z-offset and amplitude scaling.
    const bool use_robust_trim = (config_.robust_trim_fraction < 0.999);
    std::vector<double> cell_diffs;
    if (use_robust_trim) {
        cell_diffs.reserve(local_rows * local_cols);
    }
    double sum_L = 0.0, sum_G = 0.0;
    double sum_L2 = 0.0, sum_G2 = 0.0, sum_LG = 0.0;
    uint64_t valid_overlap_count = 0;
    uint64_t total_valid_local = 0;

    for (int r = 0; r < local_rows; ++r) {
        for (int c = 0; c < local_cols; ++c) {
            float local_height = local_dem_filtered(r, c);
            if (!std::isfinite(local_height)) continue;

            total_valid_local++;

            double u = local_origin_x_ + (c + 0.5) * local_res_;
            double v = local_origin_y_ + (r + 0.5) * local_res_;

            double gx = tx + u * cos_yaw - v * sin_yaw;
            double gy = ty + u * sin_yaw + v * cos_yaw;

            const double fc = (gx - global_origin_x_) / global_res_;
            const double fr = (gy - global_origin_y_) / global_res_;
            if (fc >= 0 && fr >= 0 && fc < global_dem_.cols() - 1 && fr < global_dem_.rows() - 1) {
                const int gc = static_cast<int>(std::floor(fc));
                const int gr = static_cast<int>(std::floor(fr));
                const double ax = fc - gc, ay = fr - gr;
                const double global_height =
                    (1-ax)*(1-ay)*global_dem_(gr,gc) + ax*(1-ay)*global_dem_(gr,gc+1) +
                    (1-ax)*ay*global_dem_(gr+1,gc) + ax*ay*global_dem_(gr+1,gc+1);
                if (std::isfinite(global_height)) {
                    double L = local_height;
                    double G = global_height;
                    sum_L  += L;
                    sum_G  += G;
                    sum_L2 += L * L;
                    sum_G2 += G * G;
                    sum_LG += L * G;
                    if (use_robust_trim) {
                        cell_diffs.push_back(G - L);
                    }
                    valid_overlap_count++;
                }
            }
        }
    }

    // Reject particles with insufficient grid overlap (defense criteria: < 50% of valid local cells or < 10 absolute cells)
    if (total_valid_local < 10) {
        return -1.0;
    }
    
    const uint64_t min_overlap = std::max(static_cast<uint64_t>(10), static_cast<uint64_t>(total_valid_local * 0.50));
    if (valid_overlap_count < min_overlap) {
        return -1.0;
    }

    const double N = static_cast<double>(valid_overlap_count);

    // Compute Z-offset and offset-adjusted residual (median-shifted trimmed RMS when robust_trim_fraction < 1.0)
    double local_mean = sum_L / N;
    double global_mean = sum_G / N;
    if (use_robust_trim && cell_diffs.size() >= 10) {
        const size_t mid = cell_diffs.size() / 2;
        std::nth_element(cell_diffs.begin(), cell_diffs.begin() + mid, cell_diffs.end());
        const double med_z = cell_diffs[mid];
        out_z_offset = med_z;
        if (out_residual_rms) {
            std::vector<double> abs_res;
            abs_res.reserve(cell_diffs.size());
            for (double d : cell_diffs) {
                abs_res.push_back(std::abs(d - med_z));
            }
            const double frac = std::max(0.50, std::min(1.0, config_.robust_trim_fraction));
            const size_t keep = std::max(static_cast<size_t>(10),
                                         static_cast<size_t>(std::floor(frac * static_cast<double>(abs_res.size()))));
            if (keep < abs_res.size()) {
                std::nth_element(abs_res.begin(), abs_res.begin() + keep, abs_res.end());
            }
            double sq_sum = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                sq_sum += abs_res[i] * abs_res[i];
            }
            *out_residual_rms = std::sqrt(sq_sum / static_cast<double>(keep));
        }
    } else {
        out_z_offset = global_mean - local_mean;

        // Compare the terrain shapes after fitting the one free vertical offset.
        // This keeps a height bias from masquerading as an XY mismatch.
        const double residual_variance = (sum_L2 + sum_G2 - 2.0 * sum_LG) / N
            - (local_mean - global_mean) * (local_mean - global_mean);
        if (out_residual_rms) {
            *out_residual_rms = std::sqrt(std::max(0.0, residual_variance));
        }
    }

    // Compute NCC analytically from running sums:
    // NCC = (N·ΣLG - ΣL·ΣG) / sqrt((N·ΣL² - (ΣL)²) · (N·ΣG² - (ΣG)²))
    double numerator   = N * sum_LG - sum_L * sum_G;
    double denom_L_sq  = N * sum_L2 - sum_L * sum_L;
    double denom_G_sq  = N * sum_G2 - sum_G * sum_G;

    // Guard against zero-variance patches (perfectly flat terrain)
    if (denom_L_sq < 1e-8 || denom_G_sq < 1e-8) {
        return 1e-12;
    }

    double ncc = numerator / std::sqrt(denom_L_sq * denom_G_sq);

    // NCC ∈ [-1, 1]. Map to likelihood ∈ [0, 1]:
    // score = (ncc + 1) / 2  →  perfect match = 1.0, anti-correlated = 0.0
    double score = std::max((ncc + 1.0) / 2.0, 1e-12);
    return score;
}

void TRNCore::systematic_resample()
{
    const int n = config_.num_particles;
    std::vector<double> cdf(n, 0.0);
    cdf[0] = particles_[0].weight;
    for (int i = 1; i < n; ++i) {
        cdf[i] = cdf[i - 1] + particles_[i].weight;
    }

    // Low-variance systematic resampling
    std::uniform_real_distribution<double> dist(0.0, 1.0 / static_cast<double>(n));
    const double start_val = dist(rand_engine_);

    std::vector<Particle> resampled;
    resampled.reserve(n);

    int idx = 0;
    for (int i = 0; i < n; ++i) {
        double target = start_val + static_cast<double>(i) / static_cast<double>(n);
        while (target > cdf[idx] && idx < n - 1) {
            idx++;
        }
        Particle p = particles_[idx];
        p.weight = 1.0 / static_cast<double>(n);
        resampled.push_back(p);
    }

    particles_ = std::move(resampled);
}

void TRNCore::inject_recovery_particles(const gtsam::Pose3& prior, double radius)
{
    const double px = prior.x();
    const double py = prior.y();
    const double pyaw = prior.rotation().yaw();

    std::normal_distribution<double> dist_x(px, radius * 0.5);
    std::normal_distribution<double> dist_y(py, radius * 0.5);
    std::normal_distribution<double> dist_yaw(pyaw, config_.motion_noise_yaw_frac * 5.0);

    // Inject 80% random recovery, keep 20% at current positions with small noise
    int n_inject = static_cast<int>(particles_.size() * 0.8);
    for (int i = 0; i < n_inject; ++i) {
        particles_[i].x = dist_x(rand_engine_);
        particles_[i].y = dist_y(rand_engine_);
        particles_[i].yaw = wrap_angle(dist_yaw(rand_engine_));
        particles_[i].weight = 1.0 / static_cast<double>(particles_.size());
    }
    std::normal_distribution<double> keep_noise(0.0, radius * 0.05);
    for (int i = n_inject; i < static_cast<int>(particles_.size()); ++i) {
        particles_[i].x += keep_noise(rand_engine_);
        particles_[i].y += keep_noise(rand_engine_);
        particles_[i].yaw = wrap_angle(particles_[i].yaw + keep_noise(rand_engine_));
        particles_[i].weight = 1.0 / static_cast<double>(particles_.size());
    }
}

bool TRNCore::execute_match_cycle(
    const gtsam::Pose3& odom_prior,
    const gtsam::Pose3& map_to_odom_current,
    gtsam::Pose3& out_pose,
    Eigen::Matrix<double, 6, 6>& out_covariance,
    double& match_quality)
{
    std::lock_guard<std::mutex> lock(mtx_);
    const auto t_cycle_start = std::chrono::steady_clock::now();
    static uint64_t next_eval_id = 0;
    match_quality = std::numeric_limits<double>::quiet_NaN();
    last_match_diagnostics_ = {};
    last_match_diagnostics_.eval_id = ++next_eval_id;
    last_match_diagnostics_.particle_count = config_.num_particles;
    if (observation_anchor_ready_) {
        last_match_diagnostics_.odom_delta_dist_m = std::hypot(
            odom_prior.x() - last_observation_x_,
            odom_prior.y() - last_observation_y_);
        last_match_diagnostics_.odom_delta_yaw_rad = std::abs(
            wrap_angle(odom_prior.rotation().yaw() - last_observation_yaw_));
    }

    auto add_reason = [&](uint32_t bit, const char* name) {
        if ((last_match_diagnostics_.reason_flags & bit) == 0u) {
            last_match_diagnostics_.reason_flags |= bit;
            last_match_diagnostics_.reason_labels.emplace_back(name);
        }
    };

    auto finish_diag = [&](bool ret) {
        // Mark multiple simultaneous failures strictly from individual failure bits
        const uint32_t indiv_mask = last_match_diagnostics_.reason_flags & ~trn_reason::MULTIPLE_SIMULTANEOUS_FAIL;
        if (indiv_mask != 0u && (indiv_mask & (indiv_mask - 1u)) != 0u) {
            add_reason(trn_reason::MULTIPLE_SIMULTANEOUS_FAIL, "multiple_simultaneous_failures");
        }
        const auto t_end = std::chrono::steady_clock::now();
        last_match_diagnostics_.update_duration_ms =
            std::chrono::duration<double, std::milli>(t_end - t_cycle_start).count();
        last_match_diagnostics_.correction_published = ret;
        return ret;
    };

    if (global_dem_.size() == 0 || !local_dem_ready_) {
        last_match_diagnostics_.outcome = TRNMatchOutcome::REJECTED_NO_DATA;
        add_reason(trn_reason::NO_DATA, "no_data");
        return finish_diag(false);
    }

    local_dem_ready_ = false;  // Consume each delivered grid at most once.

    // Successive rolling DEMs reuse most of the same LiDAR returns. Require
    // motion before treating one as another independent likelihood update.
    if (observation_anchor_ready_ &&
        std::hypot(odom_prior.x() - last_observation_x_, odom_prior.y() - last_observation_y_)
            < config_.min_observation_translation_m &&
        std::abs(wrap_angle(odom_prior.rotation().yaw() - last_observation_yaw_))
            < config_.min_observation_yaw_rad) {
        last_match_diagnostics_.outcome = TRNMatchOutcome::REJECTED_MOTION_GATE;
        add_reason(trn_reason::INSUFFICIENT_MOTION, "insufficient_motion");
        return finish_diag(false);
    }

    // Predict current map-frame coordinate prior
    gtsam::Pose3 map_prior = map_to_odom_current.compose(odom_prior);

    // Compute Shannon Entropy on raw composite grid
    double entropy = compute_spatial_entropy(latest_local_dem_);
    last_match_diagnostics_.entropy = entropy;
    if (entropy < config_.entropy_threshold) {
        last_match_diagnostics_.outcome = TRNMatchOutcome::REJECTED_LOW_ENTROPY;
        add_reason(trn_reason::LOW_TERRAIN_ENTROPY, "low_terrain_entropy");
        return finish_diag(false); // Flatten surface: abort matching cycle
    }

    // Flatness standard-deviation gate (config param was previously unused)
    double height_sum = 0.0, height_sq_sum = 0.0;
    int valid_cells = 0;
    for (int i = 0; i < latest_local_dem_.size(); ++i) {
        float val = latest_local_dem_.data()[i];
        if (std::isfinite(val)) {
            height_sum += val;
            height_sq_sum += val * val;
            valid_cells++;
        }
    }
    last_match_diagnostics_.num_finite_cells = valid_cells;
    if (valid_cells > 10) {
        double mean = height_sum / valid_cells;
        double std_dev = std::sqrt(std::max(0.0, height_sq_sum / valid_cells - mean * mean));
        last_match_diagnostics_.elevation_std_m = std_dev;
        if (std_dev < config_.flatness_std_threshold) {
            last_match_diagnostics_.outcome = TRNMatchOutcome::REJECTED_FLAT_TERRAIN;
            add_reason(trn_reason::FLAT_TERRAIN, "flat_terrain");
            return finish_diag(false); // Too flat: no texture for matching
        }
    }

    // Local DEM is now pre-smoothed by the DEM builder (Gaussian smoothing at build time).
    // No bilateral filter needed at match time — saves ~3x CPU per match cycle.
    const Eigen::MatrixXf& local_filtered = latest_local_dem_;

    const int n = config_.num_particles;
    
    // Cold-start initialization (first iteration)
    if (!is_initialized_ || particles_.empty()) {
        particles_.resize(n);
        double cold_start_radius = config_.initial_search_radius;
        std::normal_distribution<double> cold_x(map_prior.x(), cold_start_radius * 0.25);
        std::normal_distribution<double> cold_y(map_prior.y(), cold_start_radius * 0.25);
        std::normal_distribution<double> cold_yaw(map_prior.rotation().yaw(), 0.10);

        for (auto& p : particles_) {
            p.x = cold_x(rand_engine_);
            p.y = cold_y(rand_engine_);
            p.yaw = wrap_angle(cold_yaw(rand_engine_));
            p.weight = 1.0 / static_cast<double>(n);
        }
        is_initialized_ = true;
    }

    // Evaluate scores for active particles
    std::vector<double> log_weights(n, -std::numeric_limits<double>::infinity());
    std::vector<double> residuals(n, std::numeric_limits<double>::infinity());
    std::vector<double> correlations(n, -1.0);
    std::vector<double> z_offsets(n, 0.0);
    double max_score = 0.0;
    int max_ncc_idx = -1;
    double min_res = std::numeric_limits<double>::infinity();
    int min_res_idx = -1;
    double lw_min = std::numeric_limits<double>::infinity();
    double lw_max = -std::numeric_limits<double>::infinity();
    int valid_scores_count = 0;
    const double sigma = std::max(config_.terrain_residual_sigma_m, 1e-3);

    for (int i = 0; i < n; ++i) {
        double z_offset = 0.0;
        double residual = std::numeric_limits<double>::infinity();
        double correlation = evaluate_particle_likelihood(
            particles_[i], local_filtered, odom_prior, z_offset, &residual);
        if (correlation >= 0.0 && std::isfinite(residual)) {
            correlations[i] = correlation;
            residuals[i] = residual;
            z_offsets[i] = z_offset;
            if (correlation > max_score || max_ncc_idx < 0) {
                max_score = correlation;
                max_ncc_idx = i;
            }
            if (residual < min_res) {
                min_res = residual;
                min_res_idx = i;
            }
            // Gaussian residual likelihood; retain the prior particle weight.
            // Log space avoids underflow after many observations.
            log_weights[i] = std::log(std::max(particles_[i].weight, 1e-300))
                - 0.5 * (residual / sigma) * (residual / sigma);
            lw_min = std::min(lw_min, log_weights[i]);
            lw_max = std::max(lw_max, log_weights[i]);
            valid_scores_count++;
        }
    }

    match_quality = max_score;
    last_match_diagnostics_.valid_particle_count = valid_scores_count;
    last_match_diagnostics_.max_ncc = max_score;
    last_match_diagnostics_.max_ncc_idx = max_ncc_idx;
    last_match_diagnostics_.min_residual_idx = min_res_idx;
    if (valid_scores_count > 0) {
        last_match_diagnostics_.log_weight_min = lw_min;
        last_match_diagnostics_.log_weight_max = lw_max;
    }

    // Kidney / Lost recovery check
    if (valid_scores_count < static_cast<int>(n * 0.05)) {
        std::cerr << "TRN: Insufficient valid particle coverage! Triggering global kidnapping recovery." << std::endl;
        last_match_diagnostics_.outcome = TRNMatchOutcome::REJECTED_LOW_COVERAGE;
        add_reason(trn_reason::INSUFFICIENT_COVERAGE, "insufficient_coverage");
        last_match_diagnostics_.recovery_triggered = true;
        inject_recovery_particles(map_prior, config_.max_search_radius);
        return finish_diag(false);
    }

    // A corrupted local grid or a globally poor match must not poison the
    // posterior merely because its least-bad particle won the comparison.
    const double smallest_residual = *std::min_element(residuals.begin(), residuals.end());
    last_match_diagnostics_.residual_evaluated = true;
    last_match_diagnostics_.best_residual_m = smallest_residual;
    const bool best_ncc_fail = (max_score < config_.min_peak_quality);
    const bool best_res_fail = (smallest_residual > config_.max_match_residual_m);
    if (best_ncc_fail || best_res_fail) {
        if (best_ncc_fail) add_reason(trn_reason::PEAK_QUALITY_FAILURE, "peak_quality_failure");
        if (best_res_fail) add_reason(trn_reason::BEST_RESIDUAL_FAILURE, "best_residual_failure");
        last_match_diagnostics_.outcome = TRNMatchOutcome::REJECTED_QUALITY_OR_RESIDUAL;
        return finish_diag(false);
    }

    observation_anchor_ready_ = true;
    last_observation_x_ = odom_prior.x();
    last_observation_y_ = odom_prior.y();
    last_observation_yaw_ = odom_prior.rotation().yaw();

    std::vector<double> prior_weights(n, 0.0);
    for (int i = 0; i < n; ++i) {
        prior_weights[i] = particles_[i].weight;
    }

    const double max_log_weight = *std::max_element(log_weights.begin(), log_weights.end());
    double weight_sum = 0.0;
    for (double log_weight : log_weights) {
        if (std::isfinite(log_weight)) weight_sum += std::exp(log_weight - max_log_weight);
    }
    for (int i = 0; i < n; ++i) {
        particles_[i].weight = std::isfinite(log_weights[i])
            ? std::exp(log_weights[i] - max_log_weight) / weight_sum : 0.0;
    }
    const int best_index = static_cast<int>(std::max_element(
        particles_.begin(), particles_.end(),
        [](const Particle& a, const Particle& b) { return a.weight < b.weight; }) - particles_.begin());

    // Compute Effective Sample Size (ESS) to track degeneration
    double ess_denom = 0.0;
    for (const auto& p : particles_) {
        ess_denom += p.weight * p.weight;
    }
    double ess = 1.0 / ess_denom;
    double ess_ratio = ess / static_cast<double>(n);
    last_match_diagnostics_.ess_evaluated = true;
    last_match_diagnostics_.ess_ratio = ess_ratio;

    // Compute weighted mean pose before resampling or injecting recovery particles.
    double mean_x = 0.0;
    double mean_y = 0.0;
    double mean_z_offset = 0.0;
    double sin_yaw_sum = 0.0;
    double cos_yaw_sum = 0.0;

    for (int i = 0; i < n; ++i) {
        const auto& p = particles_[i];
        mean_x += p.weight * p.x;
        mean_y += p.weight * p.y;
        mean_z_offset += p.weight * z_offsets[i];
        sin_yaw_sum += p.weight * std::sin(p.yaw);
        cos_yaw_sum += p.weight * std::cos(p.yaw);
    }
    double mean_yaw = std::atan2(sin_yaw_sum, cos_yaw_sum);

    // A good single particle can coexist with an equally plausible distant
    // mode. A valid single mode puts most mass near its posterior center.
    double mode_mass = 0.0;
    const double mode_radius_sq = config_.mode_radius_m * config_.mode_radius_m;
    for (const auto& p : particles_) {
        const double dx = p.x - mean_x;
        const double dy = p.y - mean_y;
        if (dx * dx + dy * dy <= mode_radius_sq &&
            std::abs(wrap_angle(p.yaw - mean_yaw)) <= 0.25) {
            mode_mass += p.weight;
        }
    }
    last_match_diagnostics_.mode_mass_evaluated = true;
    last_match_diagnostics_.mode_mass = mode_mass;

    const bool mode_ok = correlations[best_index] >= config_.min_peak_quality &&
        residuals[best_index] <= config_.max_match_residual_m &&
        mode_mass >= config_.min_mode_mass;

    // Extended posterior structure diagnostics (read-only)
    last_match_diagnostics_.map_idx = best_index;
    last_match_diagnostics_.selected_residual_m = residuals[best_index];
    last_match_diagnostics_.selected_ncc = correlations[best_index];
    last_match_diagnostics_.mean_x = mean_x;
    last_match_diagnostics_.mean_y = mean_y;
    last_match_diagnostics_.mean_yaw = mean_yaw;
    last_match_diagnostics_.mean_z_offset = mean_z_offset;
    last_match_diagnostics_.map_x = particles_[best_index].x;
    last_match_diagnostics_.map_y = particles_[best_index].y;
    last_match_diagnostics_.map_yaw = particles_[best_index].yaw;

    // Dominant mode centered at MAP particle & second-best mode outside mode_radius_m
    // Track BOTH legacy overlapping diagnostics and Task 19 mutually exclusive partition (sum == 1.0).
    std::vector<int> mode_label(n, 0); // 0=unassigned, 1=dominant, 2=secondary
    double map_mode_mass = 0.0;
    double mx_sum = 0.0, my_sum = 0.0, ms_sum = 0.0, mc_sum = 0.0;
    int second_idx = -1;
    double second_w = -1.0;
    for (int i = 0; i < n; ++i) {
        const auto& p = particles_[i];
        const double dx = p.x - particles_[best_index].x;
        const double dy = p.y - particles_[best_index].y;
        const double d2 = dx * dx + dy * dy;
        if (d2 <= mode_radius_sq && std::abs(wrap_angle(p.yaw - particles_[best_index].yaw)) <= 0.25) {
            mode_label[i] = 1;
            map_mode_mass += p.weight;
            mx_sum += p.weight * p.x;
            my_sum += p.weight * p.y;
            ms_sum += p.weight * std::sin(p.yaw);
            mc_sum += p.weight * std::cos(p.yaw);
        } else if (d2 > mode_radius_sq && p.weight > second_w) {
            second_w = p.weight;
            second_idx = i;
        }
    }
    last_match_diagnostics_.mode_mass_at_map = map_mode_mass;
    last_match_diagnostics_.dom_mode_mass_excl = map_mode_mass;
    if (map_mode_mass > 1e-12) {
        last_match_diagnostics_.mode_x = mx_sum / map_mode_mass;
        last_match_diagnostics_.mode_y = my_sum / map_mode_mass;
        last_match_diagnostics_.mode_yaw = std::atan2(ms_sum, mc_sum);
    }
    if (second_idx >= 0) {
        double m2 = 0.0;
        double m2_excl = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto& p = particles_[i];
            const double dx = p.x - particles_[second_idx].x;
            const double dy = p.y - particles_[second_idx].y;
            if (dx * dx + dy * dy <= mode_radius_sq &&
                std::abs(wrap_angle(p.yaw - particles_[second_idx].yaw)) <= 0.25) {
                m2 += p.weight;
                if (mode_label[i] == 0) {
                    mode_label[i] = 2;
                    m2_excl += p.weight;
                }
            }
        }
        last_match_diagnostics_.second_mode_mass = m2;
        last_match_diagnostics_.sec_mode_mass_excl = m2_excl;
        last_match_diagnostics_.mode_separation_m = std::hypot(
            particles_[second_idx].x - particles_[best_index].x,
            particles_[second_idx].y - particles_[best_index].y);
    } else {
        last_match_diagnostics_.second_mode_mass = 0.0;
        last_match_diagnostics_.sec_mode_mass_excl = 0.0;
        last_match_diagnostics_.mode_separation_m = 0.0;
    }
    double unassigned = 0.0;
    for (int i = 0; i < n; ++i) {
        if (mode_label[i] == 0) unassigned += particles_[i].weight;
    }
    last_match_diagnostics_.unassigned_mode_mass = unassigned;

    // Evaluate terrain score directly at the actual published weighted mean pose
    {
        double z_mean_eval = 0.0;
        double res_mean_eval = std::numeric_limits<double>::quiet_NaN();
        const Particle mean_p{mean_x, mean_y, mean_yaw, 1.0};
        const double ncc_mean_eval = evaluate_particle_likelihood(
            mean_p, local_filtered, odom_prior, z_mean_eval, &res_mean_eval);
        if (ncc_mean_eval >= 0.0 && std::isfinite(res_mean_eval)) {
            last_match_diagnostics_.mean_pose_ncc = ncc_mean_eval;
            last_match_diagnostics_.mean_pose_residual_m = res_mean_eval;
        }
    }

    // Compute weighted covariance matrix on SE(2) + Z
    double var_x = 0.0;
    double var_y = 0.0;
    double var_yaw = 0.0;
    double var_z = 0.0;
    double cov_xy = 0.0;

    for (int i = 0; i < n; ++i) {
        const auto& p = particles_[i];
        double dx = p.x - mean_x;
        double dy = p.y - mean_y;
        double dyaw = wrap_angle(p.yaw - mean_yaw);
        double dz = z_offsets[i] - mean_z_offset;

        var_x += p.weight * dx * dx;
        var_y += p.weight * dy * dy;
        var_yaw += p.weight * dyaw * dyaw;
        var_z += p.weight * dz * dz;
        cov_xy += p.weight * dx * dy;
    }

    // Eigen-decomposition of planar weighted covariance C = [[var_x, cov_xy], [cov_xy, var_y]]
    const double tr = var_x + var_y;
    const double disc = std::sqrt(std::max(0.0, (var_x - var_y) * (var_x - var_y) + 4.0 * cov_xy * cov_xy));
    const double lam_major = 0.5 * (tr + disc);
    const double lam_minor = std::max(0.0, 0.5 * (tr - disc));
    const double aniso = lam_major / std::max(lam_minor, 1e-6);
    const double major_axis_deg = 0.5 * std::atan2(2.0 * cov_xy, var_x - var_y) * (180.0 / M_PI);
    last_match_diagnostics_.lam_major = lam_major;
    last_match_diagnostics_.lam_minor = lam_minor;
    last_match_diagnostics_.anisotropy = aniso;
    last_match_diagnostics_.major_axis_deg = major_axis_deg;

    // Reject elongated / ridge-ambiguous posteriors before resampling collapses the cloud.
    const bool sel_ncc_ok = (correlations[best_index] >= config_.min_peak_quality);
    const bool sel_res_ok = (residuals[best_index] <= config_.max_match_residual_m);
    const bool mass_ok = (mode_mass >= config_.min_mode_mass);
    const bool lam_ok = (config_.max_posterior_lambda_major <= 0.0 ||
                         lam_major <= config_.max_posterior_lambda_major);
    const bool aniso_ok = (config_.max_posterior_anisotropy <= 0.0 ||
                           aniso <= config_.max_posterior_anisotropy);
    // Read-only explicit failure flags (does NOT alter primary acceptance gate)
    if (!sel_ncc_ok) add_reason(trn_reason::SELECTED_PARTICLE_NCC_FAIL, "selected_particle_ncc_failure");
    if (!sel_res_ok) add_reason(trn_reason::SELECTED_PARTICLE_RES_FAIL, "selected_particle_residual_failure");
    if (!mass_ok) add_reason(trn_reason::MODE_MASS_FAILURE, "mode_mass_failure");
    if (!lam_ok) add_reason(trn_reason::MAJOR_EIGENVALUE_FAILURE, "major_covariance_eigenvalue_failure");
    if (!aniso_ok) add_reason(trn_reason::ANISOTROPY_FAILURE, "anisotropy_failure");
    if (std::isfinite(last_match_diagnostics_.mean_pose_residual_m) &&
        last_match_diagnostics_.mean_pose_residual_m > config_.max_match_residual_m) {
        add_reason(trn_reason::PUBLISHED_POSE_RES_FAIL, "published_pose_residual_failure");
    }
    if (std::isfinite(last_match_diagnostics_.mean_pose_ncc) &&
        last_match_diagnostics_.mean_pose_ncc < config_.min_peak_quality) {
        add_reason(trn_reason::PUBLISHED_POSE_NCC_FAIL, "published_pose_ncc_failure");
    }
    const bool unambiguous = mode_ok && lam_ok && aniso_ok;
    last_match_diagnostics_.outcome = unambiguous
        ? TRNMatchOutcome::ACCEPTED
        : TRNMatchOutcome::REJECTED_AMBIGUOUS_MODE;

    // Configure 6x6 Pose3 covariance matrix
    out_covariance.setZero();
    // Set planar orientation variances
    out_covariance(0, 0) = 1e-4; // Roll variance (tight planar constraint)
    out_covariance(1, 1) = 1e-4; // Pitch variance (tight planar constraint)
    out_covariance(2, 2) = std::max(var_yaw, 1e-4); // Yaw variance

    // Set planar position variances
    out_covariance(3, 3) = std::max(var_x, 0.04);
    out_covariance(4, 4) = std::max(var_y, 0.04);
    out_covariance(3, 4) = cov_xy;
    out_covariance(4, 3) = cov_xy;
    out_covariance(5, 5) = std::max(var_z, 0.04); // Vertical Z variance
    last_match_diagnostics_.cov_xx = out_covariance(3, 3);
    last_match_diagnostics_.cov_yy = out_covariance(4, 4);
    last_match_diagnostics_.cov_xy = cov_xy;
    last_match_diagnostics_.cov_yaw = out_covariance(2, 2);
    {
        const double px = out_covariance(3, 3), py = out_covariance(4, 4);
        const double pdisc = std::sqrt(std::max(0.0, (px - py) * (px - py) + 4.0 * cov_xy * cov_xy));
        last_match_diagnostics_.lam_major_pub = 0.5 * (px + py + pdisc);
        last_match_diagnostics_.lam_minor_pub = std::max(0.0, 0.5 * (px + py - pdisc));
        last_match_diagnostics_.anisotropy_pub =
            last_match_diagnostics_.lam_major_pub / std::max(last_match_diagnostics_.lam_minor_pub, 1e-6);
    }

    // Compute the output before resampling: z offsets belong to these particles.
    double absolute_z = odom_prior.z() + mean_z_offset;
    out_pose = gtsam::Pose3(gtsam::Rot3::Yaw(mean_yaw), gtsam::Point3(mean_x, mean_y, absolute_z));

    // Restore prior weights when an observation is rejected as ambiguous/anisotropic so
    // a 1D dune ridge cannot corrupt the persistent posterior or trigger premature resampling.
    if (!unambiguous) {
        for (int i = 0; i < n; ++i) {
            particles_[i].weight = prior_weights[i];
        }
        return finish_diag(false);
    }

    // Execute systematic resampling only on accepted, unambiguous observations
    if (ess_ratio < config_.ess_threshold) {
        last_match_diagnostics_.resampled = true;
        systematic_resample();

        // AMCL random recovery injection to prevent local convergence lock
        if (config_.amcl_random_fraction > 0.0) {
            int n_recovery = static_cast<int>(n * config_.amcl_random_fraction);
            std::normal_distribution<double> rec_x(map_prior.x(), config_.base_search_radius * 0.5);
            std::normal_distribution<double> rec_y(map_prior.y(), config_.base_search_radius * 0.5);
            std::normal_distribution<double> rec_yaw(map_prior.rotation().yaw(), 0.15);

            for (int i = 0; i < n_recovery; ++i) {
                int index = std::uniform_int_distribution<int>(0, n - 1)(rand_engine_);
                particles_[index].x = rec_x(rand_engine_);
                particles_[index].y = rec_y(rand_engine_);
                particles_[index].yaw = wrap_angle(rec_yaw(rand_engine_));
                particles_[index].weight = 1.0 / static_cast<double>(n);
            }
        }
    }

    return finish_diag(unambiguous);
}

void TRNCore::update_config(const TRNConfig& config)
{
    std::lock_guard<std::mutex> lock(mtx_);
    config_ = config;
}

std::vector<Particle> TRNCore::get_particles() const
{
    std::lock_guard<std::mutex> lock(mtx_);
    return particles_;
}

TRNMatchDiagnostics TRNCore::get_last_match_diagnostics() const
{
    std::lock_guard<std::mutex> lock(mtx_);
    return last_match_diagnostics_;
}

} // namespace ugv_trn
