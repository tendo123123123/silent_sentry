/**
 * @file trn_core.hpp
 * @brief High-performance, ROS-independent Terrain-Referenced Navigation (TRN) core.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#ifndef UGV_TRN__TRN_CORE_HPP_
#define UGV_TRN__TRN_CORE_HPP_

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <Eigen/Core>
#include <opencv2/core.hpp>

#include <vector>
#include <memory>
#include <mutex>
#include <limits>
#include <random>

namespace ugv_trn {

/**
 * @struct Particle
 * @brief Candidate state representation on the SE(2) planar manifold.
 */
struct Particle {
    double x;     ///< Position X in global map frame (meters)
    double y;     ///< Position Y in global map frame (meters)
    double yaw;   ///< Heading orientation in global map frame (radians)
    double weight; ///< Normalized likelihood weight [0.0, 1.0]
};

enum class TRNMatchOutcome {
    NOT_EVALUATED,
    ACCEPTED,
    REJECTED_NO_DATA,
    REJECTED_MOTION_GATE,
    REJECTED_LOW_ENTROPY,
    REJECTED_FLAT_TERRAIN,
    REJECTED_LOW_COVERAGE,
    REJECTED_QUALITY_OR_RESIDUAL,
    REJECTED_AMBIGUOUS_MODE
};

inline const char* trn_outcome_label(TRNMatchOutcome outcome) {
    switch (outcome) {
        case TRNMatchOutcome::NOT_EVALUATED:                return "not_evaluated";
        case TRNMatchOutcome::ACCEPTED:                     return "accepted";
        case TRNMatchOutcome::REJECTED_NO_DATA:             return "rejected_no_data";
        case TRNMatchOutcome::REJECTED_MOTION_GATE:         return "rejected_motion_gate";
        case TRNMatchOutcome::REJECTED_LOW_ENTROPY:         return "rejected_low_entropy";
        case TRNMatchOutcome::REJECTED_FLAT_TERRAIN:        return "rejected_flat_terrain";
        case TRNMatchOutcome::REJECTED_LOW_COVERAGE:        return "rejected_low_coverage";
        case TRNMatchOutcome::REJECTED_QUALITY_OR_RESIDUAL: return "rejected_quality_or_residual";
        case TRNMatchOutcome::REJECTED_AMBIGUOUS_MODE:      return "rejected_ambiguous_mode";
    }
    return "unknown";
}

struct TRNMatchDiagnostics {
    TRNMatchOutcome outcome = TRNMatchOutcome::NOT_EVALUATED;
    bool residual_evaluated = false;
    bool mode_mass_evaluated = false;
    bool ess_evaluated = false;
    double best_residual_m = std::numeric_limits<double>::quiet_NaN();
    double mode_mass = std::numeric_limits<double>::quiet_NaN();
    double ess_ratio = std::numeric_limits<double>::quiet_NaN();

    // Extended Task 17 structured diagnostics (read-only; no estimator behavior change)
    uint64_t eval_id = 0;
    int num_finite_cells = 0;
    double elevation_std_m = std::numeric_limits<double>::quiet_NaN();
    double entropy = std::numeric_limits<double>::quiet_NaN();
    double odom_delta_dist_m = std::numeric_limits<double>::quiet_NaN();
    double odom_delta_yaw_rad = std::numeric_limits<double>::quiet_NaN();
    int particle_count = 0;
    int valid_particle_count = 0;
    double max_ncc = std::numeric_limits<double>::quiet_NaN();
    int max_ncc_idx = -1;
    int min_residual_idx = -1;
    int map_idx = -1;
    double selected_residual_m = std::numeric_limits<double>::quiet_NaN();
    double selected_ncc = std::numeric_limits<double>::quiet_NaN();
    double log_weight_min = std::numeric_limits<double>::quiet_NaN();
    double log_weight_max = std::numeric_limits<double>::quiet_NaN();
    double mean_x = std::numeric_limits<double>::quiet_NaN();
    double mean_y = std::numeric_limits<double>::quiet_NaN();
    double mean_yaw = std::numeric_limits<double>::quiet_NaN();
    double mean_z_offset = std::numeric_limits<double>::quiet_NaN();
    double map_x = std::numeric_limits<double>::quiet_NaN();
    double map_y = std::numeric_limits<double>::quiet_NaN();
    double map_yaw = std::numeric_limits<double>::quiet_NaN();
    double mode_x = std::numeric_limits<double>::quiet_NaN();
    double mode_y = std::numeric_limits<double>::quiet_NaN();
    double mode_yaw = std::numeric_limits<double>::quiet_NaN();
    double mode_mass_at_map = std::numeric_limits<double>::quiet_NaN();
    double second_mode_mass = std::numeric_limits<double>::quiet_NaN();
    double mode_separation_m = std::numeric_limits<double>::quiet_NaN();
    // Task 19 mutually exclusive mode mass partition (sums to 1.0) & published-pose score
    double dom_mode_mass_excl = std::numeric_limits<double>::quiet_NaN();
    double sec_mode_mass_excl = std::numeric_limits<double>::quiet_NaN();
    double unassigned_mode_mass = std::numeric_limits<double>::quiet_NaN();
    double mean_pose_residual_m = std::numeric_limits<double>::quiet_NaN();
    double mean_pose_ncc = std::numeric_limits<double>::quiet_NaN();
    double lam_major_pub = std::numeric_limits<double>::quiet_NaN();
    double lam_minor_pub = std::numeric_limits<double>::quiet_NaN();
    double anisotropy_pub = std::numeric_limits<double>::quiet_NaN();
    double cov_xx = std::numeric_limits<double>::quiet_NaN();
    double cov_yy = std::numeric_limits<double>::quiet_NaN();
    double cov_xy = std::numeric_limits<double>::quiet_NaN();
    double cov_yaw = std::numeric_limits<double>::quiet_NaN();
    double lam_major = std::numeric_limits<double>::quiet_NaN();
    double lam_minor = std::numeric_limits<double>::quiet_NaN();
    double anisotropy = std::numeric_limits<double>::quiet_NaN();
    double major_axis_deg = std::numeric_limits<double>::quiet_NaN();
    bool resampled = false;
    bool recovery_triggered = false;
    bool correction_published = false;
    double update_duration_ms = std::numeric_limits<double>::quiet_NaN();

    // Task 22 P4: explicit multi-label failure reasons (read-only; preserves primary outcome)
    uint32_t reason_flags = 0u;
    std::vector<std::string> reason_labels;
};

// Bitmask constants for TRNMatchDiagnostics::reason_flags (Task 22 P4)
namespace trn_reason {
static constexpr uint32_t NONE                        = 0u;
static constexpr uint32_t NO_DATA                     = 1u << 0;
static constexpr uint32_t INSUFFICIENT_MOTION         = 1u << 1;
static constexpr uint32_t LOW_TERRAIN_ENTROPY         = 1u << 2;
static constexpr uint32_t FLAT_TERRAIN                = 1u << 3;
static constexpr uint32_t INSUFFICIENT_COVERAGE       = 1u << 4;
static constexpr uint32_t BEST_RESIDUAL_FAILURE       = 1u << 5;
static constexpr uint32_t PEAK_QUALITY_FAILURE        = 1u << 6;
static constexpr uint32_t SELECTED_PARTICLE_RES_FAIL  = 1u << 7;
static constexpr uint32_t SELECTED_PARTICLE_NCC_FAIL  = 1u << 8;
static constexpr uint32_t PUBLISHED_POSE_RES_FAIL     = 1u << 9;
static constexpr uint32_t PUBLISHED_POSE_NCC_FAIL     = 1u << 10;
static constexpr uint32_t MODE_MASS_FAILURE           = 1u << 11;
static constexpr uint32_t MAJOR_EIGENVALUE_FAILURE    = 1u << 12;
static constexpr uint32_t ANISOTROPY_FAILURE          = 1u << 13;
static constexpr uint32_t MULTIPLE_SIMULTANEOUS_FAIL  = 1u << 14;
}  // namespace trn_reason

/**
 * @struct TRNConfig
 * @brief Parameters governing the TRN particle filter.
 */
struct TRNConfig {
    bool global_dem_flip_y = false; ///< Input row zero is maximum map Y.
    int num_particles;             ///< Number of active particles (e.g., 800)
    double min_peak_quality;       ///< Minimum maximum likelihood score to accept match [0.0, 1.0]
    double flatness_std_threshold; ///< Standard deviation elevation floor to avoid flat matching (meters)
    double entropy_threshold;      ///< Local DEM spatial entropy threshold
    double ess_threshold;          ///< Effective Sample Size (ESS) ratio trigger for resampling

    double motion_noise_xy_frac;   ///< Translation stddev per sqrt(meter)
    double motion_noise_yaw_frac;  ///< Yaw stddev per sqrt(radian)
    double terrain_residual_sigma_m = 0.6; ///< Scale of offset-adjusted height residuals
    double max_match_residual_m = 0.9;     ///< Reject matches with no plausible terrain fit
    double robust_trim_fraction = 1.0;     ///< Fraction of lowest height residuals retained (<1.0 uses median-shifted trimmed RMS)
    double min_observation_translation_m = 0.5; ///< Independent horizontal motion between updates
    double min_observation_yaw_rad = 0.1;  ///< Independent heading change between updates
    double mode_radius_m = 3.0;           ///< Radius for posterior mode agreement
    double min_mode_mass = 0.55;          ///< Required weight near the best particle
    double max_posterior_lambda_major = 0.0; ///< Max allowed planar covariance major eigenvalue (m^2); 0 disables
    double max_posterior_anisotropy = 0.0;   ///< Max allowed lambda_major/lambda_minor ratio; 0 disables

    double base_search_radius;     ///< Nominal search boundary radius (meters)
    double max_search_radius;      ///< Maximum expanded search boundary (meters)
    double initial_search_radius;  ///< Search radius used during startup cold-start (meters)

    double bilateral_sigma_color;  ///< Bilateral filter sigma in elevation domain (meters)
    double bilateral_sigma_space;  ///< Bilateral filter sigma in spatial domain (pixels)
    int bilateral_d;               ///< Bilateral filter diameter (pixels)

    double amcl_random_fraction;   ///< AMCL style random recovery injection fraction per resample
};

/**
 * @class TRNCore
 * @brief Standard-compliant pure C++ engine computing Terrain-Referenced Monte Carlo Localization.
 * 
 * Computes global alignment on unstructured, sloped, or dune terrain. Incorporates 
 * high-performance Eigen and OpenCV pipelines to filter local grids and evaluate scores 
 * across particle sets, fully decoupled from ROS.
 */
class TRNCore {
public:
    /**
     * @brief Construct a new TRNCore object.
     * @param config Analytical settings of the filter.
     */
    explicit TRNCore(const TRNConfig& config);

    /**
     * @brief Default Destructor.
     */
    ~TRNCore() = default;

    /**
     * @brief Load the global reference height grid.
     * @param filepath Path to global DEM binary/CSV file.
     * @param resolution Grid spacing (meters per pixel).
     * @param origin_x Map X-origin of bottom-left corner of the DEM (meters).
     * @param origin_y Map Y-origin of bottom-left corner of the DEM (meters).
     */
    bool load_global_dem(const std::string& filepath, double resolution, double origin_x, double origin_y);

    /**
     * @brief Update the latest local DEM scan.
     * @param local_grid 2D height map scan. NaNs represent unobserved/invalid cells.
     * @param resolution Grid spacing (meters per pixel).
     * @param origin_x Local scan X-origin in sensor-centered frame (meters).
     * @param origin_y Local scan Y-origin in sensor-centered frame (meters).
     */
    void update_local_dem(const Eigen::MatrixXf& local_grid, double resolution, double origin_x, double origin_y);

    /**
     * @brief Propagate the particle cloud using local wheel-inertial dead-reckoning deltas.
     * @param dx Displacement delta along local X-axis (meters).
     * @param dy Displacement delta along local Y-axis (meters).
     * @param dyaw Yaw angle rotation delta (radians).
     * 
     * Applies a non-linear motion model on the SE(2) tangent space with Gaussian noise:
     * \f[
     *   x_k^{(t+1)} = x_k^{(t)} + dx \cos(\theta_k^{(t)}) - dy \sin(\theta_k^{(t)}) + w_x
     * \f]
     */
    void propagate_particles(double local_dx, double local_dy, double dyaw);

    /**
     * @brief Perform high-fidelity bilateral filtering to smooth local height scanning noise.
     * @param input Raw height matrix.
     * @return Eigen::MatrixXf Filtered grid.
     * 
     * Preserves sharp topographical ridges while eliminating high-frequency LiDAR measurement noise:
     * \f[
     *   I^{\text{filtered}}(\mathbf{x}) = \frac{1}{W_p} \sum_{\mathbf{y}} I(\mathbf{y}) g_s(\|\mathbf{x}-\mathbf{y}\|) g_c(|I(\mathbf{x})-I(\mathbf{y})|)
     * \f]
     */
    Eigen::MatrixXf bilateral_filter(const Eigen::MatrixXf& input) const;

    /**
     * @brief Compute the spatial entropy of a height grid.
     * @param grid 2D height matrix.
     * @return double Calculated Shannon entropy.
     * 
     * Checks if the scanned terrain possesses enough structural texture to warrant matching:
     * \f[
     *   H = -\sum_{i} p_i \log_2(p_i)
     * \f]
     */
    double compute_spatial_entropy(const Eigen::MatrixXf& grid) const;

    /**
     * @brief Runs the complete matching, likelihood evaluation, and resampling loop.
     * @param odom_prior Current robot pose prediction (odom frame coordinate).
     * @param map_to_odom_current Current estimate of the map->odom coordinate transform.
     * @param out_pose Fused global pose output (map frame).
     * @param out_covariance 6x6 uncertainty covariance of the global pose estimate.
     * @param match_quality Highest particle likelihood score achieved in this epoch.
     * @return bool True if a valid high-confidence global match was acquired; false if skipped.
     */
    bool execute_match_cycle(
        const gtsam::Pose3& odom_prior,
        const gtsam::Pose3& map_to_odom_current,
        gtsam::Pose3& out_pose,
        Eigen::Matrix<double, 6, 6>& out_covariance,
        double& match_quality
    );

    /**
     * @brief Thread-safe configuration update.
     */
    void update_config(const TRNConfig& config);

    /**
     * @brief Retrieve copy of active particles (for visualization/diagnostics).
     */
    std::vector<Particle> get_particles() const;
    TRNMatchDiagnostics get_last_match_diagnostics() const;

private:
    friend class TRNCoreTestPeer;
    /**
     * @brief Compute the normalized cross-correlation terrain score of a particle.
     */
    double evaluate_particle_likelihood(const Particle& p, const Eigen::MatrixXf& local_dem_filtered,
        const gtsam::Pose3& odom_prior, double& out_z_offset, double* out_residual_rms = nullptr) const;

    /**
     * @brief Perform systematic resampling of the particles.
     * 
     * Re-samples particles proportionally to their normalized weights using a single random trigger:
     * \f[
     *   U_k = \frac{r + k - 1}{N}, \quad r \sim \mathcal{U}(0, 1)
     * \f]
     */
    void systematic_resample();

    /**
     * @brief Inject random recovery particles near the prior (AMCL style) to handle kidnapping.
     */
    void inject_recovery_particles(const gtsam::Pose3& prior, double radius);

    TRNConfig config_;                       ///< Analytical settings
    mutable std::mutex mtx_;                 ///< Thread-safety guard

    std::vector<Particle> particles_;        ///< Active particle set
    bool is_initialized_;                    ///< Solver warm-start flag

    // Digital Elevation Models (DEMs)
    Eigen::MatrixXf global_dem_;             ///< Global offline elevation map
    double global_res_;                      ///< Resolution of global DEM (m/px)
    double global_origin_x_;                 ///< Origin X of global DEM (m)
    double global_origin_y_;                 ///< Origin Y of global DEM (m)

    Eigen::MatrixXf latest_local_dem_;       ///< Scan-centered local elevation map
    double local_res_;                       ///< Resolution of local DEM (m/px)
    double local_origin_x_;                  ///< Origin X of local DEM (m)
    double local_origin_y_;                  ///< Origin Y of local DEM (m)
    bool local_dem_ready_;                   ///< Flag tracking active local scanning
    bool observation_anchor_ready_ = false;
    TRNMatchDiagnostics last_match_diagnostics_;
    double last_observation_x_ = 0.0;
    double last_observation_y_ = 0.0;
    double last_observation_yaw_ = 0.0;

    // Random Number Engine
    mutable std::mt19937 rand_engine_;       ///< Deterministic pseudorandom engine
};

} // namespace ugv_trn

#endif // UGV_TRN__TRN_CORE_HPP_
