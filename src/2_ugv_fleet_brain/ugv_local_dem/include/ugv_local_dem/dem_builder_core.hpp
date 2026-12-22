/**
 * @file dem_builder_core.hpp
 * @brief High-performance, ROS-independent rolling local Digital Elevation Model (DEM) builder core.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#ifndef UGV_LOCAL_DEM__DEM_BUILDER_CORE_HPP_
#define UGV_LOCAL_DEM__DEM_BUILDER_CORE_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>
#include <deque>
#include <unordered_map>
#include <memory>
#include <mutex>

namespace ugv_local_dem {

/**
 * @struct DEMBuilderConfig
 * @brief Parameters governing local DEM generation.
 */
struct DEMBuilderConfig {
    double grid_resolution;          ///< Size of each cell (meters, e.g., 1.0)
    double grid_size_x;              ///< Width of local grid (meters, e.g., 20.0)
    double grid_size_y;              ///< Height of local grid (meters, e.g., 20.0)
    
    double deskew_scan_period;       ///< LiDAR spin period (seconds, e.g., 0.1 for 10Hz)
    bool deskew_clockwise;           ///< Clockwise scan direction flag
    double rolling_submap_distance;  ///< Maximum horizontal travel distance for old chunk pruning (meters)
    double submap_spatial_bin_size;  ///< Size of indexing spatial hash bins (meters)
    double uamc_drift_variance;      ///< Drift variance for Uncertainty-Aware Motion Correction weights
    
    double ground_height_min;        ///< Floor for ground filtering relative to chassis (meters)
    double ground_height_max;        ///< Ceiling for ground filtering relative to chassis (meters)
    double obstacle_height_threshold; ///< Delta threshold to reject steep obstacle spikes (meters)
    double ransac_distance_threshold; ///< Max normal distance for RANSAC ground model inliers (meters)
    int ransac_iterations;           ///< Maximum RANSAC trials per scan
    int min_points_per_cell;         ///< Minimum point count to mark grid cell observed

    double min_range;                ///< Inner lidar blind range (meters)
    double max_range;                ///< Outer active range limit (meters)
    double spawn_elevation;          ///< Metric elevation offset at spawn
    size_t max_submap_chunks = 200;  ///< Hard ceiling on retained chunks (prevents unbounded stationary growth)
    bool track_provenance = false;   ///< Optional read-only per-cell provenance accounting (disabled by default)
    bool height_gate_after_gravity = false; ///< Task 22 P1: apply ground height gate in gravity-aligned frame
};

/**
 * @struct CellProvenanceSummary
 * @brief Read-only provenance statistics for one published LocalDEM grid.
 *
 * Task 22 P2 mutually exclusive cell categories:
 *   - new_only:          direct splat support strictly from scans with scan_id > last_published_scan_id
 *   - mixed:             direct splat support from BOTH new and historical scans
 *   - retained_only:     direct splat support strictly from historical scans (scan_id <= last_published_scan_id)
 *   - filled_morph:      filled from neighbors by morph_close (no direct splat support)
 *   - unobserved:        NaN (includes rejected_obstacle_cells, counted separately too)
 */
struct CellProvenanceSummary {
    uint64_t scan_id_latest = 0;
    uint64_t last_published_scan_id = 0;
    int total_cells = 0;
    int newly_observed_cells = 0;   ///< Legacy alias: new_only + mixed
    int new_only_cells = 0;
    int mixed_cells = 0;
    int retained_cells = 0;         ///< retained_only
    int filled_morph_cells = 0;
    int rejected_obstacle_cells = 0;
    int unobserved_cells = 0;
    double mean_cell_age_scans = 0.0;
    double p50_cell_age_scans = 0.0;
    double p95_cell_age_scans = 0.0;
    double max_cell_age_scans = 0.0;
    double mean_cell_age_s = 0.0;
    double max_cell_age_s = 0.0;
    double reuse_fraction = 0.0;              ///< (retained_only + filled_morph) / valid_fin (legacy definition)
    double retained_only_fraction = 0.0;      ///< retained_only / valid_fin
    double mixed_fraction = 0.0;              ///< mixed / valid_fin
    double weighted_historical_frac = 0.0;    ///< hist_splat_weight / (hist_splat_weight + new_splat_weight)
    double mean_unique_scans_per_cell = 0.0;  ///< Count of unique scan_ids contributing to each cell (exact iff unique_scans_exact)
    double max_unique_scans_per_cell = 0.0;
    bool unique_scan_overflow = false;        ///< True if >256 unique scan IDs appeared in one ROI
    bool unique_scans_exact = true;           ///< False when capacity overflow prevented exact unique-scan counting
    int overflow_unique_scan_count = 0;       ///< Number of distinct scan IDs beyond the 256-bit capacity
    size_t chunk_count = 0;                   ///< Total retained submap chunks at build_dem() time
    bool chunk_limit_hit = false;             ///< True if chunk_count >= max_submap_chunks
    double retained_travel_span_m = 0.0;      ///< Travel distance span between oldest and newest retained chunk
    double mean_source_scans_per_cell = 0.0;  ///< Legacy voxel-point hit count (NOT unique scans)
    double oldest_scan_stamp_s = 0.0;
    double newest_scan_stamp_s = 0.0;
    double representative_scan_stamp_s = 0.0; ///< Weighted mean contributing scan timestamp
    std::vector<uint8_t> cell_tag; ///< 0=unobserved, 1=new_only, 2=retained_only, 3=filled_morph, 4=mixed
};

/**
 * @struct SubmapChunk
 * @brief Aligned and weighted point-cloud chunk.
 */
struct SubmapChunk {
    Eigen::MatrixXf points;          ///< (N, 3) coordinates in map/odom frame
    Eigen::VectorXf weights;         ///< (N, 1) confidence weights [0.0, 1.0]
    uint64_t scan_id = 0;            ///< Monotonic scan observation identifier
    double scan_stamp_s = -1.0;      ///< Source acquisition timestamp (seconds, -1 if unavailable)
};

/**
 * @class DEMBuilderCore
 * @brief Core geometry and linear algebra engine for generating local digital elevation maps.
 * 
 * Fully decoupled from ROS. Implements fast OpenMP-parallelized point filters,
 * azimuth-based scan deskewing, RANSAC-driven terrain plane segmentation, and spatial hash binning.
 */
class DEMBuilderCore {
public:
    /**
     * @brief Construct a new DEMBuilderCore object.
     * @param config Analytical settings of the pipeline.
     */
    explicit DEMBuilderCore(const DEMBuilderConfig& config);

    /**
     * @brief Default Destructor.
     */
    ~DEMBuilderCore() = default;

    /**
     * @brief Update chassis orientation from gravity vector estimators.
     * @param roll Pitch alignment orientation (radians)
     * @param pitch Pitch alignment orientation (radians)
     */
    void update_imu_orientation(double roll, double pitch);

    /**
     * @brief Update chassis-frame translational and rotational velocities.
     * @param linear Body-frame velocity vector (m/s)
     * @param angular Body-frame rotational velocity vector (rad/s)
     */
    void update_body_velocity(const Eigen::Vector3f& linear, const Eigen::Vector3f& angular);

    /**
     * @brief Current count of retained rolling submap chunks (thread-safe).
     */
    size_t submap_chunk_count() const;

    /**
     * @brief Read-only provenance summary from the latest build_dem() call (when track_provenance=true).
     */
    CellProvenanceSummary get_last_provenance_summary() const;

    /**
     * @brief Queue a raw 3D scan points array for background processing.
     * @param points Matrix of (N, 3) raw point coordinates in LiDAR sensor frame.
     */
    void enqueue_cloud(const Eigen::MatrixXf& points);

    /**
     * @brief Feed, align, filter, and register a ground-detected cloud chunk into spatial bins.
     * @param points_base Raw cloud converted to base vehicle body frame.
     * @param sensor_origin Body-frame LiDAR physical translation vector.
     * @param robot_pose_odom Active robot metric pose in local odometry frame.
     * @param odom_travel Cumulative forward distance traversed (meters).
     * @return bool True if the chunk was successfully registered; false if skipped/invalid.
     */
    bool accumulate_ground_cloud(
        const Eigen::MatrixXf& points_base,
        const Eigen::Vector3f& sensor_origin,
        const Eigen::Vector3f& robot_pose_odom,
        double odom_travel,
        double robot_elevation = 0.0,
        double scan_stamp_s = -1.0
    );

    /**
     * @brief Reset internal travel and chunk buffers (e.g. on lifecycle reactivation).
     */
    void reset_state();

    /**
     * @brief Acquisition timestamp window of chunks contributing to the latest build_dem().
     */
    bool get_last_acquisition_window(double& oldest_s, double& newest_s, double& representative_s) const;

    /**
     * @brief Retrieve, rasterize, smooth, and export the rolling local elevation map.
     * @param robot_pose_odom Active robot metric pose in local odometry frame.
     * @param out_grid Dense 2D output grid representing elevation heights.
     * @param out_origin_x Calculated grid minimum-X global coordinate (meters).
     * @param out_origin_y Calculated grid minimum-Y global coordinate (meters).
     * @return bool True if a valid local DEM map was built; false if empty or incomplete.
     */
    bool build_dem(
        const Eigen::Vector3f& robot_pose_odom,
        Eigen::MatrixXf& out_grid,
        double& out_origin_x,
        double& out_origin_y
    );

    /**
     * @brief Perform spatial closing morphology on the elevation grid.
     */
    Eigen::MatrixXf morph_close(const Eigen::MatrixXf& grid, int iterations = 3) const;

    /**
     * @brief Scan and clear grid cells corresponding to sharp non-negotiable cliff obstacle spikes.
     */
    Eigen::MatrixXf reject_obstacle_cells(const Eigen::MatrixXf& grid) const;

    /**
     * @brief Apply lightweight NaN-aware Gaussian smoothing to reduce LiDAR measurement noise.
     * @param grid Input elevation grid (NaNs mark unobserved cells).
     * @param iterations Number of smoothing passes (1 = light, 2 = medium).
     * @return Eigen::MatrixXf Smoothed grid with NaN cells preserved.
     */
    Eigen::MatrixXf gaussian_smooth(const Eigen::MatrixXf& grid, int iterations = 1) const;

    /**
     * @brief Thread-safe configuration update.
     */
    void update_config(const DEMBuilderConfig& config);

private:
    friend class DEMBuilderCoreTestPeer;
    /**
     * @brief Mask out points striking the vehicle's body structures (chassis, deck, mast, flanges).
     */
    Eigen::MatrixXf filter_self_hits(const Eigen::MatrixXf& points, std::vector<int>& valid_indices) const;

    /**
     * @brief Interpolate relative timestamp offset [0, scan_period] based on point azimuth.
     */
    Eigen::VectorXf compute_relative_scan_times(const Eigen::MatrixXf& points, const Eigen::Vector3f& sensor_origin) const;

    /**
     * @brief Generate dynamic weights based on uncertainty propagation decay.
     */
    Eigen::VectorXf compute_uamc_weights(const Eigen::VectorXf& rel_times) const;

    /**
     * @brief Apply a continuous-time rigid transform to eliminate LiDAR motion distortion.
     */
    Eigen::MatrixXf deskew_points(
        const Eigen::MatrixXf& points,
        const Eigen::Vector3f& sensor_origin,
        const Eigen::VectorXf& rel_times
    ) const;

    /**
     * @brief Re-project points into gravity-aligned frame using IMU roll and pitch.
     */
    Eigen::MatrixXf gravity_align_points(const Eigen::MatrixXf& points) const;

    /**
     * @brief Extract ground inliers using 3-Point RANSAC.
     */
    Eigen::MatrixXf segment_ground(const Eigen::MatrixXf& points, std::vector<bool>& out_mask) const;

    /**
     * @brief Index ground points into spatial hash bins.
     */
    void index_submap_chunk(double travel, const Eigen::MatrixXf& points_odom, const Eigen::VectorXf& weights, double scan_stamp_s = -1.0);

    /**
     * @brief Discard old submap chunks beyond horizontal rolling boundary distance.
     */
    void prune_submap_chunks(double travel);

    // Spatial Hashing types
    typedef std::pair<int, int> BinKey;
    struct BinKeyHash {
        std::size_t operator()(const BinKey& k) const {
            return (std::hash<int>()(k.first) ^ (std::hash<int>()(k.second) << 1));
        }
    };

    DEMBuilderConfig config_;                  ///< Settings
    mutable std::mutex mtx_;                   ///< Mutex thread-safety guard

    // Internal Motion States
    double imu_roll_;                          ///< Roll angle (radians)
    double imu_pitch_;                         ///< Pitch angle (radians)
    Eigen::Vector3f body_linear_vel_;          ///< Translation velocity (m/s)
    Eigen::Vector3f body_angular_vel_;         ///< Rotation velocity (rad/s)

    // Queued pending raw scans
    std::deque<Eigen::MatrixXf> pending_clouds_; ///< Scan deque

    // Rolling Submap Buffers
    uint64_t next_chunk_id_;                   ///< Global counter of chunk IDs
    uint64_t next_scan_id_ = 0;                ///< Monotonic scan identifier for optional provenance tracking
    uint64_t last_published_scan_id_ = 0;      ///< Highest scan_id present at the previous build_dem() call
    CellProvenanceSummary last_provenance_;    ///< Read-only provenance summary from last build_dem()
    double last_acq_oldest_s_ = -1.0;
    double last_acq_newest_s_ = -1.0;
    double last_acq_repr_s_ = -1.0;
    double cumulative_travel_;                 ///< Track total odometric movement
    Eigen::Vector2f last_chunk_pose_xy_;       ///< Tracks increments
    bool last_chunk_pose_initialized_;         ///< Flag

    std::deque<std::pair<double, uint64_t>> submap_chunks_; ///< Queue tracking chunk age: (travel, chunk_id)
    std::unordered_map<uint64_t, std::vector<BinKey>> chunk_bin_keys_; ///< Map: chunk_id -> list of bin keys it resides in
    
    // Hash map for spatial bins: BinKey -> Map of (chunk_id -> chunk data)
    std::unordered_map<BinKey, std::unordered_map<uint64_t, SubmapChunk>, BinKeyHash> submap_spatial_bins_;
};

} // namespace ugv_local_dem

#endif // UGV_LOCAL_DEM__DEM_BUILDER_CORE_HPP_
