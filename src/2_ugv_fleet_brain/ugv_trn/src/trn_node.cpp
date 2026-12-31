/**
 * @file trn_node.cpp
 * @brief ROS 2 Lifecycle Node wrapping the TRN core implementation.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#include "ugv_trn/trn_node.hpp"

#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <lifecycle_msgs/msg/state.hpp>

#include <chrono>

namespace ugv_trn {

TRNNode::TRNNode(const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode("trn_node", options),
      last_odom_time_(0.0),
      last_odom_x_(0.0),
      last_odom_y_(0.0),
      last_odom_yaw_(0.0),
      odom_initialized_(false),
      map_frame_("map"),
      odom_frame_("odom"),
      base_frame_("base_footprint")
{
    // Declare Configuration Parameters with defaults
    this->declare_parameter<bool>("global_dem_flip_y", false);
    this->declare_parameter<int>("num_particles", 800);
    this->declare_parameter<double>("min_peak_quality", 0.40);
    this->declare_parameter<double>("flatness_std_threshold", 0.05);
    this->declare_parameter<double>("entropy_threshold", 1.8);
    this->declare_parameter<double>("ess_threshold", 0.40);
    this->declare_parameter<double>("motion_noise_xy_frac", 0.15);
    this->declare_parameter<double>("motion_noise_yaw_frac", 0.05);
    this->declare_parameter<double>("terrain_residual_sigma_m", 0.6);
    this->declare_parameter<double>("max_match_residual_m", 0.9);
    this->declare_parameter<double>("robust_trim_fraction", 1.0);
    this->declare_parameter<double>("min_observation_translation_m", 0.5);
    this->declare_parameter<double>("min_observation_yaw_rad", 0.1);
    this->declare_parameter<double>("mode_radius_m", 3.0);
    this->declare_parameter<double>("min_mode_mass", 0.55);
    this->declare_parameter<double>("max_posterior_lambda_major", 0.0);
    this->declare_parameter<double>("max_posterior_anisotropy", 0.0);

    this->declare_parameter<double>("base_search_radius", 15.0);
    this->declare_parameter<double>("max_search_radius", 30.0);
    this->declare_parameter<double>("initial_search_radius", 15.0);

    this->declare_parameter<double>("bilateral_sigma_color", 15.0);
    this->declare_parameter<double>("bilateral_sigma_space", 75.0);
    this->declare_parameter<int>("bilateral_d", 9);

    this->declare_parameter<double>("amcl_random_fraction", 0.10);

    this->declare_parameter<std::string>("global_dem_path", "");
    this->declare_parameter<double>("global_dem_res", 1.0);
    this->declare_parameter<double>("global_dem_origin_x", 0.0);
    this->declare_parameter<double>("global_dem_origin_y", 0.0);

    this->declare_parameter<std::string>("map_frame", "map");
    this->declare_parameter<std::string>("odom_frame", "odom");
    this->declare_parameter<std::string>("base_frame", "base_footprint");
    this->declare_parameter<bool>("publish_diagnostics", false);
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
TRNNode::on_configure(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "TRNNode [on_configure]: Parsing configuration parameters.");

    // Retrieve Parameters
    TRNConfig config;
    this->get_parameter("global_dem_flip_y", config.global_dem_flip_y);
    this->get_parameter("num_particles", config.num_particles);
    this->get_parameter("min_peak_quality", config.min_peak_quality);
    this->get_parameter("flatness_std_threshold", config.flatness_std_threshold);
    this->get_parameter("entropy_threshold", config.entropy_threshold);
    this->get_parameter("ess_threshold", config.ess_threshold);
    this->get_parameter("motion_noise_xy_frac", config.motion_noise_xy_frac);
    this->get_parameter("motion_noise_yaw_frac", config.motion_noise_yaw_frac);
    this->get_parameter("terrain_residual_sigma_m", config.terrain_residual_sigma_m);
    this->get_parameter("max_match_residual_m", config.max_match_residual_m);
    this->get_parameter("robust_trim_fraction", config.robust_trim_fraction);
    this->get_parameter("min_observation_translation_m", config.min_observation_translation_m);
    this->get_parameter("min_observation_yaw_rad", config.min_observation_yaw_rad);
    this->get_parameter("mode_radius_m", config.mode_radius_m);
    this->get_parameter("min_mode_mass", config.min_mode_mass);
    this->get_parameter("max_posterior_lambda_major", config.max_posterior_lambda_major);
    this->get_parameter("max_posterior_anisotropy", config.max_posterior_anisotropy);
    this->get_parameter("base_search_radius", config.base_search_radius);
    this->get_parameter("max_search_radius", config.max_search_radius);
    this->get_parameter("initial_search_radius", config.initial_search_radius);
    this->get_parameter("bilateral_sigma_color", config.bilateral_sigma_color);
    this->get_parameter("bilateral_sigma_space", config.bilateral_sigma_space);
    this->get_parameter("bilateral_d", config.bilateral_d);
    this->get_parameter("amcl_random_fraction", config.amcl_random_fraction);

    std::string global_dem_path;
    double global_dem_res = 1.0;
    double global_dem_origin_x = 0.0;
    double global_dem_origin_y = 0.0;

    this->get_parameter("global_dem_path", global_dem_path);
    this->get_parameter("global_dem_res", global_dem_res);
    this->get_parameter("global_dem_origin_x", global_dem_origin_x);
    this->get_parameter("global_dem_origin_y", global_dem_origin_y);

    this->get_parameter("map_frame", map_frame_);
    this->get_parameter("odom_frame", odom_frame_);
    this->get_parameter("base_frame", base_frame_);
    this->get_parameter("publish_diagnostics", publish_diagnostics_);

    // Create math engine (Layer 2)
    trn_core_ = std::make_unique<TRNCore>(config);

    // Load Offline Global DEM Reference
    if (!trn_core_->load_global_dem(global_dem_path, global_dem_res, global_dem_origin_x, global_dem_origin_y)) {
        RCLCPP_ERROR(get_logger(), "TRNNode [on_configure]: FAILED to load Global DEM reference! Node configuration failed.");
        return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::FAILURE;
    }

    // Setup Publishers
    correction_pub_ = this->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/trn/global_correction", 10);
    quality_pub_ = this->create_publisher<std_msgs::msg::Float64>("/trn/match_quality", 10);
    if (publish_diagnostics_) {
        eval_diag_pub_ = this->create_publisher<std_msgs::msg::String>("/trn/eval_diag", 20);
    }

    // Setup TF Listener
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);

    RCLCPP_INFO(get_logger(), "TRNNode [on_configure]: Successfully configured.");
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
TRNNode::on_activate(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "TRNNode [on_activate]: Activating node communication.");

    odom_initialized_ = false;
    last_odom_time_ = 0.0;
    last_odom_x_ = 0.0;
    last_odom_y_ = 0.0;
    last_odom_yaw_ = 0.0;

    // Activate lifecycle publishers
    correction_pub_->on_activate();
    quality_pub_->on_activate();
    if (eval_diag_pub_) {
        eval_diag_pub_->on_activate();
    }

    // Setup Topic Subscribers
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "/odometry/filtered", 10, std::bind(&TRNNode::odom_callback, this, std::placeholders::_1)
    );

    local_dem_sub_ = this->create_subscription<silent_sentry_interfaces::msg::LocalDEM>(
        "/elevation_map/local_dem", 10, std::bind(&TRNNode::local_dem_callback, this, std::placeholders::_1)
    );

    // Setup low-frequency 3Hz matching cycle timer
    match_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(333), std::bind(&TRNNode::match_timer_callback, this)
    );

    RCLCPP_INFO(get_logger(), "TRNNode [on_activate]: Successfully activated. Subscribers registered.");
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
TRNNode::on_deactivate(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "TRNNode [on_deactivate]: Deactivating subscriptions and publishers.");

    // Tear down subscribers
    odom_sub_.reset();
    local_dem_sub_.reset();

    // Tear down timers
    match_timer_.reset();

    // Deactivate publishers
    correction_pub_->on_deactivate();
    quality_pub_->on_deactivate();
    if (eval_diag_pub_) {
        eval_diag_pub_->on_deactivate();
    }

    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
TRNNode::on_cleanup(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "TRNNode [on_cleanup]: Cleaning up core matching resources.");
    trn_core_.reset();
    correction_pub_.reset();
    quality_pub_.reset();
    eval_diag_pub_.reset();
    tf_buffer_.reset();
    tf_listener_.reset();
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
TRNNode::on_shutdown(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "TRNNode [on_shutdown]: Shutting down.");
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

void TRNNode::odom_callback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
{
    const double timestamp = msg->header.stamp.sec + msg->header.stamp.nanosec * 1e-9;
    const double cx = msg->pose.pose.position.x;
    const double cy = msg->pose.pose.position.y;
    
    // Extract yaw rotation from odom orientation
    const auto& q = msg->pose.pose.orientation;
    double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    const double cyaw = std::atan2(siny_cosp, cosy_cosp);

    if (!odom_initialized_) {
        last_odom_time_ = timestamp;
        last_odom_x_ = cx;
        last_odom_y_ = cy;
        last_odom_yaw_ = cyaw;
        odom_initialized_ = true;
        return;
    }

    const double dt = timestamp - last_odom_time_;
    if (dt <= 0.0 || dt > 1.0) {
        last_odom_time_ = timestamp;
        return;
    }

    // Compute dead-reckoning coordinate deltas (tangent space projection)
    const double dx = cx - last_odom_x_;
    const double dy = cy - last_odom_y_;
    const double dyaw = std::remainder(cyaw - last_odom_yaw_, 2.0 * M_PI);

    // Convert odom-frame deltas to base-frame (robot-relative) deltas
    const double cos_odom_yaw = std::cos(last_odom_yaw_);
    const double sin_odom_yaw = std::sin(last_odom_yaw_);
    const double local_dx = dx * cos_odom_yaw + dy * sin_odom_yaw;
    const double local_dy = -dx * sin_odom_yaw + dy * cos_odom_yaw;

    // Call mathematical core to propagate the global particles (Layer 1 -> Layer 2 boundary)
    trn_core_->propagate_particles(local_dx, local_dy, dyaw);

    // Update EKF state values
    last_odom_time_ = timestamp;
    last_odom_x_ = cx;
    last_odom_y_ = cy;
    last_odom_yaw_ = cyaw;
}

void TRNNode::local_dem_callback(const silent_sentry_interfaces::msg::LocalDEM::ConstSharedPtr msg)
{
    if (msg->header.frame_id != odom_frame_) {
        RCLCPP_WARN(get_logger(), "Ignoring local DEM in frame %s", msg->header.frame_id.c_str());
        return;
    }
    const int cols = msg->width;
    const int rows = msg->height;

    if (cols <= 0 || rows <= 0 || msg->data.size() != static_cast<size_t>(cols) * rows) {
        RCLCPP_WARN(this->get_logger(), "TRN: LocalDEM data flat size (%zu) mismatch with dimensions %dx%d!", msg->data.size(), cols, rows);
        return;
    }

    // Reformat 1D flat message data into a dense 2D Eigen float matrix
    Eigen::MatrixXf local_grid(rows, cols);
    const float no_data_val = msg->no_data_value;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float val = msg->data[r * cols + c];
            if (std::abs(val - no_data_val) < 1e-4) {
                local_grid(r, c) = std::numeric_limits<float>::quiet_NaN();
            } else {
                local_grid(r, c) = val;
            }
        }
    }

    // Update local grid inside pure C++ core (Layer 1 -> Layer 2 boundary)
    last_local_dem_stamp_ns_ =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL + msg->header.stamp.nanosec;
    ++last_local_dem_grid_id_;
    trn_core_->update_local_dem(local_grid, msg->resolution, msg->origin_x, msg->origin_y);
}

void TRNNode::match_timer_callback()
{
    if (this->get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
        return;
    }

    if (!odom_initialized_) {
        RCLCPP_WARN(this->get_logger(), "TRN: Waiting for initial /odometry/filtered to start matching cycle.");
        return;
    }

    // Look up the current map->odom transform from the TF tree
    gtsam::Pose3 map_to_odom_current = gtsam::Pose3();
    try {
        geometry_msgs::msg::TransformStamped tf_msg;
        tf_msg = tf_buffer_->lookupTransform(map_frame_, odom_frame_, rclcpp::Time(0), rclcpp::Duration::from_seconds(0.05));
        
        gtsam::Rot3 rot = gtsam::Rot3::Quaternion(
            tf_msg.transform.rotation.w, 
            tf_msg.transform.rotation.x, 
            tf_msg.transform.rotation.y, 
            tf_msg.transform.rotation.z
        );
        gtsam::Point3 pos(
            tf_msg.transform.translation.x, 
            tf_msg.transform.translation.y, 
            tf_msg.transform.translation.z
        );
        map_to_odom_current = gtsam::Pose3(rot, pos);
    } catch (const tf2::TransformException& ex) {
        RCLCPP_WARN(this->get_logger(), "TRN: map_to_odom transform lookup failed: %s. Skipping match.", ex.what());
        return;
    }

    // Setup latest EKF odometry pose prior in the local odom frame
    gtsam::Pose3 odom_prior(gtsam::Rot3::Yaw(last_odom_yaw_), gtsam::Point3(last_odom_x_, last_odom_y_, 0.0));

    gtsam::Pose3 global_match_pose;
    Eigen::Matrix<double, 6, 6> global_match_cov;
    double match_quality = 0.0;

    // Trigger matching cycle inside pure C++ core (Layer 1 -> Layer 2 boundary)
    bool matched = trn_core_->execute_match_cycle(
        odom_prior,
        map_to_odom_current,
        global_match_pose,
        global_match_cov,
        match_quality
    );

    // A skipped timer tick has no terrain measurement. Publishing zero here
    // creates a false oscillation because this timer runs faster than DEM input.
    const auto diagnostic = trn_core_->get_last_match_diagnostics();
    const rclcpp::Time eval_stamp = this->get_clock()->now();
    const int64_t eval_ns = eval_stamp.nanoseconds();
    // Compute one canonical strictly-unique publication timestamp before emitting
    // either eval_diag or /trn/global_correction so both share the exact same key.
    int64_t corr_pub_ns = 0;
    uint64_t corr_id = 0;
    if (matched) {
        corr_pub_ns = (eval_ns > last_corr_pub_ns_) ? eval_ns : (last_corr_pub_ns_ + 1);
        last_corr_pub_ns_ = corr_pub_ns;
        corr_id = ++last_corr_id_;
    }
    if (eval_diag_pub_ && diagnostic.outcome != TRNMatchOutcome::REJECTED_NO_DATA) {
        auto fmt_num = [](double v, int prec = 4) -> std::string {
            if (!std::isfinite(v)) return "null";
            char b[48];
            std::snprintf(b, sizeof(b), "%.*f", prec, v);
            return std::string(b);
        };
        std::string js;
        js.reserve(896);
        js += "{\"eval_id\":" + std::to_string(diagnostic.eval_id);
        js += ",\"src_ns\":" + std::to_string(eval_ns);
        js += ",\"eval_ns\":" + std::to_string(eval_ns);
        js += ",\"corr_id\":" + (matched ? std::to_string(corr_id) : std::string("null"));
        js += ",\"corr_pub_ns\":" + (matched ? std::to_string(corr_pub_ns) : std::string("null"));
        js += ",\"grid_id\":" + std::to_string(last_local_dem_grid_id_);
        js += ",\"grid_ns\":" + std::to_string(last_local_dem_stamp_ns_);
        js += ",\"outcome\":\"" + std::string(trn_outcome_label(diagnostic.outcome)) + "\"";
        js += ",\"published\":" + std::string(diagnostic.correction_published ? "true" : "false");
        js += ",\"n_cells\":" + std::to_string(diagnostic.num_finite_cells);
        js += ",\"elev_std\":" + fmt_num(diagnostic.elevation_std_m);
        js += ",\"entropy\":" + fmt_num(diagnostic.entropy);
        js += ",\"odom_dx\":" + fmt_num(diagnostic.odom_delta_dist_m);
        js += ",\"odom_dyaw\":" + fmt_num(diagnostic.odom_delta_yaw_rad);
        js += ",\"n_part\":" + std::to_string(diagnostic.particle_count);
        js += ",\"n_valid\":" + std::to_string(diagnostic.valid_particle_count);
        js += ",\"max_ncc\":" + fmt_num(diagnostic.max_ncc);
        js += ",\"max_ncc_idx\":" + std::to_string(diagnostic.max_ncc_idx);
        js += ",\"min_res\":" + fmt_num(diagnostic.best_residual_m);
        js += ",\"min_res_idx\":" + std::to_string(diagnostic.min_residual_idx);
        js += ",\"map_idx\":" + std::to_string(diagnostic.map_idx);
        js += ",\"sel_res\":" + fmt_num(diagnostic.selected_residual_m);
        js += ",\"sel_ncc\":" + fmt_num(diagnostic.selected_ncc);
        js += ",\"lw_min\":" + fmt_num(diagnostic.log_weight_min, 3);
        js += ",\"lw_max\":" + fmt_num(diagnostic.log_weight_max, 3);
        js += ",\"ess\":" + fmt_num(diagnostic.ess_ratio);
        js += ",\"mean_xyy\":[" + fmt_num(diagnostic.mean_x) + "," + fmt_num(diagnostic.mean_y) + "," + fmt_num(diagnostic.mean_yaw) + "]";
        js += ",\"mean_zoff\":" + fmt_num(diagnostic.mean_z_offset);
        js += ",\"map_xyy\":[" + fmt_num(diagnostic.map_x) + "," + fmt_num(diagnostic.map_y) + "," + fmt_num(diagnostic.map_yaw) + "]";
        js += ",\"mode_xyy\":[" + fmt_num(diagnostic.mode_x) + "," + fmt_num(diagnostic.mode_y) + "," + fmt_num(diagnostic.mode_yaw) + "]";
        js += ",\"mode_mass\":" + fmt_num(diagnostic.mode_mass);
        js += ",\"mode_mass_map\":" + fmt_num(diagnostic.mode_mass_at_map);
        js += ",\"mode2_mass\":" + fmt_num(diagnostic.second_mode_mass);
        js += ",\"dom_m_ex\":" + fmt_num(diagnostic.dom_mode_mass_excl);
        js += ",\"sec_m_ex\":" + fmt_num(diagnostic.sec_mode_mass_excl);
        js += ",\"un_m_ex\":" + fmt_num(diagnostic.unassigned_mode_mass);
        js += ",\"mean_res\":" + fmt_num(diagnostic.mean_pose_residual_m);
        js += ",\"mean_ncc\":" + fmt_num(diagnostic.mean_pose_ncc);
        js += ",\"mode_sep_m\":" + fmt_num(diagnostic.mode_separation_m);
        js += ",\"cov\":[" + fmt_num(diagnostic.cov_xx) + "," + fmt_num(diagnostic.cov_yy) + "," + fmt_num(diagnostic.cov_xy) + "," + fmt_num(diagnostic.cov_yaw) + "]";
        js += ",\"lam_maj\":" + fmt_num(diagnostic.lam_major);
        js += ",\"lam_min\":" + fmt_num(diagnostic.lam_minor);
        js += ",\"aniso\":" + fmt_num(diagnostic.anisotropy, 3);
        js += ",\"lam_maj_p\":" + fmt_num(diagnostic.lam_major_pub);
        js += ",\"lam_min_p\":" + fmt_num(diagnostic.lam_minor_pub);
        js += ",\"aniso_p\":" + fmt_num(diagnostic.anisotropy_pub, 3);
        js += ",\"maj_deg\":" + fmt_num(diagnostic.major_axis_deg, 2);
        js += ",\"odom_xyy\":[" + fmt_num(last_odom_x_) + "," + fmt_num(last_odom_y_) + "," + fmt_num(last_odom_yaw_) + "]";
        js += ",\"reason_flags\":" + std::to_string(diagnostic.reason_flags);
        js += ",\"reasons\":[";
        for (size_t ri = 0; ri < diagnostic.reason_labels.size(); ++ri) {
            if (ri > 0) js += ",";
            js += "\"" + diagnostic.reason_labels[ri] + "\"";
        }
        js += "]";
        js += ",\"resampled\":" + std::string(diagnostic.resampled ? "true" : "false");
        js += ",\"recovery\":" + std::string(diagnostic.recovery_triggered ? "true" : "false");
        js += ",\"dur_ms\":" + fmt_num(diagnostic.update_duration_ms, 2) + "}";
        std_msgs::msg::String dmsg;
        dmsg.data = std::move(js);
        eval_diag_pub_->publish(dmsg);
    }

    if (std::isfinite(match_quality)) {
        std_msgs::msg::Float64 quality_msg;
        quality_msg.data = match_quality;
        quality_pub_->publish(quality_msg);
        if (!matched) {
            auto fmt_diag = [](double val, bool evaluated, const char* unit) -> std::string {
                if (!evaluated) {
                    return "not evaluated";
                }
                if (!std::isfinite(val)) {
                    return "non-finite";
                }
                char buf[48];
                std::snprintf(buf, sizeof(buf), "%.3f%s", val, unit);
                return std::string(buf);
            };
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "TRN match withheld (%s): shifted NCC score=%.3f, best height residual=%s, "
                "mode mass=%s, ESS=%s",
                trn_outcome_label(diagnostic.outcome),
                match_quality,
                fmt_diag(diagnostic.best_residual_m, diagnostic.residual_evaluated, " m").c_str(),
                fmt_diag(diagnostic.mode_mass, diagnostic.mode_mass_evaluated, "").c_str(),
                fmt_diag(diagnostic.ess_ratio, diagnostic.ess_evaluated, "").c_str());
        }
    }

    if (matched) {
        RCLCPP_INFO(get_logger(), "TRN: Global DEM match success. Quality: %.4f. Publishing correction.", match_quality);

        // Publish Pose with Covariance correction in map frame using canonical unique corr_pub_ns
        geometry_msgs::msg::PoseWithCovarianceStamped corr_msg;
        corr_msg.header.stamp = rclcpp::Time(corr_pub_ns, eval_stamp.get_clock_type());
        corr_msg.header.frame_id = map_frame_;

        const auto& t = global_match_pose.translation();
        const auto& q = global_match_pose.rotation().toQuaternion();

        corr_msg.pose.pose.position.x = t.x();
        corr_msg.pose.pose.position.y = t.y();
        corr_msg.pose.pose.position.z = t.z();
        corr_msg.pose.pose.orientation.x = q.x();
        corr_msg.pose.pose.orientation.y = q.y();
        corr_msg.pose.pose.orientation.z = q.z();
        corr_msg.pose.pose.orientation.w = q.w();

        // Swap 3x3 blocks to map GTSAM [Rot, Trans] order to ROS 2 [Trans, Rot] order
        // GTSAM tangent space ordering: [Rotation, Translation]
        // ROS 2 PoseWithCovariance tangent space ordering: [Translation, Rotation]
        Eigen::Matrix<double, 6, 6> ros_cov;
        ros_cov.block<3,3>(0,0).noalias() = global_match_cov.block<3,3>(3,3); // GTSAM Trans->Trans to ROS Trans->Trans
        ros_cov.block<3,3>(3,3).noalias() = global_match_cov.block<3,3>(0,0); // GTSAM Rot->Rot to ROS Rot->Rot
        ros_cov.block<3,3>(0,3).noalias() = global_match_cov.block<3,3>(3,0); // GTSAM Trans->Rot to ROS Trans->Rot
        ros_cov.block<3,3>(3,0).noalias() = global_match_cov.block<3,3>(0,3); // GTSAM Rot->Trans to ROS Rot->Trans

        // Flatten the ROS-ordered matrix into corr_msg.pose.covariance
        Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>>(corr_msg.pose.covariance.data()).noalias() = ros_cov;

        correction_pub_->publish(corr_msg);
    } else {
        RCLCPP_DEBUG(get_logger(), "TRN: Matching cycle completed with no valid high-confidence global match.");
    }
}

} // namespace ugv_trn

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ugv_trn::TRNNode>();
    rclcpp::spin(node->get_node_base_interface());
    rclcpp::shutdown();
    return 0;
}
