/**
 * @file fuser_node.cpp
 * @brief High-frequency SE(3) pose estimation ROS 2 lifecycle node implementation.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#include "ugv_estimation/fuser_node.hpp"
#include "ugv_estimation/frame_geometry.hpp"
#include "ugv_estimation/stall_gate.hpp"

#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <lifecycle_msgs/msg/state.hpp>

#include <chrono>
#include <csignal>
#include <execinfo.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <unistd.h>

// ─── SIGSEGV crash handler ───────────────────────────────────────────────
static void crash_handler(int sig)
{
    const char msg[] = "\n\n=== FUSER_NODE CRASH HANDLER ==="
                       "\nSignal: ";
    write(STDERR_FILENO, msg, sizeof(msg) - 1);

    // Write signal number
    char sigbuf[4];
    int s = sig;
    int i = 0;
    if (s >= 10) { sigbuf[i++] = '0' + (s / 10); s %= 10; }
    sigbuf[i++] = '0' + s;
    sigbuf[i++] = '\n';
    write(STDERR_FILENO, sigbuf, i);

    // Print backtrace (max 64 frames)
    void* frames[64];
    int n = backtrace(frames, 64);
    backtrace_symbols_fd(frames, n, STDERR_FILENO);

    const char end[] = "=== END CRASH HANDLER ===\n";
    write(STDERR_FILENO, end, sizeof(end) - 1);

    // Restore default handler and re-raise to get core dump
    signal(sig, SIG_DFL);
    raise(sig);
}

namespace ugv_estimation {

FuserNode::FuserNode(const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode("fuser_node", options),
      last_imu_time_(0.0),
      last_wheel_time_(0.0),
      imu_initialized_(false),
      wheel_initialized_(false),
      ahrs_yaw_offset_(0.0),
      last_wheel_vx_(0.0),
      last_imu_omega_z_(0.0),
      accel_accum_{},
      map_frame_("map"),
      odom_frame_("odom"),
      base_frame_("base_footprint")
{
    // Declare Configuration Parameters with defaults
    this->declare_parameter<double>("imu_accel_noise", 0.35);
    this->declare_parameter<double>("imu_gyro_noise", 0.08);
    this->declare_parameter<double>("imu_integration_noise", 0.01);
    this->declare_parameter<double>("imu_accel_bias_noise", 0.005);
    this->declare_parameter<double>("imu_gyro_bias_noise", 0.001);

    this->declare_parameter<double>("initial_pose_sigma", 1e-4);
    this->declare_parameter<double>("initial_vel_sigma", 1e-4);
    this->declare_parameter<double>("initial_bias_sigma", 1e-4);

    this->declare_parameter<double>("slip_accel_threshold", 1.5);
    this->declare_parameter<double>("slip_cov_multiplier", 100.0);
    this->declare_parameter<bool>("gravity_compensate_slip", true);
    this->declare_parameter<double>("gravity_mps2", 9.81);
    this->declare_parameter<bool>("accumulate_mahal_dist_across_local_kfs", true);
    this->declare_parameter<double>("max_imu_preint_dt_s", 5.0);
    this->declare_parameter<double>("ahrs_yaw_sigma", 1e6);
    this->declare_parameter<double>("nonholonomic_sigma_y", 0.50);
    this->declare_parameter<double>("continuity_sigma_yaw", 0.25);
    this->declare_parameter<double>("continuity_sigma_z", 0.50);
    this->declare_parameter<double>("local_keyframe_period_s", 2.0);
    this->declare_parameter<double>("wheel_stale_timeout_s", 0.5);
    this->declare_parameter<double>("imu_stale_timeout_s", 0.5);
    this->declare_parameter<bool>("enable_trn_factors", true);
    this->declare_parameter<bool>("use_trn_z_prior", true);
    this->declare_parameter<bool>("use_trn_yaw_prior", true);
    this->declare_parameter<bool>("align_trn_rp_to_ahrs", false);
    this->declare_parameter<double>("trn_cov_scale", 1.0);
    this->declare_parameter<double>("max_trn_innovation_mahal", 5.0);

    this->declare_parameter<std::vector<double>>("odom_sigmas", {0.05, 0.05, 0.01, 0.10, 0.25, 0.25});

    this->declare_parameter<std::string>("map_frame", "map");
    this->declare_parameter<std::string>("odom_frame", "odom");
    this->declare_parameter<std::string>("base_frame", "base_footprint");
    this->declare_parameter<double>("initial_map_x", 0.0);
    this->declare_parameter<double>("initial_map_y", 0.0);
    this->declare_parameter<double>("initial_map_z", 0.0);
    this->declare_parameter<double>("initial_map_yaw", 0.0);
    this->declare_parameter<bool>("publish_diagnostics", false);
    this->declare_parameter<bool>("enable_wheel_spin_stall_gate", true);
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
FuserNode::on_configure(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "FuserNode [on_configure]: Parsing configuration parameters.");

    // Retrieve Parameters
    FuserConfig config;
    this->get_parameter("imu_accel_noise", config.imu_accel_noise);
    this->get_parameter("imu_gyro_noise", config.imu_gyro_noise);
    this->get_parameter("imu_integration_noise", config.imu_integration_noise);
    this->get_parameter("imu_accel_bias_noise", config.imu_accel_bias_noise);
    this->get_parameter("imu_gyro_bias_noise", config.imu_gyro_bias_noise);
    this->get_parameter("initial_pose_sigma", config.initial_pose_sigma);
    this->get_parameter("initial_vel_sigma", config.initial_vel_sigma);
    this->get_parameter("initial_bias_sigma", config.initial_bias_sigma);
    this->get_parameter("slip_accel_threshold", config.slip_accel_threshold);
    this->get_parameter("slip_cov_multiplier", config.slip_cov_multiplier);
    this->get_parameter("gravity_compensate_slip", config.gravity_compensate_slip);
    this->get_parameter("gravity_mps2", config.gravity_mps2);
    gravity_compensate_slip_ = config.gravity_compensate_slip;
    gravity_mps2_ = config.gravity_mps2;
    this->get_parameter("accumulate_mahal_dist_across_local_kfs", accumulate_mahal_dist_across_local_kfs_);
    this->get_parameter("max_imu_preint_dt_s", config.max_imu_preint_dt_s);
    this->get_parameter("ahrs_yaw_sigma", config.ahrs_yaw_sigma);
    this->get_parameter("nonholonomic_sigma_y", config.nonholonomic_sigma_y);
    this->get_parameter("continuity_sigma_yaw", config.continuity_sigma_yaw);
    this->get_parameter("continuity_sigma_z", config.continuity_sigma_z);
    this->get_parameter("local_keyframe_period_s", local_keyframe_period_s_);
    this->get_parameter("wheel_stale_timeout_s", wheel_stale_timeout_s_);
    this->get_parameter("imu_stale_timeout_s", imu_stale_timeout_s_);
    this->get_parameter("enable_trn_factors", config.enable_trn_factors);
    enable_trn_factors_ = config.enable_trn_factors;
    this->get_parameter("use_trn_z_prior", use_trn_z_prior_);
    this->get_parameter("use_trn_yaw_prior", use_trn_yaw_prior_);
    this->get_parameter("align_trn_rp_to_ahrs", config.align_trn_rp_to_ahrs);
    this->get_parameter("trn_cov_scale", trn_cov_scale_);
    this->get_parameter("max_trn_innovation_mahal", max_trn_innovation_mahal_);
    this->get_parameter("enable_wheel_spin_stall_gate", enable_wheel_spin_stall_gate_);
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        stall_gate_.reset();
        last_effective_vx_ = std::numeric_limits<double>::quiet_NaN();
        last_imu_stamp_ns_ = 0;
        last_stall_diag_emit_s_ = -1.0;
        stall_diag_seq_ = 0;
    }
    wheel_spin_stall_accum_s_ = 0.0;
    wheel_spin_stall_active_ = false;
    wheel_spin_stall_count_ = 0;

    std::vector<double> sigmas;
    this->get_parameter("odom_sigmas", sigmas);
    if (sigmas.size() == 6) {
        config.odom_sigmas << sigmas[0], sigmas[1], sigmas[2], sigmas[3], sigmas[4], sigmas[5];
    } else {
        RCLCPP_ERROR(get_logger(), "Odom sigmas size mismatch! Expected 6, got %zu. Using default values.", sigmas.size());
        config.odom_sigmas << 0.05, 0.05, 0.01, 0.10, 0.25, 0.25;
    }

    this->get_parameter("map_frame", map_frame_);
    this->get_parameter("odom_frame", odom_frame_);
    this->get_parameter("base_frame", base_frame_);
    this->get_parameter("initial_map_x", initial_map_x_);
    this->get_parameter("initial_map_y", initial_map_y_);
    this->get_parameter("initial_map_z", initial_map_z_);
    this->get_parameter("initial_map_yaw", initial_map_yaw_);
    this->get_parameter("publish_diagnostics", publish_diagnostics_);

    // Allocate core estimation object (Layer 2) using explicit new to preserve Eigen AVX 32-byte alignment
    fuser_.reset(new SE3FuserCore(config));

    // Setup Publishers
    odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/odometry/filtered", 10);
    if (publish_diagnostics_) {
        corr_diag_pub_ = this->create_publisher<std_msgs::msg::String>("/fuser/correction_diag", 20);
        imu_stats_pub_ = this->create_publisher<std_msgs::msg::String>("/fuser/imu_stats", 10);
        stall_diag_pub_ = this->create_publisher<std_msgs::msg::String>("/fuser/stall_gate_diag", 20);
    }

    // Setup TF Broadcaster
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    RCLCPP_INFO(get_logger(), "FuserNode [on_configure]: Successfully configured.");
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
FuserNode::on_activate(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "FuserNode [on_activate]: Transitioning to active state.");

    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        // Initialize continuous odometry frames to identity
        pure_odom_to_base_ = gtsam::Pose3();
        odom_at_last_keyframe_ = gtsam::Pose3();
        odom_at_last_trn_kf_ = gtsam::Pose3();

        // Reset accumulators and scalar sensor state
        last_imu_time_ = 0.0;
        last_wheel_time_ = 0.0;
        last_ahrs_rot_ = gtsam::Rot3();
        ahrs_yaw_offset_ = 0.0;
        last_wheel_vx_ = std::numeric_limits<double>::quiet_NaN();
        last_effective_vx_ = std::numeric_limits<double>::quiet_NaN();
        last_imu_omega_z_ = 0.0;
        last_imu_stamp_ns_ = 0;
        last_stall_diag_emit_s_ = -1.0;
        stall_diag_seq_ = 0;
        stall_gate_.reset();
        wheel_spin_stall_accum_s_ = 0.0;
        wheel_spin_stall_active_ = false;
        wheel_spin_stall_count_ = 0;
        accel_accum_.reset();
        wheel_state_.reset();
        imu_state_.reset();
        imu_initialized_ = false;
        wheel_initialized_ = false;
        last_keyframe_sim_time_ = -1.0;
    }

    // Active lifecycle publishers
    odom_pub_->on_activate();
    if (corr_diag_pub_) {
        corr_diag_pub_->on_activate();
    }
    if (imu_stats_pub_) {
        imu_stats_pub_->on_activate();
    }
    if (stall_diag_pub_) {
        stall_diag_pub_->on_activate();
    }
    imu_stats_tick_ = 0;

    // Setup Topic Subscriptions
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        "/imu/data_filtered", 10, std::bind(&FuserNode::imu_callback, this, std::placeholders::_1)
    );

    wheel_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "/terramechanic_odom", 10, std::bind(&FuserNode::wheel_callback, this, std::placeholders::_1)
    );

    trn_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/trn/global_correction", 10, std::bind(&FuserNode::trn_callback, this, std::placeholders::_1)
    );

    // Setup 50Hz publishing timer
    pub_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(20), std::bind(&FuserNode::publish_odometry, this)
    );

    RCLCPP_INFO(get_logger(), "FuserNode [on_activate]: Active and subscribing.");
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
FuserNode::on_deactivate(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "FuserNode [on_deactivate]: Deactivating subscriptions and publishers.");

    // Tear down subscribers
    imu_sub_.reset();
    wheel_sub_.reset();
    trn_sub_.reset();

    // Tear down timers
    pub_timer_.reset();

    // Deactivate publishers
    odom_pub_->on_deactivate();
    if (corr_diag_pub_) {
        corr_diag_pub_->on_deactivate();
    }
    if (imu_stats_pub_) {
        imu_stats_pub_->on_deactivate();
    }
    if (stall_diag_pub_) {
        stall_diag_pub_->on_deactivate();
    }

    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
FuserNode::on_cleanup(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "FuserNode [on_cleanup]: Resetting core estimator.");
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        stall_gate_.reset();
        last_effective_vx_ = std::numeric_limits<double>::quiet_NaN();
        last_imu_stamp_ns_ = 0;
        wheel_spin_stall_accum_s_ = 0.0;
        wheel_spin_stall_active_ = false;
        wheel_spin_stall_count_ = 0;
    }
    fuser_.reset();
    odom_pub_.reset();
    corr_diag_pub_.reset();
    imu_stats_pub_.reset();
    stall_diag_pub_.reset();
    tf_broadcaster_.reset();
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
FuserNode::on_shutdown(const rclcpp_lifecycle::State& /*state*/)
{
    RCLCPP_INFO(get_logger(), "FuserNode [on_shutdown]: Shuting down.");
    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
}

void FuserNode::imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr msg)
{
    const double timestamp = msg->header.stamp.sec + msg->header.stamp.nanosec * 1e-9;
    
    if (!std::isfinite(timestamp)) return;

    if (!imu_initialized_) {
        const auto& q = msg->orientation;
        double norm_sq = q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z;
        if (!std::isfinite(norm_sq) || norm_sq < 0.5) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "FuserNode [imu_callback]: Invalid initial quaternion (norm_sq=%f). Waiting for filter convergence.", norm_sq);
            return;
        }

        last_imu_time_ = timestamp;
        imu_initialized_ = true;
        {
            std::lock_guard<std::mutex> lock(state_mtx_);
            imu_state_.ingest(timestamp, msg->angular_velocity.z,
                              std::isfinite(msg->angular_velocity.z), 0.01, 0.5);
        }

        // Warm-start core solver with configured one-time initial map prior (defaults 0,0,0,0)
        // and IMU pitch/roll so map->odom aligns local odom (0,0,0) with the global DEM frame
        // without double-applying spawn translation or feeding continuous ground truth.
        RCLCPP_INFO(get_logger(), "[TRACE] FuserNode: Converting msg->orientation to gtsam::Rot3.");
        gtsam::Rot3 full_rot = gtsam::Rot3::Quaternion(q.w, q.x, q.y, q.z);
        ahrs_yaw_offset_ = full_rot.yaw() - initial_map_yaw_;

        RCLCPP_INFO(get_logger(), "[TRACE] FuserNode: Computing Ypr from full_rot.");
        gtsam::Rot3 initial_rot = gtsam::Rot3::Ypr(initial_map_yaw_, full_rot.pitch(), full_rot.roll());
        gtsam::Point3 initial_pos(initial_map_x_, initial_map_y_, initial_map_z_);

        RCLCPP_INFO(get_logger(), "[TRACE] FuserNode: Calling fuser_->initialize_graph().");
        fuser_->initialize_graph(initial_rot, initial_pos);

        RCLCPP_INFO(get_logger(),
                    "FuserNode [imu_callback]: Warm-started solver at map prior (%.3f, %.3f, %.3f, yaw=%.4f rad) with IMU orientation (w=%f, x=%f, y=%f, z=%f)",
                    initial_map_x_, initial_map_y_, initial_map_z_, initial_map_yaw_,
                    q.w, q.x, q.y, q.z);
        return;
    }

    // Convert ROS Imu vectors to Eigen structures (Layer 1 -> Layer 2 boundary)
    gtsam::Vector3 measured_acc(
        msg->linear_acceleration.x,
        msg->linear_acceleration.y,
        msg->linear_acceleration.z
    );

    gtsam::Vector3 measured_omega(
        msg->angular_velocity.x,
        msg->angular_velocity.y,
        msg->angular_velocity.z
    );

    const bool payload_valid = measured_acc.allFinite() && measured_omega.allFinite();
    double dt = 0.0;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        const auto ir = imu_state_.ingest(timestamp, measured_omega.z(), payload_valid, 0.01, 0.5);
        if (ir.status == SensorIngestStatus::REJECTED_CLOCK_RESET) {
            imu_initialized_ = false;
            last_imu_time_ = 0.0;
            last_imu_stamp_ns_ = 0;
            last_imu_omega_z_ = 0.0;
            stall_gate_.reset();
            wheel_spin_stall_accum_s_ = 0.0;
            wheel_spin_stall_active_ = false;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "FuserNode [imu_callback]: Simulation clock reset detected; invalidating IMU freshness and stall-gate state.");
            return;
        }
        if (!ir.accepted) {
            if (ir.status == SensorIngestStatus::REJECTED_INVALID_PAYLOAD) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                    "FuserNode [imu_callback]: Non-finite IMU accel or gyro. Dropping message without refreshing validity.");
            }
            return;
        }
        last_imu_time_ = imu_state_.last_valid_time_s;
        last_imu_stamp_ns_ =
            static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
            static_cast<int64_t>(msg->header.stamp.nanosec);
        if (!ir.integrate) {
            return;
        }
        dt = ir.dt_s;
    }

    // Call mathematical core
    fuser_->add_imu_measurement(dt, measured_acc, measured_omega);

    // Accumulate IMU linear acceleration statistics for slip filter ONLY.
    // Raw specific force (measured_acc) was passed untouched to pim_->integrateMeasurement()
    // above, so gravity is NEVER subtracted twice.
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        const auto& q = msg->orientation;
        const double q_norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
        const bool q_valid = std::isfinite(q_norm_sq) && q_norm_sq >= 0.5;
        if (q_valid) {
            last_ahrs_rot_ = gtsam::Rot3::Quaternion(q.w, q.x, q.y, q.z);
        } else {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "FuserNode [imu_callback]: Non-finite or degenerate quaternion (norm_sq=%f); retaining previous AHRS orientation.",
                q_norm_sq);
        }
        double slip_imu_ax = msg->linear_acceleration.x;
        if (gravity_compensate_slip_) {
            bool grav_ok = false;
            const Eigen::Quaterniond q_wb(q.w, q.x, q.y, q.z);
            slip_imu_ax = gravity_removed_accel_x(measured_acc, q_wb, gravity_mps2_, &grav_ok);
            if (!grav_ok) {
                slip_imu_ax = std::numeric_limits<double>::quiet_NaN();
            }
        }
        accel_accum_.add_imu_accel(slip_imu_ax);
        last_imu_omega_z_ = msg->angular_velocity.z;
    }
}

void FuserNode::wheel_callback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
{
    const double timestamp = msg->header.stamp.sec + msg->header.stamp.nanosec * 1e-9;

    const double vx = msg->twist.twist.linear.x;
    const double omega_z = msg->twist.twist.angular.z;
    const double vel_var = msg->twist.covariance[0];
    const bool payload_valid =
        std::isfinite(vx) && std::isfinite(omega_z) &&
        std::isfinite(vel_var) && vel_var >= 0.0 && vel_var < 1e5;

    std::lock_guard<std::mutex> lock(state_mtx_);
    const double prev_vx = wheel_state_.last_valid_value;
    const bool imu_fresh = imu_state_.is_fresh(timestamp, imu_stale_timeout_s_);
    const auto wr = wheel_state_.ingest(timestamp, vx, payload_valid, vel_var, 1.0);

    // Sync legacy fields strictly from validated state (never from rejected samples!)
    wheel_initialized_ = wheel_state_.has_valid_init;
    last_wheel_time_ = std::isfinite(wheel_state_.last_valid_time_s) ? wheel_state_.last_valid_time_s : 0.0;
    last_wheel_vx_ = wheel_state_.last_valid_value;

    const int64_t src_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);
    auto emit_stall_diag = [&](const char* evt, bool accepted, const char* reason, double dt_v,
                               double eff_v, bool imu_f, const StallGateResult& sg, double ds_v, bool valid_v) {
        if (!stall_diag_pub_) return;
        const bool is_edge = (evt[0] != 's');
        if (!is_edge && last_stall_diag_emit_s_ >= 0.0 && (timestamp - last_stall_diag_emit_s_) < 0.2) {
            return;
        }
        last_stall_diag_emit_s_ = timestamp;
        char dbuf[512];
        std::snprintf(
            dbuf, sizeof(dbuf),
            "{\"seq\":%lu,\"src_ns\":%ld,\"evt\":\"%s\",\"acc\":%s,\"rsn\":\"%s\","
            "\"dt\":%.4f,\"in_vx\":%.4f,\"eff_vx\":%.4f,\"imu_ns\":%ld,\"imu_f\":%s,"
            "\"wk\":%.4f,\"wi\":%.4f,\"accum\":%.3f,\"act\":%s,\"ds\":%.5f,"
            "\"sup_dur\":%.3f,\"sup_d\":%.4f,\"ox\":%.4f,\"oy\":%.4f,\"valid\":%s}",
            static_cast<unsigned long>(++stall_diag_seq_), static_cast<long>(src_ns),
            evt, accepted ? "true" : "false", reason,
            dt_v, std::isfinite(vx) ? vx : 0.0, std::isfinite(eff_v) ? eff_v : 0.0,
            static_cast<long>(last_imu_stamp_ns_), imu_f ? "true" : "false",
            std::isfinite(omega_z) ? omega_z : 0.0, std::isfinite(last_imu_omega_z_) ? last_imu_omega_z_ : 0.0,
            sg.accum_s, sg.active ? "true" : "false", ds_v,
            stall_gate_.suppressed_duration_s(), stall_gate_.suppressed_displacement_m(),
            pure_odom_to_base_.x(), pure_odom_to_base_.y(), valid_v ? "true" : "false");
        std_msgs::msg::String dmsg;
        dmsg.data = dbuf;
        stall_diag_pub_->publish(dmsg);
    };

    if (wr.status == SensorIngestStatus::REJECTED_CLOCK_RESET) {
        stall_gate_.reset();
        last_effective_vx_ = std::numeric_limits<double>::quiet_NaN();
        wheel_spin_stall_accum_s_ = 0.0;
        wheel_spin_stall_active_ = false;
        emit_stall_diag("reset", false, "clock_reset", 0.0, 0.0, imu_fresh, StallGateResult{}, 0.0, false);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "FuserNode [wheel_callback]: Clock reset detected; clearing wheel validity and stall-gate state.");
        return;
    }
    if (!wr.accepted) {
        emit_stall_diag("reject", false,
            wr.status == SensorIngestStatus::REJECTED_INVALID_PAYLOAD ? "invalid_payload" : "stale_or_nonmono",
            0.0, 0.0, imu_fresh, StallGateResult{0.0, stall_gate_.active(), false, false, stall_gate_.accum_s()}, 0.0, false);
        if (wr.status == SensorIngestStatus::REJECTED_INVALID_PAYLOAD) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "FuserNode [wheel_callback]: Rejecting stale/invalid wheel sample (vx=%g, omega_z=%g, vel_var=%g) without refreshing freshness.",
                vx, omega_z, vel_var);
        }
        return;
    }
    if (!wr.integrate) {
        // First valid sample OR valid recovery sample after blackout/gap: anchor only, do NOT jump!
        // Task 65 P1.5/P3: if stall gate is active, never leak raw vx into last_effective_vx_ / published twist.
        const double anchor_eff_vx = stall_gate_.active() ? 0.0 : vx;
        last_effective_vx_ = anchor_eff_vx;
        emit_stall_diag("anchor", true, "reanchor_only", 0.0, anchor_eff_vx, imu_fresh,
            StallGateResult{anchor_eff_vx, stall_gate_.active(), false, false, stall_gate_.accum_s()}, 0.0, true);
        return;
    }

    const double dt = wr.dt_s;
    // Task 64 P4: Instance-owned wheel-vs-IMU yaw-rate stall gate (ZERO ground truth).
    // Ambiguous/near-straight non-stall samples decay smoothly at ambiguous_decay_rate (0.5x)
    // to prevent indefinite historical latching.
    const auto sg_res = stall_gate_.update(
        vx, omega_z, last_imu_omega_z_, dt, imu_fresh, enable_wheel_spin_stall_gate_);
    const double eff_vx = sg_res.effective_vx;
    last_effective_vx_ = eff_vx;
    wheel_spin_stall_accum_s_ = sg_res.accum_s;
    wheel_spin_stall_active_ = sg_res.active;
    if (sg_res.active) {
        ++wheel_spin_stall_count_;
        if (sg_res.transitioned_active) {
            RCLCPP_WARN(get_logger(),
                "FuserNode [wheel_callback]: Wheel-vs-IMU yaw stall gate ACTIVE (vx=%.3f omega_kin=%.4f omega_imu=%.4f accum=%.2fs); suppressing phantom translation.",
                vx, omega_z, last_imu_omega_z_, wheel_spin_stall_accum_s_);
        }
    } else if (sg_res.transitioned_cleared) {
        RCLCPP_INFO(get_logger(),
            "FuserNode [wheel_callback]: Wheel-vs-IMU yaw stall gate CLEARED (omega_kin=%.4f omega_imu=%.4f).",
            omega_z, last_imu_omega_z_);
    }

    const double ds = eff_vx * dt;
    const double dtheta = (imu_fresh ? last_imu_omega_z_ : 0.0) * dt;

    // SE(3) Expmap: propagate on the manifold so rotation and translation
    // are integrated jointly, eliminating arc-vs-chord error during curves.
    gtsam::Vector6 twist;
    twist << 0.0, 0.0, dtheta, ds, 0.0, 0.0;
    gtsam::Pose3 delta = gtsam::Pose3::Expmap(twist);
    pure_odom_to_base_ = pure_odom_to_base_.compose(delta);
    emit_stall_diag(
        sg_res.transitioned_active ? "active" : (sg_res.transitioned_cleared ? "cleared" : "sample"),
        true, "ok", dt, eff_vx, imu_fresh, sg_res, ds, true);

    // Compute longitudinal acceleration from validated consecutive wheel speeds
    if (std::isfinite(prev_vx)) {
        const double wheel_accel = (vx - prev_vx) / dt;
        accel_accum_.add_wheel_accel(wheel_accel);
    }
}

void FuserNode::trn_callback(const geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr msg)
{
    if (!enable_trn_factors_) {
        // Complete decoupling: when terrain factors are disabled, ignore TRN arrivals
        // so the local-only keyframe cadence governs the graph identically to zero-publisher mode.
        return;
    }
    std::cerr << "[DIAG] trn_callback ENTER" << std::endl;

    // Convert ROS Pose definition to GTSAM Pose3 (validate finite inputs and quaternion norm first)
    const auto& pos = msg->pose.pose.position;
    const auto& ori = msg->pose.pose.orientation;
    const double q_norm_sq = ori.w * ori.w + ori.x * ori.x + ori.y * ori.y + ori.z * ori.z;
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
        !std::isfinite(q_norm_sq) || q_norm_sq < 0.5) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "FuserNode [trn_callback]: Dropping invalid/non-finite TRN correction.");
        return;
    }

    std::cerr << "[DIAG] trn_callback: TRN pos=(" << pos.x << "," << pos.y << "," << pos.z
              << ") ori=(" << ori.w << "," << ori.x << "," << ori.y << "," << ori.z << ")" << std::endl;

    gtsam::Rot3 trn_rot = gtsam::Rot3::Quaternion(ori.w, ori.x, ori.y, ori.z);
    gtsam::Point3 trn_pos(pos.x, pos.y, pos.z);
    gtsam::Pose3 trn_pose(trn_rot, trn_pos);
    std::cerr << "[DIAG] trn_callback: Pose3 constructed" << std::endl;

    // Convert 6x6 Row-major covariance matrix to Eigen::Matrix (ROS order: [Trans, Rot])
    Eigen::Matrix<double, 6, 6> ros_cov = Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>>(msg->pose.covariance.data());
    if (!ros_cov.allFinite()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "FuserNode [trn_callback]: Dropping TRN correction with non-finite covariance.");
        return;
    }
    std::cerr << "[DIAG] trn_callback: ros_cov mapped" << std::endl;

    // Swap 3x3 blocks to map ROS [Trans, Rot] to GTSAM [Rot, Trans]
    Eigen::Matrix<double, 6, 6> trn_covariance;
    trn_covariance.block<3,3>(0,0).noalias() = ros_cov.block<3,3>(3,3);
    trn_covariance.block<3,3>(3,3).noalias() = ros_cov.block<3,3>(0,0);
    trn_covariance.block<3,3>(0,3).noalias() = ros_cov.block<3,3>(3,0);
    trn_covariance.block<3,3>(3,0).noalias() = ros_cov.block<3,3>(0,3);

    // Symmetrize and verify full 6x6 positive-definiteness via Cholesky (Eigen::LLT)
    trn_covariance = 0.5 * (trn_covariance + trn_covariance.transpose());
    Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(trn_covariance);
    if (llt.info() != Eigen::Success) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "FuserNode [trn_callback]: Dropping non-positive-definite 6x6 TRN covariance (LLT failed).");
        return;
    }

    // Configurable TRN covariance scaling (default 1.0; avoids 10x overconfident snaps)
    const double trn_cov_scale = std::max(0.01, trn_cov_scale_);
    trn_covariance *= trn_cov_scale;

    // Relax roll and pitch (TRN is planar XY + yaw only).
    trn_covariance(0,0) = 1e6; // Roll
    trn_covariance(1,1) = 1e6; // Pitch
    // Optional partial-dimension controls (Task 23 P0 vertical-datum audit):
    // TRNNode passes odom_prior.z() = 0.0, so TRN's Z field is mean_z_offset = median(G - L)
    // (residual datum registration offset), NOT robot map-frame elevation.
    // Setting use_trn_z_prior:=false relaxes index 5 (Z) to 1e6 so it cannot fight IMU Z.
    if (!use_trn_yaw_prior_) {
        trn_covariance(2,2) = 1e6;
    }
    if (!use_trn_z_prior_) {
        trn_covariance(5,5) = 1e6;
    }

    std::cerr << "[DIAG] trn_callback: cov swapped and scaled, diag=(" 
              << trn_covariance(0,0) << "," << trn_covariance(1,1) << ","
              << trn_covariance(2,2) << "," << trn_covariance(3,3) << ","
              << trn_covariance(4,4) << "," << trn_covariance(5,5) << ")" << std::endl;

    // Extract statistics and average each stream by its own valid sample count
    double mean_wheel_accel = 0.0;
    double mean_imu_accel = 0.0;
    uint64_t wheel_count = 0;
    uint64_t imu_count = 0;
    uint64_t wheel_nonfinite = 0;
    uint64_t imu_nonfinite = 0;
    AccelStreamStatus wheel_status = AccelStreamStatus::MISSING;
    AccelStreamStatus imu_status = AccelStreamStatus::MISSING;
    gtsam::Pose3 wheel_delta;
    gtsam::Pose3 trn_gap_delta;
    gtsam::Rot3 aligned_ahrs_rot;
    
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        mean_wheel_accel = accel_accum_.mean_wheel_accel();
        mean_imu_accel = accel_accum_.mean_imu_accel();
        wheel_count = accel_accum_.wheel_accel_count;
        imu_count = accel_accum_.imu_accel_count;
        wheel_nonfinite = accel_accum_.wheel_nonfinite_count;
        imu_nonfinite = accel_accum_.imu_nonfinite_count;
        wheel_status = accel_accum_.wheel_status();
        imu_status = accel_accum_.imu_status();
        // Compute precise SE(3) relative motion since the last graph keyframe
        wheel_delta = odom_at_last_keyframe_.between(pure_odom_to_base_);
        // Compute accumulated relative motion since the last ACCEPTED TRN correction
        trn_gap_delta = odom_at_last_trn_kf_.between(pure_odom_to_base_);
        
        // Align the absolute AHRS orientation to the Factor Graph's initialized 0.0 yaw frame
        aligned_ahrs_rot = gtsam::Rot3::Ypr(
            last_ahrs_rot_.yaw() - ahrs_yaw_offset_,
            last_ahrs_rot_.pitch(),
            last_ahrs_rot_.roll()
        );
    }
    std::cerr << "[DIAG] trn_callback: wheel_accel=(" << accel_status_label(wheel_status)
              << ", n=" << wheel_count << ", nonfinite=" << wheel_nonfinite
              << "), imu_accel=(" << accel_status_label(imu_status)
              << ", n=" << imu_count << ", nonfinite=" << imu_nonfinite << ")" << std::endl;

    // Covariance-aware 2D Mahalanobis innovation gate against current dead-reckoned map pose
    const gtsam::Pose3 pred_map_pose = fuser_->get_current_pose(wheel_delta);
    const double dx_innov = pos.x - pred_map_pose.x();
    const double dy_innov = pos.y - pred_map_pose.y();
    const double dist_since_kf = accumulate_mahal_dist_across_local_kfs_
        ? std::hypot(trn_gap_delta.x(), trn_gap_delta.y())
        : std::hypot(wheel_delta.x(), wheel_delta.y());
    const double pred_var = 0.25 + 0.04 * dist_since_kf;  // (0.5 m)^2 + (0.2*sqrt(d))^2
    Eigen::Matrix2d S_innov = trn_covariance.block<2,2>(3,3);
    S_innov(0,0) += pred_var;
    S_innov(1,1) += pred_var;
    double mahal_2d = 0.0;
    const double det_s = S_innov.determinant();
    if (std::isfinite(det_s) && det_s > 1e-12) {
        const Eigen::Vector2d r_innov(dx_innov, dy_innov);
        mahal_2d = std::sqrt(std::max(0.0, r_innov.dot(S_innov.inverse() * r_innov)));
    } else {
        mahal_2d = std::hypot(dx_innov, dy_innov) / std::sqrt(pred_var);
    }
    const bool innov_gated = (max_trn_innovation_mahal_ > 0.0 && mahal_2d > max_trn_innovation_mahal_);
    if (innov_gated) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "FuserNode [trn_callback]: Rejecting TRN outlier (mahal=%.2f > %.2f, innov=(%.2f, %.2f) m).",
            mahal_2d, max_trn_innovation_mahal_, dx_innov, dy_innov);
        if (corr_diag_pub_) {
            const int64_t src_ns =
                static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL + msg->header.stamp.nanosec;
            const int64_t recv_ns = this->get_clock()->now().nanoseconds();
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "{\"seq\":%lu,\"src_ns\":%ld,\"recv_ns\":%ld,\"src\":\"trn_gated\",\"trn_fac\":false,\"gated\":true,\"gate_reason\":\"mahal_innovation\",\"mahal\":%.3f,\"dist_kf\":%.3f,\"pred_var\":%.4f,\"corr_xyzy\":[%.4f,%.4f,%.4f,%.4f],\"pred_map\":[%.4f,%.4f]}",
                static_cast<unsigned long>(++trn_corr_seq_), static_cast<long>(src_ns), static_cast<long>(recv_ns),
                mahal_2d, dist_since_kf, pred_var, pos.x, pos.y, pos.z, trn_rot.yaw(), pred_map_pose.x(), pred_map_pose.y());
            std_msgs::msg::String dmsg;
            dmsg.data = buf;
            corr_diag_pub_->publish(dmsg);
        }
        return;
    }

    // Call mathematical core to execute iSAM2 optimization update
    const double now_s = this->get_clock()->now().seconds();
    double term_vx = std::numeric_limits<double>::quiet_NaN();
    bool wheel_fresh = false;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        wheel_fresh = wheel_state_.is_fresh(now_s, wheel_stale_timeout_s_);
        term_vx = wheel_fresh ? wheel_state_.last_valid_value : std::numeric_limits<double>::quiet_NaN();
    }
    std::cerr << "[DIAG] trn_callback: CALLING add_global_correction" << std::endl;
    const gtsam::Pose3 opt_pose = fuser_->add_global_correction(
        trn_pose,
        trn_covariance,
        wheel_delta,
        mean_wheel_accel,
        mean_imu_accel,
        aligned_ahrs_rot,
        term_vx,
        wheel_fresh
    );
    last_keyframe_sim_time_ = now_s;
    std::cerr << "[DIAG] trn_callback: add_global_correction RETURNED" << std::endl;

    gtsam::Pose3 odom_snap;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        // Snapshot the current pure odom state as the anchor for the next interval
        odom_at_last_keyframe_ = pure_odom_to_base_;
        odom_at_last_trn_kf_ = pure_odom_to_base_;
        odom_snap = pure_odom_to_base_;

        // Reset acceleration accumulators
        accel_accum_.reset();
    }

    if (corr_diag_pub_) {
        const auto cd = fuser_->get_last_correction_diagnostics();
        const auto frames = localization_frames(opt_pose, odom_snap);
        const int64_t src_ns =
            static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL + msg->header.stamp.nanosec;
        const int64_t recv_ns = this->get_clock()->now().nanoseconds();
        auto fn = [](double v, int p = 4) -> std::string {
            if (!std::isfinite(v)) return "null";
            char b[48];
            std::snprintf(b, sizeof(b), "%.*f", p, v);
            return std::string(b);
        };
        std::string js;
        js.reserve(896);
        js += "{\"seq\":" + std::to_string(++trn_corr_seq_);
        js += ",\"src_ns\":" + std::to_string(src_ns);
        js += ",\"recv_ns\":" + std::to_string(recv_ns);
        js += ",\"kf\":" + std::to_string(cd.keyframe_idx);
        js += ",\"n_fac\":" + std::to_string(cd.factor_count);
        js += ",\"corr_xyzy\":[" + fn(pos.x) + "," + fn(pos.y) + "," + fn(pos.z) + "," + fn(trn_rot.yaw()) + "]";
        js += ",\"cov_raw_d\":[" + fn(ros_cov(0,0)) + "," + fn(ros_cov(1,1)) + "," + fn(ros_cov(2,2)) + "," + fn(ros_cov(5,5)) + "]";
        js += ",\"cov_scl_d\":[" + fn(trn_covariance(3,3)) + "," + fn(trn_covariance(4,4)) + "," + fn(trn_covariance(5,5)) + "," + fn(trn_covariance(2,2)) + "]";
        js += ",\"prev_opt\":[" + fn(cd.prev_opt_x) + "," + fn(cd.prev_opt_y) + "," + fn(cd.prev_opt_z) + "," + fn(cd.prev_opt_yaw) + "]";
        js += ",\"prev_v\":[" + fn(cd.prev_vx) + "," + fn(cd.prev_vy) + "," + fn(cd.prev_vz) + "]";
        js += ",\"pred_xyzy\":[" + fn(cd.pred_x) + "," + fn(cd.pred_y) + "," + fn(cd.pred_z) + "," + fn(cd.pred_yaw) + "]";
        js += ",\"pred_v\":[" + fn(cd.pred_vx) + "," + fn(cd.pred_vy) + "," + fn(cd.pred_vz) + "]";
        js += ",\"whl_d\":[" + fn(wheel_delta.x()) + "," + fn(wheel_delta.y()) + "," + fn(wheel_delta.rotation().yaw()) + "]";
        js += ",\"imu_dt\":" + fn(cd.imu_preint_dt_s, 3);
        js += ",\"imu_n\":" + std::to_string(cd.imu_sample_count);
        js += ",\"imu_gap\":" + std::string(cd.imu_gap_guarded ? "true" : "false");
        js += ",\"gap_wvel\":" + std::string(cd.imu_gap_vel_from_wheel ? "true" : "false");
        js += ",\"gap_vsrc\":\"" + cd.gap_vel_source + "\"";
        js += ",\"src\":\"trn\"";
        js += ",\"trn_fac\":" + std::string(cd.has_trn_prior ? "true" : "false");
        js += ",\"use_z\":" + std::string(use_trn_z_prior_ ? "true" : "false");
        js += ",\"use_yaw\":" + std::string(use_trn_yaw_prior_ ? "true" : "false");
        js += ",\"gated\":false,\"mahal\":" + fn(mahal_2d, 3);
        js += ",\"dist_kf\":" + fn(dist_since_kf, 3);
        js += ",\"opt_xyzy\":[" + fn(cd.opt_x) + "," + fn(cd.opt_y) + "," + fn(cd.opt_z) + "," + fn(cd.opt_yaw) + "]";
        js += ",\"opt_v\":[" + fn(cd.opt_vx) + "," + fn(cd.opt_vy) + "," + fn(cd.opt_vz) + "]";
        js += ",\"bias_a\":[" + fn(cd.bias_ax) + "," + fn(cd.bias_ay) + "," + fn(cd.bias_az) + "]";
        js += ",\"bias_g\":[" + fn(cd.bias_gx) + "," + fn(cd.bias_gy) + "," + fn(cd.bias_gz) + "]";
        js += ",\"mean_wa\":" + fn(cd.mean_wheel_accel) + ",\"mean_ia\":" + fn(cd.mean_imu_accel);
        js += ",\"whl_sig_x\":" + fn(cd.wheel_sigma_x, 3);
        js += ",\"gcomp\":" + std::string(gravity_compensate_slip_ ? "true" : "false");
        js += ",\"map_odom\":[" + fn(frames.map_to_odom.x()) + "," + fn(frames.map_to_odom.y()) + "," + fn(frames.map_to_odom.rotation().yaw()) + "]";
        js += ",\"map_odom_z\":" + fn(frames.map_to_odom.z());
        js += ",\"opt_ms\":" + fn(cd.opt_duration_ms, 2);
        js += ",\"slip\":" + std::string(cd.slip_active ? "true" : "false");
        js += ",\"whl_st\":\"" + std::string(accel_status_label(wheel_status)) + "\"";
        js += ",\"imu_st\":\"" + std::string(accel_status_label(imu_status)) + "\"";
        js += ",\"finite\":" + std::string(cd.all_finite ? "true" : "false") + "}";
        std_msgs::msg::String dmsg;
        dmsg.data = std::move(js);
        corr_diag_pub_->publish(dmsg);
    }
}


void FuserNode::publish_odometry()
{
    if (this->get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE || !imu_initialized_) {
        return;
    }

    rclcpp::Time now = this->get_clock()->now();
    const double now_s = now.seconds();

    gtsam::Pose3 wheel_delta;
    gtsam::Pose3 local_pure_odom;
    double current_vx = 0.0;
    double current_vx_var = 1e6;
    double current_omega_z = 0.0;
    double current_wz_var = 1e6;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        wheel_delta = odom_at_last_keyframe_.between(pure_odom_to_base_);
        local_pure_odom = pure_odom_to_base_;
        if (wheel_state_.is_fresh(now_s, wheel_stale_timeout_s_)) {
            // Task 64 P4: Publish the effective integrated velocity so suppressed-translation
            // samples never emit a nonzero forward twist alongside a stationary continuous pose.
            current_vx = std::isfinite(last_effective_vx_) ? last_effective_vx_ : 0.0;
            current_vx_var = std::isfinite(wheel_state_.last_valid_var) ? wheel_state_.last_valid_var : 0.01;
        }
        if (imu_state_.is_fresh(now_s, imu_stale_timeout_s_)) {
            current_omega_z = last_imu_omega_z_;
            current_wz_var = 0.01;
        }
    }

    // Get current high-frequency dead-reckoned state from math core using true wheel odometry
    gtsam::Pose3 map_to_base = fuser_->get_current_pose(wheel_delta);

    // Independent local-only keyframe maintenance when no TRN correction arrives
    // for local_keyframe_period_s_ (keeps preintegration bounded with zero TRN publisher).
    if (local_keyframe_period_s_ > 0.0) {
        if (last_keyframe_sim_time_ < 0.0) {
            last_keyframe_sim_time_ = now_s;
        } else if ((now_s - last_keyframe_sim_time_) >= local_keyframe_period_s_) {
            double mean_wa = 0.0, mean_ia = 0.0, term_vx = std::numeric_limits<double>::quiet_NaN();
            bool wheel_fresh = false;
            gtsam::Pose3 wd_snap;
            gtsam::Rot3 ahrs_snap;
            {
                std::lock_guard<std::mutex> lock(state_mtx_);
                mean_wa = accel_accum_.mean_wheel_accel();
                mean_ia = accel_accum_.mean_imu_accel();
                wd_snap = odom_at_last_keyframe_.between(pure_odom_to_base_);
                wheel_fresh = wheel_state_.is_fresh(now_s, wheel_stale_timeout_s_);
                term_vx = wheel_fresh ? wheel_state_.last_valid_value : std::numeric_limits<double>::quiet_NaN();
                ahrs_snap = gtsam::Rot3::Ypr(
                    last_ahrs_rot_.yaw() - ahrs_yaw_offset_,
                    last_ahrs_rot_.pitch(),
                    last_ahrs_rot_.roll());
            }
            const gtsam::Pose3 opt_local = fuser_->add_local_keyframe(
                wd_snap, mean_wa, mean_ia, ahrs_snap, term_vx, wheel_fresh);
            last_keyframe_sim_time_ = now_s;
            gtsam::Pose3 odom_snap_l;
            {
                std::lock_guard<std::mutex> lock(state_mtx_);
                odom_at_last_keyframe_ = pure_odom_to_base_;
                odom_snap_l = pure_odom_to_base_;
                accel_accum_.reset();
                wheel_delta = gtsam::Pose3();
                local_pure_odom = odom_snap_l;
            }
            map_to_base = opt_local;
            if (corr_diag_pub_) {
                const auto cd = fuser_->get_last_correction_diagnostics();
                const auto lf = localization_frames(opt_local, odom_snap_l);
                const int64_t rns = now.nanoseconds();
                auto fn = [](double v, int p = 4) -> std::string {
                    if (!std::isfinite(v)) return "null";
                    char b[48]; std::snprintf(b, sizeof(b), "%.*f", p, v); return std::string(b);
                };
                std::string js;
                js.reserve(512);
                js += "{\"seq\":" + std::to_string(++trn_corr_seq_);
                js += ",\"src_ns\":" + std::to_string(rns);
                js += ",\"recv_ns\":" + std::to_string(rns);
                js += ",\"kf\":" + std::to_string(cd.keyframe_idx);
                js += ",\"n_fac\":" + std::to_string(cd.factor_count);
                js += ",\"src\":\"local\",\"trn_fac\":false,\"gated\":false";
                js += ",\"prev_opt\":[" + fn(cd.prev_opt_x) + "," + fn(cd.prev_opt_y) + "," + fn(cd.prev_opt_z) + "," + fn(cd.prev_opt_yaw) + "]";
                js += ",\"pred_xyzy\":[" + fn(cd.pred_x) + "," + fn(cd.pred_y) + "," + fn(cd.pred_z) + "," + fn(cd.pred_yaw) + "]";
                js += ",\"whl_d\":[" + fn(wd_snap.x()) + "," + fn(wd_snap.y()) + "," + fn(wd_snap.rotation().yaw()) + "]";
                js += ",\"imu_dt\":" + fn(cd.imu_preint_dt_s, 3);
                js += ",\"imu_n\":" + std::to_string(cd.imu_sample_count);
                js += ",\"imu_gap\":" + std::string(cd.imu_gap_guarded ? "true" : "false");
                js += ",\"gap_wvel\":" + std::string(cd.imu_gap_vel_from_wheel ? "true" : "false");
                js += ",\"gap_vsrc\":\"" + cd.gap_vel_source + "\"";
                js += ",\"opt_xyzy\":[" + fn(cd.opt_x) + "," + fn(cd.opt_y) + "," + fn(cd.opt_z) + "," + fn(cd.opt_yaw) + "]";
                js += ",\"opt_v\":[" + fn(cd.opt_vx) + "," + fn(cd.opt_vy) + "," + fn(cd.opt_vz) + "]";
                js += ",\"bias_a\":[" + fn(cd.bias_ax) + "," + fn(cd.bias_ay) + "," + fn(cd.bias_az) + "]";
                js += ",\"bias_g\":[" + fn(cd.bias_gx) + "," + fn(cd.bias_gy) + "," + fn(cd.bias_gz) + "]";
                js += ",\"mean_wa\":" + fn(cd.mean_wheel_accel) + ",\"mean_ia\":" + fn(cd.mean_imu_accel);
                js += ",\"whl_sig_x\":" + fn(cd.wheel_sigma_x, 3);
                js += ",\"gcomp\":" + std::string(gravity_compensate_slip_ ? "true" : "false");
                js += ",\"map_odom\":[" + fn(lf.map_to_odom.x()) + "," + fn(lf.map_to_odom.y()) + "," + fn(lf.map_to_odom.rotation().yaw()) + "]";
                js += ",\"opt_ms\":" + fn(cd.opt_duration_ms, 2);
                js += ",\"slip\":" + std::string(cd.slip_active ? "true" : "false");
                js += ",\"finite\":" + std::string(cd.all_finite ? "true" : "false") + "}";
                std_msgs::msg::String dmsg;
                dmsg.data = std::move(js);
                corr_diag_pub_->publish(dmsg);
            }
        }
    }

    // Dynamically compute the jump-correction TF (map -> odom)
    const auto frames = localization_frames(map_to_base, local_pure_odom);
    const gtsam::Pose3& map_to_odom = frames.map_to_odom;
    const gtsam::Rot3& odom_rot = frames.odom_to_base.rotation();

    // Publish high-frequency filtered Odometry using the continuous odom frame
    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp = now;
    odom_msg.header.frame_id = odom_frame_;
    odom_msg.child_frame_id = base_frame_;

    const auto& t = local_pure_odom.translation();
    const auto& q = odom_rot.toQuaternion();

    odom_msg.pose.pose.position.x = t.x();
    odom_msg.pose.pose.position.y = t.y();
    odom_msg.pose.pose.position.z = t.z();
    odom_msg.pose.pose.orientation.x = q.x();
    odom_msg.pose.pose.orientation.y = q.y();
    odom_msg.pose.pose.orientation.z = q.z();
    odom_msg.pose.pose.orientation.w = q.w();

    // Odometry twist is expressed in child_frame_id (base), not map axes.
    // Stale/unavailable velocity NEVER leaks a stored prior speed; covariance carries sentinel 1e6.
    odom_msg.twist.twist.linear.x = current_vx;
    odom_msg.twist.twist.angular.z = current_omega_z;
    odom_msg.twist.covariance[0] = current_vx_var;
    odom_msg.twist.covariance[35] = current_wz_var;

    odom_pub_->publish(odom_msg);

    // Broadcast continuous high-frequency odom -> base TF
    geometry_msgs::msg::TransformStamped tf_msg;
    tf_msg.header.stamp = now;
    tf_msg.header.frame_id = odom_frame_;
    tf_msg.child_frame_id = base_frame_;

    tf_msg.transform.translation.x = t.x();
    tf_msg.transform.translation.y = t.y();
    tf_msg.transform.translation.z = t.z();
    tf_msg.transform.rotation.x = q.x();
    tf_msg.transform.rotation.y = q.y();
    tf_msg.transform.rotation.z = q.z();
    tf_msg.transform.rotation.w = q.w();

    tf_broadcaster_->sendTransform(tf_msg);

    // Broadcast authoritative map -> odom TF continuously
    geometry_msgs::msg::TransformStamped map_tf;
    map_tf.header.stamp = now;
    map_tf.header.frame_id = map_frame_;
    map_tf.child_frame_id = odom_frame_;

    const auto& mt = map_to_odom.translation();
    const auto& mq = map_to_odom.rotation().toQuaternion();

    map_tf.transform.translation.x = mt.x();
    map_tf.transform.translation.y = mt.y();
    map_tf.transform.translation.z = mt.z();
    map_tf.transform.rotation.x = mq.x();
    map_tf.transform.rotation.y = mq.y();
    map_tf.transform.rotation.z = mq.z();
    map_tf.transform.rotation.w = mq.w();

    tf_broadcaster_->sendTransform(map_tf);

    if (imu_stats_pub_ && (++imu_stats_tick_ % 25 == 0)) {
        SensorFreshnessState st;
        {
            std::lock_guard<std::mutex> lock(state_mtx_);
            st = imu_state_;
        }
        const double elapsed_valid =
            (std::isfinite(st.first_valid_time_s) && std::isfinite(st.last_valid_time_s))
                ? (st.last_valid_time_s - st.first_valid_time_s)
                : 0.0;
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "{\"sim_s\":%.6f,\"rx\":%lu,\"init\":%lu,\"integrate\":%lu,\"dup\":%lu,"
            "\"rev\":%lu,\"invalid\":%lu,\"reanchor\":%lu,\"clock_reset\":%lu,"
            "\"sum_dt_s\":%.6f,\"elapsed_valid_s\":%.6f}",
            now_s,
            static_cast<unsigned long>(st.rx_count),
            static_cast<unsigned long>(st.init_count),
            static_cast<unsigned long>(st.integrate_count),
            static_cast<unsigned long>(st.dup_count),
            static_cast<unsigned long>(st.rev_count),
            static_cast<unsigned long>(st.invalid_count),
            static_cast<unsigned long>(st.reanchor_count),
            static_cast<unsigned long>(st.clock_reset_count),
            st.sum_integrated_dt_s,
            elapsed_valid);
        std_msgs::msg::String sm;
        sm.data = buf;
        imu_stats_pub_->publish(sm);
    }
}

} // namespace ugv_estimation

int main(int argc, char** argv)
{
    // Install crash handler BEFORE anything else
    signal(SIGSEGV, crash_handler);
    signal(SIGABRT, crash_handler);
    signal(SIGFPE,  crash_handler);
    signal(SIGBUS,  crash_handler);

    // ─── [DIAG] tracing gate ─────────────────────────────────────────────
    // The [DIAG] traces in this node and in se3_fuser_core use
    // `std::cerr << ... << std::endl`, which is UNBUFFERED and flushes on every
    // line. At the 3 Hz TRN correction rate that is ~45 synchronous terminal
    // writes per cycle, which blocked this node's single-threaded executor and
    // starved the 50 Hz TF publish. Nav2 then saw map->odom gaps up to ~1.7 s
    // ("Transform data too old when converting from map to odom") and aborted
    // its controller and costmap updates.
    //
    // Redirecting std::cerr to /dev/null keeps every trace statement intact but
    // removes the terminal I/O cost. This changes LOGGING ONLY -- no estimation
    // math is affected. Re-enable with SILENT_SENTRY_FUSER_DIAG=1.
    // Note: the crash handler above writes via raw write(STDERR_FILENO, ...)
    // and RCLCPP_* logging uses the C stderr stream, so both are unaffected.
    static std::ofstream diag_sink;
    if (std::getenv("SILENT_SENTRY_FUSER_DIAG") == nullptr) {
        diag_sink.open("/dev/null");
        if (diag_sink.is_open()) {
            std::cerr.rdbuf(diag_sink.rdbuf());
        }
    } else {
        std::cerr << "[DIAG] fuser_node main(): crash handler installed" << std::endl;
    }

    rclcpp::init(argc, argv);
    auto node = std::shared_ptr<ugv_estimation::FuserNode>(new ugv_estimation::FuserNode());
    rclcpp::spin(node->get_node_base_interface());
    rclcpp::shutdown();
    return 0;
}
