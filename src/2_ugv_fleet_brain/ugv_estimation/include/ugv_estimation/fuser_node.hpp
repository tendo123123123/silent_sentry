/**
 * @file fuser_node.hpp
 * @brief High-frequency SE(3) pose estimation ROS 2 lifecycle node wrapping the fuser core.
 * @author Silent Sentry Robotics Team
 * @date June 2026
 */

#ifndef UGV_ESTIMATION__FUSER_NODE_HPP_
#define UGV_ESTIMATION__FUSER_NODE_HPP_

#include "ugv_estimation/fuser_stats.hpp"
#include "ugv_estimation/se3_fuser_core.hpp"
#include "ugv_estimation/stall_gate.hpp"

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include <memory>
#include <string>

namespace ugv_estimation {

/**
 * @class FuserNode
 * @brief ROS 2 Lifecycle Node wrapping the SE3FuserCore.
 * 
 * Implements Layer 1 of the architecture. Its responsibilities are strictly limited to:
 * 1. Handling ROS 2 lifecycle states (Configure, Activate, Deactivate, Cleanup, Shutdown).
 * 2. Converting incoming ROS 2 sensor messages (IMU, Wheel Odom, TRN) into pure Eigen/GTSAM types.
 * 3. Broadcasting the single authoritative map -> odom TF and publishing filtered high-frequency odometry.
 * 
 * Inside this class, NO core SLAM or kinematics mathematics are computed directly; 
 * all execution is delegated to Layer 2 (SE3FuserCore).
 */
class FuserNode : public rclcpp_lifecycle::LifecycleNode {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /**
     * @brief Construct a new FuserNode lifecycle node.
     * @param options ROS 2 node options.
     */
    explicit FuserNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

    /**
     * @brief Destructor. Cleans up callbacks, subscribers, and publishers.
     */
    ~FuserNode() override = default;

    /**
     * @brief Lifecycle configure callback.
     * 
     * In this stage:
     * - Parameter files are parsed.
     * - Memory is preallocated.
     * - Core math engine (SE3FuserCore) is constructed and configured.
     * - ROS Publishers, subscribers, and TF broadcasters are declared.
     */
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
    on_configure(const rclcpp_lifecycle::State& state) override;

    /**
     * @brief Lifecycle activate callback.
     * 
     * In this stage:
     * - Dynamic subscribers are registered.
     * - Publishers are activated.
     * - GTSAM solver state is anchored at zero-pose.
     */
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
    on_activate(const rclcpp_lifecycle::State& state) override;

    /**
     * @brief Lifecycle deactivate callback.
     * 
     * In this stage:
     * - Subscribers are torn down.
     * - Publishers are transitionally disabled.
     */
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
    on_deactivate(const rclcpp_lifecycle::State& state) override;

    /**
     * @brief Lifecycle cleanup callback.
     * 
     * Releases preallocated fuser buffers and core handles.
     */
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
    on_cleanup(const rclcpp_lifecycle::State& state) override;

    /**
     * @brief Lifecycle shutdown callback.
     * 
     * Safely closes open communication threads and handles.
     */
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
    on_shutdown(const rclcpp_lifecycle::State& state) override;

private:
    /**
     * @brief 400Hz IMU callback. Converts ROS message and integrates measurement in core.
     * @param msg ROS 2 sensor_msgs::msg::Imu shared pointer.
     */
    void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr msg);

    /**
     * @brief Wheel odometry callback. Handles raw encoder tick displacement.
     * @param msg ROS 2 nav_msgs::msg::Odometry shared pointer.
     */
    void wheel_callback(const nav_msgs::msg::Odometry::ConstSharedPtr msg);

    /**
     * @brief Low-frequency Terrain-Referenced Navigation (TRN) loop closure callback.
     * @param msg ROS 2 geometry_msgs::msg::PoseWithCovarianceStamped shared pointer.
     * 
     * When a match occurs, converts the TRN global pose to gtsam::Pose3, evaluates
     * the slip gate, triggers iSAM2 factor graph optimization in SE3FuserCore, and 
     * broadcasts the resulting map -> odom TF translation and rotation.
     */
    void trn_callback(const geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr msg);

    /**
     * @brief Periodically publishes 50Hz odometry filtered output.
     */
    void publish_odometry();

    // Core SLAM Object (Layer 2)
    std::unique_ptr<SE3FuserCore> fuser_;     ///< Pure C++ mathematical SLAM fuser

    // ROS 2 Communication Handles
    rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_; ///< Odometry publisher
    rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::String>::SharedPtr corr_diag_pub_; ///< Optional correction diagnostic publisher
    rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::String>::SharedPtr imu_stats_pub_; ///< Optional read-only IMU integration stats publisher
    rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::String>::SharedPtr stall_diag_pub_; ///< Optional read-only stall-gate diagnostic publisher
    uint64_t imu_stats_tick_ = 0;
    uint64_t stall_diag_seq_ = 0;
    double last_stall_diag_emit_s_ = -1.0;
    int64_t last_imu_stamp_ns_ = 0;
    bool publish_diagnostics_ = false;
    bool enable_trn_factors_ = true;
    bool use_trn_z_prior_ = true;
    bool use_trn_yaw_prior_ = true;
    bool gravity_compensate_slip_ = true;
    double gravity_mps2_ = 9.81;
    bool accumulate_mahal_dist_across_local_kfs_ = true;
    double trn_cov_scale_ = 1.0;
    double max_trn_innovation_mahal_ = 5.0;
    double local_keyframe_period_s_ = 2.0;
    double wheel_stale_timeout_s_ = 0.5;
    double imu_stale_timeout_s_ = 0.5;
    double last_keyframe_sim_time_ = -1.0;
    uint64_t trn_corr_seq_ = 0;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;                    ///<Authoritative TF broadcaster

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;                   ///< High-rate IMU subscription
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheel_sub_;               ///< Wheel odometry subscription
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr trn_sub_; ///< TRN prior subscription

    rclcpp::TimerBase::SharedPtr pub_timer_;                                           ///< Publishing rate timer

    // Local State Tracking for Accumulators & Explicit Sensor Freshness (Task 32 P1)
    double last_imu_time_;                    ///< Timestamp of last valid IMU msg (integration anchor)
    double last_wheel_time_;                  ///< Timestamp of last valid wheel msg (integration anchor)
    bool imu_initialized_;                     ///< IMU warm-start tracker
    bool wheel_initialized_;                   ///< Wheel valid-init tracker
    SensorFreshnessState wheel_state_;        ///< Explicit wheel freshness/validity/ZUPT tracker
    SensorFreshnessState imu_state_;          ///< Explicit IMU freshness/validity tracker

    gtsam::Rot3 last_ahrs_rot_;               ///< Latest Madgwick filtered orientation
    double ahrs_yaw_offset_;                  ///< Initial yaw offset to align AHRS with Factor Graph

    // Acceleration statistics for the slip-gating filter
    double last_wheel_vx_;                     ///< Last validated raw wheel speed measurement
    double last_effective_vx_ = std::numeric_limits<double>::quiet_NaN(); ///< Last gated speed actually integrated into pure_odom_to_base_
    double last_imu_omega_z_;                  ///< Last finite IMU yaw rate
    bool enable_wheel_spin_stall_gate_ = true; ///< Task 52 P3: physics wheel-vs-IMU yaw stall gate
    WheelImuStallGate stall_gate_;             ///< Task 64 P4: instance-owned gate state (protected by state_mtx_)
    double wheel_spin_stall_accum_s_ = 0.0;    ///< Sustained yaw-rate disagreement accumulator (s)
    bool wheel_spin_stall_active_ = false;     ///< True when phantom wheel-spin translation suppressed
    uint64_t wheel_spin_stall_count_ = 0;      ///< Number of suppressed wheel-spin integration steps
    AccelerationAccumulator accel_accum_;      ///< Independent IMU and wheel acceleration accumulators

    // Frame Names
    std::string map_frame_;                   ///< Global map frame ("map")
    std::string odom_frame_;                  ///< Drifting dead-reckoned frame ("odom")
    std::string base_frame_;                  ///< Vehicle body footprint frame ("base_footprint")
    double initial_map_x_ = 0.0;              ///< Configured one-time initial map prior X (m)
    double initial_map_y_ = 0.0;              ///< Configured one-time initial map prior Y (m)
    double initial_map_z_ = 0.0;              ///< Configured one-time initial map prior Z (m)
    double initial_map_yaw_ = 0.0;            ///< Configured one-time initial map prior yaw (rad)

    // State Tracking
    std::mutex state_mtx_;                    ///< Mutex protecting local odometry state
    gtsam::Pose3 pure_odom_to_base_;          ///< Continuous, jump-free wheel odometry frame
    gtsam::Pose3 odom_at_last_keyframe_;      ///< Snapshot of odom frame at the last graph keyframe
    gtsam::Pose3 odom_at_last_trn_kf_;        ///< Snapshot of odom frame at the last accepted TRN factor
};

} // namespace ugv_estimation

#endif // UGV_ESTIMATION__FUSER_NODE_HPP_
