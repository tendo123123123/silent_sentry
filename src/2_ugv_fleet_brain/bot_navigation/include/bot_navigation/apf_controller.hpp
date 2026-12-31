// Artificial Potential Field (APF) controller plugin for Nav2.
//
// Replaces RPP + costmap collision detection with a reactive controller that
// reads pre-filtered 3D LiDAR (/scan/obstacles) and IMU directly.
//
// Three force components:
//   1. Attractive: unit vector toward goal
//   2. Repulsive: inverse-square push from nearby obstacle points (2D projected)
//   3. Slope: IMU pitch-based repulsion to avoid non-traversable dunes
//
// Resultant force guides selection of footprint-checked Ackermann arcs.
// Only the next (v, delta) command is executed before recomputing.
// Minimum turning radius is enforced; no costmap is consulted.
//
// SENSOR FRAME GEOMETRY (from URDF):
//   laser_link is at (x=0.60, z=0.84) relative to base_footprint.
//   The /scan/obstacles cloud is in laser_link frame, so:
//     - z=0 in sensor frame = 0.84m above ground
//     - z=-0.84 in sensor frame = ground level
//     - A 0.3m rock on flat ground → z ≈ -0.54 in sensor frame
//   All height thresholds must be in sensor frame (z_sensor = z_ground - 0.84).
//   The sensor_height parameter captures this offset.
#ifndef BOT_NAVIGATION__APF_CONTROLLER_HPP_
#define BOT_NAVIGATION__APF_CONTROLLER_HPP_

#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <unordered_map>

#include <rclcpp/rclcpp.hpp>
#include <nav2_core/controller.hpp>
#include <nav2_costmap_2d/costmap_2d_ros.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <bot_navigation/ackermann_avoidance.hpp>
#include <bot_navigation/geofence_supervisor.hpp>

namespace bot_navigation {

class APFController : public nav2_core::Controller {
 public:
  APFController() = default;
  ~APFController() override = default;

  // nav2_core::Controller interface
  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
    std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;

  void activate() override;
  void deactivate() override;
  void cleanup() override;

  void setPlan(const nav_msgs::msg::Path & path) override;

  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity,
    nav2_core::GoalChecker * goal_checker) override;

  void setSpeedLimit(const double & speed_limit, const bool & percentage) override;

 private:
  // Callbacks
  void scanCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);
  void sessionStateCallback(const std_msgs::msg::String::SharedPtr msg);
  void corrDiagCallback(const std_msgs::msg::String::SharedPtr msg);
  void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
  bool pointInGeofence(double x, double y, const std::vector<ObstaclePoint> & poly) const;
  double footprintSignedDistance(double x, double y, double yaw,
                                 const std::vector<ObstaclePoint> & poly,
                                 double margin_m) const;
  static bool segmentsIntersect(const ObstaclePoint & a1, const ObstaclePoint & a2,
                                const ObstaclePoint & b1, const ObstaclePoint & b2);
  static bool footprintContainedExact(const std::array<ObstaclePoint, 4> & corners,
                                      const std::vector<ObstaclePoint> & poly);

  // Force computation
  using Vec2 = ObstaclePoint;
  Vec2 computeAttractive(double robot_x, double robot_y, double goal_x, double goal_y) const;
  Vec2 computeRepulsive(double robot_x, double robot_y, double robot_yaw,
                         const std::vector<Vec2> & obstacles_robot_frame) const;
  Vec2 computeSlopeForce(double pitch) const;

  // Extract 2D obstacle positions in robot frame from the latest point cloud
  std::vector<Vec2> extractObstacles2D(
    const sensor_msgs::msg::PointCloud2 & cloud) const;

  // Node / TF
  rclcpp_lifecycle::LifecycleNode::WeakPtr node_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::string plugin_name_;
  rclcpp::Logger logger_{rclcpp::get_logger("APFController")};

  // Subscriptions & diagnostics publisher
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr state_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr corr_diag_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diag_pub_;
  rclcpp::Time last_diag_stamp_{0, 0, RCL_ROS_TIME};

  // Latest sensor data (thread-safe)
  sensor_msgs::msg::PointCloud2::SharedPtr latest_scan_;
  std::mutex scan_mutex_;
  double latest_pitch_{0.0};
  rclcpp::Time latest_imu_stamp_{0, 0, RCL_ROS_TIME};
  bool imu_received_{false};
  std::mutex imu_mutex_;

  // Goal (endpoint of the path from GoalToPath)
  geometry_msgs::msg::PoseStamped goal_;
  bool goal_set_{false};

  // ---- APF Parameters ----
  // Attractive
  double k_att_{1.0};

  // Repulsive
  double k_rep_{0.8};
  double influence_distance_{4.0};     // d0: obstacles beyond this are ignored

  // Slope
  double k_slope_{2.0};
  double pitch_threshold_{0.21};       // ~12 degrees

  // Ackermann
  double max_linear_vel_{0.5};
  double min_turning_radius_{3.36};
  double wheelbase_{0.9};
  double max_steer_angle_;             // computed from wheelbase / min_turning_radius
  double approach_distance_{4.0};
  double creep_speed_{0.08};
  double sensor_timeout_{2.0};
  double avoidance_horizon_{6.0};
  double avoidance_speed_{0.25};
  double reverse_speed_{0.15};
  double reverse_max_time_{10.0};
  // Configurable Task 48 clear-turn speed (default OFF preserves exact baseline)
  bool enable_clear_turn_speed_{false};
  double clear_turn_speed_{0.25};
  double clear_turn_min_clearance_{0.5};
  double clear_turn_heading_deg_{60.0};
  double clear_turn_heading_rad_{60.0 * M_PI / 180.0};
  // Task 50: continuous estimated-footprint geofence protection & curved reverse
  bool enable_geofence_protection_{false};
  bool enable_geofence_supervisor_{false};
  bool enable_curved_reverse_{false};
  bool enable_short_escape_arcs_{false};
  double geofence_margin_m_{0.6};
  double geofence_uncertainty_gain_{0.0};
  double geofence_max_margin_m_{2.5};
  double geofence_drift_rate_mps_{0.05};
  double geofence_max_trn_age_s_{90.0};
  std::string geofence_frame_{"map"};
  std::string geofence_state_topic_{"sblp/session_state"};
  std::string corr_diag_topic_{"fuser/correction_diag"};
  std::string joint_state_topic_{"joint_states"};
  std::mutex geofence_mutex_;
  std::vector<ObstaclePoint> geofence_poly_;
  int geofence_poly_ver_{-1};
  double last_trn_corr_s_{-1.0};
  double last_trn_jump_m_{0.0};
  double last_trn_innov_m_{0.0};
  int64_t last_trn_seq_{-1};
  double activation_s_{-1.0};
  double last_valid_js_s_{-1.0};
  bool js_received_valid_{false};
  double js_stale_timeout_s_{1.0};
  GeofenceSupervisor gf_supervisor_;
  GeofenceSupervisor::State last_gf_state_{GeofenceSupervisor::State::NORMAL};
  AckermannAvoidance avoidance_;
  rclcpp::Time reverse_started_{0, 0, RCL_ROS_TIME};
  bool reversing_{false};
  struct RememberedObstacle { double x, y, stamp; };
  std::unordered_map<uint64_t, RememberedObstacle> nearby_obstacles_;
  std::string obstacle_memory_frame_;
  bool input_is_obstacle_cloud_{true};

  // Sensor geometry — height of laser_link above ground level.
  // From URDF: base_footprint → base_link (+0.175) → lidar_mast (+0.2075)
  //            → lidar_base (+0.431) → laser_link (+0.027) = 0.8405m total.
  // In sensor frame: ground is at z = -sensor_height_.
  // A rock of height h_rock (above ground) appears at z = h_rock - sensor_height_.
  double sensor_height_{0.84};

  // Sensor x-offset from base_footprint center.
  // From URDF: lidar_mast is at x=0.60 from base_link ≈ base_footprint.
  // Points in sensor frame must be shifted by this offset to get base_footprint x.
  double sensor_x_offset_{0.60};

  // Sensor filtering — thresholds in GROUND frame (meters above ground).
  // Internally converted to sensor frame using sensor_height_.
  double obstacle_height_min_{0.15};   // min obstacle height above ground (m)
  double obstacle_height_max_{2.0};    // max obstacle height above ground (m)
  double obstacle_range_max_{8.0};     // only consider obstacles within this range
  double ground_clearance_{0.3};       // height above per-sector ground for adaptive filter
  std::string scan_topic_{"/scan/obstacles"};  // pre-filtered by ugv_obstacle
  std::string imu_topic_{"/imu"};

  // Speed limit override
  double speed_limit_{0.0};
  bool speed_limit_is_pct_{false};

  // Transform tolerance
  double transform_tolerance_{2.0};
};

}  // namespace bot_navigation

#endif  // BOT_NAVIGATION__APF_CONTROLLER_HPP_
