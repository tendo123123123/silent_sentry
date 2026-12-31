// APF Controller implementation.
//
// Reactive obstacle avoidance via Artificial Potential Fields. No costmap is
// consulted — the controller reads sensors directly.
//
// Obstacle input: /scan/obstacles (pre-filtered by ugv_obstacle via DEM-prior
// ground segmentation). Classification depends on terrain alignment and pose
// accuracy; false ground returns can still reach this controller.
//
// CRITICAL: The point cloud is in sensor frame (laser_link), which is mounted
// at (x=0.60, z=0.84) above base_footprint. All height thresholds are
// specified in "meters above ground" and internally converted to sensor frame:
//     z_sensor = z_ground - sensor_height_
//
// Per-sector ground estimation is available for raw-cloud inputs. It is
// bypassed for obstacle-only input so isolated low obstacles are preserved.
//
// Force model:
//   F_total = F_attractive(goal) + Σ F_repulsive(obstacles) + F_slope(IMU pitch)

#include "bot_navigation/apf_controller.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <regex>

#include <pluginlib/class_list_macros.hpp>
#include <nav2_util/geometry_utils.hpp>
#include <nav2_util/node_utils.hpp>
#include <nav2_util/robot_utils.hpp>
#include <nav2_core/controller_exceptions.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/utils.h>

namespace bot_navigation {

// Number of angular sectors for per-sector ground estimation.
// 36 sectors = 10° each. Enough resolution to separate a narrow rock from
// the surrounding slope while keeping computation trivial.
static constexpr int NUM_SECTORS = 36;
static constexpr double SECTOR_WIDTH = 2.0 * M_PI / NUM_SECTORS;

void APFController::configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
    std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> /*costmap_ros*/) {
  node_ = parent;
  tf_ = tf;
  plugin_name_ = name;

  auto node = node_.lock();
  if (!node) return;
  logger_ = node->get_logger();

  // Declare and read parameters
  nav2_util::declare_parameter_if_not_declared(node, name + ".k_att",
    rclcpp::ParameterValue(1.0));
  nav2_util::declare_parameter_if_not_declared(node, name + ".k_rep",
    rclcpp::ParameterValue(0.8));
  nav2_util::declare_parameter_if_not_declared(node, name + ".influence_distance",
    rclcpp::ParameterValue(4.0));
  nav2_util::declare_parameter_if_not_declared(node, name + ".k_slope",
    rclcpp::ParameterValue(2.0));
  nav2_util::declare_parameter_if_not_declared(node, name + ".pitch_threshold",
    rclcpp::ParameterValue(0.21));
  nav2_util::declare_parameter_if_not_declared(node, name + ".max_linear_vel",
    rclcpp::ParameterValue(0.5));
  nav2_util::declare_parameter_if_not_declared(node, name + ".min_turning_radius",
    rclcpp::ParameterValue(3.36));
  nav2_util::declare_parameter_if_not_declared(node, name + ".wheelbase",
    rclcpp::ParameterValue(0.9));
  // Sensor geometry from URDF
  nav2_util::declare_parameter_if_not_declared(node, name + ".sensor_height",
    rclcpp::ParameterValue(0.84));
  nav2_util::declare_parameter_if_not_declared(node, name + ".sensor_x_offset",
    rclcpp::ParameterValue(0.60));
  // Obstacle height thresholds — in meters above GROUND (not sensor frame)
  nav2_util::declare_parameter_if_not_declared(node, name + ".obstacle_height_min",
    rclcpp::ParameterValue(0.15));
  nav2_util::declare_parameter_if_not_declared(node, name + ".obstacle_height_max",
    rclcpp::ParameterValue(2.0));
  nav2_util::declare_parameter_if_not_declared(node, name + ".obstacle_range_max",
    rclcpp::ParameterValue(8.0));
  nav2_util::declare_parameter_if_not_declared(node, name + ".ground_clearance",
    rclcpp::ParameterValue(0.3));
  nav2_util::declare_parameter_if_not_declared(node, name + ".scan_topic",
    rclcpp::ParameterValue(std::string("/scan/obstacles")));
  nav2_util::declare_parameter_if_not_declared(node, name + ".imu_topic",
    rclcpp::ParameterValue(std::string("/imu")));
  nav2_util::declare_parameter_if_not_declared(node, name + ".transform_tolerance",
    rclcpp::ParameterValue(2.0));

  node->get_parameter(name + ".k_att", k_att_);
  node->get_parameter(name + ".k_rep", k_rep_);
  node->get_parameter(name + ".influence_distance", influence_distance_);
  node->get_parameter(name + ".k_slope", k_slope_);
  node->get_parameter(name + ".pitch_threshold", pitch_threshold_);
  node->get_parameter(name + ".max_linear_vel", max_linear_vel_);
  node->get_parameter(name + ".min_turning_radius", min_turning_radius_);
  node->get_parameter(name + ".wheelbase", wheelbase_);
  node->get_parameter(name + ".sensor_height", sensor_height_);
  node->get_parameter(name + ".sensor_x_offset", sensor_x_offset_);
  node->get_parameter(name + ".obstacle_height_min", obstacle_height_min_);
  node->get_parameter(name + ".obstacle_height_max", obstacle_height_max_);
  node->get_parameter(name + ".obstacle_range_max", obstacle_range_max_);
  node->get_parameter(name + ".ground_clearance", ground_clearance_);
  node->get_parameter(name + ".scan_topic", scan_topic_);
  node->get_parameter(name + ".imu_topic", imu_topic_);
  node->get_parameter(name + ".transform_tolerance", transform_tolerance_);

  auto read_double = [&](const std::string & key, double & value) {
    nav2_util::declare_parameter_if_not_declared(node, name + "." + key,
      rclcpp::ParameterValue(value));
    node->get_parameter(name + "." + key, value);
  };
  read_double("approach_distance", approach_distance_);
  read_double("creep_speed", creep_speed_);
  read_double("sensor_timeout", sensor_timeout_);
  read_double("avoidance_horizon", avoidance_horizon_);
  read_double("avoidance_speed", avoidance_speed_);
  read_double("reverse_speed", reverse_speed_);
  read_double("reverse_max_time", reverse_max_time_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".input_is_obstacle_cloud",
    rclcpp::ParameterValue(true));
  node->get_parameter(name + ".input_is_obstacle_cloud", input_is_obstacle_cloud_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".enable_clear_turn_speed",
    rclcpp::ParameterValue(false));
  node->get_parameter(name + ".enable_clear_turn_speed", enable_clear_turn_speed_);
  read_double("clear_turn_speed", clear_turn_speed_);
  read_double("clear_turn_min_clearance", clear_turn_min_clearance_);
  read_double("clear_turn_heading_deg", clear_turn_heading_deg_);
  clear_turn_heading_rad_ = clear_turn_heading_deg_ * M_PI / 180.0;
  nav2_util::declare_parameter_if_not_declared(node, name + ".enable_geofence_protection",
    rclcpp::ParameterValue(false));
  node->get_parameter(name + ".enable_geofence_protection", enable_geofence_protection_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".enable_geofence_supervisor",
    rclcpp::ParameterValue(false));
  node->get_parameter(name + ".enable_geofence_supervisor", enable_geofence_supervisor_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".enable_curved_reverse",
    rclcpp::ParameterValue(false));
  node->get_parameter(name + ".enable_curved_reverse", enable_curved_reverse_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".enable_short_escape_arcs",
    rclcpp::ParameterValue(false));
  node->get_parameter(name + ".enable_short_escape_arcs", enable_short_escape_arcs_);
  read_double("geofence_margin_m", geofence_margin_m_);
  read_double("geofence_uncertainty_gain", geofence_uncertainty_gain_);
  read_double("geofence_max_margin_m", geofence_max_margin_m_);
  read_double("geofence_drift_rate_mps", geofence_drift_rate_mps_);
  read_double("geofence_max_trn_age_s", geofence_max_trn_age_s_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".corr_diag_topic",
    rclcpp::ParameterValue(std::string("fuser/correction_diag")));
  node->get_parameter(name + ".corr_diag_topic", corr_diag_topic_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".joint_state_topic",
    rclcpp::ParameterValue(std::string("joint_states")));
  node->get_parameter(name + ".joint_state_topic", joint_state_topic_);
  read_double("js_stale_timeout_s", js_stale_timeout_s_);
  {
    GeofenceSupervisor::Config gcfg;
    gcfg.base_margin_m = geofence_margin_m_;
    gcfg.max_margin_m = std::max(geofence_max_margin_m_, geofence_margin_m_);
    gcfg.drift_rate_mps = geofence_drift_rate_mps_;
    gcfg.max_trn_age_s = geofence_max_trn_age_s_;
    gf_supervisor_ = GeofenceSupervisor(gcfg);
  }
  nav2_util::declare_parameter_if_not_declared(node, name + ".geofence_frame",
    rclcpp::ParameterValue(std::string("map")));
  node->get_parameter(name + ".geofence_frame", geofence_frame_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".geofence_state_topic",
    rclcpp::ParameterValue(std::string("sblp/session_state")));
  node->get_parameter(name + ".geofence_state_topic", geofence_state_topic_);
  nav2_util::declare_parameter_if_not_declared(node, name + ".geofence_polygon",
    rclcpp::ParameterValue(std::vector<double>{}));
  std::vector<double> flat_poly;
  node->get_parameter(name + ".geofence_polygon", flat_poly);
  if (flat_poly.size() >= 6 && flat_poly.size() % 2 == 0) {
    std::lock_guard<std::mutex> lock(geofence_mutex_);
    geofence_poly_.clear();
    for (size_t i = 0; i < flat_poly.size(); i += 2) {
      geofence_poly_.push_back({flat_poly[i], flat_poly[i + 1]});
    }
    geofence_poly_ver_ = 0;
  }
  if (k_att_ <= 0 || wheelbase_ <= 0 || min_turning_radius_ <= 0 ||
      approach_distance_ <= 0 || sensor_timeout_ <= 0 || creep_speed_ < 0 ||
      max_linear_vel_ < creep_speed_ || avoidance_horizon_ < 2.0 ||
      avoidance_speed_ <= 0 || reverse_speed_ <= 0 || reverse_max_time_ <= 0 ||
      clear_turn_speed_ <= 0 || clear_turn_min_clearance_ <= 0 ||
      clear_turn_heading_deg_ < 0 || clear_turn_heading_deg_ > 180.0) {
    throw std::invalid_argument("Invalid APF geometry, speed, or timeout parameters");
  }

  // Compute max steering angle from Ackermann geometry: δ_max = atan(L / R_min)
  max_steer_angle_ = std::atan(wheelbase_ / min_turning_radius_);
  AckermannAvoidance::Config avoidance_cfg;
  avoidance_cfg.radius = min_turning_radius_;
  avoidance_cfg.horizon = avoidance_horizon_;
  avoidance_cfg.enable_curved_reverse = enable_curved_reverse_;
  avoidance_cfg.enable_short_escape_arcs = enable_short_escape_arcs_;
  avoidance_ = AckermannAvoidance(avoidance_cfg);

  RCLCPP_INFO(logger_, "APFController configured:");
  RCLCPP_INFO(logger_, "  Forces: k_att=%.2f k_rep=%.2f d0=%.1fm k_slope=%.2f pitch_thresh=%.1f°",
              k_att_, k_rep_, influence_distance_, k_slope_, pitch_threshold_ * 180.0 / M_PI);
  RCLCPP_INFO(logger_, "  Ackermann: max_vel=%.2f R_min=%.2fm L=%.2fm δ_max=%.1f°",
              max_linear_vel_, min_turning_radius_, wheelbase_, max_steer_angle_ * 180.0 / M_PI);
  RCLCPP_INFO(logger_, "  Sensor: height=%.2fm x_offset=%.2fm scan=%s",
              sensor_height_, sensor_x_offset_, scan_topic_.c_str());
  RCLCPP_INFO(logger_, "  Obstacle: h_min=%.2fm h_max=%.2fm (above ground) → "
              "z_sensor=[%.2f, %.2f] ground_clearance=%.2fm",
              obstacle_height_min_, obstacle_height_max_,
              obstacle_height_min_ - sensor_height_,
              obstacle_height_max_ - sensor_height_,
              ground_clearance_);
}

void APFController::activate() {
  auto node = node_.lock();
  if (!node) return;

  // Subscribe to obstacle-filtered point cloud (ground already removed by
  // ugv_obstacle via DEM-prior differencing). Falls back gracefully if the
  // topic is raw /scan/points — the per-sector ground filter handles it.
  scan_sub_ = node->create_subscription<sensor_msgs::msg::PointCloud2>(
    scan_topic_, rclcpp::SensorDataQoS(),
    std::bind(&APFController::scanCallback, this, std::placeholders::_1));

  // Subscribe to IMU for slope/pitch detection
  imu_sub_ = node->create_subscription<sensor_msgs::msg::Imu>(
    imu_topic_, rclcpp::SensorDataQoS(),
    std::bind(&APFController::imuCallback, this, std::placeholders::_1));

  if (enable_geofence_protection_) {
    state_sub_ = node->create_subscription<std_msgs::msg::String>(
      geofence_state_topic_, rclcpp::QoS(10),
      std::bind(&APFController::sessionStateCallback, this, std::placeholders::_1));
    if (enable_geofence_supervisor_) {
      corr_diag_sub_ = node->create_subscription<std_msgs::msg::String>(
        corr_diag_topic_, rclcpp::QoS(20),
        std::bind(&APFController::corrDiagCallback, this, std::placeholders::_1));
      joint_state_sub_ = node->create_subscription<sensor_msgs::msg::JointState>(
        joint_state_topic_, rclcpp::SensorDataQoS(),
        std::bind(&APFController::jointStateCallback, this, std::placeholders::_1));
      std::lock_guard<std::mutex> lock(geofence_mutex_);
      activation_s_ = node->now().seconds();
      last_trn_corr_s_ = -1.0;
      last_trn_jump_m_ = 0.0;
      last_trn_innov_m_ = 0.0;
      last_trn_seq_ = -1;
      js_received_valid_ = false;
      last_valid_js_s_ = -1.0;
    }
  }

  // Read-only throttled controller diagnostics (no behavioral effect)
  diag_pub_ = node->create_publisher<std_msgs::msg::String>(
    "apf/diagnostics", rclcpp::SensorDataQoS());
  last_diag_stamp_ = rclcpp::Time(0, 0, node->get_clock()->get_clock_type());

  RCLCPP_INFO(logger_, "APFController activated: listening on %s and %s (clear_turn=%s %.2fm/s >=%.1fdeg clr>=%.2fm)",
              scan_topic_.c_str(), imu_topic_.c_str(),
              enable_clear_turn_speed_ ? "ON" : "OFF",
              clear_turn_speed_, clear_turn_heading_deg_, clear_turn_min_clearance_);
}

void APFController::deactivate() {
  scan_sub_.reset();
  imu_sub_.reset();
  state_sub_.reset();
  corr_diag_sub_.reset();
  joint_state_sub_.reset();
  diag_pub_.reset();
}

void APFController::cleanup() {
  scan_sub_.reset();
  imu_sub_.reset();
  state_sub_.reset();
  corr_diag_sub_.reset();
  joint_state_sub_.reset();
  diag_pub_.reset();
}

void APFController::setPlan(const nav_msgs::msg::Path & path) {
  if (path.poses.empty()) {
    goal_set_ = false;
    return;
  }
  // Use the LAST pose in the path as the goal (straight-line from GoalToPath)
  goal_ = path.poses.back();
  if (goal_.header.frame_id.empty()) goal_.header.frame_id = path.header.frame_id;
  if (goal_.header.frame_id.empty()) {
    throw nav2_core::InvalidPath("APF goal has no coordinate frame");
  }
  goal_set_ = true;
}

void APFController::setSpeedLimit(const double & speed_limit, const bool & percentage) {
  speed_limit_ = speed_limit;
  speed_limit_is_pct_ = percentage;
}

// ---- Sensor Callbacks ----

void APFController::scanCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
  std::lock_guard<std::mutex> lock(scan_mutex_);
  latest_scan_ = msg;
}

void APFController::imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg) {
  // Extract pitch from IMU quaternion
  const auto & q = msg->orientation;
  double siny_cosp = 2.0 * (q.w * q.x + q.y * q.z);
  double cosy_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
  double roll = std::atan2(siny_cosp, cosy_cosp);

  double sinp = 2.0 * (q.w * q.y - q.z * q.x);
  double pitch = (std::abs(sinp) >= 1.0)
    ? std::copysign(M_PI / 2.0, sinp)
    : std::asin(sinp);
  (void)roll;  // not used currently

  std::lock_guard<std::mutex> lock(imu_mutex_);
  latest_pitch_ = pitch;
  latest_imu_stamp_ = rclcpp::Time(msg->header.stamp);
  imu_received_ = true;
}

void APFController::jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
  if (!msg || msg->name.empty() || msg->velocity.size() != msg->name.size()) return;
  static const char * kReqWheels[4] = {
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
  };
  int found = 0;
  for (int w = 0; w < 4; ++w) {
    for (size_t i = 0; i < msg->name.size(); ++i) {
      if (msg->name[i] == kReqWheels[w]) {
        if (!std::isfinite(msg->velocity[i])) return;
        if (msg->position.size() == msg->name.size() && !std::isfinite(msg->position[i])) return;
        ++found;
        break;
      }
    }
  }
  if (found != 4) return;
  const double now_s = node_.lock() ? node_.lock()->now().seconds() : 0.0;
  std::lock_guard<std::mutex> lock(geofence_mutex_);
  if (last_valid_js_s_ >= 0.0 && now_s < last_valid_js_s_) return;
  js_received_valid_ = true;
  last_valid_js_s_ = now_s;
}

void APFController::corrDiagCallback(const std_msgs::msg::String::SharedPtr msg) {
  // Task 54 P1.3 (fixes Task 53 P0.7): Parse ACTUAL fuser_node.cpp schema:
  //   accepted TRN: trn_fac=true, gated=false, finite=true, pred_xyzy, opt_xyzy, corr_xyzy, seq, src_ns
  const std::string & s = msg->data;
  if (s.find("\"trn_fac\":true") == std::string::npos ||
      s.find("\"gated\":true") != std::string::npos ||
      s.find("\"finite\":false") != std::string::npos) {
    return;
  }
  auto extract_pair = [&](const char * key, double & ox, double & oy) -> bool {
    const std::string pat = std::string("\"") + key + "\"";
    const auto pos = s.find(pat);
    if (pos == std::string::npos) return false;
    static const std::regex pair2_re(R"(\[\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?))");
    std::smatch m;
    const std::string sub = s.substr(pos);
    if (!std::regex_search(sub, m, pair2_re)) return false;
    try {
      ox = std::stod(m[1].str());
      oy = std::stod(m[2].str());
      return std::isfinite(ox) && std::isfinite(oy);
    } catch (...) {
      return false;
    }
  };
  int64_t seq = -1;
  {
    const auto spos = s.find("\"seq\":");
    if (spos != std::string::npos) {
      try { seq = std::stoll(s.substr(spos + 6)); } catch (...) { seq = -1; }
    }
  }
  double px = 0.0, py = 0.0, ox = 0.0, oy = 0.0, cx = 0.0, cy = 0.0;
  const bool has_pred = extract_pair("pred_xyzy", px, py) || extract_pair("pred_map", px, py);
  const bool has_opt = extract_pair("opt_xyzy", ox, oy);
  const bool has_corr = extract_pair("corr_xyzy", cx, cy);
  if (!has_pred || (!has_opt && !has_corr)) return;
  const double applied_jump = has_opt ? std::hypot(ox - px, oy - py) : std::hypot(cx - px, cy - py);
  const double innov = has_corr ? std::hypot(cx - px, cy - py) : applied_jump;
  if (!std::isfinite(applied_jump) || !std::isfinite(innov)) return;
  const double now_s = node_.lock() ? node_.lock()->now().seconds() : 0.0;
  std::lock_guard<std::mutex> lock(geofence_mutex_);
  if (seq >= 0 && last_trn_seq_ >= 0 && seq <= last_trn_seq_) return;  // reject duplicate/out-of-order seq
  if (last_trn_corr_s_ >= 0.0 && now_s < last_trn_corr_s_) return;    // reject timestamp reversal
  if (seq >= 0) last_trn_seq_ = seq;
  last_trn_corr_s_ = now_s;
  last_trn_jump_m_ = applied_jump;
  last_trn_innov_m_ = innov;
}

void APFController::sessionStateCallback(const std_msgs::msg::String::SharedPtr msg) {
  // Parse active_polygon: [[x0, y0], ...] and polygon_version from sblp/session_state JSON.
  const std::string & s = msg->data;
  const auto ppos = s.find("\"active_polygon\"");
  if (ppos == std::string::npos) return;
  const auto lb = s.find('[', ppos);
  if (lb == std::string::npos) return;
  int depth = 0;
  size_t rb = std::string::npos;
  for (size_t i = lb; i < s.size(); ++i) {
    if (s[i] == '[') ++depth;
    else if (s[i] == ']') {
      --depth;
      if (depth == 0) { rb = i; break; }
    }
  }
  if (rb == std::string::npos) return;
  const std::string sub = s.substr(lb, rb - lb + 1);
  static const std::regex pair_re(R"(\[\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\])");
  std::vector<ObstaclePoint> poly;
  for (auto it = std::sregex_iterator(sub.begin(), sub.end(), pair_re);
       it != std::sregex_iterator(); ++it) {
    const double px = std::stod((*it)[1].str());
    const double py = std::stod((*it)[2].str());
    if (!std::isfinite(px) || !std::isfinite(py)) return;
    poly.push_back({px, py});
  }
  if (poly.size() < 3) return;
  int ver = 0;
  const auto vpos = s.find("\"polygon_version\"");
  if (vpos != std::string::npos) {
    const auto cpos = s.find(':', vpos);
    if (cpos != std::string::npos) {
      try { ver = std::stoi(s.substr(cpos + 1)); } catch (...) {}
    }
  }
  std::lock_guard<std::mutex> lock(geofence_mutex_);
  geofence_poly_ = std::move(poly);
  geofence_poly_ver_ = ver;
}

static double ptToSegDist(double px, double py, double ax, double ay, double bx, double by) {
  const double dx = bx - ax, dy = by - ay;
  const double l2 = dx * dx + dy * dy;
  if (l2 <= 1e-18) return std::hypot(px - ax, py - ay);
  const double t = std::clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0);
  return std::hypot(px - (ax + t * dx), py - (ay + t * dy));
}

bool APFController::pointInGeofence(double x, double y, const std::vector<ObstaclePoint> & poly) const {
  const size_t n = poly.size();
  if (n < 3) return false;
  bool inside = false;
  for (size_t i = 0; i < n; ++i) {
    const auto & a = poly[i];
    const auto & b = poly[(i + 1) % n];
    if (ptToSegDist(x, y, a.x, a.y, b.x, b.y) <= 1e-9) return true;
    if ((a.y > y) != (b.y > y)) {
      const double xi = a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
      if (x < xi) inside = !inside;
    }
  }
  return inside;
}

static double segCross(const ObstaclePoint & a, const ObstaclePoint & b,
                       const ObstaclePoint & c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool APFController::segmentsIntersect(
    const ObstaclePoint & a1, const ObstaclePoint & a2,
    const ObstaclePoint & b1, const ObstaclePoint & b2) {
  constexpr double eps = 1e-9;
  const double o1 = segCross(a1, a2, b1);
  const double o2 = segCross(a1, a2, b2);
  const double o3 = segCross(b1, b2, a1);
  const double o4 = segCross(b1, b2, a2);
  if (((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) &&
      ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))) {
    return true;
  }
  return ptToSegDist(b1.x, b1.y, a1.x, a1.y, a2.x, a2.y) <= eps ||
         ptToSegDist(b2.x, b2.y, a1.x, a1.y, a2.x, a2.y) <= eps ||
         ptToSegDist(a1.x, a1.y, b1.x, b1.y, b2.x, b2.y) <= eps ||
         ptToSegDist(a2.x, a2.y, b1.x, b1.y, b2.x, b2.y) <= eps;
}

bool APFController::footprintContainedExact(
    const std::array<ObstaclePoint, 4> & corners,
    const std::vector<ObstaclePoint> & poly) {
  // Exact concave-safe check: all 4 corners inside, NO footprint edge crosses any
  // polygon edge, and NO polygon vertex lies strictly inside the footprint quad.
  if (poly.size() < 3) return false;
  for (size_t i = 0; i < 4; ++i) {
    const auto & c1 = corners[i];
    const auto & c2 = corners[(i + 1) % 4];
    for (size_t j = 0; j < poly.size(); ++j) {
      const auto & e1 = poly[j];
      const auto & e2 = poly[(j + 1) % poly.size()];
      // Proper interior crossing invalidates containment even when all 4 corners are inside!
      constexpr double eps = 1e-9;
      const double o1 = segCross(c1, c2, e1);
      const double o2 = segCross(c1, c2, e2);
      const double o3 = segCross(e1, e2, c1);
      const double o4 = segCross(e1, e2, c2);
      if (((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) &&
          ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))) {
        return false;
      }
    }
  }
  // Check no polygon vertex lies strictly inside the footprint quad (convex CCW corners).
  for (const auto & v : poly) {
    bool inside_quad = true;
    for (size_t i = 0; i < 4; ++i) {
      if (segCross(corners[i], corners[(i + 1) % 4], v) <= 1e-9) {
        inside_quad = false;
        break;
      }
    }
    if (inside_quad) return false;
  }
  return true;
}

double APFController::footprintSignedDistance(
    double x, double y, double yaw,
    const std::vector<ObstaclePoint> & poly,
    double margin_m) const {
  if (poly.size() < 3) return -std::numeric_limits<double>::infinity();
  // ALPHA_FULL_COLLISION_BOUNDS expanded by localization/braking margin_m (CCW order)
  const double xmin = -0.685 - margin_m, xmax = 0.700 + margin_m;
  const double ymin = -0.405 - margin_m, ymax = 0.405 + margin_m;
  const double c = std::cos(yaw), s = std::sin(yaw);
  const std::array<ObstaclePoint, 4> corners{{
    {x + xmin * c - ymin * s, y + xmin * s + ymin * c},
    {x + xmax * c - ymin * s, y + xmax * s + ymin * c},
    {x + xmax * c - ymax * s, y + xmax * s + ymax * c},
    {x + xmin * c - ymax * s, y + xmin * s + ymax * c},
  }};
  double min_d = std::numeric_limits<double>::infinity();
  bool all_in = true;
  for (const auto & pt : corners) {
    const bool in = pointInGeofence(pt.x, pt.y, poly);
    double d_edge = std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < poly.size(); ++j) {
      const auto & e1 = poly[j];
      const auto & e2 = poly[(j + 1) % poly.size()];
      d_edge = std::min(d_edge, ptToSegDist(pt.x, pt.y, e1.x, e1.y, e2.x, e2.y));
    }
    const double sd = in ? d_edge : -d_edge;
    if (!in) all_in = false;
    min_d = std::min(min_d, sd);
  }
  if (!all_in) return min_d;
  // Task 51 P0.9: Exact concave-polygon edge/vertex check.
  if (!footprintContainedExact(corners, poly)) {
    return -1e-3;
  }
  return min_d;
}

// ---- Main Control Loop ----

geometry_msgs::msg::TwistStamped APFController::computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & /*velocity*/,
    nav2_core::GoalChecker * /*goal_checker*/) {
  geometry_msgs::msg::TwistStamped cmd;
  cmd.header.stamp = pose.header.stamp;
  cmd.header.frame_id = pose.header.frame_id;

  if (!goal_set_) {
    RCLCPP_WARN_THROTTLE(logger_, *node_.lock()->get_clock(), 2000,
                          "APF: no goal set, commanding zero velocity");
    return cmd;
  }

  // Nav2 supplies the robot pose in the local costmap frame (odom here).
  // Re-transform the fixed map goal on every cycle as TRN updates map->odom.
  auto stamped_goal = goal_;
  // A fixed map point has no historical timestamp. Use the latest transform
  // rather than the dispatch time or a newer odom stamp than TRN can supply.
  stamped_goal.header.stamp = rclcpp::Time(0);
  geometry_msgs::msg::PoseStamped local_goal;
  if (!nav2_util::transformPoseInTargetFrame(
      stamped_goal, local_goal, *tf_, pose.header.frame_id, transform_tolerance_)) {
    throw nav2_core::ControllerTFError("Cannot transform APF goal into robot pose frame");
  }

  // Robot and goal coordinates now share a frame.
  const double rx = pose.pose.position.x;
  const double ry = pose.pose.position.y;
  const double ryaw = tf2::getYaw(pose.pose.orientation);

  const double gx = local_goal.pose.position.x;
  const double gy = local_goal.pose.position.y;
  const double goal_distance = std::hypot(gx - rx, gy - ry);

  // ---- 1. Attractive force (in robot pose frame) ----
  Vec2 f_att = computeAttractive(rx, ry, gx, gy);

  // ---- 2. Repulsive force (from obstacles, returned in base_footprint frame) ----
  std::vector<Vec2> obs_robot;
  double scan_stamp = 0;
  {
    std::lock_guard<std::mutex> lock(scan_mutex_);
    if (!latest_scan_ ||
        std::abs((node_.lock()->now() - rclcpp::Time(latest_scan_->header.stamp)).seconds()) >
        sensor_timeout_) {
      throw nav2_core::NoValidControl("APF obstacle cloud missing or stale");
    }
    obs_robot = extractObstacles2D(*latest_scan_);
    scan_stamp = rclcpp::Time(latest_scan_->header.stamp).seconds();
  }
  // Preserve recently seen points while they cross the upstream sensor's
  // 1 m self-filter blind zone. Use odom/body transforms, not drifting map XY.
  // Voxel keys bound duplicate density; old points outside the blind zone
  // are not used to invent obstacles that the latest scan has cleared.
  if (obstacle_memory_frame_ != pose.header.frame_id) {
    nearby_obstacles_.clear();
    obstacle_memory_frame_ = pose.header.frame_id;
  }
  const double c_yaw = std::cos(ryaw), s_yaw = std::sin(ryaw);
  for (const auto & p : obs_robot) {
    const double x = rx + c_yaw * p.x - s_yaw * p.y;
    const double y = ry + s_yaw * p.x + c_yaw * p.y;
    const auto ix = static_cast<uint32_t>(static_cast<int32_t>(std::floor(x / 0.15)));
    const auto iy = static_cast<uint32_t>(static_cast<int32_t>(std::floor(y / 0.15)));
    nearby_obstacles_[(static_cast<uint64_t>(ix) << 32) | iy] = {x, y, scan_stamp};
  }
  std::vector<Vec2> remembered;
  for (auto it = nearby_obstacles_.begin(); it != nearby_obstacles_.end();) {
    const auto & p = it->second;
    const double age = node_.lock()->now().seconds() - p.stamp;
    if (age > 8.0 || age < 0) { it = nearby_obstacles_.erase(it); continue; }
    const double dx = p.x - rx, dy = p.y - ry;
    const Vec2 body{c_yaw * dx + s_yaw * dy, -s_yaw * dx + c_yaw * dy};
    if (p.stamp == scan_stamp || std::hypot(body.x - sensor_x_offset_, body.y) < 1.25) {
      remembered.push_back(body);
    }
    ++it;
  }
  obs_robot = std::move(remembered);
  Vec2 f_rep = computeRepulsive(rx, ry, ryaw, obs_robot);

  // ---- 3. Slope force (from IMU, in robot frame) ----
  double pitch;
  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    if (!imu_received_ ||
        std::abs((node_.lock()->now() - latest_imu_stamp_).seconds()) > sensor_timeout_) {
      throw nav2_core::NoValidControl("APF IMU missing or stale");
    }
    pitch = latest_pitch_;
  }
  Vec2 f_slope = computeSlopeForce(pitch);

  // ---- Sum forces ----
  // f_att is in the robot pose frame; f_rep and f_slope are in body frame.
  // Rotate the body-frame forces into the robot pose frame.
  Vec2 f_rep_map;
  f_rep_map.x = f_rep.x * std::cos(ryaw) - f_rep.y * std::sin(ryaw);
  f_rep_map.y = f_rep.x * std::sin(ryaw) + f_rep.y * std::cos(ryaw);

  Vec2 f_slope_map;
  f_slope_map.x = f_slope.x * std::cos(ryaw) - f_slope.y * std::sin(ryaw);
  f_slope_map.y = f_slope.x * std::sin(ryaw) + f_slope.y * std::cos(ryaw);

  Vec2 f_total;
  f_total.x = f_att.x + f_rep_map.x + f_slope_map.x;
  f_total.y = f_att.y + f_rep_map.y + f_slope_map.y;

  // ---- Convert to robot frame ----
  double fx_robot = f_total.x * std::cos(ryaw) + f_total.y * std::sin(ryaw);
  double fy_robot = -f_total.x * std::sin(ryaw) + f_total.y * std::cos(ryaw);

  // ---- Force → Ackermann command ----
  double desired_heading = std::atan2(fy_robot, fx_robot);

  // Check reachable arcs before the obstacle reaches the old stopping box.
  // This gives a symmetric head-on obstacle a stable passing side and avoids
  // asking an Ackermann vehicle to rotate while stopped.
  const double goal_rx = (gx - rx) * std::cos(ryaw) + (gy - ry) * std::sin(ryaw);
  const double goal_ry = -(gx - rx) * std::sin(ryaw) + (gy - ry) * std::cos(ryaw);
  const auto now = node_.lock()->now();
  const bool reverse_allowed = !reversing_ ||
    (now - reverse_started_).seconds() < reverse_max_time_;

  // Task 51 P0.6/P0.7/P4.2: Value-captured (zero dangling refs!) fail-closed geofence gate.
  std::function<bool(double, double, double)> geofence_pred = nullptr;
  bool gf_active = false;
  bool gf_inward_only = false;
  double gf_speed_cap_mps = 1e9;
  double gf_trn_age_s = 0.0;
  double gf_trn_jump_m = 0.0;
  double gf_trn_innov_m = 0.0;
  bool wheel_health_ok = true;
  int gf_ver = -1;
  double gf_cur_sd = 0.0;
  double eff_margin = geofence_margin_m_;
  // Task 52 P6: Publish structured rejection diagnostic BEFORE throwing NoValidControl.
  auto emit_reject_diag = [&](const char * reason, int gf_blk, bool gf_act_flag, double gf_sd, int gf_v) {
    if (!diag_pub_) return;
    double min_obs_d = -1.0;
    for (const auto & p : obs_robot) {
      const double d = std::hypot(p.x, p.y);
      if (min_obs_d < 0.0 || d < min_obs_d) min_obs_d = d;
    }
    const std::string min_obs_str = (min_obs_d >= 0.0) ? std::to_string(min_obs_d) : "null";
    char rbuf[512];
    std::snprintf(rbuf, sizeof(rbuf),
      "{\"stamp_s\":%.4f,\"rejected\":true,\"reject_reason\":\"%s\","
      "\"obs_count\":%zu,\"min_obs_dist_m\":%s,\"arc_valid\":false,"
      "\"geofence_active\":%s,\"geofence_blocked_arcs\":%d,"
      "\"geofence_min_sd_m\":%.3f,\"geofence_poly_ver\":%d}",
      now.seconds(), reason, obs_robot.size(),
      min_obs_str.c_str(),
      gf_act_flag ? "true" : "false", gf_blk,
      gf_act_flag ? gf_sd : 0.0, gf_v);
    std_msgs::msg::String dmsg;
    dmsg.data = rbuf;
    diag_pub_->publish(dmsg);
  };

  if (enable_geofence_protection_) {
    std::vector<ObstaclePoint> gf_poly_copy;
    {
      std::lock_guard<std::mutex> lock(geofence_mutex_);
      gf_poly_copy = geofence_poly_;
      gf_ver = geofence_poly_ver_;
    }
    // Fail-closed: if geofence protection is enabled, missing polygon or TF MUST stop motion.
    if (gf_poly_copy.size() < 3) {
      emit_reject_diag("geofence_polygon_missing", 0, false, 0.0, gf_ver);
      throw nav2_core::NoValidControl("APF: geofence polygon missing or invalid (fail-closed)");
    }
    if (!tf_) {
      emit_reject_diag("geofence_tf_buffer_missing", 0, false, 0.0, gf_ver);
      throw nav2_core::NoValidControl("APF: geofence TF buffer unavailable (fail-closed)");
    }
    geometry_msgs::msg::TransformStamped tf_mp;
    try {
      tf_mp = tf_->lookupTransform(
        geofence_frame_, pose.header.frame_id, tf2::TimePointZero,
        tf2::durationFromSec(0.05));
    } catch (const tf2::TransformException &) {
      emit_reject_diag("geofence_tf_unavailable", 0, false, 0.0, gf_ver);
      throw nav2_core::NoValidControl("APF: geofence transform unavailable (fail-closed)");
    }
    // Add chord-sagitta bound (0.06 m) + transform-age uncertainty allowance when configured.
    const double tf_age_s = std::max(0.0, (now - rclcpp::Time(tf_mp.header.stamp)).seconds());
    const double tx = tf_mp.transform.translation.x;
    const double ty = tf_mp.transform.translation.y;
    const double tyaw = tf2::getYaw(tf_mp.transform.rotation);
    const double ct = std::cos(tyaw), st = std::sin(tyaw);
    const double cur_mx = tx + ct * rx - st * ry;
    const double cur_my = ty + st * rx + ct * ry;
    const double cur_myaw = ryaw + tyaw;
    if (enable_geofence_supervisor_) {
      double last_trn_s = -1.0, last_jump = 0.0, last_innov = 0.0, act_s = 0.0, last_js_s = -1.0;
      bool js_ok_ever = false;
      {
        std::lock_guard<std::mutex> lock(geofence_mutex_);
        last_trn_s = last_trn_corr_s_;
        last_jump = last_trn_jump_m_;
        last_innov = last_trn_innov_m_;
        act_s = (activation_s_ >= 0.0) ? activation_s_ : now.seconds();
        js_ok_ever = js_received_valid_;
        last_js_s = last_valid_js_s_;
      }
      // P0.8 fix: if NO accepted TRN correction has ever arrived, measure age from activation (never 0.0!)
      gf_trn_age_s = (last_trn_s >= 0.0) ? std::max(0.0, now.seconds() - last_trn_s) : std::max(0.0, now.seconds() - act_s);
      gf_trn_jump_m = last_jump;
      gf_trn_innov_m = last_innov;
      // P0.9 fix: propagate live continuous wheel-feedback health (when joint_states arrived or post-grace)
      const double uptime_s = std::max(0.0, now.seconds() - act_s);
      wheel_health_ok = js_ok_ever
        ? ((now.seconds() - last_js_s) <= js_stale_timeout_s_)
        : (uptime_s <= std::max(3.0, js_stale_timeout_s_));
      GeofenceSupervisor::Inputs gin;
      gin.now_s = now.seconds();
      gin.tf_available = true;
      gin.tf_age_s = tf_age_s;
      gin.pose_finite = std::isfinite(cur_mx) && std::isfinite(cur_my) && std::isfinite(cur_myaw);
      gin.est_x = cur_mx;
      gin.est_y = cur_my;
      gin.est_yaw = cur_myaw;
      gin.speed_mps = max_linear_vel_;
      gin.trn_age_s = gf_trn_age_s;
      gin.last_trn_jump_m = gf_trn_jump_m;
      gin.obs_fresh = true;
      gin.zero_wheel_feedback_fault = !wheel_health_ok;
      gin.poly_version = gf_ver;
      gin.poly = gf_poly_copy;
      const auto gdec = gf_supervisor_.update(gin);
      last_gf_state_ = gdec.state;
      eff_margin = gdec.margin.total_m;
      gf_cur_sd = gdec.conservative_clearance_m;
      gf_inward_only = gdec.inward_only;
      gf_speed_cap_mps = gdec.max_allowed_speed_mps;
      gf_active = true;
      if (!gdec.motion_allowed) {
        emit_reject_diag(GeofenceSupervisor::stateName(gdec.state), 0, true, gf_cur_sd, gf_ver);
        throw nav2_core::NoValidControl(
            std::string("APF geofence supervisor HOLD: ") + gdec.reason);
      }
      const auto gmargin = gdec.margin;
      const bool inw = gf_inward_only;
      geofence_pred = [this, rx, ry, ryaw, c_yaw, s_yaw, tx, ty, ct, st, tyaw,
                       gmargin, gf_cur_sd, inw, poly = std::move(gf_poly_copy)](
                          double bx, double by, double btheta) -> bool {
        const double ox = rx + c_yaw * bx - s_yaw * by;
        const double oy = ry + s_yaw * bx + c_yaw * by;
        const double mx = tx + ct * ox - st * oy;
        const double my = ty + st * ox + ct * oy;
        const double myaw = ryaw + btheta + tyaw;
        return gf_supervisor_.poseAllowedInMap(mx, my, myaw, poly, gmargin, gf_cur_sd, inw);
      };
    } else {
      eff_margin = std::clamp(
        geofence_margin_m_ + 0.06 + geofence_uncertainty_gain_ * tf_age_s,
        geofence_margin_m_,
        geofence_max_margin_m_);
      gf_cur_sd = footprintSignedDistance(cur_mx, cur_my, cur_myaw, gf_poly_copy, eff_margin);
      gf_active = true;
      // STRICT by-value captures ONLY (zero references to stack/block locals!).
      geofence_pred = [this, rx, ry, ryaw, c_yaw, s_yaw, tx, ty, ct, st, tyaw,
                       eff_margin, gf_cur_sd, poly = std::move(gf_poly_copy)](
                          double bx, double by, double btheta) -> bool {
        const double ox = rx + c_yaw * bx - s_yaw * by;
        const double oy = ry + s_yaw * bx + c_yaw * by;
        const double mx = tx + ct * ox - st * oy;
        const double my = ty + st * ox + ct * oy;
        const double myaw = ryaw + btheta + tyaw;
        const double sd = footprintSignedDistance(mx, my, myaw, poly, eff_margin);
        if (gf_cur_sd >= 0.0) {
          return sd >= 0.0;
        }
        // Already inside margin or outside: allow ONLY arcs that strictly move inward.
        return sd > gf_cur_sd;
      };
    }
  }

  const auto arc = avoidance_.select(goal_rx, goal_ry, desired_heading,
                                      obs_robot, reverse_allowed, geofence_pred);
  if (!arc.valid) {
    if (gf_active && arc.geofence_blocked > 0) {
      emit_reject_diag("geofence_blocks_all_arcs", arc.geofence_blocked, gf_active, gf_cur_sd, gf_ver);
      throw nav2_core::NoValidControl("APF: geofence boundary blocks all candidate arcs");
    }
    emit_reject_diag("no_clear_arc", arc.geofence_blocked, gf_active, gf_cur_sd, gf_ver);
    throw nav2_core::NoValidControl("APF: no clear forward or permitted reverse arc");
  }
  if (arc.reverse && !reversing_) reverse_started_ = now;
  reversing_ = arc.reverse;
  const double steer = std::atan(wheelbase_ * arc.curvature);

  // Velocity scales with:
  //   - cos(heading_error): slow down for large heading corrections
  //   - proximity to obstacles: natural from force magnitude
  double f_mag = std::sqrt(fx_robot * fx_robot + fy_robot * fy_robot);
  double heading_factor = std::max(0.0, std::cos(desired_heading));

  double linear_vel = max_linear_vel_ * heading_factor;

  linear_vel *= std::min(1.0, goal_distance / approach_distance_);

  // Scale velocity down when force magnitude is very small (near equilibrium /
  // trapped between obstacles). This provides natural slow-down near obstacles.
  double vel_scale = std::min(1.0, f_mag / k_att_);
  linear_vel *= vel_scale;

  // Ackermann steering needs forward motion to turn toward goals behind it.
  // Creep is permitted only after fresh-sensor and swept-footprint checks;
  // the SBLP map-distance watchdog handles prolonged failure to approach.
  if (linear_vel < creep_speed_ && f_mag > 0.05) {
    linear_vel = creep_speed_;
  }
  // Configurable Task 48 correction: when all swept forward arcs are wide open
  // (>= clear_turn_min_clearance_) and heading error is large, allow turning at
  // clear_turn_speed_ instead of creeping at 0.08 m/s for ~100 s.
  const bool clear_turn_active = enable_clear_turn_speed_ && !arc.reverse && !arc.avoiding &&
    std::abs(desired_heading) >= clear_turn_heading_rad_ &&
    !std::isnan(arc.clearance) && arc.clearance >= clear_turn_min_clearance_ &&
    f_mag > 0.05;
  if (clear_turn_active) {
    const double target_turn_v = std::min(max_linear_vel_, clear_turn_speed_);
    if (linear_vel < target_turn_v) {
      linear_vel = target_turn_v;
    }
  }
  if (arc.avoiding) {
    // A safe turning arc needs motion even if opposing APF forces cancel.
    linear_vel = arc.reverse ? -reverse_speed_ :
      std::min(max_linear_vel_, avoidance_speed_);
  }
  // Apply external caps last: creep must not override a requested speed cap.
  const double unrestricted_v_cmd = linear_vel;
  if (speed_limit_ > 0.0) {
    const double limit = speed_limit_is_pct_
      ? max_linear_vel_ * speed_limit_ / 100.0 : speed_limit_;
    linear_vel = std::copysign(std::min(std::abs(linear_vel), limit), linear_vel);
  }
  // Task 54 P1.1 (fixes Task 53 P0.5): strictly enforce GeofenceSupervisor speed limit
  // on the final published command (forward AND reverse), preserving Ackermann curvature!
  if (enable_geofence_supervisor_ && gf_active && std::isfinite(gf_speed_cap_mps)) {
    const double cap = std::max(0.0, gf_speed_cap_mps);
    if (std::abs(linear_vel) > cap) {
      linear_vel = std::copysign(cap, linear_vel);
    }
  }

  // Angular velocity from Ackermann: ω = v * tan(δ) / L (curvature preserved!)
  double angular_vel = linear_vel * std::tan(steer) / wheelbase_;

  cmd.twist.linear.x = linear_vel;
  cmd.twist.angular.z = angular_vel;

  if (diag_pub_ && (last_diag_stamp_.nanoseconds() == 0 ||
      (now - last_diag_stamp_).seconds() >= 0.5 ||
      (now - last_diag_stamp_).seconds() < 0.0)) {
    last_diag_stamp_ = now;
    double min_obs_d = -1.0;
    for (const auto & p : obs_robot) {
      const double d = std::hypot(p.x, p.y);
      if (min_obs_d < 0.0 || d < min_obs_d) min_obs_d = d;
    }
    const double goal_bearing_deg = std::atan2(goal_ry, goal_rx) * 180.0 / M_PI;
    const double clr_out = std::isfinite(arc.clearance) ? arc.clearance : -1.0;
    char buf[1536];
    std::snprintf(buf, sizeof(buf),
      "{\"stamp_s\":%.4f,\"pose_frame\":\"%s\",\"goal_dist_m\":%.3f,"
      "\"goal_bearing_deg\":%.2f,\"actual_yaw_deg\":%.2f,\"desired_heading_deg\":%.2f,"
      "\"heading_factor\":%.3f,\"f_att\":[%.3f,%.3f],\"f_rep\":[%.3f,%.3f],"
      "\"f_slope\":[%.3f,%.3f],\"f_mag\":%.3f,\"obs_count\":%zu,\"min_obs_dist_m\":%.3f,"
      "\"pitch_deg\":%.2f,\"arc_valid\":%s,\"arc_reverse\":%s,\"arc_avoiding\":%s,"
      "\"arc_k\":%.4f,\"arc_clearance_m\":%.3f,\"reverse_allowed\":%s,"
      "\"steer_deg\":%.2f,\"v_cmd\":%.4f,\"w_cmd\":%.4f,\"mode\":\"%s\","
      "\"clear_turn_active\":%s,\"geofence_active\":%s,\"geofence_blocked_arcs\":%d,"
      "\"geofence_min_sd_m\":%.3f,\"geofence_poly_ver\":%d,"
      "\"gf_supervisor_active\":%s,\"gf_state\":\"%s\",\"gf_margin_m\":%.3f,"
      "\"gf_inward_only\":%s,\"gf_speed_cap_mps\":%.3f,\"unrestricted_v_cmd\":%.4f,"
      "\"trn_age_s\":%.2f,\"trn_applied_jump_m\":%.3f,\"trn_innov_m\":%.3f,\"wheel_health_ok\":%s}",
      now.seconds(), pose.header.frame_id.c_str(), goal_distance,
      goal_bearing_deg, ryaw * 180.0 / M_PI, desired_heading * 180.0 / M_PI,
      heading_factor, f_att.x, f_att.y, f_rep.x, f_rep.y,
      f_slope.x, f_slope.y, f_mag, obs_robot.size(), min_obs_d,
      pitch * 180.0 / M_PI,
      arc.valid ? "true" : "false", arc.reverse ? "true" : "false",
      arc.avoiding ? "true" : "false", arc.curvature, clr_out,
      reverse_allowed ? "true" : "false", steer * 180.0 / M_PI,
      linear_vel, angular_vel,
      arc.reverse ? "reverse" : arc.avoiding ? "avoid" : clear_turn_active ? "clear_turn" : "approach",
      clear_turn_active ? "true" : "false",
      gf_active ? "true" : "false", arc.geofence_blocked,
      gf_active ? gf_cur_sd : 0.0, gf_ver,
      enable_geofence_supervisor_ ? "true" : "false",
      GeofenceSupervisor::stateName(last_gf_state_),
      eff_margin,
      gf_inward_only ? "true" : "false",
      (std::isfinite(gf_speed_cap_mps) && gf_speed_cap_mps < 1e6) ? gf_speed_cap_mps : -1.0,
      unrestricted_v_cmd,
      gf_trn_age_s, gf_trn_jump_m, gf_trn_innov_m,
      wheel_health_ok ? "true" : "false");
    std_msgs::msg::String dmsg;
    dmsg.data = buf;
    diag_pub_->publish(dmsg);
  }

  RCLCPP_INFO_THROTTLE(logger_, *node_.lock()->get_clock(), 10000,
    "APF: pose_frame=%s goal_frame=%s distance=%.2fm heading=%.1fdeg v=%.3f omega=%.4f obs=%zu mode=%s clearance=%.2fm",
    pose.header.frame_id.c_str(), goal_.header.frame_id.c_str(), goal_distance,
    desired_heading * 180.0 / M_PI, linear_vel, angular_vel, obs_robot.size(),
    arc.reverse ? "reverse" : arc.avoiding ? "avoid" : "approach", arc.clearance);

  RCLCPP_DEBUG(logger_, "APF: att=(%.2f,%.2f) rep=(%.2f,%.2f) slope=(%.2f,%.2f) "
               "-> v=%.2f ω=%.2f δ=%.1f° obs=%zu pitch=%.1f°",
               f_att.x, f_att.y, f_rep.x, f_rep.y, f_slope.x, f_slope.y,
               linear_vel, angular_vel, steer * 180.0 / M_PI,
               obs_robot.size(), pitch * 180.0 / M_PI);

  return cmd;
}

// ---- Force Computation ----

APFController::Vec2 APFController::computeAttractive(
    double rx, double ry, double gx, double gy) const {
  double dx = gx - rx;
  double dy = gy - ry;
  double dist = std::sqrt(dx * dx + dy * dy);
  if (dist < 0.01) return {0.0, 0.0};  // at goal

  // Constant-magnitude unit vector toward goal (capped attractive field
  // prevents runaway velocity on distant goals)
  return {k_att_ * dx / dist, k_att_ * dy / dist};
}

APFController::Vec2 APFController::computeRepulsive(
    double /*rx*/, double /*ry*/, double /*ryaw*/,
    const std::vector<Vec2> & obstacles_robot_frame) const {
  Vec2 f_total{0.0, 0.0};
  const double d0 = influence_distance_;

  // One nearest return per angular sector makes repulsion independent of
  // point-cloud density (a dense rock should not overwhelm the goal force).
  std::array<Vec2, NUM_SECTORS> nearest{};
  std::array<double, NUM_SECTORS> ranges;
  ranges.fill(std::numeric_limits<double>::infinity());
  for (const auto & obs : obstacles_robot_frame) {
    const int sector = std::clamp(static_cast<int>(
      (std::atan2(obs.y, obs.x) + M_PI) / SECTOR_WIDTH), 0, NUM_SECTORS - 1);
    const double range = std::hypot(obs.x, obs.y);
    if (range < ranges[sector]) { ranges[sector] = range; nearest[sector] = obs; }
  }
  for (int sector = 0; sector < NUM_SECTORS; ++sector) {
    if (!std::isfinite(ranges[sector])) continue;
    const auto & obs = nearest[sector];
    double dist = std::sqrt(obs.x * obs.x + obs.y * obs.y);
    if (dist < 0.01) dist = 0.01;  // avoid division by zero
    if (dist > d0) continue;        // outside influence

    // Repulsive magnitude: k_rep * (1/d - 1/d0) / d²
    double inv_d = 1.0 / dist;
    double inv_d0 = 1.0 / d0;
    double mag = k_rep_ * (inv_d - inv_d0) * inv_d * inv_d;

    // Direction: from obstacle toward robot (i.e., away from obstacle)
    double nx = -obs.x / dist;
    double ny = -obs.y / dist;

    f_total.x += mag * nx;
    f_total.y += mag * ny;
  }

  return f_total;
}

APFController::Vec2 APFController::computeSlopeForce(double pitch) const {
  // When pitch exceeds threshold, push backward (negative x in robot frame)
  // to make the robot steer away from steep inclines
  double excess = std::abs(pitch) - pitch_threshold_;
  if (excess <= 0.0) return {0.0, 0.0};

  // Backward force proportional to how much pitch exceeds threshold
  double mag = k_slope_ * excess;
  return {-mag, 0.0};
}

// ---- Obstacle Extraction with Per-Sector Adaptive Ground ----

std::vector<APFController::Vec2> APFController::extractObstacles2D(
    const sensor_msgs::msg::PointCloud2 & cloud) const {
  // Two-pass obstacle extraction with per-sector ground estimation.
  //
  // IMPORTANT: The point cloud is in SENSOR FRAME (laser_link), which is
  // mounted at z = sensor_height_ (0.84m) above ground and x = sensor_x_offset_
  // (0.60m) forward of base_footprint center.
  //
  // In sensor frame:
  //   - Flat ground appears at z ≈ -sensor_height_ (-0.84m)
  //   - A 0.3m rock appears at z ≈ 0.3 - sensor_height_ = -0.54m
  //   - A 1.0m bush appears at z ≈ 1.0 - sensor_height_ = +0.16m
  //
  // obstacle_height_min/max are specified in "meters above ground" and
  // converted to sensor frame here:
  //   z_sensor_min = obstacle_height_min_ - sensor_height_
  //   z_sensor_max = obstacle_height_max_ - sensor_height_
  //
  // The sensor x-offset is added to each point's x to convert from
  // sensor frame to approximate base_footprint frame for the 2D obstacle
  // positions used by the repulsive force computation.
  //
  // Pass 1: For each angular sector, find minimum z → ground proxy
  // Pass 2: Accept points whose z > sector_ground + ground_clearance

  // Convert height thresholds from ground frame to sensor frame
  const float z_sensor_min = static_cast<float>(obstacle_height_min_ - sensor_height_);
  const float z_sensor_max = static_cast<float>(obstacle_height_max_ - sensor_height_);
  // Ground level in sensor frame (used for coarse pre-filter)
  const float z_ground_sensor = static_cast<float>(-sensor_height_);

  struct SectorPoint {
    float x, y, z;    // in sensor frame
    float bx, by;     // in base_footprint frame (2D)
    double range2;     // 2D range from base_footprint center
  };

  // Collect all valid points and assign to sectors
  std::array<float, NUM_SECTORS> sector_min_z;
  sector_min_z.fill(std::numeric_limits<float>::infinity());

  std::vector<SectorPoint> all_points;
  std::vector<int> point_sectors;

  const double range_max2 = obstacle_range_max_ * obstacle_range_max_;
  const double range_min2 = 0.5 * 0.5;  // self-returns exclusion (from base_footprint center)

  sensor_msgs::PointCloud2ConstIterator<float> iter_x(cloud, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(cloud, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(cloud, "z");

  all_points.reserve(cloud.width * cloud.height / 4);
  point_sectors.reserve(cloud.width * cloud.height / 4);

  for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
    const float sx = *iter_x;  // sensor frame x
    const float sy = *iter_y;  // sensor frame y
    const float sz = *iter_z;  // sensor frame z

    // Skip NaN
    if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) continue;

    // Coarse height filter in sensor frame:
    // Reject points clearly below ground (z < ground - 1m margin) or above max
    if (sz < z_ground_sensor - 1.0f || sz > z_sensor_max) continue;

    // Convert to approximate base_footprint frame (2D):
    //   bx = sensor_x + sensor_x_offset  (LiDAR is forward of center)
    //   by = sensor_y                      (LiDAR is on centerline)
    const float bx = sx + static_cast<float>(sensor_x_offset_);
    const float by = sy;

    // The forward-mounted sensor's radial self-filter misses the rear tray
    // and wheels. Exclude the actual 1.4 x 0.8 m body footprint, without the
    // larger clearance margin used for checking prospective motion. Add 2 cm
    // sensor noise tolerance (measured tray-edge returns exceeded Y by 3 mm).
    if (std::abs(bx) <= 0.72f && std::abs(by) <= 0.42f) continue;

    // Range filter from base_footprint center
    double r2 = static_cast<double>(bx) * bx + static_cast<double>(by) * by;
    if (r2 > range_max2 || r2 < range_min2) continue;

    // Determine angular sector using base_footprint coordinates
    // (so sectors are relative to robot heading, not sensor position)
    double angle = std::atan2(static_cast<double>(by), static_cast<double>(bx));
    int sector = static_cast<int>((angle + M_PI) / SECTOR_WIDTH);
    sector = std::clamp(sector, 0, NUM_SECTORS - 1);

    all_points.push_back({sx, sy, sz, bx, by, r2});
    point_sectors.push_back(sector);

    // Pass 1: track minimum z per sector (ground proxy, in sensor frame)
    if (sz < sector_min_z[sector]) {
      sector_min_z[sector] = sz;
    }
  }

  // Pass 2: accept only points significantly above sector ground
  std::vector<Vec2> obstacles;
  obstacles.reserve(all_points.size() / 4);

  for (size_t i = 0; i < all_points.size(); ++i) {
    const auto & pt = all_points[i];
    const int sector = point_sectors[i];
    const float ground_z = sector_min_z[sector];

    // Adaptive threshold: sector ground + ground_clearance (in sensor frame)
    float threshold = std::isfinite(ground_z)
      ? ground_z + static_cast<float>(ground_clearance_)
      : z_sensor_min;

    // Point must be ABOVE the adaptive ground + clearance threshold
    // The default input already has ground removed. Its lowest return may
    // be a small rock, so it must not be reclassified as a ground surface.
    if (!input_is_obstacle_cloud_ && pt.z < threshold) continue;

    // Also enforce the absolute minimum height (belt-and-suspenders)
    // This is in sensor frame: z_sensor_min = obstacle_height_min - sensor_height
    if (pt.z < z_sensor_min) continue;

    // Output in base_footprint 2D frame (for repulsive force computation)
    obstacles.push_back({static_cast<double>(pt.bx), static_cast<double>(pt.by)});
  }

  return obstacles;
}

}  // namespace bot_navigation

// Register as Nav2 controller plugin
PLUGINLIB_EXPORT_CLASS(bot_navigation::APFController, nav2_core::Controller)
