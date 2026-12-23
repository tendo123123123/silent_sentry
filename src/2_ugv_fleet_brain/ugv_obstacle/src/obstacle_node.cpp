// DEM-prior obstacle detector node.
//
// Subscribes the 3D LiDAR cloud, transforms it to the map frame, classifies
// obstacles ONCE via ObstacleCore::classify_detailed(), republishes the
// obstacle-only cloud in the ORIGINAL sensor frame, and rasterizes the EXACT
// same ClassificationResult into /obstacle/grid and /obstacle/costmap with
// explicit unknown-space representation (-1 / NaN).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <grid_map_core/grid_map_core.hpp>
#include <grid_map_ros/grid_map_ros.hpp>
#include <grid_map_msgs/msg/grid_map.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>

#include "ugv_obstacle/obstacle_core.hpp"

using ugv_obstacle::AuxiliaryGrid;
using ugv_obstacle::ClassificationResult;
using ugv_obstacle::ObstacleConfig;
using ugv_obstacle::ObstacleCore;

class ObstacleNode : public rclcpp::Node {
 public:
  ObstacleNode() : rclcpp::Node("ugv_obstacle_node") {
    ObstacleConfig cfg;
    cfg.dem_res = declare_parameter<double>("dem_res", 1.0);
    cfg.dem_origin_x = declare_parameter<double>("dem_origin_x", -450.0);
    cfg.dem_origin_y = declare_parameter<double>("dem_origin_y", -150.0);
    cfg.dem_flip_y = declare_parameter<bool>("dem_flip_y", false);
    cfg.tau_prior = declare_parameter<double>("tau_prior", 0.4);
    cfg.tau_local = declare_parameter<double>("tau_local", 0.4);
    cfg.self_radius = declare_parameter<double>("self_radius", 1.2);
    cfg.max_range = declare_parameter<double>("max_range", 30.0);
    cfg.min_height = declare_parameter<double>("min_height", -2.0);
    cfg.max_height = declare_parameter<double>("max_height", 4.0);
    cfg.cell_size = declare_parameter<double>("cell_size", 0.4);
    cfg.min_points_per_cell =
        declare_parameter<int>("min_points_per_cell", 2);
    cfg.low_conf_relax = declare_parameter<double>("low_conf_relax", 0.6);

    dem_path_ = declare_parameter<std::string>("dem_path", "");
    input_topic_ = declare_parameter<std::string>("input_topic", "/scan/points");
    output_topic_ =
        declare_parameter<std::string>("output_topic", "/scan/obstacles");
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    default_confidence_ =
        declare_parameter<double>("default_confidence", 1.0);
    grid_size_ = declare_parameter<double>("grid_size", 40.0);
    grid_res_ = declare_parameter<double>("grid_resolution", 0.25);
    publish_grid_ = declare_parameter<bool>("publish_grid", true);
    use_acquisition_time_tf_ =
        declare_parameter<bool>("use_acquisition_time_tf", false);
    tf_wait_timeout_s_ =
        declare_parameter<double>("tf_wait_timeout_s", 0.05);

    core_ = std::make_unique<ObstacleCore>(cfg);
    if (!dem_path_.empty() &&
        core_->load_global_dem(dem_path_, cfg.dem_res, cfg.dem_origin_x,
                               cfg.dem_origin_y)) {
      RCLCPP_INFO(get_logger(), "Loaded global DEM: %s", dem_path_.c_str());
    } else {
      RCLCPP_WARN(get_logger(),
                  "No global DEM ('%s'); DEM-prior disabled, using local-jump "
                  "only.",
                  dem_path_.c_str());
    }

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        input_topic_, rclcpp::SensorDataQoS(),
        std::bind(&ObstacleNode::cloudCb, this, std::placeholders::_1));
    conf_sub_ = create_subscription<std_msgs::msg::Float64>(
        "/trn/match_quality", 10,
        [this](const std_msgs::msg::Float64::SharedPtr m) {
          confidence_ = std::max(0.0, std::min(1.0, m->data));
          confidence_received_ = true;
        });
    pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(output_topic_, 10);
    grid_pub_ = create_publisher<grid_map_msgs::msg::GridMap>("/obstacle/grid", 1);
    occ_pub_ =
        create_publisher<nav_msgs::msg::OccupancyGrid>("/obstacle/costmap", 1);
    diag_pub_ =
        create_publisher<std_msgs::msg::String>("/obstacle/diagnostics", 10);

    RCLCPP_INFO(
        get_logger(),
        "ugv_obstacle ready: %s -> %s (single-source grid, -1 unknown, "
        "tf_mode=%s, tf_wait_timeout_s=%.3f)",
        input_topic_.c_str(), output_topic_.c_str(),
        use_acquisition_time_tf_ ? "acquisition_time_tf" : "latest_tf_baseline",
        tf_wait_timeout_s_);
  }

 private:
  static double normalizedQuatAngleDiffDeg(
      const geometry_msgs::msg::Quaternion& qa,
      const geometry_msgs::msg::Quaternion& qb) {
    const Eigen::Vector4d va(qa.x, qa.y, qa.z, qa.w);
    const Eigen::Vector4d vb(qb.x, qb.y, qb.z, qb.w);
    const double na = va.norm();
    const double nb = vb.norm();
    if (!std::isfinite(na) || !std::isfinite(nb) || na < 1e-9 || nb < 1e-9) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double d = std::clamp(std::abs((va / na).dot(vb / nb)), 0.0, 1.0);
    return 2.0 * std::acos(d) * (180.0 / M_PI);
  }

  void cloudCb(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    const size_t raw_total = static_cast<size_t>(msg->width) * msg->height;
    std::vector<Eigen::Vector3f> pts_s;
    pts_s.reserve(raw_total);
    sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
    for (; ix != ix.end(); ++ix, ++iy, ++iz) {
      const float x = *ix, y = *iy, z = *iz;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      pts_s.emplace_back(x, y, z);
    }

    const int64_t scan_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);

    // Query baseline latest TF (tf2::TimePointZero) for diagnostic comparison and baseline mode.
    bool tf_latest_available = false;
    geometry_msgs::msg::TransformStamped tf_latest;
    try {
      tf_latest = tf_buffer_->lookupTransform(map_frame_, msg->header.frame_id,
                                              tf2::TimePointZero);
      tf_latest_available = true;
    } catch (const tf2::TransformException& e) {
      if (!use_acquisition_time_tf_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "No latest TF %s <- %s: %s", map_frame_.c_str(),
                             msg->header.frame_id.c_str(), e.what());
        return;
      }
    }

    // Query exact acquisition-time TF at msg->header.stamp.
    // Bounded wait applies ONLY when acquisition-time TF is active; NEVER falls back to latest TF.
    bool tf_exact_available = false;
    std::string tf_exact_error;
    geometry_msgs::msg::TransformStamped tf_exact;
    try {
      if (use_acquisition_time_tf_ && tf_wait_timeout_s_ > 0.0) {
        tf_exact = tf_buffer_->lookupTransform(
            map_frame_, msg->header.frame_id, msg->header.stamp,
            tf2::durationFromSec(tf_wait_timeout_s_));
      } else {
        tf_exact = tf_buffer_->lookupTransform(
            map_frame_, msg->header.frame_id, msg->header.stamp);
      }
      tf_exact_available = true;
    } catch (const tf2::TransformException& e) {
      tf_exact_available = false;
      tf_exact_error = e.what();
    }

    // Select active transform strictly according to configured mode (zero silent fallback).
    geometry_msgs::msg::TransformStamped tf;
    if (use_acquisition_time_tf_) {
      if (!tf_exact_available) {
        ++tf_exact_unavailable_drops_;
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Acquisition-time TF unavailable for %s <- %s at stamp_ns=%ld "
            "(drops=%lu); NOT falling back to latest TF: %s",
            map_frame_.c_str(), msg->header.frame_id.c_str(),
            static_cast<long>(scan_ns),
            static_cast<unsigned long>(tf_exact_unavailable_drops_),
            tf_exact_error.c_str());
        return;
      }
      tf = tf_exact;
    } else {
      tf = tf_latest;
    }

    const int64_t tf_latest_ns =
        tf_latest_available
            ? (static_cast<int64_t>(tf_latest.header.stamp.sec) * 1000000000LL +
               static_cast<int64_t>(tf_latest.header.stamp.nanosec))
            : 0;
    const int64_t tf_exact_ns =
        tf_exact_available
            ? (static_cast<int64_t>(tf_exact.header.stamp.sec) * 1000000000LL +
               static_cast<int64_t>(tf_exact.header.stamp.nanosec))
            : 0;
    const double tf_latest_minus_scan_ms =
        (tf_latest_available && tf_latest_ns > 0 && scan_ns > 0)
            ? static_cast<double>(tf_latest_ns - scan_ns) * 1e-6
            : std::numeric_limits<double>::quiet_NaN();
    double tf_stamp_diff_m = std::numeric_limits<double>::quiet_NaN();
    double tf_stamp_rot_deg = std::numeric_limits<double>::quiet_NaN();
    if (tf_latest_available && tf_exact_available) {
      const double dx = tf_latest.transform.translation.x - tf_exact.transform.translation.x;
      const double dy = tf_latest.transform.translation.y - tf_exact.transform.translation.y;
      const double dz = tf_latest.transform.translation.z - tf_exact.transform.translation.z;
      tf_stamp_diff_m = std::sqrt(dx * dx + dy * dy + dz * dz);
      tf_stamp_rot_deg = normalizedQuatAngleDiffDeg(
          tf_latest.transform.rotation, tf_exact.transform.rotation);
    }

    const Eigen::Isometry3d T = tf2::transformToEigen(tf);
    Eigen::MatrixXf pts_map(static_cast<int>(pts_s.size()), 3);
    for (int i = 0; i < static_cast<int>(pts_s.size()); ++i) {
      const Eigen::Vector3d p = T * pts_s[i].cast<double>();
      pts_map(i, 0) = static_cast<float>(p.x());
      pts_map(i, 1) = static_cast<float>(p.y());
      pts_map(i, 2) = static_cast<float>(p.z());
    }

    double conf_used = default_confidence_;
    std::string conf_source = "startup_default_no_dem";
    if (core_->has_dem()) {
      if (confidence_received_) {
        conf_used = confidence_;
        conf_source = "received_trn_match_quality";
      } else {
        conf_used = confidence_;
        conf_source = "startup_default_1.0";
      }
    }

    // Single-source classification (shared by point cloud AND grid/costmap!).
    const ClassificationResult res = core_->classify_detailed(
        pts_map, T.translation().x(), T.translation().y(), conf_used);

    // Publish surviving obstacle points in the ORIGINAL sensor frame.
    // Note: intentionally publishes xyz only (intensity and ring stripped).
    sensor_msgs::msg::PointCloud2 out;
    out.header = msg->header;
    sensor_msgs::PointCloud2Modifier mod(out);
    mod.setPointCloud2FieldsByString(1, "xyz");
    mod.resize(res.obstacle_count);
    sensor_msgs::PointCloud2Iterator<float> ox(out, "x");
    sensor_msgs::PointCloud2Iterator<float> oy(out, "y");
    sensor_msgs::PointCloud2Iterator<float> oz(out, "z");
    for (size_t i = 0; i < res.obstacle.size(); ++i) {
      if (!res.obstacle[i]) continue;
      *ox = pts_s[i].x();
      *oy = pts_s[i].y();
      *oz = pts_s[i].z();
      ++ox; ++oy; ++oz;
    }
    pub_->publish(out);

    AuxiliaryGrid aux;
    if (publish_grid_) {
      aux = core_->rasterize_grid(pts_map, res, T.translation().x(),
                                  T.translation().y(), grid_size_, grid_res_);
      publishGridAndCostmap(aux, msg->header.stamp);
    }

    publishDiagnostics(scan_ns, msg->header.frame_id, raw_total, pts_s.size(),
                       conf_source, res, aux, tf, tf_latest_available,
                       tf_latest, tf_latest_ns, tf_latest_minus_scan_ms,
                       tf_exact_available, tf_exact, tf_exact_ns,
                       tf_stamp_diff_m, tf_stamp_rot_deg);
  }

  void publishGridAndCostmap(const AuxiliaryGrid& aux,
                             const builtin_interfaces::msg::Time& stamp) {
    if (aux.width <= 0 || aux.height <= 0) return;

    // 1. GridMap with explicit NaN for unknown/unavailable cells & datum-aligned prior.
    grid_map::GridMap map(
        {"elevation", "elevation_prior", "obstacle", "traversability",
         "elevation_prior_aligned", "support", "evidence"});
    map.setFrameId(map_frame_);
    map.setGeometry(grid_map::Length(aux.width * aux.resolution,
                                     aux.height * aux.resolution),
                    aux.resolution,
                    grid_map::Position(aux.center_x, aux.center_y));

    for (int iy = 0; iy < aux.height; ++iy) {
      const double cy = aux.origin_y + (iy + 0.5) * aux.resolution;
      for (int ix = 0; ix < aux.width; ++ix) {
        const double cx = aux.origin_x + (ix + 0.5) * aux.resolution;
        grid_map::Index gidx;
        if (!map.getIndex(grid_map::Position(cx, cy), gidx)) continue;
        const size_t k = static_cast<size_t>(iy) * aux.width + ix;
        map.at("elevation", gidx) = aux.elevation[k];
        map.at("elevation_prior", gidx) = aux.elevation_prior[k];
        map.at("elevation_prior_aligned", gidx) = aux.elevation_prior_aligned[k];
        map.at("support", gidx) = aux.support[k];
        map.at("evidence", gidx) = aux.evidence[k];
        map.at("obstacle", gidx) = aux.obstacle[k];
        map.at("traversability", gidx) = aux.traversability[k];  // NaN (unavailable)
      }
    }

    auto grid_msg = grid_map::GridMapRosConverter::toMessage(map);
    grid_msg->header.stamp = stamp;
    grid_pub_->publish(*grid_msg);

    // 2. OccupancyGrid written directly from AuxiliaryGrid::occupancy (-1 / 0 / 100).
    nav_msgs::msg::OccupancyGrid occ;
    occ.header.frame_id = map_frame_;
    occ.header.stamp = stamp;
    occ.info.map_load_time = stamp;
    occ.info.resolution = static_cast<float>(aux.resolution);
    occ.info.width = static_cast<uint32_t>(aux.width);
    occ.info.height = static_cast<uint32_t>(aux.height);
    occ.info.origin.position.x = aux.origin_x;
    occ.info.origin.position.y = aux.origin_y;
    occ.info.origin.position.z = 0.0;
    occ.info.origin.orientation.w = 1.0;
    occ.data = aux.occupancy;
    occ_pub_->publish(occ);
  }

  void publishDiagnostics(
      int64_t scan_ns, const std::string& scan_frame, size_t raw_total,
      size_t raw_finite, const std::string& conf_source,
      const ClassificationResult& res, const AuxiliaryGrid& aux,
      const geometry_msgs::msg::TransformStamped& tf,
      bool tf_latest_available,
      const geometry_msgs::msg::TransformStamped& tf_latest,
      int64_t tf_latest_ns, double tf_latest_minus_scan_ms,
      bool tf_exact_available,
      const geometry_msgs::msg::TransformStamped& tf_exact,
      int64_t tf_exact_ns, double tf_stamp_diff_m, double tf_stamp_rot_deg) {
    auto json_num = [](double v) -> std::string {
      if (!std::isfinite(v)) return "null";
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(9) << v;
      return ss.str();
    };
    const int64_t active_ns =
        static_cast<int64_t>(tf.header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(tf.header.stamp.nanosec);
    std::ostringstream os;
    os << "{\"stamp_ns\":" << scan_ns
       << ",\"scan_frame\":\"" << scan_frame << "\""
       << ",\"map_frame\":\"" << map_frame_ << "\""
       << ",\"tf_mode\":\""
       << (use_acquisition_time_tf_ ? "acquisition_time_tf" : "latest_tf_baseline")
       << "\""
       << ",\"tf_active_stamp_ns\":" << active_ns
       << ",\"tf_tx\":" << json_num(tf.transform.translation.x)
       << ",\"tf_ty\":" << json_num(tf.transform.translation.y)
       << ",\"tf_tz\":" << json_num(tf.transform.translation.z)
       << ",\"tf_qx\":" << json_num(tf.transform.rotation.x)
       << ",\"tf_qy\":" << json_num(tf.transform.rotation.y)
       << ",\"tf_qz\":" << json_num(tf.transform.rotation.z)
       << ",\"tf_qw\":" << json_num(tf.transform.rotation.w)
       << ",\"tf_latest_available\":" << (tf_latest_available ? "true" : "false")
       << ",\"tf_latest_stamp_ns\":" << tf_latest_ns
       << ",\"tf_latest_tx\":" << (tf_latest_available ? json_num(tf_latest.transform.translation.x) : "null")
       << ",\"tf_latest_ty\":" << (tf_latest_available ? json_num(tf_latest.transform.translation.y) : "null")
       << ",\"tf_latest_tz\":" << (tf_latest_available ? json_num(tf_latest.transform.translation.z) : "null")
       << ",\"tf_latest_qx\":" << (tf_latest_available ? json_num(tf_latest.transform.rotation.x) : "null")
       << ",\"tf_latest_qy\":" << (tf_latest_available ? json_num(tf_latest.transform.rotation.y) : "null")
       << ",\"tf_latest_qz\":" << (tf_latest_available ? json_num(tf_latest.transform.rotation.z) : "null")
       << ",\"tf_latest_qw\":" << (tf_latest_available ? json_num(tf_latest.transform.rotation.w) : "null")
       << ",\"tf_exact_stamp_ns\":" << tf_exact_ns
       << ",\"tf_exact_tx\":" << (tf_exact_available ? json_num(tf_exact.transform.translation.x) : "null")
       << ",\"tf_exact_ty\":" << (tf_exact_available ? json_num(tf_exact.transform.translation.y) : "null")
       << ",\"tf_exact_tz\":" << (tf_exact_available ? json_num(tf_exact.transform.translation.z) : "null")
       << ",\"tf_exact_qx\":" << (tf_exact_available ? json_num(tf_exact.transform.rotation.x) : "null")
       << ",\"tf_exact_qy\":" << (tf_exact_available ? json_num(tf_exact.transform.rotation.y) : "null")
       << ",\"tf_exact_qz\":" << (tf_exact_available ? json_num(tf_exact.transform.rotation.z) : "null")
       << ",\"tf_exact_qw\":" << (tf_exact_available ? json_num(tf_exact.transform.rotation.w) : "null")
       << ",\"tf_exact_unavailable_drops\":" << tf_exact_unavailable_drops_
       << ",\"confidence_used\":" << json_num(res.confidence_used)
       << ",\"confidence_source\":\"" << conf_source << "\""
       << ",\"tau_prior_eff\":" << json_num(res.tau_prior_eff)
       << ",\"used_dem_only\":" << (res.used_dem_only ? "true" : "false")
       << ",\"dem_offset_available\":" << (res.dem_offset_available ? "true" : "false")
       << ",\"dem_offset_m\":" << json_num(res.dem_offset)
       << ",\"dem_offset_support\":" << res.dem_offset_support
       << ",\"raw_total\":" << raw_total
       << ",\"raw_finite\":" << raw_finite
       << ",\"valid_points\":" << res.valid_count
       << ",\"supported_points\":" << res.supported_count
       << ",\"evidence_available_points\":" << res.evidence_available_count
       << ",\"supported_no_evidence_points\":" << res.supported_no_evidence_count
       << ",\"obstacle_points\":" << res.obstacle_count
       << ",\"in_grid_valid\":" << aux.in_grid_valid_points
       << ",\"out_of_grid_valid\":" << aux.out_of_grid_valid_points
       << ",\"in_grid_supported\":" << aux.in_grid_supported_points
       << ",\"out_of_grid_supported\":" << aux.out_of_grid_supported_points
       << ",\"in_grid_evidence\":" << aux.in_grid_evidence_points
       << ",\"out_of_grid_evidence\":" << aux.out_of_grid_evidence_points
       << ",\"in_grid_obstacle\":" << aux.in_grid_obstacle_points
       << ",\"out_of_grid_obstacle\":" << aux.out_of_grid_obstacle_points
       << ",\"occupied_cells\":" << aux.occupied_cells
       << ",\"supported_free_cells\":" << aux.supported_free_cells
       << ",\"unknown_cells\":" << aux.unknown_cells
       << ",\"tf_latest_minus_scan_ms\":" << json_num(tf_latest_minus_scan_ms)
       << ",\"tf_stamp_available\":" << (tf_exact_available ? "true" : "false")
       << ",\"tf_stamp_vs_latest_trans_diff_m\":" << json_num(tf_stamp_diff_m)
       << ",\"tf_stamp_vs_latest_rot_diff_deg\":" << json_num(tf_stamp_rot_deg)
       << "}";
    std_msgs::msg::String dm;
    dm.data = os.str();
    diag_pub_->publish(dm);
  }

  std::unique_ptr<ObstacleCore> core_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr conf_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr grid_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr occ_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr diag_pub_;

  std::string dem_path_, input_topic_, output_topic_, map_frame_;
  double confidence_ = 1.0;
  bool confidence_received_ = false;
  double default_confidence_ = 1.0;
  double grid_size_ = 40.0;
  double grid_res_ = 0.25;
  bool publish_grid_ = true;
  bool use_acquisition_time_tf_ = false;
  double tf_wait_timeout_s_ = 0.05;
  uint64_t tf_exact_unavailable_drops_ = 0;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ObstacleNode>());
  rclcpp::shutdown();
  return 0;
}
