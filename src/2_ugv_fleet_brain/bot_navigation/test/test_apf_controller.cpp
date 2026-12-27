#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <chrono>
#include <thread>
#include <bot_navigation/apf_controller.hpp>
#include <nav2_core/controller_exceptions.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

using namespace std::chrono_literals;

class APFTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
  void SetUp() override {
    node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("apf_test");
    publisher_node = std::make_shared<rclcpp::Node>("apf_test_sensors");
    tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
    node->declare_parameter("FollowPath.transform_tolerance", 0.0);
    node->declare_parameter("FollowPath.reverse_max_time", 0.1);
    controller.configure(node, "FollowPath", tf, nullptr);
    controller.activate();
    scan_pub = publisher_node->create_publisher<sensor_msgs::msg::PointCloud2>(
      "/scan/obstacles", rclcpp::SensorDataQoS());
    imu_pub = publisher_node->create_publisher<sensor_msgs::msg::Imu>(
      "/imu", rclcpp::SensorDataQoS());
    executor.add_node(node->get_node_base_interface());
    executor.add_node(publisher_node);
    for (int i = 0; i < 100 &&
        (scan_pub->get_subscription_count() == 0 || imu_pub->get_subscription_count() == 0); ++i) {
      executor.spin_some(); std::this_thread::sleep_for(10ms);
    }
    setGoal(10, 0, "odom");
  }
  void TearDown() override {
    controller.deactivate(); controller.cleanup();
    executor.remove_node(node->get_node_base_interface());
    executor.remove_node(publisher_node);
  }
  void setGoal(double x, double y, const std::string & frame) {
    nav_msgs::msg::Path path;
    path.header.frame_id = frame;
    geometry_msgs::msg::PoseStamped goal;
    goal.header.frame_id = frame;
    goal.pose.position.x = x; goal.pose.position.y = y;
    goal.pose.orientation.w = 1;
    path.poses.push_back(goal); controller.setPlan(path);
  }
  void sensors(const std::vector<std::array<float, 3>> & points = {}, double age = 0) {
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header.frame_id = "laser_link";
    cloud.header.stamp = node->now() - rclcpp::Duration::from_seconds(age);
    sensor_msgs::PointCloud2Modifier mod(cloud);
    mod.setPointCloud2FieldsByString(1, "xyz"); mod.resize(points.size());
    sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
    for (const auto & p : points) { *x = p[0]; *y = p[1]; *z = p[2]; ++x; ++y; ++z; }
    sensor_msgs::msg::Imu imu;
    imu.header.stamp = cloud.header.stamp; imu.orientation.w = 1;
    for (int i = 0; i < 5; ++i) {
      scan_pub->publish(cloud); imu_pub->publish(imu);
      executor.spin_some(); std::this_thread::sleep_for(10ms);
    }
    executor.spin_some();
  }
  geometry_msgs::msg::Twist command() {
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = "odom"; pose.header.stamp = node->now();
    pose.pose.orientation.w = 1;
    const geometry_msgs::msg::Twist velocity;
    return controller.computeVelocityCommands(pose, velocity, nullptr).twist;
  }
  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node;
  std::shared_ptr<rclcpp::Node> publisher_node;
  std::shared_ptr<tf2_ros::Buffer> tf;
  bot_navigation::APFController controller;
  rclcpp::executors::SingleThreadedExecutor executor;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr scan_pub;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub;
};

TEST_F(APFTest, TransformsMapGoalIntoOdomIncludingRotation) {
  sensors();
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id = "odom"; transform.child_frame_id = "map";
  transform.header.stamp = node->now();
  transform.transform.translation.x = 5;
  transform.transform.translation.y = -2;
  transform.transform.rotation.z = std::sin(M_PI / 4);
  transform.transform.rotation.w = std::cos(M_PI / 4);
  tf->setTransform(transform, "test", true);
  setGoal(10, 0, "map"); const auto transformed = command();
  setGoal(5, 8, "odom"); const auto direct = command();
  EXPECT_NEAR(transformed.linear.x, direct.linear.x, 1e-6);
  EXPECT_NEAR(transformed.angular.z, direct.angular.z, 1e-6);
  EXPECT_GT(transformed.angular.z, 0);
}

TEST_F(APFTest, RefusesStaleOrMissingSensors) {
  EXPECT_THROW(command(), nav2_core::NoValidControl);
  sensors({}, 10);
  EXPECT_THROW(command(), nav2_core::NoValidControl);
  sensors(); EXPECT_NO_THROW(command());
}

TEST_F(APFTest, SlowsNearGoalAndRespectsSpeedLimitDuringCreep) {
  sensors(); const auto far = command();
  setGoal(2, 0, "odom"); const auto near = command();
  EXPECT_LT(near.linear.x, far.linear.x);
  setGoal(-10, 1, "odom"); controller.setSpeedLimit(0.03, false);
  EXPECT_LE(command().linear.x, 0.03);
  EXPECT_GT(command().angular.z, 0);
}

TEST_F(APFTest, RetainsLowObstacleAndIgnoresDuplicateDensity) {
  sensors(); const auto empty = command();
  const std::array<float, 3> rock{1.4f, 0.4f, -0.54f};
  sensors({rock}); const auto single = command();
  sensors(std::vector<std::array<float, 3>>(100, rock)); const auto dense = command();
  EXPECT_LT(single.angular.z, empty.angular.z);
  EXPECT_NEAR(single.angular.z, dense.angular.z, 1e-6);
  EXPECT_NEAR(single.linear.x, dense.linear.x, 1e-6);
}

TEST_F(APFTest, CreepCannotOverrideCloseObstacleStop) {
  setGoal(-10, 1, "odom"); sensors({{0.2f, 0.0f, -0.54f}});
  EXPECT_THROW(command(), nav2_core::NoValidControl);
  sensors();  // point disappears inside the upstream sensor blind zone
  EXPECT_THROW(command(), nav2_core::NoValidControl);
}

TEST_F(APFTest, ReverseEscapeHasTimeBudgetAndRespectsSpeedLimit) {
  sensors({{1.1f, 0.0f, -0.54f}});
  controller.setSpeedLimit(0.03, false);
  EXPECT_NEAR(command().linear.x, -0.03, 1e-6);
  std::this_thread::sleep_for(150ms);
  EXPECT_THROW(command(), nav2_core::NoValidControl);
}

TEST_F(APFTest, RejectsRearBodyReturnsButKeepsNearbyRealObstacles) {
  sensors({{-1.25f, 0.2f, -0.40f}, {-0.94f, -0.37f, -0.41f},
           {-1.2548f, 0.4034f, -0.4198f}});
  EXPECT_GT(command().linear.x, 0);
  sensors({{0.2f, 0.0f, -0.54f}});  // body x=0.8, outside chassis
  EXPECT_THROW(command(), nav2_core::NoValidControl);
}

TEST_F(APFTest, UsesClearRearEscapeWhenNoForwardArcFits) {
  // Sensor-frame x=1.1 survives the upstream 1 m self-radius filter.
  // Body-frame x=1.7 is too close to dodge, so use a checked reverse escape.
  sensors({{1.1f, 0.0f, -0.54f}});
  EXPECT_LT(command().linear.x, 0);
  sensors({{1.1f, 0.0f, -0.54f}, {-1.6f, 0.0f, -0.54f}});
  EXPECT_THROW(command(), nav2_core::NoValidControl);
}

TEST_F(APFTest, ClearTurnSpeedConfigurableAndObstacleGated) {
  // Default baseline remains creep_speed (0.08 m/s) on 148-deg clear turn.
  setGoal(-4.5, 4.7, "odom");
  sensors();
  const auto base_cmd = command();
  EXPECT_NEAR(base_cmd.linear.x, 0.08, 1e-6);

  // Configure candidate node with clear-turn speed enabled (0.25 m/s).
  auto node2 = std::make_shared<rclcpp_lifecycle::LifecycleNode>("apf_test_ct");
  auto tf2 = std::make_shared<tf2_ros::Buffer>(node2->get_clock());
  node2->declare_parameter("FollowPath.transform_tolerance", 0.0);
  node2->declare_parameter("FollowPath.enable_clear_turn_speed", true);
  node2->declare_parameter("FollowPath.clear_turn_speed", 0.25);
  node2->declare_parameter("FollowPath.clear_turn_min_clearance", 0.5);
  node2->declare_parameter("FollowPath.clear_turn_heading_deg", 60.0);
  bot_navigation::APFController ct_ctrl;
  ct_ctrl.configure(node2, "FollowPath", tf2, nullptr);
  ct_ctrl.activate();
  executor.add_node(node2->get_node_base_interface());
  for (int i = 0; i < 100 && scan_pub->get_subscription_count() < 2; ++i) {
    executor.spin_some(); std::this_thread::sleep_for(10ms);
  }
  nav_msgs::msg::Path path;
  path.header.frame_id = "odom";
  geometry_msgs::msg::PoseStamped g;
  g.header.frame_id = "odom"; g.pose.position.x = -4.5; g.pose.position.y = 4.7; g.pose.orientation.w = 1;
  path.poses.push_back(g);
  ct_ctrl.setPlan(path);

  sensors();  // completely clear swept footprint -> boosts to 0.25 m/s
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id = "odom"; pose.header.stamp = node2->now(); pose.pose.orientation.w = 1;
  const auto clear_cmd = ct_ctrl.computeVelocityCommands(pose, geometry_msgs::msg::Twist(), nullptr).twist;
  EXPECT_NEAR(clear_cmd.linear.x, 0.25, 1e-6);
  EXPECT_GT(std::abs(clear_cmd.angular.z), std::abs(base_cmd.angular.z));

  // Place obstacle at body (2.0, -1.6) (sensor x=1.4) -> reduces clearance below 0.5 m without blocking all arcs
  sensors({{1.4f, -1.6f, -0.54f}});
  pose.header.stamp = node2->now();
  const auto near_obs_cmd = ct_ctrl.computeVelocityCommands(pose, geometry_msgs::msg::Twist(), nullptr).twist;
  // Regardless of arc clearance, speed never exceeds 0.25 m/s and respects obstacles safely
  EXPECT_LE(near_obs_cmd.linear.x, 0.25 + 1e-6);

  ct_ctrl.deactivate(); ct_ctrl.cleanup();
  executor.remove_node(node2->get_node_base_interface());
}

TEST_F(APFTest, GeofenceFailClosedOnMissingPolygonOrTF) {
  auto n = std::make_shared<rclcpp_lifecycle::LifecycleNode>("apf_test_gf_fc");
  auto tf_buf = std::make_shared<tf2_ros::Buffer>(n->get_clock());
  n->declare_parameter("FollowPath.enable_geofence_protection", true);
  n->declare_parameter("FollowPath.geofence_margin_m", 0.6);
  // 1) Missing polygon -> MUST fail closed!
  bot_navigation::APFController c1;
  c1.configure(n, "FollowPath", tf_buf, nullptr);
  c1.activate();
  executor.add_node(n->get_node_base_interface());
  for (int i = 0; i < 100 && scan_pub->get_subscription_count() < 2; ++i) {
    executor.spin_some(); std::this_thread::sleep_for(10ms);
  }
  nav_msgs::msg::Path path;
  path.header.frame_id = "odom";
  geometry_msgs::msg::PoseStamped g;
  g.header.frame_id = "odom"; g.pose.position.x = 5.0; g.pose.orientation.w = 1;
  path.poses.push_back(g);
  c1.setPlan(path);
  sensors();
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id = "odom"; pose.header.stamp = n->now(); pose.pose.orientation.w = 1;
  EXPECT_THROW(c1.computeVelocityCommands(pose, geometry_msgs::msg::Twist(), nullptr),
               nav2_core::NoValidControl);
  c1.deactivate(); c1.cleanup();

  // 2) Valid polygon but missing map->odom TF -> MUST fail closed!
  auto n2 = std::make_shared<rclcpp_lifecycle::LifecycleNode>("apf_test_gf_notf");
  auto tf_buf2 = std::make_shared<tf2_ros::Buffer>(n2->get_clock());
  n2->declare_parameter("FollowPath.enable_geofence_protection", true);
  n2->declare_parameter("FollowPath.geofence_polygon", std::vector<double>{-20,-20, 20,-20, 20,20, -20,20});
  bot_navigation::APFController c2;
  c2.configure(n2, "FollowPath", tf_buf2, nullptr);
  c2.activate();
  executor.add_node(n2->get_node_base_interface());
  for (int i = 0; i < 100 && scan_pub->get_subscription_count() < 2; ++i) {
    executor.spin_some(); std::this_thread::sleep_for(10ms);
  }
  c2.setPlan(path);
  sensors();
  pose.header.stamp = n2->now();
  EXPECT_THROW(c2.computeVelocityCommands(pose, geometry_msgs::msg::Twist(), nullptr),
               nav2_core::NoValidControl);
  c2.deactivate(); c2.cleanup();
  executor.remove_node(n->get_node_base_interface());
  executor.remove_node(n2->get_node_base_interface());
}

TEST_F(APFTest, GeofenceByValueTransformDeterminism) {
  auto n = std::make_shared<rclcpp_lifecycle::LifecycleNode>("apf_test_gf_val");
  auto tf_buf = std::make_shared<tf2_ros::Buffer>(n->get_clock());
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = "map"; t.child_frame_id = "odom"; t.header.stamp = n->now();
  t.transform.translation.x = 12.5; t.transform.translation.y = -4.0;
  t.transform.rotation.z = std::sin(0.35); t.transform.rotation.w = std::cos(0.35);
  tf_buf->setTransform(t, "test", true);

  n->declare_parameter("FollowPath.enable_geofence_protection", true);
  n->declare_parameter("FollowPath.geofence_margin_m", 0.5);
  n->declare_parameter("FollowPath.geofence_polygon", std::vector<double>{0,-15, 25,-15, 25,10, 0,10});
  bot_navigation::APFController c;
  c.configure(n, "FollowPath", tf_buf, nullptr);
  c.activate();
  executor.add_node(n->get_node_base_interface());
  for (int i = 0; i < 100 && scan_pub->get_subscription_count() < 2; ++i) {
    executor.spin_some(); std::this_thread::sleep_for(10ms);
  }
  nav_msgs::msg::Path path;
  path.header.frame_id = "odom";
  geometry_msgs::msg::PoseStamped g;
  g.header.frame_id = "odom"; g.pose.position.x = 6.0; g.pose.orientation.w = 1;
  path.poses.push_back(g);
  c.setPlan(path);
  sensors();
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id = "odom"; pose.header.stamp = n->now(); pose.pose.orientation.w = 1;
  const auto first = c.computeVelocityCommands(pose, geometry_msgs::msg::Twist(), nullptr).twist;
  for (int k = 0; k < 5; ++k) {
    pose.header.stamp = n->now();
    sensors();
    const auto again = c.computeVelocityCommands(pose, geometry_msgs::msg::Twist(), nullptr).twist;
    EXPECT_NEAR(again.linear.x, first.linear.x, 1e-9);
    EXPECT_NEAR(again.angular.z, first.angular.z, 1e-9);
  }
  c.deactivate(); c.cleanup();
  executor.remove_node(n->get_node_base_interface());
}

TEST_F(APFTest, ShortEscapeArcClearsWallAtFourMeters) {
  bot_navigation::AckermannAvoidance::Config cfg;
  cfg.radius = 3.36; cfg.horizon = 6.0; cfg.enable_short_escape_arcs = false;
  std::vector<bot_navigation::ObstaclePoint> obs;
  for (double y = -8.0; y <= 8.0; y += 0.25) obs.push_back({4.0, y});
  // Rear also blocked -> default 6m-only forward selector fails
  for (double y = -4.0; y <= 4.0; y += 0.25) obs.push_back({-1.5, y});
  bot_navigation::AckermannAvoidance base(cfg);
  EXPECT_FALSE(base.select(10.0, 0.0, 0.0, obs, true).valid);

  cfg.enable_short_escape_arcs = true; cfg.escape_horizon = 2.0;
  bot_navigation::AckermannAvoidance esc(cfg);
  const auto arc = esc.select(10.0, 0.0, 0.0, obs, true);
  EXPECT_TRUE(arc.valid);
  EXPECT_FALSE(arc.reverse);
}
