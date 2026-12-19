#include <gtest/gtest.h>
#include <bot_navigation/ackermann_avoidance.hpp>

using bot_navigation::AckermannAvoidance;
using bot_navigation::ObstaclePoint;

TEST(AckermannAvoidance, TurnsEarlyForCenteredObstacle) {
  AckermannAvoidance controller;
  auto arc = controller.select(12, 0, 0, {{4, 0}});
  ASSERT_TRUE(arc.valid);
  EXPECT_FALSE(arc.reverse);
  EXPECT_TRUE(arc.avoiding);
  EXPECT_GT(std::abs(arc.curvature), 0.05);
  EXPECT_LE(std::abs(arc.curvature), 1.0 / 3.36);
}

TEST(AckermannAvoidance, ChoosesOpenSideAndChecksRearBeforeReverse) {
  AckermannAvoidance controller;
  std::vector<ObstaclePoint> wall{{4, 0}};
  for (double x = 1; x < 7; x += 0.2) wall.push_back({x, 1.0});
  auto arc = controller.select(12, 0, 0, wall);
  ASSERT_TRUE(arc.valid);
  EXPECT_FALSE(arc.reverse);
  EXPECT_LT(arc.curvature, 0);
  arc = controller.select(12, 0, 0, {{1.7, 0}});
  ASSERT_TRUE(arc.valid);
  EXPECT_TRUE(arc.reverse);
  EXPECT_FALSE(controller.select(12, 0, 0, {{1.7, 0}}, false).valid);
  EXPECT_FALSE(controller.select(12, 0, 0, {{1.7, 0}, {-1.0, 0}}).valid);
}

TEST(AckermannAvoidance, PassesRockAndReturnsToGoalWithoutFootprintContact) {
  AckermannAvoidance controller;
  std::vector<ObstaclePoint> rock;
  for (int i = 0; i < 40; ++i) {
    const double t = 2 * M_PI * i / 40;
    rock.push_back({4 + 0.5 * std::cos(t), 0.5 * std::sin(t)});
  }
  double x = 0, y = 0, yaw = 0;
  bool avoided = false;
  for (int i = 0; i < 1800 && std::hypot(12 - x, y) > 1.5; ++i) {
    std::vector<ObstaclePoint> body;
    for (const auto & p : rock) {
      const double dx = p.x - x, dy = p.y - y;
      const double bx = dx * std::cos(yaw) + dy * std::sin(yaw);
      const double by = -dx * std::sin(yaw) + dy * std::cos(yaw);
      ASSERT_FALSE(std::abs(bx) < 0.7 && std::abs(by) < 0.4);
      if (std::hypot(bx, by) < 8) body.push_back({bx, by});
    }
    const double gx = (12 - x) * std::cos(yaw) - y * std::sin(yaw);
    const double gy = -(12 - x) * std::sin(yaw) - y * std::cos(yaw);
    const auto arc = controller.select(gx, gy, std::atan2(gy, gx), body);
    ASSERT_TRUE(arc.valid) << "at " << x << "," << y << " yaw " << yaw;
    ASSERT_FALSE(arc.reverse);  // detected early enough to pass going forward
    EXPECT_LE(std::abs(arc.curvature), 1.0 / 3.36);
    avoided |= arc.avoiding;
    const double ds = 0.025;  // 0.25 m/s, 100 ms controller cycle
    x += ds * std::cos(yaw + 0.5 * ds * arc.curvature);
    y += ds * std::sin(yaw + 0.5 * ds * arc.curvature);
    yaw += ds * arc.curvature;
  }
  EXPECT_TRUE(avoided);
  EXPECT_LT(std::hypot(12 - x, y), 1.5);
}
