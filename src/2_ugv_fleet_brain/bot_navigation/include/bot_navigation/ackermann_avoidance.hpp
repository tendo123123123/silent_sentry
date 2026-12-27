#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace bot_navigation {

struct ObstaclePoint { double x = 0, y = 0; };

// Short sensor-space arc selection, without a map or global route search.
// APF supplies the preferred direction; the swept vehicle footprint decides
// which steering commands are feasible. Coordinates are in the body frame.
class AckermannAvoidance {
public:
  struct Config {
    double radius = 3.36;
    double horizon = 6.0;
    double half_length = 0.85;  // 0.70 m chassis + 0.15 m clearance
    double half_width = 0.55;   // 0.40 m chassis + 0.15 m clearance
    double reverse_distance = 1.5;
    bool enable_curved_reverse = false;
    bool enable_short_escape_arcs = false;
    double escape_horizon = 2.0;
  };
  struct Arc {
    bool valid = false;
    bool reverse = false;
    bool avoiding = false;
    double curvature = 0;
    double clearance = 0;
    int geofence_blocked = 0;
  };

  AckermannAvoidance() = default;
  explicit AckermannAvoidance(const Config & cfg) : cfg_(cfg) {}
  void reset() { side_ = 0; previous_curvature_ = 0; }

  // Optional `pose_allowed(bx, by, btheta)` checks each sampled body-frame arc pose
  // against an external constraint (e.g., live continuous geofence containment).
  Arc select(double gx, double gy, double preferred_heading,
             const std::vector<ObstaclePoint> & obstacles, bool allow_reverse = true,
             const std::function<bool(double, double, double)> & pose_allowed = nullptr) {
    const double distance = std::hypot(gx, gy);
    const double length = std::clamp(distance, 2.0, cfg_.horizon);
    const double max_k = 1.0 / cfg_.radius;
    const double goal_k = std::clamp(2.0 * gy / std::max(1.0, distance * distance),
                                    -max_k, max_k);
    const bool goal_blocked = clearance(goal_k, length, obstacles) <= 0 ||
      (pose_allowed && !arcAllowed(goal_k, length, pose_allowed));
    if (!goal_blocked) side_ = 0;
    Arc best;
    int gf_blocked = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int i = 0; i <= 22; ++i) {
      const double k = i == 22 ? previous_curvature_ :
        i == 21 ? goal_k : max_k * (i - 10) / 10.0;
      const double gap = clearance(k, length, obstacles);
      if (gap <= 0) continue;
      if (pose_allowed && !arcAllowed(k, length, pose_allowed)) {
        ++gf_blocked;
        continue;
      }
      const double theta = k * length;
      const double x = std::abs(k) < 1e-8 ? length : std::sin(theta) / k;
      const double y = std::abs(k) < 1e-8 ? 0.0 : (1.0 - std::cos(theta)) / k;
      // Favor progress and the APF direction, with clearance and side
      // persistence to break a symmetric head-on force equilibrium.
      double score = distance - std::hypot(gx - x, gy - y)
        + 0.35 * std::cos(theta - preferred_heading)
        - 0.8 / (gap + 0.1)
        - 0.2 * std::abs(k - previous_curvature_);
      if (goal_blocked && side_ != 0 && k * side_ > 0) score += 0.6;
      if (score > best_score) {
        best_score = score;
        best = {true, false, goal_blocked, k, gap, gf_blocked};
      }
    }
    if (best.valid) {
      best.geofence_blocked = gf_blocked;
      if (goal_blocked && std::abs(best.curvature) > 1e-4) {
        side_ = best.curvature > 0 ? 1 : -1;
      }
      previous_curvature_ = best.curvature;
      return best;
    }
    // Task 51 P2.3: When full-horizon forward arcs are blocked, try shorter
    // full-footprint-checked forward escape arcs (e.g. 2.0 m) before reversing.
    if (cfg_.enable_short_escape_arcs && length > cfg_.escape_horizon + 0.05) {
      const double esc_len = cfg_.escape_horizon;
      for (int i = 0; i <= 21; ++i) {
        const double k = i == 21 ? goal_k : max_k * (i - 10) / 10.0;
        const double gap = clearance(k, esc_len, obstacles);
        if (gap <= 0) continue;
        if (pose_allowed && !arcAllowed(k, esc_len, pose_allowed)) {
          ++gf_blocked;
          continue;
        }
        const double theta = k * esc_len;
        const double x = std::abs(k) < 1e-8 ? esc_len : std::sin(theta) / k;
        const double y = std::abs(k) < 1e-8 ? 0.0 : (1.0 - std::cos(theta)) / k;
        double score = distance - std::hypot(gx - x, gy - y)
          + 0.35 * std::cos(theta - preferred_heading)
          - 0.6 / (gap + 0.1);
        if (score > best_score) {
          best_score = score;
          best = {true, false, true, k, gap, gf_blocked};
        }
      }
      if (best.valid) {
        best.geofence_blocked = gf_blocked;
        previous_curvature_ = best.curvature;
        return best;
      }
    }
    // No forward arc is clear (and geofence-contained). Try checked reverse arcs.
    if (allow_reverse) {
      const std::vector<double> rev_ks = cfg_.enable_curved_reverse
        ? std::vector<double>{0.0, 0.5 * max_k, -0.5 * max_k, max_k, -max_k}
        : std::vector<double>{0.0};
      const std::vector<double> rev_dists = cfg_.enable_short_escape_arcs
        ? std::vector<double>{cfg_.reverse_distance, 0.75}
        : std::vector<double>{cfg_.reverse_distance};
      Arc best_rev;
      double best_rev_gap = 0.0;
      for (double rd : rev_dists) {
        for (double rk : rev_ks) {
          const double rear_gap = cfg_.enable_short_escape_arcs
            ? reverseEscapeClearance(rk, -rd, obstacles)
            : clearance(rk, -rd, obstacles);
          if (rear_gap <= 0) continue;
          if (pose_allowed && !arcAllowed(rk, -rd, pose_allowed)) {
            ++gf_blocked;
            continue;
          }
          if (rear_gap > best_rev_gap) {
            best_rev_gap = rear_gap;
            best_rev = {true, true, true, rk, rear_gap, gf_blocked};
          }
        }
        if (best_rev.valid) {
          best_rev.geofence_blocked = gf_blocked;
          return best_rev;
        }
      }
    }
    return {false, false, false, 0.0, 0.0, gf_blocked};
  }

private:
  // Task 51 P0.10: Conservative 0.10 m arc sampling (matches obstacle clearance step).
  bool arcAllowed(double k, double length,
                  const std::function<bool(double, double, double)> & pose_allowed) const {
    const int steps = std::max(1, static_cast<int>(std::ceil(std::abs(length) / 0.10)));
    for (int i = 1; i <= steps; ++i) {
      const double s = length * i / steps;
      const double theta = k * s;
      const double x = std::abs(k) < 1e-8 ? s : std::sin(theta) / k;
      const double y = std::abs(k) < 1e-8 ? 0.0 : (1.0 - std::cos(theta)) / k;
      if (!pose_allowed(x, y, theta)) return false;
    }
    return true;
  }
  // Task 51 P2.3: For reverse escape arcs, allow backing away from a front-bumper
  // obstacle (p.x > 0 at s = 0) ONLY if clearance strictly grows along every future
  // pose (i >= 1) and no rear/side obstacle overlaps the padded footprint at s = 0.
  double reverseEscapeClearance(double k, double length,
                                const std::vector<ObstaclePoint> & obstacles) const {
    double gap = std::numeric_limits<double>::infinity();
    const int steps = std::max(1, static_cast<int>(std::ceil(std::abs(length) / 0.1)));
    // Check i = 0 strictly against obstacles at/behind center (never reverse into rear contact).
    for (const auto & p : obstacles) {
      if (p.x > 0.0) continue;
      const double bx = std::abs(p.x) - cfg_.half_length;
      const double by = std::abs(p.y) - cfg_.half_width;
      const double d = std::hypot(std::max(0.0, bx), std::max(0.0, by)) - 0.05;
      if (d <= 0) return 0;
    }
    // Check i = 1..steps with full padded footprint against ALL obstacles.
    for (int i = 1; i <= steps; ++i) {
      const double s = length * i / steps;
      const double theta = k * s;
      const double x = std::abs(k) < 1e-8 ? s : std::sin(theta) / k;
      const double y = std::abs(k) < 1e-8 ? 0.0 : (1 - std::cos(theta)) / k;
      const double c = std::cos(theta), sn = std::sin(theta);
      for (const auto & p : obstacles) {
        const double dx = p.x - x, dy = p.y - y;
        const double bx = std::abs(c * dx + sn * dy) - cfg_.half_length;
        const double by = std::abs(-sn * dx + c * dy) - cfg_.half_width;
        const double d = std::hypot(std::max(0.0, bx), std::max(0.0, by)) - 0.05;
        if (d <= 0) return 0;
        gap = std::min(gap, d);
      }
    }
    return gap;
  }

  double clearance(double k, double length,
                   const std::vector<ObstaclePoint> & obstacles) const {
    double gap = std::numeric_limits<double>::infinity();
    const int steps = std::max(1, static_cast<int>(std::ceil(std::abs(length) / 0.1)));
    for (int i = 0; i <= steps; ++i) {
      const double s = length * i / steps;
      const double theta = k * s;
      const double x = std::abs(k) < 1e-8 ? s : std::sin(theta) / k;
      const double y = std::abs(k) < 1e-8 ? 0.0 : (1 - std::cos(theta)) / k;
      const double c = std::cos(theta), sn = std::sin(theta);
      for (const auto & p : obstacles) {
        const double dx = p.x - x, dy = p.y - y;
        const double bx = std::abs(c * dx + sn * dy) - cfg_.half_length;
        const double by = std::abs(-sn * dx + c * dy) - cfg_.half_width;
        // Extra 5 cm covers the gap between consecutive 10 cm samples.
        const double d = std::hypot(std::max(0.0, bx), std::max(0.0, by)) - 0.05;
        if (d <= 0) return 0;
        gap = std::min(gap, d);
      }
    }
    return gap;
  }

  Config cfg_;
  int side_ = 0;
  double previous_curvature_ = 0;
};
}  // namespace bot_navigation
