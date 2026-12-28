#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <bot_navigation/ackermann_avoidance.hpp>

namespace bot_navigation {

// Task 53 P2.2/P2.3: Conservative, zero-ground-truth runtime geofence supervisor.
// Models full URDF collision footprint (incl. forward rgb_camera bumper to +0.700 m),
// dimensionally consistent margins (chord sagitta, braking distance, sensor/command
// latency, heading uncertainty, time-growing dead-reckoning drift, and recent TRN
// correction jumps), degraded localization detection, and hysteresis.
class GeofenceSupervisor {
 public:
  enum class State {
    NORMAL,
    BOUNDARY_APPROACH,
    BOUNDARY_LIMITED,
    BOUNDARY_HOLD,
    LOCALIZATION_UNCERTAIN,
    INWARD_RECOVERY,
    SAFE_HOLD
  };

  static const char * stateName(State s) {
    switch (s) {
      case State::NORMAL: return "NORMAL";
      case State::BOUNDARY_APPROACH: return "BOUNDARY_APPROACH";
      case State::BOUNDARY_LIMITED: return "BOUNDARY_LIMITED";
      case State::BOUNDARY_HOLD: return "BOUNDARY_HOLD";
      case State::LOCALIZATION_UNCERTAIN: return "LOCALIZATION_UNCERTAIN";
      case State::INWARD_RECOVERY: return "INWARD_RECOVERY";
      case State::SAFE_HOLD: return "SAFE_HOLD";
    }
    return "SAFE_HOLD";
  }

  struct Config {
    // ALPHA_FULL_COLLISION_BOUNDS from bot.urdf.xacro (incl. rgb_camera at +0.700 m)
    double x_min = -0.685;
    double x_max = 0.700;
    double y_min = -0.405;
    double y_max = 0.405;
    double base_margin_m = 1.0;          // minimum static uncertainty pad
    double chord_sagitta_m = 0.06;       // arc discretization pad
    double max_decel_mps2 = 0.50;        // conservative braking deceleration
    double cmd_latency_s = 0.25;         // controller + actuator latency bound
    double drift_rate_mps = 0.05;        // conservative uncompensated drift growth (m/s)
    double max_drift_pad_m = 4.0;        // cap on drift-time uncertainty expansion
    double trn_jump_gain = 0.50;         // fraction of recent TRN jump retained as pad
    double max_margin_m = 6.0;           // hard upper bound on effective margin
    double approach_band_m = 3.0;        // distance beyond eff_margin for BOUNDARY_APPROACH
    double limited_band_m = 1.5;         // distance beyond eff_margin for BOUNDARY_LIMITED
    double hold_exit_hysteresis_m = 0.50;// hysteresis band before releasing BOUNDARY_HOLD
    double min_hold_dwell_s = 2.0;       // minimum hold duration before release
    double max_tf_age_s = 0.50;          // stale TF threshold -> LOCALIZATION_UNCERTAIN
    double max_trn_age_s = 90.0;         // prolonged correction gap -> LOCALIZATION_UNCERTAIN near edge
    double uncertain_edge_band_m = 8.0;  // hold when uncertain within this distance of boundary
    double limited_speed_mps = 0.20;     // speed cap inside BOUNDARY_LIMITED
    double approach_speed_mps = 0.35;    // speed cap inside BOUNDARY_APPROACH
    double inward_recovery_speed_mps = 0.15;
    double inward_recovery_max_s = 10.0;
    double min_inward_gain_m = 0.10;     // required conservative clearance increase
  };

  struct Inputs {
    double now_s = 0.0;
    bool tf_available = false;
    double tf_age_s = 0.0;
    bool pose_finite = false;
    double est_x = 0.0;
    double est_y = 0.0;
    double est_yaw = 0.0;
    double speed_mps = 0.0;
    double yaw_sigma_rad = 0.05;
    double pos_sigma_m = 0.0;            // 0 if uncalibrated/unavailable
    double trn_age_s = 0.0;              // seconds since last accepted TRN correction
    double last_trn_jump_m = 0.0;        // magnitude of last accepted TRN correction
    bool obs_fresh = true;
    bool zero_wheel_feedback_fault = false;
    int poly_version = -1;
    std::vector<ObstaclePoint> poly;
  };

  struct MarginBreakdown {
    double base_m = 0.0;
    double chord_m = 0.0;
    double braking_m = 0.0;
    double latency_m = 0.0;
    double heading_m = 0.0;
    double loc_unc_m = 0.0;
    double total_m = 0.0;
  };

  struct Decision {
    State state = State::SAFE_HOLD;
    double raw_signed_clearance_m = -std::numeric_limits<double>::infinity();
    double conservative_clearance_m = -std::numeric_limits<double>::infinity();
    MarginBreakdown margin;
    double max_allowed_speed_mps = 0.0;
    bool motion_allowed = false;
    bool inward_only = false;
    std::string reason;
  };

  GeofenceSupervisor() = default;
  explicit GeofenceSupervisor(const Config & cfg) : cfg_(cfg) {}

  void reset() {
    state_ = State::NORMAL;
    state_enter_s_ = -1e9;
    last_poly_ver_ = -1;
    inward_recovery_start_s_ = -1e9;
  }

  State state() const { return state_; }
  const Config & config() const { return cfg_; }

  MarginBreakdown computeMargin(const Inputs & in) const {
    MarginBreakdown m;
    m.base_m = std::max(0.0, cfg_.base_margin_m);
    m.chord_m = std::max(0.0, cfg_.chord_sagitta_m);
    const double v = std::abs(std::isfinite(in.speed_mps) ? in.speed_mps : 0.0);
    const double a = std::max(0.05, cfg_.max_decel_mps2);
    m.braking_m = (v * v) / (2.0 * a);
    const double age = std::max(0.0, std::isfinite(in.tf_age_s) ? in.tf_age_s : 0.0);
    m.latency_m = v * (age + std::max(0.0, cfg_.cmd_latency_s));
    const double ys = std::clamp(std::isfinite(in.yaw_sigma_rad) ? std::abs(in.yaw_sigma_rad) : 0.1, 0.0, M_PI / 2.0);
    m.heading_m = std::max(std::abs(cfg_.x_max), std::abs(cfg_.x_min)) * std::sin(ys);
    const double ps = (std::isfinite(in.pos_sigma_m) && in.pos_sigma_m > 0.0) ? in.pos_sigma_m : 0.0;
    const double trn_age = std::max(0.0, std::isfinite(in.trn_age_s) ? in.trn_age_s : 0.0);
    const double drift_pad = std::min(cfg_.max_drift_pad_m, cfg_.drift_rate_mps * trn_age);
    const double jump_pad = std::max(0.0, std::isfinite(in.last_trn_jump_m) ? in.last_trn_jump_m : 0.0) * cfg_.trn_jump_gain;
    m.loc_unc_m = ps + drift_pad + jump_pad;
    m.total_m = std::clamp(
        m.base_m + m.chord_m + m.braking_m + m.latency_m + m.heading_m + m.loc_unc_m,
        m.base_m,
        cfg_.max_margin_m);
    return m;
  }

  static double ptToSegDist(double px, double py, double ax, double ay, double bx, double by) {
    const double dx = bx - ax, dy = by - ay;
    const double l2 = dx * dx + dy * dy;
    if (l2 <= 1e-18) return std::hypot(px - ax, py - ay);
    const double t = std::clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0);
    return std::hypot(px - (ax + t * dx), py - (ay + t * dy));
  }

  static double segCross(const ObstaclePoint & a, const ObstaclePoint & b, const ObstaclePoint & c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  }

  static bool pointInPoly(double x, double y, const std::vector<ObstaclePoint> & poly) {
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

  static bool footprintContainedExact(const std::array<ObstaclePoint, 4> & corners,
                                      const std::vector<ObstaclePoint> & poly) {
    if (poly.size() < 3) return false;
    constexpr double eps = 1e-9;
    for (size_t i = 0; i < 4; ++i) {
      const auto & c1 = corners[i];
      const auto & c2 = corners[(i + 1) % 4];
      for (size_t j = 0; j < poly.size(); ++j) {
        const auto & e1 = poly[j];
        const auto & e2 = poly[(j + 1) % poly.size()];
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
    for (const auto & v : poly) {
      bool in_quad = true;
      for (size_t i = 0; i < 4; ++i) {
        if (segCross(corners[i], corners[(i + 1) % 4], v) <= eps) {
          in_quad = false;
          break;
        }
      }
      if (in_quad) return false;
    }
    return true;
  }

  // Validate polygon minimally (size >= 3, finite coordinates, non-zero area).
  static bool isValidPolygon(const std::vector<ObstaclePoint> & poly) {
    if (poly.size() < 3) return false;
    double area2 = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
      const auto & a = poly[i];
      const auto & b = poly[(i + 1) % poly.size()];
      if (!std::isfinite(a.x) || !std::isfinite(a.y)) return false;
      area2 += a.x * b.y - b.x * a.y;
    }
    return std::abs(area2) > 1e-6;
  }

  double footprintSignedDistance(double x, double y, double yaw,
                                 const std::vector<ObstaclePoint> & poly,
                                 double margin_m = 0.0) const {
    if (!isValidPolygon(poly)) return -std::numeric_limits<double>::infinity();
    const double xmin = cfg_.x_min - margin_m, xmax = cfg_.x_max + margin_m;
    const double ymin = cfg_.y_min - margin_m, ymax = cfg_.y_max + margin_m;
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
      const bool in = pointInPoly(pt.x, pt.y, poly);
      double d_edge = std::numeric_limits<double>::infinity();
      for (size_t j = 0; j < poly.size(); ++j) {
        const auto & e1 = poly[j];
        const auto & e2 = poly[(j + 1) % poly.size()];
        d_edge = std::min(d_edge, ptToSegDist(pt.x, pt.y, e1.x, e1.y, e2.x, e2.y));
      }
      if (!in) all_in = false;
      min_d = std::min(min_d, in ? d_edge : -d_edge);
    }
    if (!all_in) return min_d;
    if (!footprintContainedExact(corners, poly)) return -1e-3;
    return min_d;
  }

  // Evaluate whether an inward recovery maneuver is strictly permitted.
  bool canAttemptInwardRecovery(const Inputs & in, double candidate_x, double candidate_y, double candidate_yaw) const {
    if (!in.tf_available || !in.pose_finite || !in.obs_fresh || in.zero_wheel_feedback_fault) return false;
    if (in.tf_age_s > cfg_.max_tf_age_s) return false;
    if (!isValidPolygon(in.poly)) return false;
    const double cur_sd = footprintSignedDistance(in.est_x, in.est_y, in.est_yaw, in.poly, 0.0);
    const double cand_sd = footprintSignedDistance(candidate_x, candidate_y, candidate_yaw, in.poly, 0.0);
    return std::isfinite(cand_sd) && cand_sd >= cur_sd + cfg_.min_inward_gain_m;
  }

  Decision update(const Inputs & in) {
    Decision d;
    d.margin = computeMargin(in);
    if (!isValidPolygon(in.poly)) {
      return transition(State::SAFE_HOLD, in.now_s, d, "invalid_or_missing_polygon");
    }
    if (!in.tf_available) {
      return transition(State::LOCALIZATION_UNCERTAIN, in.now_s, d, "tf_unavailable");
    }
    if (!in.pose_finite || !std::isfinite(in.est_x) || !std::isfinite(in.est_y) || !std::isfinite(in.est_yaw)) {
      return transition(State::LOCALIZATION_UNCERTAIN, in.now_s, d, "non_finite_pose");
    }
    d.raw_signed_clearance_m = footprintSignedDistance(in.est_x, in.est_y, in.est_yaw, in.poly, 0.0);
    d.conservative_clearance_m = footprintSignedDistance(in.est_x, in.est_y, in.est_yaw, in.poly, d.margin.total_m);

    // Polygon shrink check: if polygon version changed and robot is now outside conservative margin, hold immediately.
    const bool poly_updated = (in.poly_version != last_poly_ver_);
    last_poly_ver_ = in.poly_version;
    if (in.zero_wheel_feedback_fault) {
      return transition(State::LOCALIZATION_UNCERTAIN, in.now_s, d, "zero_wheel_feedback_fault");
    }
    if (in.tf_age_s > cfg_.max_tf_age_s || in.tf_age_s < -cfg_.max_tf_age_s) {
      return transition(State::LOCALIZATION_UNCERTAIN, in.now_s, d, "stale_tf");
    }
    if (in.trn_age_s > cfg_.max_trn_age_s && d.raw_signed_clearance_m < cfg_.uncertain_edge_band_m) {
      return transition(State::LOCALIZATION_UNCERTAIN, in.now_s, d, "stale_trn_near_boundary");
    }
    if (d.raw_signed_clearance_m < 0.0) {
      // Raw estimated footprint already crosses boundary: permit inward-only recovery ONLY if observations are fresh.
      if (in.obs_fresh && (in.now_s - inward_recovery_start_s_ <= cfg_.inward_recovery_max_s || state_ != State::INWARD_RECOVERY)) {
        if (state_ != State::INWARD_RECOVERY) inward_recovery_start_s_ = in.now_s;
        d.inward_only = true;
        d.motion_allowed = true;
        d.max_allowed_speed_mps = cfg_.inward_recovery_speed_mps;
        return transition(State::INWARD_RECOVERY, in.now_s, d, poly_updated ? "polygon_shrink_outside" : "footprint_outside_inward_only");
      }
      return transition(State::SAFE_HOLD, in.now_s, d, "outside_without_safe_inward_recovery");
    }

    // Hysteresis on releasing BOUNDARY_HOLD / LOCALIZATION_UNCERTAIN / INWARD_RECOVERY
    const double dwell = in.now_s - state_enter_s_;
    if (state_ == State::BOUNDARY_HOLD || state_ == State::LOCALIZATION_UNCERTAIN || state_ == State::INWARD_RECOVERY) {
      const bool cleared_hyst = (d.conservative_clearance_m >= cfg_.hold_exit_hysteresis_m) && (dwell >= cfg_.min_hold_dwell_s);
      if (!cleared_hyst) {
        d.inward_only = in.obs_fresh && (d.raw_signed_clearance_m > 0.0);
        d.motion_allowed = d.inward_only;
        d.max_allowed_speed_mps = d.inward_only ? cfg_.inward_recovery_speed_mps : 0.0;
        return transition(State::BOUNDARY_HOLD, in.now_s, d, "hysteresis_hold");
      }
    }

    if (d.conservative_clearance_m < 0.0) {
      d.inward_only = in.obs_fresh;
      d.motion_allowed = in.obs_fresh;
      d.max_allowed_speed_mps = in.obs_fresh ? cfg_.inward_recovery_speed_mps : 0.0;
      return transition(State::BOUNDARY_HOLD, in.now_s, d, poly_updated ? "polygon_shrink_margin_breach" : "margin_breach_hold");
    }
    if (d.conservative_clearance_m < cfg_.limited_band_m) {
      d.motion_allowed = true;
      d.max_allowed_speed_mps = cfg_.limited_speed_mps;
      return transition(State::BOUNDARY_LIMITED, in.now_s, d, "within_limited_band");
    }
    if (d.conservative_clearance_m < cfg_.approach_band_m) {
      d.motion_allowed = true;
      d.max_allowed_speed_mps = cfg_.approach_speed_mps;
      return transition(State::BOUNDARY_APPROACH, in.now_s, d, "within_approach_band");
    }
    d.motion_allowed = true;
    d.max_allowed_speed_mps = 1e9;
    return transition(State::NORMAL, in.now_s, d, "clear");
  }

  // Arc predicate: true iff (bx, by, btheta) in body frame preserves conservative containment
  // or strictly improves signed clearance when already inside margin/outside OR when inward_only=true.
  bool poseAllowedInMap(double mx, double my, double myaw,
                        const std::vector<ObstaclePoint> & poly,
                        const MarginBreakdown & margin,
                        double current_cons_sd,
                        bool inward_only = false) const {
    const double sd = footprintSignedDistance(mx, my, myaw, poly, margin.total_m);
    if (!std::isfinite(sd)) return false;
    if (inward_only || current_cons_sd < 0.0) {
      return sd > current_cons_sd + 1e-4;
    }
    return sd >= 0.0;
  }

 private:
  Decision transition(State next, double now_s, Decision d, const char * reason) {
    if (next != state_) {
      state_ = next;
      state_enter_s_ = now_s;
    }
    d.state = state_;
    d.reason = reason;
    return d;
  }

  Config cfg_;
  State state_ = State::NORMAL;
  double state_enter_s_ = -1e9;
  double inward_recovery_start_s_ = -1e9;
  int last_poly_ver_ = -1;
};

}  // namespace bot_navigation
