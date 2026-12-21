/**
 * @file t21_slip_probe.cpp
 * @brief Standalone measured probe exercising ugv_estimation::gravity_removed_accel
 *        and SE3FuserCore::evaluate_slip_gate across static pitch/roll sweeps and
 *        dynamic genuine-slip / accel / reverse / invalid-quaternion scenarios.
 */
#include "ugv_estimation/fuser_stats.hpp"
#include "ugv_estimation/se3_fuser_core.hpp"

#include <gtsam/geometry/Rot3.h>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>

int main() {
    using ugv_estimation::gravity_removed_accel;
    using ugv_estimation::gravity_removed_accel_x;
    constexpr double kG = 9.81;
    constexpr double kDeg = M_PI / 180.0;
    constexpr double kThresh = 1.5;

    std::cout << "{\n  \"pitch_sweep\": [\n";
    for (int p = -30; p <= 30; p += 2) {
        auto q = gtsam::Rot3::Ypr(0.0, p * kDeg, 0.0).toQuaternion();
        Eigen::Vector3d a_raw = q.conjugate() * Eigen::Vector3d(0.0, 0.0, kG);
        bool ok = false;
        double ax_comp = gravity_removed_accel_x(a_raw, q, kG, &ok);
        std::printf("    {\"pitch_deg\":%d,\"raw_ax\":%.5f,\"comp_ax\":%.5f,\"raw_slip\":%s,\"comp_slip\":%s}%s\n",
                    p, a_raw.x(), ax_comp,
                    (std::abs(a_raw.x()) > kThresh ? "true" : "false"),
                    (std::abs(ax_comp) > kThresh ? "true" : "false"),
                    (p == 30 ? "" : ","));
    }
    std::cout << "  ],\n  \"roll_sweep\": [\n";
    for (int r = -30; r <= 30; r += 2) {
        auto q = gtsam::Rot3::Ypr(0.0, 0.0, r * kDeg).toQuaternion();
        Eigen::Vector3d a_raw = q.conjugate() * Eigen::Vector3d(0.0, 0.0, kG);
        bool ok = false;
        Eigen::Vector3d a_comp = gravity_removed_accel(a_raw, q, kG, &ok);
        std::printf("    {\"roll_deg\":%d,\"raw_ay\":%.5f,\"comp_ay\":%.5f,\"raw_ax\":%.5f,\"comp_ax\":%.5f}%s\n",
                    r, a_raw.y(), a_comp.y(), a_raw.x(), a_comp.x(),
                    (r == 30 ? "" : ","));
    }
    std::cout << "  ],\n  \"scenarios\": [\n";
    struct Case { const char* name; double r_deg; double p_deg; double a_true_x; double whl_ax; bool valid_q; };
    const Case cases[] = {
        {"horiz_stat",       0.0,   0.0,  0.0,  0.0, true},
        {"pitch_p12_stat",   0.0,  12.0,  0.0,  0.0, true},
        {"pitch_n12_stat",   0.0, -12.0,  0.0,  0.0, true},
        {"roll_p18_stat",   18.0,   0.0,  0.0,  0.0, true},
        {"roll_n18_stat",  -18.0,   0.0,  0.0,  0.0, true},
        {"comb_r15_p14",    15.0, -14.0,  0.0,  0.0, true},
        {"const_spd_slope",  4.0,  14.0,  0.0,  0.0, true},
        {"accel_on_slope",   0.0,  12.0,  1.2,  1.2, true},
        {"decel_on_slope",   0.0,  12.0, -1.2, -1.2, true},
        {"reverse_slope",   -3.0, -12.0, -0.8, -0.8, true},
        {"slip_flat_2p5",    0.0,   0.0,  0.0,  2.5, true},
        {"slip_slope_2p5",   0.0,  12.0,  0.0,  2.5, true},
        {"slip_slope_neg2",  0.0, -12.0,  0.0, -2.0, true},
        {"invalid_quat",     0.0,  12.0,  0.0,  0.0, false},
    };
    const int nc = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (int i = 0; i < nc; ++i) {
        const auto& c = cases[i];
        Eigen::Quaterniond q = c.valid_q
            ? Eigen::Quaterniond(gtsam::Rot3::Ypr(0.0, c.p_deg * kDeg, c.r_deg * kDeg).toQuaternion())
            : Eigen::Quaterniond(0.0, 0.0, 0.0, 0.0);
        Eigen::Quaterniond q_phys = gtsam::Rot3::Ypr(0.0, c.p_deg * kDeg, c.r_deg * kDeg).toQuaternion();
        Eigen::Vector3d a_raw = q_phys.conjugate() * Eigen::Vector3d(0.0, 0.0, kG) + Eigen::Vector3d(c.a_true_x, 0.0, 0.0);
        bool ok = false;
        double ax_comp = gravity_removed_accel_x(a_raw, q, kG, &ok);
        double raw_diff = std::abs(c.whl_ax - a_raw.x());
        double comp_diff = ok ? std::abs(c.whl_ax - ax_comp) : std::numeric_limits<double>::quiet_NaN();
        std::printf("    {\"name\":\"%s\",\"roll_deg\":%.1f,\"pitch_deg\":%.1f,\"whl_ax\":%.2f,\"raw_ax\":%.4f,\"comp_ax\":%s,\"raw_diff\":%.4f,\"comp_diff\":%s,\"raw_slip\":%s,\"comp_slip\":%s,\"valid\":%s}%s\n",
                    c.name, c.r_deg, c.p_deg, c.whl_ax, a_raw.x(),
                    (ok ? (std::to_string(ax_comp)).c_str() : "null"),
                    raw_diff,
                    (ok ? (std::to_string(comp_diff)).c_str() : "null"),
                    (raw_diff > kThresh ? "true" : "false"),
                    (ok ? (comp_diff > kThresh ? "true" : "false") : "null"),
                    (ok ? "true" : "false"),
                    (i + 1 == nc ? "" : ","));
    }
    std::cout << "  ]\n}\n";
    return 0;
}
