/**
 * @file fuser_replay_cli.cpp
 * @brief Pure C++ deterministic offline replay harness for SE3FuserCore.
 *
 * Eliminates ROS wall-timer jitter and DDS nondeterminism by replaying an exact
 * recorded `fuser_stream.jsonl` (IMU + wheel + optional TRN) strictly in
 * simulation-timestamp order against `libse3_fuser_core`.
 *
 * Ground truth is never loaded or consumed.
 */

#include "ugv_estimation/frame_geometry.hpp"
#include "ugv_estimation/fuser_stats.hpp"
#include "ugv_estimation/se3_fuser_core.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ugv_estimation;

bool extract_string(const std::string& line, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != '"') return false;
    ++pos;
    auto end = line.find('"', pos);
    if (end == std::string::npos) return false;
    out = line.substr(pos, end - pos);
    return true;
}

bool extract_int64(const std::string& line, const std::string& key, int64_t& out) {
    const std::string pat = "\"" + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    char* endptr = nullptr;
    out = std::strtoll(line.c_str() + pos, &endptr, 10);
    return endptr != (line.c_str() + pos);
}

bool extract_double(const std::string& line, const std::string& key, double& out) {
    const std::string pat = "\"" + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    char* endptr = nullptr;
    out = std::strtod(line.c_str() + pos, &endptr);
    return endptr != (line.c_str() + pos);
}

bool extract_array(const std::string& line, const std::string& key, std::vector<double>& out) {
    out.clear();
    const std::string pat = "\"" + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    auto end = line.find(']', pos + 1);
    if (end == std::string::npos) return false;
    std::istringstream ss(line.substr(pos + 1, end - pos - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        char* endptr = nullptr;
        double v = std::strtod(tok.c_str(), &endptr);
        if (endptr == tok.c_str()) return false;
        out.push_back(v);
    }
    return true;
}

std::string fmt(double v, int p = 6) {
    if (!std::isfinite(v)) return "null";
    char b[64];
    std::snprintf(b, sizeof(b), "%.*f", p, v);
    return std::string(b);
}

struct Options {
    std::string stream_path;
    std::string out_dir;
    std::string mode = "trn_on";  // trn_on, trn_off, no_trn_pub
    bool gravity_comp_slip = true;
    bool accumulate_mahal_dist = true;
    double slip_cov_multiplier = 25.0;
    double slip_accel_threshold = 1.5;
    double local_kf_period_s = 2.0;
    double common_sample_dt_s = 0.1;  // 10 Hz common output timeline
    double max_mahal = 5.0;
    double trn_cov_scale = 1.0;
    double nonholonomic_sigma_y = 0.50;
    double continuity_sigma_yaw = 0.25;
    double continuity_sigma_z = 0.50;
    double max_imu_preint_dt_s = 5.0;
    double wheel_stale_timeout_s = 0.5;
    bool sort_chronological = true;
    bool use_cum_dist_mahal = false;
    bool use_trn_z = true;
    bool use_trn_yaw = true;
    bool align_trn_rp = false;
    int skip_trn_idx = -1;
    int64_t common_kf_skip_near_ns = 0;
    std::string common_kf_path;
};

void print_usage() {
    std::cerr << "Usage: fuser_replay_cli --stream <fuser_stream.jsonl> --out-dir <dir> [options]\n"
              << "  --mode trn_on|trn_off|no_trn_pub\n"
              << "  --gravity-comp 0|1 (default 1)\n"
              << "  --accum-mahal 0|1 (default 1)\n"
              << "  --cum-dist-mahal 0|1 (default 0; 1 uses cumulative path instead of net displacement)\n"
              << "  --preserve-file-order (disable chronological src_ns sorting)\n"
              << "  --common-kf-from <events.jsonl> (insert local KFs at reference event timestamps)\n"
              << "  --common-kf-skip-near-ms <ms> (skip common local KF within ms of a TRN KF)\n"
              << "  --use-trn-z 0|1 (default 1; 0 relaxes Z variance to 1e6)\n"
              << "  --use-trn-yaw 0|1 (default 1; 0 relaxes yaw variance to 1e6)\n"
              << "  --skip-trn-idx <k> (counterfactual: replace kth TRN factor with local KF)\n"
              << "  --slip-mult <double> (default 25.0)\n"
              << "  --slip-thresh <double> (default 1.5)\n"
              << "  --local-kf-period <double> (default 2.0)\n"
              << "  --sample-dt <double> (default 0.1)\n"
              << "  --max-mahal <double> (default 5.0)\n";
}

int type_rank(const std::string& t) {
    if (t == "imu") return 0;
    if (t == "whl") return 1;
    if (t == "trn") return 2;
    return 3;
}

struct StreamRecord {
    int64_t ns;
    int rank;
    uint64_t file_idx;
    std::string type;
    std::string line;
};

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { print_usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--stream") opt.stream_path = need();
        else if (a == "--out-dir") opt.out_dir = need();
        else if (a == "--mode") opt.mode = need();
        else if (a == "--gravity-comp") opt.gravity_comp_slip = (std::atoi(need().c_str()) != 0);
        else if (a == "--accum-mahal") opt.accumulate_mahal_dist = (std::atoi(need().c_str()) != 0);
        else if (a == "--cum-dist-mahal") opt.use_cum_dist_mahal = (std::atoi(need().c_str()) != 0);
        else if (a == "--preserve-file-order") opt.sort_chronological = false;
        else if (a == "--common-kf-from") opt.common_kf_path = need();
        else if (a == "--common-kf-skip-near-ms") opt.common_kf_skip_near_ns = static_cast<int64_t>(std::atoll(need().c_str())) * 1000000LL;
        else if (a == "--use-trn-z") opt.use_trn_z = (std::atoi(need().c_str()) != 0);
        else if (a == "--use-trn-yaw") opt.use_trn_yaw = (std::atoi(need().c_str()) != 0);
        else if (a == "--align-trn-rp") opt.align_trn_rp = (std::atoi(need().c_str()) != 0);
        else if (a == "--skip-trn-idx") opt.skip_trn_idx = std::atoi(need().c_str());
        else if (a == "--slip-mult") opt.slip_cov_multiplier = std::atof(need().c_str());
        else if (a == "--slip-thresh") opt.slip_accel_threshold = std::atof(need().c_str());
        else if (a == "--local-kf-period") opt.local_kf_period_s = std::atof(need().c_str());
        else if (a == "--sample-dt") opt.common_sample_dt_s = std::atof(need().c_str());
        else if (a == "--max-mahal") opt.max_mahal = std::atof(need().c_str());
        else { print_usage(); return 2; }
    }
    if (opt.stream_path.empty() || opt.out_dir.empty()) {
        print_usage();
        return 2;
    }

    const bool enable_trn_factors = (opt.mode != "trn_off");
    const bool send_trn = (opt.mode != "no_trn_pub");

    FuserConfig cfg{};
    cfg.imu_accel_noise = 0.35;
    cfg.imu_gyro_noise = 0.08;
    cfg.imu_integration_noise = 0.01;
    cfg.imu_accel_bias_noise = 0.005;
    cfg.imu_gyro_bias_noise = 0.001;
    cfg.initial_pose_sigma = 1.0;
    cfg.initial_vel_sigma = 1e-4;
    cfg.initial_bias_sigma = 1e-4;
    cfg.slip_accel_threshold = opt.slip_accel_threshold;
    cfg.slip_cov_multiplier = opt.slip_cov_multiplier;
    cfg.gravity_compensate_slip = opt.gravity_comp_slip;
    cfg.gravity_mps2 = 9.81;
    cfg.max_imu_preint_dt_s = opt.max_imu_preint_dt_s;
    cfg.ahrs_yaw_sigma = 1e6;
    cfg.nonholonomic_sigma_y = opt.nonholonomic_sigma_y;
    cfg.continuity_sigma_yaw = opt.continuity_sigma_yaw;
    cfg.continuity_sigma_z = opt.continuity_sigma_z;
    cfg.enable_trn_factors = enable_trn_factors;
    cfg.align_trn_rp_to_ahrs = opt.align_trn_rp;
    cfg.odom_sigmas << 1000.0, 1000.0, 1000.0, 0.25, 1000.0, 1000.0;

    // Redirect GTSAM/core cerr spam to avoid slowing down deterministic replay
    std::ofstream devnull("/dev/null");
    std::streambuf* orig_cerr = std::cerr.rdbuf(devnull.rdbuf());
    std::streambuf* orig_cout = std::cout.rdbuf(devnull.rdbuf());

    SE3FuserCore fuser(cfg);
    AccelerationAccumulator accum;

    std::ifstream in(opt.stream_path);
    if (!in.is_open()) {
        std::cerr.rdbuf(orig_cerr);
        std::cerr << "Failed to open stream: " << opt.stream_path << "\n";
        return 1;
    }
    std::ofstream ev_out(opt.out_dir + "/events.jsonl");
    std::ofstream traj_out(opt.out_dir + "/traj_common.csv");
    traj_out << "t_sim_ns,map_x,map_y,map_z,map_yaw,odom_x,odom_y,odom_yaw,last_kf\n";

    const auto wall_t0 = std::chrono::steady_clock::now();
    bool imu_init = false, whl_init = false;
    double last_imu_t = 0.0, last_whl_t = 0.0;
    double last_whl_vx = 0.0, last_imu_wz = 0.0;
    double ahrs_yaw_offset = 0.0;
    gtsam::Rot3 last_ahrs_rot;
    gtsam::Pose3 pure_odom, odom_at_last_kf, odom_at_last_trn_kf;
    double last_kf_sim_t = -1.0;
    int64_t next_sample_ns = -1;
    const int64_t sample_dt_ns = static_cast<int64_t>(std::llround(opt.common_sample_dt_s * 1e9));

    std::vector<int64_t> common_kf_ns;
    if (!opt.common_kf_path.empty()) {
        std::ifstream kfin(opt.common_kf_path);
        std::string kl;
        while (std::getline(kfin, kl)) {
            if (kl.empty()) continue;
            std::string ksrc;
            int64_t kns = 0;
            if (extract_string(kl, "src", ksrc) && ksrc != "trn_gated" && extract_int64(kl, "src_ns", kns)) {
                common_kf_ns.push_back(kns);
            }
        }
        std::sort(common_kf_ns.begin(), common_kf_ns.end());
    }
    const bool use_common_kf = !common_kf_ns.empty();
    size_t common_kf_idx = 0;

    // Load all records first so chronological sorting and ordering audit are exact.
    std::vector<StreamRecord> records;
    std::string line, type;
    uint64_t raw_lines = 0, malformed_count = 0, ooo_count = 0, dup_ns_count = 0;
    int64_t max_ns_seen = -1;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        ++raw_lines;
        if (!extract_string(line, "t", type)) { ++malformed_count; continue; }
        int64_t ns = 0;
        if (!extract_int64(line, "s", ns) && !extract_int64(line, "r", ns)) { ++malformed_count; continue; }
        if (max_ns_seen >= 0) {
            if (ns < max_ns_seen) ++ooo_count;
            else if (ns == max_ns_seen) ++dup_ns_count;
        }
        if (ns > max_ns_seen) max_ns_seen = ns;
        records.push_back({ns, type_rank(type), raw_lines, type, line});
    }
    if (opt.sort_chronological) {
        std::stable_sort(records.begin(), records.end(), [](const StreamRecord& a, const StreamRecord& b) {
            if (a.ns != b.ns) return a.ns < b.ns;
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.file_idx < b.file_idx;
        });
    }

    uint64_t imu_seen = 0, whl_seen = 0, trn_seen = 0;
    uint64_t imu_used = 0, whl_used = 0, trn_used = 0;
    uint64_t imu_rej = 0, whl_rej = 0, trn_rej = 0;
    uint64_t n_local_kf = 0, n_trn_kf = 0, n_trn_gated = 0, n_trn_skipped_cf = 0, n_slip_kf = 0, seq = 0, last_kf_idx = 0;
    int64_t last_trn_kf_ns = -1;
    double cum_path_since_trn_kf = 0.0;

    auto maybe_sample = [&](int64_t sim_ns) {
        if (!imu_init || sample_dt_ns <= 0) return;
        if (next_sample_ns < 0) next_sample_ns = sim_ns;
        while (next_sample_ns <= sim_ns) {
            const gtsam::Pose3 wd = odom_at_last_kf.between(pure_odom);
            const gtsam::Pose3 mb = fuser.get_current_pose(wd);
            traj_out << next_sample_ns << ","
                     << fmt(mb.x()) << "," << fmt(mb.y()) << "," << fmt(mb.z()) << "," << fmt(mb.rotation().yaw()) << ","
                     << fmt(pure_odom.x()) << "," << fmt(pure_odom.y()) << "," << fmt(pure_odom.rotation().yaw()) << ","
                     << last_kf_idx << "\n";
            next_sample_ns += sample_dt_ns;
        }
    };

    auto maybe_local_kf = [&](double now_s, int64_t now_ns) {
        if (!imu_init) return;
        if (use_common_kf) {
            while (common_kf_idx < common_kf_ns.size() && common_kf_ns[common_kf_idx] <= now_ns) {
                const int64_t trig_ns = common_kf_ns[common_kf_idx++];
                if (opt.common_kf_skip_near_ns > 0 && last_trn_kf_ns >= 0 &&
                    std::llabs(trig_ns - last_trn_kf_ns) <= opt.common_kf_skip_near_ns) {
                    continue;
                }
                const gtsam::Pose3 wd = odom_at_last_kf.between(pure_odom);
                const bool whl_fresh = whl_init && std::isfinite(last_whl_vx) && ((now_s - last_whl_t) <= opt.wheel_stale_timeout_s);
                const gtsam::Rot3 ahrs = gtsam::Rot3::Ypr(last_ahrs_rot.yaw() - ahrs_yaw_offset, last_ahrs_rot.pitch(), last_ahrs_rot.roll());
                const gtsam::Pose3 opt_p = fuser.add_local_keyframe(
                    wd, accum.mean_wheel_accel(), accum.mean_imu_accel(), ahrs, last_whl_vx, whl_fresh);
                const auto cd = fuser.get_last_correction_diagnostics();
                const auto lf = localization_frames(opt_p, pure_odom);
                odom_at_last_kf = pure_odom;
                accum.reset();
                last_kf_sim_t = static_cast<double>(trig_ns) * 1e-9;
                last_kf_idx = cd.keyframe_idx;
                ++n_local_kf;
                if (cd.slip_active) ++n_slip_kf;
                ev_out << "{\"seq\":" << ++seq << ",\"src_ns\":" << trig_ns << ",\"kf\":" << cd.keyframe_idx
                       << ",\"src\":\"local_common\",\"trn_fac\":false,\"gated\":false"
                       << ",\"slip\":" << (cd.slip_active ? "true" : "false")
                       << ",\"mean_wa\":" << fmt(cd.mean_wheel_accel, 4)
                       << ",\"mean_ia\":" << fmt(cd.mean_imu_accel, 4)
                       << ",\"whl_sig_x\":" << fmt(cd.wheel_sigma_x, 3)
                       << ",\"imu_dt\":" << fmt(cd.imu_preint_dt_s, 3)
                       << ",\"imu_gap\":" << (cd.imu_gap_guarded ? "true" : "false")
                       << ",\"gap_vsrc\":\"" << cd.gap_vel_source << "\""
                       << ",\"whl_d\":[" << fmt(wd.x(), 4) << "," << fmt(wd.y(), 4) << "," << fmt(wd.rotation().yaw(), 4) << "]"
                       << ",\"opt_xyzy\":[" << fmt(cd.opt_x, 4) << "," << fmt(cd.opt_y, 4) << "," << fmt(cd.opt_z, 4) << "," << fmt(cd.opt_yaw, 4) << "]"
                       << ",\"opt_v\":[" << fmt(cd.opt_vx, 4) << "," << fmt(cd.opt_vy, 4) << "," << fmt(cd.opt_vz, 4) << "]"
                       << ",\"map_odom\":[" << fmt(lf.map_to_odom.x(), 4) << "," << fmt(lf.map_to_odom.y(), 4) << "," << fmt(lf.map_to_odom.rotation().yaw(), 4) << "]"
                       << ",\"finite\":" << (cd.all_finite ? "true" : "false") << "}\n";
            }
            return;
        }
        if (opt.local_kf_period_s <= 0.0) return;
        if (last_kf_sim_t < 0.0) {
            last_kf_sim_t = now_s;
            return;
        }
        while ((now_s - last_kf_sim_t) >= opt.local_kf_period_s) {
            const double trigger_s = last_kf_sim_t + opt.local_kf_period_s;
            const gtsam::Pose3 wd = odom_at_last_kf.between(pure_odom);
            const bool whl_fresh = whl_init && std::isfinite(last_whl_vx) && ((now_s - last_whl_t) <= opt.wheel_stale_timeout_s);
            const gtsam::Rot3 ahrs = gtsam::Rot3::Ypr(last_ahrs_rot.yaw() - ahrs_yaw_offset, last_ahrs_rot.pitch(), last_ahrs_rot.roll());
            const gtsam::Pose3 opt_p = fuser.add_local_keyframe(
                wd, accum.mean_wheel_accel(), accum.mean_imu_accel(), ahrs, last_whl_vx, whl_fresh);
            const auto cd = fuser.get_last_correction_diagnostics();
            const auto lf = localization_frames(opt_p, pure_odom);
            odom_at_last_kf = pure_odom;
            accum.reset();
            last_kf_sim_t = trigger_s;
            last_kf_idx = cd.keyframe_idx;
            ++n_local_kf;
            if (cd.slip_active) ++n_slip_kf;
            ev_out << "{\"seq\":" << ++seq << ",\"src_ns\":" << now_ns << ",\"kf\":" << cd.keyframe_idx
                   << ",\"src\":\"local\",\"trn_fac\":false,\"gated\":false"
                   << ",\"slip\":" << (cd.slip_active ? "true" : "false")
                   << ",\"mean_wa\":" << fmt(cd.mean_wheel_accel, 4)
                   << ",\"mean_ia\":" << fmt(cd.mean_imu_accel, 4)
                   << ",\"whl_sig_x\":" << fmt(cd.wheel_sigma_x, 3)
                   << ",\"imu_dt\":" << fmt(cd.imu_preint_dt_s, 3)
                   << ",\"imu_gap\":" << (cd.imu_gap_guarded ? "true" : "false")
                   << ",\"gap_vsrc\":\"" << cd.gap_vel_source << "\""
                   << ",\"whl_d\":[" << fmt(wd.x(), 4) << "," << fmt(wd.y(), 4) << "," << fmt(wd.rotation().yaw(), 4) << "]"
                   << ",\"opt_xyzy\":[" << fmt(cd.opt_x, 4) << "," << fmt(cd.opt_y, 4) << "," << fmt(cd.opt_z, 4) << "," << fmt(cd.opt_yaw, 4) << "]"
                   << ",\"opt_v\":[" << fmt(cd.opt_vx, 4) << "," << fmt(cd.opt_vy, 4) << "," << fmt(cd.opt_vz, 4) << "]"
                   << ",\"map_odom\":[" << fmt(lf.map_to_odom.x(), 4) << "," << fmt(lf.map_to_odom.y(), 4) << "," << fmt(lf.map_to_odom.rotation().yaw(), 4) << "]"
                   << ",\"map_odom_z\":" << fmt(lf.map_to_odom.z(), 4)
                   << ",\"finite\":" << (cd.all_finite ? "true" : "false") << "}\n";
        }
    };

    std::vector<double> qa, aa, wa, pa, ca;
    for (const auto& rec : records) {
        const std::string& rline = rec.line;
        const std::string& rtype = rec.type;
        const int64_t ns = rec.ns;
        const double ts = static_cast<double>(ns) * 1e-9;

        maybe_sample(ns);
        maybe_local_kf(ts, ns);

        if (rtype == "imu") {
            ++imu_seen;
            if (!extract_array(rline, "q", qa) || qa.size() != 4 ||
                !extract_array(rline, "a", aa) || aa.size() != 3 ||
                !extract_array(rline, "w", wa) || wa.size() != 3) { ++imu_rej; continue; }
            const double qns = qa[0]*qa[0] + qa[1]*qa[1] + qa[2]*qa[2] + qa[3]*qa[3];
            if (!imu_init) {
                if (!std::isfinite(qns) || qns < 0.5) { ++imu_rej; continue; }
                last_imu_t = ts;
                last_kf_sim_t = ts;
                imu_init = true;
                const gtsam::Rot3 fr = gtsam::Rot3::Quaternion(qa[3], qa[0], qa[1], qa[2]);
                ahrs_yaw_offset = fr.yaw();
                last_ahrs_rot = fr;
                fuser.initialize_graph(gtsam::Rot3::Ypr(0.0, fr.pitch(), fr.roll()));
                ++imu_used;
                continue;
            }
            const double dt = ts - last_imu_t;
            last_imu_t = ts;
            if (!std::isfinite(dt) || dt <= 0.0 || dt > 0.5) { ++imu_rej; continue; }
            const Eigen::Vector3d acc(aa[0], aa[1], aa[2]);
            const Eigen::Vector3d omg(wa[0], wa[1], wa[2]);
            if (!acc.allFinite() || !omg.allFinite()) { ++imu_rej; continue; }
            fuser.add_imu_measurement(dt, acc, omg);
            if (std::isfinite(qns) && qns >= 0.5) {
                last_ahrs_rot = gtsam::Rot3::Quaternion(qa[3], qa[0], qa[1], qa[2]);
            }
            double slip_ax = acc.x();
            if (opt.gravity_comp_slip) {
                bool gok = false;
                slip_ax = gravity_removed_accel_x(acc, Eigen::Quaterniond(qa[3], qa[0], qa[1], qa[2]), 9.81, &gok);
                if (!gok) slip_ax = std::numeric_limits<double>::quiet_NaN();
            }
            accum.add_imu_accel(slip_ax);
            last_imu_wz = omg.z();
            ++imu_used;
        } else if (rtype == "whl") {
            ++whl_seen;
            double vx = 0.0, wz = 0.0;
            if (!extract_double(rline, "vx", vx) || !extract_double(rline, "wz", wz)) { ++whl_rej; continue; }
            if (!whl_init) {
                last_whl_t = ts;
                last_whl_vx = vx;
                whl_init = true;
                ++whl_used;
                continue;
            }
            const double dt = ts - last_whl_t;
            last_whl_t = ts;
            if (!std::isfinite(dt) || dt <= 0.0 || dt > 1.0) { ++whl_rej; continue; }
            if (!std::isfinite(vx) || !std::isfinite(wz)) { ++whl_rej; continue; }
            gtsam::Vector6 twist;
            twist << 0.0, 0.0, last_imu_wz * dt, vx * dt, 0.0, 0.0;
            pure_odom = pure_odom.compose(gtsam::Pose3::Expmap(twist));
            cum_path_since_trn_kf += std::abs(vx * dt);
            accum.add_wheel_accel((vx - last_whl_vx) / dt);
            last_whl_vx = vx;
            ++whl_used;
        } else if (rtype == "trn") {
            ++trn_seen;
            if (!send_trn || !enable_trn_factors || !imu_init) { ++trn_rej; continue; }
            if (!extract_array(rline, "p", pa) || pa.size() != 3 ||
                !extract_array(rline, "q", qa) || qa.size() != 4 ||
                !extract_array(rline, "c", ca) || ca.size() != 36) { ++trn_rej; continue; }
            const double qns = qa[0]*qa[0] + qa[1]*qa[1] + qa[2]*qa[2] + qa[3]*qa[3];
            if (!std::isfinite(qns) || qns < 0.5) { ++trn_rej; continue; }
            Eigen::Matrix<double, 6, 6> ros_cov;
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 6; ++c)
                    ros_cov(r, c) = ca[r * 6 + c];
            if (!ros_cov.allFinite()) { ++trn_rej; continue; }
            Eigen::Matrix<double, 6, 6> tcov;
            tcov.block<3,3>(0,0) = ros_cov.block<3,3>(3,3);
            tcov.block<3,3>(3,3) = ros_cov.block<3,3>(0,0);
            tcov.block<3,3>(0,3) = ros_cov.block<3,3>(3,0);
            tcov.block<3,3>(3,0) = ros_cov.block<3,3>(0,3);
            tcov = 0.5 * (tcov + tcov.transpose());
            Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(tcov);
            if (llt.info() != Eigen::Success) { ++trn_rej; continue; }
            tcov *= std::max(0.01, opt.trn_cov_scale);
            tcov(0, 0) = 1e6;
            tcov(1, 1) = 1e6;
            if (!opt.use_trn_yaw) tcov(2, 2) = 1e6;
            if (!opt.use_trn_z) tcov(5, 5) = 1e6;

            const gtsam::Pose3 wd = odom_at_last_kf.between(pure_odom);
            const gtsam::Pose3 tgd = odom_at_last_trn_kf.between(pure_odom);
            const gtsam::Pose3 pred = fuser.get_current_pose(wd);
            const double dx = pa[0] - pred.x(), dy = pa[1] - pred.y();
            const double dist_kf_net = std::hypot(tgd.x(), tgd.y());
            const double dist_kf = opt.accumulate_mahal_dist
                ? (opt.use_cum_dist_mahal ? cum_path_since_trn_kf : dist_kf_net)
                : std::hypot(wd.x(), wd.y());
            const double pred_var = 0.25 + 0.04 * dist_kf;
            Eigen::Matrix2d S = tcov.block<2,2>(3,3);
            S(0, 0) += pred_var;
            S(1, 1) += pred_var;
            const double det = S.determinant();
            const double mahal = (std::isfinite(det) && det > 1e-12)
                ? std::sqrt(std::max(0.0, Eigen::Vector2d(dx, dy).dot(S.inverse() * Eigen::Vector2d(dx, dy))))
                : std::hypot(dx, dy) / std::sqrt(pred_var);
            ++trn_used;
            if (opt.max_mahal > 0.0 && mahal > opt.max_mahal) {
                ++n_trn_gated;
                ev_out << "{\"seq\":" << ++seq << ",\"src_ns\":" << ns
                       << ",\"src\":\"trn_gated\",\"trn_fac\":false,\"gated\":true,\"gate_reason\":\"mahal_innovation\""
                       << ",\"mahal\":" << fmt(mahal, 3) << ",\"dist_kf\":" << fmt(dist_kf, 3)
                       << ",\"dist_kf_net\":" << fmt(dist_kf_net, 3)
                       << ",\"dist_kf_cum\":" << fmt(cum_path_since_trn_kf, 3)
                       << ",\"pred_var\":" << fmt(pred_var, 4)
                       << ",\"corr_xyzy\":[" << fmt(pa[0], 4) << "," << fmt(pa[1], 4) << "," << fmt(pa[2], 4) << ","
                       << fmt(gtsam::Rot3::Quaternion(qa[3], qa[0], qa[1], qa[2]).yaw(), 4) << "]"
                       << ",\"pred_map\":[" << fmt(pred.x(), 4) << "," << fmt(pred.y(), 4) << "]}\n";
                continue;
            }
            const gtsam::Pose3 tp(gtsam::Rot3::Quaternion(qa[3], qa[0], qa[1], qa[2]), gtsam::Point3(pa[0], pa[1], pa[2]));
            const bool whl_fresh = whl_init && std::isfinite(last_whl_vx) && ((ts - last_whl_t) <= opt.wheel_stale_timeout_s);
            const gtsam::Rot3 ahrs = gtsam::Rot3::Ypr(last_ahrs_rot.yaw() - ahrs_yaw_offset, last_ahrs_rot.pitch(), last_ahrs_rot.roll());
            const bool drop_for_cf = (opt.skip_trn_idx >= 0 && static_cast<int>(n_trn_kf + n_trn_skipped_cf) == opt.skip_trn_idx);
            const gtsam::Pose3 opt_p = drop_for_cf
                ? fuser.add_local_keyframe(wd, accum.mean_wheel_accel(), accum.mean_imu_accel(), ahrs, last_whl_vx, whl_fresh)
                : fuser.add_global_correction(tp, tcov, wd, accum.mean_wheel_accel(), accum.mean_imu_accel(), ahrs, last_whl_vx, whl_fresh);
            const auto cd = fuser.get_last_correction_diagnostics();
            const auto lf = localization_frames(opt_p, pure_odom);
            odom_at_last_kf = pure_odom;
            if (!drop_for_cf) {
                odom_at_last_trn_kf = pure_odom;
                cum_path_since_trn_kf = 0.0;
                last_trn_kf_ns = ns;
                ++n_trn_kf;
            } else {
                ++n_trn_skipped_cf;
                ++n_local_kf;
            }
            accum.reset();
            last_kf_sim_t = ts;
            last_kf_idx = cd.keyframe_idx;
            if (cd.slip_active) ++n_slip_kf;
            ev_out << "{\"seq\":" << ++seq << ",\"src_ns\":" << ns << ",\"kf\":" << cd.keyframe_idx
                   << ",\"src\":\"" << (drop_for_cf ? "trn_cf_dropped" : "trn") << "\",\"trn_fac\":" << (cd.has_trn_prior ? "true" : "false")
                   << ",\"use_z\":" << (opt.use_trn_z ? "true" : "false")
                   << ",\"use_yaw\":" << (opt.use_trn_yaw ? "true" : "false")
                   << ",\"gated\":false"
                   << ",\"mahal\":" << fmt(mahal, 3) << ",\"dist_kf\":" << fmt(dist_kf, 3)
                   << ",\"dist_kf_net\":" << fmt(dist_kf_net, 3)
                   << ",\"dist_kf_cum\":" << fmt(cum_path_since_trn_kf, 3)
                   << ",\"slip\":" << (cd.slip_active ? "true" : "false")
                   << ",\"mean_wa\":" << fmt(cd.mean_wheel_accel, 4)
                   << ",\"mean_ia\":" << fmt(cd.mean_imu_accel, 4)
                   << ",\"whl_sig_x\":" << fmt(cd.wheel_sigma_x, 3)
                   << ",\"imu_dt\":" << fmt(cd.imu_preint_dt_s, 3)
                   << ",\"imu_gap\":" << (cd.imu_gap_guarded ? "true" : "false")
                   << ",\"gap_vsrc\":\"" << cd.gap_vel_source << "\""
                   << ",\"whl_d\":[" << fmt(wd.x(), 4) << "," << fmt(wd.y(), 4) << "," << fmt(wd.rotation().yaw(), 4) << "]"
                   << ",\"corr_xyzy\":[" << fmt(pa[0], 4) << "," << fmt(pa[1], 4) << "," << fmt(pa[2], 4) << "," << fmt(tp.rotation().yaw(), 4) << "]"
                   << ",\"opt_xyzy\":[" << fmt(cd.opt_x, 4) << "," << fmt(cd.opt_y, 4) << "," << fmt(cd.opt_z, 4) << "," << fmt(cd.opt_yaw, 4) << "]"
                   << ",\"opt_v\":[" << fmt(cd.opt_vx, 4) << "," << fmt(cd.opt_vy, 4) << "," << fmt(cd.opt_vz, 4) << "]"
                   << ",\"map_odom\":[" << fmt(lf.map_to_odom.x(), 4) << "," << fmt(lf.map_to_odom.y(), 4) << "," << fmt(lf.map_to_odom.rotation().yaw(), 4) << "]"
                   << ",\"map_odom_z\":" << fmt(lf.map_to_odom.z(), 4)
                   << ",\"finite\":" << (cd.all_finite ? "true" : "false") << "}\n";
        }
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
    std::cerr.rdbuf(orig_cerr);
    std::cout.rdbuf(orig_cout);

    const gtsam::Pose3 final_pose = fuser.get_current_pose(odom_at_last_kf.between(pure_odom));
    std::ofstream sum(opt.out_dir + "/replay_summary.json");
    sum << "{\n"
        << "  \"harness\": \"fuser_replay_cli_cpp\",\n"
        << "  \"mode\": \"" << opt.mode << "\",\n"
        << "  \"enable_trn_factors\": " << (enable_trn_factors ? "true" : "false") << ",\n"
        << "  \"send_trn\": " << (send_trn ? "true" : "false") << ",\n"
        << "  \"gravity_compensate_slip\": " << (opt.gravity_comp_slip ? "true" : "false") << ",\n"
        << "  \"accumulate_mahal_dist\": " << (opt.accumulate_mahal_dist ? "true" : "false") << ",\n"
        << "  \"use_cum_dist_mahal\": " << (opt.use_cum_dist_mahal ? "true" : "false") << ",\n"
        << "  \"use_trn_z\": " << (opt.use_trn_z ? "true" : "false") << ",\n"
        << "  \"use_trn_yaw\": " << (opt.use_trn_yaw ? "true" : "false") << ",\n"
        << "  \"skip_trn_idx\": " << opt.skip_trn_idx << ",\n"
        << "  \"sort_chronological\": " << (opt.sort_chronological ? "true" : "false") << ",\n"
        << "  \"common_kf_schedule\": " << (use_common_kf ? "true" : "false") << ",\n"
        << "  \"slip_cov_multiplier\": " << fmt(opt.slip_cov_multiplier, 3) << ",\n"
        << "  \"slip_accel_threshold\": " << fmt(opt.slip_accel_threshold, 3) << ",\n"
        << "  \"local_kf_period_s\": " << fmt(opt.local_kf_period_s, 3) << ",\n"
        << "  \"raw_lines\": " << raw_lines << ",\n"
        << "  \"malformed_count\": " << malformed_count << ",\n"
        << "  \"out_of_order_input_count\": " << ooo_count << ",\n"
        << "  \"duplicate_src_ns_input_count\": " << dup_ns_count << ",\n"
        << "  \"seen_counts\": {\"imu\": " << imu_seen << ", \"whl\": " << whl_seen << ", \"trn\": " << trn_seen << "},\n"
        << "  \"used_counts\": {\"imu\": " << imu_used << ", \"whl\": " << whl_used << ", \"trn\": " << trn_used << "},\n"
        << "  \"rejected_counts\": {\"imu\": " << imu_rej << ", \"whl\": " << whl_rej << ", \"trn\": " << trn_rej << "},\n"
        << "  \"local_keyframes\": " << n_local_kf << ",\n"
        << "  \"trn_factors_inserted\": " << n_trn_kf << ",\n"
        << "  \"mahal_gated\": " << n_trn_gated << ",\n"
        << "  \"slip_keyframes\": " << n_slip_kf << ",\n"
        << "  \"final_pose_xyzy\": [" << fmt(final_pose.x(), 6) << ", " << fmt(final_pose.y(), 6) << ", "
        << fmt(final_pose.z(), 6) << ", " << fmt(final_pose.rotation().yaw(), 6) << "],\n"
        << "  \"wall_ms\": " << fmt(wall_ms, 2) << "\n"
        << "}\n";
    return 0;
}
