/**
 * @file dem_replay_cli.cpp
 * @brief Pure C++ deterministic offline replay harness for production DEMBuilderCore.
 *
 * Reads a compact binary scan stream exported from recorded Gazebo clouds + IMU + poses
 * and runs the exact production `DEMBuilderCore` library (zero ROS dependency).
 * Supports single-factor configuration ablations A-G and writes per-snapshot metrics
 * plus full float32 grid dumps for exact C++ vs Python equivalence verification.
 */

#include "ugv_local_dem/dem_builder_core.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ugv_local_dem;

struct Options {
    std::string input_bin;
    std::string out_csv;
    std::string out_grids_bin;
    double hmin = -0.5;
    double hmax = 1.5;
    bool post_gravity_gate = false;
    double roll_dist_m = 50.0;
    size_t max_chunks = 200;
    double spawn_elevation = 7.2;
    double res = 1.0;
    double size_x = 20.0;
    double size_y = 20.0;
    int min_points_per_cell = 2;
    double obs_thresh = 0.5;
    bool track_prov = true;
    int build_every = 1;
    int start_scan = 0;
};

void usage() {
    std::cerr << "Usage: dem_replay_cli --in <scans.bin> --out-csv <metrics.csv> [--out-grids <grids.bin>]\n"
              << "  --hmin <m> --hmax <m> --post-gate 0|1 --roll-dist <m> --max-chunks <n>\n"
              << "  --spawn-elev <m> --min-pts <n> --obs-thresh <m> --track-prov 0|1 --build-every <n> --start-scan <n>\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--in") opt.input_bin = need();
        else if (a == "--out-csv") opt.out_csv = need();
        else if (a == "--out-grids") opt.out_grids_bin = need();
        else if (a == "--hmin") opt.hmin = std::atof(need().c_str());
        else if (a == "--hmax") opt.hmax = std::atof(need().c_str());
        else if (a == "--post-gate") opt.post_gravity_gate = (std::atoi(need().c_str()) != 0);
        else if (a == "--roll-dist") opt.roll_dist_m = std::atof(need().c_str());
        else if (a == "--max-chunks") opt.max_chunks = static_cast<size_t>(std::atoll(need().c_str()));
        else if (a == "--spawn-elev") opt.spawn_elevation = std::atof(need().c_str());
        else if (a == "--min-pts") opt.min_points_per_cell = std::atoi(need().c_str());
        else if (a == "--obs-thresh") opt.obs_thresh = std::atof(need().c_str());
        else if (a == "--track-prov") opt.track_prov = (std::atoi(need().c_str()) != 0);
        else if (a == "--build-every") opt.build_every = std::max(1, std::atoi(need().c_str()));
        else if (a == "--start-scan") opt.start_scan = std::max(0, std::atoi(need().c_str()));
        else { usage(); return 2; }
    }
    if (opt.input_bin.empty() || opt.out_csv.empty()) { usage(); return 2; }

    std::ifstream in(opt.input_bin, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Failed to open input binary: " << opt.input_bin << "\n";
        return 1;
    }

    // Binary format:
    //   uint32 magic = 0x5353444D ("SSDM")
    //   uint32 n_scans
    //   float32 sensor_tx, sensor_ty, sensor_tz
    //   For each scan:
    //     double stamp_s, roll, pitch, px, py, pyaw, travel_m, elev_m
    //     uint32 n_pts
    //     float32[n_pts * 3] (x, y, z in sensor frame)
    uint32_t magic = 0, n_scans = 0;
    float stx = 0, sty = 0, stz = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&n_scans), sizeof(n_scans));
    in.read(reinterpret_cast<char*>(&stx), sizeof(stx));
    in.read(reinterpret_cast<char*>(&sty), sizeof(sty));
    in.read(reinterpret_cast<char*>(&stz), sizeof(stz));
    if (!in || magic != 0x5353444Du) {
        std::cerr << "Invalid SSDM binary header\n";
        return 1;
    }

    DEMBuilderConfig cfg{};
    cfg.grid_resolution = opt.res;
    cfg.grid_size_x = opt.size_x;
    cfg.grid_size_y = opt.size_y;
    cfg.deskew_scan_period = 0.0;
    cfg.deskew_clockwise = false;
    cfg.rolling_submap_distance = opt.roll_dist_m;
    cfg.submap_spatial_bin_size = 5.0;
    cfg.uamc_drift_variance = 0.01;
    cfg.ground_height_min = opt.hmin;
    cfg.ground_height_max = opt.hmax;
    cfg.obstacle_height_threshold = opt.obs_thresh;
    cfg.ransac_distance_threshold = 0.15;
    cfg.ransac_iterations = 50;
    cfg.min_points_per_cell = opt.min_points_per_cell;
    cfg.min_range = 0.5;
    cfg.max_range = 30.0;
    cfg.spawn_elevation = opt.spawn_elevation;
    cfg.max_submap_chunks = opt.max_chunks;
    cfg.track_provenance = opt.track_prov;
    cfg.height_gate_after_gravity = opt.post_gravity_gate;

    DEMBuilderCore core(cfg);
    const Eigen::Vector3f sensor_origin(stx, sty, stz);

    std::ofstream csv(opt.out_csv);
    csv << "scan_idx,stamp_s,ox,oy,valid_cells,new_only,mixed,retained,filled_morph,obs_rej,"
           "weighted_hist_frac,mean_uniq_scans,max_uniq_scans,uniq_exact,uniq_ovf,ovf_cnt,"
           "chunks,chunk_lim,ret_dist_m,max_age_s,acc_ms,build_ms\n";

    std::ofstream grids_out;
    if (!opt.out_grids_bin.empty()) {
        grids_out.open(opt.out_grids_bin, std::ios::binary);
    }

    for (uint32_t i = 0; i < n_scans; ++i) {
        double hdr[8];
        uint32_t n_pts = 0;
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        in.read(reinterpret_cast<char*>(&n_pts), sizeof(n_pts));
        if (!in) break;
        std::vector<float> raw(static_cast<size_t>(n_pts) * 3);
        if (n_pts > 0) {
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
        }
        if (static_cast<int>(i) < opt.start_scan) continue;

        Eigen::MatrixXf pts_base(n_pts, 3);
        for (uint32_t k = 0; k < n_pts; ++k) {
            pts_base(k, 0) = raw[k * 3 + 0] + stx;
            pts_base(k, 1) = raw[k * 3 + 1] + sty;
            pts_base(k, 2) = raw[k * 3 + 2] + stz;
        }
        const double stamp_s = hdr[0], roll = hdr[1], pitch = hdr[2];
        const Eigen::Vector3f pose(static_cast<float>(hdr[3]), static_cast<float>(hdr[4]), static_cast<float>(hdr[5]));
        const double travel_m = hdr[6], elev_m = hdr[7];

        core.update_imu_orientation(roll, pitch);
        const auto t0 = std::chrono::steady_clock::now();
        core.accumulate_ground_cloud(pts_base, sensor_origin, pose, travel_m, elev_m, stamp_s);
        const double acc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        if ((static_cast<int>(i) - opt.start_scan) % opt.build_every == 0) {
            Eigen::MatrixXf grid;
            double ox = 0.0, oy = 0.0;
            const auto t1 = std::chrono::steady_clock::now();
            const bool ok = core.build_dem(pose, grid, ox, oy);
            const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            if (!ok) continue;
            int valid = 0;
            for (int r = 0; r < grid.rows(); ++r)
                for (int c = 0; c < grid.cols(); ++c)
                    if (std::isfinite(grid(r, c))) ++valid;
            const auto ps = core.get_last_provenance_summary();
            double oldest_s = -1.0, newest_s = -1.0, repr_s = -1.0;
            core.get_last_acquisition_window(oldest_s, newest_s, repr_s);
            csv << i << "," << stamp_s << "," << ox << "," << oy << "," << valid << ","
                << ps.new_only_cells << "," << ps.mixed_cells << "," << ps.retained_cells << ","
                << ps.filled_morph_cells << "," << ps.rejected_obstacle_cells << ","
                << ps.weighted_historical_frac << "," << ps.mean_unique_scans_per_cell << ","
                << ps.max_unique_scans_per_cell << "," << (ps.unique_scans_exact ? 1 : 0) << ","
                << (ps.unique_scan_overflow ? 1 : 0) << "," << ps.overflow_unique_scan_count << ","
                << (opt.track_prov ? ps.chunk_count : core.submap_chunk_count()) << ","
                << (ps.chunk_limit_hit ? 1 : 0) << "," << ps.retained_travel_span_m << ","
                << ps.max_cell_age_s << "," << acc_ms << "," << build_ms << "\n";
            if (grids_out.is_open()) {
                int32_t meta_i[3] = {static_cast<int32_t>(i), static_cast<int32_t>(grid.rows()), static_cast<int32_t>(grid.cols())};
                double meta_d[2] = {ox, oy};
                grids_out.write(reinterpret_cast<const char*>(meta_i), sizeof(meta_i));
                grids_out.write(reinterpret_cast<const char*>(meta_d), sizeof(meta_d));
                // Row-major float32 grid
                for (int r = 0; r < grid.rows(); ++r) {
                    for (int c = 0; c < grid.cols(); ++c) {
                        float v = grid(r, c);
                        grids_out.write(reinterpret_cast<const char*>(&v), sizeof(v));
                    }
                }
            }
        }
    }
    return 0;
}
