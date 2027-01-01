// Task 65 P1.15: Source-controlled deterministic C++ comparison harness for WheelImuStallGate.
// Compile twice:
//   g++ -std=c++17 -O2 -DUSE_ORIG -I<orig_hdr_dir> task65_stall_gate_harness.cpp -o harness_orig
//   g++ -std=c++17 -O2 -Isrc/2_ugv_fleet_brain/ugv_estimation/include task65_stall_gate_harness.cpp -o harness_corr
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#ifdef USE_ORIG
#include "stall_gate_t63.hpp"
#define IMPL_TAG "t63_orig"
#else
#include "ugv_estimation/stall_gate.hpp"
#define IMPL_TAG "t64_corr"
#endif

using ugv_estimation::WheelImuStallGate;
using ugv_estimation::StallGateResult;

struct Phase {
    int n;
    double vx, wk, wi, dt;
    bool imu_fresh, enabled;
    bool do_reset = false;
};

static void run_case(const char* name, const std::vector<Phase>& phases, int eval_phase_idx, std::ofstream* tr) {
    WheelImuStallGate g;
    double t = 0.0;
    double p_sup_s = 0.0, e_sup_s = 0.0, e_in_m = 0.0, e_int_m = 0.0;
    double trig_s = -1.0, clear_s = -1.0;
    int e_sup_n = 0;
    StallGateResult r;
    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto& ph = phases[pi];
        if (ph.do_reset) {
            g.reset();
            continue;
        }
        for (int i = 0; i < ph.n; ++i) {
            r = g.update(ph.vx, ph.wk, ph.wi, ph.dt, ph.imu_fresh, ph.enabled);
            if (std::isfinite(ph.dt) && ph.dt > 0.0) t += ph.dt;
            if (r.transitioned_active && trig_s < 0.0) trig_s = t;
            if (r.transitioned_cleared && trig_s >= 0.0 && clear_s < 0.0) clear_s = t;
            if (static_cast<int>(pi) < eval_phase_idx) {
                if (r.active) p_sup_s += ph.dt;
            } else {
                if (r.active) { e_sup_s += ph.dt; ++e_sup_n; }
                e_in_m += ph.vx * ph.dt;
                e_int_m += r.effective_vx * ph.dt;
            }
            if (tr && tr->is_open() && (i % 2 == 0 || r.transitioned_active || r.transitioned_cleared)) {
                *tr << IMPL_TAG << "," << name << "," << t << "," << r.accum_s << "," << (r.active ? 1 : 0) << "," << r.effective_vx << "\n";
            }
        }
    }
    std::printf("%s,%s,%.3f,%.3f,%.3f,%.3f,%d,%.5f,%.5f,%.5f,%d,%.4f\n",
        IMPL_TAG, name, trig_s, clear_s, p_sup_s, e_sup_s, e_sup_n,
        e_in_m, e_int_m, e_in_m - e_int_m, r.active ? 1 : 0, r.accum_s);
}

int main(int argc, char** argv) {
    std::ofstream tr;
    if (argc > 1) tr.open(argv[1]);
    std::printf("impl,case,trigger_s,clear_s,prime_sup_s,eval_sup_s,eval_sup_steps,eval_in_m,eval_int_m,eval_withheld_m,final_active,final_accum_s\n");
    run_case("P1.1_80_then_B1_gentle",
        {{80, 0.20, 0.04, 0.001, 0.05, true, true}, {880, 0.469, -0.0208, -0.0048, 0.05, true, true}}, 1, &tr);
    run_case("P1.2_220_sat_then_B1",
        {{220, 0.20, 0.04, 0.001, 0.05, true, true}, {880, 0.469, -0.0208, -0.0048, 0.05, true, true}}, 1, &tr);
    run_case("P1.3_gamma_like_const",
        {{880, 0.387, 0.0853, 0.0040, 0.05, true, true}}, 0, &tr);
    run_case("P1.4_fresh_near_straight",
        {{880, 0.25, 0.002, 0.0, 0.05, true, true}}, 0, nullptr);
    run_case("P1.4_primed_near_straight",
        {{80, 0.20, 0.04, 0.001, 0.05, true, true}, {880, 0.25, 0.002, 0.0, 0.05, true, true}}, 1, &tr);
    // Sweep priming durations from 60 to 240 samples (3.0 s to 12.0 s) for Figure 1!
    for (int pn : {60, 80, 100, 120, 140, 160, 180, 200, 220, 240}) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "SWEEP_prime_%d", pn);
        run_case(buf, {{pn, 0.20, 0.04, 0.001, 0.05, true, true}, {880, 0.469, -0.0208, -0.0048, 0.05, true, true}}, 1, nullptr);
    }
    return 0;
}
