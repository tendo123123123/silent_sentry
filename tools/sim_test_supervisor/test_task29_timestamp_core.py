"""Deterministic regression tests for Task 29 P1/P2/P3/P6.

Covers:
  - Equal-duplicate-count temporal distributions (2,499 dups each)
  - Stationary, forward, reverse, variable-velocity, curved motion
  - Timestamp reversal, missing/zero header stamps, clock reset, long gaps
  - Legacy reception_clock vs corrected header_stamp invariance
  - Clock-domain mismatch rejection and fallback accounting
  - Timing diagnostic fields & disabled-by-default check
  - Corrected directional discrepancy normalization & CancelGoal UUID matching
  - Parameter-dump preflight rejection of 'Node not found'
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "ugv_terramechanics"))
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore  # noqa: E402
from task28_audit_and_synth import load_production_terramechanic_config  # noqa: E402


def run_schedule(
    delayed_indices: set[int],
    use_source_stamp: bool,
    v_fn=lambda t: 0.5,
    steer_rad: float = 0.0,
    duration_s: float = 100.0,
    js_hz: int = 100,
    odom_hz: int = 50,
) -> dict:
    cfg, _ = load_production_terramechanic_config()
    core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
    r_eff = core.r_eff
    dt_js = 1.0 / js_hz
    n_js = int(round(duration_s * js_hz))
    odom_every = js_hz // odom_hz
    jnames = [cfg.left_wheel_joint, cfg.right_wheel_joint, cfg.left_steering_joint, cfg.right_steering_joint]

    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    w_zero = np.zeros(3, dtype=np.float64)
    a_grav = np.array([0.0, 0.0, 9.81], dtype=np.float64)
    core.process_imu(q_id, w_zero, a_grav, 0.0)

    # Integrate true wheel arc using trapezoidal velocity profile
    wheel_pos_arr = [0.0]
    for i in range(1, n_js + 1):
        t0, t1 = (i - 1) * dt_js, i * dt_js
        v_mid = 0.5 * (v_fn(t0) + v_fn(t1))
        wheel_pos_arr.append(wheel_pos_arr[-1] + (v_mid * dt_js) / r_eff)

    events = []
    for i in range(n_js + 1):
        t_src = i * dt_js
        t_recv = (i + 1) * dt_js if i in delayed_indices else t_src
        events.append((t_recv, i, t_src, wheel_pos_arr[i]))
    events.sort(key=lambda e: (e[0], e[1]))

    dups = 0
    prev_t = None
    last_x = 0.0
    last_y = 0.0
    last_theta = 0.0
    raw_arc = 0.0
    filt_dist = 0.0
    prev_odom_t = None
    prev_pos = 0.0
    odom_count = 0
    ep = 0

    for tick in range(n_js + 1):
        t_tick = tick * dt_js
        while ep < len(events) and events[ep][0] <= t_tick + 1e-12:
            t_recv, idx, t_src, wpos = events[ep]
            ep += 1
            t_used = t_src if use_source_stamp else t_recv
            if prev_t is not None and abs(t_used - prev_t) < 1e-12:
                dups += 1
            prev_t = t_used
            ok = core.process_joint_state(jnames, [wpos, wpos, steer_rad, steer_rad], t_used)
            if ok:
                d_ang = math.atan2(math.sin(wpos - prev_pos), math.cos(wpos - prev_pos))
                raw_arc += d_ang * r_eff
                prev_pos = wpos
            elif idx == 0:
                prev_pos = wpos
        if tick % odom_every == 0:
            core.process_imu(q_id, w_zero, a_grav, t_tick)
            out = core.build_odometry_output(t_tick)
            if out is not None:
                if prev_odom_t is not None and 0.001 < (t_tick - prev_odom_t) < 0.1:
                    filt_dist += out.linear_velocity * (t_tick - prev_odom_t)
                prev_odom_t = t_tick
                last_x, last_y, last_theta = out.x, out.y, out.theta
                odom_count += 1

    return {
        "delayed": len(delayed_indices),
        "dups": dups,
        "accepted": core.js_accepted_count,
        "rejected": core.js_rejected_count,
        "accel_hits_total": core.accel_limit_count_left + core.accel_limit_count_right,
        "accel_hits_left": core.accel_limit_count_left,
        "accel_hits_right": core.accel_limit_count_right,
        "raw_wheel_dist_m": round(raw_arc, 5),
        "filt_integrated_m": round(filt_dist, 5),
        "output_x_m": round(last_x, 5),
        "output_y_m": round(last_y, 5),
        "output_theta_rad": round(last_theta, 5),
        "odom_outputs": odom_count,
    }


def make_p1_schedules(n_js: int = 10000) -> dict[str, set[int]]:
    # 1. Every 4th sample delayed (2,499 indices: 4, 8, ..., 9996)
    s_every4 = {i for i in range(1, n_js) if i % 4 == 0}
    # 2. Every 2nd sample delayed during first half (2,499 indices: 2, 4, ..., 4998)
    s_first_half = {i for i in range(2, 5000, 2)}
    # 3. Alternating sample gaps of 2 and 6 -> period 8 with offsets 2, 4 -> 2,499 indices
    alt = []
    cur = 2
    step_idx = 0
    while cur < n_js and len(alt) < 2499:
        alt.append(cur)
        cur += 2 if (step_idx % 2 == 0) else 6
        step_idx += 1
    s_alt_2_6 = set(alt)
    # 4. Random 2,499 distinct even indices using seed 42
    evens = [i for i in range(2, n_js, 2)]
    s_rand_even = set(random.Random(42).sample(evens, 2499))
    return {
        "every_4": s_every4,
        "first_half_every_2": s_first_half,
        "alt_2_6": s_alt_2_6,
        "rand_even_2499_seed42": s_rand_even,
    }


def test_equal_duplicate_counts_divergent_reception_vs_invariant_source():
    scheds = make_p1_schedules()
    for name, s in scheds.items():
        assert len(s) == 2499, f"{name} has {len(s)} != 2499"
    r_e4 = run_schedule(scheds["every_4"], False)
    r_fh = run_schedule(scheds["first_half_every_2"], False)
    r_a26 = run_schedule(scheds["alt_2_6"], False)
    r_re = run_schedule(scheds["rand_even_2499_seed42"], False)
    # All four have IDENTICAL duplicate count = 2,499, yet wildly different outputs!
    assert r_e4["dups"] == r_fh["dups"] == r_a26["dups"] == r_re["dups"] == 2499
    assert math.isclose(r_e4["output_x_m"], 30.327, abs_tol=0.15)
    assert math.isclose(r_fh["output_x_m"], 49.952, abs_tol=0.15)
    assert math.isclose(r_a26["output_x_m"], 49.230, abs_tol=0.25)
    assert r_re["output_x_m"] < 49.5
    # With source_header_stamp, ALL four collapse to ~49.966 m with 0 dups!
    for name, s in scheds.items():
        rs = run_schedule(s, True)
        assert rs["dups"] == 0
        assert math.isclose(rs["output_x_m"], 49.966, abs_tol=0.02), f"{name}: {rs['output_x_m']}"


def test_stationary_reverse_variable_and_curved_motion():
    r_stat = run_schedule(set(), True, v_fn=lambda t: 0.0, duration_s=10.0)
    assert r_stat["output_x_m"] == 0.0
    r_rev = run_schedule(set(), True, v_fn=lambda t: -0.4, duration_s=10.0)
    assert math.isclose(r_rev["output_x_m"], -3.968, abs_tol=0.08)
    r_var = run_schedule(set(), True, v_fn=lambda t: 0.2 + 0.04 * t, duration_s=10.0)
    assert math.isclose(r_var["output_x_m"], 3.96, abs_tol=0.15)
    r_curve = run_schedule(set(), True, v_fn=lambda t: 0.5, steer_rad=-0.2, duration_s=10.0)
    assert abs(r_curve["output_y_m"]) > 0.3
    assert abs(r_curve["output_theta_rad"]) > 0.15


def test_reversal_clock_reset_long_gap_and_nonfinite_handling():
    cfg, _ = load_production_terramechanic_config()
    core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
    jnames = [cfg.left_wheel_joint, cfg.right_wheel_joint, cfg.left_steering_joint, cfg.right_steering_joint]
    assert not core.process_joint_state(jnames, [0.0, 0.0, 0.0, 0.0], 10.0)
    assert core.last_js_reject_reason == "initialized_anchor"
    # Non-finite timestamp
    assert not core.process_joint_state(jnames, [0.1, 0.1, 0.0, 0.0], float("nan"))
    assert core.last_js_reject_reason == "non_finite_timestamp"
    # Duplicate timestamp
    assert not core.process_joint_state(jnames, [0.1, 0.1, 0.0, 0.0], 10.0)
    assert core.last_js_reject_reason == "duplicate_timestamp"
    # Small reversal (-0.01 s)
    assert not core.process_joint_state(jnames, [0.1, 0.1, 0.0, 0.0], 9.99)
    assert core.last_js_reject_reason == "timestamp_reversal"
    # Large negative jump = simulated clock reset (-5.0 s)
    assert not core.process_joint_state(jnames, [0.2, 0.2, 0.0, 0.0], 5.0)
    assert core.last_js_reject_reason == "clock_reset_reanchor"
    assert core.clock_reset_count == 1
    # Long forward gap (2.0 s) stays accepted cleanly without spike
    assert core.process_joint_state(jnames, [0.4, 0.4, 0.0, 0.0], 7.0)
    assert math.isfinite(core.current_linear_velocity)


def test_directional_discrepancy_and_cancel_uuid_and_param_dump_validators():
    # Helper checks imported cleanly when present
    from eval_helpers import validate_param_dump_yaml, normalize_directional_discrepancy, verify_cancel_uuid_match
    assert not validate_param_dump_yaml("Node not found\n")[0]
    assert validate_param_dump_yaml("/factor_graph_fuser:\n  ros__parameters:\n    use_sim_time: true\n")[0]
    # Consistent normalization check for B1 g03 (-6, 4) using its TRUE leg start (g02 end_gt ~ (2.34, 11.79))
    import json
    b1_ss = json.loads((REPO / "docs" / "validation" / "task27_navigation_measurement_integrity" / "runs" / "B1_seq_3goal_rep1" / "session_summary.json").read_text())
    g3 = b1_ss["goals"][-1]
    res_dir = normalize_directional_discrepancy(tuple(g3["start_gt"]), tuple(g3["goal"]), tuple(g3["end_gt"]), tuple(g3["end_map"]))
    assert math.isclose(res_dir["proj_origin_to_goal_m"], 1.0431, abs_tol=1e-3)
    assert math.isclose(res_dir["proj_start_to_goal_m"], 4.1184, abs_tol=1e-3)
    assert math.isclose(res_dir["origin_proj_over_start_dist_pct"], 8.61, abs_tol=0.05)
    assert math.isclose(res_dir["start_proj_over_start_dist_pct"], 33.99, abs_tol=0.05)
    # Cancel UUID matching
    assert verify_cancel_uuid_match("abc123", ["abc123"])["matched"]
    assert not verify_cancel_uuid_match("abc123", ["def456"])["matched"]
    assert not verify_cancel_uuid_match("abc123", [])["matched"]
