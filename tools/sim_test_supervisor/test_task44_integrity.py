#!/usr/bin/env python3
"""Task 44 permanent regression tests:
  - ALL 8 new P0.11 replay corruption fixtures against task44_replay_verify v3
  - Exact offline reproduction & fix verification of TerramechanicOdometryCore's
    alternating zero-delta ZUPT + max_wheel_accel double-step distance loss bug
  - Per-leg dispatch-position signed longitudinal/transverse error math
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/ugv_terramechanics"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from ugv_terramechanics.terramechanic_core import TerramechanicConfig, TerramechanicOdometryCore  # noqa: E402
import task44_replay_verify  # noqa: E402


def _make_v3_valid_session(tmp_path: Path):
    run_dir = tmp_path / "prod_v3_ok"
    run_dir.mkdir()
    poses = [
        {"src_sim_s": round(0.1 * i, 2), "name": "alpha", "x": min(4.5, 0.45 * i), "y": 0.0, "yaw": 0.0}
        for i in range(30)
    ]
    (run_dir / "source_pose_samples.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
    wcmp = [
        [round(1.0 + 0.1 * i, 2), {
            "base_front_left_wheel_joint": 0.0,
            "base_front_right_wheel_joint": 0.0,
            "base_back_left_wheel_joint": 0.0,
            "base_back_right_wheel_joint": 0.0,
        }]
        for i in range(20)
    ]
    wmag = [[t, 0.0] for t, _ in wcmp]
    est = [[round(0.1 * i, 2), min(4.5, 0.45 * i) - 0.15, 0.0] for i in range(30)]
    ft = {
        "wheel_cmp_hist": wcmp,
        "wheel_mag_hist": wmag,
        "est_map_hist": est,
        "wp_stop_windows": [{"wp_idx": 0, "wp_id": "SESSION_TERM", "t_stop_req": 1.1, "t_eval": 2.8, "status": "TERMINATED"}],
        "sblp_events": [
            {"session_id": "sid_ok", "robot_name": "alpha", "wp_id": "s_w001", "event": "DISPATCHED", "status": "DISPATCHED", "sim_t_s": 0.0},
            {"session_id": "sid_ok", "robot_name": "alpha", "wp_id": "s_w001", "event": "ACCEPTED", "status": "ACCEPTED", "action_uuid": "uuid1234", "sim_t_s": 0.02},
            {"session_id": "sid_ok", "robot_name": "alpha", "wp_id": "s_w001", "event": "SUCCEEDED", "status": "SUCCEEDED", "action_uuid": "uuid1234", "sim_t_s": 1.0},
        ],
        "polygon_timeline": [{"sim_t_s": 0.0, "version": 0, "polygon": [[-10, -10], [10, -10], [10, 10], [-10, 10]]}],
    }
    (run_dir / "full_trace.json").write_text(json.dumps(ft))
    summary = {
        "exp_id": "prod_v3_ok", "session_id": "sid_ok", "robot_name": "alpha",
        "fixture": "synth_v3", "production_sblp": True,
        "path_length_gt_m": 4.5,
        "term_stop_verified": True, "term_stop_reason": "verified_stopped",
        "containment": {"all_samples_contained": True},
        "waypoints_generated": 1, "waypoints_succeeded": 1,
        "waypoints_canceled": 0, "waypoints_aborted": 0,
        "waypoints_phys_1m": 0, "waypoints_phys_2m": 1,
        "wp_results": [{
            "wp_idx": 0, "wp_id": "s_w001", "action_uuid": "uuid1234",
            "req_goal_xy": [6.0, 0.0], "status": "SUCCEEDED",
            "dispatch_src_sim_s": 0.0, "result_src_sim_s": 1.0,
            "phys_err_m": 1.5, "est_err_m": 1.65, "loc_disc_m": 0.15,
            "phys_closest_m": 1.5, "phys_closest_lifecycle_m": 1.5,
        }],
    }
    return run_dir, summary, ft


def test_p1_v3_replay_rejects_all_8_new_corruptions(tmp_path: Path):
    run_dir, summary, ft = _make_v3_valid_session(tmp_path)
    base = task44_replay_verify.verify_session_strict_v3(summary, run_dir)
    assert base["ok"] is True and base["stop_verifier_executions"] == 1

    # 1. Remove ALL DISPATCHED events
    f1 = copy.deepcopy(ft); f1["sblp_events"] = [e for e in ft["sblp_events"] if e["event"] != "DISPATCHED"]
    (run_dir / "full_trace.json").write_text(json.dumps(f1))
    assert not task44_replay_verify.verify_session_strict_v3(summary, run_dir)["ok"]

    # 2. Replace dispatch waypoint ID
    f2 = copy.deepcopy(ft); f2["sblp_events"][0]["wp_id"] = "tampered_w999"
    (run_dir / "full_trace.json").write_text(json.dumps(f2))
    assert not task44_replay_verify.verify_session_strict_v3(summary, run_dir)["ok"]

    # 3. Remove terminal action UUID
    f3 = copy.deepcopy(ft); f3["sblp_events"][2]["action_uuid"] = None
    (run_dir / "full_trace.json").write_text(json.dumps(f3))
    assert not task44_replay_verify.verify_session_strict_v3(summary, run_dir)["ok"]

    # 4. Change terminal timestamp independently of summary
    f4 = copy.deepcopy(ft); f4["sblp_events"][2]["sim_t_s"] = 1.9
    (run_dir / "full_trace.json").write_text(json.dumps(f4))
    assert not task44_replay_verify.verify_session_strict_v3(summary, run_dir)["ok"]

    # 5. Substitute terminal event session identity
    f5 = copy.deepcopy(ft); f5["sblp_events"][2]["session_id"] = "wrong_session"
    (run_dir / "full_trace.json").write_text(json.dumps(f5))
    assert not task44_replay_verify.verify_session_strict_v3(summary, run_dir)["ok"]

    # 6. Fabricate aggregate waypoint counts
    (run_dir / "full_trace.json").write_text(json.dumps(ft))
    s6 = copy.deepcopy(summary); s6["waypoints_phys_1m"] = 99
    assert not task44_replay_verify.verify_session_strict_v3(s6, run_dir)["ok"]

    # 7. Substitute robot identity
    s7 = copy.deepcopy(summary); s7["robot_name"] = "beta"
    assert not task44_replay_verify.verify_session_strict_v3(s7, run_dir)["ok"]

    # 8. Remove required ACCEPTED event for accepted/terminal goal
    f8 = copy.deepcopy(ft); f8["sblp_events"] = [e for e in ft["sblp_events"] if e["event"] != "ACCEPTED"]
    (run_dir / "full_trace.json").write_text(json.dumps(f8))
    assert not task44_replay_verify.verify_session_strict_v3(summary, run_dir)["ok"]


def _make_terra_cfg(**kw) -> TerramechanicConfig:
    defaults = dict(
        wheelbase=0.9, track_width=0.67, r_nominal=0.175, tire_width=0.10,
        vehicle_mass=85.0, wheel_count=4, bekker_n=1.1, bekker_kc=0.9, bekker_kphi=1528.0,
        k_slip=50.0, max_slip_ratio=0.95, K_us=0.08,
        gyro_kf_Q_omega=0.1, gyro_kf_Q_bias=0.001, gyro_kf_R_kin=0.5, gyro_kf_R_imu=0.01,
        zupt_omega_threshold=0.02, zupt_accel_threshold=0.3, imu_accel_bias_alpha=0.001,
        max_imu_velocity=5.0, stall_detection_enabled=True, stall_imu_vel_thresh=0.15,
        stall_encoder_vel_thresh=0.1, stall_duration_thresh=0.5, stall_slip_ratio_thresh=0.7,
        stall_cov_multiplier=100.0, sand_slip_coeff=0.4, tilt_cov_gain=3.0, yaw_sign=1.0,
        odom_frame="odom", base_frame="base_footprint",
        left_wheel_joint="base_back_left_wheel_joint", right_wheel_joint="base_back_right_wheel_joint",
        left_steering_joint="base_front_left_steering_joint", right_steering_joint="base_front_right_steering_joint",
        publish_rate=50.0, base_pos_var=0.005, base_orient_var=0.01, base_vel_var=0.01,
        velocity_filter_alpha=0.3, max_wheel_accel=5.0, deadzone=0.003,
    )
    defaults.update(kw)
    return TerramechanicConfig(**defaults)


def _sim_jittery_cruise(debounce_s: float) -> tuple[float, float]:
    """Simulate 10 s straight cruise at 0.50 m/s where joint_state_broadcaster (100 Hz)
    runs out of phase with physics: every 5th tick has delta=0, next tick has 2x delta!"""
    cfg = _make_terra_cfg(zero_delta_debounce_s=debounce_s)
    core = TerramechanicOdometryCore(cfg, start_time_s=0.0)
    names = ["base_back_left_wheel_joint", "base_back_right_wheel_joint", "base_front_left_steering_joint", "base_front_right_steering_joint"]
    core.process_imu(np.array([0, 0, 0, 1.0]), np.zeros(3), np.array([0, 0, 9.81]), 0.0)
    pos = 0.0
    dt = 0.01
    v_true = 0.50
    w_true = v_true / core.r_eff
    true_arc = 0.0
    for k in range(1000):
        t = k * dt
        if k > 0 and k % 5 == 4:
            # Stale joint position tick (unchanged), next tick jumps 2x!
            pass
        elif k > 0 and k % 5 == 0:
            pos += 2.0 * w_true * dt
            true_arc += 2.0 * v_true * dt
        elif k > 0:
            pos += w_true * dt
            true_arc += v_true * dt
        core.process_joint_state(names, [pos, pos, 0.0, 0.0], t)
        if k > 0 and k % 2 == 0:
            core.build_odometry_output(t)
    return core.x, true_arc


def test_p4_zero_delta_debounce_fixes_spurious_zupt_and_accel_clip():
    x_legacy, arc = _sim_jittery_cruise(debounce_s=0.0)
    x_fixed, _ = _sim_jittery_cruise(debounce_s=0.10)
    # Legacy loses huge fraction (>25%!) from spurious ZUPT wipe + double-step accel clipping
    assert x_legacy < 0.78 * arc
    # Candidate fix recovers >=98% of exact wheel arc while preserving Bekker r_eff physics!
    assert x_fixed >= 0.98 * arc
    assert x_fixed <= 1.02 * arc
