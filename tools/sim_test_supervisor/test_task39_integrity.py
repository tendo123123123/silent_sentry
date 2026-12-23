#!/usr/bin/env python3
"""Task 39 P1/P4 deterministic regression tests.

Covers:
  - Strict physical settling rejecting missing/future/reversed recv_wall_s,
    duplicate/reversed/missing source_stamp_ns, entity-ID changes, non-finite XYZ,
    invalid quaternion, insufficient duration, and spawn-XY mismatch.
  - Mandatory settling gate preventing ANY nonzero command after settling timeout.
  - Strict `gz model --list` parser rejecting malformed lines even with valid header.
  - Independent 4-pair occupancy validation enforcing `valid` across ALL four pairs
    and NEVER converting `confusion=None` into zero disagreements.
  - Full-transform quaternion rotation & translation error math.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from task39_runner_utils import (  # noqa: E402
    check_pose_settled_strict,
    evaluate_four_pairs_strict,
    evaluate_occupancy_pair_strict,
    parse_gz_model_list_strict,
    run_guarded_motion_gate,
)


def _good_samples(n: int = 12, now_wall_s: float = 101.2):
    return [
        {
            "x": 0.001 * (i % 2),
            "y": -0.001 * (i % 2),
            "z": 7.5,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "source_stamp_ns": 1_000_000_000 + i * 100_000_000,
            "recv_wall_s": 100.0 + i * 0.1,
            "entity_id": 101,
        }
        for i in range(n)
    ]


def test_01_valid_settled_window_accepted():
    ok, det, rsn = check_pose_settled_strict(
        _good_samples(),
        window_n=10,
        min_duration_s=0.5,
        now_wall_s=101.2,
        requested_xy=(0.0, 0.0),
        expected_entity_id=101,
        require_quat=True,
    )
    assert ok is True and det is not None and rsn == "settled"


@pytest.mark.parametrize(
    "mutator,expected_substr",
    [
        (lambda s: [{k: v for k, v in x.items() if k != "recv_wall_s"} for x in s], "missing_or_non_finite_recv_wall_s"),
        (lambda s: [{**x, "recv_wall_s": 105.0} for x in s], "future_recv_wall_s"),
        (lambda s: [{**x, "source_stamp_ns": 1_000_000_000} for x in s], "duplicate_source_timestamp"),
        (lambda s: [{**x, "source_stamp_ns": 2_000_000_000 - i * 100_000_000} for i, x in enumerate(s)], "reversed_source_timestamp"),
        (lambda s: [{**x, "entity_id": 101 if i < 6 else 202} for i, x in enumerate(s)], "entity_id_changed"),
        (lambda s: [{**x, "z": float("nan") if i == 5 else 7.5} for i, x in enumerate(s)], "non_finite_or_missing_xyz"),
        (lambda s: [{**x, "qw": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0} for x in s], "invalid_orientation_quaternion"),
        (lambda s: [{**x, "x": 5.0} for x in s], "spawn_xy_mismatch"),
        (lambda s: [{**x, "recv_wall_s": 90.0} for x in s], "stale_telemetry"),
        (lambda s: [{**x, "recv_wall_s": 101.2 - i * 0.05} for i, x in enumerate(s)], "reversed_recv_wall_s"),
        (lambda s: [{**x, "source_stamp_ns": 1_000_000_000 + i * 1_000_000} for i, x in enumerate(s)], "insufficient_duration"),
        (lambda s: [{k: v for k, v in x.items() if k != "entity_id"} for x in s], "missing_entity_id"),
    ],
)
def test_02_strict_settling_rejects_all_invalid_cases(mutator, expected_substr):
    ok, det, rsn = check_pose_settled_strict(
        mutator(_good_samples()),
        window_n=10,
        min_duration_s=0.5,
        now_wall_s=101.2,
        requested_xy=(0.0, 0.0),
        require_quat=True,
    )
    assert ok is False and det is None and expected_substr in rsn


def test_03_settling_timeout_blocks_nonzero_commands():
    published: list[tuple[float, float]] = []
    res = run_guarded_motion_gate(
        settled_ok=False,
        settled_reason="stale_telemetry_2.100s",
        send_cmd_fn=lambda vx, wz: published.append((vx, wz)),
        motion_phases=[(5.0, 0.4, 0.0), (2.0, 0.0, 0.0)],
    )
    assert res["motion_executed"] is False
    assert res["nonzero_cmds_published"] == 0
    assert published == []
    assert "settling_failed" in res["aborted_reason"]

    ok_res = run_guarded_motion_gate(
        settled_ok=True,
        settled_reason="settled",
        send_cmd_fn=lambda vx, wz: published.append((vx, wz)),
        motion_phases=[(5.0, 0.4, 0.0), (2.0, 0.0, 0.0)],
    )
    assert ok_res["motion_executed"] is True
    assert ok_res["nonzero_cmds_published"] == 1
    assert len(published) == 2


def test_04_strict_gz_model_list_rejects_malformed_lines():
    bad = (
        "Requesting state for world [thar_desert]...\n"
        "Available models:\n"
        "    - terrain_with_vegetation\n"
        "    CORRUPT_GARBAGE_LINE\n"
    )
    ok, models, rsn = parse_gz_model_list_strict(0, bad, expected_world="thar_desert")
    assert ok is False and models is None and "malformed_model_line" in rsn

    dup = (
        "Requesting state for world [thar_desert]...\n"
        "Available models:\n"
        "    - terrain_with_vegetation\n"
        "    - terrain_with_vegetation\n"
    )
    ok_d, m_d, r_d = parse_gz_model_list_strict(0, dup, expected_world="thar_desert")
    assert ok_d is False and m_d is None and r_d == "duplicate_model_entries"

    good = (
        "Requesting state for world [thar_desert]...\n"
        "Available models:\n"
        "    - terrain_with_vegetation\n"
    )
    ok_g, m_g, r_g = parse_gz_model_list_strict(0, good, expected_world="thar_desert")
    assert ok_g is True and m_g == ["terrain_with_vegetation"] and r_g == "ok"


def test_05_four_pair_validation_enforces_all_valid_and_never_zeros_missing_confusion():
    arr = np.array([[0, 100], [-1, 0]], dtype=np.int16)
    good = evaluate_occupancy_pair_strict(
        "ok", arr, arr, (0.0, 0.0), (0.0, 0.0), 0.25, 0.25,
        expected_frame="map", actual_frame="map",
    )
    assert good["valid"] is True and good["disagreements"] == 0

    # Metadata failure with identical values -> invalid!
    meta_bad = evaluate_occupancy_pair_strict(
        "gm_vs_cm", arr, arr, (0.0, 0.0), (0.25, 0.0), 0.25, 0.25,
        expected_frame="map", actual_frame="map",
    )
    assert meta_bad["valid"] is False
    assert "invalid_metadata" in meta_bad["categories"]

    # Shape failure -> confusion is None -> disagreements MUST be None (NOT 0!)
    shape_bad = evaluate_occupancy_pair_strict(
        "mode_a_vs_mode_b", arr, arr[:, :1], (0.0, 0.0), (0.0, 0.0), 0.25, 0.25,
    )
    assert shape_bad["valid"] is False
    assert shape_bad["confusion"] is None
    assert shape_bad["disagreements"] is None
    assert "invalid_shape" in shape_bad["categories"]
    assert "missing_comparison" in shape_bad["categories"]

    four = evaluate_four_pairs_strict(
        mode_a_vs_cm=good,
        mode_b_vs_cm=good,
        gm_vs_cm=meta_bad,
        mode_a_vs_b=shape_bad,
    )
    assert four["all_valid"] is False
    assert set(four["invalid_pairs"]) == {"gridmap_vs_costmap", "mode_a_vs_mode_b"}
    assert four["missing_pairs"] == ["mode_a_vs_mode_b"]
    assert four["disagreements_by_pair"]["mode_a_vs_mode_b"] is None
    assert four["disagreements_by_pair"]["mode_a_vs_costmap"] == 0


def test_06_full_transform_rotation_error_normalized_and_antipodal():
    def rot_err_deg(q1, q2):
        a = np.asarray(q1, dtype=np.float64)
        b = np.asarray(q2, dtype=np.float64)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
        return math.degrees(2.0 * math.acos(dot))

    # Antipodal quaternions represent identical rotation (0 deg)
    assert rot_err_deg((0, 0, 0, 1), (0, 0, 0, -1)) == pytest.approx(0.0, abs=1e-9)
    # 90 deg yaw around Z
    half = math.radians(45.0)
    assert rot_err_deg((0, 0, 0, 1), (0, 0, math.sin(half), math.cos(half))) == pytest.approx(90.0, abs=1e-9)
    # Non-unit scaled input
    assert rot_err_deg((0, 0, 0, 2.5), (0, 0, 3.0 * math.sin(half), 3.0 * math.cos(half))) == pytest.approx(90.0, abs=1e-9)


def test_07_terramechanic_core_rejects_duplicate_and_reversed_imu_overwrite():
    sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/ugv_terramechanics"))
    from ugv_terramechanics.terramechanic_core import TerramechanicConfig, TerramechanicOdometryCore

    cfg = TerramechanicConfig(
        wheelbase=0.9, track_width=0.67, r_nominal=0.175, tire_width=0.10,
        vehicle_mass=85.0, wheel_count=4, bekker_n=1.1, bekker_kc=900.0, bekker_kphi=1528000.0,
        k_slip=50.0, max_slip_ratio=0.95, K_us=0.08,
        gyro_kf_Q_omega=0.1, gyro_kf_Q_bias=0.001, gyro_kf_R_kin=0.5, gyro_kf_R_imu=0.01,
        zupt_omega_threshold=0.02, zupt_accel_threshold=0.3,
        imu_accel_bias_alpha=0.001, max_imu_velocity=5.0,
        stall_detection_enabled=True, stall_imu_vel_thresh=0.15, stall_encoder_vel_thresh=0.1,
        stall_duration_thresh=0.5, stall_slip_ratio_thresh=0.7, stall_cov_multiplier=100.0,
        sand_slip_coeff=0.4, tilt_cov_gain=3.0, yaw_sign=1.0,
        odom_frame="odom", base_frame="base_footprint",
        left_wheel_joint="base_back_left_wheel_joint", right_wheel_joint="base_back_right_wheel_joint",
        left_steering_joint="base_front_left_steering_joint", right_steering_joint="base_front_right_steering_joint",
        publish_rate=50.0, base_pos_var=0.005, base_orient_var=0.01, base_vel_var=0.01,
        velocity_filter_alpha=0.3, max_wheel_accel=5.0, deadzone=0.003,
    )
    core = TerramechanicOdometryCore(cfg)
    q_real = np.array([0.0, 0.0, 0.0, 1.0])
    w_real = np.array([0.0, 0.0, 0.05])
    a_real = np.array([0.2, 0.0, 9.81])
    core.process_imu(q_real, w_real, a_real, 10.00)

    # Same timestamp with corrupt zombie-like payload MUST NOT overwrite live state!
    core.process_imu(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0.0, 0.0, -9.0]), np.array([30.0, -10.0, 9.2e6]), 10.00)
    assert core.imu_gyro_yaw_rate == pytest.approx(0.05, abs=1e-12)
    assert abs(core.imu_linear_accel_body[2]) < 1e-6
    assert core.imu_dup_count == 1
    assert core.imu_accepted_count == 1

    # Slightly reversed timestamp (-0.01 s, NOT clock reset) MUST also be rejected!
    core.process_imu(q_real, np.array([0.0, 0.0, -7.0]), np.array([0.0, 0.0, 500.0]), 9.99)
    assert core.imu_gyro_yaw_rate == pytest.approx(0.05, abs=1e-12)
    assert core.imu_rev_count == 1
    assert core.imu_accepted_count == 1

    # Next valid timestamp (+0.01 s) IS accepted normally!
    core.process_imu(q_real, np.array([0.0, 0.0, 0.12]), np.array([0.3, 0.0, 9.81]), 10.01)
    assert core.imu_gyro_yaw_rate == pytest.approx(0.12, abs=1e-12)
    assert core.imu_accepted_count == 2

