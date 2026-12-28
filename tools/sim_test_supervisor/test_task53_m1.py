#!/usr/bin/env python3
"""Task 53 M1 Regression Tests: Mission-Window Clipping, Exact Interval Intersection,
Activity Invariants, Bracketed Endpoints, Extrinsics, Angle Wrapping, TF Provenance,
and Replay v12 Corruption Matrix (all 15 P0.5 cases + positive control + OOR).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task53_measurement import (  # noqa: E402
    BASE_TO_LASER_XYZ,
    bracketed_pose_at_ns,
    classify_tf_provenance,
    compute_exact_fleet_patrol_availability,
    compute_exact_operational_durations,
    reproject_scans_to_gt_extrinsic,
    summarize_mission_window,
    transform_sensor_pose_from_model,
    unwrap_interp_angle,
)
from task53_p0_audit import run_p05_corruption_suite  # noqa: E402


def test_mission_window_summary_separates_startup_and_teardown():
    win = {
        "recording_start_ns": 100 * 10**9,
        "mission_start_ns": 140 * 10**9,
        "mission_budget_end_ns": 740 * 10**9,
        "mission_end_ns": 740 * 10**9,
        "stop_request_ns": 740 * 10**9,
        "verified_stop_ns": 744 * 10**9,
        "recording_end_ns": 755 * 10**9,
    }
    s = summarize_mission_window(win)
    assert s["planned_mission_s"] == 600.0
    assert s["observed_mission_s"] == 600.0
    assert s["startup_s"] == 40.0
    assert s["teardown_s"] == 15.0
    assert s["stop_verify_latency_s"] == 4.0
    assert s["premature_termination"] is False


def test_exact_fleet_availability_invariants_and_no_impossible_overlap():
    # Alpha stops at 100.25s, Beta at 200.75s, Gamma enters SAFE_HOLD at 150.125s
    tls = {
        "alpha": [(0.0, "ACTIVE"), (100.25, "TERMINATED")],
        "beta": [(0.0, "ACTIVE"), (200.75, "TERMINATED")],
        "gamma": [(0.0, "ACTIVE"), (150.125, "SAFE_HOLD")],
    }
    fa = compute_exact_fleet_patrol_availability(tls, 0.0, 300.0)
    assert fa["invariants_ok"] is True
    assert math.isclose(fa["durations_s"][3], 100.25, abs_tol=1e-6)
    assert math.isclose(fa["durations_s"][2], 49.875, abs_tol=1e-6)
    assert math.isclose(fa["durations_s"][1], 50.625, abs_tol=1e-6)
    assert math.isclose(fa["durations_s"][0], 99.25, abs_tol=1e-6)
    assert fa["durations_s"][3] <= min(fa["per_robot_patrol_s"].values()) + 1e-9
    assert math.isclose(fa["total_active_robot_s"], fa["weighted_sum_robot_s"], abs_tol=1e-6)


def test_no_patrol_credit_after_watchdog_or_termination():
    od = compute_exact_operational_durations([(0.0, "ACTIVE"), (80.0, "ACTIVE")], 0.0, 100.0, watchdog_stop_s=50.0)
    assert math.isclose(od["patrol_duration_s"], 50.0, abs_tol=1e-6)
    assert math.isclose(od["balance_err_s"], 0.0, abs_tol=1e-6)


def test_angle_wrap_and_bracketed_pose_rejects_duplicates():
    assert abs(unwrap_interp_angle(math.pi - 0.1, -math.pi + 0.1, 0.5)) > 3.1
    dup = [
        {"stamp_ns": 1000, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"stamp_ns": 1000, "x": 1.0, "y": 0.0, "yaw": 0.0},
    ]
    assert bracketed_pose_at_ns(dup, 1000)["valid"] is False


def test_tf_provenance_never_calls_50ms_exact():
    assert classify_tf_provenance(1_000_000_000, 1_000_000_000, True) == "exact_ns"
    assert classify_tf_provenance(1_000_000_000, 1_000_500_000, True) == "near_exact_le_1ms"
    assert classify_tf_provenance(1_000_000_000, 1_040_000_000, True) == "interpolated_le_50ms"
    assert classify_tf_provenance(1_000_000_000, 1_000_000_000, True, "fallback") == "fallback"


def test_extrinsic_laser_transform_and_reprojection():
    # At yaw = pi/2, +0.60 m X offset in base_footprint maps to +0.60 m Y in world!
    lx, ly, lyaw = transform_sensor_pose_from_model(10.0, 20.0, math.pi / 2.0)
    assert math.isclose(lx, 10.0, abs_tol=1e-6)
    assert math.isclose(ly, 20.0 + BASE_TO_LASER_XYZ[0], abs_tol=1e-6)
    assert math.isclose(lyaw, math.pi / 2.0, abs_tol=1e-6)

    gt_poses = [
        {"stamp_ns": 1_000_000_000, "x": 0.0, "y": 0.0, "yaw": math.pi - 0.1},
        {"stamp_ns": 1_200_000_000, "x": 0.0, "y": 0.0, "yaw": -math.pi + 0.1},
    ]
    # Point at laser_link origin in est frame should land at GT laser_link origin (not base origin!)
    est_scans = [{
        "src_sim_s": 1.1,
        "sensor_xy_yaw": [5.0, 5.0, 0.0],
        "tf_mode": "exact",
        "returns_world_xy": np.array([[5.0, 5.0]], dtype=np.float32),
        "valid": True,
    }]
    reproj = reproject_scans_to_gt_extrinsic(est_scans, gt_poses)
    assert reproj[0]["valid"] is True
    rx, ry = reproj[0]["returns_world_xy"][0]
    assert math.isclose(float(rx), -0.60, abs_tol=1e-3)
    assert math.isclose(float(ry), 0.0, abs_tol=1e-3)


def test_replay_v12_rejects_all_15_p05_corruptions_and_accepts_positive_control():
    res = run_p05_corruption_suite()
    assert res["v12_positive_control_ok"] is True
    assert res["v12_accepted_corruptions"] == [], f"v12 missed corruptions: {res['v12_accepted_corruptions']}"
    # Also confirm v11 genuinely accepted multiple corruptions (P0.5 proof!)
    assert len(res["v11_accepted_corruptions"]) >= 5
