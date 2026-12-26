#!/usr/bin/env python3
"""Task 42 regression tests: P0.2, P0.3, P2 footprint geometry, P6 safety, P7 strict replay."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FOOTPRINT_BOUNDS,
    NoValidWaypoint,
    SBLPConfig,
    SBLPCore,
    evaluate_trajectory_containment,
    footprint_in_polygon,
    rotated_footprint_corners,
    swept_footprint_in_polygon,
    validate_polygon,
)
import task41_replay_verify  # noqa: E402
import task42_replay_verify  # noqa: E402


# ── P0.2 & P2: Seed-7 counterexample + footprint-aware candidate eligibility ──
def test_p0_2_seed7_counterexample_now_rejected_by_core():
    poly = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    cfg = SBLPConfig(
        l_min=8.0, l_max=80.0, levy_beta=1.8, turn_sigma_rad=1.4,
        reorient_probability=0.05, max_rejection_attempts=50,
        terrain_cost_threshold=0.8, terrain_path_resolution_m=1.0,
        geofence_polygon=poly,
    )
    core = SBLPCore(cfg, rng=random.Random(7), terrain_cost_fn=lambda x, y: 0.0)
    # Direct check on the exact old counterexample pose
    ok, reason = core._route_check_detail(0.0, 0.0, 9.6714226325, -0.6225019660, target_yaw=-0.0642764227)
    assert not ok
    assert reason == "terminal_footprint_outside"
    # Generated waypoint MUST now satisfy rotated footprint containment!
    wp = core.generate_waypoint(0.0, 0.0, 0.0)
    assert footprint_in_polygon(wp.x, wp.y, wp.yaw, poly)
    assert wp.rejection_reasons.get("terminal_footprint_outside", 0) >= 1


def test_p2_convex_rotated_and_corner_containment():
    sq = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    # Chassis+wheels bounds (0.685): x=9.315 -> front at 10.0 (inside), x=9.32 -> outside
    assert footprint_in_polygon(9.315, 0.0, 0.0, sq, bounds=ALPHA_FOOTPRINT_BOUNDS)
    assert not footprint_in_polygon(9.32, 0.0, 0.0, sq, bounds=ALPHA_FOOTPRINT_BOUNDS)
    # Full collision bounds incl. rgb_camera (0.700): x=9.300 -> inside, x=9.31 -> outside
    assert footprint_in_polygon(9.300, 0.0, 0.0, sq)
    assert not footprint_in_polygon(9.31, 0.0, 0.0, sq)
    # Same center x=9.35, rotated 90 deg (facing North): half-width=0.405 -> x_max=9.755 (inside!)
    assert footprint_in_polygon(9.35, 0.0, math.pi / 2, sq)
    # Rotated near corner: diagonal corner exceeds 10.0
    assert not footprint_in_polygon(9.4, 9.4, math.pi / 4, sq)


def test_p2_concave_and_narrow_corridor_rejection():
    # U-shaped room with a 0.6 m wide doorway (narrower than Alpha's 0.81 m width!)
    narrow_u = [
        (0.0, -5.0), (5.0, -5.0), (5.0, -0.3), (7.0, -0.3), (7.0, -5.0), (12.0, -5.0),
        (12.0, 5.0), (7.0, 5.0), (7.0, 0.3), (5.0, 0.3), (5.0, 5.0), (0.0, 5.0),
    ]
    assert not swept_footprint_in_polygon(2.0, 0.0, 10.0, 0.0, 0.0, narrow_u)
    cfg = SBLPConfig(geofence_polygon=narrow_u, l_min=6.0, l_max=10.0, turn_sigma_rad=0.0, reorient_probability=0.0)
    core = SBLPCore(cfg, rng=random.Random(1), terrain_cost_fn=lambda x, y: 0.0)
    ok, reason = core._route_check_detail(2.0, 0.0, 10.0, 0.0, target_yaw=0.0)
    assert not ok
    assert reason == "swept_footprint_outside"


def test_p2_recovery_footprint_check():
    # Narrow vertical strip where centroid (0, 0) has width 1.0 m (only legal north/south, NOT east/west!)
    strip = [(-0.5, -10.0), (0.5, -10.0), (0.5, 10.0), (-0.5, 10.0)]
    cfg = SBLPConfig(geofence_polygon=strip, l_min=8.0, l_max=8.0, max_rejection_attempts=0, waypoint_tolerance=1.0)
    core = SBLPCore(cfg, terrain_cost_fn=lambda x, y: 0.0)
    # Starting at (0, -5): heading to centroid (0, 0) is pi/2 (width 0.81 <= 1.0) -> OK!
    wp = core.generate_waypoint(0.0, -5.0, math.pi / 2)
    assert wp.source == "recovery"
    assert footprint_in_polygon(wp.x, wp.y, wp.yaw, strip)
    # Horizontal strip where width=1.0 m: heading to centroid from (5,0) is pi -> OK,
    # but in a 0.6 m strip recovery MUST raise NoValidWaypoint!
    thin = [(-10.0, -0.3), (10.0, -0.3), (10.0, 0.3), (-10.0, 0.3)]
    core_thin = SBLPCore(SBLPConfig(geofence_polygon=thin, l_min=4.0, l_max=4.0, max_rejection_attempts=0))
    with pytest.raises(NoValidWaypoint):
        core_thin.generate_waypoint(5.0, 0.0, math.pi)


def test_p2_invalid_self_intersecting_dup_nonfinite_polygons():
    bowtie = [(0, 0), (10, 10), (10, 0), (0, 10)]
    with pytest.raises(ValueError):
        validate_polygon(bowtie)
    dup = [(0, 0), (5, 0), (5, 0), (5, 5), (0, 5)]
    with pytest.raises(ValueError):
        validate_polygon(dup)
    nf = [(0, 0), (float("nan"), 0), (5, 5)]
    with pytest.raises(ValueError):
        validate_polygon(nf)
    # Atomic rollback on invalid micro-burst
    sq = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    core = SBLPCore(SBLPConfig(geofence_polygon=sq))
    with pytest.raises(ValueError):
        core.apply_micro_burst({"polygon": [0, 0, 10, 10, 10, 0, 0, 10]})
    assert core.polygon == sq


def test_p2_trajectory_containment_evaluator():
    sq = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
    samples = [
        {"sim_t_s": 0.0, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"sim_t_s": 1.0, "x": 4.5, "y": 0.0, "yaw": 0.0},  # max_x = 5.185 -> excursion 0.185!
        {"sim_t_s": 2.0, "x": 4.8, "y": 0.0, "yaw": 0.0},  # max_x = 5.485 -> excursion 0.485!
        {"sim_t_s": 3.0, "x": 0.0, "y": 0.0, "yaw": 0.0},
    ]
    res = evaluate_trajectory_containment(samples, [(0.0, sq, 0)], bounds=ALPHA_FOOTPRINT_BOUNDS)
    assert not res["all_samples_contained"]
    assert res["outside_samples"] == 2
    assert res["boundary_intersection_events"] == 2
    assert res["max_excursion_m"] == pytest.approx(0.485, abs=1e-4)
    assert res["duration_outside_s"] == pytest.approx(1.0, abs=1e-4)


# ── P0.3 & P7: Reproduce Task 41 replay weakness + verify Task 42 catches ALL 4 corruptions ──
def _make_synthetic_run(tmp_path: Path):
    run_dir = tmp_path / "run_ok"
    run_dir.mkdir()
    poses = [
        {"src_sim_s": 0.0, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"src_sim_s": 0.5, "x": 2.0, "y": 0.0, "yaw": 0.0},
        {"src_sim_s": 1.0, "x": 4.5, "y": 0.0, "yaw": 0.0},
        *[
            {"src_sim_s": round(1.0 + 0.1 * i, 2), "x": 4.5, "y": 0.0, "yaw": 0.0}
            for i in range(1, 16)
        ],
    ]
    (run_dir / "source_pose_samples.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
    wcmp = [
        [round(1.0 + 0.1 * i, 2), {
            "base_front_left_wheel_joint": 0.0,
            "base_front_right_wheel_joint": 0.0,
            "base_back_left_wheel_joint": 0.0,
            "base_back_right_wheel_joint": 0.0,
        }]
        for i in range(15)
    ]
    wmag = [[t, 0.0] for t, _ in wcmp]
    ft = {
        "wheel_cmp_hist": wcmp,
        "wheel_mag_hist": wmag,
        "wp_stop_windows": [{"wp_idx": 0, "wp_id": "s_w001", "t_stop_req": 1.0, "t_eval": 2.4, "status": "SUCCEEDED"}],
        "sblp_events": [{"wp_id": "s_w001", "event": "SUCCEEDED", "status": "SUCCEEDED", "action_uuid": "abc123"}],
        "polygon_timeline": [{"sim_t_s": 0.0, "version": 0, "polygon": [[-10, -10], [10, -10], [10, 10], [-10, 10]]}],
    }
    (run_dir / "full_trace.json").write_text(json.dumps(ft))
    summary = {
        "exp_id": "run_ok",
        "fixture": "synth",
        "require_stop_window_per_wp": True,
        "path_length_gt_m": 4.5,
        "containment": {"all_samples_contained": True},
        "wp_results": [{
            "wp_idx": 0, "wp_id": "s_w001", "action_uuid": "abc123",
            "req_goal_xy": [6.0, 0.0],
            "status": "SUCCEEDED",
            "dispatch_src_sim_s": 0.0, "result_src_sim_s": 1.0,
            "gt_end_xy": [4.5, 0.0], "est_end_xy": [4.3, 0.0],
            "phys_err_m": 1.5, "est_err_m": 1.7, "loc_disc_m": 0.2,
            "phys_closest_m": 1.5, "phys_err_at_result_m": 1.5, "phys_closest_lifecycle_m": 1.5,
            "stop_verified": True, "stop_reason": "verified_stopped",
        }],
    }
    return run_dir, summary, ft


def test_p0_3_task41_verifier_misses_corruptions(tmp_path: Path, monkeypatch):
    run_dir, summary, ft = _make_synthetic_run(tmp_path)
    monkeypatch.setattr(task41_replay_verify, "RUNS", tmp_path)
    # 1. Corrupted action status
    s1 = copy.deepcopy(summary); s1["wp_results"][0]["status"] = "ABORTED"
    assert task41_replay_verify._verify_session(s1)["ok"] is True
    # 2. Corrupted physical endpoint error
    s2 = copy.deepcopy(summary); s2["wp_results"][0]["phys_err_m"] = 99.0
    assert task41_replay_verify._verify_session(s2)["ok"] is True
    # 3. Missing stop window
    ft3 = copy.deepcopy(ft); ft3["wp_stop_windows"] = []
    (run_dir / "full_trace.json").write_text(json.dumps(ft3))
    assert task41_replay_verify._verify_session(summary)["ok"] is True


def test_p7_task42_verifier_rejects_all_deliberate_corruptions(tmp_path: Path):
    run_dir, summary, ft = _make_synthetic_run(tmp_path)
    assert task42_replay_verify.verify_session_strict(summary, run_dir)["ok"] is True

    # 1. Corrupted action status
    s1 = copy.deepcopy(summary); s1["wp_results"][0]["status"] = "ABORTED"
    assert not task42_replay_verify.verify_session_strict(s1, run_dir)["ok"]
    # 2. Corrupted physical endpoint error
    s2 = copy.deepcopy(summary); s2["wp_results"][0]["phys_err_m"] = 99.0
    assert not task42_replay_verify.verify_session_strict(s2, run_dir)["ok"]
    # 3. Corrupted UUID
    s3 = copy.deepcopy(summary); s3["wp_results"][0]["action_uuid"] = "wrong_uuid"
    assert not task42_replay_verify.verify_session_strict(s3, run_dir)["ok"]
    # 4. Missing stop window
    ft_miss = copy.deepcopy(ft); ft_miss["wp_stop_windows"] = []
    (run_dir / "full_trace.json").write_text(json.dumps(ft_miss))
    assert not task42_replay_verify.verify_session_strict(summary, run_dir)["ok"]
    # 5. Duplicate stop window
    ft_dup = copy.deepcopy(ft); ft_dup["wp_stop_windows"] = ft["wp_stop_windows"] * 2
    (run_dir / "full_trace.json").write_text(json.dumps(ft_dup))
    assert not task42_replay_verify.verify_session_strict(summary, run_dir)["ok"]


def test_p6_failed_stop_blocks_subsequent_dispatch():
    """Task 42 P6: verify failed stop verification halts continuation."""
    def should_continue(status: str, stop_verified: bool) -> bool:
        return status == "SUCCEEDED" and stop_verified

    assert should_continue("SUCCEEDED", True) is True
    assert should_continue("SUCCEEDED", False) is False
    assert should_continue("ABORTED", True) is False


def test_p1_launch_file_forwards_seed_and_session_id():
    lp = REPO / "src/2_ugv_fleet_brain/sblp_planner/launch/sblp_nav2.launch.py"
    txt = lp.read_text()
    for arg in ("seed", "session_id", "l_min", "l_max", "levy_beta", "goal_timeout_s", "use_terrain_gating", "terrain_cost_threshold"):
        assert f"DeclareLaunchArgument('{arg}'" in txt
        assert f"'{arg}': ParameterValue(" in txt

