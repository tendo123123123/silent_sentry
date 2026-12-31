#!/usr/bin/env python3
"""Task 32 P2-P6 deterministic regression suite (ROS-free, clean-checkout safe)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "sblp_planner"))

from nav_supervisor import verify_sustained_stop  # noqa: E402
from sblp_planner.sblp_core import (  # noqa: E402
    NoValidWaypoint,
    SBLPConfig,
    SBLPCore,
    footprint_in_polygon,
)
from sblp_planner.sblp_session import SBLPSessionManager, SessionState  # noqa: E402
from task31_metrics import compute_exact_se2_rpe, evaluate_geofence_compliance  # noqa: E402
from task32_geometry import (  # noqa: E402
    corner_only_vehicle_obstacle_clearance,
    exact_polygon_clearance,
    exact_vehicle_obstacle_clearance,
    rectangle_poly,
)


# ── P5: Exact Polygon-Polygon Clearance ──────────────────────────────────────
def test_p5_task32_exact_counterexample():
    """Corner-only misses overlap at (0.68,0) 0.10x0.10 (+0.355 m); exact catches 0.0 overlap."""
    old_d = corner_only_vehicle_obstacle_clearance(0.0, 0.0, 0.0, 0.68, 0.0, 0.10, 0.10)
    assert old_d is not None and old_d > 0.30
    res = exact_vehicle_obstacle_clearance(0.0, 0.0, 0.0, 0.68, 0.0, 0.10, 0.10)
    assert res["valid"] is True
    assert res["intersects"] is True
    assert res["min_distance_m"] == 0.0
    assert res["reason"] in ("b_vertex_in_a", "edge_intersection")


@pytest.mark.parametrize("name,pa,pb,exp_int,exp_d", [
    ("separated", rectangle_poly(0, 0, 2, 2), rectangle_poly(5, 0, 2, 2), False, 3.0),
    ("edge_contact", rectangle_poly(0, 0, 2, 2), rectangle_poly(2, 0, 2, 2), True, 0.0),
    ("corner_contact", rectangle_poly(0, 0, 2, 2), rectangle_poly(2, 2, 2, 2), True, 0.0),
    ("edge_cross_no_corner", rectangle_poly(0, 0, 4, 1), rectangle_poly(0, 0, 1, 4), True, 0.0),
    ("obs_inside_vehicle", rectangle_poly(0, 0, 4, 4), rectangle_poly(0, 0, 0.5, 0.5), True, 0.0),
    ("vehicle_inside_obs", rectangle_poly(0, 0, 0.5, 0.5), rectangle_poly(0, 0, 4, 4), True, 0.0),
    ("rotated_intersect", rectangle_poly(0, 0, 2, 0.4, math.pi / 4), rectangle_poly(0.6, 0.6, 0.4, 0.4, 0.0), True, 0.0),
    ("small_pos_clearance", rectangle_poly(0, 0, 2, 2), rectangle_poly(2.05, 0, 2, 2), False, 0.05),
])
def test_p5_all_geometry_cases(name, pa, pb, exp_int, exp_d):
    r = exact_polygon_clearance(pa, pb)
    assert r["valid"] is True, name
    assert r["intersects"] is exp_int, name
    assert r["min_distance_m"] == pytest.approx(exp_d, abs=1e-5), name


def test_p5_degenerate_geometry_rejected():
    r = exact_polygon_clearance([(0, 0), (1, 1)], rectangle_poly(0, 0, 1, 1))
    assert r["valid"] is False
    assert r["intersects"] is None
    assert r["min_distance_m"] is None


# ── P6: Exact-Time SE(2) RPE Interpolation ───────────────────────────────────
def test_p6_exact_se2_rpe_interpolates_5s():
    """Samples at 0.0, 4.9, 5.2 s moving 1 m/s GT vs 0 m/s map -> exact 5.0 s lag error MUST be 5.0 m (not 5.2!)."""
    traj = [
        {"sim_rel_s": 0.0, "gt_x": 0.0, "gt_y": 0.0, "gt_yaw": 0.0, "map_x": 0.0, "map_y": 0.0, "map_yaw": 0.0},
        {"sim_rel_s": 4.9, "gt_x": 4.9, "gt_y": 0.0, "gt_yaw": 0.0, "map_x": 0.0, "map_y": 0.0, "map_yaw": 0.0},
        {"sim_rel_s": 5.2, "gt_x": 5.2, "gt_y": 0.0, "gt_yaw": 0.0, "map_x": 0.0, "map_y": 0.0, "map_yaw": 0.0},
    ]
    res = compute_exact_se2_rpe(traj, delta_s=5.0, max_interp_gap_s=1.0)
    assert res["interpolated"] is True
    assert res["pairs"] == 1
    assert res["trans_rmse_m"] == pytest.approx(5.0, abs=1e-4)
    assert res["rot_rmse_deg"] == pytest.approx(0.0, abs=1e-4)


# ── P4: D6 Already-Reached Centroid Fallback Elimination ─────────────────────
def test_p4_d6_centroid_already_reached_raises_no_valid_waypoint():
    poly = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    cfg = SBLPConfig(geofence_polygon=poly, l_min=8.0, l_max=20.0, waypoint_tolerance=2.0)
    core = SBLPCore(cfg, rng=random.Random(42))
    with pytest.raises(NoValidWaypoint):
        core.generate_waypoint(0.52, 0.0, 0.0)


def test_p4_footprint_outside_even_when_center_inside():
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert footprint_in_polygon(0.3, 5.0, 0.0, poly) is False
    assert footprint_in_polygon(0.5, 5.0, math.pi / 2.0, poly) is True


def test_p4_geofence_time_specific_and_unevaluated_not_pass():
    traj = [
        {"sim_rel_s": 0.0, "map_x": 0.0, "map_y": 0.0, "map_yaw": 0.0, "gt_x": 0.0, "gt_y": 0.0, "gt_yaw": 0.0, "tf_age_s": 0.1},
        {"sim_rel_s": 1.0, "map_x": 0.0, "map_y": 0.0, "map_yaw": 0.0, "gt_x": 0.0, "gt_y": 0.0, "gt_yaw": 0.0, "tf_age_s": 0.9},
    ]
    gc = evaluate_geofence_compliance(traj, [(-10, -10), (10, -10), (10, 10), (-10, 10)])
    assert gc["stale_tf_samples"] == 1


# ── P3: Stop Verification Chassis Timestamp Classification ───────────────────
def _w_hist(t0=0.0, n=10, dt=0.2):
    return [(round(t0 + i * dt, 4), 0.0) for i in range(n)]


def test_p3_distinguishes_observer_dup_vs_source_dup_vs_contradictory():
    w = _w_hist()
    c_ident = [(0.0, 1.0, 2.0, 0.0), (0.2, 1.0, 2.0, 0.0), (0.2, 1.0, 2.0, 0.0), (0.4, 1.0, 2.0, 0.0)]
    r_obs = verify_sustained_stop(w, c_ident, 0.0, eval_t=1.8, chassis_stamp_source="observer_clock_unstamped")
    assert r_obs["verified_stopped"] is False
    assert r_obs["reason"] == "chassis_observer_clock_duplicate"

    r_src = verify_sustained_stop(w, c_ident, 0.0, eval_t=1.8, chassis_stamp_source="gz_dynamic_pose")
    assert r_src["verified_stopped"] is False
    assert r_src["reason"] == "chassis_duplicate_identical_pose"

    c_contra = [(0.0, 1.0, 2.0, 0.0), (0.2, 1.0, 2.0, 0.0), (0.2, 1.5, 2.0, 0.0), (0.4, 1.5, 2.0, 0.0)]
    r_con = verify_sustained_stop(w, c_contra, 0.0, eval_t=1.8, chassis_stamp_source="gz_dynamic_pose")
    assert r_con["verified_stopped"] is False
    assert r_con["reason"] == "chassis_contradictory_duplicate_timestamp"


def test_p3_missing_and_reversed_chassis_fail_closed():
    w = _w_hist()
    r_miss = verify_sustained_stop(w, [], 0.0, eval_t=1.8)
    assert r_miss["verified_stopped"] is False
    assert r_miss["reason"] == "missing_post_zero_telemetry"

    c_rev = [(0.0, 1.0, 2.0, 0.0), (0.4, 1.0, 2.0, 0.0), (0.2, 1.0, 2.0, 0.0)]
    r_rev = verify_sustained_stop(w, c_rev, 0.0, eval_t=1.8)
    assert r_rev["verified_stopped"] is False
    assert r_rev["reason"] == "chassis_timestamp_reversal"


# ── P2: Fail-Safe Session Latching ───────────────────────────────────────────
def test_p2_terminated_session_rejects_dispatch_and_pending_goal():
    s = SBLPSessionManager(session_id="T32_latch", seed=42)
    g1 = s.begin_goal(10.0, 0.0, 10.0, "levy_flight", 1.0)
    assert g1 is not None
    # Terminate while goal acceptance is STILL pending!
    should_cancel, st = s.request_terminate("watchdog_immobilized", 1.5)
    assert st == SessionState.TERMINATING.value
    assert should_cancel is False  # cannot cancel handle until response arrives
    # Late acceptance arrives -> MUST cancel immediately!
    out = s.on_goal_response(True, 2.0, action_uuid="abc123")
    assert out["cancel_immediately"] is True
    # Repeated terminate is idempotent
    _, st2 = s.request_terminate("repeat", 2.1)
    assert st2 == SessionState.TERMINATING.value
    # Terminal CANCELED transitions cleanly to TERMINATED
    s.on_goal_result("CANCELED", 2.2)
    assert s.state == SessionState.TERMINATED
    assert s.can_dispatch() is False
    assert s.begin_goal(20.0, 0.0, 10.0, "levy_flight", 3.0) is None
