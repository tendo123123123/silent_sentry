"""Deterministic regression tests for Task 31 P0-P10.

Covers:
  - Defect G1 (exact concave-polygon segment containment, CW/CCW, boundary consistency)
  - Defect G2 (atomic micro-burst validation & rollback on partial invalidity)
  - Rotated URDF footprint containment & signed distance
  - Multi-waypoint lifecycle reconstruction (duplicates, OOO, late accept/cancel,
    pending termination, overlap, intermediate null settlement, final separation)
  - Error vector decomposition identity
  - Order-independent one-to-one TRN/fuser association
  - Stall detector observability & confusion matrix (P3)
  - Exact SE(2) RPE & patrol coverage grid sensitivity
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "sblp_planner"))
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "ugv_terramechanics"))
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FOOTPRINT_BOUNDS,
    SBLPConfig,
    SBLPCore,
    footprint_in_polygon,
    footprint_signed_distance,
    point_in_polygon,
    segment_in_polygon,
    signed_distance_to_polygon,
    validate_polygon,
)
from task28_audit_and_synth import load_production_terramechanic_config  # noqa: E402
from task31_metrics import (  # noqa: E402
    associate_trn_fuser,
    compute_exact_se2_rpe,
    compute_patrol_coverage,
    compute_stall_confusion,
    decompose_goal_error,
    reconstruct_waypoint_lifecycles,
)
from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore  # noqa: E402


CONCAVE_NOTCH = [
    (0.0, 0.0), (10.0, 0.0), (10.0, 10.0),
    (5.7, 10.0), (5.7, 4.0), (5.3, 4.0), (5.3, 10.0), (0.0, 10.0),
]


def test_g1_concave_notch_segment_rejected():
    cfg = SBLPConfig(geofence_polygon=CONCAVE_NOTCH, terrain_path_resolution_m=1.0)
    core = SBLPCore(cfg, rng=random.Random(1))
    assert not segment_in_polygon(1.0, 5.0, 9.0, 5.0, CONCAVE_NOTCH)
    assert not core._route_ok(1.0, 5.0, 9.0, 5.0)
    # Going strictly below the notch (y=2.0) MUST succeed
    assert segment_in_polygon(1.0, 2.0, 9.0, 2.0, CONCAVE_NOTCH)
    assert core._route_ok(1.0, 2.0, 9.0, 2.0)
    # Reversed CW orientation behaves identically
    cw = list(reversed(CONCAVE_NOTCH))
    assert not segment_in_polygon(1.0, 5.0, 9.0, 5.0, cw)
    assert segment_in_polygon(1.0, 2.0, 9.0, 2.0, cw)


def test_point_in_polygon_consistent_boundary_all_edges():
    rect = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    for pt in [(0.0, 5.0), (10.0, 5.0), (5.0, 0.0), (5.0, 10.0), (0.0, 0.0), (10.0, 10.0)]:
        assert point_in_polygon(pt[0], pt[1], rect, include_boundary=True)
        assert not point_in_polygon(pt[0], pt[1], rect, include_boundary=False)
        assert signed_distance_to_polygon(pt[0], pt[1], rect) == 0.0
    assert signed_distance_to_polygon(5.0, 5.0, rect) == pytest.approx(5.0)
    assert signed_distance_to_polygon(-2.0, 5.0, rect) == pytest.approx(-2.0)


def test_g2_atomic_micro_burst_rejects_partial_invalid_updates():
    cfg = SBLPConfig(l_min=8.0, l_max=40.0, levy_beta=1.8)
    core = SBLPCore(cfg, rng=random.Random(2))
    orig_beta, orig_lmax, orig_poly = core.beta, core.l_max, list(core.polygon)

    # Valid beta + invalid polygon MUST leave beta untouched!
    with pytest.raises(ValueError):
        core.apply_micro_burst({"beta": 2.4, "polygon": [(0, 0), (1, 1)]})
    assert core.beta == orig_beta
    assert core.l_max == orig_lmax
    assert core.polygon == orig_poly

    # Invalid cases: NaN, self-intersecting bowtie, zero-area collinear, l_max < l_min, unknown key, bad JSON, dup vertex
    bad_payloads = [
        '{"beta": NaN}',
        {"beta": float("inf")},
        {"beta": True},
        {"beta": 0.9},
        {"l_max": 5.0},
        {"unknown_key": 123},
        {"polygon": [(0, 0), (10, 10), (10, 0), (0, 10)]},  # self-intersecting bowtie
        {"polygon": [(0, 0), (5, 0), (10, 0)]},  # zero area collinear
        {"polygon": [(0, 0), (0, 0), (5, 0), (5, 5)]},  # duplicate vertex
        {"polygon": "not-a-list"},
        "{bad json",
    ]
    for bp in bad_payloads:
        with pytest.raises((ValueError, json.JSONDecodeError)):
            core.apply_micro_burst(bp)
        assert core.beta == orig_beta
        assert core.l_max == orig_lmax
        assert core.polygon == orig_poly

    # Valid update commits cleanly
    applied = core.apply_micro_burst({"beta": 2.2, "l_max": 50.0, "polygon": list(reversed(CONCAVE_NOTCH))})
    assert applied == {"beta": 2.2, "l_max": 50.0, "polygon_vertices": 8}
    assert core.beta == 2.2 and core.l_max == 50.0 and len(core.polygon) == 8


def test_rotated_footprint_containment_and_signed_distance():
    rect = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    # Center inside at x=0.3, but front bumper extends to +0.985 / rear to -0.385 -> VIOLATES!
    assert point_in_polygon(0.3, 5.0, rect)
    assert not footprint_in_polygon(0.3, 5.0, 0.0, rect, bounds=ALPHA_FOOTPRINT_BOUNDS)
    assert footprint_signed_distance(0.3, 5.0, 0.0, rect) < 0.0
    # Rotated 90 deg at x=0.5: half-width 0.405 -> fits inside [0.095, 0.905]!
    assert footprint_in_polygon(0.5, 5.0, math.pi / 2.0, rect, bounds=ALPHA_FOOTPRINT_BOUNDS)
    assert footprint_signed_distance(0.5, 5.0, math.pi / 2.0, rect) == pytest.approx(0.095, abs=1e-4)


def test_multi_waypoint_lifecycle_edge_cases():
    traj = [
        {"sim_rel_s": i * 0.5, "wp_id": None, "phase": "nav", "gt_x": float(i), "gt_y": 0.0, "gt_yaw": 0.0, "map_x": float(i) + 0.2, "map_y": 0.0, "map_yaw": 0.0}
        for i in range(25)
    ]
    events = [
        # Duplicate & out-of-order events for w001 (intermediate -> settled MUST stay None!)
        {"wp_id": "w001", "seq": 1, "event": "SUCCEEDED", "sim_t_s": 5.0, "x": 10.0, "y": 0.0, "action_uuid": "u1"},
        {"wp_id": "w001", "seq": 1, "event": "SUCCEEDED", "sim_t_s": 5.5, "x": 10.0, "y": 0.0, "action_uuid": "u1"},  # dup result!
        {"wp_id": "w001", "seq": 1, "event": "DISPATCHED", "sim_t_s": 0.0, "x": 10.0, "y": 0.0, "action_uuid": "u1"},
        {"wp_id": "w001", "seq": 1, "event": "DISPATCHED", "sim_t_s": 0.0, "x": 10.0, "y": 0.0, "action_uuid": "u1"},  # exact dup!
        {"wp_id": "w001", "seq": 1, "event": "ACCEPTED", "sim_t_s": 0.2, "x": 10.0, "y": 0.0, "action_uuid": "u1"},
        # Late accept + pending cancel for w002 (final with verified normal stop)
        {"wp_id": "w002", "seq": 2, "event": "DISPATCHED", "sim_t_s": 5.0, "x": 20.0, "y": 0.0, "action_uuid": "u2"},
        {"wp_id": "w002", "seq": 2, "event": "CANCEL_REQUESTED", "sim_t_s": 5.5, "x": 20.0, "y": 0.0, "cancel_reason": "term"},
        {"wp_id": "w002", "seq": 2, "event": "ACCEPTED", "sim_t_s": 6.0, "x": 20.0, "y": 0.0, "action_uuid": "u2"},
        {"wp_id": "w002", "seq": 2, "event": "CANCELED", "sim_t_s": 8.0, "x": 20.0, "y": 0.0, "cancel_reason": "term"},
    ]
    recs = reconstruct_waypoint_lifecycles(
        "S1", 42, events, traj,
        normal_stop={"verified_stop_t_s": 10.0},
    )
    assert len(recs) == 2
    r1, r2 = recs
    assert r1["wp_id"] == "w001" and r1["status"] == "SUCCEEDED"
    assert r1["dup_event_count"] == 1 and r1["dup_result_count"] == 1
    assert r1["settled_gt"] is None and r1["settlement_status"] == "intermediate_no_settlement"
    assert r1["phys_err_result_m"] == pytest.approx(0.0, abs=1e-4)
    assert r2["wp_id"] == "w002" and r2["status"] == "CANCELED"
    assert r2["late_accept"] is True
    assert r2["settlement_status"] == "settled_normal_stop"
    assert r2["settled_gt"] == [20.0, 0.0]


def test_goal_error_vector_identity_and_cancellation():
    d = decompose_goal_error(wp_xy=(10.0, 0.0), est_xy=(8.0, 0.0), gt_xy=(9.5, 0.0), start_xy=(0.0, 0.0))
    assert d["vector_identity_residual_m"] < 1e-8
    assert d["estimated_goal_dist_m"] == pytest.approx(2.0)
    assert d["physical_goal_dist_m"] == pytest.approx(0.5)
    assert d["localization_error_m"] == pytest.approx(1.5)
    assert d["partially_cancelled"] is True
    assert d["along_track_phys_err_m"] == pytest.approx(-0.5)


def test_trn_fuser_one_to_one_association():
    trn = [
        {"outcome": "accepted", "published": True, "corr_pub_ns": 1000},
        {"outcome": "accepted", "published": True, "corr_pub_ns": 1000},  # dup key
        {"outcome": "accepted", "published": True, "corr_pub_ns": 2000},
        {"outcome": "accepted", "published": True, "corr_pub_ns": 3000},  # unmatched trn
        {"outcome": "rejected_motion_gate", "published": False, "corr_pub_ns": None},
    ]
    fus = [
        {"src": "trn", "src_ns": 2000, "recv_ns": 2005_000_000},  # OOO!
        {"src": "trn_gated", "src_ns": 1000, "recv_ns": 1002_000_000, "gated": True},
        {"src": "trn", "src_ns": 4000, "recv_ns": 4001_000_000},  # unmatched fuser
        {"src": "local", "src_ns": 5000, "recv_ns": 5000_000_000},
    ]
    res = associate_trn_fuser(trn, fus)
    assert res["trn_published_unique"] == 3 and res["trn_dup_keys"] == 1
    assert res["fuser_trn_unique"] == 3 and res["fuser_gated"] == 1 and res["fuser_applied"] == 2
    assert res["matched_one_to_one"] == 2
    assert res["unmatched_trn_only"] == 1 and res["unmatched_fuser_only"] == 1
    assert res["fuser_local_kfs"] == 1


def test_stall_detector_constant_speed_false_positive_repro():
    """P3: Reproduce stall_active=True during constant-speed travel (no accel -> v_true_imu stays 0!)."""
    cfg, _ = load_production_terramechanic_config()
    core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
    jn = [cfg.left_wheel_joint, cfg.right_wheel_joint, cfg.left_steering_joint, cfg.right_steering_joint]
    q = np.array([0.0, 0.0, 0.0, 1.0])
    w = np.zeros(3)
    a = np.array([0.0, 0.0, 9.81])  # constant velocity => zero true forward accel
    for i in range(250):
        t = i * 0.01
        core.process_imu(q, w, a, t)
        core.process_joint_state(jn, [(0.5 * t) / core.r_eff, (0.5 * t) / core.r_eff, 0.0, 0.0], t)
    assert core.is_stalled is True  # confirmed FP when initialized at constant speed!
    cm = compute_stall_confusion([(i * 0.1, True, 0.5, 2.8) for i in range(20)])
    assert cm["count_fp"] == 20 and cm["count_tp"] == 0 and cm["precision_count"] == 0.0


def test_patrol_coverage_and_se2_rpe():
    poly = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    pts = [(float(i), 0.0) for i in range(10)] + [(float(i), 0.0) for i in range(9, -1, -1)]
    c2 = compute_patrol_coverage(pts, poly, cell_size_m=2.0)
    c4 = compute_patrol_coverage(pts, poly, cell_size_m=4.0)
    assert c2["unique_cells_visited"] == 5 and c2["revisited_cells"] == 4
    assert c4["unique_cells_visited"] < c2["unique_cells_visited"]

    c_th, s_th = math.cos(0.1), math.sin(0.1)
    traj = [
        {
            "sim_rel_s": i * 0.5,
            "gt_x": float(i), "gt_y": 0.0, "gt_yaw": 0.0,
            "map_x": c_th * float(i) + 1.0, "map_y": s_th * float(i) + 2.0, "map_yaw": 0.1,
        }
        for i in range(30)
    ]
    rpe = compute_exact_se2_rpe(traj, delta_s=2.0)
    # Constant rigid offset => EXACTLY 0.0 RPE!
    assert rpe["trans_rmse_m"] == pytest.approx(0.0, abs=1e-6)
    assert rpe["rot_rmse_deg"] == pytest.approx(0.0, abs=1e-6)


def test_strict_yaml_stripper_rejects_warn_lines():
    raw_bad = "[WARN] [123]: something\n/node:\n  ros__parameters:\n    a: 1\n"
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(raw_bad)
    cleaned = "\n".join(l for l in raw_bad.splitlines() if not l.lstrip().startswith("[WARN]"))
    parsed = yaml.safe_load(cleaned)
    assert parsed["/node"]["ros__parameters"]["a"] == 1
