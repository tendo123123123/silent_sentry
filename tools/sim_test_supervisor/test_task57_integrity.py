#!/usr/bin/env python3
"""Task 57 P1: Deliberate corruption tests for Measurement v2 & Replay v16."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task57_measurement import (  # noqa: E402
    bracketed_pose_at_ns,
    check_numerical_consistency_v2,
    compute_fleet_movement_conservation,
    extract_canonical_coverage_for_robot,
    extract_motion_and_unknown_intervals,
)
from task57_replay_v16 import verify_ta_audit_record  # noqa: E402


def _good_audit():
    return {
        "draws_used": 2,
        "proposals": [
            {"i": 0, "xy": [1.0, 2.0], "risk": 0.2, "eligible": True, "cls": "LOW_RISK"},
            {"i": 1, "xy": [3.0, 4.0], "risk": 0.5, "eligible": True, "cls": "MODERATE_RISK"},
        ],
        "probs": [0.7, 0.3],
        "selected_draw_i": 1,
        "selected_prob": 0.3,
        "u_sel": 0.85,
    }


def test_v16_clean_record_passes():
    assert verify_ta_audit_record("w1", _good_audit(), [3.0, 4.0]) == []


def test_v16_rejects_missing_draws_used():
    a = _good_audit(); del a["draws_used"]
    assert any("draws_used" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_missing_selected_prob():
    a = _good_audit(); del a["selected_prob"]
    assert any("selected_prob" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_selected_prob_mismatch():
    a = _good_audit(); a["selected_prob"] = 0.7
    assert any("selected_prob_mismatch" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_missing_xy():
    a = _good_audit(); del a["proposals"][0]["xy"]
    assert any("candidate_xy" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_bad_prob_sum():
    a = _good_audit(); a["probs"] = [0.6, 0.6]; a["selected_prob"] = 0.6
    assert any("prob_sum_invalid" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_wrong_u_sel_choice():
    a = _good_audit(); a["u_sel"] = 0.10  # selects index 0, NOT 1!
    assert any("u_sel_reconstruct_mismatch" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_missing_u_sel():
    a = _good_audit(); del a["u_sel"]
    assert any("u_sel" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_discontinuous_ids():
    a = _good_audit(); a["proposals"][1]["i"] = 3; a["selected_draw_i"] = 3
    assert any("discontinuous_draw_ids" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_invalid_risk():
    a = _good_audit(); a["proposals"][0]["risk"] = 1.5
    assert any("invalid_candidate_risk" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_eligible_infeasible():
    a = _good_audit(); a["proposals"][1]["cls"] = "INFEASIBLE"
    assert any("eligible_marked_infeasible" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_v16_rejects_truncated_proposals():
    a = _good_audit(); a["draws_used"] = 3
    assert any("truncated_proposals" in e for e in verify_ta_audit_record("w1", a, [3.0, 4.0]))


def test_consistency_v2_rejects_incomplete_status_sum():
    fake = {"per_robot": {"alpha": {"stoch_total": 10, "stoch_succeeded": 1, "stoch_aborted": 0, "stoch_canceled": 0, "stoch_unresolved": 0, "stoch_suc_le2m": 0, "stoch_suc_le1m": 0, "patrol_s": 10.0}}}
    res = check_numerical_consistency_v2(fake, [], {"window_duration_s": 600.0, "durations_s": {"0": 0, "1": 0, "2": 0, "3": 600.0}})
    assert not res["ok"]
    assert any("stoch_status_sum_mismatch" in e for e in res["errors"])
    assert any("empty_actions_list" in e for e in res["errors"])


def test_movement_conservation_and_unknown_gap():
    p_a = [{"stamp_ns": 0, "x": 0.0, "y": 0.0}, {"stamp_ns": 500_000_000, "x": 0.25, "y": 0.0}, {"stamp_ns": 1_000_000_000, "x": 0.50, "y": 0.0}, {"stamp_ns": 4_000_000_000, "x": 0.50, "y": 0.0}]
    p_b = [{"stamp_ns": 0, "x": 0.0, "y": 0.0}, {"stamp_ns": 1_000_000_000, "x": 0.50, "y": 0.0}, {"stamp_ns": 2_000_000_000, "x": 0.50, "y": 0.0}, {"stamp_ns": 3_000_000_000, "x": 0.50, "y": 0.0}, {"stamp_ns": 4_000_000_000, "x": 0.50, "y": 0.0}]
    m_a = extract_motion_and_unknown_intervals(p_a, 0, 4_000_000_000)
    m_b = extract_motion_and_unknown_intervals(p_b, 0, 4_000_000_000)
    assert abs(m_a["unknown_s"] - 3.0) < 1e-6
    cons = compute_fleet_movement_conservation({"alpha": m_a, "beta": m_b}, 0, 4_000_000_000)
    assert cons["invariants_ok"] is True
    assert abs(cons["conservation_residual_s"]) < 1e-6


def test_bracketed_pose_rejects_gap():
    ps = [{"stamp_ns": 0, "x": 0.0, "y": 0.0, "yaw": 0.0}, {"stamp_ns": 3_000_000_000, "x": 1.0, "y": 0.0, "yaw": 0.0}]
    res = bracketed_pose_at_ns(ps, 1_500_000_000, max_gap_ns=1_000_000_000)
    assert res["valid"] is False and res["reason"] == "TELEMETRY_GAP"


def test_canonical_coverage_reads_producer_keys():
    proj = {"per_robot": {"alpha": {"projected_union_in_region_m2": 1234.0, "projected_pct": 1.37, "revisit_events": 5}}}
    dual = {"alpha": {"est_in_region_m2": 1234.0, "ref_in_region_m2": 1100.0, "iou": 0.89}}
    out = extract_canonical_coverage_for_robot(proj, dual, "alpha")
    assert out["projected_union_in_region_m2"] == 1234.0
    assert out["ref_in_region_m2"] == 1100.0
    assert out["projection_iou"] == 0.89
