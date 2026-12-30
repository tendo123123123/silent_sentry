#!/usr/bin/env python3
"""Task 58 P1: Corruption & invariant tests for Measurement v3 & Replay v17."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task57_measurement import extract_motion_and_unknown_intervals  # noqa: E402
from task58_measurement import (  # noqa: E402
    check_numerical_consistency_v3,
    compute_verified_fleet_movement_v3,
    extract_canonical_coverage_v3,
)
from task58_replay_v17 import recompute_ta_probs, verify_ta_audit_v17  # noqa: E402


def _good_v17():
    probs = recompute_ta_probs([0.2, 0.5], 4.0, 0.1)
    return {
        "draws_used": 2, "risk_lambda": 4.0, "uniform_mix": 0.1,
        "proposals": [
            {"i": 1, "xy": [1.0, 2.0], "risk": 0.2, "eligible": True, "cls": "LOW_RISK"},
            {"i": 2, "xy": [3.0, 4.0], "risk": 0.5, "eligible": True, "cls": "MODERATE_RISK"},
        ],
        "probs": [round(p, 8) for p in probs],
        "selected_draw_i": 2, "selected_prob": round(probs[1], 8), "u_sel": 0.95,
    }


def test_v17_clean_passes():
    assert verify_ta_audit_v17("w1", _good_v17(), [3.0, 4.0]) == []


def test_v17_rejects_missing_candidate_xy():
    assert any("candidate_xy" in e for e in verify_ta_audit_v17("w1", _good_v17(), None))


def test_v17_rejects_nonfinite_candidate_xy():
    assert any("candidate_xy" in e for e in verify_ta_audit_v17("w1", _good_v17(), [float("nan"), 0.0]))


def test_v17_rejects_zero_based_ids():
    a = _good_v17(); a["proposals"][0]["i"] = 0; a["proposals"][1]["i"] = 1; a["selected_draw_i"] = 1
    assert any("non_canonical_draw_ids" in e for e in verify_ta_audit_v17("w1", a, [3.0, 4.0]))


def test_v17_rejects_altered_non_selected_risk():
    a = _good_v17(); a["proposals"][0]["risk"] = 0.99
    assert any("prob_recompute_mismatch" in e for e in verify_ta_audit_v17("w1", a, [3.0, 4.0]))


def test_v17_rejects_replaced_normalized_probs():
    a = _good_v17(); a["probs"] = [0.2, 0.8]; a["selected_prob"] = 0.8
    assert any("prob_recompute_mismatch" in e for e in verify_ta_audit_v17("w1", a, [3.0, 4.0]))


def test_v3_unknown_never_counted_as_mov0():
    empty_m = {b: extract_motion_and_unknown_intervals([], 0, 600_000_000_000) for b in ("alpha", "beta", "gamma")}
    res = compute_verified_fleet_movement_v3(empty_m, 0, 600_000_000_000)
    assert res["MOV_0_VERIFIED_s"] == 0.0
    assert res["UNKNOWN_FLEET_STATE_s"] == 600.0
    assert res["lower_bound_robot_moving_s"] == 0.0
    assert res["upper_bound_robot_moving_s"] == 1800.0
    assert res["invariants_ok"] is True


def test_v3_consistency_rejects_status_mismatch():
    fake_s = {"per_robot": {"alpha": {"stoch_total": 1, "stoch_succeeded": 1, "stoch_aborted": 0, "stoch_canceled": 0, "stoch_unresolved": 0}}}
    fake_a = [{"robot": "alpha", "goal_kind": "stochastic", "status": "ABORTED", "wp_id": "w1"}]
    mov = {"invariants_ok": True, "partition_residual_s": 0.0}
    res = check_numerical_consistency_v3(fake_s, fake_a, mov)
    assert not res["ok"]
    assert any("suc_status_mismatch" in e for e in res["errors"])
    assert any("ab_status_mismatch" in e for e in res["errors"])


def test_v3_coverage_reads_revisit_count():
    proj = {"per_robot": {"alpha": {"projected_union_in_region_m2": 500.0, "projected_pct": 0.55, "revisit_count": 7}}}
    dual = {"alpha": {"est_in_region_m2": 500.0, "ref_in_region_m2": 480.0, "iou": 0.92}}
    out = extract_canonical_coverage_v3(proj, dual, "alpha")
    assert out["revisit_count"] == 7
    assert out["ref_in_region_m2"] == 480.0
