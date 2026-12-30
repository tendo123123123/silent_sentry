#!/usr/bin/env python3
"""Task 59 P1: 22 deliberate corruption & positive control tests for Measurement v4 & Replay v18."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task59_measurement import classify_action_status_counts, classify_zero_motion_cause, max_wheel_speed_or_none  # noqa: E402
from task59_replay_v18 import reconstruct_probs_exact, verify_session_v18, verify_ta_audit_v18  # noqa: E402


def _good_lc():
    probs = reconstruct_probs_exact([0.2, 0.5], 4.0, 0.1, length_conditioned=True, steps=[10.0, 30.0])
    return {
        "draws_used": 2, "risk_lambda": 4.0, "uniform_mix": 0.1,
        "proposals": [
            {"i": 1, "l": 10.0, "xy": [1.0, 2.0], "risk": 0.2, "eligible": True, "cls": "LOW_RISK"},
            {"i": 2, "l": 30.0, "xy": [3.0, 4.0], "risk": 0.5, "eligible": True, "cls": "MODERATE_RISK"},
        ],
        "probs": [round(p, 8) for p in probs],
        "selected_draw_i": 1, "selected_prob": round(probs[0], 8), "u_sel": 0.10,
    }


def _good_plain():
    probs = reconstruct_probs_exact([0.2, 0.5], 4.0, 0.1, length_conditioned=False)
    a = _good_lc()
    a["probs"] = [round(p, 8) for p in probs]
    a["selected_prob"] = round(probs[0], 8)
    return a


def test_01_clean_lc_passes():
    assert verify_ta_audit_v18("w1", _good_lc(), [1.0, 2.0], length_conditioned=True) == []


def test_02_clean_plain_passes():
    assert verify_ta_audit_v18("w1", _good_plain(), [1.0, 2.0], length_conditioned=False) == []


def test_03_rejects_plain_probs_when_lc_configured():
    assert any("prob_formula_mismatch" in e for e in verify_ta_audit_v18("w1", _good_plain(), [1.0, 2.0], length_conditioned=True))


def test_04_rejects_lc_probs_when_plain_configured():
    assert any("prob_formula_mismatch" in e for e in verify_ta_audit_v18("w1", _good_lc(), [1.0, 2.0], length_conditioned=False))


def test_05_rejects_missing_risk_lambda():
    a = _good_lc(); del a["risk_lambda"]
    assert any("risk_lambda" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_06_rejects_missing_uniform_mix():
    a = _good_lc(); del a["uniform_mix"]
    assert any("uniform_mix" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_07_rejects_zero_based_ids():
    a = _good_lc(); a["proposals"][0]["i"] = 0; a["proposals"][1]["i"] = 1; a["selected_draw_i"] = 0
    assert any("non_canonical_draw_ids" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_08_rejects_truncated_proposals():
    a = _good_lc(); a["draws_used"] = 3
    assert any("truncated_proposals" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_09_rejects_missing_candidate_xy():
    assert any("invalid_candidate_xy" in e for e in verify_ta_audit_v18("w1", _good_lc(), None, length_conditioned=True))


def test_10_rejects_nonfinite_candidate_xy():
    assert any("invalid_candidate_xy" in e for e in verify_ta_audit_v18("w1", _good_lc(), [float("inf"), 0.0], length_conditioned=True))


def test_11_rejects_goal_xy_mismatch():
    assert any("goal_xy_mismatch" in e for e in verify_ta_audit_v18("w1", _good_lc(), [9.0, 9.0], length_conditioned=True))


def test_12_rejects_altered_non_selected_risk():
    a = _good_lc(); a["proposals"][1]["risk"] = 0.99
    assert any("prob_formula_mismatch" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_13_rejects_replaced_normalized_probs():
    a = _good_lc(); a["probs"] = [0.5, 0.5]; a["selected_prob"] = 0.5
    assert any("prob_formula_mismatch" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_14_rejects_selected_prob_mismatch():
    a = _good_lc(); a["selected_prob"] = 0.01
    assert any("selected_prob_mismatch" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_15_rejects_wrong_u_sel():
    a = _good_lc(); a["u_sel"] = 0.99
    assert any("u_sel_mismatch" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_16_rejects_eligible_infeasible():
    a = _good_lc(); a["proposals"][0]["cls"] = "INFEASIBLE"
    assert any("eligible_marked_infeasible" in e for e in verify_ta_audit_v18("w1", a, [1.0, 2.0], length_conditioned=True))


def test_17_rejects_removed_dispatch_from_multi_action_session(tmp_path: Path):
    (tmp_path / "summary.json").write_text(json.dumps({
        "expected_robots": ["alpha"],
        "runtime_params": {"enable_terrain_aware_sblp": True, "t59_cfg": {"len_cond": True}},
    }))
    (tmp_path / "alpha_trace.json").write_text(json.dumps({
        "final_stop_verified": True,
        "actions": [{"wp_id": "w1", "source": "ta_levy_flight"}, {"wp_id": "w2", "source": "ta_levy_flight"}],
    }))
    # Only w1 present in events (w2 silently removed!)
    (tmp_path / "alpha_sblp_events.jsonl").write_text(json.dumps({
        "event": "DISPATCHED", "wp_id": "w1", "generation_source": "ta_levy_flight",
        "candidate_xy": [1.0, 2.0], "ta_audit": _good_lc(),
    }) + "\n")
    res = verify_session_v18(tmp_path)
    assert not res["ok"]
    assert any("missing_ta_dispatches_in_events" in e for e in res["errors"])
    assert any("ta_count_mismatch" in e for e in res["errors"])


def test_18_rejects_duplicate_dispatch_in_session(tmp_path: Path):
    (tmp_path / "summary.json").write_text(json.dumps({
        "expected_robots": ["alpha"],
        "runtime_params": {"enable_terrain_aware_sblp": True, "t59_cfg": {"len_cond": True}},
    }))
    (tmp_path / "alpha_trace.json").write_text(json.dumps({
        "final_stop_verified": True,
        "actions": [{"wp_id": "w1", "source": "ta_levy_flight"}],
    }))
    line = json.dumps({"event": "DISPATCHED", "wp_id": "w1", "generation_source": "ta_levy_flight", "candidate_xy": [1.0, 2.0], "ta_audit": _good_lc()}) + "\n"
    (tmp_path / "alpha_sblp_events.jsonl").write_text(line + line)
    res = verify_session_v18(tmp_path)
    assert not res["ok"] and any("duplicate_dispatch" in e for e in res["errors"])


def test_19_rejects_unverified_stop(tmp_path: Path):
    (tmp_path / "summary.json").write_text(json.dumps({"expected_robots": ["alpha"], "runtime_params": {"enable_terrain_aware_sblp": False}}))
    (tmp_path / "alpha_trace.json").write_text(json.dumps({"final_stop_verified": False, "actions": []}))
    (tmp_path / "alpha_sblp_events.jsonl").write_text("")
    assert any("final_stop_not_verified" in e for e in verify_session_v18(tmp_path)["errors"])


def test_20_empty_wheel_hist_returns_none():
    assert max_wheel_speed_or_none([]) is None
    assert max_wheel_speed_or_none(None) is None
    assert max_wheel_speed_or_none([[1.0, 2.5]]) == 2.5


def test_21_rejected_separated_from_unresolved():
    c = classify_action_status_counts([{"status": "REJECTED"}, {"status": "SUCCEEDED"}, {"status": "PENDING"}])
    assert c["rejected"] == 1 and c["unresolved"] == 1 and c["succeeded"] == 1 and c["total"] == 3


def test_22_zero_motion_cause_classification():
    assert classify_zero_motion_cause(max_wheel_rad_s=None, n_cmd_vel=100, path_m=0.0) == "TELEMETRY_UNAVAILABLE"
    assert classify_zero_motion_cause(max_wheel_rad_s=0.0001, n_cmd_vel=16000, path_m=0.002, emcon_clamp_count=0) == "ACTUATION_DROP_SUSPECTED"
    assert classify_zero_motion_cause(max_wheel_rad_s=2.5, n_cmd_vel=100, path_m=0.01) == "WHEEL_SPIN_OR_BLOCKED"
    assert classify_zero_motion_cause(max_wheel_rad_s=0.0, n_cmd_vel=100, path_m=0.0, emcon_clamp_count=5) == "EMCON_CLAMP_ACTIVE"
