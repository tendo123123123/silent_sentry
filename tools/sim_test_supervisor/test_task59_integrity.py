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


def test_23_actuation_monitor_state_machine():
    from task59_actuation_health import ActuationMonitor, ActuationMonitorConfig
    m = ActuationMonitor(ActuationMonitorConfig(no_response_suspect_s=2.0, no_response_fault_s=6.0, disconnect_fault_s=8.0))
    s1 = m.update(sim_t_s=1.0, feedback_healthy=True, pubs_connected=False, cmd_linear_m_s=0.3, bl_vel_rad_s=0.0, br_vel_rad_s=0.0)
    assert s1["state"] == "INITIALIZING" and not s1["allow_dispatch"] and not s1["record_adverse_terrain"]
    s2 = m.update(sim_t_s=10.0, feedback_healthy=True, pubs_connected=False, cmd_linear_m_s=0.3, bl_vel_rad_s=0.0, br_vel_rad_s=0.0)
    assert s2["state"] == "ACTUATION_FAULT" and not s2["allow_dispatch"] and not s2["record_adverse_terrain"]
    s3 = m.update(sim_t_s=11.0, feedback_healthy=True, pubs_connected=True, cmd_linear_m_s=0.0, bl_vel_rad_s=0.0, br_vel_rad_s=0.0)
    assert s3["state"] == "READY" and s3["allow_dispatch"]
    s4 = m.update(sim_t_s=12.0, feedback_healthy=True, pubs_connected=True, cmd_linear_m_s=0.35, bl_vel_rad_s=2.0, br_vel_rad_s=0.0)
    assert s4["state"] == "COMMAND_PENDING"
    s5 = m.update(sim_t_s=14.5, feedback_healthy=True, pubs_connected=True, cmd_linear_m_s=0.35, bl_vel_rad_s=2.0, br_vel_rad_s=0.0)
    assert s5["state"] == "ACTUATION_SUSPECT" and s5["reason"] == "br_wheel_no_response_yet" and not s5["record_adverse_terrain"]
    s6 = m.update(sim_t_s=18.5, feedback_healthy=True, pubs_connected=True, cmd_linear_m_s=0.35, bl_vel_rad_s=2.0, br_vel_rad_s=0.0)
    assert s6["state"] == "ACTUATION_FAULT" and s6["reason"] == "br_wheel_zero_response" and not s6["allow_dispatch"]
    s7 = m.update(sim_t_s=19.0, feedback_healthy=True, pubs_connected=True, cmd_linear_m_s=0.35, bl_vel_rad_s=None, br_vel_rad_s=None)
    assert s7["state"] == "ACTUATION_SUSPECT" and s7["reason"] == "missing_wheel_telemetry"
    m.latch_safe_hold("actuation_fault_latched")
    s8 = m.update(sim_t_s=20.0, feedback_healthy=True, pubs_connected=True, cmd_linear_m_s=0.0, bl_vel_rad_s=1.0, br_vel_rad_s=1.0)
    assert s8["state"] == "SAFE_HOLD" and not s8["allow_dispatch"]


def test_24_p5_strict_initial_departure_rejects_p016_counterexample():
    import math
    import numpy as np
    from sblp_planner.sblp_terrain import TerrainCostmap
    from sblp_planner.terrain_features import build_terrain_feature_map
    from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_route

    cm = TerrainCostmap(np.full((100, 100), 255.0, dtype=np.float32), -50.0, -50.0, 1.0)
    dem = np.zeros((100, 100), dtype=np.float32)
    fmap = build_terrain_feature_map(cm, dem, lethal_threshold=0.80)
    poly = [(-30.0, -30.0), (30.0, -30.0), (30.0, 0.0), (-30.0, 0.0)]

    cfg_legacy = RouteEvalConfig(enable_kinematic_approach=True, enable_kinematic_exit=True, enable_local_obs_overlay=True, reject_infeasible_initial_arc=False)
    r_old = evaluate_route(fmap, poly, 0.0, -1.0, math.pi / 2, 10.0, -1.0, 0.0, cfg=cfg_legacy, local_obs_points_world=[(-4.0, -5.0)], local_obs_age_s=0.1)
    assert r_old["eligible"] and r_old["class"] == "LOW_RISK" and r_old["start_feasibility"] == "NO_FEASIBLE_INITIAL_ARC"

    cfg_strict = RouteEvalConfig(enable_kinematic_approach=True, enable_kinematic_exit=True, enable_local_obs_overlay=True, reject_infeasible_initial_arc=True)
    for L in range(10, 18):
        r_new = evaluate_route(fmap, poly, 0.0, -1.0, math.pi / 2, float(L), -1.0, 0.0, cfg=cfg_strict, local_obs_points_world=[(-4.0, -5.0)], local_obs_age_s=0.1)
        assert not r_new["eligible"]
        assert r_new["reason"] == "NO_FEASIBLE_TESTED_DEPARTURE"
        assert r_new["class"] == "INFEASIBLE"
        assert r_new["risk"] == 1.0
        assert len(r_new["departure_primitives"]) == 5
    r_emp = evaluate_route(fmap, poly, 0.0, -10.0, 0.0, 10.0, -10.0, 0.0, cfg=cfg_strict, local_obs_points_world=[], local_obs_age_s=0.1)
    assert r_emp["local_obs_status"] == "NO_RETURNS_OBSERVED"
    assert r_emp["start_feasibility"] == "INSUFFICIENT_SENSOR_EVIDENCE"


def test_25_preflight_response_evaluator():
    from task59_actuation_health import evaluate_preflight_response
    ok = evaluate_preflight_response(bl_max_rad_s=1.1, br_max_rad_s=1.0, fl_steer_delta_rad=0.12, fr_steer_delta_rad=0.11)
    assert ok["ok"] and ok["failed_joints"] == []
    bad_br = evaluate_preflight_response(bl_max_rad_s=1.1, br_max_rad_s=0.0, fl_steer_delta_rad=0.12, fr_steer_delta_rad=0.01)
    assert not bad_br["ok"] and bad_br["failed_joints"] == ["br_wheel", "fr_steer"]
    bad_all = evaluate_preflight_response(bl_max_rad_s=0.0, br_max_rad_s=0.0, fl_steer_delta_rad=0.002, fr_steer_delta_rad=0.002)
    assert not bad_all["ok"] and len(bad_all["failed_joints"]) == 4
