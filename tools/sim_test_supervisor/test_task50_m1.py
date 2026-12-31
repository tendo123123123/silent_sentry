"""Task 50 M1 targeted regression tests:
- Dynamic polygon micro-burst schema H1-H10 (P0.12, P0.13)
- Coverage revisit-state fix, resolution sensitivity & unrestricted overlap (P0.23-P0.25)
- Replay v9 clean acceptance + ALL 20 new deliberate corruption rejections (P11.3)
- Real evidence-based cross-file consistency validator (P0.18)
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
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, SBLPConfig, SBLPCore, footprint_in_polygon
from sblp_planner.sblp_session import SBLPSessionManager
from task50_coverage import (
    evaluate_fleet_coverage_v2,
    evaluate_sensor_observed_coverage,
    footprint_cells,
    update_visit_state,
)
from task50_replay_verify import check_cross_file_consistency, verify_async_sblp_fleet_v9


REGION_A = [(-25.0, -35.0), (50.0, -35.0), (50.0, 40.0), (-25.0, 40.0)]
REGION_B = [(60.0, -55.0), (140.0, -55.0), (140.0, 20.0), (60.0, 20.0)]


# ── H1–H10 Dynamic Geofence Schema Tests (P0.12, P0.13, P4.3) ───────────────
def _flat(poly):
    return [c for pt in poly for c in pt]


def test_h1_valid_polygon_update():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    res = core.apply_micro_burst({"polygon": _flat([(-20, -30), (45, -30), (45, 35), (-20, 35)])})
    assert res == {"polygon_vertices": 4}
    assert core.polygon == [(-20.0, -30.0), (45.0, -30.0), (45.0, 35.0), (-20.0, 35.0)]


def test_h2_valid_polygon_expansion():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    big = [(-40.0, -50.0), (60.0, -50.0), (60.0, 50.0), (-40.0, 50.0)]
    res = core.apply_micro_burst({"polygon": _flat(big)})
    assert res["polygon_vertices"] == 4
    assert core.polygon == big


def test_h3_shrink_retaining_active_goal():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    core.apply_micro_burst({"polygon": _flat([(-15, -15), (25, -15), (25, 25), (-15, 25)])})
    ok, reason = core._route_check_detail(0.0, 0.0, 15.0, 10.0, target_yaw=0.0)
    assert ok and reason == "ok"


def test_h4_shrink_invalidating_active_goal():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    core.apply_micro_burst({"polygon": _flat([(-15, -15), (10, -15), (10, 15), (-15, 15)])})
    ok, reason = core._route_check_detail(0.0, 0.0, 20.0, 0.0, target_yaw=0.0)
    assert not ok and reason == "center_outside"


def test_h5_update_excluding_current_footprint():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    core.apply_micro_burst({"polygon": _flat([(5, -10), (30, -10), (30, 10), (5, 10)])})
    assert not footprint_in_polygon(0.0, 0.0, 0.0, core.polygon, bounds=ALPHA_FULL_COLLISION_BOUNDS)


def test_h6_polygon_fewer_than_three_vertices():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    orig = list(core.polygon)
    with pytest.raises(ValueError, match="at least 3 vertices"):
        core.apply_micro_burst({"polygon": [0, 0, 1, 0]})
    assert core.polygon == orig


def test_h7_self_intersecting_polygon():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    orig = list(core.polygon)
    # Asymmetric bowtie has nonzero signed area, so validation hits self-intersection check.
    with pytest.raises(ValueError, match="self-intersecting"):
        core.apply_micro_burst({"polygon": [0, 0, 10, 10, 10, 0, 0, 6]})
    assert core.polygon == orig


def test_h8_unknown_payload_key_polygon_vertices():
    core = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    orig = list(core.polygon)
    with pytest.raises(ValueError, match="unsupported micro-burst keys"):
        core.apply_micro_burst({"polygon_vertices": [[-20, -30], [45, -30], [45, 35], [-20, 35]]})
    assert core.polygon == orig


def test_h9_session_ignores_update_after_termination():
    sm = SBLPSessionManager(session_id="s1", seed=42)
    sm.request_terminate("test", 10.0)
    assert sm.is_terminating_or_terminated
    assert not sm.can_dispatch()
    assert sm.begin_goal(1.0, 2.0, 10.0, "levy_flight", 11.0) is None


def test_h10_peer_isolation():
    c_a = SBLPCore(SBLPConfig(geofence_polygon=REGION_A))
    c_b = SBLPCore(SBLPConfig(geofence_polygon=REGION_B))
    c_g = SBLPCore(SBLPConfig(geofence_polygon=[(-30, 50), (50, 50), (50, 120), (-30, 120)]))
    orig_b, orig_g = list(c_b.polygon), list(c_g.polygon)
    c_a.apply_micro_burst({"polygon": _flat([(-20, -30), (45, -30), (45, 35), (-20, 35)])})
    assert c_a.polygon[0] == (-20.0, -30.0)
    assert c_b.polygon == orig_b and c_g.polygon == orig_g


# ── Coverage Fixes (P0.23, P0.24, P0.25) ────────────────────────────────────
def test_revisit_state_jump_and_return():
    visits = np.zeros((10, 10), dtype=np.int32)
    last_v = np.full((10, 10), -1e18, dtype=np.float64)
    revs: list[float] = []
    active: set[tuple[int, int]] = set()
    # Visit (0.5, 0.5) at t=0 -> jump far to (3.5, 3.5) at t=10 -> return at t=20
    for x, y, t in [(0.5, 0.5, 0.0), (3.5, 3.5, 10.0), (0.5, 0.5, 20.0)]:
        cells = footprint_cells(x, y, 0.0, -5.0, -5.0, 1.0, 10, 10, ALPHA_FULL_COLLISION_BOUNDS)
        active = update_visit_state(visits, last_v, revs, active, cells, t, revisit_cooldown_s=5.0)
    assert visits[5, 5] == 2
    assert revs == [20.0]


def test_revisit_stationary_does_not_double_count():
    visits = np.zeros((10, 10), dtype=np.int32)
    last_v = np.full((10, 10), -1e18, dtype=np.float64)
    revs: list[float] = []
    active: set[tuple[int, int]] = set()
    for t in (0.0, 6.0, 12.0, 30.0):
        cells = footprint_cells(0.5, 0.5, 0.0, -5.0, -5.0, 1.0, 10, 10, ALPHA_FULL_COLLISION_BOUNDS)
        active = update_visit_state(visits, last_v, revs, active, cells, t, revisit_cooldown_s=5.0)
    assert visits[5, 5] == 1 and revs == []


def test_coverage_cooldown_and_telemetry_gap():
    poses_cd = {
        "alpha": [
            {"src_sim_s": 0.0, "x": 0.5, "y": 0.5, "yaw": 0.0},
            {"src_sim_s": 1.0, "x": 4.5, "y": 0.5, "yaw": 0.0},
            {"src_sim_s": 2.0, "x": 0.5, "y": 0.5, "yaw": 0.0},   # inside 5s cooldown -> NOT counted
        ]
    }
    cov_cd = evaluate_fleet_coverage_v2(poses_cd, {"alpha": [(-5, -5), (10, -5), (10, 10), (-5, 10)]}, resolution_m=1.0)
    assert cov_cd["per_robot"]["alpha"]["revisit_count"] == 0

    poses_gap = {
        "alpha": [
            {"src_sim_s": 0.0, "x": 0.5, "y": 0.5, "yaw": 0.0},
            {"src_sim_s": 12.0, "x": 0.5, "y": 0.5, "yaw": 0.0},  # gap > 5s resets active_cells & exceeds cooldown
        ]
    }
    cov_gap = evaluate_fleet_coverage_v2(poses_gap, {"alpha": [(-5, -5), (10, -5), (10, 10), (-5, 10)]}, resolution_m=1.0)
    assert cov_gap["per_robot"]["alpha"]["telemetry_gaps"] == 1
    assert cov_gap["per_robot"]["alpha"]["revisit_count"] == 1


def test_unrestricted_overlap_detected_outside_disjoint_regions():
    reg_a = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    reg_b = [(20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (20.0, 10.0)]
    poses = {
        "alpha": [{"src_sim_s": 0.0, "x": 15.0, "y": 5.0, "yaw": 0.0}],
        "beta": [{"src_sim_s": 0.0, "x": 15.0, "y": 5.0, "yaw": 0.0}],
    }
    cov = evaluate_fleet_coverage_v2(poses, {"alpha": reg_a, "beta": reg_b}, resolution_m=0.5)
    assert cov["fleet_union"]["in_region_overlap_m2"] == 0.0
    assert cov["fleet_union"]["unrestricted_overlap_m2"] > 0.0
    assert cov["per_robot"]["alpha"]["out_of_region_fp_area_m2"] > 0.0


def test_sensor_coverage_never_fakes_proximity_disk():
    res = evaluate_sensor_observed_coverage([], REGION_A)
    assert res["available"] is False and res["observed_area_m2"] is None


# ── Cross-file Consistency Validator (P0.18) ────────────────────────────────
def test_cross_file_consistency_catches_real_defects():
    wp = [{"wp_id": "w1"}, {"wp_id": "w2"}]
    act = [
        {"wp_id": "w1", "action_uuid": "u1", "status": "SUCCEEDED"},
        {"wp_id": "w2", "action_uuid": "u2", "status": "ABORTED"},
    ]
    assert check_cross_file_consistency(wp_rows=wp, act_rows=act, artifact_texts={"a.md": "clean"})["ok"]
    assert not check_cross_file_consistency(wp_rows=wp, act_rows=[act[0]], artifact_texts={})["checks"]["wp_eq_actions"]
    dup_u = [act[0], {**act[1], "action_uuid": "u1"}]
    assert not check_cross_file_consistency(wp_rows=wp, act_rows=dup_u, artifact_texts={})["checks"]["no_duplicate_uuids"]
    unres = [act[0], {**act[1], "status": "IN_FLIGHT"}]
    assert not check_cross_file_consistency(wp_rows=wp, act_rows=unres, artifact_texts={})["checks"]["zero_unresolved_actions"]
    assert not check_cross_file_consistency(wp_rows=wp, act_rows=act, artifact_texts={"bad.json": "/home/user/foo"})["checks"]["zero_home_paths"]


# ── Replay v9 Clean + 20 Deliberate Corruptions (P11.3) ─────────────────────
def _make_clean_v9_run(tmp_path: Path) -> Path:
    r = tmp_path / "clean_v9"
    r.mkdir()
    reg_a = [(-25.0, -35.0), (50.0, -35.0), (50.0, 40.0), (-25.0, 40.0)]
    reg_g = [(-30.0, 50.0), (50.0, 50.0), (50.0, 120.0), (-30.0, 120.0)]
    regs = {"alpha": reg_a, "gamma": reg_g}
    spawns = {"alpha": (0.0, 0.0), "gamma": (10.0, 80.0)}
    poses_by_bot = {}
    for b, (sx, sy) in spawns.items():
        poses = []
        for k in range(120):
            t = 100.0 + k * 0.1
            poses.append({"name": b, "stamp_ns": int(round(t * 1e9)), "src_sim_s": round(t, 4), "x": sx, "y": sy, "z": 0.0, "yaw": 0.0})
        poses_by_bot[b] = poses
        (r / f"{b}_pose.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
        from task43_campaign import REQUIRED_WHEELS
        wm = [[round(100.0 + k * 0.1, 4), 0.0] for k in range(120)]
        wc = [[round(100.0 + k * 0.1, 4), {w: 0.0 for w in REQUIRED_WHEELS}] for k in range(120)]
        evs = [
            {"wp_id": f"{b}_w001", "event": "DISPATCHED", "sim_t_s": 101.0, "x": sx + 1.0, "y": sy, "seed": 42, "source": "levy_flight", "polygon_version": 0},
            {"wp_id": f"{b}_w001", "event": "ACCEPTED", "sim_t_s": 101.0, "action_uuid": f"uuid_{b}_1", "seed": 42, "polygon_version": 0},
            {"wp_id": f"{b}_w001", "event": "SUCCEEDED", "sim_t_s": 104.0, "action_uuid": f"uuid_{b}_1", "seed": 42, "polygon_version": 0},
            {"event": "FAILURE_DETECTED", "sim_t_s": 104.5, "seed": 42},
            {"event": "RECOVERY_STARTED", "sim_t_s": 105.0, "seed": 42},
            {"event": "RECOVERY_SUCCEEDED", "sim_t_s": 106.0, "seed": 42},
            {"event": "SAFE_HOLD_ENTERED", "sim_t_s": 106.5, "seed": 42},
        ]
        (r / f"{b}_sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
        tr = {
            "robot_id": b, "session_id": f"S_{b}", "seed": 42, "polygon_version": 0,
            "window_start_sim_s": 100.0, "window_end_sim_s": 111.9, "session_duration_sim_s": 11.9,
            "recorder_freeze_sim_s": 111.9,
            "tf_provenance": [{"mode": "exact", "requested_sim_s": 102.0, "returned_sim_s": 102.0}],
            "cmd_auth_hist": [{"sim_t_s": 102.0, "publisher_count": 1}],
            "watchdog_hist": [{"sim_s": 102.0, "terminated": False, "verdict": "OK"}],
            "watchdog_all_ok": True,
            "watchdog_evidence_status": "OBSERVED_HEALTHY",
            "reported_crossings": 0,
            "polygon_timeline": [[0.0, [list(pt) for pt in regs[b]], 0]],
            "actions": [{
                "wp_id": f"{b}_w001", "action_uuid": f"uuid_{b}_1", "source": "levy_flight",
                "goal_xy": [sx + 1.0, sy], "status": "SUCCEEDED", "phys_err_m": 1.0, "dispatch_sim_s": 101.0,
            }],
            "action_counts": {"generated": 1, "succeeded": 1, "aborted": 0, "canceled": 0, "rejected": 0, "unresolved": 0},
            "max_consecutive_aborts": 0,
            "recovery_summary": {"recovery_attempts": 1, "successful_recoveries": 1, "safe_hold_entered": True},
            "wheel_mag_hist": wm, "wheel_cmp_hist": wc,
            "final_stop_verified": True, "final_stop_request_sim_s": 105.0, "final_verified_stop_sim_s": 108.5,
            "require_stop_verified": True, "require_terminated": True,
            "session_states": [{"state": "TERMINATED"}],
        }
        (r / f"{b}_trace.json").write_text(json.dumps(tr))
    cov = evaluate_fleet_coverage_v2(poses_by_bot, regs, resolution_m=1.0)
    summ = {
        "exp_id": "clean_v9", "expected_robots": ["alpha", "gamma"],
        "expected_seeds": {"alpha": 42, "gamma": 42},
        "expected_polygon_versions": {"alpha": 0, "gamma": 0},
        "regions": {b: [list(pt) for pt in regs[b]] for b in regs},
        "target_sim_duration_s": 10.0, "sim_duration_s": 11.9,
        "end_reason": "target_duration_reached",
        "recorder_freeze_sim_s": 111.9,
        "runtime_params": {"localization_profile": "task24", "zero_delta_debounce_s": 0.10, "enable_clear_turn_speed": True},
        "coverage_summary": {
            "coverage_type": "physical_footprint_raster",
            "resolution_m": 1.0,
            "fleet_union_fp_pct": cov["fleet_union"]["fp_coverage_pct"],
            "unrestricted_overlap_m2": cov["fleet_union"]["unrestricted_overlap_m2"],
        },
        "min_pair_clearance_m": {"alpha_gamma": 79.0},
        "fault_interruption": {
            "verified_interruption": True,
            "last_pre_kill_imu_ns": 104_000_000_000,
            "sig_send_clk_ns": 104_100_000_000,
            "bridge_exit_clk_ns": 104_500_000_000,
        },
    }
    (r / "summary.json").write_text(json.dumps(summ))
    return r


def test_replay_v9_clean_passes(tmp_path: Path):
    r = _make_clean_v9_run(tmp_path)
    res = verify_async_sblp_fleet_v9(r, require_sensor_interruption=True)
    assert res["ok"], res["errors"]


@pytest.mark.parametrize("case", [
    "missing_recovery_transition",
    "fabricated_recovery_success",
    "removed_watchdog_intervention",
    "hidden_boundary_excursion",
    "incorrect_polygon_version",
    "fabricated_safe_hold",
    "incorrect_abort_sequence_count",
    "incorrect_session_duration_window",
    "modified_recorder_freeze_timestamp",
    "removed_final_stop_evidence",
    "incomplete_gamma_termination",
    "swapped_robot_identity",
    "incorrect_motion_overlap_accounting",
    "modified_sensor_interruption_timestamp",
    "misclassified_sensor_coverage",
    "fabricated_runtime_parameter_dump",
    "missing_command_authority_observations",
    "altered_experimental_end_reason",
    "hidden_unresolved_action",
    "inconsistent_action_denominator",
])
def test_replay_v9_rejects_all_20_new_corruptions(tmp_path: Path, case: str):
    r = _make_clean_v9_run(tmp_path)
    summ_p = r / "summary.json"
    tr_a_p = r / "alpha_trace.json"
    tr_g_p = r / "gamma_trace.json"
    ev_a_p = r / "alpha_sblp_events.jsonl"
    summ = json.loads(summ_p.read_text())
    tr_a = json.loads(tr_a_p.read_text())
    tr_g = json.loads(tr_g_p.read_text())
    evs_a = [json.loads(ln) for ln in ev_a_p.read_text().splitlines() if ln.strip()]

    if case == "missing_recovery_transition":
        evs_a = [e for e in evs_a if not e.get("event", "").startswith("RECOVERY_")]
        tr_a["recovery_summary"] = {"recovery_attempts": 1, "successful_recoveries": 0, "safe_hold_entered": False}
    elif case == "fabricated_recovery_success":
        tr_a["recovery_summary"]["successful_recoveries"] = 5
    elif case == "removed_watchdog_intervention":
        tr_a["watchdog_hist"] = [{"sim_s": 102.0, "terminated": True, "verdict": "immobilized"}]
        tr_a["watchdog_all_ok"] = True
    elif case == "hidden_boundary_excursion":
        tr_a["polygon_timeline"] = [[0.0, [[10, 10], [20, 10], [20, 20], [10, 20]], 0]]
        tr_a["reported_crossings"] = 0
    elif case == "incorrect_polygon_version":
        summ["expected_polygon_versions"]["alpha"] = 3
    elif case == "fabricated_safe_hold":
        evs_a = [e for e in evs_a if e.get("event") != "SAFE_HOLD_ENTERED"]
        tr_a["recovery_summary"]["safe_hold_entered"] = True
    elif case == "incorrect_abort_sequence_count":
        tr_a["max_consecutive_aborts"] = 9
    elif case == "incorrect_session_duration_window":
        tr_a["session_duration_sim_s"] = 999.0
    elif case == "modified_recorder_freeze_timestamp":
        tr_a["recorder_freeze_sim_s"] = 102.0
    elif case == "removed_final_stop_evidence":
        tr_a["wheel_mag_hist"] = []
    elif case == "incomplete_gamma_termination":
        tr_g["session_states"] = [{"state": "ACTIVE"}]
    elif case == "swapped_robot_identity":
        tr_a["robot_id"] = "gamma"
    elif case == "incorrect_motion_overlap_accounting":
        summ["coverage_summary"]["unrestricted_overlap_m2"] = 55.0
    elif case == "modified_sensor_interruption_timestamp":
        summ["fault_interruption"]["bridge_exit_clk_ns"] = 100_000_000_000
    elif case == "misclassified_sensor_coverage":
        summ["coverage_summary"]["coverage_type"] = "sensor_observed_lidar_returns"
        summ["coverage_summary"]["sensor_observed_available"] = False
    elif case == "fabricated_runtime_parameter_dump":
        summ["runtime_params"] = {"localization_profile": "invalid_xyz", "zero_delta_debounce_s": 0.1, "enable_clear_turn_speed": True}
    elif case == "missing_command_authority_observations":
        tr_a["cmd_auth_hist"] = []
    elif case == "altered_experimental_end_reason":
        summ["target_sim_duration_s"] = 1200.0
        summ["end_reason"] = "target_duration_reached"
    elif case == "hidden_unresolved_action":
        evs_a.append({"wp_id": "alpha_w002", "event": "DISPATCHED", "sim_t_s": 109.0, "x": 2.0, "y": 0.0, "seed": 42, "source": "levy_flight"})
    elif case == "inconsistent_action_denominator":
        tr_a["action_counts"] = {"generated": 5, "succeeded": 1, "aborted": 0, "canceled": 0, "rejected": 0, "unresolved": 0}

    summ_p.write_text(json.dumps(summ))
    tr_a_p.write_text(json.dumps(tr_a))
    tr_g_p.write_text(json.dumps(tr_g))
    ev_a_p.write_text("\n".join(json.dumps(e) for e in evs_a) + "\n")

    res = verify_async_sblp_fleet_v9(r, require_sensor_interruption=True)
    assert not res["ok"], f"Replay v9 failed to reject {case}"
