"""Task 51 M2 tests: LiDAR-observed coverage fixtures V1-V12 & Replay v10 checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from task51_replay_verify import full_res_min_pairwise_clearance, verify_async_sblp_fleet_v10
from task51_sensor_coverage import evaluate_lidar_observed_coverage

REG_A = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
REG_B = [(10.0, -10.0), (30.0, -10.0), (30.0, 10.0), (10.0, 10.0)]
REG_C = [(-10.0, 10.0), (10.0, 10.0), (10.0, 30.0), (-10.0, 30.0)]


def test_v1_v2_v3_clear_boulder_and_occlusion_not_observed():
    # Sensor at (0.5, 0.5) hits a boulder at (4.5, 0.5) -> cells (6.5, 0.5) & (8.5, 0.5) BEHIND must stay unobserved!
    scans = {"alpha": [{
        "src_sim_s": 1.0, "sensor_xy_yaw": [0.5, 0.5, 0.0], "tf_mode": "exact",
        "returns_world_xy": [[4.5, 0.5]], "valid": True,
    }]}
    cov = evaluate_lidar_observed_coverage(scans, {"alpha": REG_A}, resolution_m=1.0, max_range_m=12.0)
    a = cov["per_robot"]["alpha"]
    assert a["available"] is True
    assert a["observed_surface_m2"] == 1.0
    assert a["observed_free_space_m2"] == 4.0  # cells at x=0.5, 1.5, 2.5, 3.5 strictly before boulder!
    assert a["observed_total_in_region_m2"] == 5.0
    # Total ray-observed is strictly less than a 12 m disk (~452 m2)!
    assert a["observed_total_in_region_m2"] < 20.0


def test_v6_v7_moving_sensor_and_reobservation():
    scans = {"alpha": [
        {"src_sim_s": 1.0, "sensor_xy_yaw": [0.5, 0.5, 0.0], "tf_mode": "exact", "returns_world_xy": [[3.5, 0.5]], "valid": True},
        {"src_sim_s": 2.0, "sensor_xy_yaw": [1.5, 0.5, 0.0], "tf_mode": "exact", "returns_world_xy": [[4.5, 0.5]], "valid": True},
    ]}
    cov = evaluate_lidar_observed_coverage(scans, {"alpha": REG_A}, resolution_m=1.0)
    assert cov["per_robot"]["alpha"]["observed_total_in_region_m2"] == 5.0
    assert cov["per_robot"]["alpha"]["reobserved_cell_events"] >= 3


def test_v8_v9_missing_tf_and_invalid_scans_excluded():
    scans = {"alpha": [
        {"src_sim_s": 1.0, "sensor_xy_yaw": [0.5, 0.5, 0.0], "tf_mode": "unavailable", "returns_world_xy": [[3.5, 0.5]], "valid": True},
        {"src_sim_s": 2.0, "sensor_xy_yaw": [0.5, 0.5, 0.0], "tf_mode": "fallback", "returns_world_xy": [[3.5, 0.5]], "valid": True},
        {"src_sim_s": 3.0, "sensor_xy_yaw": [0.5, 0.5, 0.0], "tf_mode": "exact", "returns_world_xy": [[float("nan"), 0.0]], "valid": False},
    ]}
    cov = evaluate_lidar_observed_coverage(scans, {"alpha": REG_A}, resolution_m=1.0, require_exact_tf=True)
    assert cov["per_robot"]["alpha"]["valid_scans"] == 0
    assert cov["per_robot"]["alpha"]["invalid_scans"] == 3
    assert cov["per_robot"]["alpha"]["observed_total_in_region_m2"] == 0.0


def test_v10_v11_two_robot_overlap_and_three_robot_union():
    scans = {
        "alpha": [{"src_sim_s": 1.0, "sensor_xy_yaw": [8.5, 0.5, 0.0], "tf_mode": "exact", "returns_world_xy": [[14.5, 0.5]], "valid": True}],
        "beta": [{"src_sim_s": 1.0, "sensor_xy_yaw": [16.5, 0.5, 3.14], "tf_mode": "exact", "returns_world_xy": [[10.5, 0.5]], "valid": True}],
        "gamma": [{"src_sim_s": 1.0, "sensor_xy_yaw": [0.5, 15.5, 0.0], "tf_mode": "exact", "returns_world_xy": [[3.5, 15.5]], "valid": True}],
    }
    cov = evaluate_lidar_observed_coverage(scans, {"alpha": REG_A, "beta": REG_B, "gamma": REG_C}, resolution_m=1.0)
    fu = cov["fleet_union"]
    assert fu["available"] if "available" in fu else cov["available"]
    assert fu["in_region_overlap_m2"] == 0.0
    assert fu["unrestricted_overlap_m2"] >= 4.0  # alpha and beta both observed x=11..14!
    assert fu["observed_union_all_m2"] < (cov["per_robot"]["alpha"]["observed_total_in_region_m2"] + cov["per_robot"]["alpha"]["observed_out_of_region_m2"] + cov["per_robot"]["beta"]["observed_total_in_region_m2"] + cov["per_robot"]["beta"]["observed_out_of_region_m2"] + cov["per_robot"]["gamma"]["observed_total_in_region_m2"])


def test_replay_v10_catches_transient_clearance_minimum():
    # Robots are 100 m apart everywhere EXCEPT one brief sample at k=500 where they are 2 m apart!
    pi, pj = [], []
    for k in range(1200):
        t = k * 100_000_000
        y_b = 2.0 if k == 500 else 100.0
        pi.append({"stamp_ns": t, "x": 0.0, "y": 0.0, "yaw": 0.0})
        pj.append({"stamp_ns": t, "x": 0.0, "y": y_b, "yaw": 0.0})
    md, mg = full_res_min_pairwise_clearance(pi, pj)
    assert md is not None and md < 2.0
    assert mg == 0.0


def test_replay_v10_rejects_fabricated_sensor_area_and_recovery_without_evidence(tmp_path: Path):
    from test_task50_m1 import _make_clean_v9_run
    r = _make_clean_v9_run(tmp_path)
    summ = json.loads((r / "summary.json").read_text())
    summ["sensor_coverage_summary"] = {"available": False, "observed_union_in_region_m2": 120.0}
    (r / "summary.json").write_text(json.dumps(summ))
    evs_a = [json.loads(ln) for ln in (r / "alpha_sblp_events.jsonl").read_text().splitlines() if ln.strip()]
    evs_a.append({"event": "RECOVERY_SUCCEEDED", "sim_t_s": 107.0, "detail": "disp=None"})
    (r / "alpha_sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in evs_a) + "\n")
    tr_a = json.loads((r / "alpha_trace.json").read_text())
    tr_a["succeeded_le_2m"] = 99
    tr_a["watchdog_enforced"] = True
    tr_a["watchdog_ack_state"] = "CONTAINMENT_REQUESTED"
    (r / "alpha_trace.json").write_text(json.dumps(tr_a))
    res = verify_async_sblp_fleet_v10(r, require_sensor_interruption=True)
    assert not res["ok"]
    joined = " ".join(res["errors"])
    assert "fabricated_observed_surface_area" in joined
    assert "recovery_success_without_valid_progress" in joined
    assert "arrival_denominator_mismatch" in joined
    assert "watchdog_enforced_without_ack" in joined
