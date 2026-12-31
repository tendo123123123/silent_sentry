#!/usr/bin/env python3
"""Task 52 M1 Regression Suite: P1 Measurement, P7 Dual-Projection/Revisit, P8 Replay v11 Corruption Tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))

from task52_measurement import (  # noqa: E402
    bracketed_pose_at_ns,
    compare_dual_lidar_projections,
    compute_fleet_patrol_availability,
    compute_operational_durations,
    evaluate_projected_lidar_and_revisits,
    physical_error_at_ns,
)
from task52_replay_verify import verify_async_sblp_fleet_v11  # noqa: E402


def _make_clean_run(tmp: Path) -> Path:
    r = tmp / "clean_run"
    r.mkdir(parents=True)
    poses = [
        {"stamp_ns": i * 100_000_000, "src_sim_s": i * 0.1, "x": float(i) * 0.05, "y": 0.0, "yaw": 0.0}
        for i in range(120)
    ]
    (r / "alpha_pose.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
    ev = {"wp_id": "w1", "event": "DISPATCHED", "sim_t_s": 1.0}
    (r / "alpha_sblp_events.jsonl").write_text(json.dumps(ev) + "\n")
    tr = {
        "robot_id": "alpha",
        "window_start_sim_s": 0.0,
        "window_end_sim_s": 10.0,
        "state_timeline": [[0.0, "ACTIVE"], [10.0, "TERMINATED"]],
        "patrol_duration_s": 10.0,
        "final_stop_request_sim_s": 10.0,
        "final_stop_verified": True,
        "watchdog_enforced": False,
        "watchdog_ack_events": [],
        "actions": [{
            "wp_id": "w1", "action_uuid": "uuid-1", "status": "SUCCEEDED",
            "dispatch_sim_s": 1.0, "result_sim_s": 5.0, "goal_xy": [2.5, 0.0], "phys_err_m": 0.0,
        }],
    }
    (r / "alpha_trace.json").write_text(json.dumps(tr) + "\n")
    summ = {
        "expected_robots": ["alpha"],
        "sim_duration_s": 10.0,
        "sensor_coverage_summary": {"available": False, "observed_union_in_region_m2": None, "assigned_area_m2": 100.0},
    }
    (r / "summary.json").write_text(json.dumps(summ) + "\n")
    return r


def test_p1_bracketed_interpolation_rejects_extrapolation_and_gaps():
    poses = [
        {"stamp_ns": 1_000_000_000, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"stamp_ns": 1_100_000_000, "x": 1.0, "y": 0.0, "yaw": 0.0},
        {"stamp_ns": 2_000_000_000, "x": 2.0, "y": 0.0, "yaw": 0.0},
    ]
    ok = bracketed_pose_at_ns(poses, 1_050_000_000)
    assert ok["valid"] is True and abs(ok["x"] - 0.5) < 1e-9
    assert bracketed_pose_at_ns(poses, 500_000_000)["valid"] is False
    assert bracketed_pose_at_ns(poses, 2_500_000_000)["valid"] is False
    assert bracketed_pose_at_ns(poses, 1_500_000_000, max_gap_ns=250_000_000)["valid"] is False
    assert physical_error_at_ns(poses, 2_500_000_000, (0.0, 0.0))["err_m"] is None


def test_p02_p13_operational_durations_and_fleet_availability():
    od = compute_operational_durations([(0.0, "ACTIVE"), (10.0, "TERMINATED")], 0.0, 100.0)
    assert od["patrol_duration_s"] == 10.0
    assert od["durations_s"]["TERMINATED"] == 90.0
    assert od["inactive_duration_s"] == 90.0
    assert od["balance_err_s"] == 0.0
    fa = compute_fleet_patrol_availability(
        {"alpha": [(0.0, "ACTIVE"), (10.0, "TERMINATED")], "beta": [(0.0, "ACTIVE"), (20.0, "SAFE_HOLD")]},
        0.0, 30.0, dt_s=1.0,
    )
    assert fa["durations_s"][2] == 10.0
    assert fa["durations_s"][1] == 10.0
    assert fa["durations_s"][0] == 10.0


def test_p7_honest_availability_dual_projection_and_true_revisits():
    reg = {"alpha": [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]}
    # Empty/unavailable scans MUST return available=False!
    empty = evaluate_projected_lidar_and_revisits({"alpha": []}, reg)
    assert empty["available"] is False
    # Continuous 1 Hz observation of same cell over 3 s MUST NOT count as revisit with absence=10 s!
    pts = np.array([[6.0, 10.0]], dtype=np.float32)
    cont = [{"src_sim_s": float(t), "sensor_xy_yaw": [2.0, 10.0, 0.0], "tf_mode": "exact", "returns_world_xy": pts, "valid": True} for t in (1, 2, 3)]
    r_cont = evaluate_projected_lidar_and_revisits({"alpha": cont}, reg, absence_interval_s=10.0)
    assert r_cont["per_robot"]["alpha"]["revisit_count"] == 0
    # Return after 15 s absence MUST count as genuine revisit!
    rev = cont + [{"src_sim_s": 18.0, "sensor_xy_yaw": [2.0, 10.0, 0.0], "tf_mode": "exact", "returns_world_xy": pts, "valid": True}]
    r_rev = evaluate_projected_lidar_and_revisits({"alpha": rev}, reg, absence_interval_s=10.0)
    assert r_rev["per_robot"]["alpha"]["revisit_count"] > 0
    assert r_rev["per_robot"]["alpha"]["revisit_median_s"] >= 10.0
    # Dual projection detects localization-induced shift!
    shifted = [{"src_sim_s": 1.0, "sensor_xy_yaw": [7.0, 10.0, 0.0], "tf_mode": "exact", "returns_world_xy": np.array([[11.0, 10.0]], dtype=np.float32), "valid": True}]
    cmp_d = compare_dual_lidar_projections(shifted, cont[:1], reg["alpha"])
    assert cmp_d["false_placement_est_only_m2"] > 0.0


def test_p8_replay_v11_clean_and_corruption_suite(tmp_path: Path):
    clean = _make_clean_run(tmp_path)
    assert verify_async_sblp_fleet_v11(clean)["ok"] is True

    # 1. Pose timestamp reversal
    c1 = _make_clean_run(tmp_path / "c1")
    ps = [json.loads(l) for l in (c1 / "alpha_pose.jsonl").read_text().splitlines() if l.strip()]
    ps[5], ps[6] = ps[6], ps[5]
    (c1 / "alpha_pose.jsonl").write_text("\n".join(json.dumps(p) for p in ps) + "\n")
    assert any("pose_timestamp_reversal" in e for e in verify_async_sblp_fleet_v11(c1)["errors"])

    # 2. Fabricated observed area when unavailable
    c2 = _make_clean_run(tmp_path / "c2")
    s = json.loads((c2 / "summary.json").read_text())
    s["sensor_coverage_summary"]["observed_union_in_region_m2"] = 50.0
    (c2 / "summary.json").write_text(json.dumps(s))
    assert any("fabricated_observed_area" in e for e in verify_async_sblp_fleet_v11(c2)["errors"])

    # 3. Coverage > assigned area
    c3 = _make_clean_run(tmp_path / "c3")
    s = json.loads((c3 / "summary.json").read_text())
    s["sensor_coverage_summary"] = {"available": True, "observed_union_in_region_m2": 200.0, "assigned_area_m2": 100.0}
    (c3 / "summary.json").write_text(json.dumps(s))
    assert any("coverage_exceeds_assigned" in e for e in verify_async_sblp_fleet_v11(c3)["errors"])

    # 4. Terminated robot counted as active
    c4 = _make_clean_run(tmp_path / "c4")
    tr = json.loads((c4 / "alpha_trace.json").read_text())
    tr["state_timeline"] = [[0.0, "ACTIVE"], [2.0, "TERMINATED"]]
    tr["patrol_duration_s"] = 10.0
    (c4 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("terminated_counted_as_active" in e for e in verify_async_sblp_fleet_v11(c4)["errors"])

    # 5. Missing watchdog ack events
    c5 = _make_clean_run(tmp_path / "c5")
    tr = json.loads((c5 / "alpha_trace.json").read_text())
    tr["watchdog_enforced"] = True
    tr["watchdog_ack_events"] = []
    (c5 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("watchdog_enforced_missing_ack_events" in e for e in verify_async_sblp_fleet_v11(c5)["errors"])

    # 6. TERMINATING mislabeled as ACTION_TERMINATED
    c6 = _make_clean_run(tmp_path / "c6")
    tr = json.loads((c6 / "alpha_trace.json").read_text())
    tr["watchdog_enforced"] = True
    tr["watchdog_ack_events"] = [{"state": "ACTION_TERMINATED", "detail": "state=TERMINATING"}]
    (c6 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("terminating_mislabeled_as_terminated" in e for e in verify_async_sblp_fleet_v11(c6)["errors"])

    # 7. Fabricated / empty recovery progress
    c7 = _make_clean_run(tmp_path / "c7")
    evs = (c7 / "alpha_sblp_events.jsonl").read_text() + json.dumps({"event": "RECOVERY_SUCCEEDED", "detail": "disp=None"}) + "\n"
    (c7 / "alpha_sblp_events.jsonl").write_text(evs)
    assert any("invalid_recovery_progress" in e for e in verify_async_sblp_fleet_v11(c7)["errors"])

    # 8. Endpoint reference outside bounds (extrapolation)
    c8 = _make_clean_run(tmp_path / "c8")
    tr = json.loads((c8 / "alpha_trace.json").read_text())
    tr["actions"][0]["result_sim_s"] = 99.0
    (c8 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("invalid_endpoint_reference" in e for e in verify_async_sblp_fleet_v11(c8)["errors"])

    # 9. Duplicate action UUID
    c9 = _make_clean_run(tmp_path / "c9")
    tr = json.loads((c9 / "alpha_trace.json").read_text())
    tr["actions"].append({**tr["actions"][0], "wp_id": "w2"})
    (c9 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("duplicate_action_uuid" in e for e in verify_async_sblp_fleet_v11(c9)["errors"])

    # 10. Robot identity mismatch
    c10 = _make_clean_run(tmp_path / "c10")
    tr = json.loads((c10 / "alpha_trace.json").read_text())
    tr["robot_id"] = "beta"
    (c10 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("robot_id_mismatch" in e for e in verify_async_sblp_fleet_v11(c10)["errors"])

    # 11. Negative experiment duration
    c11 = _make_clean_run(tmp_path / "c11")
    s = json.loads((c11 / "summary.json").read_text())
    s["sim_duration_s"] = -5.0
    (c11 / "summary.json").write_text(json.dumps(s))
    assert any("negative_experiment_duration" in e for e in verify_async_sblp_fleet_v11(c11)["errors"])

    # 12. Missing sensor archive when required
    c12 = _make_clean_run(tmp_path / "c12")
    assert any("missing_sensor_archive" in e for e in verify_async_sblp_fleet_v11(c12, require_sensor_archive=True)["errors"])

    # 13. Missing final stop verification
    c13 = _make_clean_run(tmp_path / "c13")
    tr = json.loads((c13 / "alpha_trace.json").read_text())
    tr["final_stop_verified"] = False
    (c13 / "alpha_trace.json").write_text(json.dumps(tr))
    assert any("final_stop_not_verified" in e for e in verify_async_sblp_fleet_v11(c13)["errors"])
