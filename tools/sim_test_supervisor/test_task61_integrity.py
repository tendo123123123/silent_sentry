"""Task 61 P1/P4 tests: Immutable recordings + Replay v20 positive controls & 14 deliberate corruptions."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task61_immutable_recording import analyze_and_derive_pose_records, sha256_file, write_immutable_npz_scans  # noqa: E402
from task61_replay_v20 import verify_session_v20  # noqa: E402


def _make_clean_session(tmp_path: Path) -> Path:
    rd = tmp_path / "sess"
    rd.mkdir(parents=True)
    # Poses from t=10.0 to t=30.0 at 10 Hz
    poses = [
        {"stamp_ns": int(round((10.0 + i * 0.1) * 1e9)), "x": 1.0, "y": 2.0, "yaw": 0.0}
        for i in range(201)
    ]
    (rd / "alpha_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in poses))
    # Immutable NPZ in acquisition order
    rxy = np.array([[1.0, 2.0], [1.5, 2.5]], dtype=np.float32)
    offs = np.array([0, 1, 2], dtype=np.int64)
    st_ns = np.array([12_000_000_000, 15_000_000_000], dtype=np.int64)
    write_immutable_npz_scans(
        rd / "alpha_lidar_scans.npz",
        returns_xy=rxy, offsets=offs, stamps_ns=st_ns,
        sensor_xy_yaw=np.array([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0]], dtype=np.float64),
        tf_modes=np.array(["exact", "exact"]),
        valid=np.array([True, True], dtype=bool),
    )
    (rd / "summary.json").write_text(json.dumps({
        "expected_robots": ["alpha"],
        "mission_window_ns": {"mission_start_ns": 10_000_000_000, "mission_end_ns": 20_000_000_000},
        "projected_lidar_coverage": {"region_area_m2": 1000.0},
    }))
    (rd / "alpha_sblp_events.jsonl").write_text(json.dumps({"event": "SUCCEEDED", "wp_id": "w001", "action_uuid": "u1"}) + "\n")
    wh = [[10.0 + i * 0.1, 0.0] for i in range(201)]
    tr = {
        "final_stop_verified": True,
        "final_stop_request_sim_s": 20.0,
        "wheel_mag_hist": wh,
        "actions": [{
            "wp_id": "w001", "action_uuid": "u1", "status": "SUCCEEDED",
            "goal_xy": [1.0, 2.0], "dispatch_sim_s": 11.0, "accept_sim_s": 11.1, "result_sim_s": 15.0,
            "phys_err_m": 0.0, "min_phys_err_m": 0.0,
        }],
        "tf_provenance": [
            {"requested_sim_s": 12.0, "mode": "exact", "x": 1.0, "y": 2.0},
            {"requested_sim_s": 15.0, "mode": "exact", "x": 1.0, "y": 2.0},
        ],
    }
    (rd / "alpha_trace.json").write_text(json.dumps(tr))
    return rd


def test_immutable_recording_preserves_raw_and_refuses_overwrite(tmp_path: Path):
    p = tmp_path / "raw_pose.jsonl"
    raw = [
        {"stamp_ns": 2_000_000_000, "x": 1.0, "y": 0.0},
        {"stamp_ns": 1_000_000_000, "x": 0.0, "y": 0.0},
        {"stamp_ns": 2_000_000_000, "x": 1.0, "y": 0.0},
        {"stamp_ns": None, "x": 1.0, "y": 0.0},
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in raw))
    sha_before = sha256_file(p)
    res = analyze_and_derive_pose_records(p, derived_dir=tmp_path / "derived")
    assert sha256_file(p) == sha_before  # NEVER mutates raw!
    assert res["original_count"] == 4
    assert res["reversed_timestamps"] == 1
    assert res["missing_timestamps"] == 1
    assert res["sorted_count"] == 3
    assert res["dedup_count"] == 2
    assert res["duplicate_timestamps"] == 1

    npzp = tmp_path / "raw.npz"
    write_immutable_npz_scans(
        npzp,
        returns_xy=np.zeros((2, 2), dtype=np.float32), offsets=np.array([0, 1, 2]),
        stamps_ns=np.array([2_000_000_000, 1_000_000_000], dtype=np.int64),
        sensor_xy_yaw=np.zeros((2, 3)), tf_modes=np.array(["exact", "exact"]), valid=np.array([True, True]),
    )
    with pytest.raises(FileExistsError):
        write_immutable_npz_scans(
            npzp,
            returns_xy=np.zeros((2, 2), dtype=np.float32), offsets=np.array([0, 1, 2]),
            stamps_ns=np.array([2_000_000_000, 1_000_000_000], dtype=np.int64),
            sensor_xy_yaw=np.zeros((2, 3)), tf_modes=np.array(["exact", "exact"]), valid=np.array([True, True]),
        )


def test_v20_positive_control_passes(tmp_path: Path):
    rd = _make_clean_session(tmp_path)
    res = verify_session_v20(rd)
    assert res["overall_verdict"] == "PASS", res
    assert res["ok"] is True


def test_v20_partial_on_fallback_tf_never_unqualified_pass(tmp_path: Path):
    rd = _make_clean_session(tmp_path)
    tr = json.loads((rd / "alpha_trace.json").read_text())
    tr["tf_provenance"][0]["mode"] = "fallback"
    (rd / "alpha_trace.json").write_text(json.dumps(tr))
    res = verify_session_v20(rd)
    assert res["overall_verdict"] == "PARTIAL"
    assert res["ok"] is False
    assert res["domains"]["localization_measurement_availability"]["status"] == "PARTIAL"


def _corrupt(tmp_path: Path, kind: str) -> Path:
    rd = _make_clean_session(tmp_path)
    tp = rd / "alpha_trace.json"
    pp = rd / "alpha_pose.jsonl"
    sp = rd / "summary.json"
    tr = json.loads(tp.read_text())
    summ = json.loads(sp.read_text())
    if kind == "missing_wheel":
        tr["wheel_mag_hist"] = []
    elif kind == "removed_pose_interval":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if not (13_000_000_000 <= r["stamp_ns"] <= 17_000_000_000)]
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif kind == "reversed_ts":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        rows[5], rows[6] = rows[6], rows[5]
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif kind == "duplicate_ts":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        rows[6]["stamp_ns"] = rows[5]["stamp_ns"]
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif kind == "corrupt_endpoint_dist":
        tr["actions"][0]["phys_err_m"] = 9.9
    elif kind == "missing_result_ts":
        tr["actions"][0]["result_sim_s"] = None
    elif kind == "missing_uuid":
        tr["actions"][0]["action_uuid"] = ""
    elif kind == "wrong_mission_bounds":
        summ["mission_window_ns"] = {"mission_start_ns": 20_000_000_000, "mission_end_ns": 10_000_000_000}
    elif kind == "modified_raw_npz":
        npzp = rd / "alpha_lidar_scans.npz"
        npzp.write_bytes(npzp.read_bytes() + b"\x00")
    elif kind == "invalid_loc_meta":
        tr["tf_provenance"][0]["mode"] = "bogus_mode"
    elif kind == "falsified_stop_bool":
        tr["final_stop_verified"] = "true"
    elif kind == "nonfinite_pos":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        rows[10]["x"] = math.nan
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif kind == "missing_trace":
        tp.unlink()
        return rd
    elif kind == "invalid_cov_denom":
        summ["projected_lidar_coverage"]["region_area_m2"] = 0.0
    tp.write_text(json.dumps(tr))
    sp.write_text(json.dumps(summ))
    return rd


@pytest.mark.parametrize(
    "kind",
    [
        "missing_wheel", "removed_pose_interval", "reversed_ts", "duplicate_ts",
        "corrupt_endpoint_dist", "missing_result_ts", "missing_uuid", "wrong_mission_bounds",
        "modified_raw_npz", "invalid_loc_meta", "falsified_stop_bool", "nonfinite_pos",
        "missing_trace", "invalid_cov_denom",
    ],
)
def test_v20_rejects_all_14_deliberate_corruptions(tmp_path: Path, kind: str):
    rd = _corrupt(tmp_path, kind)
    res = verify_session_v20(rd)
    assert res["overall_verdict"] == "FAIL", f"{kind} was not rejected: {res}"
    assert res["ok"] is False
