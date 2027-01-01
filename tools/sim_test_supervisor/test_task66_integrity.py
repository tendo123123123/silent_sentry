"""Task 66 P8 — Unit tests covering all 11 required measurement-integrity scenarios."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from task66_measurement_checks import (
    REQUIRED_WHEELS,
    audit_imu_streams_separate,
    audit_wheel_channels,
    compute_gate_active_physical_distance,
    detect_pause_and_reset,
    imu_payload_fingerprint,
    validate_motion_fixture,
    verify_terminal_rest_strict,
)


def _imu_rec(topic: str, kind: str, stamp_ns: int, gid: str, ax: float = 0.0) -> dict:
    la = (ax, 0.0, 9.81)
    av = (0.0, 0.0, 0.01)
    ori = (0.0, 0.0, 0.0, 1.0)
    return {
        "topic": topic,
        "stream_kind": kind,
        "stamp_ns": stamp_ns,
        "gid": gid,
        "fp": imu_payload_fingerprint(stamp_ns, la, av, ori),
    }


def test_01_duplicate_raw_and_filtered_imu_separation() -> None:
    recs = [
        _imu_rec("/beta/imu", "raw", 1_000_000_000, "g1"),
        _imu_rec("/beta/imu/data_filtered", "filtered", 1_000_000_000, "g2"),
        _imu_rec("/beta/imu", "raw", 1_010_000_000, "g1"),
        _imu_rec("/beta/imu/data_filtered", "filtered", 1_010_000_000, "g2"),
    ]
    res = audit_imu_streams_separate(recs)
    assert "raw:/beta/imu" in res and "filtered:/beta/imu/data_filtered" in res
    assert res["raw:/beta/imu"]["dup_msgs"] == 0
    assert res["filtered:/beta/imu/data_filtered"]["dup_msgs"] == 0


def test_02_conflicting_same_stamp_payloads() -> None:
    recs = [
        _imu_rec("/beta/imu", "raw", 2_000_000_000, "g1", ax=0.0),
        _imu_rec("/beta/imu", "raw", 2_000_000_000, "g2", ax=0.5),
        _imu_rec("/beta/imu", "raw", 2_010_000_000, "g1", ax=0.0),
        _imu_rec("/beta/imu", "raw", 2_010_000_000, "g1", ax=0.0),
    ]
    r = audit_imu_streams_separate(recs)["raw:/beta/imu"]
    assert r["dup_groups"] == 2
    assert r["dup_conflicting"] == 1
    assert r["dup_identical"] == 1


def test_03_timestamp_reversals_intra_and_cross_gid() -> None:
    recs = [
        _imu_rec("/beta/imu", "raw", 10_000_000_000, "g1"),
        _imu_rec("/beta/imu", "raw", 9_990_000_000, "g2"),   # cross-GID reversal
        _imu_rec("/beta/imu", "raw", 10_020_000_000, "g1"),
        _imu_rec("/beta/imu", "raw", 10_010_000_000, "g1"),  # intra-GID reversal
    ]
    r = audit_imu_streams_separate(recs)["raw:/beta/imu"]
    assert r["revs_total"] == 2
    assert r["revs_cross_gid"] == 1
    assert r["revs_intra_gid"] == 1


def test_04_missing_wheel_channels() -> None:
    names_missing_fr = [w for w in REQUIRED_WHEELS if w != "base_front_right_wheel_joint"]
    samples = [
        {"sim_s": 0.0, "names": names_missing_fr, "positions": [0.0, 0.0, 0.0], "velocities": [1.0, 1.0, 1.0]},
        {"sim_s": 0.5, "names": names_missing_fr, "positions": [0.5, 0.5, 0.5], "velocities": [1.0, 1.0, 1.0]},
    ]
    res = audit_wheel_channels(samples)
    assert res["valid"] is False
    assert res["reason"] == "missing_channel"
    assert res["wheels"]["base_front_right_wheel_joint"]["valid"] is False


def test_05_swapped_joint_ordering() -> None:
    rev_names = list(reversed(REQUIRED_WHEELS))
    samples = [
        {"sim_s": 0.0, "names": rev_names, "positions": [0.0, 0.0, 0.0, 0.0], "velocities": [2.0, 1.8, 1.2, 1.0]},
        {"sim_s": 0.5, "names": rev_names, "positions": [1.0, 0.9, 0.6, 0.5], "velocities": [2.0, 1.8, 1.2, 1.0]},
    ]
    res = audit_wheel_channels(samples)
    assert res["valid"] is True
    assert res["wheels"]["base_front_left_wheel_joint"]["signed_int_rad"] == pytest.approx(0.5)
    assert res["wheels"]["base_back_right_wheel_joint"]["signed_int_rad"] == pytest.approx(1.0)


def test_06_frozen_wheel_measurements() -> None:
    samples = [
        {"sim_s": 0.0, "names": list(REQUIRED_WHEELS), "positions": [0.0, 0.0, 0.0, 0.0], "velocities": [1.0, 0.0, 1.0, 1.0]},
        {"sim_s": 0.5, "names": list(REQUIRED_WHEELS), "positions": [0.5, 0.0, 0.5, 0.5], "velocities": [1.0, 0.0, 1.0, 1.0]},
        {"sim_s": 1.0, "names": list(REQUIRED_WHEELS), "positions": [1.0, 0.0, 1.0, 1.0], "velocities": [1.0, 0.0, 1.0, 1.0]},
    ]
    res = audit_wheel_channels(samples)
    assert res["valid"] is False
    assert res["reason"] == "frozen_wheel"
    assert res["wheels"]["base_front_right_wheel_joint"]["frozen"] is True


def test_07_healthy_turn_fixture_validity() -> None:
    ok_l = validate_motion_fixture("gentle_left", 1.5, 1.4, 0.25, expected_turn_sign=+1)
    bad_dir = validate_motion_fixture("gentle_left", 1.5, 1.4, -0.25, expected_turn_sign=+1)
    bad_yaw = validate_motion_fixture("gentle_right", 1.5, 1.4, -0.02, expected_turn_sign=-1)
    assert ok_l["valid"] is True
    assert bad_dir["classification"] == "WRONG_YAW_DIRECTION"
    assert bad_yaw["classification"] == "INSUFFICIENT_PHYSICAL_YAW_CHANGE"


def test_08_insufficient_physical_movement() -> None:
    res = validate_motion_fixture("straight", gt_path_m=0.012, gt_net_disp_m=0.011, gt_yaw_signed_rad=0.002)
    assert res["valid"] is False
    assert res["classification"] == "INSUFFICIENT_PHYSICAL_MOVEMENT"


def test_09_gate_active_interval_accounting() -> None:
    gt = [(0.0, 0.0, 0.0), (0.2, 0.5, 0.0), (0.4, 1.0, 0.0), (0.6, 1.02, 0.0), (0.8, 1.04, 0.0)]
    res = compute_gate_active_physical_distance(gt, [(0.4, 0.8)])
    assert res["active_physical_m"] == pytest.approx(0.04, abs=1e-6)
    assert res["active_duration_s"] == pytest.approx(0.4, abs=1e-6)
    assert res["n_matched_steps"] == 2


def test_10_simulator_pause_and_reset() -> None:
    seq = [10.0, 10.1, 10.2, 10.2, 10.2, 10.2, 10.3, 0.1, 0.2]
    res = detect_pause_and_reset(seq)
    assert res["pause_events"] == 1
    assert res["clock_resets"] == 1
    assert res["clean"] is False


def test_11_insufficient_rest_evidence() -> None:
    # Pose has 0.4 s rest; wheels cover 1.5 s -> jointly supported only 0.4 s (< 1.0 s)
    poses = [(0.0 + 0.1 * i, 0.0, 0.0) for i in range(5)]
    wheels = [(-1.0 + 0.1 * i, 0.0, 0.0, 0.0, 0.0) for i in range(15)]
    res = verify_terminal_rest_strict(poses, wheels, min_rest_s=1.0)
    assert res["verified"] is False
    assert res["status"] == "INSUFFICIENT_REST_DURATION"
    # Jointly supported 1.4 s rest passes
    poses_ok = [(0.0 + 0.1 * i, 0.0, 0.0) for i in range(15)]
    wheels_ok = [(0.0 + 0.1 * i, 0.0, 0.0, 0.0, 0.0) for i in range(15)]
    res_ok = verify_terminal_rest_strict(poses_ok, wheels_ok, min_rest_s=1.0)
    assert res_ok["verified"] is True
    assert res_ok["status"] == "VERIFIED_REST"
