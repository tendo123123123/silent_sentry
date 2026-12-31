#!/usr/bin/env python3
"""Task 60 P1: Positive controls and 32 deliberate corruption tests for
Measurement v5 (task60_measurement.py) and Replay v19 (task60_replay_v19.py).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_measurement import (  # noqa: E402
    classify_counter_value,
    clip_scans_to_window_ns,
    compute_inter_robot_min_clearance,
    compute_safe_hold_breakdown,
    dedup_pose_records_ns,
    min_and_end_phys_err_ns,
    split_action_windows,
    validate_npz_sensor_archive,
    verify_physical_stop_from_raw,
)
from task60_replay_v19 import verify_session_v19  # noqa: E402


def _write_valid_npz(path: Path, n: int = 3) -> None:
    rxy = np.zeros((n * 2, 2), dtype=np.float32)
    offs = np.arange(0, n * 2 + 1, 2, dtype=np.int64)
    stamps = np.array([10.0 + i for i in range(n)], dtype=np.float64)
    poses = np.zeros((n, 3), dtype=np.float64)
    modes = np.array(["exact"] * n)
    valid = np.ones(n, dtype=bool)
    np.savez(path, returns_xy=rxy, offsets=offs, stamps=stamps, sensor_xy_yaw=poses, tf_modes=modes, valid=valid)


def _write_valid_poses(path: Path, t0: float = 0.0, t1: float = 30.0, x_fn=lambda t: 0.0) -> None:
    lines = []
    for k in range(int((t1 - t0) * 10) + 1):
        t = t0 + 0.1 * k
        lines.append(json.dumps({
            "stamp_ns": int(round(t * 1e9)), "src_sim_s": t,
            "x": float(x_fn(t)), "y": 0.0, "yaw": 0.0,
        }))
    path.write_text("\n".join(lines) + "\n")


def _make_valid_session(d: Path, *, ta: bool = True, len_cond: bool = True, with_sensor: bool = True, with_pose: bool = True) -> None:
    d.mkdir(parents=True, exist_ok=True)
    sm = {
        "expected_robots": ["alpha"],
        "runtime_params": {
            "enable_terrain_aware_sblp": ta,
            "t60_cfg": {"risk_lambda": 4.0, "uniform_mix": 0.10, "len_cond": len_cond},
        },
    }
    (d / "summary.json").write_text(json.dumps(sm))
    probs = [0.5, 0.5]
    if len_cond:
        e1 = math.exp(-4.0 * 0.0) * (1.0 + 0.015 * 10.0)
        e2 = math.exp(-4.0 * 0.2) * (1.0 + 0.015 * 20.0)
    else:
        e1 = math.exp(-4.0 * 0.0)
        e2 = math.exp(-4.0 * 0.2)
    z = e1 + e2
    probs = [round(0.9 * (e1 / z) + 0.05, 8), round(0.9 * (e2 / z) + 0.05, 8)]
    if with_pose:
        _write_valid_poses(d / "alpha_pose.jsonl", 0.0, 25.0, lambda t: min(t, 10.0))
    if with_sensor:
        _write_valid_npz(d / "alpha_lidar_scans.npz", 3)
    src = "ta_levy_flight" if ta else "levy_flight"
    tr = {
        "final_stop_verified": True,
        "final_stop_request_sim_s": 15.0,
        "final_verified_stop_sim_s": 18.0,
        "wheel_mag_hist": [[16.0, 0.0], [18.0, 0.0], [20.0, 0.0], [22.0, 0.0], [23.5, 0.0], [24.5, 0.0], [25.0, 0.0]],
        "actions": [{
            "wp_id": "w1", "action_uuid": "uuid-1", "source": src,
            "status": "SUCCEEDED", "goal_xy": [10.0, 0.0],
            "dispatch_sim_s": 1.0, "accept_sim_s": 1.0, "result_sim_s": 10.0,
            "phys_err_m": 0.0, "min_phys_err_m": 0.0,
        }],
    }
    (d / "alpha_trace.json").write_text(json.dumps(tr))
    evs = []
    if ta:
        evs.append({
            "event": "TA_CANDIDATE_SELECTED", "wp_id": "w1", "action_uuid": "uuid-1", "goal_xy": [10.0, 0.0],
            "ta_audit": {
                "pool_eligible": 2, "draws_used": 2, "risk_lambda": 4.0, "uniform_mix": 0.10,
                "u_sel": 0.1, "selected_draw_i": 1, "selected_prob": probs[0], "probs": probs,
                "proposals": [
                    {"i": 1, "l": 10.0, "turn": 0.0, "xy": [10.0, 0.0], "eligible": True, "reason": "ok", "risk": 0.1},
                    {"i": 2, "l": 20.0, "turn": 0.1, "xy": [20.0, 2.0], "eligible": True, "reason": "ok", "risk": 0.3},
                ],
            },
        })
    evs.append({"event": "ACTION_RESULT", "action_uuid": "uuid-1", "status": "SUCCEEDED"})
    (d / "alpha_sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")


# ── Positive controls ───────────────────────────────────────────────────────
def test_pos_01_valid_ta_session_passes_all_strict_gates(tmp_path: Path):
    _make_valid_session(tmp_path, ta=True, len_cond=True)
    r = verify_session_v19(tmp_path, require_sensor=True, require_raw_pose=True, require_stop_recompute=True)
    assert r["ok"], r["errors"]
    assert r["counts"]["expected_ta"] == 1 and r["counts"]["audited_ta"] == 1


def test_pos_02_valid_baseline_session_passes_all_strict_gates(tmp_path: Path):
    _make_valid_session(tmp_path, ta=False, len_cond=False)
    r = verify_session_v19(tmp_path, require_sensor=True, require_raw_pose=True, require_stop_recompute=True)
    assert r["ok"], r["errors"]
    assert r["counts"]["expected_baseline"] == 1


def test_pos_03_valid_plain_softmax_ta(tmp_path: Path):
    _make_valid_session(tmp_path, ta=True, len_cond=False)
    r = verify_session_v19(tmp_path, require_sensor=True, require_raw_pose=True, require_stop_recompute=True)
    assert r["ok"], r["errors"]


# ── 32 deliberate corruption tests ──────────────────────────────────────────
def _corrupt(tmp_path: Path, mutate, **kwargs):
    _make_valid_session(tmp_path, **kwargs.pop("mk", {}))
    mutate(tmp_path)
    return verify_session_v19(tmp_path, **kwargs)


def _patch_json(p: Path, fn) -> None:
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def test_c01_missing_summary(tmp_path): assert not _corrupt(tmp_path, lambda d: (d / "summary.json").unlink())["ok"]
def test_c02_corrupt_summary(tmp_path): assert not _corrupt(tmp_path, lambda d: (d / "summary.json").write_text("{bad"))["ok"]
def test_c03_empty_expected_robots(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x.update({"expected_robots": []})))["ok"]
def test_c04_nonbool_ta_flag(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x["runtime_params"].update({"enable_terrain_aware_sblp": "true"})))["ok"]
def test_c05_missing_effective_ta_cfg(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x["runtime_params"].pop("t60_cfg")))["ok"]
def test_c06_missing_risk_lambda(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x["runtime_params"]["t60_cfg"].pop("risk_lambda")))["ok"]
def test_c07_missing_uniform_mix(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x["runtime_params"]["t60_cfg"].pop("uniform_mix")))["ok"]
def test_c08_nonbool_len_cond(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x["runtime_params"]["t60_cfg"].update({"len_cond": 1})))["ok"]
def test_c09_empty_baseline_actions(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x.update({"actions": []})), mk={"ta": False})["ok"]
def test_c10_empty_events_jsonl(tmp_path): assert not _corrupt(tmp_path, lambda d: (d / "alpha_sblp_events.jsonl").write_text(""))["ok"]
def test_c11_zero_byte_npz_rejected(tmp_path): assert not _corrupt(tmp_path, lambda d: (d / "alpha_lidar_scans.npz").write_bytes(b""), require_sensor=True)["ok"]
def test_c12_corrupt_npz_rejected(tmp_path): assert not _corrupt(tmp_path, lambda d: (d / "alpha_lidar_scans.npz").write_bytes(b"notanpz"), require_sensor=True)["ok"]
def test_c13_missing_npz_key(tmp_path): assert not _corrupt(tmp_path, lambda d: np.savez(d / "alpha_lidar_scans.npz", stamps=np.array([1.0])), require_sensor=True)["ok"]
def test_c14_non_monotonic_npz_offsets(tmp_path): assert not _corrupt(tmp_path, lambda d: np.savez(d / "alpha_lidar_scans.npz", returns_xy=np.zeros((2, 2)), offsets=np.array([0, 2, 1, 2]), stamps=np.array([1., 2., 3.]), sensor_xy_yaw=np.zeros((3, 3)), tf_modes=np.array(["a", "a", "a"]), valid=np.ones(3, bool)), require_sensor=True)["ok"]
def test_c15_zero_valid_npz_scans(tmp_path): assert not _corrupt(tmp_path, lambda d: np.savez(d / "alpha_lidar_scans.npz", returns_xy=np.zeros((2, 2)), offsets=np.array([0, 1, 2]), stamps=np.array([1., 2.]), sensor_xy_yaw=np.zeros((2, 3)), tf_modes=np.array(["a", "a"]), valid=np.zeros(2, bool)), require_sensor=True)["ok"]
def test_c16_stop_str_false(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x.update({"final_stop_verified": "false"})))["ok"]
def test_c17_stop_int_one(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x.update({"final_stop_verified": 1})))["ok"]
def test_c18_stop_false_bool(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x.update({"final_stop_verified": False})))["ok"]
def test_c19_missing_stop_timestamps(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x.pop("final_stop_request_sim_s")), require_stop_recompute=True)["ok"]
def test_c20_moving_after_stop_rejected(tmp_path): assert not _corrupt(tmp_path, lambda d: _write_valid_poses(d / "alpha_pose.jsonl", 0.0, 25.0, lambda t: t), require_stop_recompute=True)["ok"]
def test_c21_missing_pose_when_required(tmp_path): assert not _corrupt(tmp_path, lambda d: (d / "alpha_pose.jsonl").unlink(), require_raw_pose=True)["ok"]
def test_c22_status_unresolved_rejected(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x["actions"][0].update({"status": "UNRESOLVED"})))["ok"]
def test_c23_status_mismatch_event(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x["actions"][0].update({"status": "ABORTED"})))["ok"]
def test_c24_missing_uuid(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x["actions"][0].pop("action_uuid")))["ok"]
def test_c25_duplicate_wp_id(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x["actions"].append(dict(x["actions"][0], action_uuid="uuid-2"))))["ok"]
def test_c26_negative_phys_err(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x["actions"][0].update({"phys_err_m": -0.5})))["ok"]
def test_c27_phys_err_recompute_mismatch(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "alpha_trace.json", lambda x: x["actions"][0].update({"phys_err_m": 9.9})), require_raw_pose=True)["ok"]
def test_c28_ta_goal_xy_mismatch(tmp_path):
    def _mut(d: Path) -> None:
        evs = [json.loads(l) for l in (d / "alpha_sblp_events.jsonl").read_text().splitlines() if l.strip()]
        evs[0]["goal_xy"] = [99.0, 99.0]
        (d / "alpha_sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not _corrupt(tmp_path, _mut)["ok"]
def test_c29_zero_based_draw_ids(tmp_path):
    def _mut(d: Path) -> None:
        evs = [json.loads(l) for l in (d / "alpha_sblp_events.jsonl").read_text().splitlines() if l.strip()]
        for k, pr in enumerate(evs[0]["ta_audit"]["proposals"]):
            pr["i"] = k
        (d / "alpha_sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not _corrupt(tmp_path, _mut)["ok"]
def test_c30_wrong_prob_formula(tmp_path):
    def _mut(d: Path) -> None:
        evs = [json.loads(l) for l in (d / "alpha_sblp_events.jsonl").read_text().splitlines() if l.strip()]
        evs[0]["ta_audit"]["probs"] = [0.1, 0.9]
        (d / "alpha_sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not _corrupt(tmp_path, _mut)["ok"]
def test_c31_wrong_len_cond_cfg(tmp_path): assert not _corrupt(tmp_path, lambda d: _patch_json(d / "summary.json", lambda x: x["runtime_params"]["t60_cfg"].update({"len_cond": False})))["ok"]
def test_c32_missing_ta_event_for_dispatch(tmp_path):
    def _mut(d: Path) -> None:
        evs = [json.loads(l) for l in (d / "alpha_sblp_events.jsonl").read_text().splitlines() if l.strip()]
        (d / "alpha_sblp_events.jsonl").write_text(json.dumps(evs[-1]) + "\n")
    assert not _corrupt(tmp_path, _mut)["ok"]


# ── Measurement v5 unit checks ──────────────────────────────────────────────
def test_m5_endpoint_interpolation_fixes_p06():
    dp, ds = dedup_pose_records_ns([
        {"stamp_ns": 0, "x": 0.0, "y": 0.0},
        {"stamp_ns": 100_000_000, "x": 1.0, "y": 0.0},
        {"stamp_ns": 200_000_000, "x": 2.0, "y": 0.0},
    ])
    res = min_and_end_phys_err_ns(dp, ds, 0, 150_000_000, 1.5, 0.0)
    assert res["valid"] and res["end_phys_err_m"] == 0.0 and res["min_phys_err_m"] == 0.0


def test_m5_counter_classification_never_coerces_missing_to_zero():
    assert classify_counter_value(0, diag_available=False)["status"] == "MISSING_TELEMETRY"
    assert classify_counter_value(None, diag_available=True)["status"] == "INCOMPLETE_DIAG"
    assert classify_counter_value(0, diag_available=True) == {"value": 0, "status": "VERIFIED_ZERO"}
    assert classify_counter_value(3, diag_available=True) == {"value": 3, "status": "VERIFIED_NONZERO"}


def test_m5_window_clipping_and_safe_hold_breakdown():
    scans = [{"stamp_ns": 5}, {"stamp_ns": 10}, {"stamp_ns": 15}, {"stamp_ns": 25}]
    assert [s["stamp_ns"] for s in clip_scans_to_window_ns(scans, 10, 20)] == [10, 15]
    sw = split_action_windows([
        {"dispatch_sim_s": 5.0, "result_sim_s": 12.0},
        {"dispatch_sim_s": 12.0, "result_sim_s": 25.0},
    ], 10.0, 20.0)
    assert len(sw["dispatch_in_window"]) == 1 and len(sw["result_in_window"]) == 1 and len(sw["both_in_window"]) == 0
    sh = compute_safe_hold_breakdown([(0.0, "ACTIVE"), (9.0, "SAFE_HOLD"), (12.0, "TERMINATED")], 0.0, 9.0)
    assert sh["entries_total"] == 1 and sh["duration_in_window_s"] == 0.0 and sh["terminal_hold_at_window_end"]
    dp, ds = dedup_pose_records_ns([{"stamp_ns": 0, "x": 0.0, "y": 0.0}, {"stamp_ns": 10**9, "x": 0.0, "y": 0.0}])
    dp2, ds2 = dedup_pose_records_ns([{"stamp_ns": 0, "x": 10.0, "y": 0.0}, {"stamp_ns": 10**9, "x": 10.0, "y": 0.0}])
    cl = compute_inter_robot_min_clearance({"a": (dp, ds), "b": (dp2, ds2)}, 0, 10**9)
    assert cl["available"] and cl["min_center_dist_m"] == 10.0
    assert not validate_npz_sensor_archive(Path("/nonexistent.npz"))["ok"]
    assert not verify_physical_stop_from_raw(dp, ds, 0, [])["verified"]
