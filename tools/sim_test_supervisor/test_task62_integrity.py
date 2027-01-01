"""Task 62 P0/P1/P2/P5 tests: All 7 Replay v20 counterexamples + P0.2-P0.8 regressions."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
import test_task61_integrity as t61t  # noqa: E402
from task62_measurement import (  # noqa: E402
    classify_motion_strict,
    classify_target_role,
    evaluate_physical_rest_strict,
    parse_gz_world_stats,
)
from task62_replay_v21 import verify_session_v21  # noqa: E402


def _clean_v21(tmp_path: Path) -> Path:
    rd = t61t._make_clean_session(tmp_path)
    # Add explicit returned_sim_s matching requested_sim_s on exact TF entries
    tr = json.loads((rd / "alpha_trace.json").read_text())
    for x in tr["tf_provenance"]:
        x["returned_sim_s"] = x["requested_sim_s"]
    (rd / "alpha_trace.json").write_text(json.dumps(tr))
    return rd


def test_v21_positive_control_passes(tmp_path: Path):
    res = verify_session_v21(_clean_v21(tmp_path))
    assert res["overall_verdict"] == "PASS", res
    assert res["ok"] is True


def test_p02_out_and_back_excursion_caught():
    dp = [{"stamp_ns": int((20.0 + i * 0.1) * 1e9), "x": (1.0 if 10 <= i <= 30 else 0.0), "y": 0.0, "yaw": 0.0} for i in range(60)]
    ds = [p["stamp_ns"] for p in dp]
    wh = [[20.0 + i * 0.1, 0.0] for i in range(60)]
    res = evaluate_physical_rest_strict(dp, ds, 20_000_000_000, wh)
    assert not res["verified"]
    assert res["max_exc_m"] == pytest.approx(1.0)
    assert res["net_disp_m"] == pytest.approx(0.0)


def test_p04_strict_gz_stats_parser():
    txt = """
sim_time {
  sec: 363554
  nsec: 660000000
}
real_time {
  sec: 410000
  nsec: 123456789
}
iterations: 36355466
step_size {
  nsec: 10000000
}
"""
    p = parse_gz_world_stats(txt)
    assert p["ok"] is True
    assert p["sim_sec"] == 363554
    assert p["sim_nsec"] == 660_000_000
    assert p["sim_ns"] == 363554_660_000_000
    assert p["iterations"] == 36355466
    assert p["step_size_ns"] == 10_000_000


def test_p06_missing_bracket_returns_unknown_not_stationary():
    dp = [{"stamp_ns": 10_000_000_000, "x": 0.0, "y": 0.0}]
    ds = [10_000_000_000]
    assert classify_motion_strict(dp, ds, 10_000_000_000)["state"] == "UNKNOWN"
    # Large internal gap also returns UNKNOWN
    dp2 = [{"stamp_ns": 10_000_000_000, "x": 0.0, "y": 0.0}, {"stamp_ns": 20_000_000_000, "x": 0.0, "y": 0.0}]
    assert classify_motion_strict(dp2, [10_000_000_000, 20_000_000_000], 11_000_000_000)["state"] == "UNKNOWN"


def test_p08_deterministic_roles():
    assert classify_target_role("J2_t60_a3", "alpha") == "high_error"
    assert classify_target_role("J1_t60_a3", "beta") == "control"
    assert classify_target_role("J3_baseline", "gamma") == "control"
    assert classify_target_role("J1_baseline", "alpha") == "other"


@pytest.mark.parametrize(
    "case",
    [
        "ce1_empty_events",
        "ce2_status_mismatch",
        "ce3_uuid_mismatch",
        "ce4_negative_min_err",
        "ce5_tf_ts_mismatch",
        "ce6_single_wheel_sample",
        "ce7_two_rad_yaw",
        "short_window",
        "missing_mid_pose",
        "nonfinite_tf",
        "contradictory_mission_ts",
        "missing_robot_trace",
        "reordered_pose",
        "wrong_role_label",
        "p03b_single_wheel_30s",
        "p04a_term_event_wp_w999",
        "p04b_dispatched_no_terminal",
        "p04c_pose_wheel_no_overlap",
        "p04d_missing_yaw_every_pose",
        "p04e_late_yaw_28_30s",
    ],
)
def test_v21_rejects_all_counterexamples_and_corruptions(tmp_path: Path, case: str):
    rd = _clean_v21(tmp_path)
    tp, ep, pp, sp = rd / "alpha_trace.json", rd / "alpha_sblp_events.jsonl", rd / "alpha_pose.jsonl", rd / "summary.json"
    tr, summ = json.loads(tp.read_text()), json.loads(sp.read_text())
    if case == "ce1_empty_events":
        ep.write_text("")
    elif case == "ce2_status_mismatch":
        ep.write_text(json.dumps({"event": "ABORTED", "wp_id": "w001", "action_uuid": "u1"}) + "\n")
    elif case == "ce3_uuid_mismatch":
        ep.write_text(json.dumps({"event": "SUCCEEDED", "wp_id": "w001", "action_uuid": "WRONG"}) + "\n")
    elif case == "ce4_negative_min_err":
        tr["actions"][0]["min_phys_err_m"] = -10.0
    elif case == "ce5_tf_ts_mismatch":
        tr["tf_provenance"][0]["returned_sim_s"] = 999.0
    elif case == "ce6_single_wheel_sample":
        tr["wheel_mag_hist"] = [[20.0, 0.0]]
    elif case == "ce7_two_rad_yaw":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        for r in rows:
            if r["stamp_ns"] >= 20_000_000_000:
                r["yaw"] = min(2.0, (r["stamp_ns"] * 1e-9 - 20.0) * 2.0)
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif case == "short_window":
        tr["wheel_mag_hist"] = [[20.0, 0.0], [20.1, 0.0], [20.2, 0.0]]
    elif case == "missing_mid_pose":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if not (13_000_000_000 <= r["stamp_ns"] <= 17_000_000_000)]
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif case == "nonfinite_tf":
        tr["tf_provenance"][0]["x"] = math.nan
    elif case == "contradictory_mission_ts":
        summ["mission_window_ns"] = {"mission_start_ns": 25_000_000_000, "mission_end_ns": 10_000_000_000}
    elif case == "missing_robot_trace":
        tp.unlink()
        res = verify_session_v21(rd)
        assert res["overall_verdict"] == "FAIL"
        return
    elif case == "reordered_pose":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        rows[5], rows[6] = rows[6], rows[5]
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif case == "wrong_role_label":
        rd2 = rd.parent / "J2_t60_a3"
        rd.rename(rd2)
        summ["robot_roles"] = {"alpha": "control"}
        (rd2 / "summary.json").write_text(json.dumps(summ))
        (rd2 / "alpha_trace.json").write_text(json.dumps(tr))
        res = verify_session_v21(rd2)
        assert res["overall_verdict"] == "FAIL"
        return
    elif case == "p03b_single_wheel_30s":
        tr["wheel_mag_hist"] = [[30.0, 0.0]]
    elif case == "p04a_term_event_wp_w999":
        ep.write_text(json.dumps({"event": "SUCCEEDED", "wp_id": "w999", "action_uuid": "u1"}) + "\n")
    elif case == "p04b_dispatched_no_terminal":
        ep.write_text(json.dumps({"event": "DISPATCHED", "wp_id": "w001", "action_uuid": "u1"}) + "\n")
    elif case == "p04c_pose_wheel_no_overlap":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip() and json.loads(l)["stamp_ns"] <= 20_100_000_000]
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tr["wheel_mag_hist"] = [[23.0 + i * 0.1, 0.0] for i in range(30)]
    elif case == "p04d_missing_yaw_every_pose":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        for r in rows:
            r.pop("yaw", None)
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif case == "p04e_late_yaw_28_30s":
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        for r in rows:
            t = r["stamp_ns"] * 1e-9
            if 28.0 <= t <= 30.0:
                r["yaw"] = 2.0 * (t - 28.0) / 2.0
        pp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tp.write_text(json.dumps(tr))
    sp.write_text(json.dumps(summ))
    res = verify_session_v21(rd)
    assert res["overall_verdict"] == "FAIL", f"{case} passed unexpectedly: {res}"
    assert res["ok"] is False


def test_t64_p2_rest_counterexamples_fixed():
    """Task 64 P2: Never backdate rest or certify continued stationarity across gaps/truncation."""
    def _mk(pt, wt):
        dp = [{"x": 0.0, "y": 0.0, "yaw": 0.0} for _ in pt]
        ds = [int(round(t * 1e9)) for t in pt]
        wh = [[t, 0.0] for t in wt]
        return evaluate_physical_rest_strict(dp, ds, 20_000_000_000, wh)

    # CE1: poses & wheels start at 23.0 s (must NEVER backdate earliest_rest_sim_s to 20.0 s)
    r1 = _mk([23.0, 23.25, 23.5], [23.0, 23.25, 23.5])
    assert r1["earliest_rest_sim_s"] == 23.0
    assert r1["classification"] != "VERIFIED_REST"
    assert r1["rest_phase"] == "LATER_TELEMETRY_UNAVAILABLE"

    # CE2: pose gap 20.1 -> 28.0 s (initial pose segment is only 0.1 s < 0.5 s!)
    r2 = _mk([20.0, 20.1, 28.0, 29.0, 30.0], [20.0, 20.25, 20.5, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    assert r2["verified"] is False
    assert r2["rest_phase"] in ("LATER_TELEMETRY_UNAVAILABLE", "INSUFFICIENT_OVERLAPPING_EVIDENCE")

    # CE3: pose ends at 20.5 s while wheels continue to 30 s
    r3 = _mk([20.0, 20.25, 20.5], [20.0, 20.25, 20.5, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    assert r3["rest_phase"] == "LATER_TELEMETRY_UNAVAILABLE"

    # CE4: pose gap 25 -> 29 s
    r4 = _mk([20.0, 20.25, 20.5, 21, 22, 23, 24, 25, 29, 30], [20.0, 20.25, 20.5, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    assert r4["rest_phase"] == "LATER_TELEMETRY_UNAVAILABLE"

    # Positive control: continuous overlapping pose & wheel through 30 s -> CONTINUED_STATIONARITY_VERIFIED
    ts = [20.0 + i * 0.25 for i in range(41)]
    r_ok = _mk(ts, ts)
    assert r_ok["verified"] is True
    assert r_ok["classification"] == "VERIFIED_REST"
    assert r_ok["rest_phase"] == "CONTINUED_STATIONARITY_VERIFIED"
    assert r_ok["earliest_rest_sim_s"] == 20.0


def test_t65_p2_joint_rest_duration_cases():
    """Task 65 P2: Independent contiguous duration checks for BOTH pose and wheel streams."""
    def _eval(pt, wt, pyaw=None, wv=None):
        dp = [{"x": 0.0, "y": 0.0, "yaw": (pyaw[i] if pyaw else 0.0)} for i in range(len(pt))]
        ds = [int(round(t * 1e9)) for t in pt]
        wh = [[wt[i], (wv[i] if wv else 0.0)] for i in range(len(wt))]
        return evaluate_physical_rest_strict(dp, ds, 20_000_000_000, wh)

    # P1.13 exact counterexample: short pose segment (0.1s), gap, short pose segment (0.1s)
    r_ce = _eval([20.0, 20.1, 28.0, 28.1], [20.0, 20.25, 20.5, 21, 22, 23, 24, 25, 26, 27, 28, 28.1])
    assert r_ce["verified"] is False

    # 1. Short pose segment with long wheel segment
    assert _eval([20.0, 20.2], [20.0 + i * 0.25 for i in range(20)])["verified"] is False
    # 2. Long pose segment with short wheel segment
    assert _eval([20.0 + i * 0.25 for i in range(20)], [20.0, 20.1, 20.2])["verified"] is False
    # 3. Disjoint segments
    assert _eval([20.0, 20.5, 21.0], [23.0, 23.5, 24.0])["verified"] is False
    # 4. Multiple insufficient pose segments
    assert _eval([20.0, 20.2, 24.0, 24.2, 28.0, 28.2], [20.0 + i * 0.25 for i in range(35)])["verified"] is False
    # 5. Valid later contiguous rest (without braking evidence -> NOT OBSERVED_BRAKING_THEN_REST!)
    r_late = _eval([23.0, 23.25, 23.5, 23.75], [23.0, 23.25, 23.5, 23.75])
    assert r_late["verified"] is True
    assert r_late["classification"] == "REST_AFTER_MISSING_INITIAL_TELEMETRY"
    assert r_late["earliest_rest_sim_s"] == 23.0
    # 6. Motion after a telemetry gap
    r_gap_mov = _eval(
        [20.0, 20.25, 20.5, 20.75, 25.0, 25.25],
        [20.0, 20.25, 20.5, 20.75, 25.0, 25.25],
        pyaw=[0.0, 0.0, 0.0, 0.0, 0.0, 1.5],
    )
    assert r_gap_mov["verified"] is False
    assert r_gap_mov["rest_phase"] == "LATER_MOVEMENT_OBSERVED"
    # 7. Excessive yaw after initial rest
    r_yaw = _eval(
        [20.0, 20.25, 20.5, 20.75, 21.0, 21.25],
        [20.0, 20.25, 20.5, 20.75, 21.0, 21.25],
        pyaw=[0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
    )
    assert r_yaw["verified"] is False
    # 8. Clean positive control
    ts = [20.0 + i * 0.25 for i in range(21)]
    r_ok = _eval(ts, ts)
    assert r_ok["verified"] is True
    assert r_ok["classification"] == "VERIFIED_REST"
    assert r_ok["rest_phase"] == "CONTINUED_STATIONARITY_VERIFIED"
