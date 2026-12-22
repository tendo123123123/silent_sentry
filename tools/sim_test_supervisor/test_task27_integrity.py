"""Deterministic regression tests for Task 27 P2 individual-wheel, cancellation, and probe integrity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import REQUIRED_WHEELS, msg_stamp_s, verify_sustained_stop  # noqa: E402
from task27_live_probe import extract_joint_sample  # noqa: E402


def _dense(t0=0.0, t1=1.6, dt=0.1):
    ts = [round(t0 + i * dt, 4) for i in range(int((t1 - t0) / dt) + 1)]
    w = [(t, 0.0) for t in ts]
    c = [(t, 0.0, 0.0, 0.0) for t in ts]
    wc = [(t, {wn: 0.0 for wn in REQUIRED_WHEELS}) for t in ts]
    return w, c, wc


def test_rejects_aggregate_zero_with_individual_0_43():
    """Exact Task 27 P2 counterexample MUST be rejected!"""
    w, c, wc = _dense()
    wc = [(t, {wn: (0.43 if wn == "base_front_left_wheel_joint" else 0.0) for wn in REQUIRED_WHEELS}) for t, _ in wc]
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.65, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_aggregate_individual_mismatch"


def test_rejects_non_finite_individual_wheel_velocity():
    w, c, wc = _dense()
    wc[-1][1]["base_front_right_wheel_joint"] = float("nan")
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.65, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "non_finite_individual_wheel_base_front_right_wheel_joint"


def test_rejects_missing_individual_wheel():
    w, c, wc = _dense()
    del wc[-1][1]["base_back_left_wheel_joint"]
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.65, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "missing_or_invalid_wheel_base_back_left_wheel_joint"


def test_probe_never_substitutes_zero_for_missing_joints():
    row = extract_joint_sample(["base_back_left_wheel_joint"], [], [1.25])
    assert row["base_back_left_wheel_joint"] == 1.25
    assert row["base_front_left_wheel_joint"] is None
    assert row["base_front_left_steering_joint"] is None
    assert row["base_front_right_steering_joint"] is None


def test_probe_maps_nan_joint_to_none():
    row = extract_joint_sample(["base_front_left_steering_joint"], [float("nan")], [])
    assert row["base_front_left_steering_joint"] is None


def test_rejects_chassis_motion_with_stationary_wheels():
    w, c, wc = _dense()
    c[-1] = (c[-1][0], 0.25, 0.0, 0.0)
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.65, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "chassis_not_sustained"


def test_rejects_brief_wheel_motion_after_settlement():
    w, c, wc = _dense()
    w[-2] = (w[-2][0], 0.25)
    wc[-2][1]["base_front_left_wheel_joint"] = 0.25
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.65, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_not_sustained"


def test_cancellation_state_matrix_null_without_response():
    """Terminal result without cancel response keeps cancel_ack_t_s == None."""
    w, c, wc = _dense()
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.65, wheel_complete_hist=wc, cancel_ack_t=None)
    assert res["verified_stopped"]
    assert res["cancel_ack_t_s"] is None
    assert math.isclose(res["common_sustained_s"], 1.6, abs_tol=1e-6)


def test_msg_stamp_s_extracts_nonzero_header_and_rejects_zero():
    """Prefers authoritative sensor header.stamp over duplicate /clock reception ticks."""
    class _St:
        def __init__(self, s, ns):
            self.sec, self.nanosec = s, ns

    class _Hdr:
        def __init__(self, s, ns):
            self.stamp = _St(s, ns)

    class _Msg:
        def __init__(self, s, ns):
            self.header = _Hdr(s, ns)

    assert math.isclose(msg_stamp_s(_Msg(83284, 810000000)), 83284.81, abs_tol=1e-9)
    assert math.isclose(msg_stamp_s(_Msg(83284, 820000000)), 83284.82, abs_tol=1e-9)
    assert msg_stamp_s(_Msg(0, 0)) is None
    assert msg_stamp_s(object()) is None
