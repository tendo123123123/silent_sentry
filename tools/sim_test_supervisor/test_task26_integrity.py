"""Deterministic regression tests for Task 26 P2 cancellation & stop-verifier integrity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import REQUIRED_WHEELS, verify_sustained_stop  # noqa: E402


def _dense(t0: float = 0.0, t1: float = 2.0, dt: float = 0.1):
    ts = [round(t0 + i * dt, 4) for i in range(int((t1 - t0) / dt) + 1)]
    w = [(t, 0.0) for t in ts]
    c = [(t, 1.0, 2.0, 0.1) for t in ts]
    wc = [(t, {wn: 0.0 for wn in REQUIRED_WHEELS}) for t in ts]
    return w, c, wc


def test_rejects_future_wheel_timestamp():
    w, c, wc = _dense(0.0, 2.0, 0.1)
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.5, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_future_timestamp"


def test_rejects_future_chassis_timestamp():
    w, c, wc = _dense(0.0, 1.5, 0.1)
    c.append((2.5, 1.0, 2.0, 0.1))
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.6, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "chassis_future_timestamp"


def test_rejects_non_finite_timestamp_pre_stop():
    w, c, wc = _dense(0.0, 1.5, 0.1)
    w.insert(0, (float("nan"), 0.0))
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.6)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_non_finite_timestamp"


def test_rejects_timestamp_reversal_across_stop_boundary():
    w, c, wc = _dense(1.0, 2.5, 0.1)
    w.insert(0, (1.2, 0.0))
    w.insert(0, (0.5, 0.0))
    res = verify_sustained_stop(w, c, stop_request_t=1.0, eval_t=2.6)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_timestamp_reversal"


def test_rejects_duplicate_timestamp():
    w, c, wc = _dense(0.0, 1.5, 0.1)
    w.insert(5, w[5])
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.6)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_duplicate_timestamp"


def test_rejects_wheel_completeness_timestamp_mismatch():
    w, c, wc = _dense(0.0, 1.5, 0.1)
    wc[-1] = (wc[-1][0] + 0.05, wc[-1][1])
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=1.6, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_completeness_timestamp_mismatch"


def test_separates_last_zero_before_and_first_zero_after():
    w, c, wc = _dense(1.0, 2.5, 0.1)
    res = verify_sustained_stop(
        w, c, stop_request_t=1.0, eval_t=2.55,
        wheel_complete_hist=wc,
        last_zero_cmd_before_stop_t=0.91,
        first_zero_cmd_t=1.05,
        cancel_ack_t=None,
    )
    assert res["verified_stopped"]
    assert res["last_zero_cmd_before_stop_t_s"] == 0.91
    assert res["first_zero_cmd_t_s"] == 1.05
    assert res["cancel_ack_t_s"] is None
    assert math.isclose(res["common_sustained_s"], 1.5, abs_tol=1e-6)
