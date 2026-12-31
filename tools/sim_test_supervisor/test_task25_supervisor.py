"""Deterministic regression tests for Task 25 P1-P3 supervisor hardening."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import (  # noqa: E402
    REQUIRED_WHEELS,
    check_command_authority,
    verify_sustained_stop,
)


def _dense_stop(t0: float = 0.0, t1: float = 2.0, dt: float = 0.1):
    ts = [round(t0 + i * dt, 4) for i in range(int((t1 - t0) / dt) + 1)]
    w = [(t, 0.0) for t in ts]
    c = [(t, 1.0, 2.0, 0.2) for t in ts]
    wc = [(t, {wn: 0.0 for wn in REQUIRED_WHEELS}) for t in ts]
    return w, c, wc


def test_duplicate_endpoint_same_name_detected():
    res = check_command_authority(
        [
            {"node": "/velocity_smoother", "gid": "aa"},
            {"node": "/velocity_smoother", "gid": "bb"},
        ],
        {"/velocity_smoother"},
    )
    assert res["count"] == 2
    assert res["duplicate_names"] == ["/velocity_smoother"]
    assert not res["single_authorized"]


def test_missing_authority_detected():
    res = check_command_authority([], {"/velocity_smoother"})
    assert res["count"] == 0
    assert res["missing_authority"]
    assert not res["single_authorized"]


def test_single_endpoint_authorized():
    res = check_command_authority([{"node": "/velocity_smoother", "gid": "aa"}], {"/velocity_smoother"})
    assert res["count"] == 1
    assert res["single_authorized"]
    assert not res["duplicate_names"]
    assert not res["missing_authority"]


def test_stop_rejects_sparse_samples():
    res = verify_sustained_stop(
        [(0.0, 0.0), (3.0, 0.0)],
        [(0.0, 0.0, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0)],
        stop_request_t=0.0,
    )
    assert not res["verified_stopped"]
    assert "gap" in res["reason"]


def test_stop_rejects_disjoint_windows():
    w = [(round(i * 0.1, 2), 0.0) for i in range(12)]  # 0.0 .. 1.1
    c = [(round(2.0 + i * 0.1, 2), 0.0, 0.0, 0.0) for i in range(12)]  # 2.0 .. 3.1
    res = verify_sustained_stop(w, c, stop_request_t=0.0)
    assert not res["verified_stopped"]
    assert res["reason"] == "non_overlapping_stationary_windows"


def test_stop_rejects_stale_telemetry():
    w, c, wc = _dense_stop(0.0, 1.5, 0.1)
    res = verify_sustained_stop(w, c, stop_request_t=0.0, eval_t=3.0, max_stale_s=0.5, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert "stale" in res["reason"]


def test_stop_rejects_missing_required_wheel():
    w, c, wc = _dense_stop(0.0, 1.5, 0.1)
    del wc[-1][1]["base_front_right_wheel_joint"]
    res = verify_sustained_stop(w, c, stop_request_t=0.0, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert "missing_or_invalid_wheel_base_front_right_wheel_joint" in res["reason"]


def test_stop_rejects_nan_sample():
    w, c, wc = _dense_stop(0.0, 1.5, 0.1)
    w[5] = (w[5][0], float("nan"))
    res = verify_sustained_stop(w, c, stop_request_t=0.0, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "non_finite_wheel_sample"


def test_stop_rejects_timestamp_reversal():
    w, c, wc = _dense_stop(0.0, 1.5, 0.1)
    w[6], w[7] = w[7], w[6]
    res = verify_sustained_stop(w, c, stop_request_t=0.0, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_timestamp_reversal"


def test_stop_rejects_brief_stationary_followed_by_motion():
    w, c, wc = _dense_stop(0.0, 2.0, 0.1)
    w[-1] = (2.0, 0.4)
    wc[-1][1]["base_front_left_wheel_joint"] = 0.4
    res = verify_sustained_stop(w, c, stop_request_t=0.0, wheel_complete_hist=wc)
    assert not res["verified_stopped"]
    assert res["reason"] == "wheel_not_sustained"


def test_stop_accepts_dense_simultaneous_stationary_and_reports_timestamps():
    w, c, wc = _dense_stop(0.0, 2.0, 0.1)
    res = verify_sustained_stop(
        w, c, stop_request_t=0.0, eval_t=2.05, max_stale_s=0.5,
        wheel_complete_hist=wc, cancel_ack_t=0.1, first_zero_cmd_t=0.05,
    )
    assert res["verified_stopped"]
    assert res["reason"] == "verified_stopped"
    assert math.isclose(res["common_sustained_s"], 2.0, abs_tol=1e-6)
    assert res["stop_request_t_s"] == 0.0
    assert res["cancel_ack_t_s"] == 0.1
    assert res["first_zero_cmd_t_s"] == 0.05
    assert res["verified_stop_t_s"] == 2.0
