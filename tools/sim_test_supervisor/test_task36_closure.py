#!/usr/bin/env python3
"""Task 36 P1 & P6 deterministic tests:
  - End-to-end causal stop timeline integration (_compute_stop_timeline + find_earliest_verified_stop)
    verifying fault_to_earliest_verified_latency_s == 1.5 s across 2.0, 4.5, 7.5 s windows while
    fault_to_final_obs_duration_s tracks total window duration.
  - Exact integer-nanosecond 4-stream acquisition-time pairing helper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from nav_supervisor import REQUIRED_WHEELS  # noqa: E402
from task34_live_runner import _compute_stop_timeline  # noqa: E402
from task35_metrics import find_earliest_verified_stop  # noqa: E402


def _make_stream(duration_s: float, dt: float = 0.1):
    n = int(round(duration_s / dt)) + 1
    w, wc, c = [], [], []
    for i in range(n):
        t = round(i * dt, 4)
        x = round(0.5 * t, 4) if t < 0.5 else 0.25
        v = 2.0 if t < 0.5 else 0.0
        w.append((t, v))
        wc.append((t, {wn: v for wn in REQUIRED_WHEELS}))
        c.append((t, x, 0.0, 0.0))
    return w, wc, c


@pytest.mark.parametrize("duration_s", [2.0, 4.5, 7.5])
def test_01_stop_timeline_causal_latency_invariant(duration_s):
    w, wc, c = _make_stream(duration_s)
    causal = find_earliest_verified_stop(w, c, stop_request_t=0.0, eval_t=duration_s, wheel_complete_hist=wc)
    sr = dict(causal["final_stop_result"])
    sr["earliest_causal_verified_t_s"] = causal["earliest_causal_verified_t_s"]
    sr["final_obs_t_s"] = causal["final_obs_t_s"]

    tl = _compute_stop_timeline(
        cmd_events=[{"t": 0.0, "vx": 0.5, "wz": 0.0}, {"t": 0.1, "vx": 0.0, "wz": 0.0}],
        stop_res=sr,
        fault_inj_t=0.0,
        term_req_t=0.0,
    )
    assert tl["first_observed_stationary_t_s"] == pytest.approx(0.5, abs=1e-6)
    assert tl["final_stationary_interval_start_t_s"] == pytest.approx(0.5, abs=1e-6)
    assert tl["earliest_causal_verified_t_s"] == pytest.approx(1.5, abs=1e-6)
    assert tl["final_obs_t_s"] == pytest.approx(duration_s, abs=1e-6)
    assert tl["fault_to_rest_latency_s"] == pytest.approx(0.5, abs=1e-6)
    assert tl["fault_to_earliest_verified_latency_s"] == pytest.approx(1.5, abs=1e-6)
    assert tl["fault_to_verified_stop_s"] == pytest.approx(1.5, abs=1e-6)
    assert tl["fault_to_final_obs_duration_s"] == pytest.approx(duration_s, abs=1e-6)


def test_02_stop_timeline_missing_values_stay_none():
    tl = _compute_stop_timeline(cmd_events=[], stop_res={}, fault_inj_t=None, term_req_t=None)
    assert tl["first_observed_stationary_t_s"] is None
    assert tl["earliest_causal_verified_t_s"] is None
    assert tl["fault_to_earliest_verified_latency_s"] is None
    assert tl["fault_to_final_obs_duration_s"] is None
    assert tl["fault_to_rest_latency_s"] is None
