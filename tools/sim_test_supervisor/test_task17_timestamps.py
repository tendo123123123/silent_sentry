#!/usr/bin/env python3
"""Deterministic timestamp, clock-domain, and TRN correction classification tests."""

from __future__ import annotations

import pytest
from tools.sim_test_supervisor.task17_runner import (
    classify_stamp_order,
    compute_timing_record,
    get_profile,
    stamp_to_ns,
)


def test_stamp_to_ns_exact_and_unstamped():
    assert stamp_to_ns(0, 0) is None
    assert stamp_to_ns(123, 456789012) == 123_456_789_012
    assert stamp_to_ns(1797774652, 596000001) == 1_797_774_652_596_000_001


def test_classify_stamp_order_monotonic_dup_ooo():
    last_max = None
    last = None
    # First valid
    d, o, last_max, last = classify_stamp_order(1000, last_max, last)
    assert (d, o, last_max, last) == (False, False, 1000, 1000)
    # Normal monotonic advance
    d, o, last_max, last = classify_stamp_order(1500, last_max, last)
    assert (d, o, last_max, last) == (False, False, 1500, 1500)
    # Duplicate of latest
    d, o, last_max, last = classify_stamp_order(1500, last_max, last)
    assert (d, o, last_max, last) == (True, False, 1500, 1500)
    # Out-of-order older timestamp
    d, o, last_max, last = classify_stamp_order(1200, last_max, last)
    assert (d, o, last_max, last) == (False, True, 1500, 1200)
    # Unstamped never manufactured or falsely flagged
    d, o, last_max, last = classify_stamp_order(None, last_max, last)
    assert (d, o, last_max, last) == (False, False, 1500, 1200)


def test_compute_timing_record_sub_ms_and_unstamped():
    rec = compute_timing_record(
        stream="imu",
        src_ns=10_000_000_000,
        recv_sim_ns=10_003_250_000,
        recv_wall_ns=555_000_123_456,
        sim_t0_ns=9_000_000_000,
    )
    assert rec["src_status"] == "available"
    assert rec["sim_age_ms"] == pytest.approx(3.25)
    assert rec["exp_rel_sim_ns"] == 1_003_250_000
    assert rec["recv_wall_ns"] == 555_000_123_456

    unstamped = compute_timing_record(
        stream="gt",
        src_ns=None,
        recv_sim_ns=10_003_250_000,
        recv_wall_ns=555_000_999_000,
        sim_t0_ns=9_000_000_000,
    )
    assert unstamped["src_ns"] is None
    assert unstamped["src_status"] == "unavailable"
    assert unstamped["sim_age_ms"] is None


def test_task17_profiles_exist_and_bounded():
    for name, expected_dur in [
        ("A_stat_300s", 300.0),
        ("B_start_stop_rev_300s", 300.0),
        ("E_mixed_600s", 600.0),
        ("F_mixed_repeat_600s", 600.0),
        ("E_holdout_mixed_600s", 600.0),
        ("F_wide_holdout_360s", 360.0),
        ("G_reliability_900s", 900.0),
        ("stat_motion_0s", 50.0),
        ("stat_motion_5s", 55.0),
        ("stat_motion_15s", 65.0),
        ("stat_motion_30s", 80.0),
        ("stat_motion_60s", 110.0),
        ("stat_motion_120s", 170.0),
    ]:
        dur, fn = get_profile(name)
        assert dur == expected_dur
        ph, v, w = fn(0.0)
        assert isinstance(ph, str)
        assert abs(v) <= 0.5 and abs(w) <= 0.15
