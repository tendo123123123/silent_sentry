#!/usr/bin/env python3
"""Deterministic regression tests for exact SE(2) RPE and canonical event accounting."""

from __future__ import annotations

import math
import numpy as np

from tools.sim_test_supervisor.eval_se2 import (
    compute_distance_sampled_rpe,
    se2_error,
    se2_transform_points,
    summarize_streaks,
    wrap_rad,
)


def _line(n: int = 100, ds: float = 0.5, yaw: float = 0.0):
    t = np.arange(n, dtype=float)
    d = t * ds
    x = d * math.cos(yaw)
    y = d * math.sin(yaw)
    yw = np.full(n, yaw)
    return t, x, y, yw


def _arc(n: int = 120, radius: float = 20.0, dtheta: float = 0.025):
    t = np.arange(n, dtype=float)
    th = t * dtheta
    x = radius * np.sin(th)
    y = radius * (1.0 - np.cos(th))
    yw = np.array([wrap_rad(a) for a in th])
    return t, x, y, yw


def test_01_identical_trajectory():
    t, x, y, yw = _arc()
    r = compute_distance_sampled_rpe(t, x, y, yw, x, y, yw, step_m=10.0)
    assert r["n_intervals"] > 10
    assert r["trans_rmse_m"] == 0.0
    assert r["rot_rmse_deg"] == 0.0


def test_02_constant_global_translation():
    t, x, y, yw = _arc()
    r = compute_distance_sampled_rpe(t, x, y, yw, x + 12.5, y - 7.3, yw, step_m=10.0)
    assert r["trans_rmse_m"] == 0.0
    assert r["rot_rmse_deg"] == 0.0


def test_03_constant_global_rotation_and_translation():
    t, x, y, yw = _arc()
    ex, ey, eyw = se2_transform_points((0.0, 0.0, 0.0), (15.0, -9.0, math.radians(37.0)), x, y, yw)
    r = compute_distance_sampled_rpe(t, x, y, yw, ex, ey, eyw, step_m=10.0)
    assert r["trans_max_m"] < 1e-9
    assert r["rot_max_deg"] < 1e-9
    # Legacy displacement-vector difference falsely reports huge error under global rotation!
    assert r["legacy_disp_rmse_m"] > 5.0


def test_04_constant_heading_bias_on_pose():
    # Adding a constant heading bias WITHOUT rotating trajectory positions creates relative translation error
    t, x, y, yw = _line(100, ds=0.5, yaw=0.0)
    bias = math.radians(10.0)
    r = compute_distance_sampled_rpe(t, x, y, yw, x, y, yw + bias, step_m=10.0)
    assert r["rot_rmse_deg"] == 0.0  # constant offset cancels in inv(EST_i)*EST_j rotation
    # Relative translation rotated by -10 deg -> chord error = 2*10*sin(5 deg) = 1.7431 m
    expected = 2.0 * 10.0 * math.sin(bias / 2.0)
    assert abs(r["trans_rmse_m"] - expected) < 0.01


def test_05_accumulating_heading_drift():
    t, x, y, yw = _line(120, ds=0.5, yaw=0.0)
    # 0.5 deg/m linear yaw drift -> over 10 m interval = 5.0 deg relative rot error
    d = t * 0.5
    eyw = np.radians(0.5 * d)
    r = compute_distance_sampled_rpe(t, x, y, yw, x, y, eyw, step_m=10.0)
    assert abs(r["rot_rmse_deg"] - 5.0) < 0.05
    assert r["trans_rmse_m"] > 0.5


def test_06_curved_trajectory_rigid_transform_invariant():
    t, x, y, yw = _arc(n=200, radius=15.0, dtheta=0.03)
    ex, ey, eyw = se2_transform_points((0.0, 0.0, 0.0), (-20.0, 11.0, math.radians(-123.4)), x, y, yw)
    for step in (5.0, 10.0, 20.0):
        r = compute_distance_sampled_rpe(t, x, y, yw, ex, ey, eyw, step_m=step)
        assert r["n_intervals"] > 5
        assert r["trans_max_m"] < 1e-9
        assert r["rot_max_deg"] < 1e-9


def test_07_reverse_motion():
    t, x, y, yw = _line(80, ds=-0.5, yaw=0.0)
    ex, ey, eyw = se2_transform_points((0.0, 0.0, 0.0), (2.0, 3.0, math.radians(45.0)), x, y, yw)
    r = compute_distance_sampled_rpe(t, x, y, yw, ex, ey, eyw, step_m=10.0)
    assert r["n_intervals"] > 5
    assert r["trans_max_m"] < 1e-9
    assert r["rot_max_deg"] < 1e-9


def test_08_stationary_intervals_not_overweighted():
    t1, x1, y1, yw1 = _line(60, ds=0.5, yaw=0.0)
    # Append 500 stationary samples at the end
    t = np.concatenate([t1, np.arange(60, 560, dtype=float)])
    x = np.concatenate([x1, np.full(500, x1[-1])])
    y = np.concatenate([y1, np.full(500, y1[-1])])
    yw = np.concatenate([yw1, np.full(500, yw1[-1])])
    r_base = compute_distance_sampled_rpe(t1, x1, y1, yw1, x1, y1, yw1, step_m=10.0, anchor_step_m=1.0)
    r_stat = compute_distance_sampled_rpe(t, x, y, yw, x, y, yw, step_m=10.0, anchor_step_m=1.0)
    assert r_base["n_intervals"] == r_stat["n_intervals"]


def test_09_missing_timestamps_and_nans_ignored():
    t, x, y, yw = _line(80, ds=0.5, yaw=0.0)
    ex = x.copy()
    ex[10] = float("nan")
    t2 = t.copy()
    t2[20] = float("nan")
    r = compute_distance_sampled_rpe(t2, x, y, yw, ex, y, yw, step_m=10.0)
    assert r["n_intervals"] > 5
    assert r["trans_max_m"] < 1e-9
    assert r["rot_max_deg"] < 1e-9


def test_10_streak_counter_matches_canonical_definition():
    evs = [
        {"trn_outcome": "accepted", "sim_rel_s": 1.0, "pos_err_m": 0.5},
        {"trn_outcome": "accepted", "sim_rel_s": 2.0, "pos_err_m": 1.6},
        {"trn_outcome": "accepted", "sim_rel_s": 4.0, "pos_err_m": 1.8},
        {"trn_outcome": "accepted", "sim_rel_s": 5.0, "pos_err_m": 1.2},
        {"trn_outcome": "accepted", "sim_rel_s": 6.0, "pos_err_m": 2.1},
    ]
    st = summarize_streaks(evs, thresh_m=1.5)
    assert st == {"n_accepted": 5, "n_bad": 3, "max_consec": 2, "max_dur_s": 2.0}
