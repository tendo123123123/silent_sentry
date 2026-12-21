#!/usr/bin/env python3
"""Deterministic regression tests for exact SE(2) RPE and canonical event accounting."""

from __future__ import annotations

import math
import numpy as np

from tools.sim_test_supervisor.eval_se2 import (
    compute_distance_sampled_rpe,
    compute_exact_distance_rpe,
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
    assert r["rot_max_deg"] < 1e-9    # Legacy displacement-vector difference falsely reports huge error under global rotation!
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


# --- Task 22 P5: exact-distance interpolated SE(2) RPE regression tests ---

def test_11_exact_rpe_zero_overshoot_irregular_sampling():
    rng = np.random.default_rng(22)
    dts = rng.uniform(0.15, 0.85, size=120)
    t = np.concatenate([[0.0], np.cumsum(dts)])
    s = 0.6 * t
    x, y, yw = s, np.zeros_like(s), np.zeros_like(s)
    r_exact = compute_exact_distance_rpe(t, x, y, yw, x, y, yw, step_m=10.0, anchor_step_m=1.0)
    assert r_exact["n_intervals"] > 20
    assert abs(r_exact["mean_interval_m"] - 10.0) < 1e-6
    assert r_exact["max_interval_err_m"] < 1e-6
    assert r_exact["trans_max_m"] < 1e-9
    assert r_exact["rot_max_deg"] < 1e-9


def test_12_exact_rpe_yaw_wrap_shortest_arc():
    # Crossing +/-pi smoothly should have zero interpolation error under shortest-arc yaw.
    t = np.linspace(0.0, 20.0, 81)
    d = np.linspace(0.0, 30.0, 81)
    yw_unwrapped = np.pi - 0.15 + 0.01 * d
    yw = np.array([wrap_rad(a) for a in yw_unwrapped])
    r = compute_exact_distance_rpe(t, d, np.zeros_like(d), yw, d, np.zeros_like(d), yw, step_m=5.0)
    assert r["n_intervals"] > 10
    assert r["rot_max_deg"] < 1e-9
    assert r["trans_max_m"] < 1e-9


def test_13_exact_rpe_rigid_transform_invariant_and_reversals():
    t1, x1, y1, yw1 = _line(40, ds=0.5, yaw=0.2)
    t2 = t1[-1] + 1.0 + np.arange(40, dtype=float)
    x2 = x1[-1] - np.arange(40, dtype=float) * 0.5 * math.cos(0.2)
    y2 = y1[-1] - np.arange(40, dtype=float) * 0.5 * math.sin(0.2)
    yw2 = np.full(40, 0.2)
    t = np.concatenate([t1, t2])
    x, y, yw = np.concatenate([x1, x2]), np.concatenate([y1, y2]), np.concatenate([yw1, yw2])
    ex, ey, eyw = se2_transform_points((0.0, 0.0, 0.0), (-8.0, 14.0, -2.4), x, y, yw)
    r = compute_exact_distance_rpe(t, x, y, yw, ex, ey, eyw, step_m=10.0)
    assert r["n_intervals"] > 10
    assert r["max_interval_err_m"] < 1e-6
    assert r["trans_max_m"] < 1e-9
    assert r["rot_max_deg"] < 1e-9

def test_14_exact_rpe_stationary_and_large_gap_rejection():
    t1, x1, y1, yw1 = _line(30, ds=0.5, yaw=0.0)
    # Append stationary tail and a 10 m gap
    t = np.concatenate([t1, np.arange(30, 60, dtype=float), np.arange(60, 90, dtype=float)])
    x = np.concatenate([x1, np.full(30, x1[-1]), x1[-1] + 10.0 + np.arange(30, dtype=float) * 0.5])
    y = np.zeros_like(x)
    yw = np.zeros_like(x)
    r = compute_exact_distance_rpe(t, x, y, yw, x, y, yw, step_m=5.0, max_segment_m=2.0)
    assert r["n_intervals"] > 5
    assert r["max_interval_err_m"] < 1e-6
    assert r["trans_max_m"] < 1e-9


def test_15_exact_rpe_missing_nans():
    t, x, y, yw = _line(60, ds=0.5, yaw=0.0)
    ex = x.copy()
    ex[15] = float("nan")
    r = compute_exact_distance_rpe(t, x, y, yw, ex, y, yw, step_m=5.0)
    assert r["n_intervals"] > 5
    assert r["trans_max_m"] < 1e-9
    assert r["rot_max_deg"] < 1e-9
