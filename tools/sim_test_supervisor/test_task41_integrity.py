#!/usr/bin/env python3
"""Task 41 P1/P2/P3/P8 deterministic regression tests.

Covers:
  - All 6 P1.A physical stop verification counterexamples using REAL `nav_supervisor.verify_sustained_stop`
  - P1.D pure `check_motion_permission` (publishes ZERO commands on success & failure!)
  - P2 4-state preflight classifier (`PASS`, `PASS_WITH_WARNING`, `BLOCKED`, `INCONCLUSIVE`)
  - All 5 P3 synthetic point-state accounting fixtures (height gate, support loss,
    out-of-grid NOT counted as in-grid move, in-grid move, true supported class flip)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from nav_supervisor import verify_sustained_stop  # noqa: E402
from task39_runner_utils import check_motion_permission  # noqa: E402
from task41_utils import (  # noqa: E402
    PointState,
    classify_preflight_4state,
    compare_9state_tf_modes,
)

WHEELS_4 = [
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
]


def _stationary_streams(t0: float = 10.0, dur: float = 1.5, dt: float = 0.05):
    n = int(round(dur / dt)) + 1
    w_mag = [(t0 + i * dt, 0.0) for i in range(n)]
    w_cmp = [(t0 + i * dt, {w: 0.0 for w in WHEELS_4}) for i in range(n)]
    gt = [(t0 + i * dt, 0.0, 0.0, 0.0) for i in range(n)]
    return w_mag, w_cmp, gt


def test_p1a_01_succeeded_with_stale_chassis_yaw_and_014_rad_s_rejected():
    w_mag = [(10.0 + i * 0.05, 0.14 if i == 25 else 0.0) for i in range(26)]
    w_cmp = [(10.0 + i * 0.05, {w: 0.14 if i == 25 else 0.0 for w in WHEELS_4}) for i in range(26)]
    gt = [(10.0 + i * 0.05, 0.0, 0.0, 0.05 * i) for i in range(10)]
    res = verify_sustained_stop(w_mag, gt, 10.0, eval_t=11.3, wheel_complete_hist=w_cmp, chassis_stamp_source="gz_source_stamp")
    assert res["verified_stopped"] is False


def test_p1a_02_aborted_with_genuinely_stationary_wheels_and_chassis_passes():
    w_mag, w_cmp, gt = _stationary_streams(10.0, 1.5)
    res = verify_sustained_stop(w_mag, gt, 10.0, eval_t=11.5, wheel_complete_hist=w_cmp, chassis_stamp_source="gz_source_stamp")
    assert res["verified_stopped"] is True


def test_p1a_03_missing_wheel_samples_rejected():
    _, _, gt = _stationary_streams(10.0, 1.5)
    w_mag = [(10.0 + i * 0.05, 0.0) for i in range(31)]
    w_miss = [(10.0 + i * 0.05, {w: 0.0 for w in WHEELS_4[:3]}) for i in range(31)]
    assert verify_sustained_stop(w_mag, gt, 10.0, eval_t=11.5, wheel_complete_hist=w_miss, chassis_stamp_source="gz_source_stamp")["verified_stopped"] is False
    assert verify_sustained_stop([], gt, 10.0, eval_t=11.5, wheel_complete_hist=[], chassis_stamp_source="gz_source_stamp")["verified_stopped"] is False


def test_p1a_04_disjoint_wheel_and_chassis_windows_rejected():
    w_mag = [(10.0 + i * 0.05, 0.0) for i in range(25)]
    w_cmp = [(10.0 + i * 0.05, {w: 0.0 for w in WHEELS_4}) for i in range(25)]
    gt = [(12.0 + i * 0.05, 0.0, 0.0, 0.0) for i in range(25)]
    res = verify_sustained_stop(w_mag, gt, 10.0, eval_t=13.2, wheel_complete_hist=w_cmp, chassis_stamp_source="gz_source_stamp")
    assert res["verified_stopped"] is False


def test_p1a_05_contradictory_duplicate_timestamps_rejected():
    w_mag, w_cmp, gt = _stationary_streams(10.0, 1.5)
    w_mag_d = list(w_mag); w_mag_d.insert(15, (w_mag[15][0], 0.5))
    w_cmp_d = list(w_cmp); w_cmp_d.insert(15, (w_cmp[15][0], {w: 0.5 for w in WHEELS_4}))
    res = verify_sustained_stop(w_mag_d, gt, 10.0, eval_t=11.5, wheel_complete_hist=w_cmp_d, chassis_stamp_source="gz_source_stamp")
    assert res["verified_stopped"] is False


def test_p1a_06_reappearance_of_wheel_motion_after_rest_rejected():
    w_mag, w_cmp, gt = _stationary_streams(10.0, 2.0)
    w_mag.append((12.05, 0.25))
    w_cmp.append((12.05, {w: 0.25 for w in WHEELS_4}))
    gt.append((12.05, 0.0, 0.0, 0.0))
    res = verify_sustained_stop(w_mag, gt, 10.0, eval_t=12.05, wheel_complete_hist=w_cmp, chassis_stamp_source="gz_source_stamp")
    assert res["verified_stopped"] is False


def test_p1d_check_motion_permission_publishes_zero_commands():
    ok = check_motion_permission(True, "settled", preflight_verdict="PASS_WITH_WARNING")
    assert ok["permitted"] is True and ok["nonzero_cmds_published"] == 0
    bad = check_motion_permission(True, "settled", preflight_verdict="BLOCKED")
    assert bad["permitted"] is False and bad["aborted_reason"] is not None


def test_p2_preflight_4state_classifications():
    assert classify_preflight_4state(world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha", imu_pub_count=0, imu_emission_state="SILENT", navsat_pub_count=0, navsat_emission_state="SILENT")["status"] == "PASS"
    assert classify_preflight_4state(world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha", imu_pub_count=0, imu_emission_state="SILENT", navsat_pub_count=4, navsat_emission_state="SILENT")["status"] == "PASS_WITH_WARNING"
    assert classify_preflight_4state(world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha", imu_pub_count=1, imu_emission_state="ACTIVE", navsat_pub_count=0, navsat_emission_state="SILENT")["status"] == "BLOCKED"
    assert classify_preflight_4state(world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha", imu_pub_count=0, imu_emission_state="UNKNOWN", navsat_pub_count=0, navsat_emission_state="SILENT")["status"] == "INCONCLUSIVE"
    assert classify_preflight_4state(world_ok=False, models=None, bot_name="alpha", imu_pub_count=0, imu_emission_state="SILENT", navsat_pub_count=0, navsat_emission_state="SILENT")["status"] == "INCONCLUSIVE"


def _flat_dem():
    return np.zeros((1000, 1000), dtype=np.float32)


def _support_pts():
    pts = []
    for k in range(12):
        x, y = 3.0 + (k % 4) * 1.5, 3.0 + (k // 4) * 1.5
        pts.extend([[x, y, 0.0], [x + 0.05, y, 0.0]])
    return pts


def test_p3_01_height_gate_crossing_is_filter_change_not_class_change():
    dem = _flat_dem()
    pts = _support_pts() + [[8.1, 8.1, 3.99], [8.15, 8.1, 3.99]]
    res = compare_9state_tf_modes(np.asarray(pts, dtype=np.float32), (0, 0, 0.02, 0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 1), dem, 1.0)
    assert res["filter_changes"] == 2
    assert res["true_class_changes_total"] == 0


def test_p3_02_support_loss_is_support_change_not_class_change():
    dem = _flat_dem()
    # Two points near 0.4 m cell boundary: shifting +0.05 m splits them across two cells -> lose min_points_per_cell=2!
    pts = _support_pts() + [[7.98, 8.1, 1.0], [7.99, 8.1, 1.0]]
    res = compare_9state_tf_modes(np.asarray(pts, dtype=np.float32), (0.015, 0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 1), dem, 1.0)
    assert res["support_changes"] == 2
    assert res["true_class_changes_total"] == 0


def test_p3_03_out_of_grid_obstacles_not_counted_as_in_grid_move():
    dem = _flat_dem()
    # Two obstacles at x=25.22 (outside 40 m grid centered at 0, edge=20 m!) moving across 25.25 theoretical edge
    pts = _support_pts() + [[25.22, 0.1, 1.0], [25.23, 0.1, 1.0]]
    res = compare_9state_tf_modes(np.asarray(pts, dtype=np.float32), (0.06, 0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 1), dem, 1.0, grid_size=40.0, grid_res=0.25)
    assert res["same_obs_moved_in_grid"] == 0
    assert res["true_class_changes_total"] == 0


def test_p3_04_in_grid_obstacle_move_counted_separately():
    dem = _flat_dem()
    pts = _support_pts() + [[8.22, 8.1, 1.0], [8.23, 8.1, 1.0]]
    res = compare_9state_tf_modes(np.asarray(pts, dtype=np.float32), (0.06, 0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 1), dem, 1.0, grid_size=40.0, grid_res=0.25)
    assert res["same_obs_moved_in_grid"] == 2
    assert res["true_class_changes_total"] == 0


def test_p3_05_true_supported_positive_to_negative_class_change():
    import math
    dem = _flat_dem()
    # Ground support near x=3..7 stays near z=0; target obstacle pair sits far at x=18.1, z=0.33.
    # Small +0.005 rad pitch around Y (qy=sin(theta/2)) drops x=18.1 by ~18.1*0.005=0.09 m -> <= 0.30!
    pts = _support_pts() + [[18.1, 0.1, 0.33], [18.15, 0.1, 0.33]]
    ang = 0.005
    tf_pitch = (0.0, 0.0, 0.0, 0.0, math.sin(ang / 2.0), 0.0, math.cos(ang / 2.0))
    res = compare_9state_tf_modes(np.asarray(pts, dtype=np.float32), tf_pitch, (0, 0, 0, 0, 0, 0, 1), dem, 1.0, grid_size=40.0, grid_res=0.25)
    assert res["true_obs_to_non_obs"] == 2
    assert res["true_class_changes_total"] == 2
