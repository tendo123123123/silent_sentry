#!/usr/bin/env python3
"""Task 33 P1/P2/P3 deterministic regression tests (ROS-free, clean-checkout safe)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from task33_source_pose_observer import parse_pose_v_block  # noqa: E402
from task33_glb_audit import classify_material, _triangle_aabb_intersects  # noqa: E402
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402
import numpy as np  # noqa: E402


def _wd():
    return SimulationWatchdogV3(WatchdogConfigV3(
        max_wall_duration_s=100.0, max_sim_duration_s=100.0,
        planned_sim_duration_s=50.0, immobilization_window_s=4.0,
        telemetry_timeout_s=3.0, sim_pause_timeout_s=3.0, startup_grace_s=3.0,
    ))


# ── P1: ALL 10 Watchdog Telemetry-Integrity Fixtures ─────────────────────────
def test_p1_1_unchanged_seq_stationary_triggers_stale_at_3s():
    wd = _wd()
    res = None
    for i in range(25):
        t = i * 0.25
        res = wd.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=1))
        if res.terminated:
            assert res.reason.value == "stale_telemetry"
            assert t == pytest.approx(3.0, abs=0.01)
            return
    pytest.fail("Expected stale_telemetry")


def test_p1_2_unchanged_seq_nonzero_triggers_stale_not_immobilized():
    wd = _wd()
    for i in range(25):
        t = i * 0.25
        res = wd.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.4, cmd_w=0.0, telemetry_seq=1))
        if res.terminated:
            assert res.reason.value == "stale_telemetry"
            assert t == pytest.approx(3.0, abs=0.01)
            return
    pytest.fail("Expected stale_telemetry")


def test_p1_3_artificial_polling_seq_masks_stale_reproduced():
    """Documents the exact historical defect when caller fabricates telemetry_seq."""
    wd_zero = _wd()
    for i in range(41):
        t = i * 0.25
        rz = wd_zero.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=i + 1))
    assert rz.terminated is False and rz.reason.value == "running"

    wd_mov = _wd()
    for i in range(41):
        t = i * 0.25
        rm = wd_mov.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.4, cmd_w=0.0, telemetry_seq=i + 1))
        if rm.terminated:
            assert rm.reason.value == "immobilized"
            assert t == pytest.approx(7.0, abs=0.01)
            return
    pytest.fail("Expected misclassified immobilized under fabricated seq")


def test_p1_4_fresh_stationary_remains_running():
    wd = _wd()
    for i in range(41):
        t = i * 0.25
        r = wd.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=i + 1))
    assert r.terminated is False


def test_p1_5_fresh_normal_motion_remains_running():
    wd = _wd()
    for i in range(41):
        t = i * 0.25
        r = wd.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=0.4 * t, gt_y=0, gt_yaw=0, cmd_v=0.4, cmd_w=0.0, telemetry_seq=i + 1))
    assert r.terminated is False


def test_p1_6_missing_telemetry_after_valid():
    wd = _wd()
    wd.update(TelemetrySampleV3(wall_s=0.0, sim_s=0.0, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=1))
    for i in range(1, 20):
        t = i * 0.25
        r = wd.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=None, gt_y=None, gt_yaw=None, cmd_v=0.4, cmd_w=0.0, telemetry_seq=1))
        if r.terminated:
            assert r.reason.value == "missing_telemetry"
            return
    pytest.fail("Expected missing_telemetry")


def test_p1_7_frozen_sim_clock_triggers_sim_paused():
    wd = _wd()
    for i in range(25):
        w = i * 0.25
        r = wd.update(TelemetrySampleV3(wall_s=w, sim_s=1.0, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=i + 1))
        if r.terminated:
            assert r.reason.value == "sim_paused"
            return
    pytest.fail("Expected sim_paused")


def test_p1_8_backward_sim_clock_triggers_reset():
    wd = _wd()
    wd.update(TelemetrySampleV3(wall_s=0.0, sim_s=10.0, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=1))
    r = wd.update(TelemetrySampleV3(wall_s=0.25, sim_s=9.0, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=2))
    assert r.terminated is True and r.reason.value == "sim_clock_reset"


def test_p1_9_non_finite_pose_triggers_missing_telemetry():
    wd = _wd()
    for i in range(20):
        t = i * 0.25
        r = wd.update(TelemetrySampleV3(wall_s=t, sim_s=t, gt_x=float("nan"), gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=i + 1))
        if r.terminated:
            assert r.reason.value == "missing_telemetry"
            return
    pytest.fail("Expected missing_telemetry")


def test_p1_10_delayed_recovery_within_timeout_continues():
    wd = _wd()
    wd.update(TelemetrySampleV3(wall_s=0.0, sim_s=0.0, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=1))
    # 2.0 s stale (< 3.0 s timeout) then fresh seq=2 recovers cleanly!
    r_mid = wd.update(TelemetrySampleV3(wall_s=2.0, sim_s=2.0, gt_x=0, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=1))
    assert r_mid.terminated is False
    r_rec = wd.update(TelemetrySampleV3(wall_s=2.25, sim_s=2.25, gt_x=0.5, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=2))
    assert r_rec.terminated is False
    r_later = wd.update(TelemetrySampleV3(wall_s=4.5, sim_s=4.5, gt_x=0.5, gt_y=0, gt_yaw=0, cmd_v=0.0, cmd_w=0.0, telemetry_seq=2))
    assert r_later.terminated is False  # < 3 s since seq=2 at 2.25!


def test_p1_nav_supervisor_uses_real_gt_recv_seq_not_polling_counter():
    src = (REPO / "tools" / "sim_test_supervisor" / "nav_supervisor.py").read_text(encoding="utf-8")
    assert "telemetry_seq=self.gt_recv_seq" in src
    assert "telemetry_seq=wd_seq" not in src


# ── P2: Source-Stamped Pose_V Parser ─────────────────────────────────────────
def test_p2_parse_pose_v_block():
    sample = '''header {
  stamp {
    sec: 152895
    nsec: 550000000
  }
}
pose {
  name: "alpha"
  id: 99
  position {
    x: 1.25
    y: -2.5
    z: 7.36
  }
  orientation {
    x: 0.0
    y: 0.0
    z: 0.7071
    w: 0.7071
  }
}
'''
    p = parse_pose_v_block(sample, "alpha")
    assert p is not None
    assert p["src_sim_s"] == pytest.approx(152895.55, abs=1e-6)
    assert p["x"] == pytest.approx(1.25)
    assert p["y"] == pytest.approx(-2.5)
    assert parse_pose_v_block(sample, "other_bot") is None


# ── P3: GLB Category Classifier & 3D Triangle-OBB Intersection ───────────────
def test_p3_classify_and_3d_intersection():
    assert classify_material("Draca_leaf_01.001") == "dracaena_trees"
    assert classify_material("cheiridopsis_succulent") == "succulents"
    assert classify_material("yacca_leaf_01_3Mat") == "yucca"
    assert classify_material("boulder_01") == "boulders_rocks"
    assert classify_material("DesertSand") == "desert_sand"

    box_c = np.array([0.0, 0.0, 0.0])
    box_h = np.array([0.5, 0.5, 0.5])
    tri_hit = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    tri_miss = np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [0.0, 2.0, 2.0]])
    assert _triangle_aabb_intersects(tri_hit, box_c, box_h) is True
    assert _triangle_aabb_intersects(tri_miss, box_c, box_h) is False
