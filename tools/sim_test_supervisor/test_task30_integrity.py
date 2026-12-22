"""Deterministic regression tests for Task 30 P0/P1/P2/P6."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "ugv_terramechanics"))
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from eval_helpers import allocate_unique_run_dir, verify_owned_proc  # noqa: E402
from task28_audit_and_synth import load_production_terramechanic_config  # noqa: E402
from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore  # noqa: E402


class _FakeClockTime:
    def __init__(self, ns: int):
        self.sec = ns // 1_000_000_000
        self.nanosec = ns % 1_000_000_000


class _FakeHdr:
    def __init__(self, ns: int):
        self.stamp = _FakeClockTime(ns)


class _FakeMsg:
    def __init__(self, ns: int):
        self.header = _FakeHdr(ns)


def test_defect_a_stale_joint_state_stops_integration_and_recovers():
    """No silent +1.0 m integration when /joint_states stops for 2 s; distinct from ZUPT."""
    cfg, _ = load_production_terramechanic_config()
    core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
    jn = [cfg.left_wheel_joint, cfg.right_wheel_joint, cfg.left_steering_joint, cfg.right_steering_joint]
    q = np.array([0.0, 0.0, 0.0, 1.0])
    w = np.zeros(3)
    a = np.array([0.0, 0.0, 9.81])

    for i in range(501):
        t = i * 0.01
        core.process_imu(q, w, a, t)
        core.process_joint_state(jn, [(0.5 * t) / core.r_eff, (0.5 * t) / core.r_eff, 0.0, 0.0], t)
        if i % 2 == 0:
            core.build_odometry_output(t)
    x_before = core.x
    assert x_before > 2.4

    # Stop joint_states for 2.0 s while keeping 50 Hz publish timer running
    out_stale = None
    for j in range(1, 101):
        t = 5.0 + j * 0.02
        core.process_imu(q, w, a, t)
        out_stale = core.build_odometry_output(t)
    assert out_stale is not None
    # May integrate at most the 0.5 s freshness timeout (~0.25 m), NOT full 1.0 m!
    assert (core.x - x_before) <= 0.26
    assert core.joint_state_stale is True
    assert core.last_odom_valid is False
    assert core.is_zupt is False  # stale telemetry MUST stay distinct from observed ZUPT!
    assert out_stale.vel_var >= 1e6
    assert out_stale.linear_velocity == 0.0

    # Recovery after joint_states resume
    core.process_joint_state(jn, [(0.5 * 7.0) / core.r_eff, (0.5 * 7.0) / core.r_eff, 0.0, 0.0], 7.02)
    out_rec = core.build_odometry_output(7.04)
    assert out_rec is not None
    assert core.joint_state_stale is False
    assert core.last_odom_valid is True


def test_defect_a_stale_imu_flagged_separately():
    cfg, _ = load_production_terramechanic_config()
    core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
    jn = [cfg.left_wheel_joint, cfg.right_wheel_joint, cfg.left_steering_joint, cfg.right_steering_joint]
    core.process_imu(np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), np.array([0.0, 0.0, 9.81]), 0.0)
    core.process_joint_state(jn, [0.0, 0.0, 0.0, 0.0], 0.0)
    core.build_odometry_output(0.02)
    core.process_joint_state(jn, [0.0, 0.0, 0.0, 0.0], 1.0)
    core.build_odometry_output(1.0)
    assert core.imu_stale is True
    assert core.joint_state_stale is False


def test_defect_b_nonfinite_and_missing_positions_clear_prior_diag():
    cfg, _ = load_production_terramechanic_config()
    core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
    jn = [cfg.left_wheel_joint, cfg.right_wheel_joint, cfg.left_steering_joint, cfg.right_steering_joint]
    core.process_joint_state(jn, [0.0, 0.0, 0.0, 0.0], 0.0)
    assert core.process_joint_state(jn, [0.5, 0.5, 0.0, 0.0], 0.01)  # triggers accel limiter!
    assert core.last_accel_limited["left"] is True
    # Now send non-finite wheel position -> MUST clear accel_limited and wheel_complete!
    assert not core.process_joint_state(jn, [float("nan"), 0.5, 0.0, 0.0], 0.02)
    assert core.last_js_reject_reason == "non_finite_joint_position"
    assert core.last_accel_limited["left"] is False
    assert core.last_js_dt_s is None
    # Missing steering joint -> rejected cleanly
    assert not core.process_joint_state([cfg.left_wheel_joint], [0.6], 0.03)
    assert core.last_js_reject_reason == "missing_joints"
    assert core.last_js_wheel_complete is False


def test_defect_b_timestamp_domain_transition_logic():
    """Missing init -> valid header (re-anchor!) -> missing header (REJECTED!)."""
    # Exercise exact state-machine logic via lightweight stub mirroring TerramechanicOdometryNode._select_timestamp
    import ugv_terramechanics.terramechanic_odometry as mod

    class _Stub:
        def __init__(self, ts_source="header_stamp"):
            self._timestamp_source = ts_source
            self._ts_fallback_counts = {}
            self._active_clock_domain = {}
            self._ns = 1_000_000_000
            cfg, _ = load_production_terramechanic_config()
            self.core = TerramechanicOdometryCore(cfg, logger=None, start_time_s=0.0)
            self.core.initialized = True
            self.core.last_odom_time = 1.0

        def _now_ns(self):
            self._ns += 10_000_000
            return self._ns

    stub = _Stub("header_stamp")
    # 1. Missing initial header -> reception_clock_fallback
    s1, _, _, _, src1, fb1 = mod.TerramechanicOdometryNode._select_timestamp(stub, "joint_states", _FakeMsg(0))
    assert s1 > 0 and src1 == "reception_clock_fallback" and fb1 == "missing_or_zero_header"
    assert stub._active_clock_domain["joint_states"] == "reception_clock_fallback"

    # 2. Valid header arrives -> explicitly transitions & re-anchors core!
    s2, _, _, _, src2, fb2 = mod.TerramechanicOdometryNode._select_timestamp(stub, "joint_states", _FakeMsg(5_000_000_000))
    assert s2 == 5_000_000_000 and src2 == "header_stamp" and fb2 == "reanchor_to_header_stamp"
    assert stub._active_clock_domain["joint_states"] == "header_stamp"
    assert stub.core.initialized is False

    # 3. Missing header AFTER valid header domain -> REJECTED!
    s3, _, _, _, src3, fb3 = mod.TerramechanicOdometryNode._select_timestamp(stub, "joint_states", _FakeMsg(0))
    assert s3 == -1 and fb3 == "missing_header_after_header_domain"
    assert stub._active_clock_domain["joint_states"] == "header_stamp"

    # 4. Legacy reception_clock option remains preserved
    leg = _Stub("reception_clock")
    sl, _, _, _, srcl, fbl = mod.TerramechanicOdometryNode._select_timestamp(leg, "joint_states", _FakeMsg(9_000_000_000))
    assert srcl == "reception_clock" and fbl == "legacy_reception_clock" and sl != 9_000_000_000


def test_p0_ownership_and_non_overwriting_run_dir(tmp_path: Path):
    assert verify_owned_proc({"pid": 123, "start_ticks": 999}, current_start_ticks=999)
    assert not verify_owned_proc({"pid": 123, "start_ticks": 999}, current_start_ticks=1000)
    assert not verify_owned_proc({"pid": 123, "start_ticks": None}, current_start_ticks=999)

    d1 = allocate_unique_run_dir(tmp_path, "expA")
    (d1 / "marker.txt").write_text("keep")
    d2 = allocate_unique_run_dir(tmp_path, "expA")
    assert d1 != d2
    assert (d1 / "marker.txt").read_text() == "keep"
