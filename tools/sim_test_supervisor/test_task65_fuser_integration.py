#!/usr/bin/env python3
"""Task 65 P3: Actual compiled FuserNode lifecycle integration test (ROS_DOMAIN_ID=99).

Exercises the REAL production `ugv_estimation/fuser_node` executable publication path:
  - /imu/data_filtered -> /terramechanic_odom -> /odometry/filtered & /fuser/stall_gate_diag
Zero mocks, zero standalone header reimplementation.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path

import pytest
import rclpy
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from std_msgs.msg import String


def _set_state(node: Node, ns: str, tid: int, timeout_s: float = 5.0) -> bool:
    cli = node.create_client(ChangeState, f"/{ns}/factor_graph_fuser/change_state")
    assert cli.wait_for_service(timeout_sec=timeout_s), f"Service /{ns}/factor_graph_fuser/change_state unavailable"
    req = ChangeState.Request()
    req.transition.id = tid
    fut = cli.call_async(req)
    t0 = time.monotonic()
    while not fut.done() and (time.monotonic() - t0) < timeout_s:
        rclpy.spin_once(node, timeout_sec=0.05)
    ok = fut.done() and fut.result() is not None and bool(fut.result().success)
    node.destroy_client(cli)
    return ok


def _mk_imu(t_s: float, wz: float = 0.0) -> Imu:
    m = Imu()
    sec = int(math.floor(t_s))
    m.header.stamp.sec = sec
    m.header.stamp.nanosec = int(round((t_s - sec) * 1e9))
    m.header.frame_id = "imu_link"
    m.orientation.w = 1.0
    m.angular_velocity.z = wz
    m.linear_acceleration.z = 9.81
    return m


def _mk_wheel(t_s: float, vx: float, wk: float = 0.0, var: float = 0.01) -> Odometry:
    m = Odometry()
    sec = int(math.floor(t_s))
    m.header.stamp.sec = sec
    m.header.stamp.nanosec = int(round((t_s - sec) * 1e9))
    m.header.frame_id = "odom"
    m.child_frame_id = "base_footprint"
    m.twist.twist.linear.x = vx
    m.twist.twist.angular.z = wk
    m.twist.covariance[0] = var
    return m


def _mk_clock(t_s: float) -> Clock:
    c = Clock()
    sec = int(math.floor(t_s))
    c.clock.sec = sec
    c.clock.nanosec = int(round((t_s - sec) * 1e9))
    return c


def _spawn_fuser(ns: str, enable_gate: bool = True) -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("ROS_DOMAIN_ID", "99")
    return subprocess.Popen(
        [
            "ros2", "run", "ugv_estimation", "fuser_node",
            "--ros-args", "-r", f"__ns:=/{ns}", "-r", f"__node:=factor_graph_fuser",
            "-r", "/imu/data_filtered:=imu/data_filtered",
            "-r", "/terramechanic_odom:=terramechanic_odom",
            "-r", "/odometry/filtered:=odometry/filtered",
            "-r", "/fuser/stall_gate_diag:=fuser/stall_gate_diag",
            "-r", "/trn/global_correction:=trn/global_correction",
            "-p", "use_sim_time:=true",
            "-p", "publish_diagnostics:=true",
            "-p", "local_keyframe_period_s:=0.0",
            "-p", f"enable_wheel_spin_stall_gate:={'true' if enable_gate else 'false'}",
        ],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _spin_for(node: Node, dur_s: float) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur_s:
        rclpy.spin_once(node, timeout_sec=0.02)


def test_real_fuser_node_all_12_contracts():
    """Run all 12 P3 contracts directly against compiled production `fuser_node` binaries."""
    # Only run when ROS_DOMAIN_ID == 99 or explicitly allowed (isolated from live fleet!)
    if os.environ.get("ROS_DOMAIN_ID", "0") != "99":
        pytest.skip("Run with ROS_DOMAIN_ID=99 to isolate live fuser_node integration test")

    rclpy.init()
    pa = _spawn_fuser("t65a", enable_gate=True)
    pb = _spawn_fuser("t65b", enable_gate=True)
    pc = _spawn_fuser("t65c", enable_gate=False)
    drv = rclpy.create_node("t65_p3_driver")
    try:
        odoms: dict[str, list[Odometry]] = {"t65a": [], "t65b": [], "t65c": []}
        diags: dict[str, list[dict]] = {"t65a": [], "t65b": [], "t65c": []}
        pubs = {}
        clk_pub = drv.create_publisher(Clock, "/clock", 20)
        for ns in ("t65a", "t65b", "t65c"):
            pubs[(ns, "imu")] = drv.create_publisher(Imu, f"/{ns}/imu/data_filtered", 20)
            pubs[(ns, "w")] = drv.create_publisher(Odometry, f"/{ns}/terramechanic_odom", 20)
            drv.create_subscription(Odometry, f"/{ns}/odometry/filtered", lambda m, k=ns: odoms[k].append(m), 50)
            drv.create_subscription(String, f"/{ns}/fuser/stall_gate_diag", lambda m, k=ns: diags[k].append(json.loads(m.data)), 50)

        for ns in ("t65a", "t65b", "t65c"):
            assert _set_state(drv, ns, Transition.TRANSITION_CONFIGURE)
            assert _set_state(drv, ns, Transition.TRANSITION_ACTIVATE)
        _spin_for(drv, 0.3)

        # 1. Fresh initialization on all 3 instances with deterministic /clock
        t = 100.0
        clk_pub.publish(_mk_clock(t))
        _spin_for(drv, 0.05)
        for ns in ("t65a", "t65b", "t65c"):
            pubs[(ns, "imu")].publish(_mk_imu(t, 0.0))
            pubs[(ns, "w")].publish(_mk_wheel(t, 0.0, 0.0))
        _spin_for(drv, 0.25)
        assert len(odoms["t65a"]) >= 1 and len(diags["t65a"]) >= 1
        assert all(math.isfinite(odoms["t65a"][-1].twist.covariance[0]) for _ in [0])

        # 2. Normal valid input (straight cruising on t65a, t65b, t65c)
        for _ in range(15):
            t += 0.05
            clk_pub.publish(_mk_clock(t))
            for ns in ("t65a", "t65b", "t65c"):
                pubs[(ns, "imu")].publish(_mk_imu(t, 0.0))
                pubs[(ns, "w")].publish(_mk_wheel(t, 0.40, 0.0))
            _spin_for(drv, 0.025)
        x_norm = odoms["t65a"][-1].pose.pose.position.x
        assert x_norm > 0.20, f"expected forward progress, got {x_norm}"
        assert abs(odoms["t65a"][-1].twist.twist.linear.x - 0.40) < 1e-6

        # 3. Active suppression on t65a ONLY (t65b cruises normally -> tests #8 multi-instance isolation; t65c disabled -> #12)
        for _ in range(80):
            t += 0.05
            clk_pub.publish(_mk_clock(t))
            pubs[("t65a", "imu")].publish(_mk_imu(t, 0.001))
            pubs[("t65a", "w")].publish(_mk_wheel(t, 0.20, 0.04))
            pubs[("t65b", "imu")].publish(_mk_imu(t, 0.038))
            pubs[("t65b", "w")].publish(_mk_wheel(t, 0.20, 0.04))
            pubs[("t65c", "imu")].publish(_mk_imu(t, 0.001))
            pubs[("t65c", "w")].publish(_mk_wheel(t, 0.20, 0.04))
            _spin_for(drv, 0.025)
        _spin_for(drv, 0.15)
        assert diags["t65a"][-1]["act"] is True, f"t65a should be active: {diags['t65a'][-1]}"
        assert abs(odoms["t65a"][-1].twist.twist.linear.x) < 1e-9, f"active twist must be 0.0, got {odoms['t65a'][-1].twist.twist.linear.x}"
        # Multi-instance isolation: t65b NOT suppressed!
        assert diags["t65b"][-1]["act"] is False
        assert abs(odoms["t65b"][-1].twist.twist.linear.x - 0.20) < 1e-6
        # Disabled gate (t65c): NOT suppressed!
        assert diags["t65c"][-1]["act"] is False
        assert abs(odoms["t65c"][-1].twist.twist.linear.x - 0.20) < 1e-6

        # 4. Re-anchor after wheel blackout (> 1.0 s gap) while gate IS ACTIVE (P1.5!)
        t += 1.5
        clk_pub.publish(_mk_clock(t))
        pubs[("t65a", "imu")].publish(_mk_imu(t, 0.001))
        pubs[("t65a", "w")].publish(_mk_wheel(t, 0.469, 0.04))
        _spin_for(drv, 0.2)
        d_re = diags["t65a"][-1]
        o_re = odoms["t65a"][-1]
        assert d_re["evt"] == "anchor" and d_re["rsn"] == "reanchor_only"
        assert d_re["act"] is True
        # THIS is the exact P1.5 defect assertion (checks diag eff_vx AND published twist!)
        assert abs(d_re["eff_vx"]) < 1e-9, f"P1.5 RE-ANCHOR VIOLATION: diag eff_vx={d_re['eff_vx']} while act=True"
        assert abs(o_re.twist.twist.linear.x) < 1e-9, f"P1.5 RE-ANCHOR VIOLATION: twist={o_re.twist.twist.linear.x} while act=True"

        # 9 & 10 & 11. Duplicate, reversed, and NaN invalid wheel payloads
        n_before = len(diags["t65a"])
        pubs[("t65a", "w")].publish(_mk_wheel(t, 0.30, 0.04))          # dup
        pubs[("t65a", "w")].publish(_mk_wheel(t - 0.2, 0.30, 0.04))    # rev
        pubs[("t65a", "w")].publish(_mk_wheel(t + 0.05, math.nan, 0.04))  # invalid
        _spin_for(drv, 0.2)
        rejs = [d for d in diags["t65a"][n_before:] if d["evt"] == "reject"]
        assert len(rejs) >= 3

        # 6. Wheel clock reset resets stall gate cleanly!
        t_rst = t - 5.0
        clk_pub.publish(_mk_clock(t_rst))
        pubs[("t65a", "w")].publish(_mk_wheel(t_rst, 0.20, 0.0))
        _spin_for(drv, 0.2)
        assert any(d["evt"] == "reset" for d in diags["t65a"][n_before:])
        assert diags["t65a"][-1]["act"] is False

        # 5. IMU clock reset also resets stall gate after re-priming!
        t = t_rst
        for _ in range(80):
            t += 0.05
            clk_pub.publish(_mk_clock(t))
            pubs[("t65a", "imu")].publish(_mk_imu(t, 0.001))
            pubs[("t65a", "w")].publish(_mk_wheel(t, 0.20, 0.04))
            _spin_for(drv, 0.02)
        assert diags["t65a"][-1]["act"] is True
        t_imu_rst = t - 5.0
        clk_pub.publish(_mk_clock(t_imu_rst))
        pubs[("t65a", "imu")].publish(_mk_imu(t_imu_rst, 0.0))
        _spin_for(drv, 0.15)
        # Advance > 0.2 s past last routine 5 Hz diagnostic timestamp so the new post-reset state emits
        pubs[("t65a", "w")].publish(_mk_wheel(t + 0.30, 0.20, 0.04))
        _spin_for(drv, 0.2)
        assert diags["t65a"][-1]["act"] is False and diags["t65a"][-1]["accum"] == 0.0

        # 7. Lifecycle deactivate/reactivate resets stall gate cleanly!
        t += 0.05
        clk_pub.publish(_mk_clock(t))
        pubs[("t65a", "imu")].publish(_mk_imu(t, 0.0))
        _spin_for(drv, 0.05)
        for _ in range(80):
            t += 0.05
            clk_pub.publish(_mk_clock(t))
            pubs[("t65a", "imu")].publish(_mk_imu(t, 0.001))
            pubs[("t65a", "w")].publish(_mk_wheel(t, 0.20, 0.04))
            _spin_for(drv, 0.02)
        assert diags["t65a"][-1]["act"] is True
        assert _set_state(drv, "t65a", Transition.TRANSITION_DEACTIVATE)
        assert _set_state(drv, "t65a", Transition.TRANSITION_ACTIVATE)
        _spin_for(drv, 0.15)
        t += 0.05
        clk_pub.publish(_mk_clock(t))
        pubs[("t65a", "imu")].publish(_mk_imu(t, 0.0))
        pubs[("t65a", "w")].publish(_mk_wheel(t, 0.20, 0.04))
        _spin_for(drv, 0.2)
        assert diags["t65a"][-1]["act"] is False
    finally:
        drv.destroy_node()
        for pr in (pa, pb, pc):
            pr.terminate()
            try: pr.wait(timeout=3)
            except Exception: pr.kill()
        rclpy.shutdown()
