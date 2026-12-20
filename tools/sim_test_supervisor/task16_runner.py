#!/usr/bin/env python3
"""Unified Task 16 bounded Gazebo experiment runner using Watchdog v3.

Captures all Phase 7 telemetry (source timestamps AND reception timestamps
separately; null for unstamped topics; no point clouds), tracks exact PID
resource usage (Phase 9), enforces Watchdog v3 reversal-safe progress and
settling-aware wheel stoppage verification, and guarantees zero-command cleanup.

Ground truth (/ground_truth/pose) is strictly isolated for evaluation and
Watchdog v3 supervision only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rclpy
from rclpy._rclpy_pybind11 import InvalidHandle, RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Pose, Twist, Vector3
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray
from tf2_msgs.msg import TFMessage

from tools.sim_test_supervisor import (
    SimulationWatchdogV3,
    TelemetrySampleV3,
    WatchdogConfigV3,
    run_supervised_loop_v3,
)


def _quat_to_rpy(q) -> Tuple[float, float, float]:
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def _stamp_s(stamp) -> Optional[float]:
    val = stamp.sec + stamp.nanosec * 1e-9
    return val if val > 0.0 else None


def _read_proc(pid: int) -> Optional[Tuple[int, int]]:
    try:
        rss_kib = 0
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kib = int(line.split()[1])
                    break
        with open(f"/proc/{pid}/stat") as f:
            parts = f.read().rsplit(")", 1)[1].split()
            ticks = int(parts[11]) + int(parts[12])
        return rss_kib, ticks
    except Exception:
        return None


def _safe_spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    except (RCLError, InvalidHandle):
        if rclpy.ok():
            raise


# =====================================================================
# Bounded Unobstructed Motion Profiles (stay far clear of x=15.605 m!)
# =====================================================================
def get_profile(name: str) -> Tuple[float, callable]:
    if name == "task15_10phase":
        def fn(t: float):
            if t < 4.0:   return "stationary", 0.0, 0.0
            if t < 10.0:  return "straight", 0.25, 0.0
            if t < 15.0:  return "gentle_left", 0.25, 0.04
            if t < 20.0:  return "gentle_right", 0.25, -0.04
            if t < 25.0:  return "sat_left", 0.25, 0.10
            if t < 30.0:  return "sat_right", 0.25, -0.10
            if t < 35.0:  return "rev_straight", -0.25, 0.0
            if t < 40.0:  return "rev_left", -0.25, 0.05
            if t < 45.0:  return "rev_right", -0.25, -0.05
            return "final_stationary", 0.0, 0.0
        return 52.0, fn

    if name == "A_stationary_300s":
        return 300.0, (lambda t: ("stationary", 0.0, 0.0))

    if name == "B_low_speed_180s":
        def fn(t: float):
            if t < 10.0 or t >= 170.0:
                return "stationary", 0.0, 0.0
            # 20s legs alternating fwd/rev (+5m / -5m) with 6s pauses -> bounded [0, 5.5] m
            c = (t - 10.0) % 52.0
            if c < 20.0:  return "fwd_low", 0.25, 0.0
            if c < 26.0:  return "pause_mid", 0.0, 0.0
            if c < 46.0:  return "rev_low", -0.25, 0.0
            return "pause_end", 0.0, 0.0
        return 180.0, fn

    if name == "C_steer_rev_180s":
        def fn(t: float):
            if t < 10.0 or t >= 170.0:
                return "stationary", 0.0, 0.0
            c = (t - 10.0) % 40.0
            if c < 10.0:  return "fwd_left", 0.25, 0.06
            if c < 20.0:  return "rev_right", -0.25, -0.06
            if c < 30.0:  return "fwd_right", 0.25, -0.06
            return "rev_left", -0.25, 0.06
        return 180.0, fn

    if name == "D_start_stop_180s":
        def fn(t: float):
            if t < 10.0 or t >= 170.0:
                return "stationary", 0.0, 0.0
            idx = int((t - 10.0) // 15.0)
            c = (t - 10.0) % 15.0
            sgn = 1.0 if idx % 2 == 0 else -1.0
            if c < 8.0:
                return ("burst_fwd" if sgn > 0 else "burst_rev"), 0.30 * sgn, 0.0
            return "stop_hold", 0.0, 0.0
        return 180.0, fn

    if name in ("E_mixed_600s", "F_mixed_repeat_600s"):
        def fn(t: float):
            # 0..60: initial stationary
            if t < 60.0:   return "stat_init", 0.0, 0.0
            # 60..160: gentle fwd/rev shuttle (x within [0, 6.5] m)
            if t < 160.0:
                c = (t - 60.0) % 50.0
                if c < 20.0: return "shuttle_fwd", 0.30, 0.0
                if c < 25.0: return "shuttle_pause", 0.0, 0.0
                if c < 45.0: return "shuttle_rev", -0.30, 0.0
                return "shuttle_pause", 0.0, 0.0
            # 160..280: steering & reversals around origin
            if t < 280.0:
                c = (t - 160.0) % 40.0
                if c < 10.0: return "steer_fwd_l", 0.28, 0.08
                if c < 20.0: return "steer_rev_r", -0.28, -0.08
                if c < 30.0: return "steer_fwd_r", 0.28, -0.08
                return "steer_rev_l", -0.28, 0.08
            # 280..340: mid stationary
            if t < 340.0:  return "stat_mid", 0.0, 0.0
            # 340..440: repeated start/stop bursts alternating fwd/rev
            if t < 440.0:
                idx = int((t - 340.0) // 16.0)
                c = (t - 340.0) % 16.0
                sgn = 1.0 if idx % 2 == 0 else -1.0
                if c < 9.0: return ("ss_fwd" if sgn > 0 else "ss_rev"), 0.35 * sgn, 0.0
                return "ss_stop", 0.0, 0.0
            # 440..540: saturated steering & reverse arcs
            if t < 540.0:
                c = (t - 440.0) % 50.0
                if c < 12.0: return "sat_fwd_l", 0.25, 0.10
                if c < 25.0: return "sat_rev_l", -0.25, 0.10
                if c < 37.0: return "sat_fwd_r", 0.25, -0.10
                return "sat_rev_r", -0.25, -0.10
            # 540..600: final stationary
            return "stat_end", 0.0, 0.0
        return 600.0, fn

    if name == "G_wide_explore_300s":
        def fn(t: float):
            if t < 10.0:   return "stat_init", 0.0, 0.0
            if t < 36.0:   return "arc_left_north", 0.45, 0.12
            if t < 76.0:   return "straight_west_1", 0.45, 0.0
            if t < 102.0:  return "arc_left_south", 0.45, 0.12
            if t < 130.0:  return "straight_east_1", 0.45, 0.0
            if t < 156.0:  return "arc_right_south", 0.45, -0.12
            if t < 196.0:  return "straight_west_2", 0.45, 0.0
            if t < 222.0:  return "arc_right_north", 0.45, -0.12
            if t < 262.0:  return "straight_east_2", 0.45, 0.0
            if t < 288.0:  return "arc_left_end", 0.40, 0.08
            return "stat_end", 0.0, 0.0
        return 300.0, fn

    raise ValueError(f"Unknown profile: {name}")


class Task16RecorderNode(Node):
    def __init__(self) -> None:
        super().__init__("task16_supervisor_recorder")
        self.lock = threading.Lock()
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        self.sim_s: Optional[float] = None
        self.gt: Optional[Tuple[float, float, float, float, float, float]] = None
        self.gt_recv_s: Optional[float] = None
        self.gt_seq = 0
        self.joint_seq = 0
        self.joints: Dict[str, Tuple[float, float]] = {}
        self.joints_src_s: Optional[float] = None
        self.joints_recv_s: Optional[float] = None

        self.imu: Optional[Dict] = None
        self.imu_filt: Optional[Dict] = None
        self.terra_odom: Optional[Dict] = None
        self.filt_odom: Optional[Dict] = None
        self.tf_map_odom: Optional[Tuple[float, float, float]] = None
        self.tf_parents: Dict[str, set] = {}
        self.tf_static_parents: Dict[str, set] = {}

        self.slip_ratio: Optional[float] = None
        self.stall_active: Optional[bool] = None
        self.zupt_active: Optional[bool] = None
        self.r_eff: Optional[float] = None
        self.sinkage: Optional[float] = None
        self.omega_fused: Optional[float] = None
        self.omega_imu: Optional[float] = None
        self.omega_kinem: Optional[float] = None
        self.trn_quality: Optional[float] = None
        self.trn_corr_count = 0
        self.last_trn_corr: Optional[Tuple[float, float, float]] = None
        self.steer_cmd: Optional[Tuple[float, float]] = None
        self.wheel_cmd: Optional[Tuple[float, float]] = None

        # Integrity counters
        self.msg_counts: Dict[str, int] = {}
        self.bad_counts: Dict[str, int] = {}
        self.dup_stamp_counts: Dict[str, int] = {}
        self._last_stamps: Dict[str, float] = {}
        self.clock_resets = 0
        self._last_clk: Optional[float] = None

        self.create_subscription(Clock, "/clock", self._clock_cb, be)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 20)
        self.create_subscription(Imu, "/imu", lambda m: self._imu_cb("imu", m), be)
        self.create_subscription(Imu, "/imu/data_filtered", lambda m: self._imu_cb("imu_filt", m), be)
        self.create_subscription(Odometry, "/terramechanic_odom", lambda m: self._odom_cb("terra_odom", m), 20)
        self.create_subscription(Odometry, "/odometry/filtered", lambda m: self._odom_cb("filt_odom", m), 20)
        self.create_subscription(TFMessage, "/tf", lambda m: self._tf_cb(m, False), 50)
        self.create_subscription(TFMessage, "/tf_static", lambda m: self._tf_cb(m, True),
                                 QoSProfile(depth=20, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
                                            reliability=ReliabilityPolicy.RELIABLE))

        self.create_subscription(Float64, "/terramechanic/slip_ratio", lambda m: self._scalar("slip_ratio", float(m.data)), 10)
        self.create_subscription(Bool, "/terramechanic/stall_active", lambda m: self._scalar("stall_active", bool(m.data)), 10)
        self.create_subscription(Bool, "/terramechanic/zupt_active", lambda m: self._scalar("zupt_active", bool(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/r_eff", lambda m: self._scalar("r_eff", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/sinkage", lambda m: self._scalar("sinkage", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_fused", lambda m: self._scalar("omega_fused", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_imu", lambda m: self._scalar("omega_imu", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_kinem", lambda m: self._scalar("omega_kinem", float(m.data)), 10)
        self.create_subscription(Float64, "/trn/match_quality", lambda m: self._scalar("trn_quality", float(m.data)), 10)
        self.create_subscription(Vector3, "/trn/correction", self._trn_corr_cb, 10)
        self.create_subscription(Float64MultiArray, "/forward_position_controller/commands", self._st_cmd_cb, 10)
        self.create_subscription(Float64MultiArray, "/forward_velocity_controller/commands", self._wh_cmd_cb, 10)

    def _inc(self, d: Dict[str, int], k: str) -> None:
        d[k] = d.get(k, 0) + 1

    def _check_stamp(self, key: str, src_s: Optional[float]) -> None:
        if src_s is None:
            return
        prev = self._last_stamps.get(key)
        if prev is not None and abs(src_s - prev) < 1e-9:
            self._inc(self.dup_stamp_counts, key)
        self._last_stamps[key] = src_s

    def _scalar(self, attr: str, val) -> None:
        with self.lock:
            self._inc(self.msg_counts, attr)
            if isinstance(val, float) and not math.isfinite(val):
                self._inc(self.bad_counts, attr)
            setattr(self, attr, val)

    def _clock_cb(self, m: Clock) -> None:
        s = m.clock.sec + m.clock.nanosec * 1e-9
        with self.lock:
            self._inc(self.msg_counts, "clock")
            if self._last_clk is not None and s < self._last_clk - 1e-6:
                self.clock_resets += 1
            self._last_clk = s
            self.sim_s = s

    def _gt_cb(self, m: Pose) -> None:
        r, p, y = _quat_to_rpy(m.orientation)
        vals = (m.position.x, m.position.y, m.position.z, r, p, y)
        with self.lock:
            self._inc(self.msg_counts, "gt")
            if not all(math.isfinite(v) for v in vals):
                self._inc(self.bad_counts, "gt")
                return
            self.gt = vals
            self.gt_recv_s = self.sim_s
            self.gt_seq += 1

    def _js_cb(self, m: JointState) -> None:
        src = _stamp_s(m.header.stamp)
        with self.lock:
            self._inc(self.msg_counts, "joint_states")
            self._check_stamp("joint_states", src)
            for i, name in enumerate(m.name):
                pos = m.position[i] if i < len(m.position) else math.nan
                vel = m.velocity[i] if i < len(m.velocity) else math.nan
                if not (math.isfinite(pos) and math.isfinite(vel)):
                    self._inc(self.bad_counts, "joint_states")
                self.joints[name] = (pos, vel)
            self.joints_src_s = src
            self.joints_recv_s = self.sim_s
            self.joint_seq += 1

    def _imu_cb(self, key: str, m: Imu) -> None:
        src = _stamp_s(m.header.stamp)
        q = m.orientation
        a = m.linear_acceleration
        w = m.angular_velocity
        q_norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        a_mag = math.sqrt(a.x*a.x + a.y*a.y + a.z*a.z)
        with self.lock:
            self._inc(self.msg_counts, key)
            self._check_stamp(key, src)
            if not (math.isfinite(q_norm) and math.isfinite(a_mag) and math.isfinite(w.z)):
                self._inc(self.bad_counts, key)
                return
            setattr(self, key, {
                "src_s": src, "recv_s": self.sim_s, "q_norm": q_norm,
                "ax": a.x, "ay": a.y, "az": a.z, "a_mag": a_mag, "gz": w.z,
            })

    def _odom_cb(self, key: str, m: Odometry) -> None:
        src = _stamp_s(m.header.stamp)
        p = m.pose.pose.position
        r, pi, y = _quat_to_rpy(m.pose.pose.orientation)
        tw = m.twist.twist
        vals = (p.x, p.y, p.z, r, pi, y, tw.linear.x, tw.angular.z)
        with self.lock:
            self._inc(self.msg_counts, key)
            self._check_stamp(key, src)
            if not all(math.isfinite(v) for v in vals):
                self._inc(self.bad_counts, key)
                return
            setattr(self, key, {
                "src_s": src, "recv_s": self.sim_s,
                "x": p.x, "y": p.y, "z": p.z, "roll": r, "pitch": pi, "yaw": y,
                "vx": tw.linear.x, "wz": tw.angular.z,
            })

    def _tf_cb(self, m: TFMessage, is_static: bool) -> None:
        with self.lock:
            store = self.tf_static_parents if is_static else self.tf_parents
            for tr in m.transforms:
                p, c = tr.header.frame_id, tr.child_frame_id
                store.setdefault(c, set()).add(p)
                if not is_static and p == "map" and c == "odom":
                    t = tr.transform.translation
                    _, _, yaw = _quat_to_rpy(tr.transform.rotation)
                    self.tf_map_odom = (t.x, t.y, yaw)

    def _trn_corr_cb(self, m: Vector3) -> None:
        with self.lock:
            self._inc(self.msg_counts, "trn_corr")
            self.trn_corr_count += 1
            self.last_trn_corr = (m.x, m.y, m.z)

    def _st_cmd_cb(self, m: Float64MultiArray) -> None:
        if len(m.data) >= 2:
            with self.lock:
                self.steer_cmd = (float(m.data[0]), float(m.data[1]))

    def _wh_cmd_cb(self, m: Float64MultiArray) -> None:
        if len(m.data) >= 2:
            with self.lock:
                self.wheel_cmd = (float(m.data[0]), float(m.data[1]))

    def snap(self) -> Dict:
        with self.lock:
            return {
                "sim_s": self.sim_s, "gt": self.gt, "gt_recv_s": self.gt_recv_s, "gt_seq": self.gt_seq,
                "joint_seq": self.joint_seq, "joints": dict(self.joints),
                "joints_src_s": self.joints_src_s, "joints_recv_s": self.joints_recv_s,
                "imu": dict(self.imu) if self.imu else None,
                "imu_filt": dict(self.imu_filt) if self.imu_filt else None,
                "terra_odom": dict(self.terra_odom) if self.terra_odom else None,
                "filt_odom": dict(self.filt_odom) if self.filt_odom else None,
                "tf_map_odom": self.tf_map_odom,
                "slip_ratio": self.slip_ratio, "stall_active": self.stall_active,
                "zupt_active": self.zupt_active, "r_eff": self.r_eff, "sinkage": self.sinkage,
                "omega_fused": self.omega_fused, "omega_imu": self.omega_imu,
                "omega_kinem": self.omega_kinem, "trn_quality": self.trn_quality,
                "trn_corr_count": self.trn_corr_count,
                "steer_cmd": self.steer_cmd, "wheel_cmd": self.wheel_cmd,
            }

    def integrity_report(self) -> Dict:
        with self.lock:
            all_parents: Dict[str, set] = {}
            for src in (self.tf_parents, self.tf_static_parents):
                for child, ps in src.items():
                    all_parents.setdefault(child, set()).update(ps)
            conflicts = {c: sorted(ps) for c, ps in all_parents.items() if len(ps) > 1}
            return {
                "msg_counts": dict(self.msg_counts),
                "bad_counts": dict(self.bad_counts),
                "dup_stamp_counts": dict(self.dup_stamp_counts),
                "clock_resets": self.clock_resets,
                "tf_conflicts": conflicts,
            }

    def publish_cmd(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def zero_cmd(self) -> None:
        self.publish_cmd(0.0, 0.0)


def _compose_map_pose(tf_mo, odom) -> Optional[Tuple[float, float, float]]:
    if tf_mo is None or odom is None:
        return None
    mx, my, myaw = tf_mo
    c, s = math.cos(myaw), math.sin(myaw)
    x = mx + c * odom["x"] - s * odom["y"]
    y = my + s * odom["x"] + c * odom["y"]
    yaw = math.atan2(math.sin(myaw + odom["yaw"]), math.cos(myaw + odom["yaw"]))
    return x, y, yaw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pid-map", default="")
    ap.add_argument("--sample-period", type=float, default=0.5)
    ap.add_argument("--res-period", type=float, default=2.0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    duration_s, profile_fn = get_profile(args.profile)

    # Parse tracked PIDs (format: name=pid,name=pid)
    tracked_pids: Dict[str, int] = {"supervisor_recorder": os.getpid()}
    if args.pid_map:
        for item in args.pid_map.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                if v.strip().isdigit():
                    tracked_pids[k.strip()] = int(v.strip())

    stop_flag = threading.Event()
    prev_sig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _s, _f: stop_flag.set())

    rclpy.init()
    node = Task16RecorderNode()
    spin_t = threading.Thread(target=_safe_spin, args=(node,), daemon=True)
    spin_t.start()

    t_w = time.monotonic()
    while not stop_flag.is_set() and time.monotonic() - t_w < 12.0:
        sn = node.snap()
        if sn["sim_s"] is not None and sn["gt"] is not None and sn["joint_seq"] > 0:
            break
        time.sleep(0.05)

    sim_t0 = node.snap()["sim_s"]
    wall_t0 = time.monotonic()
    wd = SimulationWatchdogV3(
        WatchdogConfigV3(
            max_wall_duration_s=duration_s + 60.0,
            max_sim_duration_s=duration_s + 10.0,
            planned_sim_duration_s=duration_s,
            immobilization_window_s=4.5,
            oscillation_window_s=18.0,
            oscillation_min_span_m=0.30,
            max_reversals_without_progress=3,
            min_displacement_m=0.12,
            min_cumulative_disp_m=0.12,
            startup_grace_s=1.2,
            telemetry_timeout_s=3.0,
            sim_pause_timeout_s=4.0,
        )
    )

    samples: List[Dict] = []
    res_rows: List[Dict] = []
    last_s = [None]
    last_r = [None]
    last_ph = ["init"]

    def _wtup(js: Dict):
        keys = ("base_back_left_wheel_joint", "base_back_right_wheel_joint",
                "base_front_left_wheel_joint", "base_front_right_wheel_joint")
        vs = [js[k][1] for k in keys if k in js]
        return tuple(vs) if len(vs) == 4 else None

    def poll() -> TelemetrySampleV3:
        sn = node.snap()
        rel = (sn["sim_s"] - sim_t0) if (sn["sim_s"] is not None and sim_t0 is not None) else 0.0
        ph, v, w = profile_fn(max(0.0, rel))
        last_ph[0] = ph
        gt = sn["gt"]
        return TelemetrySampleV3(
            wall_s=time.monotonic(), sim_s=sn["sim_s"],
            gt_x=gt[0] if gt else None, gt_y=gt[1] if gt else None, gt_yaw=gt[5] if gt else None,
            cmd_v=v, cmd_w=w, telemetry_seq=sn["gt_seq"],
            wheel_velocities_rad_s=_wtup(sn["joints"]), joint_seq=sn["joint_seq"],
        )

    def on_sample(s: TelemetrySampleV3, st) -> None:
        if s.sim_s is None or sim_t0 is None:
            return
        rel = s.sim_s - sim_t0
        if st.terminated or last_s[0] is None or (rel - last_s[0]) >= args.sample_period:
            last_s[0] = rel
            sn = node.snap()
            gt = sn["gt"]
            js = sn["joints"]
            to = sn["terra_odom"]
            fo = sn["filt_odom"]
            mp = _compose_map_pose(sn["tf_map_odom"], fo)
            im = sn["imu"]
            imf = sn["imu_filt"]
            sc = sn["steer_cmd"]
            wc = sn["wheel_cmd"]
            samples.append({
                "sim_rel_s": round(rel, 3), "sim_s": round(s.sim_s, 3), "wall_rel_s": round(s.wall_s - wall_t0, 3),
                "phase": last_ph[0], "cmd_v": round(s.cmd_v, 3), "cmd_w": round(s.cmd_w, 3),
                "gt_x": round(gt[0], 4) if gt else None, "gt_y": round(gt[1], 4) if gt else None,
                "gt_z": round(gt[2], 4) if gt else None,
                "gt_roll_deg": round(math.degrees(gt[3]), 3) if gt else None,
                "gt_pitch_deg": round(math.degrees(gt[4]), 3) if gt else None,
                "gt_yaw_deg": round(math.degrees(gt[5]), 3) if gt else None,
                "js_src_s": round(sn["joints_src_s"], 3) if sn["joints_src_s"] is not None else None,
                "js_recv_s": round(sn["joints_recv_s"], 3) if sn["joints_recv_s"] is not None else None,
                "fl_steer_deg": round(math.degrees(js["base_front_left_steering_joint"][0]), 3) if "base_front_left_steering_joint" in js else None,
                "fr_steer_deg": round(math.degrees(js["base_front_right_steering_joint"][0]), 3) if "base_front_right_steering_joint" in js else None,
                "bl_vel": round(js["base_back_left_wheel_joint"][1], 4) if "base_back_left_wheel_joint" in js else None,
                "br_vel": round(js["base_back_right_wheel_joint"][1], 4) if "base_back_right_wheel_joint" in js else None,
                "fl_vel": round(js["base_front_left_wheel_joint"][1], 4) if "base_front_left_wheel_joint" in js else None,
                "fr_vel": round(js["base_front_right_wheel_joint"][1], 4) if "base_front_right_wheel_joint" in js else None,
                "cmd_steer_j0_deg": round(math.degrees(sc[0]), 3) if sc else None,
                "cmd_steer_j1_deg": round(math.degrees(sc[1]), 3) if sc else None,
                "cmd_wheel_j0": round(wc[0], 4) if wc else None,
                "cmd_wheel_j1": round(wc[1], 4) if wc else None,
                "imu_src_s": round(im["src_s"], 3) if (im and im["src_s"] is not None) else None,
                "imu_recv_s": round(im["recv_s"], 3) if (im and im["recv_s"] is not None) else None,
                "imu_gz": round(im["gz"], 5) if im else None,
                "imu_a_mag": round(im["a_mag"], 4) if im else None,
                "imu_q_norm": round(im["q_norm"], 6) if im else None,
                "imuf_q_norm": round(imf["q_norm"], 6) if imf else None,
                "terra_src_s": round(to["src_s"], 3) if (to and to["src_s"] is not None) else None,
                "terra_recv_s": round(to["recv_s"], 3) if (to and to["recv_s"] is not None) else None,
                "terra_x": round(to["x"], 4) if to else None, "terra_y": round(to["y"], 4) if to else None,
                "terra_yaw_deg": round(math.degrees(to["yaw"]), 3) if to else None,
                "terra_vx": round(to["vx"], 4) if to else None, "terra_wz": round(to["wz"], 4) if to else None,
                "filt_src_s": round(fo["src_s"], 3) if (fo and fo["src_s"] is not None) else None,
                "filt_recv_s": round(fo["recv_s"], 3) if (fo and fo["recv_s"] is not None) else None,
                "filt_x": round(fo["x"], 4) if fo else None, "filt_y": round(fo["y"], 4) if fo else None,
                "filt_yaw_deg": round(math.degrees(fo["yaw"]), 3) if fo else None,
                "map_x": round(mp[0], 4) if mp else None, "map_y": round(mp[1], 4) if mp else None,
                "map_yaw_deg": round(math.degrees(mp[2]), 3) if mp else None,
                "slip_ratio": round(sn["slip_ratio"], 4) if sn["slip_ratio"] is not None else None,
                "stall_active": sn["stall_active"],
                "zupt_active": sn["zupt_active"],
                "r_eff": round(sn["r_eff"], 5) if sn["r_eff"] is not None else None,
                "sinkage": round(sn["sinkage"], 5) if sn["sinkage"] is not None else None,
                "omega_fused": round(sn["omega_fused"], 4) if sn["omega_fused"] is not None else None,
                "omega_imu": round(sn["omega_imu"], 4) if sn["omega_imu"] is not None else None,
                "omega_kinem": round(sn["omega_kinem"], 4) if sn["omega_kinem"] is not None else None,
                "trn_quality": round(sn["trn_quality"], 4) if sn["trn_quality"] is not None else None,
                "trn_corr_count": sn["trn_corr_count"],
                "wd_status": st.reason.value,
            })

        if st.terminated or last_r[0] is None or (rel - last_r[0]) >= args.res_period:
            last_r[0] = rel
            trn_c = node.snap()["trn_corr_count"]
            for pname, pid in tracked_pids.items():
                pr = _read_proc(pid)
                if pr is not None:
                    res_rows.append({
                        "sim_rel_s": round(rel, 2),
                        "wall_rel_s": round(s.wall_s - wall_t0, 2),
                        "phase": last_ph[0],
                        "trn_corr_count": trn_c,
                        "proc": pname, "pid": pid,
                        "rss_kib": pr[0], "cpu_ticks": pr[1],
                    })

    final_st = run_supervised_loop_v3(
        wd, poll_fn=poll, publish_cmd_fn=node.publish_cmd, zero_cmd_fn=node.zero_cmd,
        should_stop_fn=stop_flag.is_set, zero_repeats=8, tick_s=0.05,
        on_sample_fn=on_sample, post_stop_max_samples=40, post_stop_sleep_s=0.1,
        stop_timeout_s=4.0, wheel_vel_threshold_rad_s=0.05, min_consecutive_stationary_samples=3,
    )

    integ = node.integrity_report()
    signal.signal(signal.SIGINT, prev_sig)
    if rclpy.ok():
        rclpy.shutdown()
    spin_t.join(timeout=2.0)
    node.destroy_node()

    # Save raw JSONL (local only) + compact resource CSV + run summary JSON
    raw_p = out / "samples.jsonl"
    with open(raw_p, "w") as f:
        for r in samples:
            f.write(json.dumps(r) + "\n")

    if res_rows:
        with open(out / "resource_timeline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(res_rows)

    def _rel(v):
        return round(v - sim_t0, 3) if (v is not None and sim_t0 is not None) else None

    summary = {
        "profile": args.profile,
        "planned_sim_s": duration_s,
        "actual_sim_s": samples[-1]["sim_rel_s"] if samples else 0.0,
        "actual_wall_s": round(time.monotonic() - wall_t0, 2),
        "samples": len(samples),
        "termination_reason": final_st.reason.value,
        "terminated_normally": final_st.reason.value == "completed",
        "detail": final_st.detail,
        "window_start_sim_rel_s": _rel(final_st.window_start_sim_s),
        "physical_stall_onset_sim_rel_s": _rel(final_st.physical_stall_onset_sim_s),
        "detection_sim_rel_s": _rel(final_st.detection_sim_s),
        "window_latency_s": round(final_st.window_latency_s, 3) if final_st.window_latency_s is not None else None,
        "physical_stall_latency_s": round(final_st.physical_stall_latency_s, 3) if final_st.physical_stall_latency_s is not None else None,
        "direction_reversals_seen": final_st.direction_reversals_seen,
        "cleanup": asdict(final_st.cleanup) if final_st.cleanup else None,
        "wheel_stop": asdict(final_st.wheel_stop) if final_st.wheel_stop else None,
        "integrity": integ,
        "tracked_pids": tracked_pids,
        "raw_samples_bytes": raw_p.stat().st_size if raw_p.exists() else 0,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
