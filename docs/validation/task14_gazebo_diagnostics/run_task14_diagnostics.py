#!/usr/bin/env python3
"""Bounded Task 14 Gazebo diagnostics using SimulationWatchdog v2.

Modes:
  steering   — unobstructed low-speed LEFT (+w) and RIGHT (-w) verification
  stall_diag — drive straight to x~15.605m recording terramechanic stall/slip/zupt
               diagnostics; terminate immediately on watchdog immobilization and
               verify physical wheel stoppage from fresh /joint_states.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rclpy
from rclpy._rclpy_pybind11 import InvalidHandle, RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64

from tools.sim_test_supervisor import (
    SimulationWatchdog,
    TelemetrySample,
    WatchdogConfig,
    run_supervised_loop,
)


def _quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _wrap_deg(a_rad: float) -> float:
    return math.degrees(math.atan2(math.sin(a_rad), math.cos(a_rad)))


def _safe_spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    except (RCLError, InvalidHandle):
        if rclpy.ok():
            raise


class DiagnosticNode(Node):
    def __init__(self) -> None:
        super().__init__("task14_diagnostic_driver")
        self.lock = threading.Lock()
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        self.sim_s: Optional[float] = None
        self.gt: Optional[Tuple[float, float, float, float]] = None
        self.gt_seq = 0
        self.joint_seq = 0
        self.joints: Dict[str, Tuple[float, float]] = {}
        self.odom_x = self.odom_y = self.odom_yaw = self.odom_vx = self.odom_wz = None
        self.slip_ratio = None
        self.stall_active = None
        self.zupt_active = None
        self.omega_kinem = None
        self.imu_gz = None

        self.create_subscription(Clock, "/clock", self._clock_cb, be)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 10)
        self.create_subscription(Odometry, "/terramechanic_odom", self._odom_cb, 10)
        self.create_subscription(Float64, "/terramechanic/slip_ratio", lambda m: self._set("slip_ratio", float(m.data)), 10)
        self.create_subscription(Bool, "/terramechanic/stall_active", lambda m: self._set("stall_active", bool(m.data)), 10)
        self.create_subscription(Bool, "/terramechanic/zupt_active", lambda m: self._set("zupt_active", bool(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_kinem", lambda m: self._set("omega_kinem", float(m.data)), 10)
        self.create_subscription(Imu, "/imu", lambda m: self._set("imu_gz", float(m.angular_velocity.z)), be)

    def _set(self, attr: str, val) -> None:
        with self.lock:
            setattr(self, attr, val)

    def _clock_cb(self, msg: Clock) -> None:
        with self.lock:
            self.sim_s = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _gt_cb(self, msg: Pose) -> None:
        with self.lock:
            self.gt = (msg.position.x, msg.position.y, msg.position.z, _quat_to_yaw(msg.orientation))
            self.gt_seq += 1

    def _js_cb(self, msg: JointState) -> None:
        with self.lock:
            for i, name in enumerate(msg.name):
                pos = msg.position[i] if i < len(msg.position) else math.nan
                vel = msg.velocity[i] if i < len(msg.velocity) else math.nan
                self.joints[name] = (pos, vel)
            self.joint_seq += 1

    def _odom_cb(self, msg: Odometry) -> None:
        with self.lock:
            self.odom_x = msg.pose.pose.position.x
            self.odom_y = msg.pose.pose.position.y
            self.odom_yaw = _quat_to_yaw(msg.pose.pose.orientation)
            self.odom_vx = msg.twist.twist.linear.x
            self.odom_wz = msg.twist.twist.angular.z

    def snapshot(self) -> Dict:
        with self.lock:
            return {
                "sim_s": self.sim_s,
                "gt": self.gt,
                "gt_seq": self.gt_seq,
                "joint_seq": self.joint_seq,
                "joints": dict(self.joints),
                "odom_x": self.odom_x,
                "odom_y": self.odom_y,
                "odom_yaw": self.odom_yaw,
                "odom_vx": self.odom_vx,
                "odom_wz": self.odom_wz,
                "slip_ratio": self.slip_ratio,
                "stall_active": self.stall_active,
                "zupt_active": self.zupt_active,
                "omega_kinem": self.omega_kinem,
                "imu_gz": self.imu_gz,
            }

    def publish_cmd(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def zero_cmd(self) -> None:
        self.publish_cmd(0.0, 0.0)


def profile(mode: str, t: float) -> Tuple[str, float, float]:
    if mode == "steering":
        if t < 1.5:
            return "init_zero", 0.0, 0.0
        if t < 7.5:
            return "left_cmd_pos_w", 0.25, 0.10
        if t < 9.5:
            return "mid_zero", 0.0, 0.0
        if t < 15.5:
            return "right_cmd_neg_w", 0.25, -0.10
        return "end_zero", 0.0, 0.0
    if mode == "stall_diag":
        if t < 1.5:
            return "init_zero", 0.0, 0.0
        return "forward_straight", 0.45, 0.0
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["steering", "stall_diag"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = threading.Event()
    prev_sig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _s, _f: stop_flag.set())

    rclpy.init()
    node = DiagnosticNode()
    spin_t = threading.Thread(target=_safe_spin, args=(node,), daemon=True)
    spin_t.start()

    t_wait = time.monotonic()
    while not stop_flag.is_set() and time.monotonic() - t_wait < 10.0:
        sn = node.snapshot()
        if sn["sim_s"] is not None and sn["gt"] is not None and sn["joint_seq"] > 0:
            break
        time.sleep(0.05)

    sim_t0 = node.snapshot()["sim_s"]
    cfg = WatchdogConfig(
        planned_duration_s=17.5 if args.mode == "steering" else None,
        max_duration_s=22.0 if args.mode == "steering" else 55.0,
        immobilization_window_s=4.0,
        startup_grace_s=1.0,
        min_displacement_m=0.15,
        physical_motion_speed_thresh_mps=0.05,
        telemetry_timeout_s=2.5,
        sim_pause_timeout_s=3.0,
    )
    wd = SimulationWatchdog(cfg)
    rows: List[Dict] = []
    last_rec = [None]
    last_phase = ["init"]

    def _wheel_tuple(js: Dict) -> Optional[Tuple[float, ...]]:
        keys = (
            "base_back_left_wheel_joint",
            "base_back_right_wheel_joint",
            "base_front_left_wheel_joint",
            "base_front_right_wheel_joint",
        )
        vals = [js[k][1] for k in keys if k in js]
        return tuple(vals) if len(vals) == 4 else None

    def poll() -> TelemetrySample:
        sn = node.snapshot()
        sim_s = sn["sim_s"]
        rel = (sim_s - sim_t0) if (sim_s is not None and sim_t0 is not None) else 0.0
        phase, v, w = profile(args.mode, max(0.0, rel))
        last_phase[0] = phase
        gt = sn["gt"]
        return TelemetrySample(
            wall_s=time.monotonic(),
            sim_s=sim_s,
            gt_x=gt[0] if gt else None,
            gt_y=gt[1] if gt else None,
            gt_yaw=gt[3] if gt else None,
            cmd_v=v,
            cmd_w=w,
            telemetry_seq=sn["gt_seq"],
            wheel_velocities_rad_s=_wheel_tuple(sn["joints"]),
            joint_seq=sn["joint_seq"],
        )

    def on_sample(sample: TelemetrySample, status) -> None:
        if sample.sim_s is None or sim_t0 is None:
            return
        if not status.terminated and last_rec[0] is not None and (sample.sim_s - last_rec[0]) < 0.20:
            return
        last_rec[0] = sample.sim_s
        sn = node.snapshot()
        gt = sn["gt"]
        js = sn["joints"]
        bl = js.get("base_back_left_wheel_joint", (math.nan, math.nan))[1]
        br = js.get("base_back_right_wheel_joint", (math.nan, math.nan))[1]
        fl = js.get("base_front_left_wheel_joint", (math.nan, math.nan))[1]
        fr = js.get("base_front_right_wheel_joint", (math.nan, math.nan))[1]
        fls = js.get("base_front_left_steering_joint", (math.nan, math.nan))[0]
        frs = js.get("base_front_right_steering_joint", (math.nan, math.nan))[0]
        rows.append({
            "mode": args.mode,
            "phase": last_phase[0],
            "sim_rel_s": round(sample.sim_s - sim_t0, 3),
            "cmd_v": round(sample.cmd_v, 3),
            "cmd_w": round(sample.cmd_w, 3),
            "gt_x": round(gt[0], 4) if gt else None,
            "gt_y": round(gt[1], 4) if gt else None,
            "gt_z": round(gt[2], 4) if gt else None,
            "gt_yaw_deg": round(math.degrees(gt[3]), 3) if gt else None,
            "fl_steer_deg": round(math.degrees(fls), 3) if math.isfinite(fls) else None,
            "fr_steer_deg": round(math.degrees(frs), 3) if math.isfinite(frs) else None,
            "bl_vel": round(bl, 4) if math.isfinite(bl) else None,
            "br_vel": round(br, 4) if math.isfinite(br) else None,
            "fl_vel": round(fl, 4) if math.isfinite(fl) else None,
            "fr_vel": round(fr, 4) if math.isfinite(fr) else None,
            "odom_vx": round(sn["odom_vx"], 4) if sn["odom_vx"] is not None else None,
            "odom_wz": round(sn["odom_wz"], 4) if sn["odom_wz"] is not None else None,
            "odom_yaw_deg": round(math.degrees(sn["odom_yaw"]), 3) if sn["odom_yaw"] is not None else None,
            "omega_kinem": round(sn["omega_kinem"], 4) if sn["omega_kinem"] is not None else None,
            "imu_gz": round(sn["imu_gz"], 5) if sn["imu_gz"] is not None else None,
            "slip_ratio": round(sn["slip_ratio"], 4) if sn["slip_ratio"] is not None else None,
            "stall_active": sn["stall_active"],
            "zupt_active": sn["zupt_active"],
            "status": status.reason.value,
        })

    final_st = run_supervised_loop(
        wd,
        poll_fn=poll,
        publish_cmd_fn=node.publish_cmd,
        zero_cmd_fn=node.zero_cmd,
        should_stop_fn=stop_flag.is_set,
        zero_repeats=8,
        tick_s=0.05,
        on_sample_fn=on_sample,
        post_stop_samples=20,
        post_stop_sleep_s=0.1,
    )

    signal.signal(signal.SIGINT, prev_sig)
    if rclpy.ok():
        rclpy.shutdown()
    spin_t.join(timeout=2.0)
    node.destroy_node()

    csv_path = out_dir / f"{args.mode}_trajectory.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def _rel(val: Optional[float]) -> Optional[float]:
        return round(val - sim_t0, 3) if (val is not None and sim_t0 is not None) else None

    summary = {
        "mode": args.mode,
        "termination_reason": final_st.reason.value,
        "terminated": final_st.terminated,
        "detail": final_st.detail,
        "samples": len(rows),
        "sim_span_s": rows[-1]["sim_rel_s"] if rows else 0.0,
        "window_start_sim_rel_s": _rel(final_st.window_start_sim_s),
        "physical_stall_onset_sim_rel_s": _rel(final_st.physical_stall_onset_sim_s),
        "detection_sim_rel_s": _rel(final_st.detection_sim_s),
        "window_latency_s": round(final_st.termination_latency_s, 3) if final_st.termination_latency_s is not None else None,
        "physical_stall_latency_s": round(final_st.physical_stall_latency_s, 3) if final_st.physical_stall_latency_s is not None else None,
        "cleanup": asdict(final_st.cleanup) if final_st.cleanup else None,
        "wheel_stop": asdict(final_st.wheel_stop) if final_st.wheel_stop else None,
    }
    if args.mode == "steering" and rows:
        phase_stats = {}
        for ph in ("left_cmd_pos_w", "right_cmd_neg_w"):
            pr = [r for r in rows if r["phase"] == ph]
            if len(pr) >= 2:
                dyaw = _wrap_deg(math.radians(pr[-1]["gt_yaw_deg"] - pr[0]["gt_yaw_deg"]))
                odom_dyaw = _wrap_deg(math.radians(pr[-1]["odom_yaw_deg"] - pr[0]["odom_yaw_deg"])) if (pr[0]["odom_yaw_deg"] is not None and pr[-1]["odom_yaw_deg"] is not None) else None
                phase_stats[ph] = {
                    "cmd_v": pr[0]["cmd_v"],
                    "cmd_w": pr[0]["cmd_w"],
                    "mean_fl_steer_deg": round(sum(r["fl_steer_deg"] for r in pr if r["fl_steer_deg"] is not None) / max(1, sum(1 for r in pr if r["fl_steer_deg"] is not None)), 3),
                    "mean_fr_steer_deg": round(sum(r["fr_steer_deg"] for r in pr if r["fr_steer_deg"] is not None) / max(1, sum(1 for r in pr if r["fr_steer_deg"] is not None)), 3),
                    "gt_dyaw_deg": round(dyaw, 3),
                    "odom_dyaw_deg": round(odom_dyaw, 3) if odom_dyaw is not None else None,
                    "mean_omega_kinem_rad_s": round(sum(r["omega_kinem"] for r in pr if r["omega_kinem"] is not None) / max(1, sum(1 for r in pr if r["omega_kinem"] is not None)), 4) if any(r["omega_kinem"] is not None for r in pr) else None,
                    "mean_imu_gz_rad_s": round(sum(r["imu_gz"] for r in pr if r["imu_gz"] is not None) / max(1, sum(1 for r in pr if r["imu_gz"] is not None)), 4) if any(r["imu_gz"] is not None for r in pr) else None,
                }
        summary["steering_phases"] = phase_stats
    if args.mode == "stall_diag" and rows:
        stall_rows = [r for r in rows if r["stall_active"] is True]
        slip_vals = [r["slip_ratio"] for r in rows if r["slip_ratio"] is not None]
        zupt_rows = [r for r in rows if r["zupt_active"] is True]
        summary["terramechanic_diagnostics"] = {
            "stall_active_ever": len(stall_rows) > 0,
            "stall_active_sample_count": len(stall_rows),
            "stall_active_first_sim_rel_s": stall_rows[0]["sim_rel_s"] if stall_rows else None,
            "max_slip_ratio": round(max(slip_vals), 4) if slip_vals else None,
            "min_slip_ratio": round(min(slip_vals), 4) if slip_vals else None,
            "slip_at_end": slip_vals[-1] if slip_vals else None,
            "zupt_active_count": len(zupt_rows),
            "zupt_during_stall_window": sum(1 for r in rows if r["sim_rel_s"] >= (summary["physical_stall_onset_sim_rel_s"] or 999) and r["zupt_active"] is True),
        }

    (out_dir / f"{args.mode}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
