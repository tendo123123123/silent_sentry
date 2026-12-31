#!/usr/bin/env python3
"""Controlled Gazebo Ackermann validation driver (Task 15).

Runs a short, bounded, unobstructed low-speed profile under Watchdog v2:
  stationary (0-2s) -> straight (2-6s) -> left_gentle (6-10s) ->
  left_sat (10-14s, w=+0.10) -> right_sat (14-18s, w=-0.10) ->
  reverse_turn (18-22s, v=-0.25, w=+0.05) -> end_zero (22-24s)

Note: uses small durations so total forward travel is ~4 m, well inside
the unobstructed desert corridor (far from the x=15.605 m barrier).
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
from std_msgs.msg import Float64MultiArray

from tools.sim_test_supervisor import (
    SimulationWatchdog,
    TelemetrySample,
    WatchdogConfig,
    run_supervised_loop,
)


def _quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _wrap_deg(a_deg: float) -> float:
    r = math.radians(a_deg)
    return math.degrees(math.atan2(math.sin(r), math.cos(r)))


def _safe_spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    except (RCLError, InvalidHandle):
        if rclpy.ok():
            raise


def phase_cmd(t: float) -> Tuple[str, float, float]:
    if t < 2.0:
        return "stationary", 0.0, 0.0
    if t < 6.0:
        return "straight", 0.25, 0.0
    if t < 10.0:
        return "left_gentle", 0.25, 0.04
    if t < 14.0:
        return "left_saturate", 0.25, 0.10
    if t < 18.0:
        return "right_saturate", 0.25, -0.10
    if t < 22.0:
        return "reverse_left_wz", -0.25, 0.05
    return "end_zero", 0.0, 0.0


class AckExpNode(Node):
    def __init__(self) -> None:
        super().__init__("task15_ackermann_driver")
        self.lock = threading.Lock()
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.sim_s: Optional[float] = None
        self.gt: Optional[Tuple[float, float, float, float]] = None
        self.gt_seq = 0
        self.joint_seq = 0
        self.joints: Dict[str, Tuple[float, float]] = {}
        self.steer_cmd: Optional[Tuple[float, float]] = None
        self.wheel_cmd: Optional[Tuple[float, float]] = None
        self.imu_gz: Optional[float] = None
        self.odom_yaw: Optional[float] = None
        self.odom_wz: Optional[float] = None

        self.create_subscription(Clock, "/clock", lambda m: self._set("sim_s", m.clock.sec + m.clock.nanosec * 1e-9), be)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 10)
        self.create_subscription(Float64MultiArray, "/forward_position_controller/commands", self._st_cmd_cb, 10)
        self.create_subscription(Float64MultiArray, "/forward_velocity_controller/commands", self._wh_cmd_cb, 10)
        self.create_subscription(Imu, "/imu", lambda m: self._set("imu_gz", float(m.angular_velocity.z)), be)
        self.create_subscription(Odometry, "/terramechanic_odom", self._odom_cb, 10)

    def _set(self, k: str, v) -> None:
        with self.lock:
            setattr(self, k, v)

    def _gt_cb(self, m: Pose) -> None:
        with self.lock:
            self.gt = (m.position.x, m.position.y, m.position.z, _quat_to_yaw(m.orientation))
            self.gt_seq += 1

    def _js_cb(self, m: JointState) -> None:
        with self.lock:
            for i, name in enumerate(m.name):
                self.joints[name] = (
                    m.position[i] if i < len(m.position) else math.nan,
                    m.velocity[i] if i < len(m.velocity) else math.nan,
                )
            self.joint_seq += 1

    def _st_cmd_cb(self, m: Float64MultiArray) -> None:
        if len(m.data) >= 2:
            with self.lock:
                self.steer_cmd = (float(m.data[0]), float(m.data[1]))

    def _wh_cmd_cb(self, m: Float64MultiArray) -> None:
        if len(m.data) >= 2:
            with self.lock:
                self.wheel_cmd = (float(m.data[0]), float(m.data[1]))

    def _odom_cb(self, m: Odometry) -> None:
        with self.lock:
            self.odom_yaw = _quat_to_yaw(m.pose.pose.orientation)
            self.odom_wz = float(m.twist.twist.angular.z)

    def snap(self) -> Dict:
        with self.lock:
            return {
                "sim_s": self.sim_s, "gt": self.gt, "gt_seq": self.gt_seq,
                "joint_seq": self.joint_seq, "joints": dict(self.joints),
                "steer_cmd": self.steer_cmd, "wheel_cmd": self.wheel_cmd,
                "imu_gz": self.imu_gz, "odom_yaw": self.odom_yaw, "odom_wz": self.odom_wz,
            }

    def publish_cmd(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def zero_cmd(self) -> None:
        self.publish_cmd(0.0, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["baseline", "corrected"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stop_flag = threading.Event()
    prev_sig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _s, _f: stop_flag.set())

    rclpy.init()
    node = AckExpNode()
    spin_t = threading.Thread(target=_safe_spin, args=(node,), daemon=True)
    spin_t.start()

    t_w = time.monotonic()
    while not stop_flag.is_set() and time.monotonic() - t_w < 10.0:
        sn = node.snap()
        if sn["sim_s"] is not None and sn["gt"] is not None and sn["joint_seq"] > 0:
            break
        time.sleep(0.05)

    sim_t0 = node.snap()["sim_s"]
    wd = SimulationWatchdog(
        WatchdogConfig(
            planned_duration_s=24.0,
            max_duration_s=30.0,
            immobilization_window_s=4.0,
            startup_grace_s=1.0,
            min_displacement_m=0.10,
            telemetry_timeout_s=2.5,
            sim_pause_timeout_s=3.0,
        )
    )
    rows: List[Dict] = []
    last_rec = [None]
    last_ph = ["init"]

    def _wtup(js: Dict):
        keys = ("base_back_left_wheel_joint", "base_back_right_wheel_joint",
                "base_front_left_wheel_joint", "base_front_right_wheel_joint")
        vs = [js[k][1] for k in keys if k in js]
        return tuple(vs) if len(vs) == 4 else None

    def poll() -> TelemetrySample:
        sn = node.snap()
        rel = (sn["sim_s"] - sim_t0) if (sn["sim_s"] is not None and sim_t0 is not None) else 0.0
        ph, v, w = phase_cmd(max(0.0, rel))
        last_ph[0] = ph
        gt = sn["gt"]
        return TelemetrySample(
            wall_s=time.monotonic(), sim_s=sn["sim_s"],
            gt_x=gt[0] if gt else None, gt_y=gt[1] if gt else None, gt_yaw=gt[3] if gt else None,
            cmd_v=v, cmd_w=w, telemetry_seq=sn["gt_seq"],
            wheel_velocities_rad_s=_wtup(sn["joints"]), joint_seq=sn["joint_seq"],
        )

    def on_sample(s: TelemetrySample, st) -> None:
        if s.sim_s is None or sim_t0 is None:
            return
        if not st.terminated and last_rec[0] is not None and (s.sim_s - last_rec[0]) < 0.20:
            return
        last_rec[0] = s.sim_s
        sn = node.snap()
        js = sn["joints"]
        sc = sn["steer_cmd"] or (math.nan, math.nan)
        wc = sn["wheel_cmd"] or (math.nan, math.nan)
        gt = sn["gt"]
        fls = js.get("base_front_left_steering_joint", (math.nan, math.nan))[0]
        frs = js.get("base_front_right_steering_joint", (math.nan, math.nan))[0]
        blv = js.get("base_back_left_wheel_joint", (math.nan, math.nan))[1]
        brv = js.get("base_back_right_wheel_joint", (math.nan, math.nan))[1]
        rows.append({
            "run": args.label,
            "phase": last_ph[0],
            "sim_rel_s": round(s.sim_s - sim_t0, 3),
            "cmd_v": round(s.cmd_v, 3),
            "cmd_w": round(s.cmd_w, 3),
            "cmd_steer_j0_deg": round(math.degrees(sc[0]), 3) if math.isfinite(sc[0]) else None,
            "cmd_steer_j1_deg": round(math.degrees(sc[1]), 3) if math.isfinite(sc[1]) else None,
            "meas_steer_j0_deg": round(math.degrees(fls), 3) if math.isfinite(fls) else None,
            "meas_steer_j1_deg": round(math.degrees(frs), 3) if math.isfinite(frs) else None,
            "cmd_wheel_j0_rads": round(wc[0], 4) if math.isfinite(wc[0]) else None,
            "cmd_wheel_j1_rads": round(wc[1], 4) if math.isfinite(wc[1]) else None,
            "meas_wheel_j0_rads": round(blv, 4) if math.isfinite(blv) else None,
            "meas_wheel_j1_rads": round(brv, 4) if math.isfinite(brv) else None,
            "gt_x": round(gt[0], 4) if gt else None,
            "gt_y": round(gt[1], 4) if gt else None,
            "gt_yaw_deg": round(math.degrees(gt[3]), 3) if gt else None,
            "imu_gz_rads": round(sn["imu_gz"], 5) if sn["imu_gz"] is not None else None,
            "odom_yaw_deg": round(math.degrees(sn["odom_yaw"]), 3) if sn["odom_yaw"] is not None else None,
            "odom_wz_rads": round(sn["odom_wz"], 4) if sn["odom_wz"] is not None else None,
        })

    final_st = run_supervised_loop(
        wd, poll_fn=poll, publish_cmd_fn=node.publish_cmd, zero_cmd_fn=node.zero_cmd,
        should_stop_fn=stop_flag.is_set, zero_repeats=8, tick_s=0.05,
        on_sample_fn=on_sample, post_stop_samples=20, post_stop_sleep_s=0.1,
    )

    signal.signal(signal.SIGINT, prev_sig)
    if rclpy.ok():
        rclpy.shutdown()
    spin_t.join(timeout=2.0)
    node.destroy_node()

    csv_p = out / f"{args.label}_raw.csv"
    if rows:
        with open(csv_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    phase_summary = {}
    for ph in ("stationary", "straight", "left_gentle", "left_saturate", "right_saturate", "reverse_left_wz"):
        pr = [r for r in rows if r["phase"] == ph]
        if len(pr) < 3:
            continue
        # Steady-state second half of phase
        ss = pr[len(pr) // 2:]
        def _mean(k):
            vs = [r[k] for r in ss if r[k] is not None]
            return round(sum(vs) / len(vs), 3) if vs else None
        def _max_abs(k):
            vs = [abs(r[k]) for r in pr if r[k] is not None]
            return round(max(vs), 3) if vs else None
        phase_summary[ph] = {
            "cmd_v": pr[0]["cmd_v"], "cmd_w": pr[0]["cmd_w"],
            "cmd_steer_j0_deg": _mean("cmd_steer_j0_deg"),
            "cmd_steer_j1_deg": _mean("cmd_steer_j1_deg"),
            "meas_steer_j0_deg": _mean("meas_steer_j0_deg"),
            "meas_steer_j1_deg": _mean("meas_steer_j1_deg"),
            "max_abs_cmd_steer_deg": max(filter(None, [_max_abs("cmd_steer_j0_deg"), _max_abs("cmd_steer_j1_deg")]), default=0.0),
            "cmd_wheel_j0_rads": _mean("cmd_wheel_j0_rads"),
            "cmd_wheel_j1_rads": _mean("cmd_wheel_j1_rads"),
            "meas_wheel_j0_rads": _mean("meas_wheel_j0_rads"),
            "meas_wheel_j1_rads": _mean("meas_wheel_j1_rads"),
            "gt_dyaw_deg": round(_wrap_deg(pr[-1]["gt_yaw_deg"] - pr[0]["gt_yaw_deg"]), 3),
            "mean_imu_gz_rads": _mean("imu_gz_rads"),
            "odom_dyaw_deg": round(_wrap_deg(pr[-1]["odom_yaw_deg"] - pr[0]["odom_yaw_deg"]), 3) if (pr[0]["odom_yaw_deg"] is not None and pr[-1]["odom_yaw_deg"] is not None) else None,
        }

    summary = {
        "label": args.label,
        "termination_reason": final_st.reason.value,
        "sim_span_s": rows[-1]["sim_rel_s"] if rows else 0.0,
        "samples": len(rows),
        "cleanup": asdict(final_st.cleanup) if final_st.cleanup else None,
        "wheel_stop": asdict(final_st.wheel_stop) if final_st.wheel_stop else None,
        "phases": phase_summary,
    }
    (out / f"{args.label}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
