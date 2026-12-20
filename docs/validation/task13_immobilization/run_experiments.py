#!/usr/bin/env python3
"""Supervised bounded Gazebo experiments for Task 13 immobilization investigation.

Uses tools.sim_test_supervisor.SimulationWatchdog strictly as an independent
test supervisor (never feeding ground truth into estimation/navigation/planning).
Records:
  - Commanded (v, w)
  - Evaluation-only ground-truth pose (/ground_truth/pose)
  - Joint states (/joint_states)
  - Wheel odometry (/terramechanic_odom) if available
  - IMU (/imu)
  - 3D LiDAR obstacle snapshot (/scan/points) around immobilization or end
  - Simulation clock (/clock)

Experiments:
  A. unobstructed_motion   — 15 s straight driving from spawn (0, 0)
  B. intentional_stationary — 12 s stationary with zero commands
  C. task12_immobilization  — spawn at (11.0, 0.8) facing +x (or drive straight
                              from (0,0) for up to 75 s) to reproduce the
                              Task 12 immobilization near (15.605, 0.867) and
                              terminate immediately when the watchdog trips.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, PointCloud2

from tools.sim_test_supervisor import (
    SimulationWatchdog,
    TelemetrySample,
    TerminationReason,
    WatchdogConfig,
    run_supervised_loop,
)


def _quat_to_rpy(q) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _extract_near_points(msg: PointCloud2, max_range: float = 3.0) -> Dict:
    """Summarize close 3D LiDAR points in laser_link frame (forward +x, left +y, up +z)."""
    offsets = {f.name: f.offset for f in msg.fields}
    if not all(k in offsets for k in ("x", "y", "z")):
        return {"error": "missing xyz fields", "fields": list(offsets.keys())}
    ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
    step = msg.point_step
    data = bytes(msg.data)
    n_pts = len(data) // step if step > 0 else 0

    near_front = []
    near_left = []
    near_right = []
    near_rear = []
    closest_front = None
    closest_any = None
    z_bins_front: Dict[str, int] = {"below_ground_lt_-0.6": 0, "wheel_band_-0.6_to_-0.2": 0, "chassis_band_-0.2_to_0.3": 0, "above_0.3": 0}
    total_valid = 0

    for i in range(n_pts):
        base = i * step
        x = struct.unpack_from("<f", data, base + ox)[0]
        y = struct.unpack_from("<f", data, base + oy)[0]
        z = struct.unpack_from("<f", data, base + oz)[0]
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        total_valid += 1
        r = math.hypot(x, y)
        if r > max_range or r < 0.15:
            continue
        # Only track non-flat-ground points above rough wheel contact or very close front
        if closest_any is None or r < closest_any["r"]:
            closest_any = {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "r": round(r, 3)}
        if abs(y) <= 0.6 and x > 0.0:
            if x <= 2.2:
                near_front.append((x, y, z, r))
                if z < -0.6:
                    z_bins_front["below_ground_lt_-0.6"] += 1
                elif z < -0.2:
                    z_bins_front["wheel_band_-0.6_to_-0.2"] += 1
                elif z < 0.3:
                    z_bins_front["chassis_band_-0.2_to_0.3"] += 1
                else:
                    z_bins_front["above_0.3"] += 1
            if closest_front is None or r < closest_front["r"]:
                closest_front = {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "r": round(r, 3)}
        elif x < -0.2 and abs(y) <= 0.6 and r <= 2.0:
            near_rear.append((x, y, z))
        elif y > 0.4 and abs(x) <= 1.0 and r <= 2.0:
            near_left.append((x, y, z))
        elif y < -0.4 and abs(x) <= 1.0 and r <= 2.0:
            near_right.append((x, y, z))

    # Sample up to 30 front obstacle points (above wheel bottom, z > -0.55)
    front_obs_sample = [
        {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)}
        for (x, y, z, _r) in sorted(near_front, key=lambda p: p[3])
        if z > -0.55
    ][:30]

    return {
        "frame_id": msg.header.frame_id,
        "stamp_s": round(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, 3),
        "total_valid_pts": total_valid,
        "front_pts_within_2_2m": len(near_front),
        "rear_pts_within_2_0m": len(near_rear),
        "left_pts_within_2_0m": len(near_left),
        "right_pts_within_2_0m": len(near_right),
        "front_z_bins_laser_link": z_bins_front,
        "closest_any_xy": closest_any,
        "closest_front_xy": closest_front,
        "front_obstacle_sample_gt_m055": front_obs_sample,
        "laser_to_base_link_offset_note": "laser_link is (+0.60, 0.0, +0.6655) relative to base_link; chassis front edge is +0.085m ahead of laser_link",
    }


class SupervisedExperimentNode(Node):
    def __init__(self) -> None:
        super().__init__("task13_supervised_driver")
        self.lock = threading.Lock()
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.sim_s: Optional[float] = None
        self.gt: Optional[Tuple[float, float, float, float, float, float]] = None
        self.gt_seq: int = 0
        self.joints: Dict[str, Tuple[float, float]] = {}
        self.wheel_vx: Optional[float] = None
        self.wheel_wz: Optional[float] = None
        self.imu_gz: Optional[float] = None
        self.imu_acc_mag: Optional[float] = None
        self.last_cloud: Optional[PointCloud2] = None

        self.create_subscription(Clock, "/clock", self._clock_cb, best_effort)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, best_effort)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 10)
        self.create_subscription(Odometry, "/terramechanic_odom", self._wheel_cb, 10)
        self.create_subscription(Imu, "/imu", self._imu_cb, best_effort)
        self.create_subscription(PointCloud2, "/scan/points", self._cloud_cb, best_effort)

    def _clock_cb(self, msg: Clock) -> None:
        with self.lock:
            self.sim_s = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _gt_cb(self, msg: Pose) -> None:
        r, p, y = _quat_to_rpy(msg.orientation)
        with self.lock:
            self.gt = (msg.position.x, msg.position.y, msg.position.z, r, p, y)
            self.gt_seq += 1

    def _js_cb(self, msg: JointState) -> None:
        with self.lock:
            for i, name in enumerate(msg.name):
                pos = msg.position[i] if i < len(msg.position) else math.nan
                vel = msg.velocity[i] if i < len(msg.velocity) else math.nan
                self.joints[name] = (pos, vel)

    def _wheel_cb(self, msg: Odometry) -> None:
        with self.lock:
            self.wheel_vx = msg.twist.twist.linear.x
            self.wheel_wz = msg.twist.twist.angular.z

    def _imu_cb(self, msg: Imu) -> None:
        a = msg.linear_acceleration
        with self.lock:
            self.imu_gz = msg.angular_velocity.z
            self.imu_acc_mag = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)

    def _cloud_cb(self, msg: PointCloud2) -> None:
        with self.lock:
            self.last_cloud = msg

    def snapshot(self) -> Dict:
        with self.lock:
            return {
                "sim_s": self.sim_s,
                "gt": self.gt,
                "gt_seq": self.gt_seq,
                "joints": dict(self.joints),
                "wheel_vx": self.wheel_vx,
                "wheel_wz": self.wheel_wz,
                "imu_gz": self.imu_gz,
                "imu_acc_mag": self.imu_acc_mag,
                "has_cloud": self.last_cloud is not None,
            }

    def publish_cmd(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def zero_cmd(self) -> None:
        self.publish_cmd(0.0, 0.0)


def profile_cmd(mode: str, rel_sim_s: float) -> Tuple[float, float]:
    if mode == "A_unobstructed":
        if rel_sim_s < 2.0:
            return 0.0, 0.0
        if rel_sim_s < 14.0:
            return 0.45, 0.0
        return 0.0, 0.0
    if mode == "B_stationary":
        return 0.0, 0.0
    if mode == "C_task12_repro":
        if rel_sim_s < 2.0:
            return 0.0, 0.0
        if rel_sim_s < 37.0:
            return 0.45, 0.0
        if rel_sim_s < 67.0:
            return 0.40, 0.08
        return 0.0, 0.0
    raise ValueError(f"Unknown mode: {mode}")


def run_mode(mode: str, out_dir: Path) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(_sig, _frame):
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_sigint)
    rclpy.init()
    node = SupervisedExperimentNode()
    spin_thread = threading.Thread(
        target=lambda: _safe_spin(node), daemon=True
    )
    spin_thread.start()

    # Wait briefly for initial /clock and /ground_truth/pose
    t_wait = time.monotonic()
    while not stop_flag.is_set() and time.monotonic() - t_wait < 8.0:
        snap = node.snapshot()
        if snap["sim_s"] is not None and snap["gt"] is not None:
            break
        time.sleep(0.05)

    start_snap = node.snapshot()
    sim_t0 = start_snap["sim_s"]

    if mode == "A_unobstructed":
        max_dur = 18.0
    elif mode == "B_stationary":
        max_dur = 12.0
    else:
        max_dur = 70.0

    wd = SimulationWatchdog(
        WatchdogConfig(
            max_duration_s=max_dur,
            cmd_linear_threshold=0.05,
            cmd_angular_threshold=0.05,
            min_displacement_m=0.15,
            min_yaw_change_rad=0.05,
            immobilization_window_s=4.0,
            telemetry_timeout_s=2.5,
            sim_pause_timeout_s=3.0,
            startup_grace_s=1.0,
        )
    )

    records: List[Dict] = []
    last_rec_sim: List[Optional[float]] = [None]
    last_v_w = [0.0, 0.0]

    def poll() -> TelemetrySample:
        snap = node.snapshot()
        sim_s = snap["sim_s"]
        rel_s = (sim_s - sim_t0) if (sim_s is not None and sim_t0 is not None) else 0.0
        v, w = profile_cmd(mode, max(0.0, rel_s))
        last_v_w[0], last_v_w[1] = v, w
        gt = snap["gt"]
        return TelemetrySample(
            wall_s=time.monotonic(),
            sim_s=sim_s,
            gt_x=gt[0] if gt else None,
            gt_y=gt[1] if gt else None,
            gt_yaw=gt[5] if gt else None,
            cmd_v=v,
            cmd_w=w,
            telemetry_seq=snap["gt_seq"],
        )

    def on_sample(sample: TelemetrySample, status) -> None:
        if sample.sim_s is None or sim_t0 is None:
            return
        if not status.terminated and last_rec_sim[0] is not None and (sample.sim_s - last_rec_sim[0]) < 0.25:
            return
        last_rec_sim[0] = sample.sim_s
        snap = node.snapshot()
        gt = snap["gt"]
        js = snap["joints"]
        bl = js.get("base_back_left_wheel_joint", (math.nan, math.nan))
        br = js.get("base_back_right_wheel_joint", (math.nan, math.nan))
        fl = js.get("base_front_left_wheel_joint", (math.nan, math.nan))
        fr = js.get("base_front_right_wheel_joint", (math.nan, math.nan))
        fl_s = js.get("base_front_left_steering_joint", (math.nan, math.nan))
        fr_s = js.get("base_front_right_steering_joint", (math.nan, math.nan))
        records.append(
            {
                "mode": mode,
                "sim_rel_s": round(sample.sim_s - sim_t0, 3),
                "sim_s": round(sample.sim_s, 3),
                "cmd_v": round(sample.cmd_v, 3),
                "cmd_w": round(sample.cmd_w, 3),
                "gt_x": round(gt[0], 4) if gt else None,
                "gt_y": round(gt[1], 4) if gt else None,
                "gt_z": round(gt[2], 4) if gt else None,
                "gt_roll_deg": round(math.degrees(gt[3]), 3) if gt else None,
                "gt_pitch_deg": round(math.degrees(gt[4]), 3) if gt else None,
                "gt_yaw_deg": round(math.degrees(gt[5]), 3) if gt else None,
                "back_left_vel": round(bl[1], 4) if math.isfinite(bl[1]) else None,
                "back_right_vel": round(br[1], 4) if math.isfinite(br[1]) else None,
                "front_left_vel": round(fl[1], 4) if math.isfinite(fl[1]) else None,
                "front_right_vel": round(fr[1], 4) if math.isfinite(fr[1]) else None,
                "front_left_steer_rad": round(fl_s[0], 4) if math.isfinite(fl_s[0]) else None,
                "front_right_steer_rad": round(fr_s[0], 4) if math.isfinite(fr_s[0]) else None,
                "imu_gz": round(snap["imu_gz"], 5) if snap["imu_gz"] is not None else None,
                "imu_acc_mag": round(snap["imu_acc_mag"], 4) if snap["imu_acc_mag"] is not None else None,
                "status": status.reason.value,
            }
        )

    final_status = run_supervised_loop(
        wd,
        poll_fn=poll,
        publish_cmd_fn=node.publish_cmd,
        zero_cmd_fn=node.zero_cmd,
        should_stop_fn=stop_flag.is_set,
        zero_repeats=8,
        tick_s=0.05,
        on_sample_fn=on_sample,
    )

    # Capture 3D LiDAR obstacle snapshot at termination
    with node.lock:
        cloud_copy = node.last_cloud
    lidar_summary = _extract_near_points(cloud_copy) if cloud_copy is not None else {"error": "no point cloud received"}

    # Clean ROS shutdown
    signal.signal(signal.SIGINT, prev_sigint)
    if rclpy.ok():
        rclpy.shutdown()
    spin_thread.join(timeout=2.0)
    node.destroy_node()

    # Save CSV + JSON
    gt_pts = [(r["gt_x"], r["gt_y"]) for r in records if r["gt_x"] is not None and r["gt_y"] is not None]
    gt_dist = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(gt_pts, gt_pts[1:]))
    result = {
        "mode": mode,
        "termination_reason": final_status.reason.value,
        "terminated": final_status.terminated,
        "detail": final_status.detail,
        "samples": len(records),
        "sim_span_s": round(records[-1]["sim_rel_s"], 3) if records else 0.0,
        "gt_distance_m": round(gt_dist, 4),
        "stall_onset_sim_rel_s": round(final_status.stall_onset_sim_s - sim_t0, 3)
        if (final_status.stall_onset_sim_s is not None and sim_t0 is not None)
        else None,
        "detection_sim_rel_s": round(final_status.detection_sim_s - sim_t0, 3)
        if (final_status.detection_sim_s is not None and sim_t0 is not None)
        else None,
        "termination_latency_s": round(final_status.termination_latency_s, 3)
        if final_status.termination_latency_s is not None
        else None,
        "zero_cmd_repeats_on_exit": 8,
        "start_gt": {"x": records[0]["gt_x"], "y": records[0]["gt_y"], "z": records[0]["gt_z"], "yaw_deg": records[0]["gt_yaw_deg"]} if records else None,
        "end_gt": {"x": records[-1]["gt_x"], "y": records[-1]["gt_y"], "z": records[-1]["gt_z"], "yaw_deg": records[-1]["gt_yaw_deg"]} if records else None,
        "lidar_snapshot_at_termination": lidar_summary,
    }

    with open(out_dir / f"{mode}_summary.json", "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    if records:
        with open(out_dir / f"{mode}_trajectory.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)

    print(json.dumps(result, indent=2))
    return result


def _safe_spin(node: Node) -> None:
    from rclpy._rclpy_pybind11 import InvalidHandle, RCLError
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    except (RCLError, InvalidHandle):
        if rclpy.ok():
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["A_unobstructed", "B_stationary", "C_task12_repro"])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    run_mode(args.mode, Path(args.out_dir))


if __name__ == "__main__":
    main()
