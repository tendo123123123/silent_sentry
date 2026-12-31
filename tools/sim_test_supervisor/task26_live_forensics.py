#!/usr/bin/env python3
"""Task 26 P3: Live Gazebo post-stop individual wheel & steering joint forensic probe.

Executes a bounded turn -> zero-cmd -> stop-publishing sequence while recording:
  - /joint_states: all 4 wheel velocities + both front steering joint positions
  - /cmd_vel: commanded vx, wz
  - /ground_truth/pose: chassis pose & attitude (eval-only)
Directly tests whether ackermann_twist_controller's 2.0 s cmd_timeout auto-center
scrubs the front passive wheels at ~t_stop + 2.0-3.4 s!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Pose, Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState


def yaw_from_q(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class WheelStopProbe(Node):
    def __init__(self):
        super().__init__(
            "task26_wheel_stop_probe",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.samples = []
        self.gt = None
        self.t0 = None
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 30)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)

    def rel_t(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
        return now - self.t0

    def _gt_cb(self, m: Pose):
        self.gt = (float(m.position.x), float(m.position.y), float(m.position.z), yaw_from_q(m.orientation))

    def _js_cb(self, m: JointState):
        if self.t0 is None:
            return
        vel = {n: float(v) for n, v in zip(m.name, m.velocity)} if m.velocity else {}
        pos = {n: float(p) for n, p in zip(m.name, m.position)} if m.position else {}
        self.samples.append({
            "t": round(self.rel_t(), 4),
            "fl_v": round(vel.get("base_front_left_wheel_joint", 0.0), 5),
            "fr_v": round(vel.get("base_front_right_wheel_joint", 0.0), 5),
            "bl_v": round(vel.get("base_back_left_wheel_joint", 0.0), 5),
            "br_v": round(vel.get("base_back_right_wheel_joint", 0.0), 5),
            "fl_steer": round(pos.get("base_front_left_steering_joint", 0.0), 5),
            "fr_steer": round(pos.get("base_front_right_steering_joint", 0.0), 5),
            "gt_x": round(self.gt[0], 4) if self.gt else None,
            "gt_y": round(self.gt[1], 4) if self.gt else None,
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = WheelStopProbe()
    # Wait for sim clock + joint states
    t_w = time.monotonic()
    while (node.gt is None or node.get_clock().now().nanoseconds == 0) and (time.monotonic() - t_w) < 10.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.t0 = node.get_clock().now().nanoseconds * 1e-9

    # Phase 1: 0..4.0 s turn forward (vx=0.4, wz=-0.12)
    # Phase 2: 4.0..5.0 s publish zero velocity
    # Phase 3: 5.0..10.0 s stop publishing (reproduces velocity_smoother velocity_timeout!)
    last_pub = -1.0
    while True:
        t = node.rel_t()
        if t >= 10.0:
            break
        if t - last_pub >= 0.05:
            msg = Twist()
            if t < 4.0:
                msg.linear.x = 0.4
                msg.angular.z = -0.12
                node.pub.publish(msg)
            elif t < 5.0:
                node.pub.publish(msg)  # explicit zeros
            last_pub = t
        rclpy.spin_once(node, timeout_sec=0.01)

    # Analyze peak wheel speed & steering change in Phase 3 (t >= 5.0 s)
    p3 = [s for s in node.samples if s["t"] >= 5.0]
    p3_spikes = [s for s in p3 if max(abs(s["fl_v"]), abs(s["fr_v"]), abs(s["bl_v"]), abs(s["br_v"])) > 0.05]
    steer_start = p3[0]["fl_steer"] if p3 else 0.0
    steer_end = p3[-1]["fl_steer"] if p3 else 0.0
    spike_t_range = [p3_spikes[0]["t"], p3_spikes[-1]["t"]] if p3_spikes else None
    max_fl = max((abs(s["fl_v"]) for s in p3), default=0.0)
    max_fr = max((abs(s["fr_v"]) for s in p3), default=0.0)
    max_bl = max((abs(s["bl_v"]) for s in p3), default=0.0)
    max_br = max((abs(s["br_v"]) for s in p3), default=0.0)
    summary = {
        "n_samples": len(node.samples),
        "turn_end_t_s": 4.0,
        "stop_pub_t_s": 5.0,
        "steer_at_t5_rad": steer_start,
        "steer_at_t10_rad": steer_end,
        "p3_spike_count_gt_0.05": len(p3_spikes),
        "p3_spike_time_range_s": spike_t_range,
        "p3_dt_from_stop_pub_s": [round(spike_t_range[0] - 5.0, 3), round(spike_t_range[1] - 5.0, 3)] if spike_t_range else None,
        "p3_dt_from_turn_end_s": [round(spike_t_range[0] - 4.0, 3), round(spike_t_range[1] - 4.0, 3)] if spike_t_range else None,
        "p3_max_wheel_rad_s": {"fl": round(max_fl, 5), "fr": round(max_fr, 5), "bl": round(max_bl, 5), "br": round(max_br, 5)},
    }
    args.out.write_text(json.dumps({"summary": summary, "samples": node.samples}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
