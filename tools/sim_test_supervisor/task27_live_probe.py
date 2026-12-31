#!/usr/bin/env python3
"""Task 27 P2/P3: Strict live wheel/steering stop probe (ZERO missing-data substitution!).

Never substitutes 0.0 for missing wheel or steering joint measurements — records None (JSON null)
and counts missing joint occurrences explicitly.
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

WHEELS = (
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
)
STEERS = (
    "base_front_left_steering_joint",
    "base_front_right_steering_joint",
)


def extract_joint_sample(names: list[str], positions: list[float], velocities: list[float]) -> dict[str, float | None]:
    """Extract required wheel velocities and steering positions WITHOUT substituting 0.0."""
    vel_map = {n: float(v) for n, v in zip(names, velocities)} if velocities else {}
    pos_map = {n: float(p) for n, p in zip(names, positions)} if positions else {}
    out: dict[str, float | None] = {}
    for w in WHEELS:
        v = vel_map.get(w)
        out[w] = round(v, 5) if (v is not None and math.isfinite(v)) else None
    for s in STEERS:
        p = pos_map.get(s)
        out[s] = round(p, 5) if (p is not None and math.isfinite(p)) else None
    return out


class StrictWheelProbe(Node):
    def __init__(self):
        super().__init__(
            "task27_strict_wheel_probe",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.samples: list[dict] = []
        self.cmd_log: list[dict] = []
        self.gt = None
        self.t0 = None
        self.missing_counts = {k: 0 for k in WHEELS + STEERS}
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 30)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)

    def rel_t(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
        return now - self.t0

    def _gt_cb(self, m: Pose):
        self.gt = (float(m.position.x), float(m.position.y), float(m.position.z))

    def _js_cb(self, m: JointState):
        if self.t0 is None:
            return
        row = extract_joint_sample(list(m.name), list(m.position), list(m.velocity))
        for k in WHEELS + STEERS:
            if row[k] is None:
                self.missing_counts[k] += 1
        row["t"] = round(self.rel_t(), 4)
        row["gt_x"] = round(self.gt[0], 4) if self.gt else None
        row["gt_y"] = round(self.gt[1], 4) if self.gt else None
        self.samples.append(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = StrictWheelProbe()
    t_w = time.monotonic()
    while (node.gt is None or node.get_clock().now().nanoseconds == 0) and (time.monotonic() - t_w) < 10.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.t0 = node.get_clock().now().nanoseconds * 1e-9

    last_pub = -1.0
    while True:
        t = node.rel_t()
        if t >= 10.0:
            break
        if t - last_pub >= 0.05:
            msg = Twist()
            if t < 4.0:
                msg.linear.x = 0.4; msg.angular.z = -0.12
                node.pub.publish(msg)
                node.cmd_log.append({"t": round(t, 4), "vx": 0.4, "wz": -0.12})
            elif t < 5.0:
                node.pub.publish(msg)
                node.cmd_log.append({"t": round(t, 4), "vx": 0.0, "wz": 0.0})
            last_pub = t
        rclpy.spin_once(node, timeout_sec=0.01)

    p3 = [s for s in node.samples if s["t"] >= 5.0]
    def valid_max(key):
        vals = [abs(s[key]) for s in p3 if s[key] is not None]
        return round(max(vals), 5) if vals else None
    spikes = [
        s["t"] for s in p3
        if any(s[w] is not None and abs(s[w]) > 0.05 for w in WHEELS)
    ]
    summary = {
        "n_samples": len(node.samples),
        "missing_counts": node.missing_counts,
        "p3_spike_count_gt_0.05": len(spikes),
        "p3_spike_time_range_s": [spikes[0], spikes[-1]] if spikes else None,
        "p3_dt_from_stop_pub_s": [round(spikes[0] - 5.0, 3), round(spikes[-1] - 5.0, 3)] if spikes else None,
        "p3_dt_from_turn_end_s": [round(spikes[0] - 4.0, 3), round(spikes[-1] - 4.0, 3)] if spikes else None,
        "p3_max_wheel_rad_s": {w: valid_max(w) for w in WHEELS},
        "steer_at_t5_rad": p3[0]["base_front_left_steering_joint"] if p3 else None,
        "steer_at_t10_rad": p3[-1]["base_front_left_steering_joint"] if p3 else None,
    }
    args.out.write_text(json.dumps({"summary": summary, "cmd_log": node.cmd_log, "samples": node.samples}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
