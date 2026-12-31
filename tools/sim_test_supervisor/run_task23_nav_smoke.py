#!/usr/bin/env python3
"""Task 23 P2: Bounded closed-loop Gazebo Nav2 + TRN integration smoke test.

Verifies TF ownership, single /cmd_vel authority, lifecycle state, action server
readiness, goal execution toward a short traversable waypoint, physical arrival
error, and sustained final zero-velocity stop.
Ground truth is strictly evaluation-only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener


def yaw_from_q(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class NavSmokeNode(Node):
    def __init__(self, goal_x: float, goal_y: float, timeout_s: float):
        super().__init__(
            "task23_nav_smoke",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.timeout_s = timeout_s
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.action_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.gt_xy = None
        self.gt_yaw = None
        self.odom_xy = None
        self.wheel_vels = None
        self.cmd_pubs_seen = set()
        self.traj = []
        self.tf_parents: dict[str, set[str]] = {}

        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(Odometry, "/odometry/filtered", self._odom_cb, 10)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 10)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 50)

    def _gt_cb(self, msg: Pose):
        p = msg.position
        self.gt_xy = (float(p.x), float(p.y), float(p.z))
        self.gt_yaw = yaw_from_q(msg.orientation)

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        self.odom_xy = (float(p.x), float(p.y))

    def _js_cb(self, msg: JointState):
        if msg.velocity:
            self.wheel_vels = {n: float(v) for n, v in zip(msg.name, msg.velocity)}

    def _tf_cb(self, msg: TFMessage):
        for tr in msg.transforms:
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def map_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
            t = tf.transform.translation
            return float(t.x), float(t.y), yaw_from_q(tf.transform.rotation)
        except Exception:
            return None

    def run(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        # Inspect /cmd_vel publishers before sending goal
        t0_w = time.monotonic()
        while time.monotonic() - t0_w < 8.0:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.gt_xy is not None and self.map_pose() is not None and self.action_client.server_is_ready():
                break

        cmd_info = self.get_publishers_info_by_topic("/cmd_vel")
        cmd_publishers = sorted({f"{i.node_namespace.rstrip('/')}/{i.node_name}" for i in cmd_info if i.node_name != "task23_nav_smoke"})
        server_ready = self.action_client.server_is_ready()
        start_gt = self.gt_xy
        start_map = self.map_pose()

        res = {
            "goal_map_xy": [self.goal_x, self.goal_y],
            "action_server_ready": server_ready,
            "cmd_vel_publishers_excluding_smoke": cmd_publishers,
            "single_cmd_authority": len(cmd_publishers) == 1,
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1},
            "start_gt_xyz": list(start_gt) if start_gt else None,
            "start_map_xyy": list(start_map) if start_map else None,
            "goal_status": "not_sent",
        }
        if not server_ready or start_gt is None or start_map is None:
            res["goal_status"] = "precondition_failed"
            (out_dir / "nav_smoke_result.json").write_text(json.dumps(res, indent=2))
            print(json.dumps(res, indent=2))
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = self.goal_x
        goal_msg.pose.pose.position.y = self.goal_y
        goal_msg.pose.pose.orientation.w = 1.0

        t_start_sim = self.get_clock().now().nanoseconds * 1e-9
        send_future = self.action_client.send_goal_async(goal_msg)
        while not send_future.done():
            rclpy.spin_once(self, timeout_sec=0.05)
        gh = send_future.result()
        if not gh.accepted:
            res["goal_status"] = "rejected"
            (out_dir / "nav_smoke_result.json").write_text(json.dumps(res, indent=2))
            print(json.dumps(res, indent=2))
            return

        result_future = gh.get_result_async()
        last_rec = -1.0
        while not result_future.done():
            rclpy.spin_once(self, timeout_sec=0.05)
            now_s = self.get_clock().now().nanoseconds * 1e-9
            rel_s = now_s - t_start_sim
            if rel_s - last_rec >= 0.25:
                mp = self.map_pose()
                if mp and self.gt_xy:
                    self.traj.append({
                        "sim_rel_s": round(rel_s, 3),
                        "gt_x": round(self.gt_xy[0], 4), "gt_y": round(self.gt_xy[1], 4),
                        "map_x": round(mp[0], 4), "map_y": round(mp[1], 4),
                        "odom_x": round(self.odom_xy[0], 4) if self.odom_xy else None,
                        "odom_y": round(self.odom_xy[1], 4) if self.odom_xy else None,
                    })
                    last_rec = rel_s
            if rel_s >= self.timeout_s:
                cancel_f = gh.cancel_goal_async()
                while not cancel_f.done():
                    rclpy.spin_once(self, timeout_sec=0.05)
                res["goal_status"] = "timeout_cancelled"
                break

        if result_future.done():
            st = result_future.result().status
            status_map = {
                GoalStatus.STATUS_SUCCEEDED: "succeeded",
                GoalStatus.STATUS_ABORTED: "aborted",
                GoalStatus.STATUS_CANCELED: "canceled",
            }
            res["goal_status"] = status_map.get(st, f"code_{st}")

        # Verify zero-velocity final stop
        zero = Twist()
        t_stop0 = time.monotonic()
        max_w = 999.0
        while time.monotonic() - t_stop0 < 3.0:
            self.cmd_pub.publish(zero)
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.wheel_vels:
                ws = [abs(v) for k, v in self.wheel_vels.items() if "wheel" in k]
                if ws:
                    max_w = max(ws)
        end_gt = self.gt_xy
        end_map = self.map_pose()
        res["end_sim_rel_s"] = round(self.get_clock().now().nanoseconds * 1e-9 - t_start_sim, 2)
        res["end_gt_xyz"] = list(end_gt) if end_gt else None
        res["end_map_xyy"] = list(end_map) if end_map else None
        res["physical_goal_err_m"] = round(math.hypot(end_gt[0] - self.goal_x, end_gt[1] - self.goal_y), 4) if end_gt else None
        res["estimated_goal_err_m"] = round(math.hypot(end_map[0] - self.goal_x, end_map[1] - self.goal_y), 4) if end_map else None
        res["path_disp_m"] = round(math.hypot(end_gt[0] - start_gt[0], end_gt[1] - start_gt[1]), 4) if end_gt else None
        res["final_max_wheel_rad_s"] = round(max_w, 6)
        res["tf_multi_parent_conflicts"] = {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1}
        res["n_samples"] = len(self.traj)
        (out_dir / "nav_smoke_result.json").write_text(json.dumps(res, indent=2))
        (out_dir / "nav_smoke_traj.jsonl").write_text("\n".join(json.dumps(r) for r in self.traj) + "\n")
        print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal-x", type=float, default=-10.0)
    ap.add_argument("--goal-y", type=float, default=2.0)
    ap.add_argument("--timeout-s", type=float, default=90.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    rclpy.init()
    node = NavSmokeNode(args.goal_x, args.goal_y, args.timeout_s)
    try:
        node.run(args.out_dir)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
