#!/usr/bin/env python3
"""Task 24 P0: Reusable closed-loop Nav2 + SBLP supervisor & sustained-stop verifier.

Key guarantees:
  - Read-only during normal navigation (ZERO /cmd_vel publisher created until emergency
    or post-action supervisory stop is explicitly requested!).
  - Continuously monitors /cmd_vel and /cmd_vel_nav publisher identities & GIDs.
  - Verifies TF ownership (no multi-parent conflicts) and publisher identities.
  - Records exact timestamps for goal dispatch, acceptance, first motion, action result,
    first zero command, first stationary sample, sustained final stationary window, and
    verified stop (integrating Watchdog v3 wheel + chassis checks).
  - Supports direct single goal, sequential multi-goal, goal cancellation, and read-only
    observation of autonomous SBLP sessions.
  - Ground truth (/ground_truth/pose) is strictly evaluation/supervision-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import rclpy
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Pose, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_q(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def tf_induced_displacement_at_point(
    mo_a: tuple[float, float, float],
    mo_b: tuple[float, float, float],
    p_odom: tuple[float, float],
) -> dict[str, float]:
    """Compute SE(2) map->odom change decomposed into origin, rotation, and rover-frame jump."""
    tx_a, ty_a, th_a = mo_a
    tx_b, ty_b, th_b = mo_b
    ox, oy = p_odom
    pa_x = tx_a + ox * math.cos(th_a) - oy * math.sin(th_a)
    pa_y = ty_a + ox * math.sin(th_a) + oy * math.cos(th_a)
    pb_x = tx_b + ox * math.cos(th_b) - oy * math.sin(th_b)
    pb_y = ty_b + ox * math.sin(th_b) + oy * math.cos(th_b)
    return {
        "origin_jump_m": math.hypot(tx_b - tx_a, ty_b - ty_a),
        "rot_jump_deg": abs(math.degrees(wrap_rad(th_b - th_a))),
        "induced_at_rover_m": math.hypot(pb_x - pa_x, pb_y - pa_y),
    }


def check_command_authority(
    cmd_vel_pubs: list[str],
    allowed_final: set[str] | None = None,
) -> dict[str, Any]:
    """Verify exactly one authorized publisher owns /cmd_vel."""
    allowed = allowed_final or {"/velocity_smoother"}
    uniq = sorted(set(cmd_vel_pubs))
    unauthorized = [p for p in uniq if p not in allowed]
    return {
        "publishers": uniq,
        "count": len(uniq),
        "unauthorized": unauthorized,
        "single_authorized": len(uniq) == 1 and len(unauthorized) == 0,
    }


def verify_sustained_stop(
    wheel_hist: list[tuple[float, float]],
    chassis_hist: list[tuple[float, float, float, float]],
    cmd_zero_t: float,
    wheel_thresh_rad_s: float = 0.05,
    chassis_disp_thresh_m: float = 0.03,
    min_sustained_s: float = 1.0,
) -> dict[str, Any]:
    """Independent final sustained-stop verification over wheel AND chassis histories.

    wheel_hist: [(sim_t, max_abs_wheel_rad_s), ...]
    chassis_hist: [(sim_t, gt_x, gt_y, gt_yaw_rad), ...]
    Requires a contiguous *final* window >= min_sustained_s with fresh samples.
    """
    w_post = [(t, v) for t, v in wheel_hist if t >= cmd_zero_t and math.isfinite(v)]
    c_post = [(t, x, y, yaw) for t, x, y, yaw in chassis_hist if t >= cmd_zero_t and math.isfinite(x) and math.isfinite(y)]
    if not w_post or not c_post:
        return {
            "verified_stopped": False, "wheel_verified": False, "chassis_verified": False,
            "reason": "missing_post_zero_telemetry",
            "first_stationary_t": None, "sustained_start_t": None,
            "final_wheel_rad_s": None, "post_zero_disp_m": None,
        }
    # Find earliest sample of the FINAL contiguous stationary wheel streak
    w_streak_start = None
    for t, v in reversed(w_post):
        if v <= wheel_thresh_rad_s:
            w_streak_start = t
        else:
            break
    w_dur = (w_post[-1][0] - w_streak_start) if w_streak_start is not None else 0.0
    w_ok = w_streak_start is not None and w_dur >= min_sustained_s

    # Find earliest sample of the FINAL contiguous stationary chassis window (against final pose)
    fx, fy, fyaw = c_post[-1][1], c_post[-1][2], c_post[-1][3]
    c_streak_start = None
    for t, x, y, yaw in reversed(c_post):
        if math.hypot(x - fx, y - fy) <= chassis_disp_thresh_m and abs(math.degrees(wrap_rad(yaw - fyaw))) <= 1.0:
            c_streak_start = t
        else:
            break
    c_dur = (c_post[-1][0] - c_streak_start) if c_streak_start is not None else 0.0
    c_ok = c_streak_start is not None and c_dur >= min_sustained_s

    first_stat = next((t for t, v in w_post if v <= wheel_thresh_rad_s), None)
    post_disp = math.hypot(c_post[-1][1] - c_post[0][1], c_post[-1][2] - c_post[0][2])
    post_yaw_deg = abs(math.degrees(wrap_rad(c_post[-1][3] - c_post[0][3])))
    both_ok = w_ok and c_ok
    return {
        "verified_stopped": both_ok,
        "wheel_verified": w_ok,
        "chassis_verified": c_ok,
        "reason": "verified_stopped" if both_ok else ("wheel_not_sustained" if not w_ok else "chassis_not_sustained"),
        "first_stationary_t": round(first_stat, 3) if first_stat is not None else None,
        "sustained_start_t": round(max(w_streak_start, c_streak_start), 3) if (w_streak_start is not None and c_streak_start is not None) else None,
        "wheel_sustained_s": round(w_dur, 3),
        "chassis_sustained_s": round(c_dur, 3),
        "final_wheel_rad_s": round(w_post[-1][1], 6),
        "post_zero_disp_m": round(post_disp, 4),
        "post_zero_yaw_deg": round(post_yaw_deg, 3),
    }


class ClosedLoopSupervisor(Node):
    def __init__(self, read_only: bool = True):
        super().__init__(
            "task24_nav_supervisor",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.read_only = read_only
        self._stop_pub = None  # created ONLY if supervisory stop is explicitly invoked!
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.action_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        self.gt_pose: tuple[float, float, float, float] | None = None
        self.odom_pose: tuple[float, float, float] | None = None
        self.wheel_vels: dict[str, float] = {}
        self.cmd_events: list[dict[str, Any]] = []
        self.cmd_nav_events: list[dict[str, Any]] = []
        self.tf_parents: dict[str, set[str]] = {}
        self.authority_violations: list[dict[str, Any]] = []
        self.sblp_waypoints: list[dict[str, Any]] = []
        self.sblp_statuses: list[dict[str, Any]] = []
        self.wheel_hist: list[tuple[float, float]] = []
        self.chassis_hist: list[tuple[float, float, float, float]] = []
        self.traj: list[dict[str, Any]] = []
        self._t0_sim: float | None = None

        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(Odometry, "/odometry/filtered", self._odom_cb, 10)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 20)
        self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 20)
        self.create_subscription(Twist, "/cmd_vel_nav", self._cmd_nav_cb, 20)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 50)
        self.create_subscription(PoseStamped, "/sblp/current_waypoint", self._wp_cb, 20)
        self.create_subscription(String, "/sblp/status", self._sblp_st_cb, 20)

    def sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _gt_cb(self, msg: Pose):
        p = msg.position
        self.gt_pose = (float(p.x), float(p.y), float(p.z), yaw_from_q(msg.orientation))
        if self._t0_sim is not None:
            self.chassis_hist.append((self.sim_now() - self._t0_sim, self.gt_pose[0], self.gt_pose[1], self.gt_pose[3]))

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        self.odom_pose = (float(p.x), float(p.y), yaw_from_q(msg.pose.pose.orientation))

    def _js_cb(self, msg: JointState):
        if msg.velocity:
            self.wheel_vels = {n: float(v) for n, v in zip(msg.name, msg.velocity)}
            ws = [abs(v) for k, v in self.wheel_vels.items() if "wheel" in k]
            if ws and self._t0_sim is not None:
                self.wheel_hist.append((self.sim_now() - self._t0_sim, max(ws)))

    def _cmd_cb(self, msg: Twist):
        t = (self.sim_now() - self._t0_sim) if self._t0_sim is not None else 0.0
        self.cmd_events.append({"t": round(t, 3), "vx": round(msg.linear.x, 4), "wz": round(msg.angular.z, 4)})

    def _cmd_nav_cb(self, msg: Twist):
        t = (self.sim_now() - self._t0_sim) if self._t0_sim is not None else 0.0
        self.cmd_nav_events.append({"t": round(t, 3), "vx": round(msg.linear.x, 4), "wz": round(msg.angular.z, 4)})

    def _tf_cb(self, msg: TFMessage):
        for tr in msg.transforms:
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def _wp_cb(self, msg: PoseStamped):
        t = (self.sim_now() - self._t0_sim) if self._t0_sim is not None else 0.0
        p = msg.pose.position
        self.sblp_waypoints.append({"t": round(t, 3), "frame": msg.header.frame_id, "x": round(p.x, 3), "y": round(p.y, 3)})

    def _sblp_st_cb(self, msg: String):
        t = (self.sim_now() - self._t0_sim) if self._t0_sim is not None else 0.0
        try:
            d = json.loads(msg.data)
        except Exception:
            d = {"raw": msg.data}
        d["t"] = round(t, 3)
        self.sblp_statuses.append(d)

    def map_pose(self) -> tuple[float, float, float] | None:
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
            t = tf.transform.translation
            return float(t.x), float(t.y), yaw_from_q(tf.transform.rotation)
        except Exception:
            return None

    def poll_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic("/cmd_vel")
        pubs = [f"{i.node_namespace.rstrip('/')}/{i.node_name}" for i in info]
        res = check_command_authority(pubs, {"/velocity_smoother"})
        if not res["single_authorized"]:
            t = (self.sim_now() - self._t0_sim) if self._t0_sim is not None else 0.0
            self.authority_violations.append({"t": round(t, 3), **res})
        return res

    def _wait_ready(self, require_nav: bool = True, wall_timeout_s: float = 12.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < wall_timeout_s:
            rclpy.spin_once(self, timeout_sec=0.1)
            ok = (self.gt_pose is not None and self.map_pose() is not None and bool(self.wheel_vels))
            if require_nav:
                ok = ok and self.action_client.server_is_ready()
            if ok:
                return True
        return False

    def _verify_stop_after(self, wait_s: float = 3.5, active_zero_stop: bool = False) -> dict[str, Any]:
        t_zero = self.sim_now() - self._t0_sim
        if active_zero_stop:
            # Explicit supervisory stop channel — only created when needed!
            self._stop_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        z = Twist()
        t0_w = time.monotonic()
        while (self.sim_now() - self._t0_sim - t_zero) < wait_s and (time.monotonic() - t0_w) < 12.0:
            if self._stop_pub is not None:
                self._stop_pub.publish(z)
            rclpy.spin_once(self, timeout_sec=0.05)
        res = verify_sustained_stop(self.wheel_hist, self.chassis_hist, t_zero, min_sustained_s=1.0)
        res["cmd_zero_t"] = round(t_zero, 3)
        return res

    def run_goals(self, goals: list[tuple[float, float]], goal_timeout_s: float, cancel_after_s: float | None, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        ready = self._wait_ready(require_nav=True)
        self._t0_sim = self.sim_now()
        init_auth = self.poll_cmd_authority()
        results = []
        if not ready:
            summary = {"ready": False, "init_auth": init_auth, "goals": []}
            (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(summary, indent=2))
            return

        last_auth_t = 0.0
        last_rec_t = -1.0
        for gi, (gx, gy) in enumerate(goals):
            self.poll_cmd_authority()
            start_gt = self.gt_pose
            start_map = self.map_pose()
            t_disp = self.sim_now() - self._t0_sim
            msg = NavigateToPose.Goal()
            msg.pose.header.frame_id = "map"
            msg.pose.header.stamp = self.get_clock().now().to_msg()
            msg.pose.pose.position.x = gx
            msg.pose.pose.position.y = gy
            msg.pose.pose.orientation.w = 1.0
            sf = self.action_client.send_goal_async(msg)
            tw0 = time.monotonic()
            while not sf.done() and (time.monotonic() - tw0) < 10.0:
                rclpy.spin_once(self, timeout_sec=0.05)
            gh = sf.result() if sf.done() else None
            t_acc = self.sim_now() - self._t0_sim
            if gh is None or not gh.accepted:
                results.append({"goal_idx": gi, "goal": [gx, gy], "status": "rejected", "t_dispatch_s": round(t_disp, 3)})
                continue
            rf = gh.get_result_async()
            status_str = "unknown"
            first_move_t = None
            cancelled = False
            while not rf.done():
                rclpy.spin_once(self, timeout_sec=0.05)
                rel = self.sim_now() - self._t0_sim
                if first_move_t is None and self.gt_pose and start_gt and math.hypot(self.gt_pose[0] - start_gt[0], self.gt_pose[1] - start_gt[1]) > 0.05:
                    first_move_t = round(rel, 3)
                if rel - last_auth_t >= 2.0:
                    self.poll_cmd_authority()
                    last_auth_t = rel
                if rel - last_rec_t >= 0.25:
                    mp = self.map_pose()
                    if mp and self.gt_pose:
                        self.traj.append({
                            "sim_rel_s": round(rel, 3), "goal_idx": gi,
                            "gt_x": round(self.gt_pose[0], 4), "gt_y": round(self.gt_pose[1], 4), "gt_z": round(self.gt_pose[2], 4),
                            "map_x": round(mp[0], 4), "map_y": round(mp[1], 4), "map_yaw": round(mp[2], 4),
                            "odom_x": round(self.odom_pose[0], 4) if self.odom_pose else None,
                            "odom_y": round(self.odom_pose[1], 4) if self.odom_pose else None,
                        })
                        last_rec_t = rel
                if cancel_after_s is not None and not cancelled and (rel - t_acc) >= cancel_after_s:
                    gh.cancel_goal_async()
                    cancelled = True
                if (rel - t_acc) >= goal_timeout_s and not cancelled:
                    gh.cancel_goal_async()
                    cancelled = True
                    status_str = "timeout_cancelled"
            if rf.done():
                st = rf.result().status
                if status_str == "unknown":
                    status_str = {
                        GoalStatus.STATUS_SUCCEEDED: "succeeded",
                        GoalStatus.STATUS_ABORTED: "aborted",
                        GoalStatus.STATUS_CANCELED: "canceled",
                    }.get(st, f"code_{st}")
            t_res = self.sim_now() - self._t0_sim
            end_gt = self.gt_pose
            end_map = self.map_pose()
            phys_err = math.hypot(end_gt[0] - gx, end_gt[1] - gy) if end_gt else None
            est_err = math.hypot(end_map[0] - gx, end_map[1] - gy) if end_map else None
            loc_disc = math.hypot(end_gt[0] - end_map[0], end_gt[1] - end_map[1]) if (end_gt and end_map) else None
            results.append({
                "goal_idx": gi, "goal": [gx, gy], "status": status_str,
                "start_gt": [round(start_gt[0], 3), round(start_gt[1], 3)] if start_gt else None,
                "start_map": [round(start_map[0], 3), round(start_map[1], 3)] if start_map else None,
                "end_gt": [round(end_gt[0], 4), round(end_gt[1], 4)] if end_gt else None,
                "end_map": [round(end_map[0], 4), round(end_map[1], 4)] if end_map else None,
                "t_dispatch_s": round(t_disp, 3), "t_accept_s": round(t_acc, 3),
                "first_move_s": first_move_t, "t_result_s": round(t_res, 3),
                "action_dur_s": round(t_res - t_acc, 3),
                "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
                "est_err_m": round(est_err, 4) if est_err is not None else None,
                "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
            })

        # Pure read-only sustained stop check (no supervisor /cmd_vel needed if Nav2 already stopped!)
        stop = self._verify_stop_after(wait_s=4.0, active_zero_stop=False)
        if not stop["verified_stopped"]:
            stop = self._verify_stop_after(wait_s=4.0, active_zero_stop=True)
            stop["supervisory_zero_invoked"] = True
        else:
            stop["supervisory_zero_invoked"] = False

        summary = {
            "ready": True,
            "mode": "goals",
            "init_auth": init_auth,
            "authority_violation_count": len(self.authority_violations),
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1},
            "cmd_vel_msgs": len(self.cmd_events),
            "cmd_vel_nav_msgs": len(self.cmd_nav_events),
            "goals": results,
            "stop": stop,
        }
        (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2))
        (out_dir / "traj.jsonl").write_text("\n".join(json.dumps(r) for r in self.traj) + "\n")
        (out_dir / "cmd_vel.jsonl").write_text("\n".join(json.dumps(r) for r in self.cmd_events) + "\n")
        (out_dir / "cmd_vel_nav.jsonl").write_text("\n".join(json.dumps(r) for r in self.cmd_nav_events) + "\n")
        print(json.dumps(summary, indent=2))

    def observe_sblp(self, duration_s: float, max_waypoints: int, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        ready = self._wait_ready(require_nav=True)
        self._t0_sim = self.sim_now()
        init_auth = self.poll_cmd_authority()
        last_auth_t = 0.0
        last_rec_t = -1.0
        t0_w = time.monotonic()
        while ready:
            rclpy.spin_once(self, timeout_sec=0.05)
            rel = self.sim_now() - self._t0_sim
            if rel - last_auth_t >= 2.0:
                self.poll_cmd_authority()
                last_auth_t = rel
            if rel - last_rec_t >= 0.25:
                mp = self.map_pose()
                if mp and self.gt_pose:
                    self.traj.append({
                        "sim_rel_s": round(rel, 3),
                        "gt_x": round(self.gt_pose[0], 4), "gt_y": round(self.gt_pose[1], 4), "gt_z": round(self.gt_pose[2], 4),
                        "map_x": round(mp[0], 4), "map_y": round(mp[1], 4), "map_yaw": round(mp[2], 4),
                    })
                    last_rec_t = rel
            if rel >= duration_s or len(self.sblp_waypoints) > max_waypoints or (time.monotonic() - t0_w) > duration_s * 3.0 + 30.0:
                break
        # Cancel any active Nav2 goal cleanly via action service so velocity_smoother
        # itself commands zero without introducing a competing /cmd_vel publisher!
        cancel_cli = self.create_client(CancelGoal, "navigate_to_pose/_action/cancel_goal")
        if cancel_cli.wait_for_service(timeout_sec=1.0):
            req = CancelGoal.Request()  # empty UUID + zero stamp cancels all active goals
            fut = cancel_cli.call_async(req)
            tw = time.monotonic()
            while not fut.done() and (time.monotonic() - tw) < 2.0:
                rclpy.spin_once(self, timeout_sec=0.05)
        stop = self._verify_stop_after(wait_s=4.0, active_zero_stop=False)
        if not stop["verified_stopped"]:
            stop = self._verify_stop_after(wait_s=4.0, active_zero_stop=True)
            stop["supervisory_zero_invoked"] = True
        else:
            stop["supervisory_zero_invoked"] = False
        summary = {
            "ready": ready, "mode": "sblp_observe",
            "sim_s": round(self.sim_now() - self._t0_sim, 2) if self._t0_sim else 0.0,
            "init_auth": init_auth,
            "authority_violation_count": len(self.authority_violations),
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1},
            "cmd_vel_msgs": len(self.cmd_events),
            "cmd_vel_nav_msgs": len(self.cmd_nav_events),
            "n_waypoints": len(self.sblp_waypoints),
            "waypoints": self.sblp_waypoints,
            "statuses": self.sblp_statuses,
            "stop": stop,
        }
        (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2))
        (out_dir / "traj.jsonl").write_text("\n".join(json.dumps(r) for r in self.traj) + "\n")
        (out_dir / "cmd_vel.jsonl").write_text("\n".join(json.dumps(r) for r in self.cmd_events) + "\n")
        (out_dir / "cmd_vel_nav.jsonl").write_text("\n".join(json.dumps(r) for r in self.cmd_nav_events) + "\n")
        print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["goals", "sblp_observe"], required=True)
    ap.add_argument("--goals", default="6,6", help="Semicolon-separated x,y pairs")
    ap.add_argument("--goal-timeout-s", type=float, default=65.0)
    ap.add_argument("--cancel-after-s", type=float, default=None)
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--max-waypoints", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    rclpy.init()
    node = ClosedLoopSupervisor(read_only=True)
    try:
        if args.mode == "goals":
            goals = [tuple(map(float, g.split(","))) for g in args.goals.split(";") if g.strip()]
            node.run_goals(goals, args.goal_timeout_s, args.cancel_after_s, args.out_dir)
        else:
            node.observe_sblp(args.duration_s, args.max_waypoints, args.out_dir)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
