#!/usr/bin/env python3
"""Task 25 P1-P3: Closed-loop Nav2 + SBLP supervisor with strict session termination,
endpoint-GID command authority auditing, simultaneous sustained stop verification,
and canonical waypoint-lifecycle accounting.

Key guarantees:
  - Read-only during normal navigation & normal stop verification (ZERO /cmd_vel
    publisher created unless explicit emergency fallback stop is invoked).
  - Never overwrites a failed normal stop with a successful fallback stop.
  - Preserves individual publisher endpoint records (including GIDs) — duplicate
    endpoints sharing the same node name are ALWAYS detected.
  - Enforces a common overlapping contiguous final stationary window with fresh,
    finite, monotonic, gap-bounded wheel AND independent chassis telemetry.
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
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener


REQUIRED_WHEELS = (
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
)


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_q(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def msg_stamp_s(msg) -> float | None:
    """Return header.stamp in seconds when present and nonzero, else None."""
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None:
        return None
    sec = int(getattr(st, "sec", 0))
    nsec = int(getattr(st, "nanosec", 0))
    if sec == 0 and nsec == 0:
        return None
    return sec + nsec * 1e-9


def tf_induced_displacement_at_point(
    mo_a: tuple[float, float, float],
    mo_b: tuple[float, float, float],
    p_odom: tuple[float, float],
) -> dict[str, float]:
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
    cmd_vel_endpoints: list[Any],
    allowed_final: set[str] | None = None,
) -> dict[str, Any]:
    """Verify EXACTLY ONE publisher endpoint owns /cmd_vel.

    NEVER deduplicates by node name! Accepts either:
      - list[str]: node names (each entry counts as a distinct endpoint)
      - list[dict]: {'node': str, 'gid': str}
    """
    allowed = allowed_final or {"/velocity_smoother"}
    names: list[str] = []
    gids: list[str] = []
    for idx, ep in enumerate(cmd_vel_endpoints):
        if isinstance(ep, dict):
            names.append(str(ep.get("node", "")))
            gids.append(str(ep.get("gid", f"idx_{idx}")))
        else:
            names.append(str(ep))
            gids.append(f"idx_{idx}")
    seen: dict[str, int] = {}
    for n in names:
        seen[n] = seen.get(n, 0) + 1
    duplicates = sorted(n for n, c in seen.items() if c > 1)
    unauthorized = [n for n in names if n not in allowed]
    single_ok = (len(names) == 1) and (not unauthorized)
    missing = len(names) == 0
    return {
        "endpoints": [{"node": n, "gid": g} for n, g in zip(names, gids)],
        "publishers": sorted(names),
        "count": len(names),
        "duplicate_names": duplicates,
        "unauthorized": sorted(set(unauthorized)),
        "missing_authority": missing,
        "single_authorized": single_ok,
    }


def _check_stream_integrity(
    ts: list[float],
    max_gap_s: float,
    eval_t: float | None,
    max_stale_s: float,
    max_future_skew_s: float = 0.05,
) -> tuple[bool, str | None]:
    if len(ts) < 2:
        return False, "insufficient_samples"
    for i in range(len(ts)):
        if not math.isfinite(ts[i]):
            return False, "non_finite_timestamp"
        if eval_t is not None and ts[i] > eval_t + max_future_skew_s:
            return False, "future_timestamp"
        if i > 0:
            dt = ts[i] - ts[i - 1]
            if dt < 0.0:
                return False, "timestamp_reversal"
            if dt == 0.0:
                return False, "duplicate_timestamp"
            if dt > max_gap_s:
                return False, f"inter_sample_gap_{dt:.3f}s"
    if eval_t is not None and (eval_t - ts[-1]) > max_stale_s:
        return False, f"stale_telemetry_{eval_t - ts[-1]:.3f}s"
    return True, None


def _check_chassis_stream_integrity(
    c_raw: list[tuple[float, float, float, float]],
    max_gap_s: float,
    eval_t: float | None,
    max_stale_s: float,
    max_future_skew_s: float = 0.05,
    stamp_source: str = "unknown",
) -> tuple[bool, str | None, dict[str, int]]:
    """Classify chassis timestamp anomalies WITHOUT silently discarding contradictions."""
    diag = {
        "dup_identical_pose": 0,
        "dup_contradictory_pose": 0,
        "reversals": 0,
        "non_finite": 0,
    }
    if len(c_raw) < 2:
        return False, "insufficient_samples", diag
    for i in range(len(c_raw)):
        t, x, y, yaw = c_raw[i]
        if not math.isfinite(t):
            diag["non_finite"] += 1
            return False, "non_finite_timestamp", diag
        if eval_t is not None and t > eval_t + max_future_skew_s:
            return False, "future_timestamp", diag
        if i > 0:
            pt, px, py, pyaw = c_raw[i - 1]
            dt = t - pt
            if dt < 0.0:
                diag["reversals"] += 1
                return False, "timestamp_reversal", diag
            if dt == 0.0:
                same_pose = (
                    math.hypot(x - px, y - py) <= 1e-6
                    and abs(math.degrees(wrap_rad(yaw - pyaw))) <= 1e-4
                )
                if same_pose:
                    diag["dup_identical_pose"] += 1
                    err = (
                        "observer_clock_duplicate"
                        if stamp_source == "observer_clock_unstamped"
                        else "duplicate_identical_pose"
                    )
                    return False, err, diag
                diag["dup_contradictory_pose"] += 1
                return False, "contradictory_duplicate_timestamp", diag
            if dt > max_gap_s:
                return False, f"inter_sample_gap_{dt:.3f}s", diag
    if eval_t is not None and (eval_t - c_raw[-1][0]) > max_stale_s:
        return False, f"stale_telemetry_{eval_t - c_raw[-1][0]:.3f}s", diag
    return True, None, diag


def verify_sustained_stop(
    wheel_hist: list[tuple[float, float]],
    chassis_hist: list[tuple[float, float, float, float]],
    stop_request_t: float,
    wheel_thresh_rad_s: float = 0.05,
    chassis_disp_thresh_m: float = 0.03,
    chassis_yaw_thresh_deg: float = 1.0,
    min_sustained_s: float = 1.0,
    max_gap_s: float = 0.35,
    eval_t: float | None = None,
    max_stale_s: float = 0.5,
    wheel_complete_hist: list[tuple[float, dict[str, float]]] | None = None,
    required_wheels: tuple[str, ...] = REQUIRED_WHEELS,
    cancel_ack_t: float | None = None,
    first_zero_cmd_t: float | None = None,
    last_zero_cmd_before_stop_t: float | None = None,
    max_future_skew_s: float = 0.05,
    chassis_stamp_source: str = "unknown",
) -> dict[str, Any]:
    """Strict independent physical stop verification (Task 26 P2).

    Inspects FULL streams for non-finite timestamps, reversals across the stop
    boundary, duplicate timestamps, and future timestamps BEFORE slicing to the
    post-stop interval. Also verifies wheel-completeness timestamp alignment.
    """
    base = {
        "verified_stopped": False,
        "wheel_verified": False,
        "chassis_verified": False,
        "reason": "uninitialized",
        "stop_request_t_s": round(stop_request_t, 4),
        "cancel_ack_t_s": round(cancel_ack_t, 4) if cancel_ack_t is not None else None,
        "last_zero_cmd_before_stop_t_s": round(last_zero_cmd_before_stop_t, 4) if last_zero_cmd_before_stop_t is not None else None,
        "first_zero_cmd_t_s": round(first_zero_cmd_t, 4) if first_zero_cmd_t is not None else None,
        "first_stationary_wheel_t_s": None,
        "first_stationary_chassis_t_s": None,
        "common_window_start_t_s": None,
        "common_window_end_t_s": None,
        "common_sustained_s": 0.0,
        "verified_stop_t_s": None,
        "wheel_sustained_s": 0.0,
        "chassis_sustained_s": 0.0,
        "wheel_sample_count": 0,
        "chassis_sample_count": 0,
        "final_wheel_rad_s": None,
        "post_zero_disp_m": None,
        "post_zero_yaw_deg": None,
    }

    # Pre-slice checks: NEVER silently drop non-finite timestamps or cross-boundary reversals!
    for label, stream in (("wheel", wheel_hist), ("chassis", chassis_hist)):
        for i, row in enumerate(stream):
            t = row[0]
            if not math.isfinite(t):
                base["reason"] = f"{label}_non_finite_timestamp"
                return base
            if eval_t is not None and t > eval_t + max_future_skew_s:
                base["reason"] = f"{label}_future_timestamp"
                return base
            if i > 0 and t < stream[i - 1][0]:
                base["reason"] = f"{label}_timestamp_reversal"
                return base

    w_raw = [(t, v) for t, v in wheel_hist if t >= stop_request_t]
    c_raw = [(t, x, y, yaw) for t, x, y, yaw in chassis_hist if t >= stop_request_t]
    base["wheel_sample_count"] = len(w_raw)
    base["chassis_sample_count"] = len(c_raw)

    if not w_raw or not c_raw:
        base["reason"] = "missing_post_zero_telemetry"
        return base

    if any(not math.isfinite(v) for _, v in w_raw):
        base["reason"] = "non_finite_wheel_sample"
        return base
    if any(not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)) for _, x, y, yaw in c_raw):
        base["reason"] = "non_finite_chassis_sample"
        return base

    w_ok_int, w_err = _check_stream_integrity([t for t, _ in w_raw], max_gap_s, eval_t, max_stale_s, max_future_skew_s)
    if not w_ok_int:
        base["reason"] = f"wheel_{w_err}"
        return base
    c_ok_int, c_err, c_diag = _check_chassis_stream_integrity(
        c_raw, max_gap_s, eval_t, max_stale_s, max_future_skew_s, stamp_source=chassis_stamp_source
    )
    base["chassis_stamp_source"] = chassis_stamp_source
    base["chassis_integrity_diag"] = c_diag
    if not c_ok_int:
        base["reason"] = f"chassis_{c_err}"
        return base

    # Verify required wheels are all present, finite, aligned to wheel_hist timestamps,
    # AND consistent with aggregate wheel velocity (individual wheels are authoritative!).
    indiv_max_series: list[tuple[float, float]] | None = None
    if wheel_complete_hist is not None:
        for t, _ in wheel_complete_hist:
            if not math.isfinite(t):
                base["reason"] = "wheel_complete_non_finite_timestamp"
                return base
        wc_post = [(t, d) for t, d in wheel_complete_hist if t >= stop_request_t]
        if not wc_post:
            base["reason"] = "missing_wheel_joint_map"
            return base
        if len(wc_post) != len(w_raw) or any(abs(wc_post[i][0] - w_raw[i][0]) > 1e-6 for i in range(len(w_raw))):
            base["reason"] = "wheel_completeness_timestamp_mismatch"
            return base
        indiv_max_series = []
        for idx, (tw, d) in enumerate(wc_post):
            vals = []
            for wn in required_wheels:
                if wn not in d:
                    base["reason"] = f"missing_or_invalid_wheel_{wn}"
                    return base
                v_i = d[wn]
                if not math.isfinite(v_i):
                    base["reason"] = f"non_finite_individual_wheel_{wn}"
                    return base
                vals.append(abs(v_i))
            indiv_max = max(vals)
            if abs(indiv_max - abs(w_raw[idx][1])) > 1e-3:
                base["reason"] = "wheel_aggregate_individual_mismatch"
                return base
            indiv_max_series.append((tw, indiv_max))

    # Final contiguous stationary wheel streak (uses AUTHORITATIVE individual max when available)
    w_eval = indiv_max_series if indiv_max_series is not None else w_raw
    w_streak_start = None
    for t, v in reversed(w_eval):
        if abs(v) <= wheel_thresh_rad_s:
            w_streak_start = t
        else:
            break
    w_end = w_eval[-1][0]
    w_dur = (w_end - w_streak_start) if w_streak_start is not None else 0.0
    w_ok = (w_streak_start is not None) and (w_dur >= min_sustained_s)

    # Final contiguous stationary chassis streak (relative to final pose)
    fx, fy, fyaw = c_raw[-1][1], c_raw[-1][2], c_raw[-1][3]
    c_streak_start = None
    for t, x, y, yaw in reversed(c_raw):
        if (math.hypot(x - fx, y - fy) <= chassis_disp_thresh_m
                and abs(math.degrees(wrap_rad(yaw - fyaw))) <= chassis_yaw_thresh_deg):
            c_streak_start = t
        else:
            break
    c_end = c_raw[-1][0]
    c_dur = (c_end - c_streak_start) if c_streak_start is not None else 0.0
    c_ok = (c_streak_start is not None) and (c_dur >= min_sustained_s)

    # Common overlapping final stationary window!
    common_start = max(w_streak_start, c_streak_start) if (w_streak_start is not None and c_streak_start is not None) else None
    common_end = min(w_end, c_end)
    common_dur = (common_end - common_start) if (common_start is not None and common_end >= common_start) else 0.0

    # First stationary timestamps
    first_w = next((t for t, v in w_raw if abs(v) <= wheel_thresh_rad_s), None)
    # First chassis sample within final tolerance of its own next-sample (stationary)
    first_c = None
    for i in range(1, len(c_raw)):
        dt = c_raw[i][0] - c_raw[i - 1][0]
        if dt > 0:
            v_lin = math.hypot(c_raw[i][1] - c_raw[i - 1][1], c_raw[i][2] - c_raw[i - 1][2]) / dt
            if v_lin <= 0.03:
                first_c = c_raw[i][0]
                break

    post_disp = math.hypot(c_raw[-1][1] - c_raw[0][1], c_raw[-1][2] - c_raw[0][2])
    post_yaw_deg = abs(math.degrees(wrap_rad(c_raw[-1][3] - c_raw[0][3])))

    # Also confirm both streaks have dense coverage inside the common window
    common_ok = False
    if w_ok and c_ok and common_start is not None and common_dur >= min_sustained_s:
        w_in = [t for t, _ in w_raw if common_start <= t <= common_end]
        c_in = [t for t, *_ in c_raw if common_start <= t <= common_end]
        common_ok = (len(w_in) >= 3) and (len(c_in) >= 3)

    if common_ok:
        reason = "verified_stopped"
    elif not w_ok:
        reason = "wheel_not_sustained"
    elif not c_ok:
        reason = "chassis_not_sustained"
    elif common_dur < min_sustained_s:
        reason = "non_overlapping_stationary_windows"
    else:
        reason = "sparse_common_window"

    base.update({
        "verified_stopped": common_ok,
        "wheel_verified": w_ok,
        "chassis_verified": c_ok,
        "reason": reason,
        "first_stationary_wheel_t_s": round(first_w, 4) if first_w is not None else None,
        "first_stationary_chassis_t_s": round(first_c, 4) if first_c is not None else None,
        "common_window_start_t_s": round(common_start, 4) if common_start is not None else None,
        "common_window_end_t_s": round(common_end, 4),
        "common_sustained_s": round(common_dur, 4),
        "verified_stop_t_s": round(common_end, 4) if common_ok else None,
        "wheel_sustained_s": round(w_dur, 4),
        "chassis_sustained_s": round(c_dur, 4),
        "final_wheel_rad_s": round(abs(w_raw[-1][1]), 6),
        "post_zero_disp_m": round(post_disp, 4),
        "post_zero_yaw_deg": round(post_yaw_deg, 3),
    })
    return base


def _uuid_hex(goal_handle) -> str | None:
    try:
        gid = getattr(goal_handle, "goal_id", None)
        if gid is not None and hasattr(gid, "uuid"):
            return bytes(gid.uuid).hex()
    except Exception:
        pass
    return None


class ClosedLoopSupervisor(Node):
    def __init__(self, session_id: str = "nav_session"):
        super().__init__(
            "task25_nav_supervisor",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.session_id = session_id
        self._stop_pub = None  # created ONLY if emergency fallback stop is explicitly invoked!
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.action_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.term_cli = self.create_client(Trigger, "/sblp/terminate_session")

        self.gt_pose: tuple[float, float, float, float] | None = None
        self.gt_recv_seq: int = 0
        self.gt_recv_wall_s: float | None = None
        self.gt_recv_sim_s: float | None = None
        self.gt_src_stamp_s: float | None = None
        self.eval_gt_frozen: bool = False  # diagnostic fault-injection ONLY (P5 B2)
        self.eval_gt_drop: bool = False    # diagnostic fault-injection ONLY (P5 B1)
        self.odom_pose: tuple[float, float, float] | None = None
        self.wheel_vels: dict[str, float] = {}
        self.cmd_events: list[dict[str, Any]] = []
        self.cmd_nav_events: list[dict[str, Any]] = []
        self.tf_parents: dict[str, set[str]] = {}
        self.authority_timeline: list[dict[str, Any]] = []
        self.authority_violations: list[dict[str, Any]] = []
        self.sblp_waypoints: list[dict[str, Any]] = []
        self.sblp_statuses: list[dict[str, Any]] = []
        self.sblp_events: list[dict[str, Any]] = []
        self.sblp_states: list[dict[str, Any]] = []
        self.emergency_pub_events: list[dict[str, Any]] = []
        self.wheel_hist: list[tuple[float, float]] = []
        self.wheel_complete_hist: list[tuple[float, dict[str, float]]] = []
        self.wheel_stamp_sources: set[str] = set()
        self.chassis_hist: list[tuple[float, float, float, float]] = []
        self.traj: list[dict[str, Any]] = []
        self._t0_sim: float | None = None

        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(Odometry, "/odometry/filtered", self._odom_cb, 10)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 20)
        self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 30)
        self.create_subscription(Twist, "/cmd_vel_nav", self._cmd_nav_cb, 30)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 50)
        self.create_subscription(PoseStamped, "/sblp/current_waypoint", self._wp_cb, 20)
        self.create_subscription(String, "/sblp/status", self._sblp_st_cb, 20)
        self.create_subscription(String, "/sblp/event", self._sblp_ev_cb, 30)
        self.create_subscription(String, "/sblp/session_state", self._sblp_ss_cb, 20)

    def sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def rel_t(self) -> float:
        return (self.sim_now() - self._t0_sim) if self._t0_sim is not None else 0.0

    def _gt_cb(self, msg: Pose):
        if self.eval_gt_drop:
            return
        if self.eval_gt_frozen and self.gt_pose is not None:
            return
        p = msg.position
        self.gt_pose = (float(p.x), float(p.y), float(p.z), yaw_from_q(msg.orientation))
        self.gt_recv_seq += 1
        self.gt_recv_wall_s = time.monotonic()
        self.gt_recv_sim_s = self.rel_t() if self._t0_sim is not None else 0.0
        if self._t0_sim is not None:
            self.chassis_hist.append((self.rel_t(), self.gt_pose[0], self.gt_pose[1], self.gt_pose[3]))

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        self.odom_pose = (float(p.x), float(p.y), yaw_from_q(msg.pose.pose.orientation))

    def _js_cb(self, msg: JointState):
        if msg.velocity:
            self.wheel_vels = {n: float(v) for n, v in zip(msg.name, msg.velocity)}
            ws = [abs(v) for k, v in self.wheel_vels.items() if "wheel" in k]
            if ws and self._t0_sim is not None:
                st = msg_stamp_s(msg)
                if st is not None:
                    t = st - self._t0_sim
                    self.wheel_stamp_sources.add("header_stamp")
                else:
                    t = self.rel_t()
                    self.wheel_stamp_sources.add("clock_fallback")
                self.wheel_hist.append((t, max(ws)))
                self.wheel_complete_hist.append((t, {wn: self.wheel_vels[wn] for wn in REQUIRED_WHEELS if wn in self.wheel_vels}))

    def _cmd_cb(self, msg: Twist):
        self.cmd_events.append({"t": round(self.rel_t(), 4), "vx": round(msg.linear.x, 4), "wz": round(msg.angular.z, 4)})

    def _cmd_nav_cb(self, msg: Twist):
        self.cmd_nav_events.append({"t": round(self.rel_t(), 4), "vx": round(msg.linear.x, 4), "wz": round(msg.angular.z, 4)})

    def _tf_cb(self, msg: TFMessage):
        for tr in msg.transforms:
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def _wp_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.sblp_waypoints.append({"t": round(self.rel_t(), 4), "frame": msg.header.frame_id, "x": round(p.x, 4), "y": round(p.y, 4)})

    def _sblp_st_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            d = {"raw": msg.data}
        d["t"] = round(self.rel_t(), 4)
        self.sblp_statuses.append(d)

    def _sblp_ev_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            d = {"raw": msg.data}
        d["recv_sim_rel_s"] = round(self.rel_t(), 4)
        self.sblp_events.append(d)

    def _sblp_ss_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            d = {"raw": msg.data}
        d["recv_sim_rel_s"] = round(self.rel_t(), 4)
        self.sblp_states.append(d)

    def map_pose(self) -> tuple[float, float, float] | None:
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
            t = tf.transform.translation
            return float(t.x), float(t.y), yaw_from_q(tf.transform.rotation)
        except Exception:
            return None

    def poll_cmd_authority(self, phase: str = "nav") -> dict[str, Any]:
        info = self.get_publishers_info_by_topic("/cmd_vel")
        endpoints = [
            {
                "node": f"{i.node_namespace.rstrip('/')}/{i.node_name}",
                "gid": bytes(i.endpoint_gid).hex(),
            }
            for i in info
        ]
        res = check_command_authority(endpoints, {"/velocity_smoother"})
        rec = {"t": round(self.rel_t(), 4), "phase": phase, **res}
        self.authority_timeline.append(rec)
        if not res["single_authorized"]:
            self.authority_violations.append(rec)
        return res

    def _first_zero_cmd_at_or_after(self, t_start: float) -> float | None:
        for e in self.cmd_events:
            if e["t"] >= t_start and abs(e["vx"]) <= 1e-4 and abs(e["wz"]) <= 1e-4:
                return float(e["t"])
        return None

    def _last_zero_cmd_before(self, t_stop: float) -> float | None:
        cand = [float(e["t"]) for e in self.cmd_events if e["t"] < t_stop and abs(e["vx"]) <= 1e-4 and abs(e["wz"]) <= 1e-4]
        return cand[-1] if cand else None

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

    def _sample_traj(self, wp_id: str | None = None, goal_idx: int | None = None, phase: str = "nav"):
        mp = self.map_pose()
        tf_age_s = None
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
            tf_st = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            tf_age_s = round(self.sim_now() - tf_st, 4)
        except Exception:
            pass
        if mp and self.gt_pose:
            self.traj.append({
                "sim_rel_s": round(self.rel_t(), 4),
                "phase": phase,
                "wp_id": wp_id, "goal_idx": goal_idx,
                "gt_x": round(self.gt_pose[0], 4), "gt_y": round(self.gt_pose[1], 4), "gt_z": round(self.gt_pose[2], 4),
                "gt_yaw": round(self.gt_pose[3], 4),
                "map_x": round(mp[0], 4), "map_y": round(mp[1], 4), "map_yaw": round(mp[2], 4),
                "odom_x": round(self.odom_pose[0], 4) if self.odom_pose else None,
                "odom_y": round(self.odom_pose[1], 4) if self.odom_pose else None,
                "tf_age_s": tf_age_s,
            })

    def _verify_stop_phase(
        self,
        phase: str,
        stop_request_t: float,
        cancel_ack_t: float | None = None,
        wait_s: float = 4.0,
        emergency_fallback_pub: bool = False,
        emergency_pub_period_s: float = 0.05,
        min_sustained_s: float = 1.0,
    ) -> dict[str, Any]:
        if emergency_fallback_pub and self._stop_pub is None:
            self._stop_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        z = Twist()
        t0_w = time.monotonic()
        last_auth = -1.0
        last_rec = -1.0
        last_emg_pub = -1e9
        while (self.rel_t() - stop_request_t) < wait_s and (time.monotonic() - t0_w) < 15.0:
            now_rel = self.rel_t()
            # Task 31 P2: bounded simulation-time emergency command cadence (default 20 Hz, NO spin-loop flood!)
            if emergency_fallback_pub and self._stop_pub is not None and (now_rel - last_emg_pub) >= emergency_pub_period_s:
                self._stop_pub.publish(z)
                last_emg_pub = now_rel
                self.emergency_pub_events.append({
                    "t": round(now_rel, 4),
                    "phase": phase,
                    "source": self.get_name(),
                    "vx": 0.0,
                    "wz": 0.0,
                })
            rclpy.spin_once(self, timeout_sec=0.04)
            if self.rel_t() - last_rec >= 0.25:
                self._sample_traj(phase=phase)
                last_rec = self.rel_t()
            if self.rel_t() - last_auth >= 0.8:
                self.poll_cmd_authority(phase)
                last_auth = self.rel_t()
        self._sample_traj(phase=f"{phase}_end")
        self.poll_cmd_authority(f"{phase}_end")
        first_z = self._first_zero_cmd_at_or_after(stop_request_t)
        last_z_before = self._last_zero_cmd_before(stop_request_t)
        res = verify_sustained_stop(
            self.wheel_hist,
            self.chassis_hist,
            stop_request_t=stop_request_t,
            min_sustained_s=min_sustained_s,
            eval_t=self.rel_t(),
            wheel_complete_hist=self.wheel_complete_hist,
            cancel_ack_t=cancel_ack_t,
            first_zero_cmd_t=first_z,
            last_zero_cmd_before_stop_t=last_z_before,
            chassis_stamp_source="observer_clock_unstamped",
        )
        res["min_sustained_required_s"] = min_sustained_s
        if emergency_fallback_pub:
            res["emergency_pub_period_s"] = emergency_pub_period_s
            res["emergency_pub_count"] = len(self.emergency_pub_events)
        return res

    def _write_outputs(self, out_dir: Path, summary: dict[str, Any]):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "traj.jsonl").write_text("\n".join(json.dumps(r) for r in self.traj) + "\n")
        (out_dir / "cmd_vel.jsonl").write_text("\n".join(json.dumps(r) for r in self.cmd_events) + "\n")
        (out_dir / "cmd_vel_nav.jsonl").write_text("\n".join(json.dumps(r) for r in self.cmd_nav_events) + "\n")
        (out_dir / "authority_timeline.jsonl").write_text("\n".join(json.dumps(r) for r in self.authority_timeline) + "\n")
        (out_dir / "sblp_events.jsonl").write_text("\n".join(json.dumps(r) for r in self.sblp_events) + "\n")
        (out_dir / "sblp_states.jsonl").write_text("\n".join(json.dumps(r) for r in self.sblp_states) + "\n")
        (out_dir / "emergency_pub_events.jsonl").write_text("\n".join(json.dumps(r) for r in self.emergency_pub_events) + "\n")

    def run_goals(self, goals: list[tuple[float, float]], goal_timeout_s: float, cancel_after_s: float | None, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        ready = self._wait_ready(require_nav=True)
        self._t0_sim = self.sim_now()
        init_auth = self.poll_cmd_authority("startup")
        if not ready:
            summary = {"session_id": self.session_id, "ready": False, "mode": "goals", "init_auth": init_auth, "goals": []}
            self._write_outputs(out_dir, summary)
            print(json.dumps(summary, indent=2))
            return

        results = []
        last_auth_t = 0.0
        last_rec_t = -1.0
        cancel_ack_t = None
        for gi, (gx, gy) in enumerate(goals):
            wp_id = f"{self.session_id}_g{gi+1:02d}"
            self.poll_cmd_authority(f"goal_{gi+1}_pre")
            start_gt = self.gt_pose
            start_map = self.map_pose()
            t_disp = self.rel_t()
            prev_gt = start_gt
            path_dist_m = 0.0

            msg = NavigateToPose.Goal()
            msg.pose.header.frame_id = "map"
            msg.pose.header.stamp = self.get_clock().now().to_msg()
            msg.pose.pose.position.x = gx
            msg.pose.pose.position.y = gy
            msg.pose.pose.orientation.w = 1.0
            sf = self.action_client.send_goal_async(msg)
            tw0 = time.monotonic()
            while not sf.done() and (time.monotonic() - tw0) < 10.0:
                rclpy.spin_once(self, timeout_sec=0.04)
            gh = sf.result() if sf.done() else None
            t_acc = self.rel_t()
            uuid_hex = _uuid_hex(gh) if gh is not None else None
            if gh is None or not gh.accepted:
                results.append({"wp_id": wp_id, "action_uuid": uuid_hex, "goal_idx": gi, "goal": [gx, gy], "status": "REJECTED", "t_dispatch_s": round(t_disp, 3)})
                continue
            rf = gh.get_result_async()
            status_str = "UNKNOWN"
            first_move_goal_s = None
            first_move_session_s = None
            cancelled = False
            cancel_future = None
            cancel_req_t = None
            cancel_resp_t = None
            cancel_resp_code = None
            cancel_resp_n_canceling = None
            cancel_resp_uuids: list[str] = []
            cancel_uuid_matched: bool | None = None
            cancel_reason = None
            while not rf.done():
                rclpy.spin_once(self, timeout_sec=0.04)
                rel = self.rel_t()
                if cancel_future is not None and cancel_resp_t is None and cancel_future.done():
                    cancel_resp_t = round(rel, 4)
                    try:
                        cresp = cancel_future.result()
                        cancel_resp_code = int(getattr(cresp, "return_code", -1))
                        gc_list = list(getattr(cresp, "goals_canceling", []))
                        cancel_resp_n_canceling = len(gc_list)
                        cancel_resp_uuids = [bytes(gi_msg.goal_id.uuid).hex() for gi_msg in gc_list if hasattr(gi_msg, "goal_id")]
                        cancel_uuid_matched = bool(uuid_hex and uuid_hex.lower() in [u.lower() for u in cancel_resp_uuids])
                        if cancel_resp_code == 0 and cancel_uuid_matched:
                            cancel_ack_t = cancel_resp_t
                    except Exception:
                        cancel_resp_code = -1
                if self.gt_pose and prev_gt:
                    path_dist_m += math.hypot(self.gt_pose[0] - prev_gt[0], self.gt_pose[1] - prev_gt[1])
                    prev_gt = self.gt_pose
                if first_move_goal_s is None and self.gt_pose and start_gt and math.hypot(self.gt_pose[0] - start_gt[0], self.gt_pose[1] - start_gt[1]) > 0.05:
                    first_move_session_s = round(rel, 3)
                    first_move_goal_s = round(rel - t_acc, 3)
                if rel - last_auth_t >= 2.0:
                    self.poll_cmd_authority(f"goal_{gi+1}_nav")
                    last_auth_t = rel
                if rel - last_rec_t >= 0.25:
                    self._sample_traj(wp_id=wp_id, goal_idx=gi)
                    last_rec_t = rel
                if cancel_after_s is not None and not cancelled and (rel - t_acc) >= cancel_after_s:
                    cancel_future = gh.cancel_goal_async()
                    cancelled = True
                    cancel_req_t = round(rel, 4)
                    cancel_reason = "planned_mid_goal_cancel"
                if (rel - t_acc) >= goal_timeout_s and not cancelled:
                    cancel_future = gh.cancel_goal_async()
                    cancelled = True
                    cancel_req_t = round(rel, 4)
                    cancel_reason = "goal_timeout"
                    status_str = "TIMEOUT_CANCELED"
            # Check cancel response future once more without conflating it with terminal action result!
            if cancel_future is not None and cancel_resp_t is None and cancel_future.done():
                cancel_resp_t = round(self.rel_t(), 4)
                try:
                    cresp = cancel_future.result()
                    cancel_resp_code = int(getattr(cresp, "return_code", -1))
                    gc_list = list(getattr(cresp, "goals_canceling", []))
                    cancel_resp_n_canceling = len(gc_list)
                    cancel_resp_uuids = [bytes(gi_msg.goal_id.uuid).hex() for gi_msg in gc_list if hasattr(gi_msg, "goal_id")]
                    cancel_uuid_matched = bool(uuid_hex and uuid_hex.lower() in [u.lower() for u in cancel_resp_uuids])
                    if cancel_resp_code == 0 and cancel_uuid_matched:
                        cancel_ack_t = cancel_resp_t
                except Exception:
                    cancel_resp_code = -1
            if rf.done():
                st = rf.result().status
                if status_str == "UNKNOWN":
                    status_str = {
                        GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
                        GoalStatus.STATUS_ABORTED: "ABORTED",
                        GoalStatus.STATUS_CANCELED: "CANCELED",
                    }.get(st, f"CODE_{st}")
            t_res = self.rel_t()
            end_gt = self.gt_pose
            end_map = self.map_pose()
            phys_err = math.hypot(end_gt[0] - gx, end_gt[1] - gy) if end_gt else None
            est_err = math.hypot(end_map[0] - gx, end_map[1] - gy) if end_map else None
            loc_disc = math.hypot(end_gt[0] - end_map[0], end_gt[1] - end_map[1]) if (end_gt and end_map) else None
            results.append({
                "wp_id": wp_id, "action_uuid": uuid_hex, "goal_idx": gi, "goal": [gx, gy],
                "status": status_str, "cancel_reason": cancel_reason,
                "start_gt": [round(start_gt[0], 4), round(start_gt[1], 4)] if start_gt else None,
                "start_map": [round(start_map[0], 4), round(start_map[1], 4)] if start_map else None,
                "end_gt": [round(end_gt[0], 4), round(end_gt[1], 4)] if end_gt else None,
                "end_map": [round(end_map[0], 4), round(end_map[1], 4)] if end_map else None,
                "t_dispatch_s": round(t_disp, 4), "t_accept_s": round(t_acc, 4),
                "cancel_req_t_s": cancel_req_t,
                "cancel_resp_t_s": cancel_resp_t,
                "cancel_resp_return_code": cancel_resp_code,
                "cancel_resp_goals_canceling_count": cancel_resp_n_canceling,
                "cancel_resp_canceling_uuids": cancel_resp_uuids,
                "cancel_uuid_matched": cancel_uuid_matched,
                "cancel_ack_t_s": round(cancel_ack_t, 4) if (cancelled and cancel_ack_t is not None) else None,
                "first_move_goal_s": first_move_goal_s,
                "first_move_session_s": first_move_session_s,
                "t_result_s": round(t_res, 4),
                "action_dur_s": round(t_res - t_acc, 4),
                "path_dist_m": round(path_dist_m, 4),
                "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
                "est_err_m": round(est_err, 4) if est_err is not None else None,
                "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
            })

        stop_req_t = self.rel_t()
        normal_stop = self._verify_stop_phase("normal_stop", stop_req_t, cancel_ack_t=cancel_ack_t, wait_s=4.0, emergency_fallback_pub=False)
        fallback_stop = None
        if not normal_stop["verified_stopped"]:
            fallback_stop = self._verify_stop_phase("fallback_emergency_stop", self.rel_t(), cancel_ack_t=cancel_ack_t, wait_s=4.0, emergency_fallback_pub=True)
        # Attach genuinely settled pose ONLY if a verified stop actually occurred!
        if results:
            fg = results[-1]
            any_verified = bool(normal_stop["verified_stopped"]) or bool(fallback_stop and fallback_stop["verified_stopped"])
            if any_verified and self.gt_pose and self.map_pose():
                fg["settled_gt"] = [round(self.gt_pose[0], 4), round(self.gt_pose[1], 4)]
                fg["settled_map"] = [round(self.map_pose()[0], 4), round(self.map_pose()[1], 4)]
                fg["settled_phys_err_m"] = round(math.hypot(self.gt_pose[0] - fg["goal"][0], self.gt_pose[1] - fg["goal"][1]), 4)
                fg["settlement_status"] = "settled_normal_stop" if normal_stop["verified_stopped"] else "settled_fallback_stop"
            else:
                fg["settled_gt"] = None
                fg["settled_map"] = None
                fg["settled_phys_err_m"] = None
                fg["settlement_status"] = "settlement_unobserved"

        summary = {
            "session_id": self.session_id, "ready": True, "mode": "goals",
            "sim_s": round(self.rel_t(), 3),
            "init_auth": init_auth,
            "authority_violation_count": len(self.authority_violations),
            "authority_poll_count": len(self.authority_timeline),
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1},
            "cmd_vel_msgs": len(self.cmd_events),
            "cmd_vel_nav_msgs": len(self.cmd_nav_events),
            "goals": results,
            "wheel_stamp_sources": sorted(self.wheel_stamp_sources),
            "normal_stop": normal_stop,
            "fallback_stop": fallback_stop,
            "emergency_fallback_invoked": fallback_stop is not None,
            "stop": normal_stop,  # NEVER overwrite failed normal stop with fallback!
        }
        self._write_outputs(out_dir, summary)
        print(json.dumps(summary, indent=2))

    def observe_sblp(
        self,
        duration_s: float,
        max_waypoints: int,
        out_dir: Path,
        enable_watchdog: bool = False,
        wd_immob_window_s: float = 8.0,
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        ready = self._wait_ready(require_nav=True)
        self._t0_sim = self.sim_now()
        init_auth = self.poll_cmd_authority("startup")
        last_auth_t = 0.0
        last_rec_t = -1.0
        t0_w = time.monotonic()
        end_reason = "budget_reached"
        wd_intervention: dict[str, Any] | None = None
        wd = None
        last_wd_wall_s = 0.0
        wd_start_wall_s = time.monotonic()
        if enable_watchdog:
            from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3
            wd = SimulationWatchdogV3(WatchdogConfigV3(
                max_wall_duration_s=duration_s * 3.0 + 60.0,
                max_sim_duration_s=duration_s + 10.0,
                planned_sim_duration_s=duration_s,
                immobilization_window_s=wd_immob_window_s,
                telemetry_timeout_s=3.0,
                sim_pause_timeout_s=3.0,
                startup_grace_s=3.0,
            ))
        while ready:
            rclpy.spin_once(self, timeout_sec=0.04)
            now_w = time.monotonic()
            rel = self.rel_t()
            if rel - last_auth_t >= 2.0:
                self.poll_cmd_authority("sblp_nav")
                last_auth_t = rel
            if rel - last_rec_t >= 0.25:
                active_wp = self.sblp_events[-1].get("wp_id") if self.sblp_events else None
                self._sample_traj(wp_id=active_wp)
                last_rec_t = rel
            # Task 33 P1 fix: evaluate WatchdogV3 on MONOTONIC WALL TIME (stays active
            # even if sim clock pauses or reverses!) and pass TRUE gt_recv_seq (NEVER
            # a polling-loop counter that masks stale cached telemetry!).
            if wd is not None and (now_w - last_wd_wall_s) >= 0.20:
                last_wd_wall_s = now_w
                last_c = self.cmd_events[-1] if self.cmd_events else {"vx": 0.0, "wz": 0.0}
                gt_ok = self.gt_pose is not None
                st = wd.update(TelemetrySampleV3(
                    wall_s=now_w,
                    sim_s=rel,
                    gt_x=self.gt_pose[0] if gt_ok else None,
                    gt_y=self.gt_pose[1] if gt_ok else None,
                    gt_yaw=self.gt_pose[3] if gt_ok else None,
                    cmd_v=float(last_c["vx"]),
                    cmd_w=float(last_c["wz"]),
                    telemetry_seq=self.gt_recv_seq,
                ))
                if st.terminated and st.reason.value not in ("completed",):
                    end_reason = f"watchdog_{st.reason.value}"
                    wd_intervention = {
                        "reason": st.reason.value,
                        "detail": st.detail,
                        "fault_onset_sim_s": st.physical_stall_onset_sim_s,
                        "detection_sim_s": round(rel, 4),
                        "detection_wall_elapsed_s": round(now_w - wd_start_wall_s, 4),
                        "gt_recv_seq_at_detection": self.gt_recv_seq,
                        "gt_age_wall_s": round(now_w - self.gt_recv_wall_s, 4) if self.gt_recv_wall_s is not None else None,
                        "window_start_sim_s": st.window_start_sim_s,
                        "window_latency_s": st.window_latency_s,
                        "pose_at_detection": list(self.gt_pose) if self.gt_pose else None,
                    }
                    break
            n_fin = sum(1 for e in self.sblp_events if e.get("event") in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"))
            if rel >= duration_s:
                end_reason = "budget_reached"
                break
            if max_waypoints > 0 and n_fin >= max_waypoints:
                end_reason = "max_completed_waypoints"
                break
            if (time.monotonic() - t0_w) > duration_s * 3.0 + 60.0:
                end_reason = "wall_timeout"
                break

        # Explicit P1 session termination via /sblp/terminate_session!
        term_req_t = self.rel_t()
        n_dispatched_at_term = sum(1 for e in self.sblp_events if e.get("event") == "DISPATCHED")
        term_srv_ok = False
        term_srv_msg = ""
        self.poll_cmd_authority("pre_terminate")
        if self.term_cli.wait_for_service(timeout_sec=2.0):
            fut = self.term_cli.call_async(Trigger.Request())
            tw = time.monotonic()
            while not fut.done() and (time.monotonic() - tw) < 3.0:
                rclpy.spin_once(self, timeout_sec=0.04)
            if fut.done() and fut.result() is not None:
                term_srv_ok = bool(fut.result().success)
                term_srv_msg = fut.result().message
        # Wait up to 4 s for TERMINATED state & cancel ack
        cancel_ack_t = None
        tw = time.monotonic()
        while (time.monotonic() - tw) < 6.0 and (self.rel_t() - term_req_t) < 4.0:
            rclpy.spin_once(self, timeout_sec=0.04)
            if cancel_ack_t is None and any(
                e.get("event") == "CANCELED" and e.get("cancel_reason") is not None and e.get("recv_sim_rel_s", 0) >= term_req_t
                for e in self.sblp_events
            ):
                cancel_ack_t = self.rel_t()
            if self.sblp_states and self.sblp_states[-1].get("state") == "TERMINATED":
                break
        self.poll_cmd_authority("post_terminate")
        # Pure read-only normal stop verification (NO competing /cmd_vel publisher!)
        normal_stop = self._verify_stop_phase("normal_stop", term_req_t, cancel_ack_t=cancel_ack_t, wait_s=4.0, emergency_fallback_pub=False)
        fallback_stop = None
        if not normal_stop["verified_stopped"]:
            fallback_stop = self._verify_stop_phase("fallback_emergency_stop", self.rel_t(), cancel_ack_t=cancel_ack_t, wait_s=4.0, emergency_fallback_pub=True)

        # Count ANY post-termination dispatches (target MUST be 0!)
        post_term_dispatches = [
            e for e in self.sblp_events
            if e.get("event") == "DISPATCHED" and e.get("recv_sim_rel_s", 0) > term_req_t + 0.01
        ]
        summary = {
            "session_id": self.session_id, "ready": ready, "mode": "sblp_observe",
            "end_reason": end_reason,
            "watchdog_enabled": bool(enable_watchdog),
            "watchdog_intervention": wd_intervention,
            "budget_s": duration_s,
            "sim_s": round(self.rel_t(), 3),
            "terminate_req_t_s": round(term_req_t, 4),
            "terminate_srv_ok": term_srv_ok,
            "terminate_srv_msg": term_srv_msg,
            "final_session_state": self.sblp_states[-1].get("state") if self.sblp_states else "UNKNOWN",
            "dispatched_before_term": n_dispatched_at_term,
            "post_term_dispatch_count": len(post_term_dispatches),
            "init_auth": init_auth,
            "authority_violation_count": len(self.authority_violations),
            "authority_poll_count": len(self.authority_timeline),
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1},
            "cmd_vel_msgs": len(self.cmd_events),
            "cmd_vel_nav_msgs": len(self.cmd_nav_events),
            "n_waypoints": len(self.sblp_waypoints),
            "n_sblp_events": len(self.sblp_events),
            "waypoints": self.sblp_waypoints,
            "statuses": self.sblp_statuses,
            "wheel_stamp_sources": sorted(self.wheel_stamp_sources),
            "normal_stop": normal_stop,
            "fallback_stop": fallback_stop,
            "emergency_fallback_invoked": fallback_stop is not None,
            "stop": normal_stop,
        }
        self._write_outputs(out_dir, summary)
        print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["goals", "sblp_observe"], required=True)
    ap.add_argument("--session-id", default="nav_session")
    ap.add_argument("--goals", default="6,6")
    ap.add_argument("--goal-timeout-s", type=float, default=65.0)
    ap.add_argument("--cancel-after-s", type=float, default=None)
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--max-waypoints", type=int, default=0)
    ap.add_argument("--enable-watchdog", action="store_true")
    ap.add_argument("--wd-immob-window-s", type=float, default=8.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    rclpy.init()
    node = ClosedLoopSupervisor(session_id=args.session_id)
    try:
        if args.mode == "goals":
            goals = [tuple(map(float, g.split(","))) for g in args.goals.split(";") if g.strip()]
            node.run_goals(goals, args.goal_timeout_s, args.cancel_after_s, args.out_dir)
        else:
            node.observe_sblp(
                args.duration_s,
                args.max_waypoints,
                args.out_dir,
                enable_watchdog=args.enable_watchdog,
                wd_immob_window_s=args.wd_immob_window_s,
            )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
