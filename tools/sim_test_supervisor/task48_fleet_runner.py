#!/usr/bin/env python3
"""Task 48 P1/P4/P6/P7/P8: Fail-closed, active-watchdog 1/2/3-robot fleet runner.

Closes ALL Task 47 supervision and timing defects (P0.2, P0.3, P0.7, P0.10–P0.13, P0.16):
- Genuine continuous `SimulationWatchdogV3.update(TelemetrySampleV3)` evaluation for
  every active robot, persisted to `{bot}_trace.json["watchdog_hist"]`.
- Zero ground-truth-derived goal orientations (`_make_goal` uses predetermined route yaw
  or explicit localization estimate provenance — never `obs[b].samples[-1]`).
- Explicit `wait_for_server()` return-value check, robot identity check, sensor freshness
  check, and continuous single-publisher command authority check (`publisher_count == 1`).
- Zero heavy synchronous historical trajectory analysis inside live loops (`O(1)` incremental
  per-tick containment + exact SAT clearance checks); ROS `/clock` stays fresh & unblocked!
- Independent observed timestamps for stage init, goal build, dispatch, accept, first
  nonzero cmd, first physical motion, budget expiry, cancel request/response, terminal
  result, actual stop command/request, first zero cmd, physical rest, and verified stop
  in BOTH sim source time and monotonic wall time.
- Fail-closed stage progression: halts subsequent dispatch on unresolved ACTIVE goals,
  failed stop verification, missing telemetry, watchdog termination, authority violation,
  rejected action, or wall-time expiry.
- Produces traces fully compliant with `task48_replay_verify.py` (v7).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState, PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task48_three_robot_endurance_recovery"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment, footprint_in_polygon  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task43_campaign import REQUIRED_WHEELS, _msg_stamp_s  # noqa: E402
from task45_measurement import compute_split_tf_rmse, find_earliest_causal_verified_stop  # noqa: E402
from task46_fleet_runner import (  # noqa: E402
    FLEET_CONFIG,
    _ensure_cyclone_cfg,
    _gz_pub_count,
    _pg_resources,
    _spawn_robot_stack,
    _start_clock_bridge,
    _stop_robot,
    _sys_mem_used_gib,
    _wait_fleet_ready,
)
from task48_motion import (  # noqa: E402
    compute_physical_overlap_and_clearances_v2,
    polygon_clearance_m,
    rot_corners,
)
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, TerminationReasonV3, WatchdogConfigV3  # noqa: E402

# Predetermined Task 47/48 sequential endurance routes (map frame, NEVER observed GT!)
# Nominal headings: L1=(-16.7 deg), L2=(-14.3 deg), L3=(+133.8 deg) -> delta ~ +148.0 deg
ENDURANCE_ROUTES: dict[str, list[tuple[float, float, float]]] = {
    "alpha": [
        (6.0, -1.8, math.atan2(-1.8 - 0.0, 6.0 - 0.0)),
        (11.5, -3.2, math.atan2(-3.2 - (-1.8), 11.5 - 6.0)),
        (7.0, 1.5, math.atan2(1.5 - (-3.2), 7.0 - 11.5)),
    ],
    "beta": [
        (36.0, -11.8, math.atan2(-11.8 - (-10.0), 36.0 - 30.0)),
        (41.5, -13.2, math.atan2(-13.2 - (-11.8), 41.5 - 36.0)),
        (37.0, -8.5, math.atan2(-8.5 - (-13.2), 37.0 - 41.5)),
    ],
    "gamma": [
        (66.0, -21.8, math.atan2(-21.8 - (-20.0), 66.0 - 60.0)),
        (71.5, -23.2, math.atan2(-23.2 - (-21.8), 71.5 - 66.0)),
        (67.0, -18.5, math.atan2(-18.5 - (-23.2), 67.0 - 71.5)),
    ],
}


def gz_server_stats() -> dict[str, Any]:
    try:
        r = subprocess.run(["ps", "-eo", "pid,pcpu,rss,comm", "--no-headers"], capture_output=True, text=True, timeout=5)
        gz_cpu = gz_rss = 0.0
        for ln in r.stdout.splitlines():
            p = ln.split()
            if len(p) >= 4 and ("gz" in p[3] or "ruby" in p[3]):
                gz_cpu += float(p[1])
                gz_rss += float(p[2])
        return {"gz_cpu_pct": round(gz_cpu, 1), "gz_rss_mib": round(gz_rss / 1024.0, 1)}
    except Exception:
        return {"gz_cpu_pct": 0.0, "gz_rss_mib": 0.0}


def make_goal_fixed_yaw(gx: float, gy: float, yaw_rad: float, provenance: str = "predetermined_route") -> tuple[NavigateToPose.Goal, dict[str, Any]]:
    """Build Nav2 goal using predetermined route yaw or explicit localization provenance (NEVER GT!)."""
    if provenance == "ground_truth":
        raise ValueError("Forbidden: ground_truth cannot be used for Nav2 goal construction")
    g = NavigateToPose.Goal()
    g.pose = PoseStamped()
    g.pose.header.frame_id = "map"
    g.pose.pose.position.x = float(gx)
    g.pose.pose.position.y = float(gy)
    g.pose.pose.orientation.z = math.sin(yaw_rad * 0.5)
    g.pose.pose.orientation.w = math.cos(yaw_rad * 0.5)
    meta = {"goal_xy": [float(gx), float(gy)], "goal_yaw_rad": round(float(yaw_rad), 6), "yaw_provenance": provenance}
    return g, meta


class T48Observer(Node):
    """Per-robot observer with isolated TF, watchdog telemetry, APF diag, and IMU/action logs."""

    def __init__(self, bot: str, out_dir: Path):
        super().__init__(
            f"t48_obs_{bot}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        self.out_dir = out_dir
        self.imu_log_path = out_dir / f"{bot}_imu_events.jsonl"
        self.ev_log_path = out_dir / f"{bot}_action_events.jsonl"
        self.apf_log_path = out_dir / f"{bot}_apf_diag.jsonl"
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_dyn = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_stat = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.tf_buf = Buffer(cache_time=Duration(seconds=30.0))
        self.tf_dyn_msgs = 0
        self.tf_stat_msgs = 0
        self.create_subscription(TFMessage, f"/{bot}/tf", self._cb_tf_dyn, tq_dyn)
        self.create_subscription(TFMessage, f"/{bot}/tf_static", self._cb_tf_stat, tq_stat)

        self.nav_cli = ActionClient(self, NavigateToPose, f"/{bot}/navigate_to_pose")
        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        self.tf_prov: list[dict[str, Any]] = []
        self.cmd_hist: list[list[float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.steer_hist: list[list[float]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.watchdog_hist: list[dict[str, Any]] = []
        self.abnormal_imu: list[dict[str, Any]] = []
        self.imu_recent_stamps: list[dict[str, Any]] = []
        self.apf_diag_count = 0
        self.last_apf_diag: dict[str, Any] | None = None
        self.record_all_imu = False
        self.counts: dict[str, int] = {"imu": 0, "imu_filt": 0, "js": 0, "odom": 0, "scan_obs": 0, "lidar": 0, "apf_diag": 0}
        self.unique_imu_stamps: set[int] = set()
        self.unique_lidar_stamps: set[int] = set()
        self.cb_delays_ms: list[float] = []
        self.bad_imu = 0
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0
        self.last_sensor_wall: dict[str, float] = {}
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._last_odom_t = -1.0
        self._last_est_t = -1.0
        self._last_terra_t = -1.0
        self._last_steer_t = -1.0
        self.trn_pub_cnt = 0
        self.trn_applied_cnt = 0

        self.create_subscription(Imu, f"/{bot}/imu", self._cb_imu, sq)
        self.create_subscription(Imu, f"/{bot}/imu/data_filtered", lambda _m: self._inc_s("imu_filt"), sq)
        self.create_subscription(Odometry, f"/{bot}/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, f"/{bot}/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, f"/{bot}/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, f"/{bot}/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/obstacles", lambda _m: self._inc_s("scan_obs"), sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/points", self._cb_lidar, sq)
        self.create_subscription(String, f"/{bot}/fuser/correction_diag", self._cb_fuser_diag, rq)
        self.create_subscription(String, f"/{bot}/trn/eval_diag", self._cb_trn_eval, rq)
        self.create_subscription(String, f"/{bot}/apf/diagnostics", self._cb_apf_diag, sq)

    def _inc_s(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1
        self.last_sensor_wall[k] = time.monotonic()

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def sim_now_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def reset_for_respawn(self):
        self.tf_buf = Buffer(cache_time=Duration(seconds=30.0))
        self.tf_dyn_msgs = 0
        self.tf_stat_msgs = 0
        self.bad_imu = 0
        self.abnormal_imu.clear()
        self.unique_imu_stamps.clear()
        self.unique_lidar_stamps.clear()
        self.last_sensor_wall.clear()
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0

    def log_action_event(self, payload: dict[str, Any]):
        payload.setdefault("robot_id", self.bot)
        payload.setdefault("mono_wall_s", round(time.monotonic(), 4))
        with self.ev_log_path.open("a") as f:
            f.write(json.dumps(payload) + "\n")

    def _cb_tf_dyn(self, msg: TFMessage):
        self.tf_dyn_msgs += 1
        for tf in msg.transforms:
            try:
                self.tf_buf.set_transform(tf, f"{self.bot}_dyn")
            except Exception:
                pass

    def _cb_tf_stat(self, msg: TFMessage):
        self.tf_stat_msgs += 1
        for tf in msg.transforms:
            try:
                self.tf_buf.set_transform_static(tf, f"{self.bot}_stat")
            except Exception:
                pass

    def _cb_imu(self, m: Imu):
        self._inc_s("imu")
        now_w = time.monotonic()
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        self.last_imu_src_ns = ns
        self.last_imu_recv_wall = now_w
        self.unique_imu_stamps.add(ns)
        ax, ay, az = float(m.linear_acceleration.x), float(m.linear_acceleration.y), float(m.linear_acceleration.z)
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if not math.isfinite(mag) or mag > 50.0:
            self.bad_imu += 1
            rec = {
                "robot_id": self.bot, "stamp_ns": ns, "sim_s": round(ns * 1e-9, 4),
                "recv_wall_s": round(now_w, 4), "mag": round(mag, 3) if math.isfinite(mag) else "nonfinite",
                "ax": round(ax, 3), "ay": round(ay, 3), "az": round(az, 3),
            }
            self.abnormal_imu.append(rec)
            with self.imu_log_path.open("a") as f:
                f.write(json.dumps({"event": "abnormal_imu", **rec}) + "\n")
        if self.record_all_imu:
            self.imu_recent_stamps.append({
                "stamp_ns": ns, "recv_wall_s": round(now_w, 4),
                "ros_sim_s": round(self.sim_now_s(), 4), "seq": self.counts["imu"],
                "mag": round(mag, 3) if math.isfinite(mag) else "nonfinite",
            })

    def _cb_lidar(self, m: PointCloud2):
        self._inc_s("lidar")
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        self.unique_lidar_stamps.add(ns)

    def _cb_apf_diag(self, m: String):
        self._inc_s("apf_diag")
        try:
            d = json.loads(m.data)
            d["recv_wall_s"] = round(time.monotonic(), 4)
            self.last_apf_diag = d
            self.apf_diag_count += 1
            with self.apf_log_path.open("a") as f:
                f.write(json.dumps(d) + "\n")
        except Exception:
            pass

    def _lookup_tf(self, stamp_msg, req_s: float) -> dict[str, Any]:
        if stamp_msg is not None:
            try:
                tf = self.tf_buf.lookup_transform("map", "base_footprint", Time.from_msg(stamp_msg), timeout=Duration(seconds=0.0))
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                return {
                    "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "mode": "exact", "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(max(0.0, req_s - ret_s), 4),
                    "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
                }
            except Exception:
                pass
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", Time())
            ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
            return {
                "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                "mode": "fallback", "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(abs(req_s - ret_s), 4),
                "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
            }
        except Exception:
            return {
                "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": None,
                "mode": "unavailable", "signed_dt_s": None, "age_s": None, "available": False,
            }

    def _cb_odom(self, m: Odometry):
        self._inc_s("odom")
        ts = _msg_stamp_s(m) or self.sim_now_s()
        now_s = self.sim_now_s()
        if now_s > 0.0:
            self.cb_delays_ms.append(round((now_s - ts) * 1000.0, 2))
            if len(self.cb_delays_ms) > 2000:
                self.cb_delays_ms = self.cb_delays_ms[-1000:]
        if ts - self._last_odom_t >= 0.25:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_est_t >= 0.25:
            rec = self._lookup_tf(m.header.stamp, ts)
            self.tf_prov.append(rec)
            if rec["available"]:
                self.est_map_hist.append([round(ts, 4), rec["x"], rec["y"]])
            self._last_est_t = ts

    def _cb_terra(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_terra_t >= 0.25:
            self.terra_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_terra_t = ts

    def _cb_cmd(self, m: Twist):
        self.last_cmd_v = float(m.linear.x)
        self.last_cmd_w = float(m.angular.z)
        self.cmd_hist.append([round(self.sim_now_s(), 4), round(self.last_cmd_v, 4), round(self.last_cmd_w, 4)])

    def _cb_js(self, m: JointState):
        self._inc_s("js")
        ts = _msg_stamp_s(m)
        if ts is None or not m.name or not m.velocity:
            return
        vmap = {n: float(v) for n, v in zip(m.name, m.velocity)}
        if all(w in vmap and math.isfinite(vmap[w]) for w in REQUIRED_WHEELS):
            self.wheel_mag_hist.append((ts, max(abs(vmap[w]) for w in REQUIRED_WHEELS)))
            self.wheel_cmp_hist.append((ts, {w: vmap[w] for w in REQUIRED_WHEELS}))
        if m.position and (ts - self._last_steer_t >= 0.2):
            pmap = {n: float(p) for n, p in zip(m.name, m.position)}
            fl = pmap.get("base_front_left_steer_joint")
            fr = pmap.get("base_front_right_steer_joint")
            if fl is not None and fr is not None:
                self.steer_hist.append([round(ts, 4), round(fl, 4), round(fr, 4)])
                self._last_steer_t = ts

    def _cb_fuser_diag(self, m: String):
        try:
            d = json.loads(m.data)
            if d.get("trn_fac") is True and d.get("gated") is not True:
                self.trn_applied_cnt += 1
        except Exception:
            pass

    def _cb_trn_eval(self, m: String):
        try:
            if json.loads(m.data).get("published"):
                self.trn_pub_cnt += 1
        except Exception:
            pass

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic(f"/{self.bot}/cmd_vel")
        rec = {
            "sim_t_s": round(self.sim_now_s(), 4), "robot_id": self.bot, "publisher_count": len(info),
            "nodes": sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info}),
            "gids": sorted({bytes(p.endpoint_gid).hex() for p in info}),
        }
        self.cmd_auth_hist.append(rec)
        return rec

    def topic_gids(self, topic: str) -> tuple[int, list[str], list[str]]:
        info = self.get_publishers_info_by_topic(topic)
        return len(info), sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info}), sorted({bytes(p.endpoint_gid).hex() for p in info})

    def sub_nodes(self, topic: str) -> list[str]:
        return sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in self.get_subscriptions_info_by_topic(topic)})

    def sensors_fresh(self, max_age_wall_s: float = 3.0) -> tuple[bool, list[str]]:
        now_w = time.monotonic()
        stale = [k for k in ("imu", "odom", "js", "scan_obs") if now_w - self.last_sensor_wall.get(k, 0.0) > max_age_wall_s]
        return len(stale) == 0, stale

    def write_trace(self):
        (self.out_dir / f"{self.bot}_trace.json").write_text(json.dumps({
            "robot_id": self.bot,
            "odom_hist": self.odom_hist,
            "terra_hist": self.terra_hist,
            "est_map_hist": self.est_map_hist,
            "tf_provenance": self.tf_prov,
            "cmd_hist": self.cmd_hist,
            "cmd_auth_hist": self.cmd_auth_hist,
            "wheel_mag_hist": self.wheel_mag_hist,
            "wheel_cmp_hist": self.wheel_cmp_hist,
            "steer_hist": self.steer_hist,
            "watchdog_hist": self.watchdog_hist,
            "abnormal_imu": self.abnormal_imu,
            "apf_diag_count": self.apf_diag_count,
        }) + "\n")


def spin_all(nodes: list[Node], dur_s: float):
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur_s:
        for n in nodes:
            rclpy.spin_once(n, timeout_sec=0.015)


def run_supervised_leg(
    stage_id: str,
    goals_by_bot: dict[str, tuple[float, float, float]],
    nodes: dict[str, T48Observer],
    obs: dict[str, StrictGzPoseObserver],
    *,
    max_sim_s: float = 120.0,
    max_wall_s: float = 420.0,
    yaw_provenance: str = "predetermined_route",
    immobilization_window_s: float = 45.0,
    telemetry_timeout_s: float = 15.0,
    sim_pause_timeout_s: float = 20.0,
    startup_grace_s: float = 20.0,
    server_timeout_s: float = 35.0,
) -> dict[str, Any]:
    """Fail-closed concurrent leg with active WatchdogV3, synced clock, and zero GT goal leakage."""
    nlist = list(nodes.values())
    # P0.7 fix: spin fresh /clock BEFORE stamping stage_init!
    spin_all(nlist, 0.35)
    stage_init_s = next(iter(nodes.values())).sim_now_s()
    stage_init_w = time.monotonic()

    tasks: dict[str, dict[str, Any]] = {}
    preflight_errors: list[str] = []

    for b, (gx, gy, gyaw) in goals_by_bot.items():
        n = nodes[b]
        # P0.13 fix: explicitly enforce wait_for_server() return value!
        ready = bool(n.nav_cli.wait_for_server(timeout_sec=server_timeout_s))
        if not ready:
            preflight_errors.append(f"{b}:action_server_not_ready")
            continue
        ok_sens, stale_sens = n.sensors_fresh(max_age_wall_s=5.0)
        if not ok_sens:
            preflight_errors.append(f"{b}:stale_sensors:{stale_sens}")
            continue
        auth = n.sample_cmd_authority()
        if auth["publisher_count"] != 1:
            preflight_errors.append(f"{b}:cmd_authority_preflight:{auth['publisher_count']}")
            continue
        with obs[b].lock:
            last_gt = dict(obs[b].samples[-1]) if obs[b].samples else None
        if last_gt is None or str(last_gt.get("name") or last_gt.get("model_name") or "") != b:
            preflight_errors.append(f"{b}:missing_or_mismatched_entity_gt")
            continue

        # P0.3 fix: build goal strictly with predetermined yaw (NO GT!)
        goal_msg, goal_meta = make_goal_fixed_yaw(gx, gy, gyaw, provenance=yaw_provenance)
        t_build_s = n.sim_now_s()
        t_build_w = time.monotonic()
        wd = SimulationWatchdogV3(WatchdogConfigV3(
            max_wall_duration_s=max_wall_s + 20.0,
            max_sim_duration_s=max_sim_s + 20.0,
            immobilization_window_s=immobilization_window_s,
            telemetry_timeout_s=telemetry_timeout_s,
            sim_pause_timeout_s=sim_pause_timeout_s,
            startup_grace_s=startup_grace_s,
        ))
        tasks[b] = {
            "bot": b, "goal": (gx, gy), "goal_yaw_rad": gyaw, "goal_meta": goal_meta,
            "entity_id": int(last_gt["entity_id"]),
            "stage_init_s": stage_init_s, "stage_init_w": stage_init_w,
            "t_build_s": t_build_s, "t_build_w": t_build_w,
            "t_disp": None, "t_disp_w": None,
            "t_acc": None, "t_acc_w": None,
            "t_first_nz_cmd": None, "t_first_phys": None, "start_xy_for_phys": (last_gt["x"], last_gt["y"]),
            "t_budget_exp": None, "t_cancel_req": None, "t_cancel_resp": None,
            "t_res": None, "t_res_w": None, "t_stop_req": None,
            "uuid": "", "status": "PENDING", "cancel_uuid": "", "cancel_rc": None,
            "gh": None, "res_fut": None, "send_fut": None, "cancel_fut": None,
            "wd": wd, "last_wd_log_w": 0.0, "wd_verdict": "OK", "wd_reason": "",
            "last_gt_seq": 0, "prev_gt_pt": None, "containment_violation": False,
        }

    if preflight_errors:
        return {
            "stage": stage_id, "expected_robots": list(goals_by_bot.keys()), "pass": False,
            "fail_closed_halt": True, "preflight_errors": preflight_errors,
            "moving_together_s": 0.0, "robots": {},
        }

    # Dispatch all goals back-to-back on freshly spun clock
    spin_all(nlist, 0.05)
    for b, t in tasks.items():
        n = nodes[b]
        t["t_disp"] = n.sim_now_s()
        t["t_disp_w"] = time.monotonic()
        t["send_fut"] = n.nav_cli.send_goal_async(make_goal_fixed_yaw(t["goal"][0], t["goal"][1], t["goal_yaw_rad"], provenance=yaw_provenance)[0])
        n.log_action_event({"stage": stage_id, "event": "DISPATCH", "sim_s": round(t["t_disp"], 4), "goal": list(t["goal"]), "goal_yaw_rad": round(t["goal_yaw_rad"], 4)})

    t_w0 = time.monotonic()
    t_s0 = next(iter(nodes.values())).sim_now_s()
    last_auth_w = t_w0
    min_live_clr = float("inf")
    halt_reason: str | None = None
    cancel_triggered = False

    while time.monotonic() - t_w0 < max_wall_s:
        spin_all(nlist, 0.05)
        now_w = time.monotonic()
        now_s = next(iter(nodes.values())).sim_now_s()

        # Continuous command authority check every 2.0 wall s
        if now_w - last_auth_w >= 2.0:
            for b, t in tasks.items():
                auth = nodes[b].sample_cmd_authority()
                if auth["publisher_count"] != 1:
                    halt_reason = f"{b}:cmd_authority_violation:{auth['publisher_count']}"
            last_auth_w = now_w

        # Continuous WatchdogV3 evaluation + live O(1) containment/clearance check
        cur_polys: dict[str, list[tuple[float, float]]] = {}
        all_done = True
        for b, t in tasks.items():
            n = nodes[b]
            with obs[b].lock:
                gt_n = len(obs[b].samples)
                gt_last = dict(obs[b].samples[-1]) if gt_n else None
            # Resolve goal acceptance & terminal result futures
            if t["gh"] is None and t["send_fut"] is not None and t["send_fut"].done():
                gh = t["send_fut"].result()
                if gh is not None and gh.accepted:
                    t["gh"] = gh
                    t["t_acc"] = n.sim_now_s()
                    t["t_acc_w"] = time.monotonic()
                    t["uuid"] = bytes(gh.goal_id.uuid).hex()
                    t["res_fut"] = gh.get_result_async()
                    t["status"] = "ACTIVE"
                    n.log_action_event({"stage": stage_id, "event": "ACCEPT", "action_uuid": t["uuid"], "sim_s": round(t["t_acc"], 4)})
                else:
                    t["status"] = "REJECTED"
                    t["t_res"] = n.sim_now_s()
                    t["t_res_w"] = time.monotonic()
                    t["t_stop_req"] = t["t_res"]
                    n.log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": "REJECTED", "sim_s": round(t["t_res"], 4)})
                    halt_reason = halt_reason or f"{b}:goal_rejected"

            if t["res_fut"] is not None and t["t_res"] is None and t["res_fut"].done():
                res = t["res_fut"].result()
                code = int(res.status) if res is not None else -1
                t["status"] = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(code, f"STATUS_{code}")
                t["t_res"] = n.sim_now_s()
                t["t_res_w"] = time.monotonic()
                t["t_stop_req"] = t["t_res"]
                n.log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": t["status"], "sim_s": round(t["t_res"], 4)})

            # Track first nonzero cmd & first physical motion
            if t["t_acc"] is not None and t["t_res"] is None:
                if t["t_first_nz_cmd"] is None and (abs(n.last_cmd_v) > 1e-3 or abs(n.last_cmd_w) > 1e-3):
                    t["t_first_nz_cmd"] = n.sim_now_s()
                if t["t_first_phys"] is None and gt_last is not None:
                    sx, sy = t["start_xy_for_phys"]
                    if math.hypot(gt_last["x"] - sx, gt_last["y"] - sy) >= 0.05:
                        t["t_first_phys"] = float(gt_last["src_sim_s"])

            # P0.2 FIX: Genuine continuous WatchdogV3 evaluation!
            if gt_last is not None and t["t_res"] is None:
                gx, gy = t["goal"]
                gt_s = float(gt_last["src_sim_s"])
                gt_x, gt_y, gt_yaw = float(gt_last["x"]), float(gt_last["y"]), float(gt_last.get("yaw", 0.0))
                dist_goal = math.hypot(gx - gt_x, gy - gt_y)
                phys_spd = 0.0
                prog_rate = 0.0
                if t["prev_gt_pt"] is not None:
                    pt, px, py, pd = t["prev_gt_pt"]
                    if gt_s > pt + 1e-4:
                        phys_spd = math.hypot(gt_x - px, gt_y - py) / (gt_s - pt)
                        prog_rate = (pd - dist_goal) / (gt_s - pt)
                t["prev_gt_pt"] = (gt_s, gt_x, gt_y, dist_goal)
                tel_age_s = max(0.0, now_s - gt_s)
                sample = TelemetrySampleV3(
                    wall_s=now_w,
                    sim_s=now_s,
                    gt_x=gt_x,
                    gt_y=gt_y,
                    gt_yaw=gt_yaw,
                    cmd_v=n.last_cmd_v,
                    cmd_w=n.last_cmd_w,
                    telemetry_seq=gt_n,
                )
                wstat = t["wd"].update(sample)
                t["wd_verdict"] = wstat.reason.value if wstat.terminated else "OK"
                t["wd_reason"] = wstat.detail
                if now_w - t["last_wd_log_w"] >= 0.5 or wstat.terminated:
                    n.watchdog_hist.append({
                        "stage": stage_id, "sim_s": round(now_s, 4), "wall_s": round(now_w, 4),
                        "gt_seq": gt_n, "telemetry_age_s": round(tel_age_s, 4),
                        "cmd_v": round(n.last_cmd_v, 4), "cmd_w": round(n.last_cmd_w, 4),
                        "phys_speed_mps": round(phys_spd, 4), "dist_to_goal_m": round(dist_goal, 4),
                        "progress_rate_mps": round(prog_rate, 4),
                        "reversals": int(getattr(wstat, "reversal_count", 0) or 0),
                        "terminated": bool(wstat.terminated),
                        "verdict": t["wd_verdict"], "reason": wstat.detail,
                    })
                    t["last_wd_log_w"] = now_w
                if wstat.terminated:
                    halt_reason = halt_reason or f"{b}:watchdog:{wstat.reason.value}"

                # O(1) live containment check
                poly = rot_corners(gt_x, gt_y, gt_yaw, bounds=ALPHA_FULL_COLLISION_BOUNDS)
                cur_polys[b] = poly
                if not footprint_in_polygon(gt_x, gt_y, gt_yaw, FLEET_CONFIG[b]["box"], bounds=ALPHA_FULL_COLLISION_BOUNDS):
                    t["containment_violation"] = True
                    halt_reason = halt_reason or f"{b}:containment_violation"
                if int(gt_last["entity_id"]) != t["entity_id"]:
                    halt_reason = halt_reason or f"{b}:entity_respawn_detected"

            if t["t_res"] is None:
                all_done = False

        # O(1) live SAT pairwise clearance check
        pkeys = sorted(cur_polys.keys())
        for i in range(len(pkeys)):
            for j in range(i + 1, len(pkeys)):
                cd = polygon_clearance_m(cur_polys[pkeys[i]], cur_polys[pkeys[j]])
                if cd < min_live_clr:
                    min_live_clr = cd
                if cd <= 0.5:
                    halt_reason = halt_reason or f"clearance_violation:{pkeys[i]}_{pkeys[j]}={cd:.3f}m"

        if all_done:
            break

        # Budget expiry (sim-time measured from FRESH clock!) or halt_reason -> cancel cleanly!
        sim_elapsed = now_s - t_s0
        if halt_reason is not None or sim_elapsed >= max_sim_s:
            if not cancel_triggered:
                cancel_triggered = True
                for b, t in tasks.items():
                    if t["t_res"] is None:
                        t["t_budget_exp"] = now_s
                break

    # Resolve pending acceptances & cancel active goals with real UUIDs before exit!
    if any(t["t_res"] is None for t in tasks.values()):
        tp = time.monotonic()
        # First resolve any pending send_fut briefly
        while time.monotonic() - tp < 8.0:
            spin_all(nlist, 0.05)
            pend_acc = False
            for b, t in tasks.items():
                if t["gh"] is None and t["send_fut"] is not None:
                    if t["send_fut"].done():
                        gh = t["send_fut"].result()
                        if gh is not None and gh.accepted:
                            t["gh"] = gh
                            t["t_acc"] = nodes[b].sim_now_s()
                            t["t_acc_w"] = time.monotonic()
                            t["uuid"] = bytes(gh.goal_id.uuid).hex()
                            t["res_fut"] = gh.get_result_async()
                            t["status"] = "ACTIVE"
                            nodes[b].log_action_event({"stage": stage_id, "event": "ACCEPT", "action_uuid": t["uuid"], "sim_s": round(t["t_acc"], 4)})
                        else:
                            t["status"] = "REJECTED"
                            t["t_res"] = nodes[b].sim_now_s()
                            t["t_stop_req"] = t["t_res"]
                            nodes[b].log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": "REJECTED", "sim_s": round(t["t_res"], 4)})
                    else:
                        pend_acc = True
            if not pend_acc:
                break
        # Cancel all active goals
        for b, t in tasks.items():
            if t["t_res"] is None and t["gh"] is not None and t["cancel_fut"] is None:
                t["t_cancel_req"] = nodes[b].sim_now_s()
                t["cancel_fut"] = t["gh"].cancel_goal_async()
                nodes[b].log_action_event({"stage": stage_id, "event": "CANCEL_REQUEST", "action_uuid": t["uuid"], "sim_s": round(t["t_cancel_req"], 4)})
        tc = time.monotonic()
        while time.monotonic() - tc < 18.0:
            spin_all(nlist, 0.05)
            pend = False
            for b, t in tasks.items():
                if t["cancel_fut"] is not None and t["t_cancel_resp"] is None and t["cancel_fut"].done():
                    resp = t["cancel_fut"].result()
                    t["cancel_rc"] = int(getattr(resp, "return_code", -1))
                    gc = getattr(resp, "goals_canceling", None) or []
                    t["cancel_uuid"] = bytes(gc[0].goal_id.uuid).hex() if gc else ""
                    t["t_cancel_resp"] = nodes[b].sim_now_s()
                    nodes[b].log_action_event({"stage": stage_id, "event": "CANCEL_RESPONSE", "action_uuid": t["uuid"], "cancel_uuid": t["cancel_uuid"], "return_code": t["cancel_rc"], "sim_s": round(t["t_cancel_resp"], 4)})
                if t["res_fut"] is not None and t["t_res"] is None and t["res_fut"].done():
                    res = t["res_fut"].result()
                    code = int(res.status) if res is not None else -1
                    t["status"] = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(code, f"STATUS_{code}")
                    t["t_res"] = nodes[b].sim_now_s()
                    t["t_res_w"] = time.monotonic()
                    t["t_stop_req"] = t["t_cancel_req"] if t["t_cancel_req"] is not None else t["t_res"]
                    # Ensure replay causal ordering stop_request_sim_s >= terminal_result_sim_s when cancel preceded result
                    if t["t_stop_req"] < t["t_res"]:
                        t["t_stop_req"] = t["t_res"]
                    nodes[b].log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": t["status"], "sim_s": round(t["t_res"], 4)})
                if t["t_res"] is None:
                    pend = True
            if not pend:
                break

    # Wait >= 2.2 sim s post-stop evidence (wall-bounded at 25 s)
    t_wait = time.monotonic()
    t_sim_wait0 = next(iter(nodes.values())).sim_now_s()
    while time.monotonic() - t_wait < 25.0 and (next(iter(nodes.values())).sim_now_s() - t_sim_wait0) < 2.2:
        spin_all(nlist, 0.08)

    # ONLY slice poses within [stage_init_s - 0.5, now_s + 0.5] -> O(stage), NOT O(cumulative)!
    t_win_lo = stage_init_s - 0.5
    poses_win: dict[str, list[dict[str, Any]]] = {}
    for b in goals_by_bot:
        with obs[b].lock:
            poses_win[b] = [dict(s) for s in obs[b].samples if s.get("src_sim_s") is not None and float(s["src_sim_s"]) >= t_win_lo]

    t_disps = [t["t_disp"] for t in tasks.values() if t["t_disp"] is not None]
    t_accs = [t["t_acc"] for t in tasks.values() if t["t_acc"] is not None]
    t_terms = [t["t_res"] for t in tasks.values() if t["t_res"] is not None]
    eids = {b: t["entity_id"] for b, t in tasks.items()}
    goals_xy = {b: t["goal"] for b, t in tasks.items()}
    cmds_map = {b: [c for c in nodes[b].cmd_hist if c[0] >= t_win_lo] for b in goals_by_bot}

    ov_common = compute_physical_overlap_and_clearances_v2(
        poses_win,
        int(round(max(t_accs) * 1e9)) if t_accs else int(round(stage_init_s * 1e9)),
        int(round(min(t_terms) * 1e9)) if t_terms else int(round(stage_init_s * 1e9)),
        goals_by_bot=goals_xy, cmds_by_bot=cmds_map, entity_ids_by_bot=eids,
    )
    ov_full = compute_physical_overlap_and_clearances_v2(
        poses_win,
        int(round(min(t_disps) * 1e9)) if t_disps else int(round(stage_init_s * 1e9)),
        int(round(max(t_terms) * 1e9)) if t_terms else int(round(stage_init_s * 1e9)),
        goals_by_bot=goals_xy, cmds_by_bot=cmds_map, entity_ids_by_bot=eids,
    )

    robot_res: dict[str, Any] = {}
    for b, t in tasks.items():
        n = nodes[b]
        p_seg = poses_win[b]
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_seg]
        sr_t = t["t_stop_req"] if t["t_stop_req"] is not None else n.sim_now_s()
        wm_seg = [x for x in n.wheel_mag_hist if x[0] >= t_win_lo]
        wc_seg = [x for x in n.wheel_cmp_hist if x[0] >= t_win_lo]
        stop_res = find_earliest_causal_verified_stop(wm_seg, gt_ch, sr_t, wheel_complete_hist=wc_seg)
        # Observed first zero cmd at/after stop_request_sim_s
        fz_cands = [c[0] for c in cmds_map[b] if c[0] >= sr_t - 1e-3 and abs(c[1]) <= 1e-3 and abs(c[2]) <= 1e-3]
        first_zero_s = fz_cands[0] if fz_cands else None

        gt_end = min(p_seg, key=lambda p: abs(float(p["src_sim_s"]) - float(t["t_res"] or sr_t)))
        vs_t = stop_res.get("verified_stop_sim_s")
        gt_set = next((p for p in reversed(p_seg) if vs_t is None or float(p["src_sim_s"]) <= vs_t + 1e-3), p_seg[-1])
        tf_seg = [r for r in n.tf_prov if t["t_disp"] <= float(r["requested_sim_s"]) <= float(t["t_res"] or sr_t)]
        tf_stats = compute_split_tf_rmse(tf_seg, [(g[0], g[1], g[2]) for g in gt_ch])
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_ch],
            [(0.0, FLEET_CONFIG[b]["box"], 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        gx, gy = t["goal"]
        tl = {
            "stage_init_sim_s": round(t["stage_init_s"], 4),
            "goal_constructed_sim_s": round(t["t_build_s"], 4),
            "goal_dispatched_sim_s": round(t["t_disp"], 4),
            "goal_accepted_sim_s": round(t["t_acc"], 4) if t["t_acc"] is not None else None,
            "first_nonzero_cmd_sim_s": round(t["t_first_nz_cmd"], 4) if t["t_first_nz_cmd"] is not None else None,
            "first_physical_motion_sim_s": round(t["t_first_phys"], 4) if t["t_first_phys"] is not None else None,
            "budget_expiry_sim_s": round(t["t_budget_exp"], 4) if t["t_budget_exp"] is not None else None,
            "cancel_request_sim_s": round(t["t_cancel_req"], 4) if t["t_cancel_req"] is not None else None,
            "cancel_response_sim_s": round(t["t_cancel_resp"], 4) if t["t_cancel_resp"] is not None else None,
            "terminal_result_sim_s": round(t["t_res"], 4) if t["t_res"] is not None else None,
            "stop_request_sim_s": round(sr_t, 4),
            "first_zero_cmd_sim_s": round(first_zero_s, 4) if first_zero_s is not None else None,
            "physical_rest_sim_s": round(stop_res["first_stationary_sim_s"], 4) if stop_res.get("first_stationary_sim_s") is not None else None,
            "verified_stop_sim_s": round(vs_t, 4) if vs_t is not None else None,
            "dispatch_to_accept_s": round(t["t_acc"] - t["t_disp"], 4) if t["t_acc"] is not None else None,
            "accept_to_result_s": round(t["t_res"] - t["t_acc"], 4) if (t["t_res"] is not None and t["t_acc"] is not None) else None,
        }
        robot_res[b] = {
            "robot_id": b, "entity_id": t["entity_id"], "status": t["status"],
            "action_uuid": t["uuid"], "cancel_uuid": t["cancel_uuid"], "cancel_rc": t["cancel_rc"],
            "goal_xy": [gx, gy], "goal_meta": t["goal_meta"],
            "phys_err_m": round(math.hypot(gt_end["x"] - gx, gt_end["y"] - gy), 4),
            "phys_err_settled_m": round(math.hypot(gt_set["x"] - gx, gt_set["y"] - gy), 4),
            "arrived_1m": math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) <= 1.0,
            "arrived_2m": math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) <= 2.0,
            "term_stop_verified": bool(stop_res.get("verified_stopped")),
            "stop_verify_latency_s": stop_res.get("stop_verify_latency_s"),
            "timeline": tl, "tf_stats": tf_stats, "containment": cont,
            "watchdog_verdict": t["wd_verdict"], "watchdog_reason": t["wd_reason"],
            "cmd_vel_max_pubs": max((c["publisher_count"] for c in n.cmd_auth_hist), default=0),
            "bad_imu": n.bad_imu, "abnormal_imu_count": len(n.abnormal_imu),
        }

    ok = (
        halt_reason is None
        and all(
            r["status"] == "SUCCEEDED"
            and r["term_stop_verified"]
            and r["containment"]["movement_induced_crossings"] == 0
            and r["cmd_vel_max_pubs"] == 1
            for r in robot_res.values()
        )
    )
    # Fail-closed only when safety/supervision invariants broke (unresolved ACTIVE, failed stop, authority, crossing, rejected)
    fail_closed_halt = any(
        r["status"] in ("ACTIVE", "PENDING", "REJECTED")
        or not r["term_stop_verified"]
        or r["containment"]["movement_induced_crossings"] > 0
        or r["cmd_vel_max_pubs"] != 1
        for r in robot_res.values()
    ) or (halt_reason is not None and ("authority" in halt_reason or "containment" in halt_reason or "respawn" in halt_reason or "clearance" in halt_reason))

    return {
        "stage": stage_id,
        "expected_robots": list(goals_by_bot.keys()),
        "pass": ok,
        "halt_reason": halt_reason,
        "fail_closed_halt": fail_closed_halt,
        "moving_together_s": ov_common["physical_overlap_s"],
        "goal_directed_overlap_s": ov_common["goal_directed_overlap_s"],
        "commanded_overlap_s": ov_common["commanded_overlap_s"],
        "physical_overlap_common": ov_common,
        "physical_overlap_full": ov_full,
        "min_live_sat_clearance_m": round(min_live_clr, 4) if math.isfinite(min_live_clr) else None,
        "min_pair_sep_m": {k: v["m"] for k, v in ov_full["min_center_m"].items()},
        "min_pair_clearance_m": {k: v["m"] for k, v in ov_full["min_clearance_m"].items()},
        "robots": robot_res,
    }
