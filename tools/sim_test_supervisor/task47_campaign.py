#!/usr/bin/env python3
"""Task 47 Sections 3 & 4: Controlled RTF/resource benchmark, M12 backlog proof,
progressive motion, and two 3-robot endurance sessions (3 sequential goals/robot/session).

Strictly compatible with `task47_replay_verify.py` (v6):
- Saves `{bot}_action_events.jsonl`, `{bot}_imu_events.jsonl`, `{bot}_pose.jsonl`, `{bot}_trace.json`.
- Records true per-robot causal `terminal_result_sim_s`, `stop_request_sim_s`, `verified_stop_sim_s`.
- Records true `phys_err_m` AND `phys_err_settled_m`.
- Splits TF provenance and counters cleanly at every respawn (`reset_tf_on_respawn`).
- Computes achieved RTF as `elapsed_sim_s / elapsed_monotonic_wall_s` over full 60 s wall windows.
"""

from __future__ import annotations

import argparse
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
OUT_ROOT = REPO / "docs/validation/task47_fleet_endurance_and_fault_recovery"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task43_campaign import REQUIRED_WHEELS, _msg_stamp_s  # noqa: E402
from task45_measurement import compute_causal_goal_timeline, compute_split_tf_rmse, find_earliest_causal_verified_stop  # noqa: E402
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
from task47_motion import compute_physical_overlap_and_clearances  # noqa: E402
from task39_runner_utils import cleanup_owned_group, despawn_and_confirm_strict_v2  # noqa: E402
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402

# Predeclared disjoint sequential endurance goals (known config, NEVER observed GT!)
ENDURANCE_GOALS: dict[str, list[tuple[float, float]]] = {
    "alpha": [(6.0, -1.8), (11.5, -3.2), (7.0, 1.5)],
    "beta":  [(36.0, -11.8), (41.5, -13.2), (37.0, -8.5)],
    "gamma": [(66.0, -21.8), (71.5, -23.2), (67.0, -18.5)],
}


def _gz_server_stats() -> dict[str, Any]:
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


class T47Observer(Node):
    """Per-robot observer recording full IMU abnormal/backlog timestamps and isolated TF."""

    def __init__(self, bot: str, out_dir: Path):
        super().__init__(
            f"t47_obs_{bot}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        self.out_dir = out_dir
        self.imu_log_path = out_dir / f"{bot}_imu_events.jsonl"
        self.ev_log_path = out_dir / f"{bot}_action_events.jsonl"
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
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.abnormal_imu: list[dict[str, Any]] = []
        self.imu_recent_stamps: list[dict[str, Any]] = []
        self.record_all_imu = False
        self.counts: dict[str, int] = {"imu": 0, "imu_filt": 0, "js": 0, "odom": 0, "scan_obs": 0, "lidar": 0}
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.bad_imu = 0
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._last_odom_t = -1.0
        self._last_est_t = -1.0
        self._last_terra_t = -1.0
        self.trn_pub_cnt = 0
        self.trn_applied_cnt = 0

        self.create_subscription(Imu, f"/{bot}/imu", self._cb_imu, sq)
        self.create_subscription(Imu, f"/{bot}/imu/data_filtered", lambda _m: self._inc("imu_filt"), sq)
        self.create_subscription(Odometry, f"/{bot}/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, f"/{bot}/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, f"/{bot}/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, f"/{bot}/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/obstacles", lambda _m: self._inc("scan_obs"), sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/points", lambda _m: self._inc("lidar"), sq)
        self.create_subscription(String, f"/{bot}/fuser/correction_diag", self._cb_fuser_diag, rq)
        self.create_subscription(String, f"/{bot}/trn/eval_diag", self._cb_trn_eval, rq)

    def _inc(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def reset_for_respawn(self):
        self.tf_buf = Buffer(cache_time=Duration(seconds=30.0))
        self.tf_dyn_msgs = 0
        self.tf_stat_msgs = 0
        self.bad_imu = 0
        self.abnormal_imu.clear()
        self._last_imu_ns = None

    def log_action_event(self, payload: dict[str, Any]):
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
        self._inc("imu")
        now_w = time.monotonic()
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        self.last_imu_src_ns = ns
        self.last_imu_recv_wall = now_w
        if self._last_imu_ns is not None and ns == self._last_imu_ns:
            self.imu_dup_cnt += 1
        self._last_imu_ns = ns
        ax, ay, az = float(m.linear_acceleration.x), float(m.linear_acceleration.y), float(m.linear_acceleration.z)
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if not math.isfinite(mag) or mag > 50.0:
            self.bad_imu += 1
            rec = {"robot_id": self.bot, "stamp_ns": ns, "recv_wall_s": round(now_w, 4), "mag": round(mag, 3) if math.isfinite(mag) else "nonfinite", "ax": round(ax, 3), "ay": round(ay, 3), "az": round(az, 3)}
            self.abnormal_imu.append(rec)
            with self.imu_log_path.open("a") as f:
                f.write(json.dumps({"event": "abnormal_imu", **rec}) + "\n")
        if self.record_all_imu:
            self.imu_recent_stamps.append({"stamp_ns": ns, "recv_wall_s": round(now_w, 4), "seq": self.counts["imu"]})

    def _lookup_tf(self, stamp_msg, req_s: float) -> dict[str, Any]:
        if stamp_msg is not None:
            try:
                tf = self.tf_buf.lookup_transform("map", "base_footprint", Time.from_msg(stamp_msg), timeout=Duration(seconds=0.0))
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                return {"robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                        "mode": "exact", "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(max(0.0, req_s - ret_s), 4),
                        "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4)}
            except Exception:
                pass
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", Time())
            ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
            return {"robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "mode": "fallback", "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(abs(req_s - ret_s), 4),
                    "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4)}
        except Exception:
            return {"robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": None, "mode": "unavailable", "signed_dt_s": None, "age_s": None, "available": False}

    def _cb_odom(self, m: Odometry):
        self._inc("odom")
        ts = _msg_stamp_s(m) or self.sim_now_s()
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
        self._inc("js")
        ts = _msg_stamp_s(m)
        if ts is None or not m.name or not m.velocity:
            return
        vmap = {n: float(v) for n, v in zip(m.name, m.velocity)}
        if all(w in vmap and math.isfinite(vmap[w]) for w in REQUIRED_WHEELS):
            self.wheel_mag_hist.append((ts, max(abs(vmap[w]) for w in REQUIRED_WHEELS)))
            self.wheel_cmp_hist.append((ts, {w: vmap[w] for w in REQUIRED_WHEELS}))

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
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "robot_id": self.bot, "publisher_count": len(info),
               "nodes": sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info}),
               "gids": sorted({bytes(p.endpoint_gid).hex() for p in info})}
        self.cmd_auth_hist.append(rec)
        return rec

    def topic_gids(self, topic: str) -> tuple[int, list[str], list[str]]:
        info = self.get_publishers_info_by_topic(topic)
        return len(info), sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info}), sorted({bytes(p.endpoint_gid).hex() for p in info})

    def sub_nodes(self, topic: str) -> list[str]:
        return sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in self.get_subscriptions_info_by_topic(topic)})


def _spin_all(nodes: list[Node], dur_s: float):
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur_s:
        for n in nodes:
            rclpy.spin_once(n, timeout_sec=0.015)


def _measure_60s_rtf_window(label: str, n_robots: int, clk_node: Node, owned: dict[str, dict[str, subprocess.Popen]], nodes: dict[str, T47Observer], dur_wall_s: float = 60.0) -> dict[str, Any]:
    """True achieved RTF = elapsed_sim_s / elapsed_monotonic_wall_s over >=60 wall seconds."""
    nlist = [clk_node] + list(nodes.values())
    _spin_all(nlist, 0.5)
    t_w0 = time.monotonic()
    t_s0 = clk_node.get_clock().now().nanoseconds * 1e-9
    c0 = {b: dict(nodes[b].counts) for b in nodes}
    sub_rtfs = []
    tw_prev = t_w0
    ts_prev = t_s0
    while time.monotonic() - t_w0 < dur_wall_s:
        _spin_all(nlist, 10.0)
        tw_n = time.monotonic()
        ts_n = clk_node.get_clock().now().nanoseconds * 1e-9
        if tw_n > tw_prev:
            sub_rtfs.append(round((ts_n - ts_prev) / (tw_n - tw_prev), 4))
        tw_prev, ts_prev = tw_n, ts_n
    t_w1 = time.monotonic()
    t_s1 = clk_node.get_clock().now().nanoseconds * 1e-9
    el_w = t_w1 - t_w0
    el_s = t_s1 - t_s0
    pgs = [p.pid for d in owned.values() for p in d.values()]
    pr = _pg_resources(pgs)
    gz = _gz_server_stats()
    imu_rates = {b: round((nodes[b].counts["imu"] - c0[b]["imu"]) / max(1e-3, el_s), 2) for b in nodes}
    row = {
        "label": label, "n_robots": n_robots,
        "wall_s": round(el_w, 2), "sim_s": round(el_s, 2),
        "achieved_rtf": round(el_s / el_w, 4) if el_w > 0 else 0.0,
        "median_10s_rtf": round(float(np.median(sub_rtfs)), 4) if sub_rtfs else 0.0,
        "min_10s_rtf": round(min(sub_rtfs), 4) if sub_rtfs else 0.0,
        "sub_10s_rtfs": sub_rtfs,
        "cpu_pct": pr["cpu_pct"], "rss_mib": pr["rss_mib"], "procs": pr["procs"],
        "gz_cpu_pct": gz["gz_cpu_pct"], "gz_rss_mib": gz["gz_rss_mib"],
        "sys_mem_used_gib": _sys_mem_used_gib(),
        "imu_hz_sim": imu_rates,
    }
    print(f"  BENCH[{label}] n={n_robots} wall={row['wall_s']}s sim={row['sim_s']}s RTF={row['achieved_rtf']} (med={row['median_10s_rtf']}, min={row['min_10s_rtf']}) cpu={row['cpu_pct']}% gz={row['gz_cpu_pct']}% rss={row['rss_mib']}MiB", flush=True)
    return row


def _make_goal(gx: float, gy: float, sx: float, sy: float) -> NavigateToPose.Goal:
    g = NavigateToPose.Goal()
    g.pose = PoseStamped()
    g.pose.header.frame_id = "map"
    g.pose.pose.position.x = float(gx)
    g.pose.pose.position.y = float(gy)
    yaw = math.atan2(gy - sy, gx - sx)
    g.pose.pose.orientation.z = math.sin(yaw * 0.5)
    g.pose.pose.orientation.w = math.cos(yaw * 0.5)
    return g


def _run_concurrent_leg(
    stage_id: str,
    goals_by_bot: dict[str, tuple[float, float]],
    nodes: dict[str, T47Observer],
    obs: dict[str, StrictGzPoseObserver],
    *,
    max_sim_s: float = 120.0,
    max_wall_s: float = 420.0,
) -> dict[str, Any]:
    """Run 3 simultaneous short goals with per-robot causal stops & raw event streams."""
    nlist = list(nodes.values())
    tasks = {}
    for b, goal in goals_by_bot.items():
        n = nodes[b]
        n.nav_cli.wait_for_server(timeout_sec=35.0)
        n.sample_cmd_authority()
        with obs[b].lock:
            sp = (obs[b].samples[-1]["x"], obs[b].samples[-1]["y"]) if obs[b].samples else FLEET_CONFIG[b]["start"]
            eid = obs[b].samples[-1].get("entity_id") if obs[b].samples else None
        t_disp = n.sim_now_s()
        tasks[b] = {
            "bot": b, "start": sp, "goal": goal, "entity_id": eid,
            "t_disp": t_disp, "t_acc": None, "t_res": None, "t_stop_req": None,
            "uuid": "", "status": "PENDING", "gh": None, "res_fut": None,
            "send_fut": n.nav_cli.send_goal_async(_make_goal(goal[0], goal[1], sp[0], sp[1])),
            "wd": SimulationWatchdogV3(WatchdogConfigV3(max_wall_duration_s=max_wall_s + 20.0, max_sim_duration_s=max_sim_s + 20.0, immobilization_window_s=30.0, telemetry_timeout_s=15.0, startup_grace_s=20.0)),
            "seq": 0,
        }
        n.log_action_event({"stage": stage_id, "event": "DISPATCH", "sim_s": round(t_disp, 4), "goal": list(goal)})

    t_w0 = time.monotonic()
    last_auth = 0.0
    t_s0 = next(iter(nodes.values())).sim_now_s()
    while time.monotonic() - t_w0 < max_wall_s:
        _spin_all(nlist, 0.05)
        now_w = time.monotonic()
        if now_w - last_auth >= 2.0:
            for n in nlist:
                n.sample_cmd_authority()
            last_auth = now_w
        all_done = True
        for b, t in tasks.items():
            n = nodes[b]
            if t["gh"] is None and t["send_fut"].done():
                gh = t["send_fut"].result()
                if gh is not None and gh.accepted:
                    t["gh"] = gh
                    t["t_acc"] = n.sim_now_s()
                    t["uuid"] = bytes(gh.goal_id.uuid).hex()
                    t["res_fut"] = gh.get_result_async()
                    t["status"] = "ACTIVE"
                    n.log_action_event({"stage": stage_id, "event": "ACCEPT", "action_uuid": t["uuid"], "sim_s": round(t["t_acc"], 4)})
                else:
                    t["status"] = "REJECTED"
                    t["t_res"] = n.sim_now_s()
                    t["t_stop_req"] = t["t_res"]
                    n.log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": "REJECTED", "sim_s": round(t["t_res"], 4)})
            if t["res_fut"] is not None and t["t_res"] is None and t["res_fut"].done():
                res = t["res_fut"].result()
                code = int(res.status) if res is not None else -1
                t["status"] = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(code, f"STATUS_{code}")
                t["t_res"] = n.sim_now_s()
                t["t_stop_req"] = t["t_res"]
                n.log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": t["status"], "sim_s": round(t["t_res"], 4)})
            if t["t_res"] is None:
                all_done = False
        if all_done:
            break
        if (next(iter(nodes.values())).sim_now_s() - t_s0) >= max_sim_s:
            # Section 2: On timeout cancel outstanding goals, await response + terminal result!
            for b, t in tasks.items():
                if t["t_res"] is None and t["gh"] is not None and not t.get("cancel_sent"):
                    t["cancel_fut"] = t["gh"].cancel_goal_async()
                    t["cancel_sent"] = True
                    nodes[b].log_action_event({"stage": stage_id, "event": "CANCEL_REQUEST", "action_uuid": t["uuid"], "sim_s": round(nodes[b].sim_now_s(), 4)})
            tc = time.monotonic()
            while time.monotonic() - tc < 15.0:
                _spin_all(nlist, 0.05)
                pend = False
                for b, t in tasks.items():
                    if t.get("cancel_fut") is not None and not t.get("cancel_logged") and t["cancel_fut"].done():
                        resp = t["cancel_fut"].result()
                        t["cancel_rc"] = int(getattr(resp, "return_code", -1))
                        gc = getattr(resp, "goals_canceling", None) or []
                        t["cancel_uuid"] = bytes(gc[0].goal_id.uuid).hex() if gc else ""
                        t["cancel_logged"] = True
                    if t["res_fut"] is not None and t["t_res"] is None and t["res_fut"].done():
                        res = t["res_fut"].result()
                        code = int(res.status) if res is not None else -1
                        t["status"] = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(code, f"STATUS_{code}")
                        t["t_res"] = nodes[b].sim_now_s()
                        t["t_stop_req"] = t["t_res"]
                        nodes[b].log_action_event({"stage": stage_id, "event": "RESULT", "action_uuid": t["uuid"], "status": t["status"], "sim_s": round(t["t_res"], 4)})
                    if t["t_res"] is None:
                        pend = True
                if not pend:
                    break
            break

    # Wait for >= 2.2 sim seconds of post-stop evidence (wall-bounded at 25 s)
    t_wait = time.monotonic()
    t_sim_wait0 = next(iter(nodes.values())).sim_now_s()
    while time.monotonic() - t_wait < 25.0 and (next(iter(nodes.values())).sim_now_s() - t_sim_wait0) < 2.2:
        _spin_all(nlist, 0.1)

    poses_snap = {}
    for b in goals_by_bot:
        with obs[b].lock:
            poses_snap[b] = [dict(s) for s in obs[b].samples]

    t_disp_max = max(t["t_disp"] for t in tasks.values())
    t_acc_max = max((t["t_acc"] for t in tasks.values() if t["t_acc"] is not None), default=t_disp_max)
    t_term_min = min((t["t_res"] for t in tasks.values() if t["t_res"] is not None), default=t_acc_max)
    t_term_max = max((t["t_res"] for t in tasks.values() if t["t_res"] is not None), default=t_acc_max)
    eids = {b: t["entity_id"] for b, t in tasks.items() if t["entity_id"] is not None}

    ov_common = compute_physical_overlap_and_clearances(poses_snap, int(round(t_acc_max * 1e9)), int(round(t_term_min * 1e9)), entity_ids_by_bot=eids)
    ov_full = compute_physical_overlap_and_clearances(poses_snap, int(round(t_disp_max * 1e9)), int(round(t_term_max * 1e9)), entity_ids_by_bot=eids)

    robot_res = {}
    for b, t in tasks.items():
        n = nodes[b]
        p_all = poses_snap[b]
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all if s.get("src_sim_s") is not None]
        sr_t = t["t_stop_req"] if t["t_stop_req"] is not None else n.sim_now_s()
        stop_res = find_earliest_causal_verified_stop(n.wheel_mag_hist, gt_ch, sr_t, wheel_complete_hist=n.wheel_cmp_hist)
        tl = compute_causal_goal_timeline(
            goal_xy=t["goal"], t_generated=t["t_disp"], t_dispatched=t["t_disp"], t_accepted=t["t_acc"],
            t_terminal=t["t_res"], t_stop_req=sr_t, p_all=p_all, est_hist=n.est_map_hist, cmd_hist=n.cmd_hist,
            verified_stop_sim_s=stop_res.get("verified_stop_sim_s"),
        )
        gt_end = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t["t_res"] or sr_t)), default=p_all[-1])
        vs_t = stop_res.get("verified_stop_sim_s")
        gt_set = next((p for p in reversed(p_all) if p.get("src_sim_s") is not None and (vs_t is None or float(p["src_sim_s"]) <= vs_t + 1e-3)), p_all[-1])
        tf_seg = [r for r in n.tf_prov if t["t_disp"] <= float(r["requested_sim_s"]) <= float(t["t_res"] or sr_t)]
        tf_stats = compute_split_tf_rmse(tf_seg, [(g[0], g[1], g[2]) for g in gt_ch])
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None],
            [(0.0, FLEET_CONFIG[b]["box"], 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        robot_res[b] = {
            "robot_id": b, "entity_id": t["entity_id"], "status": t["status"], "action_uuid": t["uuid"],
            "cancel_uuid": t.get("cancel_uuid", ""), "cancel_rc": t.get("cancel_rc"), "goal_xy": list(t["goal"]), "dispatch_xy": list(t["start"]),
            "phys_err_m": round(math.hypot(gt_end["x"] - t["goal"][0], gt_end["y"] - t["goal"][1]), 4),
            "phys_err_settled_m": round(math.hypot(gt_set["x"] - t["goal"][0], gt_set["y"] - t["goal"][1]), 4),
            "term_stop_verified": bool(stop_res.get("verified_stopped")),
            "stop_verify_latency_s": stop_res.get("stop_verify_latency_s"),
            "timeline": tl, "tf_stats": tf_stats, "containment": cont,
            "cmd_vel_max_pubs": max((c["publisher_count"] for c in n.cmd_auth_hist), default=0),
            "bad_imu": n.bad_imu, "abnormal_imu_count": len(n.abnormal_imu),
        }

    ok = all(r["status"] == "SUCCEEDED" and r["term_stop_verified"] and r["containment"]["movement_induced_crossings"] == 0 for r in robot_res.values())
    return {
        "stage": stage_id, "expected_robots": list(goals_by_bot.keys()), "pass": ok,
        "moving_together_s": ov_common["physical_overlap_s"],
        "physical_overlap_common": ov_common,
        "physical_overlap_full": ov_full,
        "min_pair_sep_m": {k: v["m"] for k, v in ov_full["min_center_m"].items()},
        "min_pair_clearance_m": {k: v["m"] for k, v in ov_full["min_clearance_m"].items()},
        "robots": robot_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "m12", "endurance", "all"], default="all")
    ap.add_argument("--bench-wall-s", type=float, default=60.0)
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T47_{args.mode}_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc: subprocess.Popen | None = None
    clk_node = Node("t47_clock_mon", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T47Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    bench_rows: list[dict[str, Any]] = []
    m12_results: list[dict[str, Any]] = []
    nav_stages: list[dict[str, Any]] = []
    navsat_audit: list[dict[str, Any]] = []

    def ensure_bot(b: str):
        if b not in obs:
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=out_dir / f"{b}_pose.jsonl")
            obs[b].start()
        if b not in nodes:
            nodes[b] = T47Observer(b, out_dir)
        else:
            nodes[b].reset_for_respawn()
        if b not in owned:
            owned[b] = _spawn_robot_stack(out_dir, b, dem)

    def remove_bot(b: str):
        if b in owned:
            _stop_robot(b, owned.pop(b))

    try:
        clk_proc = _start_clock_bridge(out_dir)
        _spin_all([clk_node], 2.0)

        if args.mode in ("bench", "all"):
            print(f"\n=== SECTION 3: CONTROLLED {args.bench_wall_s:.0f}s RTF & RESOURCE BENCHMARK ===", flush=True)
            bench_rows.append(_measure_60s_rtf_window("0_robots_idle", 0, clk_node, owned, nodes, args.bench_wall_s))
            for label, bot in [("1_robot_alpha", "alpha"), ("2_robots_ab", "beta"), ("3_robots_all", "gamma")]:
                ensure_bot(bot)
                _wait_fleet_ready(nodes)
                bench_rows.append(_measure_60s_rtf_window(label, len(owned), clk_node, owned, nodes, args.bench_wall_s))

        if args.mode in ("m12", "all"):
            print("\n=== SECTION 4: M12 BACKLOG PROOF (ALL 3 ROBOTS!) ===", flush=True)
            for b in ("alpha", "beta", "gamma"):
                ensure_bot(b)
            _wait_fleet_ready(nodes)
            g = nodes["gamma"]
            g.record_all_imu = True
            g.imu_recent_stamps.clear()
            _spin_all([clk_node] + list(nodes.values()), 1.0)
            kill_src_ns = g.last_imu_src_ns
            kill_wall = time.monotonic()
            cleanup_owned_group(owned["gamma"]["bridge"].pid, owned["gamma"]["bridge"])
            owned["gamma"].pop("bridge", None)
            _spin_all([clk_node] + list(nodes.values()), 4.0)
            g.record_all_imu = False
            post_kill = [x for x in g.imu_recent_stamps if x["recv_wall_s"] >= kill_wall]
            n_backlog = sum(1 for x in post_kill if x["stamp_ns"] <= kill_src_ns)
            n_new = sum(1 for x in post_kill if x["stamp_ns"] > kill_src_ns)
            stale_ok = (time.monotonic() - g.last_imu_recv_wall) > 1.5
            m12_results.append({
                "robot": "gamma", "kill_src_ns": kill_src_ns, "post_kill_callbacks": len(post_kill),
                "backlog_old_stamps": n_backlog, "new_post_kill_stamps": n_new,
                "final_stale_verdict": stale_ok, "pass": (n_new == 0 and stale_ok),
            })
            print(f"  M12_gamma: post_kill_cb={len(post_kill)} backlog_old={n_backlog} new_after_kill={n_new} final_stale={stale_ok} pass={m12_results[-1]['pass']}", flush=True)
            # Reintroduce gamma cleanly for endurance
            remove_bot("gamma")
            ensure_bot("gamma")
            _wait_fleet_ready(nodes)

        if args.mode in ("endurance", "all"):
            print("\n=== SECTION 4: TWO 3-ROBOT SEQUENTIAL ENDURANCE SESSIONS (3 GOALS/ROBOT/SESSION) ===", flush=True)
            for b in ("alpha", "beta", "gamma"):
                ensure_bot(b)
            _wait_fleet_ready(nodes)
            for sess_i in (1, 2):
                for leg_i in range(3):
                    goals = {b: ENDURANCE_GOALS[b][leg_i] for b in ("alpha", "beta", "gamma")}
                    sid = f"E{sess_i}_L{leg_i+1}_all_three"
                    print(f"\n--- {sid}: {goals} ---", flush=True)
                    res = _run_concurrent_leg(sid, goals, nodes, obs)
                    nav_stages.append(res)
                    print(f"  {sid} pass={res['pass']} phys_ov={res['moving_together_s']}s min_clr={res['min_pair_clearance_m']} "
                          f"res={{b:(r['status'],r['phys_err_m'],r['term_stop_verified'])}}", flush=True)
                    print("   ", {b: (r["status"], r["phys_err_m"], r["phys_err_settled_m"], r["term_stop_verified"]) for b, r in res["robots"].items()}, flush=True)

        for b, n in nodes.items():
            (out_dir / f"{b}_trace.json").write_text(json.dumps({
                "robot_id": b, "odom_hist": n.odom_hist, "terra_hist": n.terra_hist, "est_map_hist": n.est_map_hist,
                "tf_provenance": n.tf_prov, "cmd_hist": n.cmd_hist, "cmd_auth_hist": n.cmd_auth_hist,
                "wheel_mag_hist": n.wheel_mag_hist, "wheel_cmp_hist": n.wheel_cmp_hist,
                "abnormal_imu": n.abnormal_imu,
            }) + "\n")
    finally:
        for b in list(owned.keys()):
            remove_bot(b)
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        for o in obs.values():
            o.stop()
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()
        rclpy.shutdown()

    post_gz = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    summ = {
        "exp_id": out_dir.name, "mode": args.mode, "code_commit": commit,
        "expected_robots": ["alpha", "beta", "gamma"],
        "benchmark": bench_rows, "m12_backlog": m12_results,
        "nav_stages": nav_stages, "post_gz_pubs": post_gz,
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(f"\n=== TASK 47 DONE: nav_pass={sum(1 for s in nav_stages if s['pass'])}/{len(nav_stages)} gz={post_gz} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
