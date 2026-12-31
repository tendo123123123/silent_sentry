#!/usr/bin/env python3
"""Task 46 P1/P2/P3/P4/P6: Reusable 1/2/3-robot fleet architecture & campaign runner.

Fleet Scope Decision: Maximum 3 robots (`alpha`, `beta`, `gamma`).
- Independent fleet-level `/clock` bridge (no individual robot owns `/clock`).
- Direct per-robot TF subscriptions on `/{bot}/tf` and `/{bot}/tf_static` feeding
  isolated `tf2_ros.Buffer`s (fixes Task 45 P0.1/P0.2!).
- On-demand bounded emergency zero publisher (never keeps a permanent 2nd cmd_vel pub;
  fixes Task 45 P0.3/P0.4!).
- True event-time `stop_request_sim_s` >= `terminal_result_sim_s` (fixes Task 45 P0.11!).
- Disjoint verified corridors along the clear seed-42 eastbound route:
    Alpha: spawn (0, 0)    box x <= 18       goal1 (8, -2.5)   goal2 (14, -4.0)
    Beta : spawn (30, -10) box 20 <= x <= 50 goal1 (38, -12.5) goal2 (44, -14.0)
    Gamma: spawn (60, -20) box x >= 52       goal1 (68, -22.5) goal2 (74, -24.0)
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
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task46_three_robot_fleet_integration"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"
CYCLONE_CFG = Path("/tmp/ss_cyclone_fleet3.xml")

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import cleanup_owned_group, despawn_and_confirm_strict_v2  # noqa: E402
from task40_guards import gz_topic_info_parsed  # noqa: E402
from task41_utils import preflight_4state_live  # noqa: E402
from task43_campaign import REQUIRED_WHEELS, _dump_node_params, _msg_stamp_s, _spawn_owned  # noqa: E402
from task45_measurement import (  # noqa: E402
    compute_causal_goal_timeline,
    compute_split_tf_rmse,
    find_earliest_causal_verified_stop,
)
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402

WHEEL_R_NOM = 0.1750
WHEEL_R_EFF = 0.1673

FLEET_CONFIG: dict[str, dict[str, Any]] = {
    "alpha": {
        "start": (0.0, 0.0),
        "goal1": (8.0, -2.5),
        "goal2": (13.0, -3.8),
        "box": [(-12.0, -12.0), (18.0, -12.0), (18.0, 12.0), (-12.0, 12.0)],
    },
    "beta": {
        "start": (30.0, -10.0),
        "goal1": (38.0, -12.5),
        "goal2": (43.0, -13.8),
        "box": [(20.0, -24.0), (50.0, -24.0), (50.0, 2.0), (20.0, 2.0)],
    },
    "gamma": {
        "start": (60.0, -20.0),
        "goal1": (68.0, -22.5),
        "goal2": (73.0, -23.8),
        "box": [(52.0, -34.0), (82.0, -34.0), (82.0, -8.0), (52.0, -8.0)],
    },
}

REQUIRED_TOPICS = (
    "imu", "imu/data_filtered", "joint_states", "scan/points", "scan/obstacles",
    "terramechanic_odom", "odometry/filtered", "cmd_vel", "tf", "tf_static",
)


def _ensure_cyclone_cfg() -> str:
    CYCLONE_CFG.write_text(
        '<CycloneDDS><Domain id="any">'
        '<General><Interfaces><NetworkInterface name="lo"/></Interfaces>'
        '<AllowMulticast>spdp</AllowMulticast></General>'
        '<Discovery><ParticipantIndex>auto</ParticipantIndex>'
        '<MaxAutoParticipantIndex>400</MaxAutoParticipantIndex></Discovery>'
        '</Domain></CycloneDDS>\n'
    )
    os.environ["CYCLONEDDS_URI"] = f"file://{CYCLONE_CFG}"
    return str(CYCLONE_CFG)


def _gz_pub_count(topic: str, msg_type: str) -> int | None:
    ok, info, _ = gz_topic_info_parsed(topic, msg_type)
    return int(info["publisher_count"]) if ok else None


def _pg_resources(pids: list[int]) -> dict[str, float]:
    """Read RSS (MiB) and %CPU across a list of process groups via `ps`."""
    if not pids:
        return {"rss_mib": 0.0, "cpu_pct": 0.0, "procs": 0}
    try:
        r = subprocess.run(["ps", "-eo", "pgid,pcpu,rss", "--no-headers"], capture_output=True, text=True, timeout=5)
        pset = set(pids)
        rss_kb = 0.0
        cpu = 0.0
        cnt = 0
        for ln in r.stdout.splitlines():
            parts = ln.split()
            if len(parts) == 3 and int(parts[0]) in pset:
                cpu += float(parts[1])
                rss_kb += float(parts[2])
                cnt += 1
        return {"rss_mib": round(rss_kb / 1024.0, 1), "cpu_pct": round(cpu, 1), "procs": cnt}
    except Exception:
        return {"rss_mib": 0.0, "cpu_pct": 0.0, "procs": 0}


def _gz_stats_snapshot() -> dict[str, Any]:
    try:
        r = subprocess.run(["timeout", "4", "gz", "topic", "-e", "-n", "2", "-t", "/world/thar_desert/stats"], capture_output=True, text=True, timeout=6)
        rtf = [float(ln.split(":")[1].strip()) for ln in r.stdout.splitlines() if ln.strip().startswith("real_time_factor:")]
        its = [int(ln.split(":")[1].strip()) for ln in r.stdout.splitlines() if ln.strip().startswith("iterations:")]
        return {"rtf": round(sum(rtf) / len(rtf), 5) if rtf else None, "iterations": its[-1] if its else None, "iter_delta": (its[-1] - its[0]) if len(its) >= 2 else None}
    except Exception:
        return {"rtf": None, "iterations": None, "iter_delta": None}


def _sys_mem_used_gib() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                tot = float(ln.split()[1])
            elif ln.startswith("MemAvailable:"):
                avail = float(ln.split()[1])
        return round((tot - avail) / (1024.0 * 1024.0), 2)
    except Exception:
        return -1.0


class FleetRobotObserver(Node):
    """Namespaced per-robot observer with DIRECT `/{bot}/tf` & `/{bot}/tf_static` feeding.

    Fixes Task 45 P0.1/P0.2 (no global /tf subscription) and P0.3/P0.4 (no permanent
    2nd cmd_vel publisher — emergency publisher is created on demand and destroyed).
    """

    def __init__(self, bot: str, tag: str):
        super().__init__(
            f"t46_obs_{bot}_{tag}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_dyn = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_stat = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        # Isolated per-robot TF buffer fed EXCLUSIVELY from /{bot}/tf and /{bot}/tf_static
        self.tf_buf = Buffer(cache_time=Duration(seconds=30.0))
        self.tf_dyn_msgs = 0
        self.tf_stat_msgs = 0
        self.create_subscription(TFMessage, f"/{bot}/tf", self._cb_tf_dyn, tq_dyn)
        self.create_subscription(TFMessage, f"/{bot}/tf_static", self._cb_tf_stat, tq_stat)

        self.nav_cli = ActionClient(self, NavigateToPose, f"/{bot}/navigate_to_pose")
        self.term_cli = self.create_client(Trigger, f"/{bot}/sblp/terminate_session")

        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        self.tf_prov: list[dict[str, Any]] = []
        self.cmd_hist: list[list[float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.sblp_events: list[dict[str, Any]] = []
        self.sblp_states: list[dict[str, Any]] = []
        self.trn_pub_cnt = 0
        self.trn_applied_cnt = 0
        self.trn_gated_cnt = 0
        self.counts: dict[str, int] = {"imu": 0, "imu_filt": 0, "js": 0, "odom": 0, "scan_obs": 0, "lidar": 0}
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.bad_imu = 0
        self.last_imu_recv_wall = 0.0
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._prev_js_pos: dict[str, float] | None = None
        self.wheel_arc_rad = 0.0
        self._last_odom_t = -1.0
        self._last_est_t = -1.0
        self._last_terra_t = -1.0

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
        self.create_subscription(String, f"/{bot}/sblp/event", self._cb_sblp_ev, rq)
        self.create_subscription(String, f"/{bot}/sblp/session_state", self._cb_sblp_st, rq)

    def _inc(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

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
        self.last_imu_recv_wall = time.monotonic()
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        if self._last_imu_ns is not None and ns == self._last_imu_ns:
            self.imu_dup_cnt += 1
        self._last_imu_ns = ns
        mag = math.sqrt(m.linear_acceleration.x ** 2 + m.linear_acceleration.y ** 2 + m.linear_acceleration.z ** 2)
        if not math.isfinite(mag) or mag > 50.0:
            self.bad_imu += 1

    def _lookup_tf_provenance(self, stamp_msg, req_s: float) -> dict[str, Any]:
        err_exact = ""
        if stamp_msg is not None:
            try:
                t_acq = Time.from_msg(stamp_msg)
                tf = self.tf_buf.lookup_transform("map", "base_footprint", t_acq, timeout=Duration(seconds=0.0))
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                return {
                    "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "mode": "exact", "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(max(0.0, req_s - ret_s), 4),
                    "parent_frame": "map", "child_frame": "base_footprint", "reason": "ok", "available": True,
                    "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
                }
            except Exception as exc:
                err_exact = str(exc)[:100]
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", Time())
            ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
            return {
                "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                "mode": "fallback", "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(abs(req_s - ret_s), 4),
                "parent_frame": "map", "child_frame": "base_footprint", "reason": err_exact or "latest_fallback",
                "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
            }
        except Exception as exc2:
            return {
                "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": None,
                "mode": "unavailable", "signed_dt_s": None, "age_s": None,
                "parent_frame": "map", "child_frame": "base_footprint", "reason": str(exc2)[:100], "available": False,
            }

    def _cb_odom(self, m: Odometry):
        self._inc("odom")
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.25:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_est_t >= 0.25:
            rec = self._lookup_tf_provenance(m.header.stamp, ts)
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
        if ts is None or not m.name:
            return
        if m.position:
            pmap = {n: float(p) for n, p in zip(m.name, m.position)}
            if all(w in pmap and math.isfinite(pmap[w]) for w in REQUIRED_WHEELS):
                if self._prev_js_pos is not None:
                    dl = 0.5 * sum(math.atan2(math.sin(pmap[w] - self._prev_js_pos[w]), math.cos(pmap[w] - self._prev_js_pos[w])) for w in ("base_front_left_wheel_joint", "base_back_left_wheel_joint"))
                    dr = 0.5 * sum(math.atan2(math.sin(pmap[w] - self._prev_js_pos[w]), math.cos(pmap[w] - self._prev_js_pos[w])) for w in ("base_front_right_wheel_joint", "base_back_right_wheel_joint"))
                    self.wheel_arc_rad += 0.5 * (dl + dr)
                self._prev_js_pos = {w: pmap[w] for w in REQUIRED_WHEELS}
        if m.velocity:
            vmap = {n: float(v) for n, v in zip(m.name, m.velocity)}
            if all(w in vmap and math.isfinite(vmap[w]) for w in REQUIRED_WHEELS):
                self.wheel_mag_hist.append((ts, max(abs(vmap[w]) for w in REQUIRED_WHEELS)))
                self.wheel_cmp_hist.append((ts, {w: vmap[w] for w in REQUIRED_WHEELS}))

    def _cb_fuser_diag(self, m: String):
        try:
            d = json.loads(m.data)
            if d.get("gated") is True:
                self.trn_gated_cnt += 1
            elif d.get("trn_fac") is True:
                self.trn_applied_cnt += 1
        except Exception:
            pass

    def _cb_trn_eval(self, m: String):
        try:
            if json.loads(m.data).get("published"):
                self.trn_pub_cnt += 1
        except Exception:
            pass

    def _cb_sblp_ev(self, m: String):
        try:
            self.sblp_events.append(json.loads(m.data))
        except Exception:
            pass

    def _cb_sblp_st(self, m: String):
        try:
            self.sblp_states.append(json.loads(m.data))
        except Exception:
            pass

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic(f"/{self.bot}/cmd_vel")
        nodes = sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})
        gids = sorted({bytes(p.endpoint_gid).hex() for p in info})
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "robot_id": self.bot, "publisher_count": len(info), "nodes": nodes, "gids": gids}
        self.cmd_auth_hist.append(rec)
        return rec

    def topic_gids(self, topic: str) -> tuple[int, list[str], list[str]]:
        info = self.get_publishers_info_by_topic(topic)
        return len(info), sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info}), sorted({bytes(p.endpoint_gid).hex() for p in info})

    def sub_nodes(self, topic: str) -> list[str]:
        return sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in self.get_subscriptions_info_by_topic(topic)})

    def emergency_zero_bounded(self):
        """On-demand bounded emergency zero publisher — destroyed immediately after!"""
        pub = self.create_publisher(Twist, f"/{self.bot}/cmd_vel", 10)
        try:
            for _ in range(4):
                pub.publish(Twist())
                time.sleep(0.03)
        finally:
            self.destroy_publisher(pub)


def _spin_all(nodes: list[Node], dur_s: float):
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur_s:
        for n in nodes:
            rclpy.spin_once(n, timeout_sec=0.015)


def _start_clock_bridge(out_dir: Path) -> subprocess.Popen:
    """Independent fleet/world-level `/clock` bridge (no individual robot owns `/clock`)."""
    cfg = out_dir / "fleet_clock_bridge.yaml"
    cfg.write_text(yaml.safe_dump([{
        "ros_topic_name": "/clock",
        "gz_topic_name": "/clock",
        "ros_type_name": "rosgraph_msgs/msg/Clock",
        "gz_type_name": "gz.msgs.Clock",
        "direction": "GZ_TO_ROS",
    }]))
    return _spawn_owned([
        "ros2", "run", "ros_gz_bridge", "parameter_bridge",
        "--ros-args", "-r", "__node:=fleet_clock_bridge",
        "-p", f"config_file:={cfg}", "-p", "use_sim_time:=false",
    ], out_dir / "fleet_clock_bridge.log")


def _spawn_robot_stack(out_dir: Path, bot: str, dem: np.ndarray) -> dict[str, subprocess.Popen]:
    sx, sy = FLEET_CONFIG[bot]["start"]
    bdir = out_dir / bot
    bdir.mkdir(parents=True, exist_ok=True)
    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)

    # Strip /clock from ALL individual robot bridges!
    parsed = yaml.safe_load(BRIDGE_TMPL.read_text().replace("{bot_name}", bot)) or []
    parsed = [e for e in parsed if e.get("ros_topic_name") != "/clock"]
    bridge_cfg = bdir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(yaml.safe_dump(parsed))

    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = bdir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = bdir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({f"/{bot}/robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    owned["rsp"] = _spawn_owned([
        "ros2", "run", "robot_state_publisher", "robot_state_publisher",
        "--ros-args", "-r", f"__ns:=/{bot}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
        "--params-file", str(ry),
    ], bdir / "rsp.log")
    owned["bridge"] = _spawn_owned([
        "ros2", "run", "ros_gz_bridge", "parameter_bridge",
        "--ros-args", "-r", f"__ns:=/{bot}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
        "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true",
    ], bdir / "bridge.log")

    sp_log = ""
    rc = -999
    for attempt in range(2):
        sp = _spawn_owned([
            "ros2", "run", "ros_gz_sim", "create",
            "-world", "thar_desert", "-file", str(up),
            "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z),
        ], bdir / "spawn.log")
        try:
            rc = sp.wait(timeout=45.0)
        except subprocess.TimeoutExpired:
            cleanup_owned_group(sp.pid, sp)
            rc = -999
        cleanup_owned_group(sp.pid, sp)
        sp_log = (bdir / "spawn.log").read_text(errors="replace")
        if rc == 0 and "Entity creation successful" in sp_log:
            break
        if attempt == 0 and "Waiting for service" in sp_log:
            despawn_and_confirm_strict_v2(bot, "thar_desert")
            time.sleep(2.0)
            continue
        break
    if not (rc == 0 and "Entity creation successful" in sp_log):
        for k in reversed(list(owned.keys())):
            cleanup_owned_group(owned[k].pid, owned[k])
        raise RuntimeError(f"Spawn {bot} failed rc={rc}")

    owned["controller"] = _spawn_owned([
        "ros2", "launch", "bot_controller", "bot_controller.launch.py",
        "use_sim_time:=True", f"namespace:={bot}", f"bot_name:={bot}",
    ], bdir / "controller.log")
    owned["loc"] = _spawn_owned([
        "ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
        f"namespace:={bot}", f"bot_name:={bot}",
        "imu_raw_topic:=imu", "imu_mag_topic:=imu/mag", "lidar_topic:=scan/points",
        "use_sim_time:=true", "launch_visualizer:=false",
        "enable_timing_diagnostics:=true", "publish_diagnostics:=true",
        "localization_profile:=task24", "zero_delta_debounce_s:=0.10",
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
    ], bdir / "loc.log")
    owned["nav"] = _spawn_owned([
        "ros2", "launch", "bot_navigation", "nav2_trn.launch.py",
        f"namespace:={bot}", "use_sim_time:=true",
        "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05",
    ], bdir / "nav.log")
    return owned


def _stop_robot(bot: str, owned: dict[str, subprocess.Popen]) -> dict[str, Any]:
    cr = {k: cleanup_owned_group(owned[k].pid, owned[k]) for k in reversed(list(owned.keys()))}
    rr = despawn_and_confirm_strict_v2(bot, "thar_desert")
    return {"cleanup": cr, "removal": rr, "clean": all(v["clean"] for v in cr.values()) and rr.get("absent_confirmed", False)}


def _audit_fleet(nodes: dict[str, FleetRobotObserver]) -> dict[str, Any]:
    missing: dict[str, list[str]] = {}
    gids_by_bot: dict[str, set[str]] = {}
    cross_subs: list[str] = []
    bots = sorted(nodes.keys())
    for b in bots:
        n = nodes[b]
        miss = []
        gset: set[str] = set()
        for suf in REQUIRED_TOPICS:
            cnt, _, gs = n.topic_gids(f"/{b}/{suf}")
            if cnt == 0:
                miss.append(suf)
            gset.update(gs)
            for s in n.sub_nodes(f"/{b}/{suf}"):
                for ob in bots:
                    if ob != b and s.startswith(f"/{ob}/"):
                        cross_subs.append(f"{s}->{b}/{suf}")
        missing[b] = miss
        gids_by_bot[b] = gset
    overlap = 0
    for i in range(len(bots)):
        for j in range(i + 1, len(bots)):
            overlap += len(gids_by_bot[bots[i]] & gids_by_bot[bots[j]])
    # Check exactly 1 /clock publisher!
    clk_cnt, clk_nodes, _ = nodes[bots[0]].topic_gids("/clock")
    return {
        "missing": missing,
        "gid_overlap": overlap,
        "cross_subs": cross_subs,
        "clock_pub_count": clk_cnt,
        "clock_pub_nodes": clk_nodes,
        "all_ok": (all(not v for v in missing.values()) and overlap == 0 and not cross_subs and clk_cnt == 1),
    }


def _wait_fleet_ready(nodes: dict[str, FleetRobotObserver], max_s: float = 55.0) -> dict[str, Any]:
    t0 = time.monotonic()
    last = {}
    while time.monotonic() - t0 < max_s:
        _spin_all(list(nodes.values()), 1.5)
        last = _audit_fleet(nodes)
        if last["all_ok"] and all(n.counts["scan_obs"] > 0 and n.counts["imu"] > 0 and n.tf_dyn_msgs > 0 for n in nodes.values()):
            break
    last["ready_wait_s"] = round(time.monotonic() - t0, 2)
    return last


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


def _run_goals(
    tasks: list[dict[str, Any]],
    all_nodes: dict[str, FleetRobotObserver],
    all_obs: dict[str, StrictGzPoseObserver],
    *,
    max_s: float = 85.0,
) -> dict[str, Any]:
    """Execute 1, 2, or 3 independent/simultaneous goals with causal stop & pairwise separation."""
    nlist = list(all_nodes.values())
    active_bots = [t["bot"] for t in tasks]
    start_lens = {b: len(all_obs[b].samples) for b in all_obs}
    start_xy = {}
    for b in all_obs:
        with all_obs[b].lock:
            start_xy[b] = (all_obs[b].samples[-1]["x"], all_obs[b].samples[-1]["y"]) if all_obs[b].samples else FLEET_CONFIG[b]["start"]

    for t in tasks:
        n: FleetRobotObserver = all_nodes[t["bot"]]
        n.nav_cli.wait_for_server(timeout_sec=35.0)
        n.sample_cmd_authority()
        t["wd"] = SimulationWatchdogV3(WatchdogConfigV3(
            max_wall_duration_s=max_s + 20.0, max_sim_duration_s=max_s + 20.0,
            immobilization_window_s=24.0, telemetry_timeout_s=5.0, startup_grace_s=15.0,
        ))
        t["seq"] = 0
        t["t_disp"] = n.sim_now_s()
        t["t_acc"] = None
        t["t_res"] = None
        t["uuid"] = ""
        t["cancel_uuid"] = ""
        t["gh"] = None
        t["res_fut"] = None
        t["cancel_fut"] = None
        t["cancel_rc"] = None
        t["status"] = "PENDING"
        t["send_fut"] = n.nav_cli.send_goal_async(_make_goal(t["goal"][0], t["goal"][1], t["start"][0], t["start"][1]))

    t0 = time.monotonic()
    last_auth = 0.0
    moving_together_s = 0.0
    last_move_t = None
    min_pair_sep: dict[str, float] = {}

    while time.monotonic() - t0 < max_s:
        _spin_all(nlist, 0.05)
        now = time.monotonic()
        if now - last_auth >= 1.0:
            for n in nlist:
                n.sample_cmd_authority()
            last_auth = now

        # Pairwise separation across all active/present robots
        bnames = sorted(all_obs.keys())
        cur_p = {}
        for b in bnames:
            with all_obs[b].lock:
                if all_obs[b].samples:
                    cur_p[b] = dict(all_obs[b].samples[-1])
        for i in range(len(bnames)):
            for j in range(i + 1, len(bnames)):
                bi, bj = bnames[i], bnames[j]
                if bi in cur_p and bj in cur_p:
                    d = math.hypot(cur_p[bi]["x"] - cur_p[bj]["x"], cur_p[bi]["y"] - cur_p[bj]["y"])
                    k = f"{bi}_{bj}"
                    min_pair_sep[k] = min(min_pair_sep.get(k, float("inf")), d)

        # Simultaneous physical movement overlap check
        if len(tasks) >= 2:
            all_moving = all(abs(all_nodes[t["bot"]].last_cmd_v) > 0.05 for t in tasks)
            sim_t = next(iter(all_nodes.values())).sim_now_s()
            if all_moving and last_move_t is not None and sim_t > last_move_t:
                moving_together_s += (sim_t - last_move_t)
            last_move_t = sim_t

        all_done = True
        for t in tasks:
            n = all_nodes[t["bot"]]
            cur = cur_p.get(t["bot"])
            if cur is not None:
                t["seq"] += 1
                st_wd = t["wd"].update(TelemetrySampleV3(
                    wall_s=now, sim_s=cur.get("src_sim_s"),
                    gt_x=cur["x"], gt_y=cur["y"], gt_yaw=cur.get("yaw", 0.0),
                    cmd_v=n.last_cmd_v, cmd_w=n.last_cmd_w,
                    telemetry_seq=int(cur.get("seq", t["seq"])),
                ))
                if st_wd.terminated and t["status"] in ("PENDING", "ACTIVE"):
                    if t["gh"] is not None:
                        t["cancel_fut"] = t["gh"].cancel_goal_async()
                    t["status"] = f"WATCHDOG_{st_wd.reason.value}"
                    n.emergency_zero_bounded()
            if t["gh"] is None and t["send_fut"].done():
                gh = t["send_fut"].result()
                if gh is not None and gh.accepted:
                    t["gh"] = gh
                    t["t_acc"] = n.sim_now_s()
                    t["uuid"] = bytes(gh.goal_id.uuid).hex()
                    t["res_fut"] = gh.get_result_async()
                    t["status"] = "ACTIVE"
                else:
                    t["status"] = "REJECTED"
                    t["t_res"] = n.sim_now_s()
            if t.get("cancel_after_s") is not None and t["status"] == "ACTIVE" and t["cancel_fut"] is None:
                if (now - t0) >= float(t["cancel_after_s"]):
                    t["cancel_fut"] = t["gh"].cancel_goal_async()
            if t["cancel_fut"] is not None and t["cancel_rc"] is None and t["cancel_fut"].done():
                resp = t["cancel_fut"].result()
                t["cancel_rc"] = int(getattr(resp, "return_code", -1))
                gc = getattr(resp, "goals_canceling", None) or []
                if gc:
                    t["cancel_uuid"] = bytes(gc[0].goal_id.uuid).hex()
            if t["res_fut"] is not None and t["t_res"] is None and t["res_fut"].done():
                res = t["res_fut"].result()
                code = int(res.status) if res is not None else -1
                t["status"] = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(code, f"STATUS_{code}")
                t["t_res"] = n.sim_now_s()
            if t["t_res"] is None:
                all_done = False
        if all_done:
            break

    # REAL event-time stop_request_sim_s (strictly >= terminal_result_sim_s! Fixes Task 45 P0.11!)
    t_reqs = {}
    for t in tasks:
        t_reqs[t["bot"]] = max(all_nodes[t["bot"]].sim_now_s(), float(t["t_res"] or 0.0))
    _spin_all(nlist, 3.0)

    # Check stationary peer max displacement
    peer_move = {}
    for b in all_obs:
        if b not in active_bots:
            with all_obs[b].lock:
                peer_move[b] = round(max((math.hypot(s["x"] - start_xy[b][0], s["y"] - start_xy[b][1]) for s in all_obs[b].samples[start_lens[b]:]), default=0.0), 4)

    robot_res = {}
    for t in tasks:
        b = t["bot"]
        n = all_nodes[b]
        with all_obs[b].lock:
            p_all = [dict(s) for s in all_obs[b].samples]
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all if s.get("src_sim_s") is not None]
        stop_res = find_earliest_causal_verified_stop(n.wheel_mag_hist, gt_ch, t_reqs[b], wheel_complete_hist=n.wheel_cmp_hist)
        tl = compute_causal_goal_timeline(
            goal_xy=t["goal"], t_generated=t["t_disp"], t_dispatched=t["t_disp"], t_accepted=t["t_acc"],
            t_terminal=t["t_res"], t_stop_req=t_reqs[b],
            p_all=p_all, est_hist=n.est_map_hist, cmd_hist=n.cmd_hist,
            verified_stop_sim_s=stop_res.get("verified_stop_sim_s"),
        )
        gt_end = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t["t_res"] or t_reqs[b])), default=(p_all[-1] if p_all else None))
        gt_set = p_all[-1] if p_all else None
        phys_err = round(math.hypot(gt_end["x"] - t["goal"][0], gt_end["y"] - t["goal"][1]), 4) if gt_end else None
        phys_set = round(math.hypot(gt_set["x"] - t["goal"][0], gt_set["y"] - t["goal"][1]), 4) if gt_set else None
        gt_xy = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all if p.get("src_sim_s") is not None]
        tf_stats = compute_split_tf_rmse(n.tf_prov, gt_xy)
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None],
            [(0.0, FLEET_CONFIG[b]["box"], 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        robot_res[b] = {
            "robot_id": b, "status": t["status"], "action_uuid": t["uuid"],
            "cancel_uuid": t["cancel_uuid"], "cancel_rc": t["cancel_rc"],
            "goal_xy": list(t["goal"]), "dispatch_xy": list(start_xy[b]),
            "phys_err_m": phys_err, "phys_err_settled_m": phys_set,
            "phys_closest_action_m": tl["phys_closest_action_m"],
            "term_stop_verified": bool(stop_res.get("verified_stopped")),
            "stop_verify_latency_s": stop_res.get("stop_verify_latency_s"),
            "timeline": tl, "tf_stats": tf_stats, "containment": cont,
            "cmd_vel_max_pubs": max((c["publisher_count"] for c in n.cmd_auth_hist), default=0),
            "bad_imu": n.bad_imu, "imu_dup": n.imu_dup_cnt,
            "trn_pub": n.trn_pub_cnt, "trn_applied": n.trn_applied_cnt, "trn_gated": n.trn_gated_cnt,
        }
    return {
        "robots": robot_res,
        "peer_max_move_m": peer_move,
        "min_pair_sep_m": {k: round(v, 4) for k, v in min_pair_sep.items()},
        "moving_together_s": round(moving_together_s, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scaling", "stationary", "nav", "all"], default="all")
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T46_{args.mode}_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    pre = {b: preflight_4state_live(b, "thar_desert") for b in ("alpha", "beta", "gamma")}
    print(f"=== [TASK 46 {out_dir.name}] mode={args.mode} pre={{a:{pre['alpha']['status']}, b:{pre['beta']['status']}, g:{pre['gamma']['status']}}} ===", flush=True)

    rclpy.init()
    clk_proc: subprocess.Popen | None = None
    nodes: dict[str, FleetRobotObserver] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    t_stages: list[dict[str, Any]] = []
    m_stages: list[dict[str, Any]] = []
    scaling: list[dict[str, Any]] = []
    clock_hist: list[dict[str, Any]] = []

    def ensure_bot(b: str):
        if b not in obs:
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=out_dir / f"{b}_pose.jsonl")
            obs[b].start()
        if b not in nodes:
            nodes[b] = FleetRobotObserver(b, "f")
        if b not in owned:
            owned[b] = _spawn_robot_stack(out_dir, b, dem)

    def remove_bot(b: str) -> dict[str, Any]:
        st = _stop_robot(b, owned.pop(b)) if b in owned else {"clean": True}
        return st

    def record_scaling(label: str):
        pgs = [p.pid for d in owned.values() for p in d.values()]
        pr = _pg_resources(pgs)
        gz = _gz_stats_snapshot()
        row = {"label": label, "n_robots": len(owned), "rtf": gz["rtf"], "iter_delta": gz["iter_delta"], "sys_mem_used_gib": _sys_mem_used_gib(), **pr}
        scaling.append(row)
        print(f"  SCALING[{label}] n={row['n_robots']} rtf={row['rtf']} cpu={row['cpu_pct']}% rss={row['rss_mib']}MiB sys_mem={row['sys_mem_used_gib']}GiB", flush=True)

    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)

        if args.mode in ("stationary", "scaling", "all"):
            # T1: Alpha alone (1 robot)
            print("\n--- T1: Alpha alone ---", flush=True)
            ensure_bot("alpha"); r1 = _wait_fleet_ready({"alpha": nodes["alpha"]})
            record_scaling("1_robot_alpha")
            t_stages.append({"stage": "T1_alpha_alone", "pass": r1["all_ok"], "audit": r1})
            print(f"  T1 pass={r1['all_ok']} clk={r1['clock_pub_count']} miss={r1['missing']} tf_dyn={nodes['alpha'].tf_dyn_msgs}", flush=True)

            # T4: Alpha + Beta (2 robots)
            print("\n--- T4: Alpha + Beta ---", flush=True)
            ensure_bot("beta"); r4 = _wait_fleet_ready({"alpha": nodes["alpha"], "beta": nodes["beta"]})
            record_scaling("2_robots_alpha_beta")
            t_stages.append({"stage": "T4_alpha_beta", "pass": r4["all_ok"], "audit": r4})
            print(f"  T4 pass={r4['all_ok']} clk={r4['clock_pub_count']} ov={r4['gid_overlap']}", flush=True)

            # T5: All 3 robots stationary!
            print("\n--- T5: Alpha + Beta + Gamma (3 complete stacks) ---", flush=True)
            ensure_bot("gamma"); r5 = _wait_fleet_ready(nodes)
            record_scaling("3_robots_all")
            t_stages.append({"stage": "T5_three_robots_stationary", "pass": r5["all_ok"], "audit": r5})
            print(f"  T5 pass={r5['all_ok']} clk={r5['clock_pub_count']} ov={r5['gid_overlap']} cross={len(r5['cross_subs'])}", flush=True)

            # T6: Remove Gamma while Alpha & Beta stay active + verify clock continuity
            print("\n--- T6: Remove Gamma, check Alpha/Beta & clock continuity ---", flush=True)
            t_c0 = nodes["alpha"].sim_now_s()
            sg = remove_bot("gamma")
            _spin_all([nodes["alpha"], nodes["beta"]], 3.0)
            t_c1 = nodes["alpha"].sim_now_s()
            clk_ok = (t_c1 > t_c0)
            clock_hist.append({"event": "T6_remove_gamma", "t0": round(t_c0, 3), "t1": round(t_c1, 3), "monotonic": clk_ok})
            gz_g = {"gamma_imu": _gz_pub_count("/gamma/imu", "gz.msgs.IMU"), "gamma_navsat": _gz_pub_count("/gamma/navsat", "gz.msgs.NavSat")}
            t_stages.append({"stage": "T6_remove_gamma", "pass": sg["clean"] and clk_ok and gz_g["gamma_imu"] == 0, "gz": gz_g, "clock": clock_hist[-1]})
            print(f"  T6 pass={t_stages[-1]['pass']} gz={gz_g} clk_dt={t_c1-t_c0:.2f}s", flush=True)

            # T7: Reintroduce Gamma
            print("\n--- T7: Reintroduce Gamma ---", flush=True)
            ensure_bot("gamma"); r7 = _wait_fleet_ready(nodes)
            t_stages.append({"stage": "T7_reintroduce_gamma", "pass": r7["all_ok"], "audit": r7})
            print(f"  T7 pass={r7['all_ok']}", flush=True)

            # T8: Remove & reintroduce Alpha while clock survives independently!
            print("\n--- T8: Remove & reintroduce Alpha (independent /clock check!) ---", flush=True)
            tc0 = nodes["beta"].sim_now_s()
            sa = remove_bot("alpha")
            _spin_all([nodes["beta"], nodes["gamma"]], 3.0)
            tc1 = nodes["beta"].sim_now_s()
            ensure_bot("alpha"); r8 = _wait_fleet_ready(nodes)
            tc2 = nodes["beta"].sim_now_s()
            clk_ok8 = (tc0 < tc1 < tc2)
            clock_hist.append({"event": "T8_remove_reintro_alpha", "t0": round(tc0, 3), "t1": round(tc1, 3), "t2": round(tc2, 3), "monotonic": clk_ok8})
            t_stages.append({"stage": "T8_remove_reintro_alpha_clock", "pass": sa["clean"] and r8["all_ok"] and clk_ok8, "clock": clock_hist[-1]})
            print(f"  T8 pass={t_stages[-1]['pass']} clk=({tc0:.1f}->{tc1:.1f}->{tc2:.1f})", flush=True)

        if args.mode in ("nav", "all"):
            for b in ("alpha", "beta", "gamma"):
                ensure_bot(b)
            _wait_fleet_ready(nodes)

            # M1: Alpha moves, Beta & Gamma stationary
            print("\n--- M1: Alpha moves (Beta, Gamma stationary) ---", flush=True)
            m1 = _run_goals([{"bot": "alpha", "start": FLEET_CONFIG["alpha"]["start"], "goal": FLEET_CONFIG["alpha"]["goal1"]}], nodes, obs)
            ok1 = m1["robots"]["alpha"]["status"] == "SUCCEEDED" and m1["robots"]["alpha"]["term_stop_verified"] and m1["peer_max_move_m"]["beta"] < 0.15 and m1["peer_max_move_m"]["gamma"] < 0.15
            m_stages.append({"stage": "M1_alpha_only", "pass": ok1, **m1})
            print(f"  M1 pass={ok1} a={m1['robots']['alpha']['status']} phys={m1['robots']['alpha']['phys_err_m']}m tf_ex={m1['robots']['alpha']['tf_stats']['exact_cnt']}/{m1['robots']['alpha']['tf_stats']['total_lookups']} pubs={m1['robots']['alpha']['cmd_vel_max_pubs']}", flush=True)

            # M2: Beta moves, Alpha & Gamma stationary
            print("\n--- M2: Beta moves (Alpha, Gamma stationary) ---", flush=True)
            m2 = _run_goals([{"bot": "beta", "start": FLEET_CONFIG["beta"]["start"], "goal": FLEET_CONFIG["beta"]["goal1"]}], nodes, obs)
            ok2 = m2["robots"]["beta"]["status"] == "SUCCEEDED" and m2["robots"]["beta"]["term_stop_verified"] and m2["peer_max_move_m"]["alpha"] < 0.15 and m2["peer_max_move_m"]["gamma"] < 0.15
            m_stages.append({"stage": "M2_beta_only", "pass": ok2, **m2})
            print(f"  M2 pass={ok2} b={m2['robots']['beta']['status']} phys={m2['robots']['beta']['phys_err_m']}m tf_ex={m2['robots']['beta']['tf_stats']['exact_cnt']}/{m2['robots']['beta']['tf_stats']['total_lookups']}", flush=True)

            # M3: Gamma moves, Alpha & Beta stationary
            print("\n--- M3: Gamma moves (Alpha, Beta stationary) ---", flush=True)
            m3 = _run_goals([{"bot": "gamma", "start": FLEET_CONFIG["gamma"]["start"], "goal": FLEET_CONFIG["gamma"]["goal1"]}], nodes, obs)
            ok3 = m3["robots"]["gamma"]["status"] == "SUCCEEDED" and m3["robots"]["gamma"]["term_stop_verified"] and m3["peer_max_move_m"]["alpha"] < 0.15 and m3["peer_max_move_m"]["beta"] < 0.15
            m_stages.append({"stage": "M3_gamma_only", "pass": ok3, **m3})
            print(f"  M3 pass={ok3} g={m3['robots']['gamma']['status']} phys={m3['robots']['gamma']['phys_err_m']}m tf_ex={m3['robots']['gamma']['tf_stats']['exact_cnt']}/{m3['robots']['gamma']['tf_stats']['total_lookups']}", flush=True)

            # M7: ALL THREE navigate simultaneously!
            print("\n--- M7: ALL THREE navigate simultaneously (disjoint boxes!) ---", flush=True)
            tasks7 = []
            for b in ("alpha", "beta", "gamma"):
                with obs[b].lock:
                    sp = (obs[b].samples[-1]["x"], obs[b].samples[-1]["y"])
                tasks7.append({"bot": b, "start": sp, "goal": (sp[0] + 5.0, sp[1] - 1.5)})
            m7 = _run_goals(tasks7, nodes, obs, max_s=85.0)
            ok7 = all(r["status"] == "SUCCEEDED" and r["term_stop_verified"] and r["containment"]["movement_induced_crossings"] == 0 for r in m7["robots"].values())
            m_stages.append({"stage": "M7_all_three_simultaneous_1", "pass": ok7, **m7})
            print(f"  M7 pass={ok7} together={m7['moving_together_s']}s sep={m7['min_pair_sep_m']} res={{b:(r['status'],r['phys_err_m']) for b,r in m7['robots'].items()}}", flush=True)
            print("  M7 details:", {b: (r["status"], r["phys_err_m"], r["term_stop_verified"]) for b, r in m7["robots"].items()}, flush=True)

            # M8: Repeat ALL THREE simultaneously!
            print("\n--- M8: Repeat ALL THREE simultaneous ---", flush=True)
            tasks8 = []
            for b in ("alpha", "beta", "gamma"):
                with obs[b].lock:
                    sp = (obs[b].samples[-1]["x"], obs[b].samples[-1]["y"])
                tasks8.append({"bot": b, "start": sp, "goal": (min(FLEET_CONFIG[b]["box"][1][0] - 2.0, sp[0] + 4.5), sp[1] - 1.2)})
            m8 = _run_goals(tasks8, nodes, obs, max_s=85.0)
            ok8 = all(r["status"] == "SUCCEEDED" and r["term_stop_verified"] and r["containment"]["movement_induced_crossings"] == 0 for r in m8["robots"].values())
            m_stages.append({"stage": "M8_all_three_simultaneous_2", "pass": ok8, **m8})
            print(f"  M8 pass={ok8} together={m8['moving_together_s']}s sep={m8['min_pair_sep_m']}", {b: (r["status"], r["phys_err_m"]) for b, r in m8["robots"].items()}, flush=True)

            # M10: Cancel Gamma accepted Nav2 action while Alpha & Beta remain healthy
            print("\n--- M10: Cancel Gamma accepted action ---", flush=True)
            with obs["gamma"].lock:
                gp = (obs["gamma"].samples[-1]["x"], obs["gamma"].samples[-1]["y"])
            m10 = _run_goals([{"bot": "gamma", "start": gp, "goal": (min(80.0, gp[0] + 8.0), gp[1] - 2.0), "cancel_after_s": 3.5}], nodes, obs, max_s=35.0)
            gr = m10["robots"]["gamma"]
            ok10 = gr["status"] == "CANCELED" and gr["cancel_rc"] == 0 and gr["term_stop_verified"] and m10["peer_max_move_m"]["alpha"] < 0.15 and m10["peer_max_move_m"]["beta"] < 0.15
            m_stages.append({"stage": "M10_cancel_gamma", "pass": ok10, **m10})
            print(f"  M10 pass={ok10} status={gr['status']} cancel_rc={gr['cancel_rc']} cancel_uuid={bool(gr['cancel_uuid'])} stop={gr['term_stop_verified']}", flush=True)

            # M12 (T9): Interrupt Gamma bridge, verify Gamma IMU stops & stale while Alpha & Beta stay healthy!
            print("\n--- M12/T9: Interrupt Gamma bridge (fault containment) ---", flush=True)
            cleanup_owned_group(owned["gamma"]["bridge"].pid, owned["gamma"]["bridge"])
            owned["gamma"].pop("bridge", None)
            _spin_all(list(nodes.values()), 0.5)
            c0 = {b: nodes[b].counts["imu"] for b in ("alpha", "beta", "gamma")}
            _spin_all(list(nodes.values()), 3.0)
            di = {b: nodes[b].counts["imu"] - c0[b] for b in ("alpha", "beta", "gamma")}
            stale_g = (time.monotonic() - nodes["gamma"].last_imu_recv_wall) > 2.0
            ok12 = (di["alpha"] > 0 and di["beta"] > 0 and di["gamma"] == 0 and stale_g)
            m_stages.append({"stage": "M12_fault_gamma_bridge", "pass": ok12, "imu_deltas": di, "gamma_imu_stale": stale_g})
            print(f"  M12 pass={ok12} imu_deltas={di} gamma_stale={stale_g}", flush=True)

        # Save complete per-robot raw traces for ACTUAL LIVE REPLAY v5!
        for b, n in nodes.items():
            (out_dir / f"{b}_trace.json").write_text(json.dumps({
                "robot_id": b,
                "odom_hist": n.odom_hist,
                "terra_hist": n.terra_hist,
                "est_map_hist": n.est_map_hist,
                "tf_provenance": n.tf_prov,
                "cmd_hist": n.cmd_hist,
                "cmd_auth_hist": n.cmd_auth_hist,
                "wheel_mag_hist": n.wheel_mag_hist,
                "wheel_cmp_hist": n.wheel_cmp_hist,
                "wheel_arc_rad": n.wheel_arc_rad,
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
        rclpy.shutdown()

    post_absent = {b: despawn_and_confirm_strict_v2(b, "thar_desert").get("absent_confirmed", False) for b in ("alpha", "beta", "gamma")}
    final_gz = {
        f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t)
        for b in ("alpha", "beta", "gamma")
        for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))
    }
    summ = {
        "exp_id": out_dir.name, "code_commit": commit, "mode": args.mode,
        "preflight": pre, "stationary_stages": t_stages, "nav_stages": m_stages,
        "scaling": scaling, "clock_continuity": clock_hist,
        "t_passed": sum(1 for x in t_stages if x["pass"]), "t_total": len(t_stages),
        "m_passed": sum(1 for x in m_stages if x["pass"]), "m_total": len(m_stages),
        "post_absent": post_absent, "final_gz_pubs": final_gz,
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(f"\n=== TASK 46 DONE: T={summ['t_passed']}/{summ['t_total']} M={summ['m_passed']}/{summ['m_total']} absent={post_absent} gz={final_gz} ===", flush=True)
    return 0 if (summ["t_passed"] == summ["t_total"] and summ["m_passed"] == summ["m_total"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
