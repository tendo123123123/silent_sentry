#!/usr/bin/env python3
"""Task 49: Genuine Asynchronous Multi-Robot Production SBLP Fleet Runner.

Each robot runs its OWN production `sblp_planner/sblp_goal_generator` instance with:
- Distinct typed RNG seed forwarded through `sblp_nav2.launch.py`.
- Assigned disjoint operational polygon (`geofence_polygon` in per-robot YAML).
- Production parameters: `localization_profile:=task24`, `zero_delta_debounce_s:=0.10`,
  `enable_clear_turn_speed:=true`, `l_min=8.0`, `l_max=80.0`, `levy_beta=1.8`,
  `terrain_cost_threshold=0.8`, `use_terrain_gating:=true`.
- ZERO waypoint synchronization barriers — completely asynchronous operation!
- P4.1 bounded retrospective TF resolution (captures true exact acquisition-time TF!).
- Continuous active `SimulationWatchdogV3`, exact SAT pairwise clearances, and
  footprint containment checks.
- Fully replay-v8 compliant raw logs (`{bot}_sblp_events.jsonl`, `{bot}_pose.jsonl`,
  `{bot}_trace.json`, `{bot}_apf_diag.jsonl`, `{bot}_imu_events.jsonl`).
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
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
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
OUT_ROOT = REPO / "docs/validation/task49_independent_sblp_fleet"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"
BASE_NAV_PARAMS = REPO / "src/2_ugv_fleet_brain/bot_navigation/config/nav2_params.yaml"
BASE_SBLP_PARAMS = REPO / "src/2_ugv_fleet_brain/sblp_planner/config/sblp_params.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment, footprint_in_polygon  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import cleanup_owned_group, despawn_and_confirm_strict_v2  # noqa: E402
from task43_campaign import REQUIRED_WHEELS, _msg_stamp_s, _spawn_owned  # noqa: E402
from task45_measurement import find_earliest_causal_verified_stop  # noqa: E402
from task46_fleet_runner import (  # noqa: E402
    _ensure_cyclone_cfg,
    _gz_pub_count,
    _pg_resources,
    _start_clock_bridge,
    _stop_robot,
    _sys_mem_used_gib,
)
from task48_fleet_runner import gz_server_stats, spin_all  # noqa: E402
from task48_motion import polygon_clearance_m, rot_corners  # noqa: E402
from task49_coverage import compute_trajectory_diversity, evaluate_robot_and_fleet_coverage  # noqa: E402
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402

# Verified disjoint operational regions inside continuous_planner_map.pgm [-150, 150]
# Pairwise gaps: A<->B = 10.0 m, A<->C = 10.0 m, B<->C = 31.6 m.
REGIONS_CFG: dict[str, dict[str, Any]] = {
    "alpha": {
        "spawn": (0.0, 0.0),
        "box": [(-25.0, -35.0), (50.0, -35.0), (50.0, 40.0), (-25.0, 40.0)],
    },
    "beta": {
        "spawn": (95.0, -15.0),
        "box": [(60.0, -55.0), (140.0, -55.0), (140.0, 20.0), (60.0, 20.0)],
    },
    "gamma": {
        "spawn": (10.0, 80.0),
        "box": [(-30.0, 50.0), (50.0, 50.0), (50.0, 120.0), (-30.0, 120.0)],
    },
}


def _flat_poly(poly: list[tuple[float, float]]) -> list[float]:
    return [float(c) for pt in poly for c in pt]


def _write_robot_nav_yaml(bdir: Path, bot: str, *, clear_turn: bool = True) -> Path:
    data = yaml.safe_load(BASE_NAV_PARAMS.read_text()) or {}
    fp = data["controller_server"]["ros__parameters"]["FollowPath"]
    fp["enable_clear_turn_speed"] = bool(clear_turn)
    fp["clear_turn_speed"] = 0.25
    fp["clear_turn_min_clearance"] = 0.5
    fp["clear_turn_heading_deg"] = 60.0
    p = bdir / f"nav2_params_{bot}.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def _write_robot_sblp_yaml(bdir: Path, bot: str, poly: list[tuple[float, float]], seed: int, session_id: str) -> Path:
    data = yaml.safe_load(BASE_SBLP_PARAMS.read_text()) or {}
    rp = data.setdefault("/**", {}).setdefault("ros__parameters", {})
    rp["geofence_polygon"] = _flat_poly(poly)
    rp["seed"] = int(seed)
    rp["session_id"] = str(session_id)
    p = bdir / f"sblp_params_{bot}.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def _spawn_sblp_robot_stack(out_dir: Path, bot: str, dem: np.ndarray, *, seed: int, session_id: str, poly: list[tuple[float, float]]) -> dict[str, subprocess.Popen]:
    sx, sy = REGIONS_CFG[bot]["spawn"]
    bdir = out_dir / bot
    bdir.mkdir(parents=True, exist_ok=True)
    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)

    parsed = yaml.safe_load(BRIDGE_TMPL.read_text().replace("{bot_name}", bot)) or []
    parsed = [e for e in parsed if e.get("ros_topic_name") != "/clock"]
    bridge_cfg = bdir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(yaml.safe_dump(parsed))

    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = bdir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = bdir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({f"/{bot}/robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))
    nav_yaml = _write_robot_nav_yaml(bdir, bot, clear_turn=True)
    sblp_yaml = _write_robot_sblp_yaml(bdir, bot, poly, seed, session_id)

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
        f"params_file:={nav_yaml}",
        "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05",
    ], bdir / "nav.log")
    # Save sblp launch command metadata; SBLP itself starts AFTER readiness check!
    (bdir / "sblp_launch_cfg.json").write_text(json.dumps({
        "bot": bot, "seed": seed, "session_id": session_id,
        "params_file": str(sblp_yaml.name), "geofence_polygon": [list(p) for p in poly],
    }, indent=2) + "\n")
    return owned


def _launch_sblp_node(out_dir: Path, bot: str, *, seed: int, session_id: str) -> subprocess.Popen:
    bdir = out_dir / bot
    sblp_yaml = bdir / f"sblp_params_{bot}.yaml"
    return _spawn_owned([
        "ros2", "launch", "sblp_planner", "sblp_nav2.launch.py",
        f"namespace:={bot}",
        f"params_file:={sblp_yaml}",
        "use_sim_time:=true",
        "use_terrain_gating:=true",
        f"seed:={int(seed)}",
        f"session_id:={session_id}",
        "l_min:=8.0", "l_max:=80.0", "levy_beta:=1.8",
        "goal_timeout_s:=240.0", "goal_progress_timeout_s:=120.0",
        "terrain_cost_threshold:=0.8",
    ], bdir / "sblp.log")


class T49AsyncObserver(Node):
    """Per-robot read-only observer with retrospective exact acquisition-time TF resolution (P4.1)."""

    def __init__(self, bot: str, out_dir: Path, seed: int, session_id: str, poly: list[tuple[float, float]]):
        super().__init__(
            f"t49_obs_{bot}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        self.out_dir = out_dir
        self.seed = int(seed)
        self.session_id = session_id
        self.polygon = poly
        self.sblp_ev_path = out_dir / f"{bot}_sblp_events.jsonl"
        self.imu_ev_path = out_dir / f"{bot}_imu_events.jsonl"
        self.apf_ev_path = out_dir / f"{bot}_apf_diag.jsonl"

        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_dyn = QoSProfile(depth=400, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_stat = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.tf_buf = Buffer(cache_time=Duration(seconds=60.0))
        self.create_subscription(TFMessage, f"/{bot}/tf", self._cb_tf_dyn, tq_dyn)
        self.create_subscription(TFMessage, f"/{bot}/tf_static", self._cb_tf_stat, tq_stat)

        self.term_cli = self.create_client(Trigger, f"/{bot}/sblp/terminate_session")
        self.cancel_cli = self.create_client(Trigger, f"/{bot}/sblp/cancel_goal")
        self.burst_pub = self.create_publisher(String, f"/{bot}/sblp/micro_burst", 10)

        self.sblp_events: list[dict[str, Any]] = []
        self.sblp_states: list[dict[str, Any]] = []
        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        # P4.1: Pending retrospective exact TF lookups!
        self._pending_tf: list[tuple[Any, float, float]] = []
        self.tf_prov: list[dict[str, Any]] = []
        self.cmd_hist: list[list[float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.watchdog_hist: list[dict[str, Any]] = []
        self.abnormal_imu: list[dict[str, Any]] = []
        self.imu_recent_stamps: list[dict[str, Any]] = []
        self.record_all_imu = False
        self.counts = {"imu": 0, "odom": 0, "js": 0, "scan_obs": 0, "lidar": 0, "apf_diag": 0, "sblp_ev": 0}
        self.unique_imu_stamps: set[int] = set()
        self.unique_lidar_stamps: set[int] = set()
        self.trn_applied_cnt = 0
        self.trn_pub_cnt = 0
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0
        self.last_sensor_wall: dict[str, float] = {}
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self.polygon_version = 0
        self._last_odom_t = -1.0
        self._last_terra_t = -1.0
        self._last_tf_q_t = -1.0
        self.wd = SimulationWatchdogV3(WatchdogConfigV3(
            max_wall_duration_s=3600.0,
            max_sim_duration_s=1500.0,
            immobilization_window_s=60.0,
            telemetry_timeout_s=20.0,
            sim_pause_timeout_s=30.0,
            startup_grace_s=25.0,
        ))
        self.wd_verdict = "OK"
        self.wd_reason = "ok"
        self._last_wd_w = 0.0
        self.active_goal_xy: tuple[float, float] | None = None

        self.create_subscription(Imu, f"/{bot}/imu", self._cb_imu, sq)
        self.create_subscription(Odometry, f"/{bot}/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, f"/{bot}/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, f"/{bot}/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, f"/{bot}/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/obstacles", lambda _m: self._inc("scan_obs"), sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/points", self._cb_lidar, sq)
        self.create_subscription(String, f"/{bot}/fuser/correction_diag", self._cb_fuser_diag, rq)
        self.create_subscription(String, f"/{bot}/trn/eval_diag", self._cb_trn_eval, rq)
        self.create_subscription(String, f"/{bot}/apf/diagnostics", self._cb_apf_diag, sq)
        self.create_subscription(String, f"/{bot}/sblp/event", self._cb_sblp_ev, rq)
        self.create_subscription(String, f"/{bot}/sblp/session_state", self._cb_sblp_st, rq)

    def _inc(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1
        self.last_sensor_wall[k] = time.monotonic()

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def reset_for_respawn(self, seed: int, session_id: str):
        self.tf_buf = Buffer(cache_time=Duration(seconds=60.0))
        self._pending_tf.clear()
        self.seed = int(seed)
        self.session_id = session_id
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0
        self.last_sensor_wall.clear()

    def _cb_tf_dyn(self, msg: TFMessage):
        for tf in msg.transforms:
            try:
                self.tf_buf.set_transform(tf, f"{self.bot}_dyn")
            except Exception:
                pass

    def _cb_tf_stat(self, msg: TFMessage):
        for tf in msg.transforms:
            try:
                self.tf_buf.set_transform_static(tf, f"{self.bot}_stat")
            except Exception:
                pass

    def resolve_pending_tf(self, flush_all: bool = False):
        """P4.1 FIX: Resolve queued acquisition-time TF lookups after >= 0.8 s sim (or flush)."""
        now_w = time.monotonic()
        keep: list[tuple[Any, float, float]] = []
        for stamp_msg, req_s, enq_w in self._pending_tf:
            # First try exact acquisition-time lookup (interpolation inside buffer!)
            try:
                tf = self.tf_buf.lookup_transform("map", "base_footprint", Time.from_msg(stamp_msg), timeout=Duration(seconds=0.0))
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                rec = {
                    "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "lookup_wall_s": round(now_w, 4), "mode": "exact",
                    "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(max(0.0, req_s - ret_s), 4),
                    "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
                }
                self.tf_prov.append(rec)
                self.est_map_hist.append([round(req_s, 4), rec["x"], rec["y"]])
                continue
            except Exception:
                pass
            # Hold for up to 1.8 wall seconds waiting for delayed map->odom publication
            if not flush_all and (now_w - enq_w) < 1.8:
                keep.append((stamp_msg, req_s, enq_w))
                continue
            # Fallback (explicitly tagged as fallback, NEVER exact!)
            try:
                tf = self.tf_buf.lookup_transform("map", "base_footprint", Time())
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                rec = {
                    "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "lookup_wall_s": round(now_w, 4), "mode": "fallback",
                    "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(abs(req_s - ret_s), 4),
                    "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
                }
                self.tf_prov.append(rec)
                self.est_map_hist.append([round(req_s, 4), rec["x"], rec["y"]])
            except Exception:
                self.tf_prov.append({
                    "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": None,
                    "lookup_wall_s": round(now_w, 4), "mode": "unavailable", "signed_dt_s": None, "age_s": None, "available": False,
                })
        self._pending_tf = keep

    def _cb_imu(self, m: Imu):
        self._inc("imu")
        now_w = time.monotonic()
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        self.last_imu_src_ns = ns
        self.last_imu_recv_wall = now_w
        self.unique_imu_stamps.add(ns)
        ax, ay, az = float(m.linear_acceleration.x), float(m.linear_acceleration.y), float(m.linear_acceleration.z)
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if not math.isfinite(mag) or mag > 50.0:
            rec = {"robot_id": self.bot, "stamp_ns": ns, "sim_s": round(ns * 1e-9, 4), "recv_wall_s": round(now_w, 4),
                   "mag": round(mag, 3) if math.isfinite(mag) else "nonfinite", "ax": round(ax, 3), "ay": round(ay, 3), "az": round(az, 3)}
            self.abnormal_imu.append(rec)
            with self.imu_ev_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if self.record_all_imu:
            self.imu_recent_stamps.append({"stamp_ns": ns, "recv_wall_s": round(now_w, 4), "seq": self.counts["imu"]})

    def _cb_lidar(self, m: PointCloud2):
        self._inc("lidar")
        self.unique_lidar_stamps.add(int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec))

    def _cb_odom(self, m: Odometry):
        self._inc("odom")
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.5:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_tf_q_t >= 0.5:
            self._pending_tf.append((m.header.stamp, ts, time.monotonic()))
            self._last_tf_q_t = ts

    def _cb_terra(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_terra_t >= 0.5:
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

    def _cb_apf_diag(self, m: String):
        self._inc("apf_diag")
        with self.apf_ev_path.open("a") as f:
            f.write(m.data + "\n")

    def _cb_sblp_ev(self, m: String):
        self._inc("sblp_ev")
        try:
            ev = json.loads(m.data)
        except Exception:
            return
        ev.setdefault("robot_id", self.bot)
        ev["recv_wall_s"] = round(time.monotonic(), 4)
        self.sblp_events.append(ev)
        with self.sblp_ev_path.open("a") as f:
            f.write(json.dumps(ev) + "\n")
        if ev.get("event") == "DISPATCHED":
            xy = ev.get("target") or ev.get("candidate_xy") or ([ev["x"], ev["y"]] if ev.get("x") is not None else None)
            if xy:
                self.active_goal_xy = (float(xy[0]), float(xy[1]))
        elif ev.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"):
            self.active_goal_xy = None

    def _cb_sblp_st(self, m: String):
        try:
            st = json.loads(m.data)
            self.sblp_states.append(st)
            if st.get("polygon_version") is not None:
                self.polygon_version = int(st["polygon_version"])
        except Exception:
            pass

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic(f"/{self.bot}/cmd_vel")
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "robot_id": self.bot, "publisher_count": len(info),
               "nodes": sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})}
        self.cmd_auth_hist.append(rec)
        return rec

    def topic_gids(self, topic: str) -> tuple[int, list[str], list[str]]:
        info = self.get_publishers_info_by_topic(topic)
        return len(info), sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info}), sorted({bytes(p.endpoint_gid).hex() for p in info})

    def eval_watchdog(self, gt_last: dict[str, Any] | None, gt_n: int):
        now_w = time.monotonic()
        now_s = self.sim_now_s()
        if gt_last is None:
            return
        sample = TelemetrySampleV3(
            wall_s=now_w, sim_s=now_s,
            gt_x=float(gt_last["x"]), gt_y=float(gt_last["y"]), gt_yaw=float(gt_last.get("yaw", 0.0)),
            cmd_v=self.last_cmd_v, cmd_w=self.last_cmd_w, telemetry_seq=gt_n,
        )
        ws = self.wd.update(sample)
        self.wd_verdict = ws.reason.value if ws.terminated else "OK"
        self.wd_reason = ws.detail
        if now_w - self._last_wd_w >= 1.0 or ws.terminated:
            self.watchdog_hist.append({
                "sim_s": round(now_s, 4), "wall_s": round(now_w, 4), "gt_seq": gt_n,
                "cmd_v": round(self.last_cmd_v, 4), "cmd_w": round(self.last_cmd_w, 4),
                "terminated": bool(ws.terminated), "verdict": self.wd_verdict, "reason": ws.detail,
            })
            self._last_wd_w = now_w


def _wait_ready_sblp(nodes: dict[str, T49AsyncObserver], timeout_s: float = 90.0) -> None:
    nlist = list(nodes.values())
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        spin_all(nlist, 0.25)
        for n in nlist:
            n.resolve_pending_tf()
        ok = True
        for b, n in nodes.items():
            if n.counts["imu"] < 5 or n.counts["odom"] < 5 or n.counts["js"] < 5 or n.counts["scan_obs"] < 2:
                ok = False
                break
            try:
                n.tf_buf.lookup_transform("map", "base_footprint", Time())
            except Exception:
                ok = False
                break
        if ok:
            return
    raise RuntimeError(f"Fleet readiness timeout: { {b: n.counts for b, n in nodes.items()} }")


def _terminate_sblp_gracefully(nodes: dict[str, T49AsyncObserver], clk_node: Node) -> dict[str, float]:
    nlist = [clk_node] + list(nodes.values())
    stop_req_map: dict[str, float] = {}
    futs = {}
    for b, n in nodes.items():
        if n.term_cli.service_is_ready():
            futs[b] = n.term_cli.call_async(Trigger.Request())
            stop_req_map[b] = n.sim_now_s()
        else:
            stop_req_map[b] = n.sim_now_s()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10.0:
        spin_all(nlist, 0.08)
        if all(f.done() for f in futs.values()):
            break
    # Wait >= 3.0 sim s for final stop verification
    ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
    tw0 = time.monotonic()
    while time.monotonic() - tw0 < 25.0 and (clk_node.get_clock().now().nanoseconds * 1e-9 - ts0) < 3.0:
        spin_all(nlist, 0.08)
        for n in nodes.values():
            n.resolve_pending_tf()
    for n in nodes.values():
        n.resolve_pending_tf(flush_all=True)
    return stop_req_map


def _build_session_summary(
    sdir: Path,
    tag: str,
    bots: list[str],
    seeds: dict[str, int],
    regions: dict[str, list[tuple[float, float]]],
    nodes: dict[str, T49AsyncObserver],
    obs: dict[str, StrictGzPoseObserver],
    stop_req_map: dict[str, float],
    *,
    sim_dur_s: float,
    wall_dur_s: float,
    min_pair_clr: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    for b in bots:
        with obs[b].lock:
            poses_by_bot[b] = [dict(p) for p in obs[b].samples if p.get("src_sim_s") is not None]

    cov = evaluate_robot_and_fleet_coverage(poses_by_bot, regions, resolution_m=1.0)
    div = compute_trajectory_diversity(poses_by_bot)

    for b in bots:
        n = nodes[b]
        p_all = poses_by_bot[b]
        gt_ch = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))) for p in p_all]
        dispatched = {e["wp_id"]: e for e in n.sblp_events if e.get("event") == "DISPATCHED" and e.get("wp_id")}
        accepted = {e["wp_id"]: e for e in n.sblp_events if e.get("event") == "ACCEPTED" and e.get("wp_id")}
        results = {e["wp_id"]: e for e in n.sblp_events if e.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED") and e.get("wp_id")}
        cancels = {e["wp_id"]: e for e in n.sblp_events if e.get("event") == "CANCEL_RESPONSE" and e.get("wp_id")}

        actions = []
        for wid, dev in dispatched.items():
            rev = results.get(wid)
            aev = accepted.get(wid)
            cev = cancels.get(wid)
            gxy = dev.get("target") or dev.get("candidate_xy") or [dev["x"], dev["y"]]
            gx, gy = float(gxy[0]), float(gxy[1])
            pe = None
            min_pe = None
            if rev and gt_ch:
                rt = float(rev["sim_t_s"])
                ng = min(gt_ch, key=lambda g: abs(g[0] - rt))
                pe = round(math.hypot(ng[1] - gx, ng[2] - gy), 4)
                dt = float(dev["sim_t_s"])
                act_pts = [g for g in gt_ch if dt <= g[0] <= rt]
                if act_pts:
                    min_pe = round(min(math.hypot(g[1] - gx, g[2] - gy) for g in act_pts), 4)
            actions.append({
                "wp_id": wid,
                "action_uuid": (aev or rev or {}).get("action_uuid"),
                "source": dev.get("source", "levy"),
                "goal_xy": [gx, gy],
                "step_len_m": dev.get("step_len_m") if dev.get("step_len_m") is not None else dev.get("step_len"),
                "attempts": dev.get("attempts"),
                "rejection_reasons": dev.get("rejection_reasons", {}),
                "terrain_gate": dev.get("terrain_gate", "UNKNOWN"),
                "dispatch_sim_s": dev.get("sim_t_s"),
                "accept_sim_s": aev.get("sim_t_s") if aev else None,
                "result_sim_s": rev.get("sim_t_s") if rev else None,
                "status": rev.get("event") if rev else "IN_FLIGHT",
                "phys_err_m": pe,
                "min_phys_err_m": min_pe,
                "cancel_return_code": cev.get("cancel_return_code") if cev else None,
                "cancel_reason": cev.get("cancel_reason") if cev else None,
            })

        sr_t = stop_req_map.get(b, n.sim_now_s())
        stop_res = find_earliest_causal_verified_stop(n.wheel_mag_hist, gt_ch, sr_t, wheel_complete_hist=n.wheel_cmp_hist)
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_ch],
            [(0.0, regions[b], 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        sess_dur = round(gt_ch[-1][0] - gt_ch[0][0], 4) if len(gt_ch) >= 2 else 0.0
        (sdir / f"{b}_trace.json").write_text(json.dumps({
            "robot_id": b, "session_id": n.session_id, "seed": n.seed,
            "polygon_version": n.polygon_version,
            "session_duration_sim_s": sess_dur,
            "odom_hist": n.odom_hist, "terra_hist": n.terra_hist, "est_map_hist": n.est_map_hist,
            "tf_provenance": n.tf_prov, "cmd_hist": n.cmd_hist, "cmd_auth_hist": n.cmd_auth_hist,
            "wheel_mag_hist": n.wheel_mag_hist, "wheel_cmp_hist": n.wheel_cmp_hist,
            "watchdog_hist": n.watchdog_hist, "watchdog_all_ok": not any(w["terminated"] for w in n.watchdog_hist),
            "reported_crossings": cont["movement_induced_crossings"],
            "containment": cont,
            "abnormal_imu": n.abnormal_imu,
            "trn_pub_cnt": n.trn_pub_cnt, "trn_applied_cnt": n.trn_applied_cnt,
            "actions": actions,
            "final_stop_verified": bool(stop_res.get("verified_stopped")),
            "final_stop_latency_s": stop_res.get("stop_verify_latency_s"),
            "final_stop_request_sim_s": round(sr_t, 4),
            "final_verified_stop_sim_s": round(stop_res["verified_stop_sim_s"], 4) if stop_res.get("verified_stop_sim_s") is not None else None,
            "require_stop_verified": True,
        }) + "\n")

    cov_light = {
        "resolution_m": cov["resolution_m"],
        "fleet_union_fp_pct": cov["fleet_union"]["fp_coverage_pct"],
        "fleet_union_m2": cov["fleet_union"]["unique_fp_area_m2"],
        "inter_robot_overlap_m2": cov["fleet_union"]["inter_robot_overlap_m2"],
        "imbalance_pct_pts": cov["fleet_union"]["coverage_imbalance_pct_pts"],
        "per_robot": {b: {k: v for k, v in cov["per_robot"][b].items() if k != "visit_grid"} for b in bots},
        "diversity": div,
    }
    (sdir / "coverage_summary.json").write_text(json.dumps(cov_light, indent=2) + "\n")
    (sdir / "coverage_timeseries.json").write_text(json.dumps(cov["timeseries"], indent=2) + "\n")

    summ = {
        "exp_id": sdir.name, "tag": tag,
        "expected_robots": bots,
        "expected_seeds": seeds,
        "expected_polygon_versions": {b: nodes[b].polygon_version for b in bots},
        "regions": {b: [list(pt) for pt in regions[b]] for b in bots},
        "sim_duration_s": round(sim_dur_s, 2),
        "wall_duration_s": round(wall_dur_s, 2),
        "achieved_rtf": round(sim_dur_s / wall_dur_s, 4) if wall_dur_s > 0 else 0.0,
        "coverage_summary": cov_light,
        "min_pair_clearance_m": min_pair_clr,
        "post_gz_pubs": {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in bots for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))},
    }
    if extra:
        summ.update(extra)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    return summ


def run_async_session(out_dir: Path, tag: str, bots: list[str], seeds: dict[str, int], dem: np.ndarray, *, target_sim_s: float, max_wall_s: float | None = None, min_wps_per_bot: int | None = None) -> dict[str, Any]:
    sdir = out_dir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    if max_wall_s is None:
        max_wall_s = target_sim_s * 2.8 + 120.0
    regions = {b: list(REGIONS_CFG[b]["box"]) for b in bots}
    clk_node = Node(f"t49_clk_{tag}", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T49AsyncObserver] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    try:
        for b in bots:
            sid = f"{tag}_{b}_seed{seeds[b]}"
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T49AsyncObserver(b, sdir, seeds[b], sid, regions[b])
            owned[b] = _spawn_sblp_robot_stack(sdir, b, dem, seed=seeds[b], session_id=sid, poly=regions[b])
        _wait_ready_sblp(nodes)
        # Launch production SBLP goal generators AFTER localization/Nav2 are ready!
        for b in bots:
            sid = f"{tag}_{b}_seed{seeds[b]}"
            owned[b]["sblp"] = _launch_sblp_node(sdir, b, seed=seeds[b], session_id=sid)

        nlist = [clk_node] + list(nodes.values())
        spin_all(nlist, 2.0)
        ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
        tw0 = time.monotonic()
        last_auth_w = tw0
        last_log_w = tw0
        min_pair_clr: dict[str, float] = {}
        while (time.monotonic() - tw0) < max_wall_s:
            spin_all(nlist, 0.08)
            now_w = time.monotonic()
            now_s = clk_node.get_clock().now().nanoseconds * 1e-9
            sim_el = now_s - ts0

            cur_polys = {}
            for b, n in nodes.items():
                n.resolve_pending_tf()
                with obs[b].lock:
                    gn = len(obs[b].samples)
                    gl = dict(obs[b].samples[-1]) if gn else None
                n.eval_watchdog(gl, gn)
                if gl:
                    cur_polys[b] = rot_corners(float(gl["x"]), float(gl["y"]), float(gl.get("yaw", 0.0)))
            pks = sorted(cur_polys.keys())
            for i in range(len(pks)):
                for j in range(i + 1, len(pks)):
                    k = f"{pks[i]}_{pks[j]}"
                    d = polygon_clearance_m(cur_polys[pks[i]], cur_polys[pks[j]])
                    if k not in min_pair_clr or d < min_pair_clr[k]:
                        min_pair_clr[k] = round(d, 4)

            if now_w - last_auth_w >= 5.0:
                for n in nodes.values():
                    n.sample_cmd_authority()
                last_auth_w = now_w

            if now_w - last_log_w >= 30.0:
                stat = {b: (sum(1 for e in nodes[b].sblp_events if e.get("event") == "DISPATCHED"),
                            sum(1 for e in nodes[b].sblp_events if e.get("event") in ("SUCCEEDED", "ABORTED", "CANCELED")))
                        for b in bots}
                print(f"  [{tag}] sim={sim_el:.0f}/{target_sim_s:.0f}s wall={now_w-tw0:.0f}s RTF={sim_el/max(1e-3,now_w-tw0):.3f} wps(disp,done)={stat}", flush=True)
                last_log_w = now_w

            if sim_el >= target_sim_s:
                if min_wps_per_bot is None:
                    break
                if all(sum(1 for e in nodes[b].sblp_events if e.get("event") in ("SUCCEEDED", "ABORTED", "CANCELED")) >= min_wps_per_bot for b in bots):
                    break

        sim_dur = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        wall_dur = time.monotonic() - tw0
        stop_req_map = _terminate_sblp_gracefully(nodes, clk_node)
        res = _build_session_summary(
            sdir, tag, bots, seeds, regions, nodes, obs, stop_req_map,
            sim_dur_s=sim_dur, wall_dur_s=wall_dur, min_pair_clr=min_pair_clr,
        )
        print(f"=== [{tag}] DONE sim={sim_dur:.1f}s wall={wall_dur:.1f}s RTF={res['achieved_rtf']} cov_union={res['coverage_summary']['fleet_union_fp_pct']}% clr={min_pair_clr} ===", flush=True)
        return res
    finally:
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for o in obs.values():
            o.stop()
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()


def run_group_e_faults(out_dir: Path, dem: np.ndarray) -> dict[str, Any]:
    """E1–E6: Independent SBLP term, goal cancel, corrected M12 bridge interruption+recovery, valid/invalid geofence."""
    sdir = out_dir / "E_faults"
    sdir.mkdir(parents=True, exist_ok=True)
    bots = ["alpha", "beta", "gamma"]
    seeds = {"alpha": 42, "beta": 101, "gamma": 2026}
    regions = {b: list(REGIONS_CFG[b]["box"]) for b in bots}
    clk_node = Node("t49_clk_E", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T49AsyncObserver] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    results: dict[str, Any] = {}
    try:
        for b in bots:
            sid = f"E_{b}_seed{seeds[b]}"
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T49AsyncObserver(b, sdir, seeds[b], sid, regions[b])
            owned[b] = _spawn_sblp_robot_stack(sdir, b, dem, seed=seeds[b], session_id=sid, poly=regions[b])
        _wait_ready_sblp(nodes)
        for b in bots:
            owned[b]["sblp"] = _launch_sblp_node(sdir, b, seed=seeds[b], session_id=f"E_{b}_seed{seeds[b]}")
        nlist = [clk_node] + list(nodes.values())
        spin_all(nlist, 8.0)

        # E6: Invalid polygon update on Alpha -> rejected atomically, peers untouched
        a_pv0 = nodes["alpha"].polygon_version
        nodes["alpha"].burst_pub.publish(String(data=json.dumps({"polygon_vertices": [[0, 0], [1, 0]]})))
        spin_all(nlist, 2.5)
        rej_evs = [e for e in nodes["alpha"].sblp_events if e.get("event") == "GEOFENCE_UPDATE_REJECTED"]
        results["E6_invalid_geofence_rollback"] = {
            "rejected_event_seen": len(rej_evs) > 0,
            "polygon_version_unchanged": nodes["alpha"].polygon_version == a_pv0,
        }

        # E5: Valid region update on Alpha (slightly tighter box keeping spawn inside)
        tight_a = [[-20.0, -30.0], [45.0, -30.0], [45.0, 35.0], [-20.0, 35.0]]
        nodes["alpha"].burst_pub.publish(String(data=json.dumps({"polygon_vertices": tight_a})))
        spin_all(nlist, 2.5)
        results["E5_valid_geofence_update"] = {
            "alpha_polygon_version": nodes["alpha"].polygon_version,
            "beta_polygon_version": nodes["beta"].polygon_version,
            "gamma_polygon_version": nodes["gamma"].polygon_version,
            "isolated_to_alpha": nodes["alpha"].polygon_version > a_pv0 and nodes["beta"].polygon_version == 0 and nodes["gamma"].polygon_version == 0,
        }

        # E2: Cancel Beta's active Nav2 action
        b_ev0 = len(nodes["beta"].sblp_events)
        if nodes["beta"].cancel_cli.service_is_ready():
            cf = nodes["beta"].cancel_cli.call_async(Trigger.Request())
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5.0 and not cf.done():
                spin_all(nlist, 0.05)
        spin_all(nlist, 4.0)
        b_new = nodes["beta"].sblp_events[b_ev0:]
        results["E2_beta_cancel_goal"] = {
            "cancel_requested": any(e.get("event") == "CANCEL_REQUESTED" for e in b_new),
            "new_events": [e.get("event") for e in b_new],
        }

        # E1: Terminate Gamma's SBLP session -> Alpha & Beta continue
        if nodes["gamma"].term_cli.service_is_ready():
            tf = nodes["gamma"].term_cli.call_async(Trigger.Request())
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5.0 and not tf.done():
                spin_all(nlist, 0.05)
        spin_all(nlist, 4.0)
        results["E1_gamma_sblp_terminate"] = {
            "alpha_last_imu_age_s": round(time.monotonic() - nodes["alpha"].last_imu_recv_wall, 3),
            "beta_last_imu_age_s": round(time.monotonic() - nodes["beta"].last_imu_recv_wall, 3),
            "gamma_state_terminated": any(s.get("state") in ("TERMINATING", "TERMINATED") for s in nodes["gamma"].sblp_states[-5:]),
        }

        # E3 (CORRECTED M12!): Signal ENTIRE bridge PROCESS GROUP + wait past stale threshold!
        g = nodes["gamma"]
        g.record_all_imu = True
        g.imu_recent_stamps.clear()
        spin_all(nlist, 1.0)
        last_pre_ns = g.last_imu_src_ns
        sig_clk_ns = clk_node.get_clock().now().nanoseconds
        sig_wall = time.monotonic()
        bp = owned["gamma"]["bridge"]
        # Kill entire owned process group cleanly so ros2 run wrapper cannot linger!
        cleanup_owned_group(bp.pid, bp)
        exit_wall = time.monotonic()
        exit_clk_ns = clk_node.get_clock().now().nanoseconds
        owned["gamma"].pop("bridge", None)
        # Continue spinning observers for 3.5 wall s AFTER confirmed process-group exit!
        t_st = time.monotonic()
        while time.monotonic() - t_st < 3.5:
            spin_all(nlist, 0.05)
        g.record_all_imu = False
        post_sig = [x for x in g.imu_recent_stamps if x["recv_wall_s"] >= sig_wall]
        n_queued = sum(1 for x in post_sig if x["stamp_ns"] <= last_pre_ns)
        n_during = sum(1 for x in post_sig if x["stamp_ns"] > last_pre_ns and x["recv_wall_s"] <= exit_wall)
        n_after = sum(1 for x in post_sig if x["recv_wall_s"] > exit_wall)
        stale_age = time.monotonic() - g.last_imu_recv_wall
        stale_detected = stale_age > 2.0
        ab_live = {b: (time.monotonic() - nodes[b].last_imu_recv_wall) < 1.5 for b in ("alpha", "beta")}
        results["E3_gamma_bridge_interrupt"] = {
            "last_pre_kill_imu_ns": last_pre_ns, "sig_send_clk_ns": sig_clk_ns,
            "bridge_exit_clk_ns": exit_clk_ns, "teardown_wall_s": round(exit_wall - sig_wall, 4),
            "post_signal_callbacks": len(post_sig), "queued_pre_kill": n_queued,
            "produced_during_teardown": n_during, "received_after_exit": n_after,
            "post_wait_imu_age_s": round(stale_age, 3), "stale_detected": stale_detected,
            "alpha_beta_remained_live": ab_live,
            "verified_interruption": bool(stale_detected and n_after == 0 and all(ab_live.values())),
        }

        # E4: Cleanly restore Gamma & verify zero duplicate IMU / cmd_vel publishers
        _stop_robot("gamma", owned.pop("gamma"))
        nodes["gamma"].reset_for_respawn(2026, "E_gamma_restored_seed2026")
        owned["gamma"] = _spawn_sblp_robot_stack(sdir, "gamma", dem, seed=2026, session_id="E_gamma_restored_seed2026", poly=regions["gamma"])
        _wait_ready_sblp(nodes)
        owned["gamma"]["sblp"] = _launch_sblp_node(sdir, "gamma", seed=2026, session_id="E_gamma_restored_seed2026")
        spin_all(nlist, 2.0)
        imu_pubs = {b: len(nodes[b].get_publishers_info_by_topic(f"/{b}/imu")) for b in bots}
        cmd_pubs = {b: len(nodes[b].get_publishers_info_by_topic(f"/{b}/cmd_vel")) for b in bots}
        results["E4_gamma_restore"] = {
            "gamma_imu_fresh": (time.monotonic() - nodes["gamma"].last_imu_recv_wall) < 1.5,
            "imu_pubs": imu_pubs, "cmd_pubs": cmd_pubs,
            "recovery_clean": bool((time.monotonic() - nodes["gamma"].last_imu_recv_wall) < 1.5 and all(v == 1 for v in imu_pubs.values()) and all(v == 1 for v in cmd_pubs.values())),
        }

        stop_req = _terminate_sblp_gracefully(nodes, clk_node)
        (sdir / "fault_results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"  GROUP E RESULTS: {json.dumps(results)}", flush=True)
        return _build_session_summary(
            sdir, "E_faults", bots, seeds, regions, nodes, obs, stop_req,
            sim_dur_s=0.0, wall_dur_s=0.0, min_pair_clr={},
            extra={"fault_interruption": results["E3_gamma_bridge_interrupt"], "group_e": results},
        )
    finally:
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for o in obs.values():
            o.stop()
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["group_a", "group_b", "group_c", "group_d", "group_e"], required=True)
    ap.add_argument("--sim-s", type=float, default=None)
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T49_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {"mode": args.mode, "code_commit": commit, "run_id": out_dir.name}
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "group_a":
            dur = args.sim_s or 180.0
            payload["sessions"] = [
                run_async_session(out_dir, "A1_alpha_s42", ["alpha"], {"alpha": 42}, dem, target_sim_s=dur, min_wps_per_bot=3),
                run_async_session(out_dir, "A2_alpha_s101", ["alpha"], {"alpha": 101}, dem, target_sim_s=dur, min_wps_per_bot=3),
                run_async_session(out_dir, "A3_alpha_s777", ["alpha"], {"alpha": 777}, dem, target_sim_s=dur, min_wps_per_bot=3),
            ]
        elif args.mode == "group_b":
            dur = args.sim_s or 240.0
            payload["sessions"] = [
                run_async_session(out_dir, "B1_ab_42_101", ["alpha", "beta"], {"alpha": 42, "beta": 101}, dem, target_sim_s=dur),
                run_async_session(out_dir, "B2_ab_2026_777", ["alpha", "beta"], {"alpha": 2026, "beta": 777}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_c":
            dur = args.sim_s or 360.0
            payload["sessions"] = [
                run_async_session(out_dir, "C1_42_101_2026", ["alpha", "beta", "gamma"], {"alpha": 42, "beta": 101, "gamma": 2026}, dem, target_sim_s=dur),
                run_async_session(out_dir, "C2_101_2026_42", ["alpha", "beta", "gamma"], {"alpha": 101, "beta": 2026, "gamma": 42}, dem, target_sim_s=dur),
                run_async_session(out_dir, "C3_2026_42_101", ["alpha", "beta", "gamma"], {"alpha": 2026, "beta": 42, "gamma": 101}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_d":
            dur = args.sim_s or 600.0
            payload["sessions"] = [
                run_async_session(out_dir, "D1_ext_7_777_31415", ["alpha", "beta", "gamma"], {"alpha": 7, "beta": 777, "gamma": 31415}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_e":
            payload["sessions"] = [run_group_e_faults(out_dir, dem)]
    finally:
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 49 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
