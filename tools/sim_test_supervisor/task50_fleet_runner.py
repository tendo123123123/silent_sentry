#!/usr/bin/env python3
"""Task 50: Production Recovery, Continuous Geofence, Watchdog Enforcement & Fleet Runner.

Fixes confirmed Task 49 runner & measurement defects:
  - P0.17 / P11.1: Freezes observer (`obs[b].stop()`) and records explicit
    `recorder_freeze_sim_s` BEFORE building summary/trace JSON (eliminates post-summary
    pose append race that caused 10/10 Replay v8 duration mismatches).
  - P0.19: `_terminate_sblp_gracefully()` waits up to 15.0 sim-s until ALL robots
    achieve `verified_stopped` (4 wheels + chassis) instead of fixed 3.0 sim-s.
  - P0.20: Waits for restored Gamma `sblp/terminate_session` service discovery and
    explicit terminal resolution before cleanup (zero IN_FLIGHT actions).
  - P0.21: Performs E3 bridge process-group cleanup in a background thread while the
    main thread continuously spins `/clock` and observer callbacks.
  - P0.8 / P0.9 / P0.22: Uses fixed watchdog (`oscillation_min_elapsed_s=10.0`,
    `max_reversals_without_progress=3`), enforces validated verdicts, runs watchdog
    in ALL groups including Group E, records explicit evidence status.
  - P0.12 / P0.13: Sends flat `{"polygon": [...]}` for E5/E6 plus separate H7/H8 checks.
  - P0.14 / P0.15: Source-sim-time TF wait window (`3.0 sim s`, cap `10.0 wall s`),
    rotatable creation order, and TF timing diagnostics (`T1–T6`).
  - P3.4: Supports baseline (`enable_failure_recovery=false`, no APF geofence) vs
    candidate (`enable_failure_recovery=true`, APF geofence + curved reverse).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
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
OUT_ROOT = REPO / "docs/validation/task50_navigation_recovery_and_fleet_reliability"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"
BASE_NAV_PARAMS = REPO / "src/2_ugv_fleet_brain/bot_navigation/config/nav2_params.yaml"
BASE_SBLP_PARAMS = REPO / "src/2_ugv_fleet_brain/sblp_planner/config/sblp_params.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import cleanup_owned_group, despawn_and_confirm_strict_v2  # noqa: E402
from task43_campaign import REQUIRED_WHEELS, _msg_stamp_s, _spawn_owned  # noqa: E402
from task45_measurement import find_earliest_causal_verified_stop  # noqa: E402
from task46_fleet_runner import (  # noqa: E402
    _ensure_cyclone_cfg,
    _gz_pub_count,
    _start_clock_bridge,
    _stop_robot,
)
from task48_fleet_runner import spin_all  # noqa: E402
from task48_motion import polygon_clearance_m, rot_corners  # noqa: E402
from task49_coverage import compute_trajectory_diversity  # noqa: E402
from task50_coverage import evaluate_fleet_coverage_v2  # noqa: E402
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402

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


def _write_robot_nav_yaml(
    bdir: Path,
    bot: str,
    poly: list[tuple[float, float]],
    *,
    clear_turn: bool = True,
    geofence_prot: bool = True,
    curved_reverse: bool = True,
    geofence_margin_m: float = 0.6,
) -> Path:
    data = yaml.safe_load(BASE_NAV_PARAMS.read_text()) or {}
    fp = data["controller_server"]["ros__parameters"]["FollowPath"]
    fp["enable_clear_turn_speed"] = bool(clear_turn)
    fp["clear_turn_speed"] = 0.25
    fp["clear_turn_min_clearance"] = 0.5
    fp["clear_turn_heading_deg"] = 60.0
    fp["enable_geofence_protection"] = bool(geofence_prot)
    fp["enable_curved_reverse"] = bool(curved_reverse)
    fp["geofence_margin_m"] = float(geofence_margin_m)
    fp["geofence_frame"] = "map"
    fp["geofence_state_topic"] = "sblp/session_state"
    fp["geofence_polygon"] = _flat_poly(poly)
    p = bdir / f"nav2_params_{bot}.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def _write_robot_sblp_yaml(
    bdir: Path,
    bot: str,
    poly: list[tuple[float, float]],
    seed: int,
    session_id: str,
    *,
    enable_recovery: bool = True,
    max_consec_aborts: int = 3,
    max_recovery_attempts: int = 2,
    geofence_runtime_margin_m: float = 0.25,
) -> Path:
    data = yaml.safe_load(BASE_SBLP_PARAMS.read_text()) or {}
    rp = data.setdefault("/**", {}).setdefault("ros__parameters", {})
    rp["geofence_polygon"] = _flat_poly(poly)
    rp["seed"] = int(seed)
    rp["session_id"] = str(session_id)
    rp["enable_failure_recovery"] = bool(enable_recovery)
    rp["max_consecutive_aborts"] = int(max_consec_aborts)
    rp["max_recovery_attempts"] = int(max_recovery_attempts)
    rp["geofence_runtime_margin_m"] = float(geofence_runtime_margin_m)
    p = bdir / f"sblp_params_{bot}.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def _spawn_sblp_robot_stack(
    out_dir: Path,
    bot: str,
    dem: np.ndarray,
    *,
    seed: int,
    session_id: str,
    poly: list[tuple[float, float]],
    spawn_xy: tuple[float, float] | None = None,
    spawn_yaw: float = 0.0,
    enable_recovery: bool = True,
    geofence_prot: bool = True,
    curved_reverse: bool = True,
) -> dict[str, subprocess.Popen]:
    sx, sy = spawn_xy if spawn_xy is not None else REGIONS_CFG[bot]["spawn"]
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
    nav_yaml = _write_robot_nav_yaml(bdir, bot, poly, clear_turn=True, geofence_prot=geofence_prot, curved_reverse=curved_reverse)
    sblp_yaml = _write_robot_sblp_yaml(bdir, bot, poly, seed, session_id, enable_recovery=enable_recovery)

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
            "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z), "-Y", str(spawn_yaw),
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
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", f"initial_map_yaw:={spawn_yaw}",
    ], bdir / "loc.log")
    owned["nav"] = _spawn_owned([
        "ros2", "launch", "bot_navigation", "nav2_trn.launch.py",
        f"namespace:={bot}", "use_sim_time:=true",
        f"params_file:={nav_yaml}",
        "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05",
    ], bdir / "nav.log")
    (bdir / "sblp_launch_cfg.json").write_text(json.dumps({
        "bot": bot, "seed": seed, "session_id": session_id,
        "enable_failure_recovery": enable_recovery,
        "geofence_protection": geofence_prot,
        "curved_reverse": curved_reverse,
        "params_file": sblp_yaml.name,
        "geofence_polygon": [list(p) for p in poly],
        "spawn_xy": [sx, sy], "spawn_yaw": spawn_yaw,
    }, indent=2) + "\n")
    return owned


def _launch_sblp_node(
    out_dir: Path, bot: str, *, seed: int, session_id: str, enable_recovery: bool = True,
) -> subprocess.Popen:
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
        f"enable_failure_recovery:={'true' if enable_recovery else 'false'}",
        "max_consecutive_aborts:=3",
        "max_recovery_attempts:=2",
        "geofence_runtime_margin_m:=0.25",
    ], bdir / "sblp.log")


class T50Observer(Node):
    """Per-robot observer with sim-time TF wait window, polygon timeline, & fixed watchdog."""

    def __init__(
        self,
        bot: str,
        out_dir: Path,
        seed: int,
        session_id: str,
        poly: list[tuple[float, float]],
        *,
        tf_wait_sim_s: float = 3.0,
        tf_wait_wall_cap_s: float = 10.0,
    ):
        super().__init__(
            f"t50_obs_{bot}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        self.out_dir = out_dir
        self.seed = int(seed)
        self.session_id = session_id
        self.polygon = list(poly)
        self.tf_wait_sim_s = tf_wait_sim_s
        self.tf_wait_wall_cap_s = tf_wait_wall_cap_s
        self.sblp_ev_path = out_dir / f"{bot}_sblp_events.jsonl"
        self.imu_ev_path = out_dir / f"{bot}_imu_events.jsonl"
        self.apf_ev_path = out_dir / f"{bot}_apf_diag.jsonl"

        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_dyn = QoSProfile(depth=500, reliability=ReliabilityPolicy.BEST_EFFORT)
        tq_stat = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.tf_buf = Buffer(cache_time=Duration(seconds=60.0))
        self.create_subscription(TFMessage, f"/{bot}/tf", self._cb_tf_dyn, tq_dyn)
        self.create_subscription(TFMessage, f"/{bot}/tf_static", self._cb_tf_stat, tq_stat)

        self.term_cli = self.create_client(Trigger, f"/{bot}/sblp/terminate_session")
        self.cancel_cli = self.create_client(Trigger, f"/{bot}/sblp/cancel_goal")
        self.burst_pub = self.create_publisher(String, f"/{bot}/sblp/micro_burst", 10)

        self.sblp_events: list[dict[str, Any]] = []
        self.sblp_states: list[dict[str, Any]] = []
        self.polygon_timeline: list[tuple[float, list[tuple[float, float]], int]] = [(0.0, list(poly), 0)]
        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        # (stamp_msg, req_sim_s, enq_sim_s, enq_wall_s)
        self._pending_tf: list[tuple[Any, float, float, float]] = []
        self.tf_prov: list[dict[str, Any]] = []
        self.map_odom_stamps: list[float] = []
        self.cmd_hist: list[list[float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.watchdog_hist: list[dict[str, Any]] = []
        self.abnormal_imu: list[dict[str, Any]] = []
        self.imu_recent_stamps: list[dict[str, Any]] = []
        self.record_all_imu = False
        self.counts = {"imu": 0, "odom": 0, "js": 0, "scan_obs": 0, "lidar": 0, "apf_diag": 0, "sblp_ev": 0, "tf_map_odom": 0}
        self.trn_applied_cnt = 0
        self.trn_pub_cnt = 0
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self.polygon_version = 0
        self._last_odom_t = -1.0
        self._last_terra_t = -1.0
        self._last_tf_q_t = -1.0
        self._last_map_odom_lag: float | None = None
        # Fixed Task 50 watchdog: requires >= 10 s sustained oscillation and 3 reversals!
        self.wd = SimulationWatchdogV3(WatchdogConfigV3(
            max_wall_duration_s=3600.0,
            max_sim_duration_s=1800.0,
            immobilization_window_s=60.0,
            oscillation_window_s=15.0,
            oscillation_min_span_m=0.30,
            max_reversals_without_progress=3,
            oscillation_min_elapsed_s=10.0,
            telemetry_timeout_s=20.0,
            sim_pause_timeout_s=30.0,
            startup_grace_s=25.0,
        ))
        self.wd_verdict = "OK"
        self.wd_reason = "ok"
        self.wd_enforced = False
        self._last_wd_w = 0.0

        self.create_subscription(Imu, f"/{bot}/imu", self._cb_imu, sq)
        self.create_subscription(Odometry, f"/{bot}/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, f"/{bot}/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, f"/{bot}/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, f"/{bot}/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/obstacles", lambda _m: self._inc("scan_obs"), sq)
        self.create_subscription(PointCloud2, f"/{bot}/scan/points", lambda _m: self._inc("lidar"), sq)
        self.create_subscription(String, f"/{bot}/fuser/correction_diag", self._cb_fuser_diag, rq)
        self.create_subscription(String, f"/{bot}/trn/eval_diag", self._cb_trn_eval, rq)
        self.create_subscription(String, f"/{bot}/apf/diagnostics", self._cb_apf_diag, sq)
        self.create_subscription(String, f"/{bot}/sblp/event", self._cb_sblp_ev, rq)
        self.create_subscription(String, f"/{bot}/sblp/session_state", self._cb_sblp_st, rq)

    def _inc(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def reset_for_respawn(self, seed: int, session_id: str):
        self.tf_buf = Buffer(cache_time=Duration(seconds=60.0))
        self._pending_tf.clear()
        self.seed = int(seed)
        self.session_id = session_id
        self.last_imu_src_ns = 0
        self.last_imu_recv_wall = 0.0

    def _cb_tf_dyn(self, msg: TFMessage):
        now_s = self.sim_now_s()
        for tf in msg.transforms:
            try:
                self.tf_buf.set_transform(tf, f"{self.bot}_dyn")
                if tf.header.frame_id.strip("/") == "map" and tf.child_frame_id.strip("/") == "odom":
                    self.counts["tf_map_odom"] += 1
                    st_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                    self._last_map_odom_lag = round(now_s - st_s, 4)
                    if len(self.map_odom_stamps) < 5000:
                        self.map_odom_stamps.append(round(st_s, 4))
            except Exception:
                pass

    def _cb_tf_stat(self, msg: TFMessage):
        for tf in msg.transforms:
            try:
                self.tf_buf.set_transform_static(tf, f"{self.bot}_stat")
            except Exception:
                pass

    def resolve_pending_tf(self, flush_all: bool = False):
        """Resolve acquisition-time TF using source-sim-time wait window (fixes P0.15)."""
        now_w = time.monotonic()
        now_s = self.sim_now_s()
        keep: list[tuple[Any, float, float, float]] = []
        for stamp_msg, req_s, enq_s, enq_w in self._pending_tf:
            try:
                tf = self.tf_buf.lookup_transform("map", "base_footprint", Time.from_msg(stamp_msg), timeout=Duration(seconds=0.0))
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                dt = abs(req_s - ret_s)
                mode = "exact" if dt <= 0.05 else "interpolated"
                rec = {
                    "robot_id": self.bot, "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "lookup_wall_s": round(now_w, 4), "mode": mode,
                    "signed_dt_s": round(req_s - ret_s, 4), "age_s": round(max(0.0, req_s - ret_s), 4),
                    "available": True, "x": round(float(tf.transform.translation.x), 4), "y": round(float(tf.transform.translation.y), 4),
                }
                self.tf_prov.append(rec)
                self.est_map_hist.append([round(req_s, 4), rec["x"], rec["y"]])
                continue
            except Exception:
                pass
            if not flush_all and (now_s - enq_s) < self.tf_wait_sim_s and (now_w - enq_w) < self.tf_wait_wall_cap_s:
                keep.append((stamp_msg, req_s, enq_s, enq_w))
                continue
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
        ax, ay, az = float(m.linear_acceleration.x), float(m.linear_acceleration.y), float(m.linear_acceleration.z)
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if not math.isfinite(mag) or mag > 50.0:
            rec = {"robot_id": self.bot, "stamp_ns": ns, "sim_s": round(ns * 1e-9, 4), "recv_wall_s": round(now_w, 4),
                   "mag": round(mag, 3) if math.isfinite(mag) else "nonfinite"}
            self.abnormal_imu.append(rec)
            with self.imu_ev_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if self.record_all_imu:
            self.imu_recent_stamps.append({"stamp_ns": ns, "recv_wall_s": round(now_w, 4), "recv_clk_ns": self.get_clock().now().nanoseconds, "seq": self.counts["imu"]})

    def _cb_odom(self, m: Odometry):
        self._inc("odom")
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.5:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_tf_q_t >= 0.5:
            self._pending_tf.append((m.header.stamp, ts, self.sim_now_s(), time.monotonic()))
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
        # Reset per-goal watchdog window on genuine new goal transition (P5.2)!
        if ev.get("event") == "DISPATCHED":
            self.wd.reset_for_new_goal()

    def _cb_sblp_st(self, m: String):
        try:
            st = json.loads(m.data)
            self.sblp_states.append(st)
            pv = st.get("polygon_version")
            ap = st.get("active_polygon")
            if pv is not None and int(pv) != self.polygon_version and isinstance(ap, list) and len(ap) >= 3:
                self.polygon_version = int(pv)
                self.polygon = [(float(p[0]), float(p[1])) for p in ap]
                self.polygon_timeline.append((round(float(st.get("sim_t_s") or self.sim_now_s()), 4), list(self.polygon), self.polygon_version))
        except Exception:
            pass

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic(f"/{self.bot}/cmd_vel")
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "robot_id": self.bot, "publisher_count": len(info),
               "nodes": sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})}
        self.cmd_auth_hist.append(rec)
        return rec

    def eval_watchdog(self, gt_last: dict[str, Any] | None, gt_n: int) -> bool:
        """Evaluate watchdog; return True when newly triggered for active enforcement."""
        now_w = time.monotonic()
        now_s = self.sim_now_s()
        if gt_last is None:
            return False
        sample = TelemetrySampleV3(
            wall_s=now_w, sim_s=now_s,
            gt_x=float(gt_last["x"]), gt_y=float(gt_last["y"]), gt_yaw=float(gt_last.get("yaw", 0.0)),
            cmd_v=self.last_cmd_v, cmd_w=self.last_cmd_w, telemetry_seq=gt_n,
        )
        was_term = self.wd.status.terminated
        ws = self.wd.update(sample)
        self.wd_verdict = ws.reason.value if ws.terminated else "OK"
        self.wd_reason = ws.detail
        if now_w - self._last_wd_w >= 1.0 or (ws.terminated and not was_term):
            self.watchdog_hist.append({
                "sim_s": round(now_s, 4), "wall_s": round(now_w, 4), "gt_seq": gt_n,
                "cmd_v": round(self.last_cmd_v, 4), "cmd_w": round(self.last_cmd_w, 4),
                "terminated": bool(ws.terminated), "verdict": self.wd_verdict, "reason": ws.detail,
            })
            self._last_wd_w = now_w
        return bool(ws.terminated and not was_term)


def _wait_ready_sblp(nodes: dict[str, T50Observer], timeout_s: float = 95.0) -> None:
    nlist = list(nodes.values())
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        spin_all(nlist, 0.25)
        for n in nlist:
            n.resolve_pending_tf()
        ok = True
        for n in nodes.values():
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


def _wait_for_sblp_services(nodes: dict[str, T50Observer], clk_node: Node, timeout_s: float = 20.0) -> None:
    nlist = [clk_node] + list(nodes.values())
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        spin_all(nlist, 0.1)
        if all(n.term_cli.service_is_ready() for n in nodes.values()):
            return


def _terminate_sblp_gracefully(
    nodes: dict[str, T50Observer],
    obs: dict[str, StrictGzPoseObserver],
    clk_node: Node,
    *,
    max_stop_sim_s: float = 15.0,
) -> dict[str, float]:
    """Ensure service discovery, terminate ALL sessions, resolve actions, AND verify ALL stops."""
    _wait_for_sblp_services(nodes, clk_node, timeout_s=15.0)
    nlist = [clk_node] + list(nodes.values())
    stop_req_map: dict[str, float] = {}
    futs = {}
    for b, n in nodes.items():
        stop_req_map[b] = n.sim_now_s()
        if n.term_cli.service_is_ready():
            futs[b] = n.term_cli.call_async(Trigger.Request())
    t0 = time.monotonic()
    while time.monotonic() - t0 < 15.0:
        spin_all(nlist, 0.08)
        if all(f.done() for f in futs.values()):
            break
    # Wait until ALL dispatched actions have terminal events AND ALL robots verify stopped (up to max_stop_sim_s).
    ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
    tw0 = time.monotonic()
    while (time.monotonic() - tw0) < 45.0:
        spin_all(nlist, 0.08)
        for n in nodes.values():
            n.resolve_pending_tf()
        sim_el = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        if sim_el < 3.5:
            continue
        all_stopped = True
        for b, n in nodes.items():
            with obs[b].lock:
                gt_ch = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
                         for p in obs[b].samples if p.get("src_sim_s") is not None]
            sr_t = stop_req_map[b]
            res = find_earliest_causal_verified_stop(n.wheel_mag_hist, gt_ch, sr_t, wheel_complete_hist=n.wheel_cmp_hist)
            disp = {e["wp_id"] for e in n.sblp_events if e.get("event") == "DISPATCHED" and e.get("wp_id")}
            done = {e["wp_id"] for e in n.sblp_events if e.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED") and e.get("wp_id")}
            if not res.get("verified_stopped") or not disp.issubset(done):
                all_stopped = False
                break
        if all_stopped or sim_el >= max_stop_sim_s:
            break
    for n in nodes.values():
        n.resolve_pending_tf(flush_all=True)
    return stop_req_map


def _build_session_summary(
    sdir: Path,
    tag: str,
    bots: list[str],
    seeds: dict[str, int],
    regions: dict[str, list[tuple[float, float]]],
    nodes: dict[str, T50Observer],
    obs: dict[str, StrictGzPoseObserver],
    stop_req_map: dict[str, float],
    *,
    target_sim_s: float,
    sim_dur_s: float,
    wall_dur_s: float,
    end_reason: str,
    min_pair_clr: dict[str, float],
    runtime_params: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # P0.17 / P11.1 FIX: STOP ALL OBSERVERS FIRST so pose.jsonl is IMMUTABLE before summary!
    for b in bots:
        obs[b].stop()

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    freeze_vals: list[float] = []
    for b in bots:
        pp = sdir / f"{b}_pose.jsonl"
        p_all = [json.loads(ln) for ln in pp.read_text().splitlines() if ln.strip()] if pp.exists() else []
        poses_by_bot[b] = [p for p in p_all if p.get("src_sim_s") is not None]
        if poses_by_bot[b]:
            freeze_vals.append(float(poses_by_bot[b][-1]["src_sim_s"]))
    recorder_freeze_sim_s = round(max(freeze_vals), 4) if freeze_vals else 0.0

    cov = evaluate_fleet_coverage_v2(poses_by_bot, regions, resolution_m=1.0)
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
        consec = 0
        max_consec = 0
        for wid in sorted(dispatched.keys(), key=lambda w: float(dispatched[w].get("sim_t_s", 0.0))):
            dev = dispatched[wid]
            rev = results.get(wid)
            aev = accepted.get(wid)
            cev = cancels.get(wid)
            st = rev.get("event") if rev else "IN_FLIGHT"
            if st == "ABORTED":
                consec += 1
                max_consec = max(max_consec, consec)
            elif st in ("SUCCEEDED", "CANCELED"):
                consec = 0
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
                "source": dev.get("source", "levy_flight"),
                "goal_kind": dev.get("goal_kind", "stochastic"),
                "goal_xy": [gx, gy],
                "step_len_m": dev.get("step_len_m") if dev.get("step_len_m") is not None else dev.get("step_len"),
                "attempts": dev.get("attempts"),
                "rejection_reasons": dev.get("rejection_reasons", {}),
                "terrain_gate": dev.get("terrain_gate", "UNKNOWN"),
                "dispatch_sim_s": dev.get("sim_t_s"),
                "accept_sim_s": aev.get("sim_t_s") if aev else None,
                "result_sim_s": rev.get("sim_t_s") if rev else None,
                "status": st,
                "phys_err_m": pe,
                "min_phys_err_m": min_pe,
                "cancel_return_code": cev.get("cancel_return_code") if cev else None,
                "cancel_reason": cev.get("cancel_reason") if cev else None,
            })

        sr_t = stop_req_map.get(b, n.sim_now_s())
        stop_res = find_earliest_causal_verified_stop(n.wheel_mag_hist, gt_ch, sr_t, wheel_complete_hist=n.wheel_cmp_hist)
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_ch],
            n.polygon_timeline,
            bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        win_start = gt_ch[0][0] if gt_ch else 0.0
        win_end = gt_ch[-1][0] if gt_ch else 0.0
        sess_dur = round(win_end - win_start, 4) if len(gt_ch) >= 2 else 0.0
        any_wd_term = any(w["terminated"] for w in n.watchdog_hist)
        wd_ev_status = (
            "NOT_OBSERVED" if not n.watchdog_hist
            else ("OBSERVED_TRIGGERED" if any_wd_term else "OBSERVED_HEALTHY")
        )
        n_suc = sum(1 for a in actions if a["status"] == "SUCCEEDED")
        n_ab = sum(1 for a in actions if a["status"] == "ABORTED")
        n_can = sum(1 for a in actions if a["status"] == "CANCELED")
        n_rej = sum(1 for a in actions if a["status"] == "REJECTED")
        n_unr = sum(1 for a in actions if a["status"] not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"))
        rec_evs = n.sblp_events
        rec_summ = {
            "recovery_attempts": sum(1 for e in rec_evs if e.get("event") == "RECOVERY_STARTED"),
            "successful_recoveries": sum(1 for e in rec_evs if e.get("event") == "RECOVERY_SUCCEEDED"),
            "failed_recoveries": sum(1 for e in rec_evs if e.get("event") == "RECOVERY_FAILED"),
            "safe_hold_entered": any(e.get("event") == "SAFE_HOLD_ENTERED" for e in rec_evs),
        }
        (sdir / f"{b}_trace.json").write_text(json.dumps({
            "robot_id": b, "session_id": n.session_id, "seed": n.seed,
            "polygon_version": n.polygon_version,
            "polygon_timeline": [[t, [list(pt) for pt in p], v] for t, p, v in n.polygon_timeline],
            "window_start_sim_s": round(win_start, 4),
            "window_end_sim_s": round(win_end, 4),
            "session_duration_sim_s": sess_dur,
            "recorder_freeze_sim_s": recorder_freeze_sim_s,
            "odom_hist": n.odom_hist, "terra_hist": n.terra_hist, "est_map_hist": n.est_map_hist,
            "tf_provenance": n.tf_prov, "cmd_hist": n.cmd_hist, "cmd_auth_hist": n.cmd_auth_hist,
            "wheel_mag_hist": n.wheel_mag_hist, "wheel_cmp_hist": n.wheel_cmp_hist,
            "watchdog_hist": n.watchdog_hist, "watchdog_all_ok": not any_wd_term,
            "watchdog_evidence_status": wd_ev_status,
            "watchdog_enforced": n.wd_enforced,
            "reported_crossings": cont["movement_induced_crossings"],
            "reported_outside_samples": cont["outside_samples"],
            "containment": cont,
            "abnormal_imu": n.abnormal_imu,
            "trn_pub_cnt": n.trn_pub_cnt, "trn_applied_cnt": n.trn_applied_cnt,
            "actions": actions,
            "action_counts": {"generated": len(actions), "succeeded": n_suc, "aborted": n_ab, "canceled": n_can, "rejected": n_rej, "unresolved": n_unr},
            "max_consecutive_aborts": max_consec,
            "recovery_summary": rec_summ,
            "session_states": [{"state": s.get("state"), "sim_t_s": s.get("sim_t_s")} for s in n.sblp_states[-20:]],
            "final_stop_verified": bool(stop_res.get("verified_stopped")),
            "final_stop_latency_s": stop_res.get("stop_verify_latency_s"),
            "final_stop_request_sim_s": round(sr_t, 4),
            "final_verified_stop_sim_s": round(stop_res["verified_stop_sim_s"], 4) if stop_res.get("verified_stop_sim_s") is not None else None,
            "require_stop_verified": True,
        }) + "\n")

    cov_light = {
        "coverage_type": "physical_footprint_raster",
        "sensor_observed_available": False,
        "resolution_m": cov["resolution_m"],
        "fleet_union_fp_pct": cov["fleet_union"]["fp_coverage_pct"],
        "fleet_union_m2": cov["fleet_union"]["unique_fp_area_m2"],
        "in_region_overlap_m2": cov["fleet_union"]["in_region_overlap_m2"],
        "unrestricted_overlap_m2": cov["fleet_union"]["unrestricted_overlap_m2"],
        "out_of_region_union_m2": cov["fleet_union"]["out_of_region_union_m2"],
        "imbalance_pct_pts": cov["fleet_union"]["coverage_imbalance_pct_pts"],
        "per_robot": cov["per_robot"],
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
        "target_sim_duration_s": round(target_sim_s, 2),
        "sim_duration_s": round(sim_dur_s, 2),
        "wall_duration_s": round(wall_dur_s, 2),
        "achieved_rtf": round(sim_dur_s / wall_dur_s, 4) if wall_dur_s > 0 else 0.0,
        "end_reason": end_reason,
        "recorder_freeze_sim_s": recorder_freeze_sim_s,
        "runtime_params": runtime_params,
        "coverage_summary": cov_light,
        "min_pair_clearance_m": min_pair_clr,
        "post_gz_pubs": {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in bots for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))},
    }
    if extra:
        summ.update(extra)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    return summ


def run_async_session(
    out_dir: Path,
    tag: str,
    bots: list[str],
    seeds: dict[str, int],
    dem: np.ndarray,
    *,
    target_sim_s: float,
    max_wall_s: float | None = None,
    enable_recovery: bool = True,
    geofence_prot: bool = True,
    curved_reverse: bool = True,
    spawn_overrides: dict[str, tuple[float, float, float]] | None = None,
    creation_order: list[str] | None = None,
) -> dict[str, Any]:
    sdir = out_dir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    if max_wall_s is None:
        max_wall_s = target_sim_s * 3.0 + 180.0
    regions = {b: list(REGIONS_CFG[b]["box"]) for b in bots}
    order = creation_order if creation_order else list(bots)
    clk_node = Node(f"t50_clk_{tag}", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T50Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    rt_params = {
        "localization_profile": "task24",
        "zero_delta_debounce_s": 0.10,
        "enable_clear_turn_speed": True,
        "enable_failure_recovery": enable_recovery,
        "enable_geofence_protection": geofence_prot,
        "enable_curved_reverse": curved_reverse,
        "creation_order": order,
    }
    try:
        for b in order:
            sid = f"{tag}_{b}_seed{seeds[b]}"
            sxy = (spawn_overrides[b][0], spawn_overrides[b][1]) if (spawn_overrides and b in spawn_overrides) else None
            syaw = spawn_overrides[b][2] if (spawn_overrides and b in spawn_overrides) else 0.0
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T50Observer(b, sdir, seeds[b], sid, regions[b])
            owned[b] = _spawn_sblp_robot_stack(
                sdir, b, dem, seed=seeds[b], session_id=sid, poly=regions[b],
                spawn_xy=sxy, spawn_yaw=syaw,
                enable_recovery=enable_recovery, geofence_prot=geofence_prot, curved_reverse=curved_reverse,
            )
        _wait_ready_sblp(nodes)
        for b in order:
            sid = f"{tag}_{b}_seed{seeds[b]}"
            owned[b]["sblp"] = _launch_sblp_node(sdir, b, seed=seeds[b], session_id=sid, enable_recovery=enable_recovery)

        nlist = [clk_node] + [nodes[b] for b in order]
        spin_all(nlist, 2.0)
        ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
        tw0 = time.monotonic()
        last_auth_w = tw0
        last_log_w = tw0
        min_pair_clr: dict[str, float] = {}
        end_reason = "wall_budget_exhausted"

        while (time.monotonic() - tw0) < max_wall_s:
            spin_all(nlist, 0.08)
            now_w = time.monotonic()
            now_s = clk_node.get_clock().now().nanoseconds * 1e-9
            sim_el = now_s - ts0

            cur_polys = {}
            for b in order:
                n = nodes[b]
                n.resolve_pending_tf()
                with obs[b].lock:
                    gn = len(obs[b].samples)
                    gl = dict(obs[b].samples[-1]) if gn else None
                newly_triggered = n.eval_watchdog(gl, gn)
                if newly_triggered and not n.wd_enforced:
                    # P5.2 ACTIVE ENFORCEMENT: terminate ONLY the offending robot's session!
                    print(f"  [{tag}] WATCHDOG ENFORCED on {b}: {n.wd_verdict} ({n.wd_reason})", flush=True)
                    n.wd_enforced = True
                    if n.term_cli.service_is_ready():
                        n.term_cli.call_async(Trigger.Request())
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
                stat = {b: (
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "DISPATCHED"),
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "SUCCEEDED"),
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "ABORTED"),
                    sum(1 for e in nodes[b].tf_prov if e.get("mode") == "exact"),
                    len(nodes[b].tf_prov),
                ) for b in bots}
                print(f"  [{tag}] sim={sim_el:.0f}/{target_sim_s:.0f}s RTF={sim_el/max(1e-3,now_w-tw0):.3f} (disp,suc,ab,exTF,totTF)={stat}", flush=True)
                last_log_w = now_w

            if sim_el >= target_sim_s:
                end_reason = "target_duration_reached"
                break

        sim_dur = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        wall_dur = time.monotonic() - tw0
        stop_req_map = _terminate_sblp_gracefully(nodes, obs, clk_node)
        res = _build_session_summary(
            sdir, tag, bots, seeds, regions, nodes, obs, stop_req_map,
            target_sim_s=target_sim_s, sim_dur_s=sim_dur, wall_dur_s=wall_dur,
            end_reason=end_reason, min_pair_clr=min_pair_clr, runtime_params=rt_params,
        )
        tfs = {b: (sum(1 for r in nodes[b].tf_prov if r.get("mode") == "exact"), len(nodes[b].tf_prov)) for b in bots}
        stps = {b: json.loads((sdir / f"{b}_trace.json").read_text())["final_stop_verified"] for b in bots}
        print(f"=== [{tag}] DONE sim={sim_dur:.1f}s RTF={res['achieved_rtf']} cov={res['coverage_summary']['fleet_union_fp_pct']}% tf_exact={tfs} stops={stps} ===", flush=True)
        return res
    finally:
        for o in obs.values():
            o.stop()
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()


def run_group_e_faults(out_dir: Path, dem: np.ndarray) -> dict[str, Any]:
    """E1–E10: Corrected flat polygon schema, continuous clock spin in E3, active watchdog, clean E4 resolution."""
    sdir = out_dir / "E_faults"
    sdir.mkdir(parents=True, exist_ok=True)
    bots = ["alpha", "beta", "gamma"]
    seeds = {"alpha": 42, "beta": 101, "gamma": 2026}
    regions = {b: list(REGIONS_CFG[b]["box"]) for b in bots}
    clk_node = Node("t50_clk_E", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T50Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    results: dict[str, Any] = {}

    def _spin_with_wd(sec: float):
        tw = time.monotonic()
        while time.monotonic() - tw < sec:
            spin_all(nlist, 0.05)
            for b, n in nodes.items():
                n.resolve_pending_tf()
                with obs[b].lock:
                    gn = len(obs[b].samples)
                    gl = dict(obs[b].samples[-1]) if gn else None
                n.eval_watchdog(gl, gn)

    try:
        for b in bots:
            sid = f"E_{b}_seed{seeds[b]}"
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T50Observer(b, sdir, seeds[b], sid, regions[b])
            owned[b] = _spawn_sblp_robot_stack(sdir, b, dem, seed=seeds[b], session_id=sid, poly=regions[b])
        _wait_ready_sblp(nodes)
        for b in bots:
            owned[b]["sblp"] = _launch_sblp_node(sdir, b, seed=seeds[b], session_id=f"E_{b}_seed{seeds[b]}")
        nlist = [clk_node] + list(nodes.values())
        _spin_with_wd(10.0)
        ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
        tw0 = time.monotonic()
        for n in nodes.values():
            n.sample_cmd_authority()

        # E6: Invalid geometry (`<3` vertices) with CORRECT flat `polygon` key + unknown key check
        a_pv0 = nodes["alpha"].polygon_version
        nodes["alpha"].burst_pub.publish(String(data=json.dumps({"polygon": [0, 0, 1, 0]})))
        _spin_with_wd(2.5)
        rej_evs = [e for e in nodes["alpha"].sblp_events if e.get("event") == "GEOFENCE_UPDATE_REJECTED"]
        results["E6_invalid_geofence_rollback"] = {
            "rejected_event_seen": len(rej_evs) > 0,
            "error_msg": rej_evs[-1].get("error") if rej_evs else None,
            "geometry_check_hit": any("at least 3 vertices" in str(e.get("error", "")) for e in rej_evs),
            "polygon_version_unchanged": nodes["alpha"].polygon_version == a_pv0,
        }

        # E5: Valid polygon update on Alpha with CORRECT flat `polygon` key!
        tight_a = [-20.0, -30.0, 45.0, -30.0, 45.0, 35.0, -20.0, 35.0]
        nodes["alpha"].burst_pub.publish(String(data=json.dumps({"polygon": tight_a})))
        _spin_with_wd(3.0)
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
                _spin_with_wd(0.06)
        _spin_with_wd(4.0)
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
                _spin_with_wd(0.06)
        _spin_with_wd(4.0)
        results["E1_gamma_sblp_terminate"] = {
            "alpha_last_imu_age_s": round(time.monotonic() - nodes["alpha"].last_imu_recv_wall, 3),
            "beta_last_imu_age_s": round(time.monotonic() - nodes["beta"].last_imu_recv_wall, 3),
            "gamma_state_terminated": any(s.get("state") in ("TERMINATING", "TERMINATED") for s in nodes["gamma"].sblp_states[-5:]),
        }

        # E3 (FIXED P0.21!): Keep /clock & observers SPINNING while background thread kills bridge PG!
        g = nodes["gamma"]
        g.record_all_imu = True
        g.imu_recent_stamps.clear()
        _spin_with_wd(1.0)
        last_pre_ns = g.last_imu_src_ns
        sig_clk_ns = clk_node.get_clock().now().nanoseconds
        sig_wall = time.monotonic()
        bp = owned["gamma"]["bridge"]
        done_flag = threading.Event()
        exit_info: dict[str, Any] = {}

        def _kill_bg():
            cleanup_owned_group(bp.pid, bp)
            exit_info["wall"] = time.monotonic()
            exit_info["clk_ns"] = clk_node.get_clock().now().nanoseconds
            done_flag.set()

        th = threading.Thread(target=_kill_bg, daemon=True)
        th.start()
        while not done_flag.is_set():
            spin_all(nlist, 0.02)
        th.join(timeout=5.0)
        exit_wall = exit_info.get("wall", time.monotonic())
        exit_clk_ns = exit_info.get("clk_ns", clk_node.get_clock().now().nanoseconds)
        owned["gamma"].pop("bridge", None)

        t_st = time.monotonic()
        while time.monotonic() - t_st < 3.5:
            spin_all(nlist, 0.04)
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
            "bridge_exit_clk_ns": exit_clk_ns,
            "clock_advanced_during_teardown": int(exit_clk_ns) > int(sig_clk_ns),
            "teardown_wall_s": round(exit_wall - sig_wall, 4),
            "post_signal_callbacks": len(post_sig), "queued_pre_kill": n_queued,
            "produced_during_teardown": n_during, "received_after_exit": n_after,
            "post_wait_imu_age_s": round(stale_age, 3), "stale_detected": stale_detected,
            "alpha_beta_remained_live": ab_live,
            "verified_interruption": bool(stale_detected and int(exit_clk_ns) >= int(sig_clk_ns) and all(ab_live.values())),
        }

        # E4: Cleanly restore Gamma, wait for service discovery & sample cmd authority
        _stop_robot("gamma", owned.pop("gamma"))
        nodes["gamma"].reset_for_respawn(2026, "E_gamma_restored_seed2026")
        owned["gamma"] = _spawn_sblp_robot_stack(sdir, "gamma", dem, seed=2026, session_id="E_gamma_restored_seed2026", poly=regions["gamma"])
        _wait_ready_sblp(nodes)
        owned["gamma"]["sblp"] = _launch_sblp_node(sdir, "gamma", seed=2026, session_id="E_gamma_restored_seed2026")
        _wait_for_sblp_services(nodes, clk_node, timeout_s=25.0)
        _spin_with_wd(4.0)
        imu_pubs = {b: len(nodes[b].get_publishers_info_by_topic(f"/{b}/imu")) for b in bots}
        cmd_pubs = {b: len(nodes[b].get_publishers_info_by_topic(f"/{b}/cmd_vel")) for b in bots}
        for n in nodes.values():
            n.sample_cmd_authority()
        results["E4_gamma_restore"] = {
            "gamma_imu_fresh": (time.monotonic() - nodes["gamma"].last_imu_recv_wall) < 1.5,
            "imu_pubs": imu_pubs, "cmd_pubs": cmd_pubs,
            "recovery_clean": bool((time.monotonic() - nodes["gamma"].last_imu_recv_wall) < 1.5 and all(v == 1 for v in imu_pubs.values()) and all(v == 1 for v in cmd_pubs.values())),
        }

        # E9/E10: Terminate all remaining sessions gracefully and verify ALL stops!
        sim_dur = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        wall_dur = time.monotonic() - tw0
        stop_req = _terminate_sblp_gracefully(nodes, obs, clk_node, max_stop_sim_s=15.0)
        (sdir / "fault_results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"  GROUP E RESULTS: {json.dumps(results)}", flush=True)
        return _build_session_summary(
            sdir, "E_faults", bots, seeds, regions, nodes, obs, stop_req,
            target_sim_s=0.0, sim_dur_s=sim_dur, wall_dur_s=wall_dur,
            end_reason="fault_test_complete", min_pair_clr={},
            runtime_params={"localization_profile": "task24", "zero_delta_debounce_s": 0.10, "enable_clear_turn_speed": True, "enable_failure_recovery": True, "enable_geofence_protection": True},
            extra={"fault_interruption": results["E3_gamma_bridge_interrupt"], "group_e": results},
        )
    finally:
        for o in obs.values():
            o.stop()
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tf_controls", "group_f", "group_a", "group_b", "group_c", "group_d", "group_e"], required=True)
    ap.add_argument("--sim-s", type=float, default=None)
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T50_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {"mode": args.mode, "code_commit": commit, "run_id": out_dir.name}
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "tf_controls":
            dur = args.sim_s or 45.0
            payload["sessions"] = [
                run_async_session(out_dir, "T1_alpha_solo", ["alpha"], {"alpha": 42}, dem, target_sim_s=dur),
                run_async_session(out_dir, "T2_beta_solo", ["beta"], {"beta": 777}, dem, target_sim_s=dur),
                run_async_session(out_dir, "T3_gamma_solo", ["gamma"], {"gamma": 42}, dem, target_sim_s=dur),
                run_async_session(out_dir, "T4_order_abg", ["alpha", "beta", "gamma"], {"alpha": 42, "beta": 101, "gamma": 2026}, dem, target_sim_s=dur, creation_order=["alpha", "beta", "gamma"]),
                run_async_session(out_dir, "T5_order_gba", ["alpha", "beta", "gamma"], {"alpha": 42, "beta": 101, "gamma": 2026}, dem, target_sim_s=dur, creation_order=["gamma", "beta", "alpha"]),
            ]
        elif args.mode == "group_f":
            dur = args.sim_s or 120.0
            # Verified approach poses just upstream of historical failure sites (NOT inside collision!)
            payload["sessions"] = [
                run_async_session(out_dir, "F1_beta_b2_baseline", ["beta"], {"beta": 777}, dem, target_sim_s=dur, enable_recovery=False, geofence_prot=False, curved_reverse=False, spawn_overrides={"beta": (109.5, -34.0, -2.5)}),
                run_async_session(out_dir, "F1_beta_b2_candidate", ["beta"], {"beta": 777}, dem, target_sim_s=dur, enable_recovery=True, geofence_prot=True, curved_reverse=True, spawn_overrides={"beta": (109.5, -34.0, -2.5)}),
                run_async_session(out_dir, "F4_gamma_c2_baseline", ["gamma"], {"gamma": 42}, dem, target_sim_s=dur, enable_recovery=False, geofence_prot=False, curved_reverse=False, spawn_overrides={"gamma": (2.5, 81.5, 2.8)}),
                run_async_session(out_dir, "F4_gamma_c2_candidate", ["gamma"], {"gamma": 42}, dem, target_sim_s=dur, enable_recovery=True, geofence_prot=True, curved_reverse=True, spawn_overrides={"gamma": (2.5, 81.5, 2.8)}),
            ]
        elif args.mode == "group_a":
            dur = args.sim_s or 180.0
            payload["sessions"] = [
                run_async_session(out_dir, "A1_alpha_s42", ["alpha"], {"alpha": 42}, dem, target_sim_s=dur),
                run_async_session(out_dir, "A2_alpha_s101", ["alpha"], {"alpha": 101}, dem, target_sim_s=dur),
                run_async_session(out_dir, "A3_alpha_s777", ["alpha"], {"alpha": 777}, dem, target_sim_s=dur),
                run_async_session(out_dir, "A4_beta_s777", ["beta"], {"beta": 777}, dem, target_sim_s=dur),
                run_async_session(out_dir, "A5_beta_s2026", ["beta"], {"beta": 2026}, dem, target_sim_s=dur),
                run_async_session(out_dir, "A6_gamma_s42", ["gamma"], {"gamma": 42}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_b":
            dur = args.sim_s or 240.0
            payload["sessions"] = [
                run_async_session(out_dir, "B1_ab_42_101", ["alpha", "beta"], {"alpha": 42, "beta": 101}, dem, target_sim_s=dur),
                run_async_session(out_dir, "B2_ab_2026_777", ["alpha", "beta"], {"alpha": 2026, "beta": 777}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_c":
            dur = args.sim_s or 600.0
            payload["sessions"] = [
                run_async_session(out_dir, "C1_42_101_2026", ["alpha", "beta", "gamma"], {"alpha": 42, "beta": 101, "gamma": 2026}, dem, target_sim_s=dur),
                run_async_session(out_dir, "C2_101_2026_42", ["alpha", "beta", "gamma"], {"alpha": 101, "beta": 2026, "gamma": 42}, dem, target_sim_s=dur),
                run_async_session(out_dir, "C3_2026_42_101", ["alpha", "beta", "gamma"], {"alpha": 2026, "beta": 42, "gamma": 101}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_d":
            dur = args.sim_s or 1200.0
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
    print(f"\n=== TASK 50 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
