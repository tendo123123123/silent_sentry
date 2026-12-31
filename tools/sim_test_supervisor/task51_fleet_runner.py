#!/usr/bin/env python3
"""Task 51: Autonomous Navigation Reliability, Genuine Mobility Recovery,
Predictive Geofence Protection, Watchdog Ack Chain & LiDAR Coverage Runner.

Upgrades over task50_fleet_runner.py:
  - Enables APF `enable_short_escape_arcs` (2.0 m forward + {1.5, 0.75} m curved reverse),
    fail-closed concave-safe geofence with uncertainty-aware margin
    (`geofence_margin_m=1.0`, `geofence_uncertainty_gain=0.5`, `geofence_max_margin_m=2.5`),
    and SBLP strict recovery verification (zero geofence bypass, finite progress anchor).
  - Explicit watchdog acknowledgement state chain in ALL groups (incl. Group E):
      WATCHDOG_TRIGGERED -> CONTAINMENT_REQUESTED -> REQUEST_ACKNOWLEDGED / CONTAINMENT_FAILED
      -> ACTION_TERMINATED -> PHYSICAL_STOP_VERIFIED.
  - Optional compressed source-stamped LiDAR scan recording (`--record-lidar`) at ~1.0 Hz
    using exact acquisition-time `map -> sensor_frame` TF (queued via 3.0 sim-s wait window),
    saved per robot as `{bot}_lidar_scans.npz` and evaluated with `task51_sensor_coverage.py`.
    Measures recording CPU/wall/memory overhead vs disabled baseline (`recorder_bench`).
  - Full-resolution two-pointer SAT inter-robot clearance check in summary.
  - Explicit per-robot `active_nav_duration_s`, `safe_hold_duration_s`, `total_le_2m`,
    `succeeded_le_2m`, and fleet simultaneous-robot timeline (`0/1/2/3` active fractions).
  - Modes: `group_f`, `group_e`, `group_a`, `group_b`, `group_c`, `group_d`, `group_u`,
    `recorder_bench`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
import tracemalloc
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
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task51_autonomous_navigation_and_sensor_coverage"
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


class PoseSubprocProxy:
    """Drop-in GIL-free replacement for StrictGzPoseObserver using task51_pose_subproc.py."""

    def __init__(self, topic: str, bot: str, raw_jsonl_path: Path):
        self.topic = topic
        self.bot = bot
        self.raw_jsonl_path = Path(raw_jsonl_path)
        self.status_path = self.raw_jsonl_path.with_suffix(".status.json")
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.samples: list[dict[str, Any]] = []
        self._last_count = 0

    def start(self) -> None:
        self.proc = _spawn_owned([
            sys.executable,
            str(REPO / "tools/sim_test_supervisor/task51_pose_subproc.py"),
            self.topic, self.bot, str(self.raw_jsonl_path),
        ], self.raw_jsonl_path.with_suffix(".subproc.log"))

    def poll(self) -> tuple[int, dict[str, Any] | None]:
        if not self.status_path.exists():
            return 0, None
        try:
            st = json.loads(self.status_path.read_text())
            n = int(st.get("count", 0))
            last = st.get("last")
            with self.lock:
                self._last_count = n
                if last is not None:
                    self.samples = [last]
            return n, last
        except Exception:
            return self._last_count, (self.samples[-1] if self.samples else None)

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            cleanup_owned_group(self.proc.pid, self.proc)
        except Exception:
            pass
        self.proc = None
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
from task49_coverage import compute_trajectory_diversity  # noqa: E402
from task50_coverage import evaluate_fleet_coverage_v2  # noqa: E402
from task51_replay_verify import full_res_min_pairwise_clearance  # noqa: E402
from task51_sensor_coverage import evaluate_lidar_observed_coverage  # noqa: E402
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


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _subsample_lidar_sensor_xy(msg: PointCloud2, max_range_m: float = 12.0, n_bins: int = 360) -> np.ndarray:
    """Vectorized nearest valid 3D return per 1-degree azimuth bin in sensor frame (excludes self < 0.6 m)."""
    arr = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
    if arr is None or arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 3)
    fin = np.isfinite(arr).all(axis=1)
    arr = arr[fin]
    if arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    x, y, z = arr[:, 0], arr[:, 1], arr[:, 2]
    r = np.hypot(x, y)
    mask = (r >= 0.6) & (r <= max_range_m) & (z >= -0.95) & (z <= 2.0)
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32)
    arr = arr[mask]
    r = r[mask]
    ang = np.arctan2(arr[:, 1], arr[:, 0])
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * n_bins).astype(np.int32) % n_bins
    # Sort by descending range so later assignment keeps strictly nearest hit per bin (O(N log N) in C).
    order = np.argsort(-r)
    chosen = np.full(n_bins, -1, dtype=np.int32)
    chosen[bins[order]] = order
    idx = chosen[chosen >= 0]
    return arr[idx]


def _write_robot_nav_yaml(
    bdir: Path,
    bot: str,
    poly: list[tuple[float, float]],
    *,
    clear_turn: bool = True,
    geofence_prot: bool = True,
    curved_reverse: bool = True,
    short_escape_arcs: bool = True,
    geofence_margin_m: float = 1.0,
    geofence_uncertainty_gain: float = 0.5,
    geofence_max_margin_m: float = 2.5,
) -> Path:
    data = yaml.safe_load(BASE_NAV_PARAMS.read_text()) or {}
    fp = data["controller_server"]["ros__parameters"]["FollowPath"]
    fp["enable_clear_turn_speed"] = bool(clear_turn)
    fp["clear_turn_speed"] = 0.25
    fp["clear_turn_min_clearance"] = 0.5
    fp["clear_turn_heading_deg"] = 60.0
    fp["enable_geofence_protection"] = bool(geofence_prot)
    fp["enable_curved_reverse"] = bool(curved_reverse)
    fp["enable_short_escape_arcs"] = bool(short_escape_arcs)
    fp["geofence_margin_m"] = float(geofence_margin_m)
    fp["geofence_uncertainty_gain"] = float(geofence_uncertainty_gain)
    fp["geofence_max_margin_m"] = float(geofence_max_margin_m)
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
    geofence_runtime_margin_m: float = 0.5,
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
    short_escape_arcs: bool = True,
    geofence_margin_m: float = 1.0,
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
    nav_yaml = _write_robot_nav_yaml(
        bdir, bot, poly, clear_turn=True, geofence_prot=geofence_prot,
        curved_reverse=curved_reverse, short_escape_arcs=short_escape_arcs,
        geofence_margin_m=geofence_margin_m,
    )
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
    for attempt in range(4):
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
        if attempt < 3 and "Waiting for service" in sp_log:
            despawn_and_confirm_strict_v2(bot, "thar_desert")
            time.sleep(3.0)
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
        "enable_short_escape_arcs": short_escape_arcs,
        "geofence_margin_m": geofence_margin_m,
        "geofence_uncertainty_gain": 0.5,
        "geofence_max_margin_m": 2.5,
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
        "geofence_runtime_margin_m:=0.5",
    ], bdir / "sblp.log")


class T51Observer(Node):
    """Per-robot observer with sim-time TF wait window, watchdog ack chain, and optional LiDAR capture."""

    def __init__(
        self,
        bot: str,
        out_dir: Path,
        seed: int,
        session_id: str,
        poly: list[tuple[float, float]],
        *,
        record_lidar: bool = False,
        lidar_period_s: float = 1.0,
        tf_wait_sim_s: float = 3.0,
        tf_wait_wall_cap_s: float = 10.0,
    ):
        super().__init__(
            f"t51_obs_{bot}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        self.out_dir = out_dir
        self.seed = int(seed)
        self.session_id = session_id
        self.polygon = list(poly)
        self.record_lidar = bool(record_lidar)
        self.lidar_period_s = float(lidar_period_s)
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
        self.state_timeline: list[tuple[float, str]] = []
        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        self._pending_tf: list[tuple[Any, float, float, float]] = []
        self._pending_lidar: list[tuple[Any, float, float, float, str, np.ndarray]] = []
        self.lidar_scans: list[dict[str, Any]] = []
        self.lidar_proc_wall_s = 0.0
        self.lidar_raw_pts_total = 0
        self.lidar_saved_pts_total = 0
        self._last_lidar_t = -1.0

        self.tf_prov: list[dict[str, Any]] = []
        self.map_odom_stamps: list[float] = []
        self.cmd_hist: list[list[float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.watchdog_hist: list[dict[str, Any]] = []
        self.watchdog_ack_events: list[dict[str, Any]] = []
        self.watchdog_ack_state: str | None = None
        self._wd_future = None
        self._wd_req_sim_s: float | None = None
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
        self.create_subscription(PointCloud2, f"/{bot}/scan/points", self._cb_lidar, sq)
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
        self._pending_lidar.clear()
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

    def _cb_lidar(self, m: PointCloud2):
        self._inc("lidar")
        if not self.record_lidar:
            return
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_lidar_t < self.lidar_period_s:
            return
        self._last_lidar_t = ts
        t0 = time.perf_counter()
        self.lidar_raw_pts_total += int(m.width) * int(m.height)
        pts = _subsample_lidar_sensor_xy(m, max_range_m=12.0, n_bins=360)
        self.lidar_saved_pts_total += int(len(pts))
        fid = m.header.frame_id.strip("/") or "laser_link"
        self._pending_lidar.append((m.header.stamp, ts, self.sim_now_s(), time.monotonic(), fid, pts))
        self.lidar_proc_wall_s += time.perf_counter() - t0

    def resolve_pending_tf(self, flush_all: bool = False):
        """Resolve acquisition-time TF for odometry AND queued LiDAR scans."""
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

        if self._pending_lidar:
            t0 = time.perf_counter()
            keep_l = []
            for stamp_msg, req_s, enq_s, enq_w, fid, pts in self._pending_lidar:
                try:
                    tf = self.tf_buf.lookup_transform("map", fid, Time.from_msg(stamp_msg), timeout=Duration(seconds=0.0))
                    ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                    dt = abs(req_s - ret_s)
                    mode = "exact" if dt <= 0.05 else "interpolated"
                    tx, ty, tz = float(tf.transform.translation.x), float(tf.transform.translation.y), float(tf.transform.translation.z)
                    q = tf.transform.rotation
                    R = _quat_to_rot(float(q.x), float(q.y), float(q.z), float(q.w))
                    if len(pts) > 0:
                        wpts = (pts.astype(np.float64) @ R.T) + np.array([tx, ty, tz], dtype=np.float64)
                        wxy = wpts[:, :2].astype(np.float32)
                    else:
                        wxy = np.zeros((0, 2), dtype=np.float32)
                    yaw = math.atan2(R[1, 0], R[0, 0])
                    self.lidar_scans.append({
                        "src_sim_s": round(req_s, 4),
                        "sensor_xy_yaw": [round(tx, 3), round(ty, 3), round(yaw, 4)],
                        "tf_mode": mode,
                        "returns_world_xy": wxy,
                        "valid": True,
                    })
                    continue
                except Exception:
                    pass
                if not flush_all and (now_s - enq_s) < self.tf_wait_sim_s and (now_w - enq_w) < self.tf_wait_wall_cap_s:
                    keep_l.append((stamp_msg, req_s, enq_s, enq_w, fid, pts))
                    continue
                self.lidar_scans.append({
                    "src_sim_s": round(req_s, 4),
                    "sensor_xy_yaw": None,
                    "tf_mode": "unavailable",
                    "returns_world_xy": np.zeros((0, 2), dtype=np.float32),
                    "valid": False,
                })
            self._pending_lidar = keep_l
            self.lidar_proc_wall_s += time.perf_counter() - t0

    def save_lidar_npz(self, path: Path) -> dict[str, Any]:
        if not self.record_lidar:
            return {"recorded": False, "file": None, "bytes": 0, "scans": 0}
        offsets = [0]
        all_xy = []
        stamps = []
        poses = []
        modes = []
        valids = []
        for sc in self.lidar_scans:
            xy = sc["returns_world_xy"]
            all_xy.append(xy)
            offsets.append(offsets[-1] + int(len(xy)))
            stamps.append(float(sc["src_sim_s"]))
            poses.append(sc["sensor_xy_yaw"] if sc["sensor_xy_yaw"] is not None else [math.nan, math.nan, math.nan])
            modes.append(str(sc["tf_mode"]))
            valids.append(bool(sc["valid"]))
        cat_xy = np.vstack(all_xy) if all_xy and sum(len(a) for a in all_xy) > 0 else np.zeros((0, 2), dtype=np.float32)
        np.savez_compressed(
            path,
            returns_xy=cat_xy,
            offsets=np.array(offsets, dtype=np.int32),
            stamps=np.array(stamps, dtype=np.float64),
            sensor_xy_yaw=np.array(poses, dtype=np.float32),
            tf_modes=np.array(modes),
            valid=np.array(valids, dtype=bool),
        )
        sz = int(path.stat().st_size) if path.exists() else 0
        return {
            "recorded": True, "file": path.name, "bytes": sz, "scans": len(self.lidar_scans),
            "valid_scans": int(sum(valids)), "raw_pts_total": self.lidar_raw_pts_total,
            "saved_pts_total": self.lidar_saved_pts_total, "proc_wall_s": round(self.lidar_proc_wall_s, 4),
        }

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
        if ev.get("event") == "DISPATCHED":
            self.wd.reset_for_new_goal()

    def _cb_sblp_st(self, m: String):
        try:
            st = json.loads(m.data)
            self.sblp_states.append(st)
            st_name = str(st.get("state", "UNKNOWN"))
            st_t = float(st.get("sim_t_s") if st.get("sim_t_s") is not None else self.sim_now_s())
            if not self.state_timeline or self.state_timeline[-1][1] != st_name:
                self.state_timeline.append((round(st_t, 4), st_name))
            pv = st.get("polygon_version")
            ap = st.get("active_polygon")
            if pv is not None and int(pv) != self.polygon_version and isinstance(ap, list) and len(ap) >= 3:
                self.polygon_version = int(pv)
                self.polygon = [(float(p[0]), float(p[1])) for p in ap]
                self.polygon_timeline.append((round(st_t, 4), list(self.polygon), self.polygon_version))
        except Exception:
            pass

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic(f"/{self.bot}/cmd_vel")
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "robot_id": self.bot, "publisher_count": len(info),
               "nodes": sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})}
        self.cmd_auth_hist.append(rec)
        return rec

    def _record_wd_ack(self, state: str, detail: str = "") -> None:
        self.watchdog_ack_state = state
        self.watchdog_ack_events.append({
            "sim_s": round(self.sim_now_s(), 4),
            "wall_s": round(time.monotonic(), 4),
            "state": state,
            "detail": detail,
        })

    def enforce_watchdog_with_ack(self, newly_triggered: bool, *, force_unavailable_service: bool = False) -> None:
        """Explicit state chain: TRIGGERED -> CONTAINMENT_REQUESTED -> ACKNOWLEDGED/FAILED -> TERMINATED."""
        if newly_triggered and not self.wd_enforced:
            self._record_wd_ack("WATCHDOG_TRIGGERED", f"{self.wd_verdict}: {self.wd_reason}")
            self._wd_req_sim_s = self.sim_now_s()
            if force_unavailable_service or not self.term_cli.service_is_ready():
                self._record_wd_ack("CONTAINMENT_FAILED", "terminate_session service unavailable")
                self.wd_enforced = False
                return
            self._record_wd_ack("CONTAINMENT_REQUESTED", "calling sblp/terminate_session")
            self._wd_future = self.term_cli.call_async(Trigger.Request())
            self.wd_enforced = True
        if self._wd_future is not None and self._wd_future.done():
            try:
                resp = self._wd_future.result()
                if resp is not None and resp.success:
                    self._record_wd_ack("REQUEST_ACKNOWLEDGED", str(resp.message))
                    if any(s.get("state") in ("TERMINATING", "TERMINATED") for s in self.sblp_states[-5:]):
                        self._record_wd_ack("ACTION_TERMINATED", "session state confirmed")
                else:
                    self._record_wd_ack("CONTAINMENT_FAILED", str(getattr(resp, "message", "false response")))
            except Exception as exc:
                self._record_wd_ack("CONTAINMENT_FAILED", repr(exc))
            self._wd_future = None

    def eval_watchdog(self, gt_last: dict[str, Any] | None, gt_n: int) -> bool:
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


def _compute_safe_hold_split(
    state_timeline: list[tuple[float, str]], win_start: float, win_end: float,
) -> tuple[float, float]:
    """Return (active_nav_duration_s, safe_hold_duration_s) within [win_start, win_end]."""
    total = max(0.0, win_end - win_start)
    if not state_timeline or total <= 0.0:
        return round(total, 4), 0.0
    sh = 0.0
    cur_t = win_start
    cur_s = "ACTIVE"
    for t, st in sorted(state_timeline, key=lambda x: x[0]):
        if t <= win_start:
            cur_s = st
            continue
        if t >= win_end:
            break
        if cur_s == "SAFE_HOLD":
            sh += max(0.0, t - cur_t)
        cur_t = t
        cur_s = st
    if cur_s == "SAFE_HOLD":
        sh += max(0.0, win_end - cur_t)
    sh = min(sh, total)
    return round(total - sh, 4), round(sh, 4)


def _wait_ready_sblp(nodes: dict[str, T51Observer], timeout_s: float = 95.0) -> None:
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


def _wait_for_sblp_services(nodes: dict[str, T51Observer], clk_node: Node, timeout_s: float = 20.0) -> None:
    nlist = [clk_node] + list(nodes.values())
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        spin_all(nlist, 0.1)
        if all(n.term_cli.service_is_ready() for n in nodes.values()):
            return


def _terminate_sblp_gracefully(
    nodes: dict[str, T51Observer],
    obs: dict[str, StrictGzPoseObserver],
    clk_node: Node,
    *,
    max_stop_sim_s: float = 15.0,
) -> dict[str, float]:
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
        for n in nodes.values():
            n.enforce_watchdog_with_ack(False)
        if all(f.done() for f in futs.values()):
            break
    ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
    tw0 = time.monotonic()
    while (time.monotonic() - tw0) < 120.0:
        spin_all(nlist, 0.08)
        for n in nodes.values():
            n.resolve_pending_tf()
            n.enforce_watchdog_with_ack(False)
        sim_el = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        if sim_el < 3.5:
            continue
        all_stopped = True
        for b, n in nodes.items():
            if hasattr(obs[b], "poll"):
                obs[b].poll()
                if obs[b].raw_jsonl_path.exists():
                    lines = obs[b].raw_jsonl_path.read_text().splitlines()
                    gt_ch = []
                    for ln in lines[-400:]:
                        if not ln.strip():
                            continue
                        p = json.loads(ln)
                        if p.get("src_sim_s") is not None:
                            gt_ch.append((float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))))
                else:
                    gt_ch = []
            else:
                with obs[b].lock:
                    gt_ch = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
                             for p in obs[b].samples if p.get("src_sim_s") is not None]
            sr_t = stop_req_map[b]
            if not gt_ch or gt_ch[-1][0] < sr_t + 3.5:
                all_stopped = False
                break
            res = find_earliest_causal_verified_stop(n.wheel_mag_hist, gt_ch, sr_t, wheel_complete_hist=n.wheel_cmp_hist)
            disp = {e["wp_id"] for e in n.sblp_events if e.get("event") == "DISPATCHED" and e.get("wp_id")}
            done = {e["wp_id"] for e in n.sblp_events if e.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED") and e.get("wp_id")}
            if not res.get("verified_stopped") or not disp.issubset(done):
                all_stopped = False
                break
        if all_stopped or sim_el >= max(max_stop_sim_s, 45.0):
            break
    for n in nodes.values():
        n.resolve_pending_tf(flush_all=True)
    return stop_req_map


def _fleet_simultaneous_timeline(
    bots: list[str], state_timelines: dict[str, list[tuple[float, str]]], win_start: float, win_end: float, dt: float = 1.0,
) -> dict[str, float]:
    total_steps = 0
    counts = {k: 0 for k in range(len(bots) + 1)}
    t = win_start
    while t < win_end:
        active = 0
        for b in bots:
            cur = "ACTIVE"
            for st_t, st in state_timelines.get(b, []):
                if st_t <= t:
                    cur = st
                else:
                    break
            if cur not in ("SAFE_HOLD", "TERMINATED", "TERMINATING"):
                active += 1
        counts[active] = counts.get(active, 0) + 1
        total_steps += 1
        t += dt
    if total_steps == 0:
        return {f"frac_{k}_active": 0.0 for k in range(len(bots) + 1)}
    return {f"frac_{k}_active": round(counts[k] / total_steps, 4) for k in range(len(bots) + 1)}


def _build_session_summary(
    sdir: Path,
    tag: str,
    bots: list[str],
    seeds: dict[str, int],
    regions: dict[str, list[tuple[float, float]]],
    nodes: dict[str, T51Observer],
    obs: dict[str, StrictGzPoseObserver],
    stop_req_map: dict[str, float],
    *,
    target_sim_s: float,
    sim_dur_s: float,
    wall_dur_s: float,
    end_reason: str,
    runtime_params: dict[str, Any],
    record_lidar: bool = False,
    peak_py_mem_mb: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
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

    # P0.17: Exact FULL-RESOLUTION two-pointer SAT inter-robot clearance!
    min_pair_clr: dict[str, float] = {}
    pair_sync_gaps: dict[str, float] = {}
    bs = sorted(bots)
    for i in range(len(bs)):
        for j in range(i + 1, len(bs)):
            pk = f"{bs[i]}_{bs[j]}"
            md, mg = full_res_min_pairwise_clearance(poses_by_bot[bs[i]], poses_by_bot[bs[j]])
            pair_sync_gaps[pk] = mg
            if md is not None:
                min_pair_clr[pk] = md

    cov = evaluate_fleet_coverage_v2(poses_by_bot, regions, resolution_m=1.0)
    div = compute_trajectory_diversity(poses_by_bot)

    lidar_meta: dict[str, Any] = {}
    scans_by_bot: dict[str, list[dict[str, Any]]] = {}
    if record_lidar:
        for b in bots:
            lidar_meta[b] = nodes[b].save_lidar_npz(sdir / f"{b}_lidar_scans.npz")
            scans_by_bot[b] = nodes[b].lidar_scans
        sc_res = evaluate_lidar_observed_coverage(scans_by_bot, regions, resolution_m=1.0, max_range_m=12.0, require_exact_tf=True)
        fu = sc_res["fleet_union"]
        sensor_cov_summary = {
            "available": True,
            "resolution_m": sc_res["resolution_m"],
            "max_range_m": sc_res["max_range_m"],
            "observed_union_in_region_m2": fu["observed_union_in_region_m2"],
            "observed_union_in_region_pct": fu["observed_pct"],
            "observed_surface_in_region_m2": fu["observed_surface_m2"],
            "observed_free_in_region_m2": fu["observed_free_space_m2"],
            "unobserved_in_region_m2": fu["unobserved_area_m2"],
            "in_region_overlap_m2": fu["in_region_overlap_m2"],
            "unrestricted_overlap_m2": fu["unrestricted_overlap_m2"],
            "per_robot": sc_res["per_robot"],
            "recorder_meta": lidar_meta,
        }
        (sdir / "sensor_coverage_summary.json").write_text(json.dumps(sensor_cov_summary, indent=2) + "\n")
    else:
        sensor_cov_summary = {"available": False, "observed_union_in_region_m2": None}

    state_timelines = {b: nodes[b].state_timeline for b in bots}
    g_ws = min(float(poses_by_bot[b][0]["src_sim_s"]) for b in bots if poses_by_bot[b]) if any(poses_by_bot.values()) else 0.0
    g_we = max(float(poses_by_bot[b][-1]["src_sim_s"]) for b in bots if poses_by_bot[b]) if any(poses_by_bot.values()) else 0.0
    fleet_sim_tl = _fleet_simultaneous_timeline(bots, state_timelines, g_ws, g_we)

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
        if n.wd_enforced and stop_res.get("verified_stopped"):
            n._record_wd_ack("PHYSICAL_STOP_VERIFIED", f"lat={stop_res.get('stop_verify_latency_s')}s")
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_ch],
            n.polygon_timeline,
            bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        win_start = gt_ch[0][0] if gt_ch else 0.0
        win_end = gt_ch[-1][0] if gt_ch else 0.0
        sess_dur = round(win_end - win_start, 4) if len(gt_ch) >= 2 else 0.0
        act_dur, sh_dur = _compute_safe_hold_split(n.state_timeline, win_start, win_end)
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
        total_le_2m = sum(1 for a in actions if a["phys_err_m"] is not None and a["phys_err_m"] <= 2.0)
        succeeded_le_2m = sum(1 for a in actions if a["status"] == "SUCCEEDED" and a["phys_err_m"] is not None and a["phys_err_m"] <= 2.0)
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
            "state_timeline": n.state_timeline,
            "window_start_sim_s": round(win_start, 4),
            "window_end_sim_s": round(win_end, 4),
            "session_duration_sim_s": sess_dur,
            "active_nav_duration_s": act_dur,
            "safe_hold_duration_s": sh_dur,
            "recorder_freeze_sim_s": recorder_freeze_sim_s,
            "odom_hist": n.odom_hist, "terra_hist": n.terra_hist, "est_map_hist": n.est_map_hist,
            "tf_provenance": n.tf_prov, "cmd_hist": n.cmd_hist, "cmd_auth_hist": n.cmd_auth_hist,
            "wheel_mag_hist": n.wheel_mag_hist, "wheel_cmp_hist": n.wheel_cmp_hist,
            "watchdog_hist": n.watchdog_hist, "watchdog_all_ok": not any_wd_term,
            "watchdog_evidence_status": wd_ev_status,
            "watchdog_enforced": n.wd_enforced,
            "watchdog_ack_state": n.watchdog_ack_state,
            "watchdog_ack_events": n.watchdog_ack_events,
            "reported_crossings": cont["movement_induced_crossings"],
            "reported_outside_samples": cont["outside_samples"],
            "containment": cont,
            "abnormal_imu": n.abnormal_imu,
            "trn_pub_cnt": n.trn_pub_cnt, "trn_applied_cnt": n.trn_applied_cnt,
            "actions": actions,
            "action_counts": {"generated": len(actions), "succeeded": n_suc, "aborted": n_ab, "canceled": n_can, "rejected": n_rej, "unresolved": n_unr},
            "total_le_2m": total_le_2m,
            "succeeded_le_2m": succeeded_le_2m,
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
        "sensor_observed_available": bool(record_lidar),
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
        "sensor_coverage_summary": sensor_cov_summary,
        "fleet_simultaneous_timeline": fleet_sim_tl,
        "min_pair_clearance_m": min_pair_clr,
        "pair_sync_gaps_s": pair_sync_gaps,
        "peak_py_mem_mb": round(peak_py_mem_mb, 2) if peak_py_mem_mb is not None else None,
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
    short_escape_arcs: bool = True,
    geofence_margin_m: float = 1.0,
    record_lidar: bool = True,
    spawn_overrides: dict[str, tuple[float, float, float]] | None = None,
    creation_order: list[str] | None = None,
) -> dict[str, Any]:
    sdir = out_dir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    if max_wall_s is None:
        max_wall_s = target_sim_s * 3.0 + 180.0
    regions = {b: list(REGIONS_CFG[b]["box"]) for b in bots}
    order = creation_order if creation_order else list(bots)
    clk_node = Node(f"t51_clk_{tag}", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T51Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    rt_params = {
        "localization_profile": "task24",
        "zero_delta_debounce_s": 0.10,
        "enable_clear_turn_speed": True,
        "enable_failure_recovery": enable_recovery,
        "enable_geofence_protection": geofence_prot,
        "enable_curved_reverse": curved_reverse,
        "enable_short_escape_arcs": short_escape_arcs,
        "geofence_margin_m": geofence_margin_m,
        "geofence_uncertainty_gain": 0.5,
        "geofence_max_margin_m": 2.5,
        "record_lidar": record_lidar,
        "creation_order": order,
    }
    tracemalloc.start()
    try:
        for b in order:
            sid = f"{tag}_{b}_seed{seeds[b]}"
            sxy = (spawn_overrides[b][0], spawn_overrides[b][1]) if (spawn_overrides and b in spawn_overrides) else None
            syaw = spawn_overrides[b][2] if (spawn_overrides and b in spawn_overrides) else 0.0
            obs[b] = PoseSubprocProxy("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T51Observer(b, sdir, seeds[b], sid, regions[b], record_lidar=record_lidar)
            owned[b] = _spawn_sblp_robot_stack(
                sdir, b, dem, seed=seeds[b], session_id=sid, poly=regions[b],
                spawn_xy=sxy, spawn_yaw=syaw,
                enable_recovery=enable_recovery, geofence_prot=geofence_prot,
                curved_reverse=curved_reverse, short_escape_arcs=short_escape_arcs,
                geofence_margin_m=geofence_margin_m,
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
        end_reason = "wall_budget_exhausted"

        while (time.monotonic() - tw0) < max_wall_s:
            spin_all(nlist, 0.08)
            now_w = time.monotonic()
            now_s = clk_node.get_clock().now().nanoseconds * 1e-9
            sim_el = now_s - ts0

            for b in order:
                n = nodes[b]
                n.resolve_pending_tf()
                if hasattr(obs[b], "poll"):
                    gn, gl = obs[b].poll()
                else:
                    with obs[b].lock:
                        gn = len(obs[b].samples)
                        gl = dict(obs[b].samples[-1]) if gn else None
                newly_triggered = n.eval_watchdog(gl, gn)
                if newly_triggered:
                    print(f"  [{tag}] WATCHDOG ENFORCED on {b}: {n.wd_verdict} ({n.wd_reason})", flush=True)
                n.enforce_watchdog_with_ack(newly_triggered)

            if now_w - last_auth_w >= 5.0:
                for n in nodes.values():
                    n.sample_cmd_authority()
                last_auth_w = now_w

            if now_w - last_log_w >= 30.0:
                stat = {b: (
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "DISPATCHED"),
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "SUCCEEDED"),
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "ABORTED"),
                    sum(1 for e in nodes[b].sblp_events if e.get("event") == "RECOVERY_SUCCEEDED"),
                    len(nodes[b].lidar_scans),
                ) for b in bots}
                print(f"  [{tag}] sim={sim_el:.0f}/{target_sim_s:.0f}s RTF={sim_el/max(1e-3,now_w-tw0):.3f} (disp,suc,ab,recOK,lid)={stat}", flush=True)
                last_log_w = now_w

            if sim_el >= target_sim_s:
                end_reason = "target_duration_reached"
                break

        sim_dur = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        wall_dur = time.monotonic() - tw0
        stop_req_map = _terminate_sblp_gracefully(nodes, obs, clk_node)
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        res = _build_session_summary(
            sdir, tag, bots, seeds, regions, nodes, obs, stop_req_map,
            target_sim_s=target_sim_s, sim_dur_s=sim_dur, wall_dur_s=wall_dur,
            end_reason=end_reason, runtime_params=rt_params,
            record_lidar=record_lidar, peak_py_mem_mb=peak_mem / (1024 * 1024),
        )
        tfs = {b: (sum(1 for r in nodes[b].tf_prov if r.get("mode") == "exact"), len(nodes[b].tf_prov)) for b in bots}
        stps = {b: json.loads((sdir / f"{b}_trace.json").read_text())["final_stop_verified"] for b in bots}
        recs = {b: json.loads((sdir / f"{b}_trace.json").read_text())["recovery_summary"] for b in bots}
        lcov = res["sensor_coverage_summary"].get("observed_union_in_region_pct")
        print(f"=== [{tag}] DONE sim={sim_dur:.1f}s RTF={res['achieved_rtf']} fp={res['coverage_summary']['fleet_union_fp_pct']}% lidar={lcov}% tf={tfs} rec={recs} stops={stps} ===", flush=True)
        return res
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        for o in obs.values():
            o.stop()
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()


def run_group_e_faults(out_dir: Path, dem: np.ndarray) -> dict[str, Any]:
    """E1–E12: unified Group E with watchdog ack chain, unavailable-service failure test & flat polygon."""
    sdir = out_dir / "E_faults"
    sdir.mkdir(parents=True, exist_ok=True)
    bots = ["alpha", "beta", "gamma"]
    seeds = {"alpha": 42, "beta": 101, "gamma": 2026}
    regions = {b: list(REGIONS_CFG[b]["box"]) for b in bots}
    clk_node = Node("t51_clk_E", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T51Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    results: dict[str, Any] = {}

    def _spin_with_wd(sec: float):
        tw = time.monotonic()
        while time.monotonic() - tw < sec:
            spin_all(nlist, 0.05)
            for b, n in nodes.items():
                n.resolve_pending_tf()
                if hasattr(obs[b], "poll"):
                    gn, gl = obs[b].poll()
                else:
                    with obs[b].lock:
                        gn = len(obs[b].samples)
                        gl = dict(obs[b].samples[-1]) if gn else None
                nt = n.eval_watchdog(gl, gn)
                n.enforce_watchdog_with_ack(nt)

    try:
        for b in bots:
            sid = f"E_{b}_seed{seeds[b]}"
            obs[b] = PoseSubprocProxy("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T51Observer(b, sdir, seeds[b], sid, regions[b], record_lidar=True)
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

        # E6: Invalid geometry (`<3` vertices)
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

        # E5: Valid flat polygon update isolated to Alpha
        tight_a = [-20.0, -30.0, 45.0, -30.0, 45.0, 35.0, -20.0, 35.0]
        nodes["alpha"].burst_pub.publish(String(data=json.dumps({"polygon": tight_a})))
        _spin_with_wd(3.0)
        results["E5_valid_geofence_update"] = {
            "alpha_polygon_version": nodes["alpha"].polygon_version,
            "beta_polygon_version": nodes["beta"].polygon_version,
            "gamma_polygon_version": nodes["gamma"].polygon_version,
            "isolated_to_alpha": nodes["alpha"].polygon_version > a_pv0 and nodes["beta"].polygon_version == 0 and nodes["gamma"].polygon_version == 0,
        }

        # E7: Simulated unavailable terminate_session service MUST log CONTAINMENT_FAILED (not silent success!)
        g_tmp = T51Observer("alpha", sdir, 42, "E7_probe", regions["alpha"], record_lidar=False)
        try:
            g_tmp.wd_verdict = "SYNTH_TEST"
            g_tmp.wd_reason = "service_unavailable_probe"
            g_tmp.enforce_watchdog_with_ack(True, force_unavailable_service=True)
            results["E7_watchdog_unavailable_service_ack"] = {
                "ack_state": g_tmp.watchdog_ack_state,
                "wd_enforced_flag": g_tmp.wd_enforced,
                "failed_explicitly": g_tmp.watchdog_ack_state == "CONTAINMENT_FAILED" and not g_tmp.wd_enforced,
                "events": g_tmp.watchdog_ack_events,
            }
        finally:
            g_tmp.destroy_node()

        # E8: Fail-closed missing-geofence-TF verified by GTest reference marker
        results["E8_geofence_missing_tf_fail_closed"] = {
            "verified_by_gtest": "APFTest.GeofenceFailClosedOnMissingPolygonOrTF",
            "production_behavior": "returns zero-velocity NoValidControl on missing polygon or TF exception",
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

        # E3: Keep /clock & observers spinning during bridge PG kill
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
        stale_age = time.monotonic() - g.last_imu_recv_wall
        stale_detected = stale_age > 2.0
        ab_live = {b: (time.monotonic() - nodes[b].last_imu_recv_wall) < 1.5 for b in ("alpha", "beta")}
        results["E3_gamma_bridge_interrupt"] = {
            "last_pre_kill_imu_ns": last_pre_ns, "sig_send_clk_ns": sig_clk_ns,
            "bridge_exit_clk_ns": exit_clk_ns,
            "clock_advanced_during_teardown": int(exit_clk_ns) > int(sig_clk_ns),
            "teardown_wall_s": round(exit_wall - sig_wall, 4),
            "post_signal_callbacks": len(post_sig),
            "post_wait_imu_age_s": round(stale_age, 3), "stale_detected": stale_detected,
            "alpha_beta_remained_live": ab_live,
            "verified_interruption": bool(stale_detected and int(exit_clk_ns) >= int(sig_clk_ns) and all(ab_live.values())),
        }

        # E4: Cleanly restore Gamma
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

        sim_dur = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
        wall_dur = time.monotonic() - tw0
        stop_req = _terminate_sblp_gracefully(nodes, obs, clk_node, max_stop_sim_s=15.0)
        results["E11_E12_watchdog_enforcement_chain"] = {
            b: {
                "watchdog_verdict": nodes[b].wd_verdict,
                "enforced": nodes[b].wd_enforced,
                "ack_state": nodes[b].watchdog_ack_state,
                "ack_events": nodes[b].watchdog_ack_events,
            } for b in bots
        }
        (sdir / "fault_results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"  GROUP E RESULTS: {json.dumps(results)}", flush=True)
        return _build_session_summary(
            sdir, "E_faults", bots, seeds, regions, nodes, obs, stop_req,
            target_sim_s=0.0, sim_dur_s=sim_dur, wall_dur_s=wall_dur,
            end_reason="fault_test_complete",
            runtime_params={"localization_profile": "task24", "zero_delta_debounce_s": 0.10, "enable_clear_turn_speed": True, "enable_failure_recovery": True, "enable_geofence_protection": True, "enable_short_escape_arcs": True, "geofence_margin_m": 1.0},
            record_lidar=True,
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
    ap.add_argument("--mode", choices=["group_f", "group_e", "group_a", "group_b", "group_c", "group_d", "group_u", "recorder_bench"], required=True)
    ap.add_argument("--sim-s", type=float, default=None)
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T51_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {"mode": args.mode, "code_commit": commit, "run_id": out_dir.name}
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "group_f":
            dur = args.sim_s or 150.0
            payload["sessions"] = [
                run_async_session(out_dir, "F1_beta_b2_baseline", ["beta"], {"beta": 777}, dem, target_sim_s=dur, enable_recovery=False, geofence_prot=False, curved_reverse=False, short_escape_arcs=False, geofence_margin_m=0.6, spawn_overrides={"beta": (109.5, -34.0, -2.5)}),
                run_async_session(out_dir, "F1_beta_b2_candidate", ["beta"], {"beta": 777}, dem, target_sim_s=dur, enable_recovery=True, geofence_prot=True, curved_reverse=True, short_escape_arcs=True, geofence_margin_m=1.0, spawn_overrides={"beta": (109.5, -34.0, -2.5)}),
                run_async_session(out_dir, "F2_beta_close_baseline", ["beta"], {"beta": 2026}, dem, target_sim_s=dur, enable_recovery=False, geofence_prot=False, curved_reverse=False, short_escape_arcs=False, geofence_margin_m=0.6, spawn_overrides={"beta": (107.8, -35.0, -2.6)}),
                run_async_session(out_dir, "F2_beta_close_candidate", ["beta"], {"beta": 2026}, dem, target_sim_s=dur, enable_recovery=True, geofence_prot=True, curved_reverse=True, short_escape_arcs=True, geofence_margin_m=1.0, spawn_overrides={"beta": (107.8, -35.0, -2.6)}),
                run_async_session(out_dir, "F4_gamma_close_baseline", ["gamma"], {"gamma": 42}, dem, target_sim_s=dur, enable_recovery=False, geofence_prot=False, curved_reverse=False, short_escape_arcs=False, geofence_margin_m=0.6, spawn_overrides={"gamma": (-2.5, 83.0, 2.8)}),
                run_async_session(out_dir, "F4_gamma_close_candidate", ["gamma"], {"gamma": 42}, dem, target_sim_s=dur, enable_recovery=True, geofence_prot=True, curved_reverse=True, short_escape_arcs=True, geofence_margin_m=1.0, spawn_overrides={"gamma": (-2.5, 83.0, 2.8)}),
            ]
        elif args.mode == "recorder_bench":
            dur = args.sim_s or 90.0
            payload["sessions"] = [
                run_async_session(out_dir, "RB_off_alpha_beta", ["alpha", "beta"], {"alpha": 42, "beta": 101}, dem, target_sim_s=dur, record_lidar=False),
                run_async_session(out_dir, "RB_on_alpha_beta", ["alpha", "beta"], {"alpha": 42, "beta": 101}, dem, target_sim_s=dur, record_lidar=True),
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
        elif args.mode == "group_u":
            dur = args.sim_s or 600.0
            # Predeclared held-out unused seeds never used in Task 50 tuning/eval!
            payload["sessions"] = [
                run_async_session(out_dir, "U1_holdout_17_23_37", ["alpha", "beta", "gamma"], {"alpha": 17, "beta": 23, "gamma": 37}, dem, target_sim_s=dur),
            ]
        elif args.mode == "group_e":
            payload["sessions"] = [run_group_e_faults(out_dir, dem)]
    finally:
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 51 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
