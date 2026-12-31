#!/usr/bin/env python3
"""Task 45 P3/P4: Complete dual-robot namespace-isolated closed-loop Gazebo campaign (R1–R10).

- Full independent stacks for Alpha (`/alpha/*`, region x <= 18 m) and Beta (`/beta/*`, region x >= 20 m):
  robot_state_publisher, ros_gz_bridge, bot_controller, terramechanic_localization (task24, deb=0.10),
  nav2_trn (incl. ugv_obstacle_node), and sblp_nav2 (for R6).
- Disjoint verified corridors:
  Alpha: spawn (0.0, 0.0) -> goal (8.0, -2.5)
  Beta : spawn (30.0, -10.0) -> goal (38.0, -12.5)
- Independent WatchdogV3, non-blocking command-authority monitoring, causal 14-event timelines,
  earliest causal sustained-stop verification, and TF acquisition-time provenance tracking.
- Halts immediately on failed safety verification.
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
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task45_dual_robot_closed_loop"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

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

ALPHA_START = (0.0, 0.0)
ALPHA_GOAL = (8.0, -2.5)
ALPHA_BOX = [(-12.0, -12.0), (18.0, -12.0), (18.0, 12.0), (-12.0, 12.0)]

BETA_START = (30.0, -10.0)
BETA_GOAL = (38.0, -12.5)
BETA_BOX = [(20.0, -24.0), (50.0, -24.0), (50.0, 2.0), (20.0, 2.0)]

REQUIRED_NS_TOPICS = (
    "imu",
    "imu/data_filtered",
    "joint_states",
    "scan/points",
    "scan/obstacles",
    "terramechanic_odom",
    "odometry/filtered",
    "cmd_vel",
    "tf",
    "tf_static",
)


def _gz_pub_count(topic: str, msg_type: str) -> int | None:
    ok, info, _ = gz_topic_info_parsed(topic, msg_type)
    return int(info["publisher_count"]) if ok else None


class RobotTelemetry(Node):
    """Per-robot isolated telemetry observer with TF provenance tracking."""

    def __init__(self, bot: str, tag: str):
        super().__init__(
            f"t45_obs_{bot}_{tag}",
            namespace=bot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.bot = bot
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.nav_cli = ActionClient(self, NavigateToPose, f"/{bot}/navigate_to_pose")
        self.term_cli = self.create_client(Trigger, f"/{bot}/sblp/terminate_session")
        self.cmd_pub = self.create_publisher(Twist, f"/{bot}/cmd_vel", 10)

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
        self.counts: dict[str, int] = {"imu": 0, "imu_filt": 0, "js": 0, "odom": 0, "scan_obs": 0}
        self.bad_imu = 0
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._last_odom_t = -1.0
        self._last_est_t = -1.0
        self._last_terra_t = -1.0

        self.create_subscription(Imu, f"/{bot}/imu", self._cb_imu, sq)
        self.create_subscription(Imu, f"/{bot}/imu/data_filtered", lambda _m: self._inc("imu_filt"), sq)
        self.create_subscription(Odometry, f"/{bot}/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, f"/{bot}/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, f"/{bot}/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, f"/{bot}/joint_states", self._cb_js, sq)
        self.create_subscription(String, f"/{bot}/sblp/event", self._cb_sblp_ev, rq)
        self.create_subscription(String, f"/{bot}/sblp/session_state", self._cb_sblp_st, rq)
        from sensor_msgs.msg import PointCloud2
        self.create_subscription(PointCloud2, f"/{bot}/scan/obstacles", lambda _m: self._inc("scan_obs"), sq)

    def _inc(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cb_imu(self, m: Imu):
        self._inc("imu")
        mag = math.sqrt(m.linear_acceleration.x ** 2 + m.linear_acceleration.y ** 2 + m.linear_acceleration.z ** 2)
        if not math.isfinite(mag) or mag > 50.0:
            self.bad_imu += 1

    def _lookup_tf_provenance(self, stamp_msg, req_s: float) -> dict[str, Any]:
        if stamp_msg is not None:
            try:
                t_acq = Time.from_msg(stamp_msg)
                tf = self.tf_buf.lookup_transform("map", "base_footprint", t_acq, timeout=Duration(seconds=0.0))
                ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
                return {
                    "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                    "mode": "exact", "age_s": round(max(0.0, req_s - ret_s), 4),
                    "available": True,
                    "x": round(float(tf.transform.translation.x), 4),
                    "y": round(float(tf.transform.translation.y), 4),
                }
            except Exception:
                pass
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", Time())
            ret_s = int(tf.header.stamp.sec) + int(tf.header.stamp.nanosec) * 1e-9
            return {
                "requested_sim_s": round(req_s, 4), "returned_sim_s": round(ret_s, 4),
                "mode": "fallback", "age_s": round(abs(req_s - ret_s), 4),
                "available": True,
                "x": round(float(tf.transform.translation.x), 4),
                "y": round(float(tf.transform.translation.y), 4),
            }
        except Exception:
            return {"requested_sim_s": round(req_s, 4), "returned_sim_s": None, "mode": "unavailable", "age_s": None, "available": False}

    def _cb_odom(self, m: Odometry):
        self._inc("odom")
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.2:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_est_t >= 0.2:
            rec = self._lookup_tf_provenance(m.header.stamp, ts)
            self.tf_prov.append(rec)
            if rec["available"]:
                self.est_map_hist.append([round(ts, 4), rec["x"], rec["y"]])
            self._last_est_t = ts

    def _cb_terra(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_terra_t >= 0.2:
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
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "publisher_count": len(info), "nodes": nodes, "gids": gids}
        self.cmd_auth_hist.append(rec)
        return rec

    def topic_gids(self, topic: str) -> tuple[int, list[str], list[str]]:
        info = self.get_publishers_info_by_topic(topic)
        nodes = sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})
        gids = sorted({bytes(p.endpoint_gid).hex() for p in info})
        return len(info), nodes, gids

    def emergency_zero(self):
        self.cmd_pub.publish(Twist())


def _spin_all(nodes: list[Node], dur_s: float):
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur_s:
        for n in nodes:
            rclpy.spin_once(n, timeout_sec=0.02)


def _spawn_full_stack(out_dir: Path, bot: str, sx: float, sy: float, dem: np.ndarray, *, with_nav: bool = True) -> dict[str, subprocess.Popen]:
    bdir = out_dir / bot
    bdir.mkdir(parents=True, exist_ok=True)
    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)

    bridge_cfg = bdir / f"gz_bridge_{bot}.yaml"
    btxt = BRIDGE_TMPL.read_text().replace("{bot_name}", bot)
    if bot != "alpha":
        # Avoid duplicate global /clock publishers causing TF buffer time-jump warnings
        parsed = yaml.safe_load(btxt) or []
        parsed = [e for e in parsed if e.get("ros_topic_name") != "/clock"]
        btxt = yaml.safe_dump(parsed)
    bridge_cfg.write_text(btxt)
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
    if with_nav:
        owned["nav"] = _spawn_owned([
            "ros2", "launch", "bot_navigation", "nav2_trn.launch.py",
            f"namespace:={bot}", "use_sim_time:=true",
            "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05",
        ], bdir / "nav.log")
    return owned


def _stop_bot(bot: str, owned: dict[str, subprocess.Popen]) -> dict[str, Any]:
    cr = {}
    for k in reversed(list(owned.keys())):
        cr[k] = cleanup_owned_group(owned[k].pid, owned[k])
    rr = despawn_and_confirm_strict_v2(bot, "thar_desert")
    return {"cleanup": cr, "removal": rr, "clean": all(v["clean"] for v in cr.values()) and rr.get("absent_confirmed", False)}


def _audit_dual_endpoints(na: RobotTelemetry, nb: RobotTelemetry) -> dict[str, Any]:
    missing_a = []
    missing_b = []
    a_gids: set[str] = set()
    b_gids: set[str] = set()
    for suf in REQUIRED_NS_TOPICS:
        ac, _, ag = na.topic_gids(f"/alpha/{suf}")
        bc, _, bg = nb.topic_gids(f"/beta/{suf}")
        if ac == 0:
            missing_a.append(suf)
        if bc == 0:
            missing_b.append(suf)
        a_gids.update(ag)
        b_gids.update(bg)
    overlap = sorted(a_gids & b_gids)
    return {
        "missing_alpha_topics": missing_a,
        "missing_beta_topics": missing_b,
        "gid_overlap_count": len(overlap),
        "all_endpoints_present_and_isolated": (not missing_a and not missing_b and len(overlap) == 0),
    }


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


def _execute_goals(
    tasks: list[dict[str, Any]],
    all_nodes: list[Node],
    *,
    max_s: float = 95.0,
) -> list[dict[str, Any]]:
    """Run 1 or 2 goals (optionally canceling after `cancel_after_s`), with WatchdogV3 + authority polling."""
    for t in tasks:
        t["node"].nav_cli.wait_for_server(timeout_sec=35.0)
        t["node"].sample_cmd_authority()
        t["wd"] = SimulationWatchdogV3(WatchdogConfigV3(
            max_wall_duration_s=max_s + 20.0,
            max_sim_duration_s=max_s + 20.0,
            immobilization_window_s=24.0,
            telemetry_timeout_s=5.0,
            startup_grace_s=15.0,
        ))
        t["seq"] = 0
        t["t_disp"] = t["node"].sim_now_s()
        t["t_acc"] = None
        t["t_res"] = None
        t["uuid"] = ""
        t["gh"] = None
        t["res_fut"] = None
        t["cancel_fut"] = None
        t["cancel_rc"] = None
        t["status"] = "PENDING"
        t["send_fut"] = t["node"].nav_cli.send_goal_async(_make_goal(t["goal"][0], t["goal"][1], t["start"][0], t["start"][1]))

    t0 = time.monotonic()
    last_auth = 0.0
    min_sep = float("inf")
    while time.monotonic() - t0 < max_s:
        _spin_all(all_nodes, 0.05)
        now = time.monotonic()
        if now - last_auth >= 1.0:
            for n in all_nodes:
                n.sample_cmd_authority()
            last_auth = now
        # Check inter-robot separation if both observers active
        poses_now = []
        for t in tasks:
            with t["obs"].lock:
                cur = dict(t["obs"].samples[-1]) if t["obs"].samples else None
            if cur is not None:
                poses_now.append((cur["x"], cur["y"]))
                t["seq"] += 1
                st_wd = t["wd"].update(TelemetrySampleV3(
                    wall_s=now, sim_s=cur.get("src_sim_s"),
                    gt_x=cur["x"], gt_y=cur["y"], gt_yaw=cur.get("yaw", 0.0),
                    cmd_v=t["node"].last_cmd_v, cmd_w=t["node"].last_cmd_w,
                    telemetry_seq=int(cur.get("seq", t["seq"])),
                ))
                if st_wd.terminated and t["status"] in ("PENDING", "ACTIVE"):
                    if t["gh"] is not None:
                        t["cancel_fut"] = t["gh"].cancel_goal_async()
                    t["status"] = f"WATCHDOG_{st_wd.reason.value}"
                    t["node"].emergency_zero()
        if len(poses_now) == 2:
            min_sep = min(min_sep, math.hypot(poses_now[0][0] - poses_now[1][0], poses_now[0][1] - poses_now[1][1]))

        all_done = True
        for t in tasks:
            if t["gh"] is None and t["send_fut"].done():
                gh = t["send_fut"].result()
                if gh is not None and gh.accepted:
                    t["gh"] = gh
                    t["t_acc"] = t["node"].sim_now_s()
                    t["uuid"] = bytes(gh.goal_id.uuid).hex()
                    t["res_fut"] = gh.get_result_async()
                    t["status"] = "ACTIVE"
                else:
                    t["status"] = "REJECTED"
                    t["t_res"] = t["node"].sim_now_s()
            if t.get("cancel_after_s") is not None and t["status"] == "ACTIVE" and t["cancel_fut"] is None:
                if (now - t0) >= float(t["cancel_after_s"]):
                    t["cancel_fut"] = t["gh"].cancel_goal_async()
            if t["cancel_fut"] is not None and t["cancel_rc"] is None and t["cancel_fut"].done():
                resp = t["cancel_fut"].result()
                t["cancel_rc"] = int(getattr(resp, "return_code", -1))
            if t["res_fut"] is not None and t["t_res"] is None and t["res_fut"].done():
                res = t["res_fut"].result()
                code = int(res.status) if res is not None else -1
                t["status"] = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(code, f"STATUS_{code}")
                t["t_res"] = t["node"].sim_now_s()
            if t["t_res"] is None:
                all_done = False
        if all_done:
            break

    # Causal stop verification window (>=2.8 s post stop_request!)
    results = []
    t_reqs = {}
    for t in tasks:
        with t["obs"].lock:
            t_reqs[t["bot"]] = max((float(s["src_sim_s"]) for s in t["obs"].samples if s.get("src_sim_s") is not None), default=t["node"].sim_now_s())
    _spin_all(all_nodes, 3.0)
    for t in tasks:
        n: RobotTelemetry = t["node"]
        with t["obs"].lock:
            p_all = [dict(s) for s in t["obs"].samples]
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all if s.get("src_sim_s") is not None]
        stop_res = find_earliest_causal_verified_stop(
            n.wheel_mag_hist, gt_ch, t_reqs[t["bot"]], wheel_complete_hist=n.wheel_cmp_hist,
        )
        tl = compute_causal_goal_timeline(
            goal_xy=t["goal"], t_generated=t["t_disp"], t_dispatched=t["t_disp"], t_accepted=t["t_acc"],
            t_terminal=t["t_res"], t_stop_req=t_reqs[t["bot"]],
            p_all=p_all, est_hist=n.est_map_hist, cmd_hist=n.cmd_hist,
            verified_stop_sim_s=stop_res.get("verified_stop_sim_s"),
        )
        gt_end = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t["t_res"] or t_reqs[t["bot"]])), default=(p_all[-1] if p_all else None))
        phys_err = round(math.hypot(gt_end["x"] - t["goal"][0], gt_end["y"] - t["goal"][1]), 4) if gt_end else None
        gt_xy = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all if p.get("src_sim_s") is not None]
        tf_stats = compute_split_tf_rmse(n.tf_prov, gt_xy)
        poly_tl = [(0.0, t["box"], 0)]
        s_pose = [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None]
        cont = evaluate_trajectory_containment(s_pose, poly_tl, bounds=ALPHA_FULL_COLLISION_BOUNDS)
        results.append({
            "robot_id": t["bot"], "status": t["status"], "action_uuid": t["uuid"],
            "cancel_rc": t["cancel_rc"], "goal_xy": list(t["goal"]),
            "phys_err_m": phys_err, "phys_closest_action_m": tl["phys_closest_action_m"],
            "term_stop_verified": bool(stop_res.get("verified_stopped")),
            "stop_verify_latency_s": stop_res.get("stop_verify_latency_s"),
            "timeline": tl, "tf_stats": tf_stats,
            "containment": cont,
            "cmd_vel_max_pubs": max((c["publisher_count"] for c in n.cmd_auth_hist), default=0),
            "min_pair_sep_m": round(min_sep, 4) if math.isfinite(min_sep) else None,
        })
    return results


def _max_disp(obs: StrictGzPoseObserver, xy0: tuple[float, float]) -> float:
    with obs.lock:
        if not obs.samples:
            return -1.0
        return round(max(math.hypot(s["x"] - xy0[0], s["y"] - xy0[1]) for s in obs.samples), 4)


def _dump_bot_params(bot: str, out_dir: Path) -> dict[str, str]:
    res = {}
    for nm, fn in [
        (f"/{bot}/terramechanic_odometry_node", "params_terra.yaml"),
        (f"/{bot}/factor_graph_fuser", "params_fuser.yaml"),
        (f"/{bot}/trn_slam_node", "params_trn.yaml"),
    ]:
        res[nm] = _dump_node_params(nm, out_dir / bot / fn)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=str, default="R1,R2,R3,R4,R5,R6,R7,R8,R9,R10")
    args = ap.parse_args()
    want = {s.strip() for s in args.stages.split(",") if s.strip()}

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"P4_dual_campaign_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    pre_a = preflight_4state_live("alpha", "thar_desert")
    pre_b = preflight_4state_live("beta", "thar_desert")
    print(f"=== [P4 DUAL CAMPAIGN {out_dir.name}] pre_a={pre_a['status']} pre_b={pre_b['status']} ===", flush=True)

    rclpy.init()
    na = RobotTelemetry("alpha", "c")
    nb = RobotTelemetry("beta", "c")
    obs_a = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", "alpha", raw_jsonl_path=out_dir / "alpha_pose.jsonl")
    obs_b = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", "beta", raw_jsonl_path=out_dir / "beta_pose.jsonl")
    owned_a: dict[str, subprocess.Popen] = {}
    owned_b: dict[str, subprocess.Popen] = {}
    sblp_a: subprocess.Popen | None = None
    sblp_b: subprocess.Popen | None = None
    stage_results: list[dict[str, Any]] = []

    try:
        obs_a.start(); obs_b.start()
        owned_a = _spawn_full_stack(out_dir, "alpha", ALPHA_START[0], ALPHA_START[1], dem, with_nav=True)
        owned_b = _spawn_full_stack(out_dir, "beta", BETA_START[0], BETA_START[1], dem, with_nav=True)
        print("Waiting up to 50 s for full dual Nav2 stacks to activate...", flush=True)
        t_ready = time.monotonic()
        ep_ready = None
        while time.monotonic() - t_ready < 50.0:
            _spin_all([na, nb], 1.5)
            ep_ready = _audit_dual_endpoints(na, nb)
            if ep_ready["all_endpoints_present_and_isolated"] and na.counts["scan_obs"] > 0 and nb.counts["scan_obs"] > 0 and na.counts["imu"] > 0 and nb.counts["imu"] > 0:
                break
        print(f"Dual readiness after {time.monotonic()-t_ready:.1f}s: {ep_ready}", flush=True)

        # R1: Stationary full stacks + endpoint audit + runtime param dump
        if "R1" in want:
            print("\n--- R1: Both stationary with full Nav2 stacks ---", flush=True)
            ep = _audit_dual_endpoints(na, nb)
            pa = _dump_bot_params("alpha", out_dir)
            pb = _dump_bot_params("beta", out_dir)
            da = _max_disp(obs_a, ALPHA_START); db = _max_disp(obs_b, BETA_START)
            r1_ok = ep["all_endpoints_present_and_isolated"] and da < 0.35 and db < 0.35 and na.bad_imu == 0 and nb.bad_imu == 0
            stage_results.append({"stage": "R1_both_stationary_full_nav", "pass": r1_ok, "endpoints": ep, "params_a": pa, "params_b": pb, "disp_a": da, "disp_b": db})
            print(f"  R1 pass={r1_ok} ep={ep} disp=({da},{db})", flush=True)

        # R2: Alpha moves while Beta stationary
        if "R2" in want:
            print("\n--- R2: Alpha navigates, Beta stationary ---", flush=True)
            with obs_b.lock: b0 = (obs_b.samples[-1]["x"], obs_b.samples[-1]["y"]) if obs_b.samples else BETA_START
            b_len0 = len(obs_b.samples)
            res = _execute_goals([{"bot": "alpha", "node": na, "obs": obs_a, "start": ALPHA_START, "goal": ALPHA_GOAL, "box": ALPHA_BOX}], [na, nb], max_s=80.0)[0]
            with obs_b.lock: b_move = max((math.hypot(s["x"] - b0[0], s["y"] - b0[1]) for s in obs_b.samples[b_len0:]), default=0.0)
            ok = (res["status"] == "SUCCEEDED" and res["term_stop_verified"] and b_move < 0.15)
            stage_results.append({"stage": "R2_alpha_move_beta_stat", "pass": ok, "alpha": res, "beta_max_move_m": round(b_move, 4)})
            print(f"  R2 pass={ok} alpha={res['status']} phys={res['phys_err_m']}m stop={res['term_stop_verified']} beta_move={b_move:.4f}m", flush=True)
            if not res["term_stop_verified"]:
                raise RuntimeError("Safety halt after R2 stop verification failure")

        # R3: Beta moves while Alpha stationary
        if "R3" in want:
            print("\n--- R3: Beta navigates, Alpha stationary ---", flush=True)
            with obs_a.lock: a0 = (obs_a.samples[-1]["x"], obs_a.samples[-1]["y"]) if obs_a.samples else ALPHA_START
            a_len0 = len(obs_a.samples)
            res = _execute_goals([{"bot": "beta", "node": nb, "obs": obs_b, "start": BETA_START, "goal": BETA_GOAL, "box": BETA_BOX}], [na, nb], max_s=80.0)[0]
            with obs_a.lock: a_move = max((math.hypot(s["x"] - a0[0], s["y"] - a0[1]) for s in obs_a.samples[a_len0:]), default=0.0)
            ok = (res["status"] == "SUCCEEDED" and res["term_stop_verified"] and a_move < 0.15)
            stage_results.append({"stage": "R3_beta_move_alpha_stat", "pass": ok, "beta": res, "alpha_max_move_m": round(a_move, 4)})
            print(f"  R3 pass={ok} beta={res['status']} phys={res['phys_err_m']}m stop={res['term_stop_verified']} alpha_move={a_move:.4f}m", flush=True)
            if not res["term_stop_verified"]:
                raise RuntimeError("Safety halt after R3 stop verification failure")

        # R4: Alpha cancel while Beta stationary
        if "R4" in want:
            print("\n--- R4: Alpha cancel accepted action, Beta stationary ---", flush=True)
            res = _execute_goals([{"bot": "alpha", "node": na, "obs": obs_a, "start": ALPHA_START, "goal": (15.0, -2.5), "box": ALPHA_BOX, "cancel_after_s": 4.0}], [na, nb], max_s=35.0)[0]
            ok = (res["status"] == "CANCELED" and res["cancel_rc"] == 0 and res["term_stop_verified"])
            stage_results.append({"stage": "R4_alpha_cancel", "pass": ok, "alpha": res})
            print(f"  R4 pass={ok} status={res['status']} cancel_rc={res['cancel_rc']} stop={res['term_stop_verified']}", flush=True)

        # R5: Beta cancel while Alpha stationary
        if "R5" in want:
            print("\n--- R5: Beta cancel accepted action, Alpha stationary ---", flush=True)
            res = _execute_goals([{"bot": "beta", "node": nb, "obs": obs_b, "start": BETA_START, "goal": (45.0, -12.5), "box": BETA_BOX, "cancel_after_s": 4.0}], [na, nb], max_s=35.0)[0]
            ok = (res["status"] == "CANCELED" and res["cancel_rc"] == 0 and res["term_stop_verified"])
            stage_results.append({"stage": "R5_beta_cancel", "pass": ok, "beta": res})
            print(f"  R5 pass={ok} status={res['status']} cancel_rc={res['cancel_rc']} stop={res['term_stop_verified']}", flush=True)

        # R6: Both accepted SBLP sessions; terminate Beta, Alpha stays ACTIVE!
        if "R6" in want:
            print("\n--- R6: Independent SBLP terminate with accepted Nav2 actions ---", flush=True)
            na.sblp_events.clear(); nb.sblp_events.clear(); na.sblp_states.clear(); nb.sblp_states.clear()
            sblp_a = _spawn_owned(["ros2", "launch", "sblp_planner", "sblp_nav2.launch.py", "namespace:=alpha", "use_sim_time:=true", "seed:=42", "session_id:=r6_alpha", "l_min:=8.0", "l_max:=15.0"], out_dir / "sblp_alpha.log")
            sblp_b = _spawn_owned(["ros2", "launch", "sblp_planner", "sblp_nav2.launch.py", "namespace:=beta", "use_sim_time:=true", "seed:=101", "session_id:=r6_beta", "l_min:=8.0", "l_max:=15.0"], out_dir / "sblp_beta.log")
            t_w = time.monotonic()
            while time.monotonic() - t_w < 20.0:
                _spin_all([na, nb], 0.1)
                a_acc = any(e.get("event") == "ACCEPTED" for e in na.sblp_events)
                b_acc = any(e.get("event") == "ACCEPTED" for e in nb.sblp_events)
                if a_acc and b_acc:
                    break
            a_acc = any(e.get("event") == "ACCEPTED" for e in na.sblp_events)
            b_acc = any(e.get("event") == "ACCEPTED" for e in nb.sblp_events)
            fut = nb.term_cli.call_async(Trigger.Request())
            t_w = time.monotonic()
            while not fut.done() and time.monotonic() - t_w < 5.0:
                _spin_all([na, nb], 0.05)
            term_b_ok = bool(fut.done() and fut.result() and fut.result().success)
            _spin_all([na, nb], 2.5)
            sa = na.sblp_states[-1].get("state") if na.sblp_states else None
            sb = nb.sblp_states[-1].get("state") if nb.sblp_states else None
            # Cleanly terminate Alpha too before R7
            fa = na.term_cli.call_async(Trigger.Request())
            t_w = time.monotonic()
            while not fa.done() and time.monotonic() - t_w < 5.0:
                _spin_all([na, nb], 0.05)
            _spin_all([na, nb], 2.0)
            cleanup_owned_group(sblp_a.pid, sblp_a); sblp_a = None
            cleanup_owned_group(sblp_b.pid, sblp_b); sblp_b = None
            ok = (a_acc and b_acc and term_b_ok and sb == "TERMINATED" and sa == "ACTIVE")
            stage_results.append({"stage": "R6_isolated_sblp_terminate", "pass": ok, "alpha_accepted": a_acc, "beta_accepted": b_acc, "term_b_ok": term_b_ok, "alpha_state": sa, "beta_state": sb})
            print(f"  R6 pass={ok} acc=({a_acc},{b_acc}) states=({sa},{sb})", flush=True)

        # R7: Interrupt Beta's bridge sensor stream; Alpha stays continuous!
        if "R7" in want:
            print("\n--- R7: Interrupt Beta bridge sensor stream ---", flush=True)
            cleanup_owned_group(owned_b["bridge"].pid, owned_b["bridge"])
            owned_b.pop("bridge", None)
            _spin_all([na, nb], 0.5)
            ca0 = dict(na.counts); cb0 = dict(nb.counts)
            _spin_all([na, nb], 3.0)
            da = {k: na.counts[k] - ca0[k] for k in ca0}
            db = {k: nb.counts[k] - cb0[k] for k in cb0}
            ok = (da["imu"] > 0 and da["odom"] > 0 and db["imu"] == 0)
            stage_results.append({"stage": "R7_beta_stream_interrupt", "pass": ok, "alpha_deltas": da, "beta_deltas": db})
            print(f"  R7 pass={ok} alpha_imu={da['imu']} beta_imu={db['imu']}", flush=True)

        # R8: Separate independent D5 (despawn Beta) and D6 (reintroduce Beta) while Alpha healthy!
        if "R8" in want:
            print("\n--- R8: Independent D5 despawn & D6 reintroduce Beta ---", flush=True)
            st_b = _stop_bot("beta", owned_b); owned_b = {}
            _spin_all([na, nb], 0.5)
            ca5 = dict(na.counts)
            _spin_all([na, nb], 3.0)
            da5 = na.counts["imu"] - ca5["imu"]
            gz_d5 = {"b_imu_post_remove": _gz_pub_count("/beta/imu", "gz.msgs.IMU"), "b_navsat_post_remove": _gz_pub_count("/beta/navsat", "gz.msgs.NavSat")}
            # Separate fresh D6 measurement
            owned_b = _spawn_full_stack(out_dir, "beta", BETA_START[0], BETA_START[1], dem, with_nav=True)
            _spin_all([na, nb], 18.0)
            ca6 = dict(na.counts); cb6 = dict(nb.counts)
            _spin_all([na, nb], 3.0)
            da6 = na.counts["imu"] - ca6["imu"]; db6 = nb.counts["imu"] - cb6["imu"]
            gz_d6 = {"a_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"), "b_imu": _gz_pub_count("/beta/imu", "gz.msgs.IMU")}
            ok = (st_b["clean"] and da5 > 0 and da6 > 0 and db6 > 0 and gz_d5["b_imu_post_remove"] == 0 and gz_d6["a_imu"] == 1 and gz_d6["b_imu"] == 1)
            stage_results.append({"stage": "R8_despawn_and_reintroduce_beta", "pass": ok, "d5_alpha_imu": da5, "d5_gz": gz_d5, "d6_alpha_imu": da6, "d6_beta_imu": db6, "d6_gz": gz_d6})
            print(f"  R8 pass={ok} d5_gz={gz_d5} d6_imu=({da6},{db6}) d6_gz={gz_d6}", flush=True)

        # R9: Simultaneous navigation inside disjoint boxes!
        if "R9" in want:
            print("\n--- R9: Simultaneous dual-robot navigation (disjoint boxes) ---", flush=True)
            with obs_a.lock: sa_xy = (obs_a.samples[-1]["x"], obs_a.samples[-1]["y"]) if obs_a.samples else ALPHA_START
            with obs_b.lock: sb_xy = (obs_b.samples[-1]["x"], obs_b.samples[-1]["y"]) if obs_b.samples else BETA_START
            g_a = (sa_xy[0] + 6.0, sa_xy[1] - 1.8)
            g_b = (sb_xy[0] + 6.0, sb_xy[1] - 1.8)
            res = _execute_goals([
                {"bot": "alpha", "node": na, "obs": obs_a, "start": sa_xy, "goal": g_a, "box": ALPHA_BOX},
                {"bot": "beta", "node": nb, "obs": obs_b, "start": sb_xy, "goal": g_b, "box": BETA_BOX},
            ], [na, nb], max_s=80.0)
            ok = all(r["status"] == "SUCCEEDED" and r["term_stop_verified"] and r["containment"]["movement_induced_crossings"] == 0 for r in res)
            stage_results.append({"stage": "R9_simultaneous_nav_1", "pass": ok, "alpha": res[0], "beta": res[1]})
            print(f"  R9 pass={ok} a=({res[0]['status']},{res[0]['phys_err_m']}m) b=({res[1]['status']},{res[1]['phys_err_m']}m) min_sep={res[0]['min_pair_sep_m']}m", flush=True)

        # R10: Repeat simultaneous navigation (forward eastbound inside disjoint boxes!)
        if "R10" in want:
            print("\n--- R10: Repeat simultaneous dual-robot navigation ---", flush=True)
            with obs_a.lock: sa_xy = (obs_a.samples[-1]["x"], obs_a.samples[-1]["y"]) if obs_a.samples else ALPHA_START
            with obs_b.lock: sb_xy = (obs_b.samples[-1]["x"], obs_b.samples[-1]["y"]) if obs_b.samples else BETA_START
            g_a = (min(16.0, sa_xy[0] + 6.0), sa_xy[1] - 1.5)
            g_b = (min(48.0, sb_xy[0] + 6.0), sb_xy[1] - 1.5)
            res = _execute_goals([
                {"bot": "alpha", "node": na, "obs": obs_a, "start": sa_xy, "goal": g_a, "box": ALPHA_BOX},
                {"bot": "beta", "node": nb, "obs": obs_b, "start": sb_xy, "goal": g_b, "box": BETA_BOX},
            ], [na, nb], max_s=95.0)
            ok = all(r["status"] == "SUCCEEDED" and r["term_stop_verified"] and r["containment"]["movement_induced_crossings"] == 0 for r in res)
            stage_results.append({"stage": "R10_simultaneous_nav_2", "pass": ok, "alpha": res[0], "beta": res[1]})
            print(f"  R10 pass={ok} a=({res[0]['status']},{res[0]['phys_err_m']}m) b=({res[1]['status']},{res[1]['phys_err_m']}m) min_sep={res[0]['min_pair_sep_m']}m", flush=True)

        # Save per-robot raw traces for replay v4!
        for n, b in [(na, "alpha"), (nb, "beta")]:
            (out_dir / f"{b}_trace.json").write_text(json.dumps({
                "odom_hist": n.odom_hist, "terra_hist": n.terra_hist, "est_map_hist": n.est_map_hist,
                "tf_provenance": n.tf_prov, "cmd_hist": n.cmd_hist, "cmd_auth_hist": n.cmd_auth_hist,
                "wheel_mag_hist": n.wheel_mag_hist, "wheel_cmp_hist": n.wheel_cmp_hist,
            }) + "\n")
    finally:
        if sblp_a is not None:
            cleanup_owned_group(sblp_a.pid, sblp_a)
        if sblp_b is not None:
            cleanup_owned_group(sblp_b.pid, sblp_b)
        if owned_b:
            _stop_bot("beta", owned_b)
        if owned_a:
            _stop_bot("alpha", owned_a)
        obs_a.stop(); obs_b.stop()
        na.destroy_node(); nb.destroy_node()
        rclpy.shutdown()

    post_a = despawn_and_confirm_strict_v2("alpha", "thar_desert")
    post_b = despawn_and_confirm_strict_v2("beta", "thar_desert")
    final_gz = {
        "alpha_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"),
        "beta_imu": _gz_pub_count("/beta/imu", "gz.msgs.IMU"),
        "alpha_navsat": _gz_pub_count("/alpha/navsat", "gz.msgs.NavSat"),
        "beta_navsat": _gz_pub_count("/beta/navsat", "gz.msgs.NavSat"),
    }
    summ = {
        "exp_id": out_dir.name, "code_commit": commit,
        "preflight_alpha": pre_a, "preflight_beta": pre_b,
        "stages": stage_results,
        "passed": sum(1 for s in stage_results if s["pass"]),
        "total": len(stage_results),
        "post_alpha_absent": post_a.get("absent_confirmed", False),
        "post_beta_absent": post_b.get("absent_confirmed", False),
        "final_gz_pubs": final_gz,
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(f"\n=== P4 DUAL CAMPAIGN DONE: {summ['passed']}/{summ['total']} passed | gz_post={final_gz} ===", flush=True)
    return 0 if summ["passed"] == summ["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
