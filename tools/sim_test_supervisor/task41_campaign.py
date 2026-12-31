#!/usr/bin/env python3
"""Task 41 P5/P6/P7: Corrected global-DEM coordinate contract closed-loop
natural-obstacle regression + continuous multi-waypoint single-robot SBLP.

Key upgrades over Task 40:
  - Passes configured one-time startup prior (`initial_map_x=sx`, `initial_map_y=sy`,
    `initial_map_z=0.0`, `initial_map_yaw=0.0`) to `terramechanic_localization.launch.py`.
  - Dispatches Nav2 goals directly in global `map` coordinates `(gx, gy)` (NO `gx - sx` hack).
  - Reuses the established `verify_sustained_stop()` (4 individual wheels, 0.05 rad/s,
    >=1.0 s simultaneous wheel+chassis source-stamped window, independent of action status).
  - Reuses the established `SimulationWatchdogV3` throughout every moving experiment.
  - Uses explicit 4-state `preflight_4state_live()` (`PASS`/`PASS_WITH_WARNING`/`BLOCKED`/`INCONCLUSIVE`).
  - Separates read-only observation from emergency zero-command publishing.
  - Records FULL non-truncated `cmd_hist`, `wheel_hist`, `odom_hist`, `gt_hist`, `obs_hist`,
    `diag_hist`, and `watchdog_states`.
  - Runs continuous multi-waypoint single-robot SBLP sessions without resetting localization.
  - Ground truth remains strictly evaluation-only (and simulation safety watchdog).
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
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task41_coordinate_and_continuous_navigation"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from nav_supervisor import check_command_authority, verify_sustained_stop  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at, _pc2_xyz_meta  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    check_motion_permission,
    check_pose_settled_strict,
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
)
from task40_guards import check_single_obstacle_pipeline, gz_topic_info_parsed, parse_ros_topic_info_v  # noqa: E402
from task41_utils import preflight_4state_live  # noqa: E402
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402

REQUIRED_WHEELS = (
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
)


def _spawn_owned(cmd: list[str], log_path: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)


def _ros_info_text(topic: str) -> str:
    try:
        r = subprocess.run(["ros2", "topic", "info", "-v", topic], capture_output=True, text=True, timeout=8)
        return (r.stdout + r.stderr).strip()
    except Exception as exc:
        return str(exc)


def _status_name(code: int | None) -> str:
    m = {
        GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
        GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
        GoalStatus.STATUS_EXECUTING: "EXECUTING",
        GoalStatus.STATUS_CANCELING: "CANCELING",
        GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
        GoalStatus.STATUS_CANCELED: "CANCELED",
        GoalStatus.STATUS_ABORTED: "ABORTED",
    }
    return m.get(code, f"CODE_{code}") if code is not None else "TIMEOUT"


def _msg_stamp_s(msg) -> float | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None:
        return None
    val = int(st.sec) + int(st.nanosec) * 1e-9
    return val if val > 0.0 else None


class ReadOnlyNavObserver(Node):
    """Strictly read-only observer during normal operation (NO /cmd_vel publisher created here!)."""

    def __init__(self, tag: str):
        super().__init__(
            f"task41_ro_obs_{tag}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)

        self.odom_hist: list[tuple[float, float, float]] = []
        self.cmd_hist: list[tuple[float, float, float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.obs_pt_counts: list[int] = []
        self.obs_min_ranges: list[float] = []
        self.diag_hist: list[dict[str, Any]] = []
        self.imu_raw_cnt = 0
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self.trn_corr_cnt = 0

        self.create_subscription(Odometry, "/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Twist, "/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, "/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
        self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)
        self.create_subscription(Imu, "/imu", self._cb_imu, rq)
        self.create_subscription(String, "/fuser/correction_diag", lambda _: setattr(self, "trn_corr_cnt", self.trn_corr_cnt + 1), rq)

    def _cb_odom(self, m: Odometry):
        ts = _msg_stamp_s(m) or time.monotonic()
        self.odom_hist.append((ts, float(m.pose.pose.position.x), float(m.pose.pose.position.y)))

    def _cb_cmd(self, m: Twist):
        t = self.get_clock().now().nanoseconds * 1e-9
        vx, wz = float(m.linear.x), float(m.angular.z)
        self.last_cmd_v, self.last_cmd_w = vx, wz
        self.cmd_hist.append((t, vx, wz))

    def _cb_js(self, m: JointState):
        ts = _msg_stamp_s(m)
        if ts is None or not m.name or not m.velocity:
            return
        vmap = {n: float(v) for n, v in zip(m.name, m.velocity)}
        if all(w in vmap and math.isfinite(vmap[w]) for w in REQUIRED_WHEELS):
            mx = max(abs(vmap[w]) for w in REQUIRED_WHEELS)
            self.wheel_mag_hist.append((ts, mx))
            self.wheel_cmp_hist.append((ts, {w: vmap[w] for w in REQUIRED_WHEELS}))

    def _cb_obs(self, m: PointCloud2):
        xyz, _ = _pc2_xyz_meta(m)
        n = int(xyz.shape[0])
        self.obs_pt_counts.append(n)
        if n > 0:
            self.obs_min_ranges.append(float(np.min(np.linalg.norm(xyz[:, :2], axis=1))))

    def _cb_diag(self, m: String):
        try:
            d = json.loads(m.data)
            self.diag_hist.append({
                "stamp_ns": d.get("stamp_ns"),
                "tf_mode": d.get("tf_mode"),
                "tf_tx": d.get("tf_tx"),
                "tf_ty": d.get("tf_ty"),
                "tf_drops": d.get("tf_exact_unavailable_drops"),
                "obs_pts": d.get("obstacle_points"),
                "dem_off": d.get("dem_offset_m"),
            })
        except Exception:
            pass

    def _cb_imu(self, m: Imu):
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        self.imu_raw_cnt += 1
        if self._last_imu_ns is not None and ns == self._last_imu_ns:
            self.imu_dup_cnt += 1
        self._last_imu_ns = ns

    def current_map_pose(self) -> tuple[float, float] | None:
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", rclpy.time.Time())
            return (float(tf.transform.translation.x), float(tf.transform.translation.y))
        except Exception:
            return None


def _emergency_zero_burst():
    """Separate emergency stop publisher — NEVER exists during normal observation!"""
    tmp = Node(f"task41_emergency_stop_{int(time.time()*1000)%100000}")
    pub = tmp.create_publisher(Twist, "/cmd_vel", 10)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.3:
        pub.publish(Twist())
        time.sleep(0.05)
    tmp.destroy_node()


SINGLE_FIXTURES = [
    ("A1_clear_short_latest", "A", 0.0, 0.0, 6.0, 0.0, False, 35.0),
    ("A1_clear_short_acq_tf", "A", 0.0, 0.0, 6.0, 0.0, True, 35.0),
    ("A2_clear_curved_latest", "A", 0.0, 0.0, 5.0, 3.5, False, 40.0),
    ("A2_clear_curved_acq_tf", "A", 0.0, 0.0, 5.0, 3.5, True, 40.0),
    ("A3_sloped_sand", "A", -2.0, 58.0, 4.0, 58.0, False, 35.0),
    ("B1_boulders", "B", 74.0, 86.0, 82.0, 86.0, False, 40.0),
    ("B2_bushes", "B", 70.0, -78.0, 78.0, -78.0, False, 40.0),
    ("B3_succulents", "B", 38.0, -82.0, 46.0, -82.0, False, 40.0),
    ("B4_yucca_agave", "B", -62.0, 30.0, -54.0, 30.0, False, 40.0),
    ("B5_dracaena", "B", 86.0, 58.0, 94.0, 58.0, False, 40.0),
    ("B6_mixed_veg", "B", 86.0, 46.0, 94.0, 46.0, False, 40.0),
    ("C1_task13_region", "C", 11.0, 0.9, 18.0, 0.9, False, 40.0),
]

SBLP_SESSIONS = [
    ("SBLP_seed42", 42, 0.0, 0.0, [(6.0, 0.0), (11.0, 3.0), (15.0, -1.0)]),
    ("SBLP_seed101", 101, 0.0, 0.0, [(5.0, 3.0), (10.0, 0.5), (14.0, 4.0)]),
]


def _run_waypoints_session(
    name: str,
    group: str,
    sx: float,
    sy: float,
    waypoints: list[tuple[float, float]],
    acq_tf: bool,
    timeout_per_wp_s: float,
    dem: np.ndarray,
    commit: str,
    seed: int | None = None,
) -> dict[str, Any]:
    bot = "alpha"
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{name}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [{exp_id}] start=({sx},{sy}) wps={waypoints} acq_tf={acq_tf} pre={pre['status']} ===", flush=True)

    if not pre["permitted"]:
        s = {"exp_id": exp_id, "fixture": name, "group": group, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        return s

    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)
    bridge_cfg = out_dir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(BRIDGE_TMPL.read_text().replace("{bot_name}", bot))
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = out_dir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = out_dir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    node = None
    settled_ok = False
    settled_reason = "not_checked"
    start_gt = None
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}
    wp_results: list[dict[str, Any]] = []
    wp_stop_windows: list[dict[str, Any]] = []
    cmd_auth_info: dict[str, Any] = {}
    wd_reason = None
    fallback_invoked = False
    sp_imu_pubs = None
    obs_pipe_ok = False
    obs_pub_cnt = None
    wd_history: list[str] = []

    try:
        obs.start()
        owned["rsp"] = _spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args", "--params-file", str(ry)], out_dir / "rsp.log")
        owned["bridge"] = _spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log")
        sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(up), "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z)], out_dir / "spawn.log")
        owned["spawn"] = sp
        try:
            rc = sp.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            cleanup_owned_group(sp.pid, sp)
            rc = -999
        cleanup_owned_group(sp.pid, sp)
        owned.pop("spawn", None)
        assert rc == 0 and "Entity creation successful" in (out_dir / "spawn.log").read_text(errors="replace"), f"Spawn failed rc={rc}"

        # P0 FIX: Pass configured one-time startup map prior (NO continuous GT feedback!)
        owned["loc"] = _spawn_owned(
            [
                "ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
                f"bot_name:={bot}", "use_sim_time:=true", "launch_visualizer:=false",
                "enable_timing_diagnostics:=true", "publish_diagnostics:=true",
                f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
            ],
            out_dir / "loc.log",
        )
        owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"], out_dir / "controller.log")
        owned["nav"] = _spawn_owned(["ros2", "launch", "bot_navigation", "nav2_trn.launch.py", "use_sim_time:=true", f"use_acquisition_time_tf:={'true' if acq_tf else 'false'}", "tf_wait_timeout_s:=0.05"], out_dir / "nav.log")

        t_w = time.monotonic()
        while time.monotonic() - t_w < 22.0:
            time.sleep(0.25)
            if time.monotonic() - t_w < 12.0:
                continue
            with obs.lock:
                ok_s, det_s, rsn_s = check_pose_settled_strict(obs.samples, window_n=25, min_duration_s=0.4, max_dz_m=0.005, max_dxy_m=0.005, max_age_s=0.5, now_wall_s=time.monotonic(), requested_xy=(sx, sy), max_spawn_xy_err_m=0.5, require_entity_id=True, require_quat=True)
            settled_reason = rsn_s
            if ok_s and det_s is not None:
                settled_ok = True
                start_gt = det_s
                break

        ok_gi, gi_info, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        sp_imu_pubs = gi_info["publisher_count"] if ok_gi else None
        obs_pipe_ok, obs_info, _ = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))
        obs_pub_cnt = obs_info.get("publisher_count")
        cmd_auth_info = parse_ros_topic_info_v(_ros_info_text("/cmd_vel"))

        perm = check_motion_permission(settled_ok, settled_reason, preflight_verdict=pre["status"], imu_pub_ok=(sp_imu_pubs == 1), obs_pipe_ok=obs_pipe_ok)
        node = ReadOnlyNavObserver(f"{int(time.time()*1000)%1000000}")

        if not perm["permitted"]:
            print(f"  ABORT {exp_id}: {perm['aborted_reason']}", flush=True)
        else:
            ready = node.nav_client.wait_for_server(timeout_sec=15.0)
            if not ready:
                wp_results.append({"wp_idx": 0, "status": "NAV2_UNAVAILABLE"})
            else:
                for wi, (gx, gy) in enumerate(waypoints):
                    # Real WatchdogV3 per waypoint!
                    wd = SimulationWatchdogV3(WatchdogConfigV3(
                        max_wall_duration_s=timeout_per_wp_s + 5.0,
                        max_sim_duration_s=timeout_per_wp_s + 5.0,
                        immobilization_window_s=8.0,
                        telemetry_timeout_s=3.0,
                        startup_grace_s=3.0,
                    ))
                    goal = NavigateToPose.Goal()
                    goal.pose = PoseStamped()
                    goal.pose.header.frame_id = "map"
                    goal.pose.header.stamp = node.get_clock().now().to_msg()
                    # GLOBAL map coordinates — NO `gx - sx` hack!
                    goal.pose.pose.position.x = float(gx)
                    goal.pose.pose.position.y = float(gy)
                    goal.pose.pose.orientation.w = 1.0

                    t_dispatch = time.monotonic()
                    send_fut = node.nav_client.send_goal_async(goal)
                    while not send_fut.done() and time.monotonic() - t_dispatch < 5.0:
                        rclpy.spin_once(node, timeout_sec=0.05)
                    gh = send_fut.result() if send_fut.done() else None
                    if gh is None or not gh.accepted:
                        wp_results.append({"wp_idx": wi, "req_goal_xy": [gx, gy], "status": "GOAL_REJECTED"})
                        break

                    uuid_hex = bytes(gh.goal_id.uuid).hex()
                    res_fut = gh.get_result_async()
                    t_go = time.monotonic()
                    seq = 0
                    wp_wd_reason = None
                    min_phys_dist = float("inf")
                    while not res_fut.done() and (time.monotonic() - t_go) < timeout_per_wp_s:
                        rclpy.spin_once(node, timeout_sec=0.05)
                        seq += 1
                        with obs.lock:
                            cur = dict(obs.samples[-1]) if obs.samples else None
                        if cur is not None:
                            min_phys_dist = min(min_phys_dist, math.hypot(cur["x"] - gx, cur["y"] - gy))
                            st_wd = wd.update(TelemetrySampleV3(
                                wall_s=time.monotonic(),
                                sim_s=cur.get("src_sim_s"),
                                gt_x=cur["x"], gt_y=cur["y"], gt_yaw=cur.get("yaw", 0.0),
                                cmd_v=node.last_cmd_v, cmd_w=node.last_cmd_w,
                                telemetry_seq=int(cur.get("seq", seq)),
                            ))
                            if not wd_history or wd_history[-1] != st_wd.reason.value:
                                wd_history.append(st_wd.reason.value)
                            if st_wd.terminated:
                                wp_wd_reason = st_wd.reason.value
                                wd_reason = wp_wd_reason
                                gh.cancel_goal_async()
                                break

                    if res_fut.done():
                        st_name = _status_name(res_fut.result().status)
                    elif wp_wd_reason is not None:
                        st_name = f"WATCHDOG_{wp_wd_reason.upper()}"
                    else:
                        st_name = "TIMEOUT"
                        gh.cancel_goal_async()

                    t_stop_req = node.get_clock().now().nanoseconds * 1e-9
                    # Capture >=1.4 s post-terminal wheel+chassis window for real verify_sustained_stop!
                    t_set = time.monotonic()
                    while time.monotonic() - t_set < 1.5:
                        rclpy.spin_once(node, timeout_sec=0.05)
                    t_eval = node.get_clock().now().nanoseconds * 1e-9

                    with obs.lock:
                        p_now = [dict(s) for s in obs.samples]
                    gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_now if s.get("src_sim_s") is not None]
                    stop_res = verify_sustained_stop(
                        node.wheel_mag_hist, gt_ch, t_stop_req,
                        eval_t=t_eval, wheel_complete_hist=node.wheel_cmp_hist,
                        chassis_stamp_source="gz_source_stamp",
                    )
                    if not stop_res["verified_stopped"]:
                        fallback_invoked = True
                        _emergency_zero_burst()

                    gt_end = p_now[-1] if p_now else None
                    est_end = node.current_map_pose()
                    phys_err = math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) if gt_end else None
                    est_err = math.hypot(est_end[0] - gx, est_end[1] - gy) if est_end else None
                    loc_disc = math.hypot(gt_end["x"] - est_end[0], gt_end["y"] - est_end[1]) if (gt_end and est_end) else None

                    wp_stop_windows.append({
                        "wp_idx": wi,
                        "req_goal_xy": [gx, gy],
                        "t_stop_req": t_stop_req,
                        "t_eval": t_eval,
                        "status": st_name,
                    })
                    wp_results.append({
                        "wp_idx": wi,
                        "seed": seed,
                        "uuid": uuid_hex,
                        "req_goal_xy": [gx, gy],
                        "status": st_name,
                        "watchdog_reason": wp_wd_reason,
                        "phys_closest_m": round(min_phys_dist, 4) if math.isfinite(min_phys_dist) else None,
                        "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
                        "est_err_m": round(est_err, 4) if est_err is not None else None,
                        "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
                        "phys_arrived_1m": bool(phys_err is not None and phys_err <= 1.0),
                        "phys_arrived_2m": bool(phys_err is not None and phys_err <= 2.0),
                        "stop_verified": bool(stop_res["verified_stopped"]),
                        "stop_reason": stop_res["reason"],
                        "wheel_verified": bool(stop_res["wheel_verified"]),
                        "chassis_verified": bool(stop_res["chassis_verified"]),
                        "gt_end_xy": [round(gt_end["x"], 4), round(gt_end["y"], 4)] if gt_end else None,
                        "est_end_xy": [round(est_end[0], 4), round(est_end[1], 4)] if est_end else None,
                    })
                    if st_name != "SUCCEEDED":
                        break

        # Save FULL non-truncated replayable trace!
        with obs.lock:
            p_all = [dict(s) for s in obs.samples]
        path_len = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
        (out_dir / "full_trace.json").write_text(json.dumps({
            "odom_hist": node.odom_hist,
            "cmd_hist": node.cmd_hist,
            "wheel_mag_hist": node.wheel_mag_hist,
            "wheel_cmp_hist": node.wheel_cmp_hist,
            "obs_pt_counts": node.obs_pt_counts,
            "obs_min_ranges": node.obs_min_ranges,
            "diag_hist": node.diag_hist,
            "wd_history": wd_history,
            "wp_stop_windows": wp_stop_windows,
        }) + "\n")

        first_diag = node.diag_hist[0] if node.diag_hist else None
        last_diag = node.diag_hist[-1] if node.diag_hist else None
        summary = {
            "exp_id": exp_id, "fixture": name, "group": group, "seed": seed,
            "acq_tf_enabled": acq_tf, "code_commit": commit, "preflight": pre,
            "initial_map_prior": [sx, sy, 0.0, 0.0],
            "req_start_xy": [sx, sy], "waypoints": [list(w) for w in waypoints],
            "obs_start_xy": [round(start_gt["x"], 4), round(start_gt["y"], 4)] if start_gt else None,
            "path_length_gt_m": round(path_len, 4),
            "spawned_gz_imu_pubs": sp_imu_pubs,
            "obs_pipeline_ok": obs_pipe_ok,
            "obs_pub_count_measured": obs_pub_cnt,
            "cmd_vel_publisher_count": cmd_auth_info.get("publisher_count"),
            "cmd_vel_publisher_nodes": cmd_auth_info.get("publisher_nodes"),
            "imu_raw_cnt": node.imu_raw_cnt, "imu_dup_cnt": node.imu_dup_cnt,
            "trn_corr_cnt": node.trn_corr_cnt,
            "diag_first_xy": [first_diag.get("tf_tx"), first_diag.get("tf_ty")] if first_diag else None,
            "diag_last_xy": [last_diag.get("tf_tx"), last_diag.get("tf_ty")] if last_diag else None,
            "diag_tf_modes": sorted({d["tf_mode"] for d in node.diag_hist if d.get("tf_mode")}),
            "tf_exact_unavailable_drops": max((int(d.get("tf_drops") or 0) for d in node.diag_hist), default=0),
            "obs_pts_median": float(np.median(node.obs_pt_counts)) if node.obs_pt_counts else 0.0,
            "obs_min_range_m": round(min(node.obs_min_ranges), 3) if node.obs_min_ranges else None,
            "settled_ok": settled_ok, "perm": perm,
            "wd_reason": wd_reason, "fallback_stop_invoked": fallback_invoked,
            "wp_results": wp_results,
            "session_all_succeeded": len(wp_results) == len(waypoints) and all(w.get("status") == "SUCCEEDED" for w in wp_results),
            "session_all_phys_2m": len(wp_results) == len(waypoints) and all(w.get("phys_arrived_2m") for w in wp_results),
            "session_all_stop_verified": len(wp_results) == len(waypoints) and all(w.get("stop_verified") for w in wp_results),
        }
        node.destroy_node()
        node = None
    finally:
        if node is not None:
            node.destroy_node()
        obs.stop()
        for k in reversed(list(owned.keys())):
            cleanup_report[k] = cleanup_owned_group(owned[k].pid, owned[k])
        rem_report = despawn_and_confirm_strict_v2(bot, "thar_desert")

    summary["cleanup_report"] = cleanup_report
    summary["removal_report"] = rem_report
    summary["all_cleanup_clean"] = all(v["clean"] for v in cleanup_report.values()) and rem_report.get("absent_confirmed", False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    last_w = wp_results[-1] if wp_results else {}
    print(f"  DONE {exp_id}: wps={len(wp_results)}/{len(waypoints)} ok={summary['session_all_succeeded']} last={last_w.get('status')} phys={last_w.get('phys_err_m')}m est={last_w.get('est_err_m')}m loc_disc={last_w.get('loc_disc_m')}m stop={last_w.get('stop_verified')} diag_xy0={summary['diag_first_xy']} imu_dup={summary['imu_dup_cnt']} clean={summary['all_cleanup_clean']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "sblp", "all"], default="all")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    single_res, sblp_res = [], []
    rclpy.init()
    try:
        if args.mode in ("single", "all"):
            for nm, grp, sx, sy, gx, gy, acq, to_s in SINGLE_FIXTURES:
                single_res.append(_run_waypoints_session(nm, grp, sx, sy, [(gx, gy)], acq, to_s, dem, commit))
        if args.mode in ("sblp", "all"):
            for nm, seed, sx, sy, wps in SBLP_SESSIONS:
                sblp_res.append(_run_waypoints_session(nm, "SBLP", sx, sy, wps, False, 40.0, dem, commit, seed=seed))
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    if single_res:
        (OUT_ROOT / "single_nav_index.json").write_text(json.dumps(single_res, indent=2) + "\n")
    if sblp_res:
        (OUT_ROOT / "sblp_sessions_index.json").write_text(json.dumps(sblp_res, indent=2) + "\n")
    print(f"\nTASK 41 CAMPAIGN COMPLETE: single={len(single_res)} sblp={len(sblp_res)}")


if __name__ == "__main__":
    main()
