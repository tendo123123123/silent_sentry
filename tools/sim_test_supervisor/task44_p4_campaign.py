#!/usr/bin/env python3
"""Task 44 P2/P3/P4: Controlled identical-coordinate first-leg route comparison
(`zero_delta_debounce_s=0.0` baseline vs single-mechanism `0.10` candidate).

No seed-specific offsets, no GT feedback into production, no loosened tolerances.
Uses `localization_profile:=task24`, `use_sim_time:=true`, `launch_visualizer:=false`.
Non-blocking background parameter dump keeps `/cmd_vel` authority polling <= ~1.0 s.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task44_localization_and_dual_robot_isolation"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from nav_supervisor import verify_sustained_stop  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    check_motion_permission,
    check_pose_settled_strict,
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
)
from task40_guards import check_single_obstacle_pipeline, gz_topic_info_parsed  # noqa: E402
from task41_utils import preflight_4state_live  # noqa: E402
from task43_campaign import (  # noqa: E402
    REQUIRED_WHEELS,
    _compute_signed_lt_error,
    _dump_node_params,
    _emergency_zero_burst,
    _msg_stamp_s,
    _ros_info_text,
    _spawn_owned,
    _wait_settled,
)
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402

WHEEL_R_NOM = 0.1750
WHEEL_R_EFF_BEKKER = 0.1673

# Frozen exact Task 43 first-leg coordinates + 1 unused held-out NE route
ROUTES: dict[str, dict[str, Any]] = {
    "seed42_eb80": {"start": (0.0, 0.0), "goal": (75.7838, -25.7786), "max_sim_s": 280.0, "n_rep": 3},
    "seed2026_wb80": {"start": (0.0, 0.0), "goal": (-74.5404, -29.1496), "max_sim_s": 280.0, "n_rep": 3},
    "seed101_short": {"start": (0.0, 0.0), "goal": (-15.7444, 0.5564), "max_sim_s": 120.0, "n_rep": 1},
    "seed7_ctrl": {"start": (0.0, 0.0), "goal": (31.0326, -10.4300), "max_sim_s": 160.0, "n_rep": 1},
    "heldout_ne": {"start": (0.0, 0.0), "goal": (40.0000, 40.0000), "max_sim_s": 220.0, "n_rep": 1},
}


class P4Observer(Node):
    """Read-only full-decomposition telemetry collector with continuous non-blocking authority polling."""

    def __init__(self, tag: str):
        super().__init__(
            f"t44_p4_obs_{tag}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.nav_cli = ActionClient(self, NavigateToPose, "/navigate_to_pose")

        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        self.cmd_hist: list[list[float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.fuser_diag_hist: list[dict[str, Any]] = []
        self.trn_eval_hist: list[dict[str, Any]] = []
        self.fuser_applied_trn = 0
        self.fuser_gated_trn = 0
        self.fuser_no_trn_fac = 0
        self.trn_eval_cnt = 0
        self.imu_raw_cnt = 0
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._last_odom_t = -1.0
        self._last_terra_t = -1.0
        self._last_est_t = -1.0

        # Exact wheel encoder arc tracking (both nominal r=0.1750 and Bekker r_eff=0.1673)
        self._prev_js_pos: dict[str, float] | None = None
        self.js_total_ticks = 0
        self.js_zero_delta_ticks = 0
        self.js_moving_zero_delta_ticks = 0
        self.wheel_arc_rad = 0.0

        self.create_subscription(Odometry, "/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, "/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, "/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, "/joint_states", self._cb_js, sq)
        self.create_subscription(Imu, "/imu", self._cb_imu, rq)
        self.create_subscription(String, "/fuser/correction_diag", self._cb_fuser_diag, rq)
        self.create_subscription(String, "/trn/eval_diag", self._cb_trn_eval, rq)

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cb_odom(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.15:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_est_t >= 0.15:
            ep = self.current_map_pose()
            if ep is not None:
                self.est_map_hist.append([round(ts, 4), round(ep[0], 4), round(ep[1], 4)])
                self._last_est_t = ts

    def _cb_terra(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_terra_t >= 0.15:
            self.terra_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_terra_t = ts

    def _cb_cmd(self, m: Twist):
        t = self.sim_now_s()
        self.last_cmd_v = float(m.linear.x)
        self.last_cmd_w = float(m.angular.z)
        self.cmd_hist.append([round(t, 4), round(self.last_cmd_v, 4), round(self.last_cmd_w, 4)])

    def _cb_js(self, m: JointState):
        ts = _msg_stamp_s(m)
        if ts is None or not m.name:
            return
        self.js_total_ticks += 1
        if m.position:
            pmap = {n: float(p) for n, p in zip(m.name, m.position)}
            if all(w in pmap and math.isfinite(pmap[w]) for w in REQUIRED_WHEELS):
                if self._prev_js_pos is not None:
                    d_left = 0.5 * (
                        math.atan2(math.sin(pmap["base_front_left_wheel_joint"] - self._prev_js_pos["base_front_left_wheel_joint"]), math.cos(pmap["base_front_left_wheel_joint"] - self._prev_js_pos["base_front_left_wheel_joint"]))
                        + math.atan2(math.sin(pmap["base_back_left_wheel_joint"] - self._prev_js_pos["base_back_left_wheel_joint"]), math.cos(pmap["base_back_left_wheel_joint"] - self._prev_js_pos["base_back_left_wheel_joint"]))
                    )
                    d_right = 0.5 * (
                        math.atan2(math.sin(pmap["base_front_right_wheel_joint"] - self._prev_js_pos["base_front_right_wheel_joint"]), math.cos(pmap["base_front_right_wheel_joint"] - self._prev_js_pos["base_front_right_wheel_joint"]))
                        + math.atan2(math.sin(pmap["base_back_right_wheel_joint"] - self._prev_js_pos["base_back_right_wheel_joint"]), math.cos(pmap["base_back_right_wheel_joint"] - self._prev_js_pos["base_back_right_wheel_joint"]))
                    )
                    if abs(d_left) <= 1e-9 and abs(d_right) <= 1e-9:
                        self.js_zero_delta_ticks += 1
                        if abs(self.last_cmd_v) > 0.05:
                            self.js_moving_zero_delta_ticks += 1
                    else:
                        self.wheel_arc_rad += 0.5 * (d_left + d_right)
                self._prev_js_pos = {w: pmap[w] for w in REQUIRED_WHEELS}
        if m.velocity:
            vmap = {n: float(v) for n, v in zip(m.name, m.velocity)}
            if all(w in vmap and math.isfinite(vmap[w]) for w in REQUIRED_WHEELS):
                self.wheel_mag_hist.append((ts, max(abs(vmap[w]) for w in REQUIRED_WHEELS)))
                self.wheel_cmp_hist.append((ts, {w: vmap[w] for w in REQUIRED_WHEELS}))

    def _cb_imu(self, m: Imu):
        ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
        self.imu_raw_cnt += 1
        if self._last_imu_ns is not None and ns == self._last_imu_ns:
            self.imu_dup_cnt += 1
        self._last_imu_ns = ns

    def _cb_fuser_diag(self, m: String):
        try:
            d = json.loads(m.data)
            if d.get("gated") is True:
                self.fuser_gated_trn += 1
            elif d.get("trn_fac") is True:
                self.fuser_applied_trn += 1
            else:
                self.fuser_no_trn_fac += 1
            self.fuser_diag_hist.append(d)
        except Exception:
            pass

    def _cb_trn_eval(self, m: String):
        self.trn_eval_cnt += 1
        try:
            self.trn_eval_hist.append(json.loads(m.data))
        except Exception:
            pass

    def current_map_pose(self) -> tuple[float, float] | None:
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", rclpy.time.Time())
            return (float(tf.transform.translation.x), float(tf.transform.translation.y))
        except Exception:
            return None

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic("/cmd_vel")
        nodes = sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})
        gids = sorted({bytes(p.endpoint_gid).hex() for p in info})
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "publisher_count": len(info), "nodes": nodes, "gids": gids}
        self.cmd_auth_hist.append(rec)
        return rec


def _spawn_p4_stack(out_dir: Path, bot: str, sx: float, sy: float, dem: np.ndarray, *, debounce_s: float) -> dict[str, subprocess.Popen]:
    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)
    bridge_cfg = out_dir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(BRIDGE_TMPL.read_text().replace("{bot_name}", bot))
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = out_dir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = out_dir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    owned["rsp"] = _spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args", "--params-file", str(ry)], out_dir / "rsp.log")
    owned["bridge"] = _spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log")
    sp_log = ""
    rc = -999
    for attempt in range(2):
        sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(up), "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z)], out_dir / "spawn.log")
        owned["spawn"] = sp
        try:
            rc = sp.wait(timeout=45.0)
        except subprocess.TimeoutExpired:
            cleanup_owned_group(sp.pid, sp)
            rc = -999
        cleanup_owned_group(sp.pid, sp)
        owned.pop("spawn", None)
        sp_log = (out_dir / "spawn.log").read_text(errors="replace")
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
        raise RuntimeError(f"Spawn failed rc={rc}")

    owned["loc"] = _spawn_owned([
        "ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
        f"bot_name:={bot}", "use_sim_time:=true", "launch_visualizer:=false",
        "enable_timing_diagnostics:=true", "publish_diagnostics:=true",
        "localization_profile:=task24",
        f"zero_delta_debounce_s:={debounce_s}",
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
    ], out_dir / "loc.log")
    owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"], out_dir / "controller.log")
    owned["nav"] = _spawn_owned(["ros2", "launch", "bot_navigation", "nav2_trn.launch.py", "use_sim_time:=true", "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05"], out_dir / "nav.log")
    return owned


def _path_len_xy(hist: list[list[float]]) -> float:
    return sum(math.hypot(hist[i][1] - hist[i - 1][1], hist[i][2] - hist[i - 1][2]) for i in range(1, len(hist)))


def _parse_loc_diag(loc_log: Path) -> dict[str, int]:
    txt = loc_log.read_text(errors="replace") if loc_log.exists() else ""
    return {
        "zupt_lines": len(re.findall(r"ZUPT", txt)),
        "stall_lines": len(re.findall(r"STALL", txt)),
        "accel_lim_lines": len(re.findall(r"accel.?lim", txt, flags=re.I)),
    }


def _build_11_event_timeline(
    goal_xy: tuple[float, float],
    t_dispatch: float | None,
    t_result: float | None,
    p_all: list[dict[str, Any]],
    est_hist: list[list[float]],
    cmd_hist: list[list[float]],
    t_stop_req: float,
    stop_verified: bool,
) -> dict[str, Any]:
    gx, gy = goal_xy
    gt_win = [p for p in p_all if p.get("src_sim_s") is not None and (t_dispatch is None or float(p["src_sim_s"]) >= t_dispatch)]
    est_win = [e for e in est_hist if t_dispatch is None or e[0] >= t_dispatch]

    def _first_le(seq, fn, thr):
        for item in seq:
            if fn(item) <= thr:
                return item
        return None

    def _last_le(seq, fn, thr):
        hits = [item for item in seq if fn(item) <= thr]
        return hits[-1] if hits else None

    p2_in = _first_le(gt_win, lambda p: math.hypot(p["x"] - gx, p["y"] - gy), 2.0)
    p1_in = _first_le(gt_win, lambda p: math.hypot(p["x"] - gx, p["y"] - gy), 1.0)
    p_cl = min(gt_win, key=lambda p: math.hypot(p["x"] - gx, p["y"] - gy), default=None)
    p1_out = _last_le(gt_win, lambda p: math.hypot(p["x"] - gx, p["y"] - gy), 1.0)
    p2_out = _last_le(gt_win, lambda p: math.hypot(p["x"] - gx, p["y"] - gy), 2.0)
    e2_in = _first_le(est_win, lambda e: math.hypot(e[1] - gx, e[2] - gy), 2.0)
    zero_cmd = next((c for c in cmd_hist if t_result is not None and c[0] >= t_result - 0.5 and abs(c[1]) < 1e-3 and abs(c[2]) < 1e-3), None)

    rest_t = None
    if len(gt_win) >= 5 and t_result is not None:
        post = [p for p in gt_win if float(p["src_sim_s"]) >= t_result - 0.5]
        for i in range(1, len(post)):
            dt = float(post[i]["src_sim_s"]) - float(post[i - 1]["src_sim_s"])
            if dt > 1e-4 and math.hypot(post[i]["x"] - post[i - 1]["x"], post[i]["y"] - post[i - 1]["y"]) / dt < 0.02:
                rest_t = float(post[i]["src_sim_s"])
                break

    return {
        "dispatch_sim_s": round(t_dispatch, 4) if t_dispatch is not None else None,
        "phys_2m_entry_sim_s": round(float(p2_in["src_sim_s"]), 4) if p2_in else None,
        "phys_1m_entry_sim_s": round(float(p1_in["src_sim_s"]), 4) if p1_in else None,
        "phys_closest_sim_s": round(float(p_cl["src_sim_s"]), 4) if p_cl else None,
        "phys_closest_m": round(math.hypot(p_cl["x"] - gx, p_cl["y"] - gy), 4) if p_cl else None,
        "phys_1m_exit_sim_s": round(float(p1_out["src_sim_s"]), 4) if p1_out else None,
        "phys_2m_exit_sim_s": round(float(p2_out["src_sim_s"]), 4) if p2_out else None,
        "est_2m_entry_sim_s": round(float(e2_in[0]), 4) if e2_in else None,
        "goal_check_est_2m_sim_s": round(float(e2_in[0]), 4) if e2_in else None,
        "terminal_result_sim_s": round(t_result, 4) if t_result is not None else None,
        "first_zero_cmd_sim_s": round(float(zero_cmd[0]), 4) if zero_cmd else None,
        "physical_rest_sim_s": round(rest_t, 4) if rest_t is not None else None,
        "verified_stop_sim_s": round(t_stop_req, 4) if stop_verified else None,
    }


def _dump_params_async(out_dir: Path) -> tuple[threading.Thread, dict[str, str]]:
    statuses: dict[str, str] = {}

    def _run():
        for nm, fn in [
            ("/terramechanic_odometry_node", "params_terra.yaml"),
            ("/factor_graph_fuser", "params_fuser.yaml"),
            ("/local_dem_builder", "params_local_dem.yaml"),
            ("/trn_slam_node", "params_trn.yaml"),
        ]:
            statuses[nm] = _dump_node_params(nm, out_dir / fn)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th, statuses


def _run_one(route_id: str, debounce_s: float, rep_idx: int, dem: np.ndarray, commit: str) -> dict[str, Any]:
    spec = ROUTES[route_id]
    sx, sy = spec["start"]
    gx, gy = spec["goal"]
    max_sim_s = float(spec["max_sim_s"])
    bot = "alpha"
    variant = "cand_deb010" if debounce_s > 0.0 else "base_deb000"
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"P4_{route_id}_{variant}_r{rep_idx}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)

    pre = preflight_4state_live(bot, "thar_desert")
    print(f"\n=== [{exp_id}] goal=({gx},{gy}) debounce_s={debounce_s} pre={pre['status']} ===", flush=True)
    if not pre["permitted"]:
        s = {"exp_id": exp_id, "route_id": route_id, "variant": variant, "debounce_s": debounce_s, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        return s

    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: P4Observer | None = None
    summary: dict[str, Any] = {}
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}

    try:
        obs.start()
        owned = _spawn_p4_stack(out_dir, bot, sx, sy, dem, debounce_s=debounce_s)
        settled_ok, start_gt, settled_reason = _wait_settled(obs, sx, sy)
        ok_gi, gi_info, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        sp_imu_pubs = gi_info["publisher_count"] if ok_gi else None
        obs_pipe_ok, _, _ = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))
        perm = check_motion_permission(settled_ok, settled_reason, preflight_verdict=pre["status"], imu_pub_ok=(sp_imu_pubs == 1), obs_pipe_ok=obs_pipe_ok)

        node = P4Observer(f"p4_{int(time.time()*1000)%1000000}")
        dump_th: threading.Thread | None = None
        dump_statuses: dict[str, str] = {}
        wd_reason = None
        action_status = "ABORTED_PREFLIGHT"
        t_dispatch_sim: float | None = None
        t_accept_sim: float | None = None
        t_result_sim: float | None = None
        action_uuid = ""
        last_auth_t = 0.0

        if not perm["permitted"]:
            print(f"  ABORT {exp_id}: {perm['aborted_reason']}", flush=True)
        else:
            node.nav_cli.wait_for_server(timeout_sec=25.0)
            # Non-blocking param dump thread so /cmd_vel authority polling never stalls!
            dump_th, dump_statuses = _dump_params_async(out_dir)
            goal = NavigateToPose.Goal()
            goal.pose = PoseStamped()
            goal.pose.header.frame_id = "map"
            goal.pose.pose.position.x = float(gx)
            goal.pose.pose.position.y = float(gy)
            yaw = math.atan2(gy - sy, gx - sx)
            goal.pose.pose.orientation.z = math.sin(yaw * 0.5)
            goal.pose.pose.orientation.w = math.cos(yaw * 0.5)

            # Warm sim clock
            tw = time.monotonic()
            while time.monotonic() - tw < 1.5 and node.sim_now_s() <= 0.0:
                rclpy.spin_once(node, timeout_sec=0.05)

            t_dispatch_sim = node.sim_now_s()
            send_fut = node.nav_cli.send_goal_async(goal)
            gh = None
            res_fut = None
            wd = SimulationWatchdogV3(WatchdogConfigV3(
                max_wall_duration_s=max_sim_s + 60.0,
                max_sim_duration_s=max_sim_s + 30.0,
                immobilization_window_s=24.0,
                telemetry_timeout_s=5.0,
                startup_grace_s=15.0,
            ))
            seq = 0
            t_start_wall = time.monotonic()
            action_status = "TIMEOUT"

            while time.monotonic() - t_start_wall < (max_sim_s + 40.0):
                rclpy.spin_once(node, timeout_sec=0.05)
                if gh is None and send_fut.done():
                    gh = send_fut.result()
                    if gh is not None and gh.accepted:
                        t_accept_sim = node.sim_now_s()
                        action_uuid = bytes(gh.goal_id.uuid).hex()
                        res_fut = gh.get_result_async()
                    else:
                        action_status = "REJECTED"
                        t_result_sim = node.sim_now_s()
                        break

                if res_fut is not None and res_fut.done():
                    res = res_fut.result()
                    st_code = int(res.status) if res is not None else -1
                    action_status = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(st_code, f"STATUS_{st_code}")
                    t_result_sim = node.sim_now_s()
                    break

                now = time.monotonic()
                if now - last_auth_t >= 1.0:
                    node.sample_cmd_authority()
                    last_auth_t = now
                with obs.lock:
                    cur = dict(obs.samples[-1]) if obs.samples else None
                if cur is not None:
                    seq += 1
                    st_wd = wd.update(TelemetrySampleV3(
                        wall_s=now, sim_s=cur.get("src_sim_s"),
                        gt_x=cur["x"], gt_y=cur["y"], gt_yaw=cur.get("yaw", 0.0),
                        cmd_v=node.last_cmd_v, cmd_w=node.last_cmd_w,
                        telemetry_seq=int(cur.get("seq", seq)),
                    ))
                    if st_wd.terminated:
                        wd_reason = st_wd.reason.value
                        action_status = f"WATCHDOG_{wd_reason}"
                        if gh is not None:
                            gh.cancel_goal_async()
                        t_result_sim = node.sim_now_s()
                        break
                if t_dispatch_sim is not None and (node.sim_now_s() - t_dispatch_sim) >= max_sim_s:
                    if gh is not None:
                        gh.cancel_goal_async()
                    action_status = "SIM_BUDGET_CANCELED"
                    t_result_sim = node.sim_now_s()
                    break

            if dump_th is not None:
                dump_th.join(timeout=2.0)

        # Capture >=2.6 s stop verification window
        with obs.lock:
            t_stop_req = max((float(s["src_sim_s"]) for s in obs.samples if s.get("src_sim_s") is not None), default=node.sim_now_s())
        t_set = time.monotonic()
        while time.monotonic() - t_set < 2.6:
            rclpy.spin_once(node, timeout_sec=0.05)
        with obs.lock:
            p_all = [dict(s) for s in obs.samples]
        t_eval = max((float(s["src_sim_s"]) for s in p_all if s.get("src_sim_s") is not None), default=node.sim_now_s())
        node.sample_cmd_authority()

        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all if s.get("src_sim_s") is not None]
        stop_res = verify_sustained_stop(
            node.wheel_mag_hist, gt_ch, t_stop_req, eval_t=t_eval,
            wheel_complete_hist=node.wheel_cmp_hist, chassis_stamp_source="gz_source_stamp",
        )
        fallback_invoked = False
        if not stop_res["verified_stopped"]:
            fallback_invoked = True
            _emergency_zero_burst()

        # Error decomposition
        gt_path = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
        wheel_arc_nom = abs(node.wheel_arc_rad) * WHEEL_R_NOM
        wheel_arc_bek = abs(node.wheel_arc_rad) * WHEEL_R_EFF_BEKKER
        terra_path = _path_len_xy(node.terra_hist)
        fuser_path = _path_len_xy(node.odom_hist)
        map_path = _path_len_xy(node.est_map_hist)

        gt_end = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t_result_sim or t_stop_req)), default=(p_all[-1] if p_all else None))
        est_end = min(node.est_map_hist, key=lambda e: abs(e[0] - float(t_result_sim or t_stop_req)), default=None) if node.est_map_hist else None
        terra_end = min(node.terra_hist, key=lambda e: abs(e[0] - float(t_result_sim or t_stop_req)), default=None) if node.terra_hist else None
        fuser_end = min(node.odom_hist, key=lambda e: abs(e[0] - float(t_result_sim or t_stop_req)), default=None) if node.odom_hist else None

        phys_err = math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) if gt_end else None
        est_err = math.hypot(est_end[1] - gx, est_end[2] - gy) if est_end else None
        loc_disc = math.hypot(gt_end["x"] - est_end[1], gt_end["y"] - est_end[2]) if (gt_end and est_end) else None
        gt_long, gt_trans = (0.0, 0.0)
        est_long, est_trans = (0.0, 0.0)
        if gt_end:
            gt_long, gt_trans = _compute_signed_lt_error((sx, sy), (gx, gy), (gx, gy), (gt_end["x"], gt_end["y"]))
        if est_end:
            est_long, est_trans = _compute_signed_lt_error((sx, sy), (gx, gy), (gx, gy), (est_end[1], est_end[2]))

        # Trajectory RMSE vs GT
        gt_ts = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all if p.get("src_sim_s") is not None]
        def _rmse(hist):
            if not gt_ts or not hist:
                return None
            errs = []
            for te, ex, ey in hist:
                ng = min(gt_ts, key=lambda g: abs(g[0] - te))
                if abs(ng[0] - te) <= 0.25:
                    errs.append(math.hypot(ex - ng[1], ey - ng[2]))
            return round(math.sqrt(sum(e * e for e in errs) / len(errs)), 4) if errs else None

        timeline = _build_11_event_timeline((gx, gy), t_dispatch_sim, t_result_sim, p_all, node.est_map_hist, node.cmd_hist, t_stop_req, bool(stop_res["verified_stopped"]))
        auth_dts = [node.cmd_auth_hist[i]["sim_t_s"] - node.cmd_auth_hist[i - 1]["sim_t_s"] for i in range(1, len(node.cmd_auth_hist))]

        (out_dir / "full_trace.json").write_text(json.dumps({
            "odom_hist": node.odom_hist,
            "terra_hist": node.terra_hist,
            "est_map_hist": node.est_map_hist,
            "cmd_hist": node.cmd_hist,
            "wheel_mag_hist": node.wheel_mag_hist,
            "wheel_cmp_hist": node.wheel_cmp_hist,
            "cmd_auth_hist": node.cmd_auth_hist,
            "fuser_diag_hist": node.fuser_diag_hist,
            "trn_eval_hist": node.trn_eval_hist,
            "wp_stop_windows": [{"wp_idx": 0, "wp_id": "SESSION_TERM", "t_stop_req": t_stop_req, "t_eval": t_eval, "status": "TERMINATED"}],
        }) + "\n")

        summary = {
            "exp_id": exp_id, "route_id": route_id, "variant": variant, "debounce_s": debounce_s,
            "rep_idx": rep_idx, "code_commit": commit, "preflight": pre, "param_dumps": dump_statuses,
            "start_xy": [sx, sy], "goal_xy": [gx, gy],
            "action_status": action_status, "action_uuid": action_uuid,
            "dispatch_sim_s": round(t_dispatch_sim, 4) if t_dispatch_sim is not None else None,
            "accept_sim_s": round(t_accept_sim, 4) if t_accept_sim is not None else None,
            "result_sim_s": round(t_result_sim, 4) if t_result_sim is not None else None,
            "gt_path_m": round(gt_path, 4),
            "wheel_arc_nom_0175_m": round(wheel_arc_nom, 4),
            "wheel_arc_bek_0167_m": round(wheel_arc_bek, 4),
            "terra_path_m": round(terra_path, 4),
            "fuser_path_m": round(fuser_path, 4),
            "map_path_m": round(map_path, 4),
            "wheel_nom_over_gt": round(wheel_arc_nom / gt_path, 4) if gt_path > 0.5 else None,
            "wheel_bek_over_gt": round(wheel_arc_bek / gt_path, 4) if gt_path > 0.5 else None,
            "terra_over_gt": round(terra_path / gt_path, 4) if gt_path > 0.5 else None,
            "fuser_over_gt": round(fuser_path / gt_path, 4) if gt_path > 0.5 else None,
            "terra_rmse_m": _rmse(node.terra_hist),
            "fuser_rmse_m": _rmse(node.odom_hist),
            "map_rmse_m": _rmse(node.est_map_hist),
            "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
            "est_err_m": round(est_err, 4) if est_err is not None else None,
            "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
            "gt_long_vs_goal_m": gt_long, "gt_trans_vs_goal_m": gt_trans,
            "est_long_vs_goal_m": est_long, "est_trans_vs_goal_m": est_trans,
            "gt_end_xy": [round(gt_end["x"], 4), round(gt_end["y"], 4)] if gt_end else None,
            "terra_end_xy": [terra_end[1], terra_end[2]] if terra_end else None,
            "fuser_end_xy": [fuser_end[1], fuser_end[2]] if fuser_end else None,
            "est_end_xy": [est_end[1], est_end[2]] if est_end else None,
            "fuser_applied_trn": node.fuser_applied_trn,
            "fuser_gated_trn": node.fuser_gated_trn,
            "fuser_no_trn_fac": node.fuser_no_trn_fac,
            "trn_eval_cnt": node.trn_eval_cnt,
            "js_total_ticks": node.js_total_ticks,
            "js_zero_delta_ticks": node.js_zero_delta_ticks,
            "js_moving_zero_delta_ticks": node.js_moving_zero_delta_ticks,
            "imu_raw_cnt": node.imu_raw_cnt, "imu_dup_cnt": node.imu_dup_cnt,
            "cmd_vel_max_pubs_continuous": max((c["publisher_count"] for c in node.cmd_auth_hist), default=0),
            "cmd_auth_max_gap_s": round(max(auth_dts), 3) if auth_dts else None,
            "wd_reason": wd_reason,
            "term_stop_verified": bool(stop_res["verified_stopped"]),
            "term_stop_reason": str(stop_res["reason"]),
            "fallback_stop_invoked": fallback_invoked,
            "timeline": timeline,
        }
        node.destroy_node(); node = None
    finally:
        if node is not None:
            node.destroy_node()
        obs.stop()
        for k in reversed(list(owned.keys())):
            cleanup_report[k] = cleanup_owned_group(owned[k].pid, owned[k])
        rem_report = despawn_and_confirm_strict_v2(bot, "thar_desert")
        time.sleep(2.0)

    summary["loc_log_diag"] = _parse_loc_diag(out_dir / "loc.log")
    summary["cleanup_report"] = cleanup_report
    summary["removal_report"] = rem_report
    summary["all_cleanup_clean"] = all(v["clean"] for v in cleanup_report.values()) and rem_report.get("absent_confirmed", False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"  DONE {exp_id}: {action_status} phys={summary['phys_err_m']}m close={timeline['phys_closest_m']}m "
        f"map_rmse={summary['map_rmse_m']}m terra/GT={summary['terra_over_gt']} wheel_nom/GT={summary['wheel_nom_over_gt']} "
        f"trn={summary['fuser_applied_trn']}/{summary['fuser_gated_trn']} mov0={summary['js_moving_zero_delta_ticks']} "
        f"auth_gap={summary['cmd_auth_max_gap_s']}s stop={summary['term_stop_verified']} clean={summary['all_cleanup_clean']}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", type=str, default="seed42_eb80,seed2026_wb80,seed101_short,seed7_ctrl,heldout_ne")
    ap.add_argument("--variants", type=str, default="0.0,0.10")
    ap.add_argument("--start-rep", type=int, default=1)
    ap.add_argument("--max-rep", type=int, default=3)
    args = ap.parse_args()

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dem = load_dem_bin(DEM_BIN)
    rclpy.init()
    try:
        routes = [r.strip() for r in args.routes.split(",") if r.strip()]
        variants = [float(v.strip()) for v in args.variants.split(",") if v.strip()]
        for rid in routes:
            n_rep = min(int(ROUTES[rid]["n_rep"]), args.max_rep)
            for rep in range(args.start_rep, n_rep + 1):
                for deb in variants:
                    res = _run_one(rid, deb, rep, dem, commit)
                    if not res.get("aborted_preflight") and not res.get("term_stop_verified", False):
                        print(f"SAFETY HALT: {res['exp_id']} stop verification failed!", flush=True)
                        return 2
    finally:
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
