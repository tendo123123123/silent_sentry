#!/usr/bin/env python3
"""Task 40 P5/P6/P7: Closed-loop single-robot navigation validation against
existing natural obstacles in clean restarted `thar_desert`.

Uses the FULL production stack (ONE obstacle_node owned by `nav2_trn.launch.py`):
  - robot_state_publisher + ros_gz_bridge
  - bot_controller (no empty namespace:=)
  - terramechanic_localization (Madgwick + terramech odom + LocalDEM + fuser + TRN)
  - nav2_trn.launch.py (ugv_obstacle_node + Nav2 + APF controller)

Fixtures:
  Group A (Reference):
    A1_clear_short          (0,0) -> (6,0)   [baseline & acq_tf A/B!]
    A2_clear_curved         (0,0) -> (6,4)   [baseline & acq_tf A/B!]
    A3_sloped_sand          (-2,58) -> (4,58)
  Group B (Existing natural geometry — bounded safe approaches, never removing geometry):
    B1_boulders             (74,86) -> (82,86)   [near verified N1_boulders (78,86)]
    B2_bushes               (70,-78) -> (78,-78) [near verified N2_bushes (74,-78)]
    B3_succulents           (38,-82) -> (46,-82) [near verified N4_succulents (42,-82)]
    B4_yucca_agave          (-62,30) -> (-54,30) [near verified N5_yucca_agave (-58,30)]
    B5_dracaena             (86,58) -> (94,58)   [near verified N3_trees (90,58)]
    B6_mixed_veg            (86,46) -> (94,46)   [near verified N6_mixed_veg (90,46)]
  Group C (Historical regions):
    C1_task13_region        (11,0.9) -> (18,0.9) [near Task 13/14 x~15.6, y~0.9]
    C2_clear_short_repeat   (0,0) -> (6,0)       [repeatability check]

Ground truth remains strictly evaluation-only (and simulation safety watchdog).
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
OUT_ROOT = REPO / "docs/validation/task40_clean_sensor_and_natural_navigation"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at, _pc2_xyz_meta  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    check_pose_settled_strict,
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
)
from task40_guards import (  # noqa: E402
    check_single_obstacle_pipeline,
    gz_topic_info_parsed,
    parse_ros_topic_info_v,
    preflight_clean_world,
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


class NavEvalNode(Node):
    def __init__(self):
        super().__init__(
            "task40_nav_eval_node",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)

        self.odom_hist: list[tuple[float, float, float]] = []
        self.cmd_hist: list[tuple[float, float, float]] = []
        self.wheel_omegas: list[tuple[float, float]] = []
        self.obs_pt_counts: list[int] = []
        self.obs_min_ranges: list[float] = []
        self.diag_modes: set[str] = set()
        self.diag_count = 0
        self.tf_drops_max = 0
        self.occ_max = 0
        self.unk_last = None
        self.free_last = None
        self.imu_raw_cnt = 0
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.stall_active_any = False

        self.create_subscription(Odometry, "/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Twist, "/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, "/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
        self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_cm, rq)
        self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)
        self.create_subscription(Imu, "/imu", self._cb_imu, rq)
        self.create_subscription(String, "/terramechanic/timing_diag", lambda _: None, rq)

    def _cb_odom(self, m: Odometry):
        self.odom_hist.append((time.monotonic(), float(m.pose.pose.position.x), float(m.pose.pose.position.y)))

    def _cb_cmd(self, m: Twist):
        self.cmd_hist.append((time.monotonic(), float(m.linear.x), float(m.angular.z)))

    def _cb_js(self, m: JointState):
        if m.velocity:
            self.wheel_omegas.append((time.monotonic(), max(abs(float(v)) for v in m.velocity)))

    def _cb_obs(self, m: PointCloud2):
        xyz, _ = _pc2_xyz_meta(m)
        n = int(xyz.shape[0])
        self.obs_pt_counts.append(n)
        if n > 0:
            rngs = np.linalg.norm(xyz[:, :2], axis=1)
            self.obs_min_ranges.append(float(np.min(rngs)))

    def _cb_cm(self, m: OccupancyGrid):
        d = np.asarray(m.data, dtype=np.int16)
        self.occ_max = max(self.occ_max, int(np.sum(d == 100)))
        self.unk_last = int(np.sum(d == -1))
        self.free_last = int(np.sum(d == 0))

    def _cb_diag(self, m: String):
        try:
            d = json.loads(m.data)
            self.diag_count += 1
            if d.get("tf_mode"):
                self.diag_modes.add(str(d["tf_mode"]))
            self.tf_drops_max = max(self.tf_drops_max, int(d.get("tf_exact_unavailable_drops", 0)))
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

    def send_zero(self):
        self.cmd_pub.publish(Twist())


NAV_FIXTURES = [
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
    ("C2_clear_short_repeat", "C", 0.0, 0.0, 6.0, 0.0, False, 35.0),
]


def run_nav_fixture(name: str, group: str, sx: float, sy: float, gx: float, gy: float, acq_tf: bool, timeout_s: float, dem: np.ndarray, commit: str) -> dict[str, Any]:
    bot = "alpha"
    pre = preflight_clean_world(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{name}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [{exp_id}] ({sx},{sy}) -> ({gx},{gy}) acq_tf={acq_tf} pre_imu={pre['imu_pubs']} ===", flush=True)

    # Refuse launch if IMU is contaminated
    if pre["imu_pubs"] != 0 or pre["imu_emitted_while_absent"] != 0:
        s = {"exp_id": exp_id, "fixture": name, "group": group, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        return s

    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)
    # Note: nav2 goal is expressed in map frame relative to startup (0,0) because fuser initializes odom/map origin at spawn!
    goal_local_x = gx - sx
    goal_local_y = gy - sy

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
    action_status = "NOT_DISPATCHED"
    watchdog_reason = None
    normal_stop_verified = False
    fallback_stop_invoked = False
    est_end = None
    start_gt = None
    obs_pipe_ok = False
    obs_pub_cnt = None
    sp_imu_pubs = None
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}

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

        owned["loc"] = _spawn_owned(["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py", f"bot_name:={bot}", "use_sim_time:=true", "launch_visualizer:=false", "enable_timing_diagnostics:=true", "publish_diagnostics:=true"], out_dir / "loc.log")
        owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"], out_dir / "controller.log")
        # SINGLE obstacle_node owned exclusively by nav2_trn.launch.py!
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
        obs_pipe_ok, obs_info, obs_rsn = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))
        obs_pub_cnt = obs_info.get("publisher_count")

        node = NavEvalNode()
        if not (settled_ok and sp_imu_pubs == 1 and obs_pipe_ok):
            action_status = f"ABORTED_PRECHECK_settled={settled_ok}_imu={sp_imu_pubs}_obs={obs_rsn}"
            print(f"  ABORT {exp_id}: {action_status}", flush=True)
        else:
            ready = node.nav_client.wait_for_server(timeout_sec=15.0)
            if not ready:
                action_status = "NAV2_SERVER_UNAVAILABLE"
            else:
                goal = NavigateToPose.Goal()
                goal.pose = PoseStamped()
                goal.pose.header.frame_id = "map"
                goal.pose.header.stamp = node.get_clock().now().to_msg()
                goal.pose.pose.position.x = float(goal_local_x)
                goal.pose.pose.position.y = float(goal_local_y)
                goal.pose.pose.orientation.w = 1.0

                send_fut = node.nav_client.send_goal_async(goal)
                t_send = time.monotonic()
                while not send_fut.done() and time.monotonic() - t_send < 5.0:
                    rclpy.spin_once(node, timeout_sec=0.05)
                gh = send_fut.result() if send_fut.done() else None
                if gh is None or not gh.accepted:
                    action_status = "GOAL_REJECTED"
                else:
                    res_fut = gh.get_result_async()
                    t_go = time.monotonic()
                    # Watchdog tracking
                    prog_anchor_t = t_go
                    prog_anchor_xy = (float(start_gt["x"]), float(start_gt["y"]))
                    while not res_fut.done() and (time.monotonic() - t_go) < timeout_s:
                        rclpy.spin_once(node, timeout_sec=0.05)
                        now = time.monotonic()
                        with obs.lock:
                            cur = dict(obs.samples[-1]) if obs.samples else None
                        if cur is not None:
                            d_prog = math.hypot(cur["x"] - prog_anchor_xy[0], cur["y"] - prog_anchor_xy[1])
                            if d_prog >= 0.08:
                                prog_anchor_t = now
                                prog_anchor_xy = (cur["x"], cur["y"])
                            elif (now - prog_anchor_t) >= 8.0:
                                # Only trigger if commands are actively nonzero
                                recent_cmds = [c for c in node.cmd_hist if now - c[0] < 1.5]
                                if any(abs(c[1]) > 0.05 or abs(c[2]) > 0.05 for c in recent_cmds):
                                    watchdog_reason = "immobilized_watchdog_no_progress_8s"
                                    gh.cancel_goal_async()
                                    break
                    if res_fut.done():
                        action_status = _status_name(res_fut.result().status)
                    elif watchdog_reason is not None:
                        action_status = "WATCHDOG_CANCELED"
                    else:
                        action_status = "TIMEOUT"
                        gh.cancel_goal_async()

                    # Simultaneous wheel + chassis stationarity check (1.5 s settle window)
                    t_set = time.monotonic()
                    while time.monotonic() - t_set < 1.5:
                        rclpy.spin_once(node, timeout_sec=0.05)
                    with obs.lock:
                        tail_p = [dict(s) for s in obs.samples[-25:]]
                    if len(tail_p) >= 10:
                        dz = max(s["z"] for s in tail_p) - min(s["z"] for s in tail_p)
                        dxy = max(math.hypot(s["x"] - tail_p[0]["x"], s["y"] - tail_p[0]["y"]) for s in tail_p)
                        recent_w = [w[1] for w in node.wheel_omegas if time.monotonic() - w[0] < 0.8]
                        w_still = (max(recent_w) < 0.15) if recent_w else False
                        normal_stop_verified = (dxy < 0.02 and dz < 0.02 and w_still and watchdog_reason is None and action_status == "SUCCEEDED")
                    if not normal_stop_verified:
                        fallback_stop_invoked = True
                        for _ in range(5):
                            node.send_zero()
                            rclpy.spin_once(node, timeout_sec=0.04)
                    est_end = node.current_map_pose()

        with obs.lock:
            p_list = [dict(s) for s in obs.samples]
        gt_end = p_list[-1] if p_list else None
        path_len = sum(math.hypot(p_list[i]["x"] - p_list[i - 1]["x"], p_list[i]["y"] - p_list[i - 1]["y"]) for i in range(1, len(p_list)))
        phys_err = math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) if gt_end else None
        est_err = math.hypot(est_end[0] - goal_local_x, est_end[1] - goal_local_y) if est_end else None
        loc_disc = math.hypot((gt_end["x"] - sx) - est_end[0], (gt_end["y"] - sy) - est_end[1]) if (gt_end and est_end) else None

        # Save replayable nav trace
        (out_dir / "nav_trace.json").write_text(json.dumps({
            "odom_hist": node.odom_hist,
            "cmd_hist": node.cmd_hist[-200:],
            "obs_pt_counts": node.obs_pt_counts,
            "obs_min_ranges": node.obs_min_ranges,
        }, indent=2) + "\n")

        summary = {
            "exp_id": exp_id, "fixture": name, "group": group, "acq_tf_enabled": acq_tf,
            "code_commit": commit, "preflight": pre,
            "req_start_xy": [sx, sy], "req_goal_xy": [gx, gy],
            "obs_start_xy": [round(start_gt["x"], 4), round(start_gt["y"], 4)] if start_gt else None,
            "gt_end_xy": [round(gt_end["x"], 4), round(gt_end["y"], 4)] if gt_end else None,
            "est_end_local_xy": [round(est_end[0], 4), round(est_end[1], 4)] if est_end else None,
            "path_length_gt_m": round(path_len, 4),
            "phys_arrival_err_m": round(phys_err, 4) if phys_err is not None else None,
            "est_arrival_err_m": round(est_err, 4) if est_err is not None else None,
            "loc_discrepancy_end_m": round(loc_disc, 4) if loc_disc is not None else None,
            "phys_arrived_2m": bool(phys_err is not None and phys_err <= 2.0),
            "action_status": action_status,
            "watchdog_reason": watchdog_reason,
            "normal_stop_verified": normal_stop_verified,
            "fallback_stop_invoked": fallback_stop_invoked,
            "spawned_gz_imu_pubs": sp_imu_pubs,
            "obs_pipeline_ok": obs_pipe_ok,
            "obs_pub_count_measured": obs_pub_cnt,
            "diag_tf_modes": sorted(node.diag_modes),
            "diag_count": node.diag_count,
            "tf_exact_unavailable_drops": node.tf_drops_max,
            "obs_pts_median": float(np.median(node.obs_pt_counts)) if node.obs_pt_counts else 0.0,
            "obs_min_range_m": round(min(node.obs_min_ranges), 3) if node.obs_min_ranges else None,
            "costmap_occ_max": node.occ_max,
            "costmap_free_last": node.free_last,
            "costmap_unk_last": node.unk_last,
            "imu_raw_cnt": node.imu_raw_cnt,
            "imu_dup_cnt": node.imu_dup_cnt,
            "settled_ok": settled_ok,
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
    print(f"  DONE {exp_id}: status={action_status} phys_err={summary['phys_arrival_err_m']}m est_err={summary['est_arrival_err_m']}m path={summary['path_length_gt_m']}m stop={normal_stop_verified} drops={summary['tf_exact_unavailable_drops']} obs_pubs={obs_pub_cnt} imu_dup={summary['imu_dup_cnt']} clean={summary['all_cleanup_clean']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    chosen = [f for f in NAV_FIXTURES if not args.only or f[0] in args.only]
    results = []
    rclpy.init()
    try:
        for spec in chosen:
            results.append(run_nav_fixture(*spec, dem, commit))
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    (OUT_ROOT / "nav_campaign_index.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL {len(results)} TASK 40 NAV FIXTURES COMPLETE!")


if __name__ == "__main__":
    main()
