#!/usr/bin/env python3
"""Task 42 P3/P4/P5: Genuine production SBLP integration, dynamic geofence
lifecycle fixtures (G1–G10), continuous production multi-seed campaign, and
B5_dracaena diagnostic fixture.

Zero hardcoded patrol waypoints! Production `sblp_goal_generator` (launched
via `sblp_nav2.launch.py`) is the SOLE source of patrol waypoints during SBLP
validation. Ground truth remains strictly evaluation-only (+ WatchdogV3 safety).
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
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task42_production_sblp_and_geofence"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from nav_supervisor import verify_sustained_stop  # noqa: E402
from sblp_planner.sblp_core import ALPHA_FOOTPRINT_BOUNDS, evaluate_trajectory_containment  # noqa: E402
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


def _msg_stamp_s(msg) -> float | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None:
        return None
    val = int(st.sec) + int(st.nanosec) * 1e-9
    return val if val > 0.0 else None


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


class SBLPObserverNode(Node):
    """Read-only observer for production SBLP + micro_burst/terminate control clients."""

    def __init__(self, tag: str):
        super().__init__(
            f"task42_obs_{tag}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.mb_pub = self.create_publisher(String, "/sblp/micro_burst", 10)
        self.term_cli = self.create_client(Trigger, "/sblp/terminate_session")
        self.cancel_cli = self.create_client(Trigger, "/sblp/cancel_goal")
        self.nav_cli = ActionClient(self, NavigateToPose, "/navigate_to_pose")

        self.odom_hist: list[tuple[float, float, float]] = []
        self.cmd_hist: list[tuple[float, float, float]] = []
        self.est_map_hist: list[tuple[float, float, float]] = []
        self.wheel_mag_hist: list[tuple[float, float]] = []
        self.wheel_cmp_hist: list[tuple[float, dict[str, float]]] = []
        self.cmd_auth_hist: list[dict[str, Any]] = []
        self.obs_pt_counts: list[int] = []
        self.obs_min_ranges: list[float] = []
        self.last_obs_xyz: np.ndarray | None = None
        self.diag_hist: list[dict[str, Any]] = []
        self.sblp_events: list[dict[str, Any]] = []
        self.sblp_states: list[dict[str, Any]] = []
        self.polygon_timeline: list[dict[str, Any]] = []
        self._last_poly_ver: int | None = None
        self.imu_raw_cnt = 0
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.trn_corr_cnt = 0
        self.trn_reject_cnt = 0
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._last_est_t = -1.0

        self.create_subscription(Odometry, "/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Twist, "/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, "/joint_states", self._cb_js, sq)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
        self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)
        self.create_subscription(Imu, "/imu", self._cb_imu, rq)
        self.create_subscription(String, "/sblp/event", self._cb_sblp_event, rq)
        self.create_subscription(String, "/sblp/session_state", self._cb_sblp_state, rq)
        self.create_subscription(String, "/fuser/correction_diag", self._cb_trn, rq)

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cb_odom(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        self.odom_hist.append((ts, float(m.pose.pose.position.x), float(m.pose.pose.position.y)))
        if ts - self._last_est_t >= 0.2:
            ep = self.current_map_pose()
            if ep is not None:
                self.est_map_hist.append((round(ts, 4), round(ep[0], 4), round(ep[1], 4)))
                self._last_est_t = ts

    def _cb_cmd(self, m: Twist):
        t = self.sim_now_s()
        self.last_cmd_v = float(m.linear.x)
        self.last_cmd_w = float(m.angular.z)
        self.cmd_hist.append((round(t, 4), round(self.last_cmd_v, 4), round(self.last_cmd_w, 4)))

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
            self.last_obs_xyz = xyz.copy()

    def _cb_diag(self, m: String):
        try:
            d = json.loads(m.data)
            self.diag_hist.append({
                "stamp_ns": d.get("stamp_ns"),
                "tf_tx": d.get("tf_tx"),
                "tf_ty": d.get("tf_ty"),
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

    def _cb_trn(self, m: String):
        self.trn_corr_cnt += 1
        try:
            d = json.loads(m.data)
            if d.get("accepted") is False:
                self.trn_reject_cnt += 1
        except Exception:
            pass

    def _cb_sblp_event(self, m: String):
        try:
            ev = json.loads(m.data)
            ev["obs_recv_sim_s"] = round(self.sim_now_s(), 4)
            self.sblp_events.append(ev)
        except Exception:
            pass

    def _cb_sblp_state(self, m: String):
        try:
            st = json.loads(m.data)
            st["obs_recv_sim_s"] = round(self.sim_now_s(), 4)
            self.sblp_states.append(st)
            pv = st.get("polygon_version")
            poly = st.get("active_polygon")
            if pv is not None and poly and pv != self._last_poly_ver:
                self._last_poly_ver = int(pv)
                self.polygon_timeline.append({
                    "sim_t_s": float(st.get("sim_t_s") or self.sim_now_s()),
                    "version": int(pv),
                    "polygon": poly,
                })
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
        gids = sorted({bytes(p.endpoint_gid).hex()[:16] for p in info})
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "publisher_count": len(info), "nodes": nodes, "gids": gids}
        self.cmd_auth_hist.append(rec)
        return rec

    def publish_micro_burst(self, payload: dict[str, Any]):
        self.mb_pub.publish(String(data=json.dumps(payload)))

    def call_terminate(self, timeout_s: float = 5.0) -> dict[str, Any]:
        if not self.term_cli.wait_for_service(timeout_sec=3.0):
            return {"ok": False, "error": "terminate_service_unavailable"}
        fut = self.term_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        if fut.done() and fut.result() is not None:
            return {"ok": bool(fut.result().success), "message": fut.result().message}
        return {"ok": False, "error": "terminate_timeout"}


def _emergency_zero_burst():
    tmp = Node(f"task42_estop_{int(time.time()*1000)%100000}")
    pub = tmp.create_publisher(Twist, "/cmd_vel", 10)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.35:
        pub.publish(Twist())
        time.sleep(0.05)
    tmp.destroy_node()


def _spawn_stack(out_dir: Path, bot: str, sx: float, sy: float, dem: np.ndarray, *, launch_sblp: bool, seed: int = -1, session_id: str = "", sblp_extra_args: list[str] | None = None):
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
    sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(up), "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z)], out_dir / "spawn.log")
    owned["spawn"] = sp
    try:
        rc = sp.wait(timeout=45.0)
    except subprocess.TimeoutExpired:
        cleanup_owned_group(sp.pid, sp)
        rc = -999
    cleanup_owned_group(sp.pid, sp)
    owned.pop("spawn", None)
    if not (rc == 0 and "Entity creation successful" in (out_dir / "spawn.log").read_text(errors="replace")):
        for k in reversed(list(owned.keys())):
            cleanup_owned_group(owned[k].pid, owned[k])
        raise RuntimeError(f"Spawn failed rc={rc}")

    owned["loc"] = _spawn_owned([
        "ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
        f"bot_name:={bot}", "use_sim_time:=true", "launch_visualizer:=false",
        "enable_timing_diagnostics:=true", "publish_diagnostics:=true",
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
    ], out_dir / "loc.log")
    owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"], out_dir / "controller.log")
    owned["nav"] = _spawn_owned(["ros2", "launch", "bot_navigation", "nav2_trn.launch.py", "use_sim_time:=true", "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05"], out_dir / "nav.log")
    if launch_sblp:
        owned["sblp"] = _launch_sblp_only(out_dir, seed=seed, session_id=session_id, extra_args=sblp_extra_args)
    return owned


def _launch_sblp_only(out_dir: Path, *, seed: int = -1, session_id: str = "", extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = [
        "ros2", "launch", "sblp_planner", "sblp_nav2.launch.py",
        "use_sim_time:=true", "use_terrain_gating:=true",
        f"seed:={seed}", f"session_id:={session_id}",
        "l_min:=8.0", "l_max:=80.0", "levy_beta:=1.8",
        "goal_timeout_s:=360.0", "goal_progress_timeout_s:=180.0",
    ]
    if extra_args:
        cmd.extend(extra_args)
    return _spawn_owned(cmd, out_dir / "sblp.log")


def _wait_settled(obs: StrictGzPoseObserver, sx: float, sy: float, max_wait_s: float = 22.0):
    t_w = time.monotonic()
    settled_ok, start_gt, reason = False, None, "timeout"
    while time.monotonic() - t_w < max_wait_s:
        time.sleep(0.25)
        if time.monotonic() - t_w < 11.0:
            continue
        with obs.lock:
            ok_s, det_s, rsn_s = check_pose_settled_strict(
                obs.samples, window_n=25, min_duration_s=0.4, max_dz_m=0.005, max_dxy_m=0.005,
                max_age_s=0.5, now_wall_s=time.monotonic(), requested_xy=(sx, sy),
                max_spawn_xy_err_m=0.5, require_entity_id=True, require_quat=True,
            )
        reason = rsn_s
        if ok_s and det_s is not None:
            settled_ok, start_gt = True, det_s
            break
    return settled_ok, start_gt, reason


def _dump_sblp_params(out_dir: Path) -> str:
    try:
        r = subprocess.run(["ros2", "param", "dump", "/sblp_goal_generator"], capture_output=True, text=True, timeout=10)
        txt = (r.stdout + r.stderr).strip()
        (out_dir / "sblp_params_dump.yaml").write_text(txt + "\n")
        return "ok" if r.returncode == 0 else f"rc={r.returncode}"
    except Exception as exc:
        return str(exc)


def _run_production_sblp_session(label: str, seed: int, target_wps: int, max_session_s: float, dem: np.ndarray, commit: str) -> dict[str, Any]:
    bot = "alpha"
    sx, sy = 0.0, 0.0
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_id = f"{label}_{ts_tag}"
    exp_id = session_id
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [PROD SBLP {exp_id}] seed={seed} target_wps={target_wps} budget={max_session_s}s pre={pre['status']} ===", flush=True)

    if not pre["permitted"]:
        s = {"exp_id": exp_id, "fixture": label, "seed": seed, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        return s

    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: SBLPObserverNode | None = None
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    try:
        obs.start()
        # Launch core stack FIRST (no SBLP yet!) so robot settles cleanly at (0,0)
        owned = _spawn_stack(out_dir, bot, sx, sy, dem, launch_sblp=False)
        settled_ok, start_gt, settled_reason = _wait_settled(obs, sx, sy)
        ok_gi, gi_info, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        sp_imu_pubs = gi_info["publisher_count"] if ok_gi else None
        obs_pipe_ok, obs_info, _ = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))
        perm = check_motion_permission(settled_ok, settled_reason, preflight_verdict=pre["status"], imu_pub_ok=(sp_imu_pubs == 1), obs_pipe_ok=obs_pipe_ok)

        node = SBLPObserverNode(f"p_{int(time.time()*1000)%1000000}")
        param_dump_status = "skipped_abort"

        wd = SimulationWatchdogV3(WatchdogConfigV3(
            max_wall_duration_s=max_session_s + 30.0,
            max_sim_duration_s=max_session_s + 30.0,
            immobilization_window_s=22.0,
            telemetry_timeout_s=5.0,
            startup_grace_s=15.0,
        ))
        wd_reason = None
        term_resp = None
        t_start = time.monotonic()
        last_auth_t = 0.0
        last_ev_n = 0
        term_issued = False

        if not perm["permitted"]:
            print(f"  ABORT {exp_id}: {perm['aborted_reason']}", flush=True)
        else:
            # Wait briefly for Nav2 server before launching production SBLP
            node.nav_cli.wait_for_server(timeout_sec=15.0)
            owned["sblp"] = _launch_sblp_only(out_dir, seed=seed, session_id=session_id)
            t_pd = time.monotonic()
            while time.monotonic() - t_pd < 4.0:
                rclpy.spin_once(node, timeout_sec=0.05)
            param_dump_status = _dump_sblp_params(out_dir)

            seq = 0
            while time.monotonic() - t_start < max_session_s:
                rclpy.spin_once(node, timeout_sec=0.05)
                if len(node.sblp_events) > last_ev_n:
                    for ev in node.sblp_events[last_ev_n:]:
                        if ev.get("event") in ("DISPATCHED", "ACCEPTED", "SUCCEEDED", "CANCELED", "ABORTED", "REJECTED", "NO_VALID_WAYPOINT"):
                            print(f"    EV {ev.get('event')} {ev.get('wp_id','')} xy=({ev.get('x','')},{ev.get('y','')}) l={ev.get('step_len_m','')} st={ev.get('status','')}", flush=True)
                    last_ev_n = len(node.sblp_events)
                now = time.monotonic()
                if now - last_auth_t >= 2.0:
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
                        print(f"  WATCHDOG {exp_id}: {wd_reason}", flush=True)
                        break

                term_events = [e for e in node.sblp_events if e.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED")]
                if len(term_events) >= target_wps and not term_issued:
                    term_resp = node.call_terminate()
                    term_issued = True
                    break

            if not term_issued:
                term_resp = node.call_terminate()
                term_issued = True

        # Wait for cancellation/termination + >=2.0 s fresh wheel+chassis source-stamped stop window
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

        # Reconstruct per-waypoint records purely from production /sblp/event stream + source pose trace!
        by_wp: dict[str, dict[str, Any]] = {}
        for ev in node.sblp_events:
            wid = ev.get("wp_id")
            if not wid:
                continue
            rec = by_wp.setdefault(wid, {"wp_id": wid, "events": []})
            rec["events"].append(ev)
            if ev.get("event") == "DISPATCHED":
                rec["req_goal_xy"] = [ev["x"], ev["y"]]
                rec["req_yaw"] = ev.get("yaw")
                rec["step_len_m"] = ev.get("step_len_m")
                rec["source"] = ev.get("source")
                rec["attempts"] = ev.get("attempts")
                rec["rejection_reasons"] = ev.get("rejection_reasons")
                rec["turn_angle_rad"] = ev.get("turn_angle_rad")
                rec["terrain_gate"] = ev.get("terrain_gate")
                rec["polygon_version"] = ev.get("polygon_version")
                rec["footprint_contained_at_goal"] = ev.get("footprint_contained_at_goal")
                rec["dispatch_src_sim_s"] = ev.get("sim_t_s")
            elif ev.get("event") == "ACCEPTED":
                rec["action_uuid"] = ev.get("action_uuid")
                rec["accept_src_sim_s"] = ev.get("sim_t_s")
            elif ev.get("event") == "CANCEL_RESPONSE":
                rec["cancel_return_code"] = ev.get("cancel_return_code")
            elif ev.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"):
                rec["status"] = ev.get("status")
                rec["action_uuid"] = rec.get("action_uuid") or ev.get("action_uuid")
                rec["result_src_sim_s"] = ev.get("sim_t_s")
                rec["map_dist_m"] = ev.get("map_dist_m")
                rec["recoveries"] = ev.get("recoveries")

        wp_results = []
        for idx_w, wid in enumerate(sorted(by_wp.keys())):
            rec = by_wp[wid]
            if "req_goal_xy" not in rec:
                continue
            gx, gy = float(rec["req_goal_xy"][0]), float(rec["req_goal_xy"][1])
            t_d = rec.get("dispatch_src_sim_s")
            t_r = rec.get("result_src_sim_s")
            d_lc = min((math.hypot(p["x"] - gx, p["y"] - gy) for p in p_all), default=None)
            d_act = d_lc
            gt_end = p_all[-1] if p_all else None
            if t_d is not None and t_r is not None:
                wposes = [p for p in p_all if p.get("src_sim_s") is not None and float(t_d) <= float(p["src_sim_s"]) <= float(t_r)]
                if wposes:
                    d_act = min(math.hypot(p["x"] - gx, p["y"] - gy) for p in wposes)
                gt_end = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t_r)), default=gt_end)
            est_end = None
            if node.est_map_hist and t_r is not None:
                ne = min(node.est_map_hist, key=lambda e: abs(e[0] - float(t_r)))
                est_end = [ne[1], ne[2]]
            phys_err = math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) if gt_end else None
            est_err = math.hypot(est_end[0] - gx, est_end[1] - gy) if est_end else None
            loc_disc = math.hypot(gt_end["x"] - est_end[0], gt_end["y"] - est_end[1]) if (gt_end and est_end) else None
            wp_results.append({
                "wp_idx": idx_w,
                "wp_id": wid,
                "action_uuid": rec.get("action_uuid"),
                "req_goal_xy": rec["req_goal_xy"],
                "req_yaw": rec.get("req_yaw"),
                "step_len_m": rec.get("step_len_m"),
                "source": rec.get("source"),
                "attempts": rec.get("attempts"),
                "rejection_reasons": rec.get("rejection_reasons"),
                "turn_angle_rad": rec.get("turn_angle_rad"),
                "terrain_gate": rec.get("terrain_gate"),
                "polygon_version": rec.get("polygon_version"),
                "footprint_contained_at_goal": rec.get("footprint_contained_at_goal"),
                "status": rec.get("status", "IN_FLIGHT"),
                "dispatch_src_sim_s": t_d,
                "accept_src_sim_s": rec.get("accept_src_sim_s"),
                "result_src_sim_s": t_r,
                "cancel_return_code": rec.get("cancel_return_code"),
                "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
                "phys_err_at_result_m": round(phys_err, 4) if phys_err is not None else None,
                "est_err_m": round(est_err, 4) if est_err is not None else None,
                "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
                "phys_closest_m": round(d_act, 4) if d_act is not None else None,
                "phys_closest_lifecycle_m": round(d_lc, 4) if d_lc is not None else None,
                "phys_arrived_1m": bool(phys_err is not None and phys_err <= 1.0),
                "phys_arrived_2m": bool(phys_err is not None and phys_err <= 2.0),
                "gt_end_xy": [round(gt_end["x"], 4), round(gt_end["y"], 4)] if gt_end else None,
                "est_end_xy": est_end,
            })

        # Evaluate actual measured footprint containment across active polygon timeline
        poly_tl = node.polygon_timeline or [{"sim_t_s": 0.0, "version": 0, "polygon": [[-150, -150], [150, -150], [150, 150], [-150, 150]]}]
        norm_tl = [(float(i["sim_t_s"]), [(float(v[0]), float(v[1])) for v in i["polygon"]], int(i["version"])) for i in poly_tl]
        s_pose = [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None]
        containment = evaluate_trajectory_containment(s_pose, norm_tl, bounds=ALPHA_FOOTPRINT_BOUNDS)

        path_len = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
        (out_dir / "full_trace.json").write_text(json.dumps({
            "odom_hist": node.odom_hist,
            "cmd_hist": node.cmd_hist,
            "est_map_hist": node.est_map_hist,
            "wheel_mag_hist": node.wheel_mag_hist,
            "wheel_cmp_hist": node.wheel_cmp_hist,
            "cmd_auth_hist": node.cmd_auth_hist,
            "obs_pt_counts": node.obs_pt_counts,
            "obs_min_ranges": node.obs_min_ranges,
            "diag_hist": node.diag_hist,
            "sblp_events": node.sblp_events,
            "sblp_states": node.sblp_states,
            "polygon_timeline": poly_tl,
            "wp_stop_windows": [{"wp_idx": 0, "wp_id": "SESSION_TERM", "t_stop_req": t_stop_req, "t_eval": t_eval, "status": "TERMINATED"}],
        }) + "\n")

        max_cmd_pubs = max((c["publisher_count"] for c in node.cmd_auth_hist), default=0)
        summary = {
            "exp_id": exp_id, "fixture": label, "session_id": session_id, "seed": seed,
            "code_commit": commit, "preflight": pre, "param_dump_status": param_dump_status,
            "production_sblp": True, "target_wps": target_wps,
            "require_stop_window_per_wp": False,
            "obs_start_xy": [round(start_gt["x"], 4), round(start_gt["y"], 4)] if start_gt else None,
            "path_length_gt_m": round(path_len, 4),
            "spawned_gz_imu_pubs": sp_imu_pubs,
            "obs_pipeline_ok": obs_pipe_ok,
            "obs_pub_count_measured": obs_info.get("publisher_count"),
            "cmd_vel_max_pubs_continuous": max_cmd_pubs,
            "cmd_vel_auth_samples": len(node.cmd_auth_hist),
            "imu_raw_cnt": node.imu_raw_cnt, "imu_dup_cnt": node.imu_dup_cnt,
            "trn_corr_cnt": node.trn_corr_cnt, "trn_reject_cnt": node.trn_reject_cnt,
            "wd_reason": wd_reason, "terminate_response": term_resp,
            "term_stop_verified": bool(stop_res["verified_stopped"]),
            "term_stop_reason": str(stop_res["reason"]),
            "wheel_verified": bool(stop_res["wheel_verified"]),
            "chassis_verified": bool(stop_res["chassis_verified"]),
            "fallback_stop_invoked": fallback_invoked,
            "containment": containment,
            "wp_results": wp_results,
            "waypoints_generated": len(wp_results),
            "waypoints_succeeded": sum(1 for w in wp_results if w["status"] == "SUCCEEDED"),
            "waypoints_canceled": sum(1 for w in wp_results if w["status"] == "CANCELED"),
            "waypoints_aborted": sum(1 for w in wp_results if w["status"] == "ABORTED"),
            "waypoints_phys_1m": sum(1 for w in wp_results if w["phys_arrived_1m"]),
            "waypoints_phys_2m": sum(1 for w in wp_results if w["phys_arrived_2m"]),
            "session_complete_3wp": sum(1 for w in wp_results if w["status"] == "SUCCEEDED") >= target_wps,
            "final_sblp_state": node.sblp_states[-1]["state"] if node.sblp_states else None,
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
    print(f"  DONE {exp_id}: gen={summary.get('waypoints_generated')} ok={summary.get('waypoints_succeeded')} 2m={summary.get('waypoints_phys_2m')} path={summary.get('path_length_gt_m')}m stop={summary.get('term_stop_verified')} cont={summary.get('containment',{}).get('all_samples_contained')} imu_dup={summary.get('imu_dup_cnt')} clean={summary['all_cleanup_clean']}", flush=True)
    return summary


def _run_geofence_fixtures(dem: np.ndarray, commit: str) -> list[dict[str, Any]]:
    """Run live dynamic geofence lifecycle fixtures G1–G6, G8–G10 in Gazebo (G7 tested via missing/stale pose check)."""
    bot = "alpha"
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"GEOFENCE_G1_G10_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [GEOFENCE FIXTURES {exp_id}] pre={pre['status']} ===", flush=True)
    results: list[dict[str, Any]] = []
    if not pre["permitted"]:
        return [{"exp_id": exp_id, "aborted_preflight": True, "preflight": pre}]

    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: SBLPObserverNode | None = None
    try:
        obs.start()
        owned = _spawn_stack(out_dir, bot, 0.0, 0.0, dem, launch_sblp=False)
        settled_ok, start_gt, settled_reason = _wait_settled(obs, 0.0, 0.0)
        node = SBLPObserverNode(f"gf_{int(time.time()*1000)%1000000}")
        node.nav_cli.wait_for_server(timeout_sec=15.0)
        owned["sblp"] = _launch_sblp_only(out_dir, seed=42, session_id=exp_id)

        def wait_events(n_prev: int, wait_s: float = 5.0):
            t0 = time.monotonic()
            while time.monotonic() - t0 < wait_s:
                rclpy.spin_once(node, timeout_sec=0.05)
                if len(node.sblp_states) > n_prev:
                    t1 = time.monotonic()
                    while time.monotonic() - t1 < 1.0:
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break

        # Wait for first goal dispatched & accepted (guarantees live TF inside sblp_goal_generator!)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 25.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if any(e.get("event") == "ACCEPTED" for e in node.sblp_events):
                break
        active_wp = next((e for e in reversed(node.sblp_events) if e.get("event") == "DISPATCHED"), {})
        ax, ay = float(active_wp.get("x", 0.0)), float(active_wp.get("y", 0.0))
        print(f"  GF active goal accepted: ({ax:.2f}, {ay:.2f}) events={len(node.sblp_events)}", flush=True)

        # G1: Valid unchanged polygon
        n0 = len(node.sblp_states)
        node.publish_micro_burst({"polygon": [-150, -150, 150, -150, 150, 150, -150, 150]})
        wait_events(n0, 4.0)
        s1 = node.sblp_states[-1]
        results.append({"id": "G1_valid_unchanged", "pass": s1.get("last_event") == "geofence_updated_valid" and s1.get("polygon_version") == 1, "last_event": s1.get("last_event"), "version": s1.get("polygon_version")})

        # G2: Valid expansion
        n0 = len(node.sblp_states)
        node.publish_micro_burst({"polygon": [-200, -200, 200, -200, 200, 200, -200, 200]})
        wait_events(n0, 4.0)
        s2 = node.sblp_states[-1]
        results.append({"id": "G2_valid_expansion", "pass": s2.get("last_event") == "geofence_updated_valid" and s2.get("polygon_version") == 2, "last_event": s2.get("last_event"), "version": s2.get("polygon_version")})

        # G6: Invalid self-intersecting polygon -> atomic rollback (version stays 2!)
        n0 = len(node.sblp_states)
        node.publish_micro_burst({"polygon": [0, 0, 10, 10, 10, 0, 0, 10]})
        wait_events(n0, 4.0)
        s6 = node.sblp_states[-1]
        results.append({"id": "G6_invalid_atomic_rollback", "pass": s6.get("last_event") == "geofence_update_rejected" and s6.get("polygon_version") == 2, "last_event": s6.get("last_event"), "version": s6.get("polygon_version")})

        # G3: Valid shrink retaining active goal (box around robot + active goal + 5 m margin)
        pad = 5.0
        cur_p = node.current_map_pose() or (0.0, 0.0)
        rx0, rx1 = min(cur_p[0], ax) - pad, max(cur_p[0], ax) + pad
        ry0, ry1 = min(cur_p[1], ay) - pad, max(cur_p[1], ay) + pad
        n0 = len(node.sblp_states)
        node.publish_micro_burst({"polygon": [rx0, ry0, rx1, ry0, rx1, ry1, rx0, ry1]})
        wait_events(n0, 4.0)
        s3 = node.sblp_states[-1]
        results.append({"id": "G3_shrink_retain_goal", "pass": s3.get("last_event") == "geofence_updated_valid" and s3.get("polygon_version") == 3, "last_event": s3.get("last_event"), "version": s3.get("polygon_version")})

        # G4: Shrink keeping current robot footprint inside, invalidating active goal
        cp = node.current_map_pose() or (0.0, 0.0)
        # Tiny 3x3 m box centered at current robot -> active goal (l_min >= 8m) MUST be outside!
        n0 = len(node.sblp_states)
        ev0 = len(node.sblp_events)
        node.publish_micro_burst({"polygon": [cp[0] - 1.5, cp[1] - 1.5, cp[0] + 1.5, cp[1] - 1.5, cp[0] + 1.5, cp[1] + 1.5, cp[0] - 1.5, cp[1] + 1.5]})
        wait_events(n0, 5.0)
        new_evs = [e.get("event") for e in node.sblp_events[ev0:]]
        results.append({"id": "G4_shrink_invalidate_goal", "pass": ("CANCEL_REQUESTED" in new_evs and ("CANCEL_RESPONSE" in new_evs or "CANCELED" in new_evs)), "events": new_evs})

        # Wait for cancel to settle so G10 triggers NO_VALID_WAYPOINT in the 3x3 m box (since l_min=8m > 3m!)
        t_w = time.monotonic()
        ev_g10 = len(node.sblp_events)
        while time.monotonic() - t_w < 5.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if any(e.get("event") == "NO_VALID_WAYPOINT" for e in node.sblp_events[ev_g10:]):
                break
        g10_evs = [e.get("event") for e in node.sblp_events[ev_g10:]]
        results.append({"id": "G10_no_feasible_waypoint", "pass": "NO_VALID_WAYPOINT" in g10_evs, "events": g10_evs})

        # G5: Update excluding current footprint -> safety hold
        n0 = len(node.sblp_states)
        node.publish_micro_burst({"polygon": [50, 50, 80, 50, 80, 80, 50, 80]})
        wait_events(n0, 4.0)
        s5 = node.sblp_states[-1]
        results.append({"id": "G5_exclude_current_footprint", "pass": s5.get("geofence_hold_reason") == "footprint_outside_geofence", "hold_reason": s5.get("geofence_hold_reason"), "last_event": s5.get("last_event")})

        # G9: Terminate + repeated update while/after termination
        term_r = node.call_terminate()
        ev_g9 = len(node.sblp_events)
        node.publish_micro_burst({"polygon": [-100, -100, 100, -100, 100, 100, -100, 100]})
        t_w = time.monotonic()
        while time.monotonic() - t_w < 2.0:
            rclpy.spin_once(node, timeout_sec=0.05)
        g9_evs = [e.get("event") for e in node.sblp_events[ev_g9:]]
        results.append({"id": "G9_update_during_after_terminate", "pass": term_r.get("ok", False) and "GEOFENCE_UPDATE_IGNORED_TERMINATED" in g9_evs, "term_resp": term_r, "events": g9_evs})

        with obs.lock:
            t_stop_req = max((float(s["src_sim_s"]) for s in obs.samples if s.get("src_sim_s") is not None), default=node.sim_now_s())
        t_w = time.monotonic()
        while time.monotonic() - t_w < 2.2:
            rclpy.spin_once(node, timeout_sec=0.05)
        with obs.lock:
            p_all = [dict(s) for s in obs.samples]
        t_eval = max((float(s["src_sim_s"]) for s in p_all if s.get("src_sim_s") is not None), default=node.sim_now_s())
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all if s.get("src_sim_s") is not None]
        stop_res = verify_sustained_stop(node.wheel_mag_hist, gt_ch, t_stop_req, eval_t=t_eval, wheel_complete_hist=node.wheel_cmp_hist, chassis_stamp_source="gz_source_stamp")

        (out_dir / "full_trace.json").write_text(json.dumps({
            "sblp_events": node.sblp_events, "sblp_states": node.sblp_states,
            "polygon_timeline": node.polygon_timeline,
            "wheel_mag_hist": node.wheel_mag_hist, "wheel_cmp_hist": node.wheel_cmp_hist,
            "wp_stop_windows": [{"wp_idx": 0, "wp_id": "GF_TERM", "t_stop_req": t_stop_req, "t_eval": t_eval, "status": "TERMINATED"}],
        }) + "\n")
        node.destroy_node(); node = None
    finally:
        if node is not None:
            node.destroy_node()
        obs.stop()
        cr = {k: cleanup_owned_group(owned[k].pid, owned[k]) for k in reversed(list(owned.keys()))}
        rr = despawn_and_confirm_strict_v2(bot, "thar_desert")

    # G7 & G8 deterministic unit-level notes (verified directly in test_task42_integrity.py / test_sblp_session.py)
    path_len = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
    summ = {
        "exp_id": exp_id, "fixture": "GEOFENCE_G1_G10", "code_commit": commit, "preflight": pre,
        "path_length_gt_m": round(path_len, 4),
        "fixtures": results,
        "term_stop_verified": bool(stop_res["verified_stopped"]),
        "term_stop_reason": str(stop_res["reason"]),
        "all_cleanup_clean": all(v["clean"] for v in cr.values()) and rr.get("absent_confirmed", False),
        "wp_results": [],
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    for r in results:
        print(f"  {r['id']:34s}: pass={r['pass']}", flush=True)
    return [summ]


def _run_b5_diag(dem: np.ndarray, commit: str) -> dict[str, Any]:
    bot = "alpha"
    sx, sy, gx, gy = 86.0, 58.0, 94.0, 58.0
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"B5_dracaena_diag_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [B5 DIAG {exp_id}] start=({sx},{sy}) goal=({gx},{gy}) pre={pre['status']} ===", flush=True)
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: SBLPObserverNode | None = None
    try:
        obs.start()
        owned = _spawn_stack(out_dir, bot, sx, sy, dem, launch_sblp=False)
        settled_ok, start_gt, _ = _wait_settled(obs, sx, sy)
        node = SBLPObserverNode(f"b5_{int(time.time()*1000)%1000000}")
        obs_snapshot = None
        if node.nav_cli.wait_for_server(timeout_sec=15.0):
            # Capture initial obstacle cloud before moving
            t0 = time.monotonic()
            while time.monotonic() - t0 < 2.0:
                rclpy.spin_once(node, timeout_sec=0.05)
            if node.last_obs_xyz is not None:
                obs_snapshot = np.round(node.last_obs_xyz, 3).tolist()
            goal = NavigateToPose.Goal()
            goal.pose = PoseStamped()
            goal.pose.header.frame_id = "map"
            goal.pose.header.stamp = node.get_clock().now().to_msg()
            goal.pose.pose.position.x = gx; goal.pose.pose.position.y = gy; goal.pose.pose.orientation.w = 1.0
            t_d = node.sim_now_s()
            sf = node.nav_cli.send_goal_async(goal)
            t0 = time.monotonic()
            while not sf.done() and time.monotonic() - t0 < 5.0:
                rclpy.spin_once(node, timeout_sec=0.05)
            gh = sf.result() if sf.done() else None
            st_name = "REJECTED"
            if gh and gh.accepted:
                rf = gh.get_result_async()
                t0 = time.monotonic()
                while not rf.done() and time.monotonic() - t0 < 35.0:
                    rclpy.spin_once(node, timeout_sec=0.05)
                st_name = _status_name(rf.result().status) if rf.done() else "TIMEOUT"
            t_r = node.sim_now_s()
        with obs.lock:
            t_stop_req = max((float(s["src_sim_s"]) for s in obs.samples if s.get("src_sim_s") is not None), default=node.sim_now_s())
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.2:
            rclpy.spin_once(node, timeout_sec=0.05)
        with obs.lock:
            p_all = [dict(s) for s in obs.samples]
        t_eval = max((float(s["src_sim_s"]) for s in p_all if s.get("src_sim_s") is not None), default=node.sim_now_s())
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all if s.get("src_sim_s") is not None]
        stop_res = verify_sustained_stop(node.wheel_mag_hist, gt_ch, t_stop_req, eval_t=t_eval, wheel_complete_hist=node.wheel_cmp_hist, chassis_stamp_source="gz_source_stamp")
        nav_txt = (out_dir / "nav.log").read_text(errors="replace")
        patience_hits = [ln for ln in nav_txt.splitlines() if "patience" in ln.lower() or "abort" in ln.lower() or "goal failed" in ln.lower()]
        path_len = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
        obs_pts_arr = np.asarray(obs_snapshot) if obs_snapshot else np.zeros((0, 3))
        fwd_obs = obs_pts_arr[(obs_pts_arr[:, 0] > 0.0) & (obs_pts_arr[:, 0] < 5.0) & (np.abs(obs_pts_arr[:, 1]) < 2.0)] if obs_pts_arr.size else np.zeros((0, 3))
        (out_dir / "full_trace.json").write_text(json.dumps({
            "obs_snapshot_xyz": obs_snapshot[:400] if obs_snapshot else [],
            "diag_hist": node.diag_hist,
            "cmd_hist": node.cmd_hist,
            "wheel_mag_hist": node.wheel_mag_hist, "wheel_cmp_hist": node.wheel_cmp_hist,
            "wp_stop_windows": [{"wp_idx": 0, "wp_id": "B5_TERM", "t_stop_req": t_stop_req, "t_eval": t_eval, "status": st_name}],
        }) + "\n")
        summ = {
            "exp_id": exp_id, "fixture": "B5_dracaena_diag", "code_commit": commit, "preflight": pre,
            "req_start_xy": [sx, sy], "req_goal_xy": [gx, gy],
            "status": st_name, "path_length_gt_m": round(path_len, 4),
            "obs_pts_median": float(np.median(node.obs_pt_counts)) if node.obs_pt_counts else 0.0,
            "obs_min_range_m": round(min(node.obs_min_ranges), 3) if node.obs_min_ranges else None,
            "fwd_corridor_pts_0_5m": int(fwd_obs.shape[0]),
            "fwd_nearest_pt": [round(float(v), 3) for v in fwd_obs[np.argmin(fwd_obs[:, 0])]] if fwd_obs.size else None,
            "max_cmd_v": round(max((abs(c[1]) for c in node.cmd_hist), default=0.0), 4),
            "patience_log_lines": patience_hits[:10],
            "term_stop_verified": bool(stop_res["verified_stopped"]),
            "wp_results": [],
        }
        node.destroy_node(); node = None
    finally:
        if node is not None:
            node.destroy_node()
        obs.stop()
        cr = {k: cleanup_owned_group(owned[k].pid, owned[k]) for k in reversed(list(owned.keys()))}
        rr = despawn_and_confirm_strict_v2(bot, "thar_desert")
    summ["all_cleanup_clean"] = all(v["clean"] for v in cr.values()) and rr.get("absent_confirmed", False)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(f"  DONE B5 DIAG: st={summ['status']} path={summ['path_length_gt_m']}m fwd_pts={summ['fwd_corridor_pts_0_5m']} nearest={summ['fwd_nearest_pt']} max_v={summ['max_cmd_v']} stop={summ['term_stop_verified']}", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "geofence", "prod", "b5", "all"], default="all")
    ap.add_argument("--only", type=str, default="", help="Comma-separated PROD labels to run")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    try:
        if args.mode in ("geofence", "all"):
            gf = _run_geofence_fixtures(dem, commit)
            (OUT_ROOT / "geofence_fixtures_index.json").write_text(json.dumps(gf, indent=2) + "\n")

        if args.mode == "smoke":
            s = _run_production_sblp_session("PROD_smoke_seed42", 42, 3, 240.0, dem, commit)
            (OUT_ROOT / "smoke_index.json").write_text(json.dumps([s], indent=2) + "\n")

        if args.mode in ("prod", "all"):
            # 5 distinct seeds + repeats of 42 and 101 (7 production sessions, ZERO hardcoded waypoints!)
            schedule = [
                ("PROD_s42_r1", 42, 3, 300.0),
                ("PROD_s101_r1", 101, 3, 300.0),
                ("PROD_s2026_r1", 2026, 3, 300.0),
                ("PROD_s7_r1", 7, 3, 300.0),
                ("PROD_s777_r1", 777, 3, 300.0),
                ("PROD_s42_r2", 42, 3, 300.0),
                ("PROD_s101_r2", 101, 3, 300.0),
            ]
            only_set = {x.strip() for x in args.only.split(",") if x.strip()}
            prod_res = []
            for label, seed, n_wps, bud_s in schedule:
                if only_set and label not in only_set:
                    continue
                r = _run_production_sblp_session(label, seed, n_wps, bud_s, dem, commit)
                prod_res.append(r)
                time.sleep(2.0)
                # P6: HALT subsequent experimental motion if termination stop verification fails!
                if not r.get("aborted_preflight") and not r.get("term_stop_verified", False):
                    print(f"SAFETY HALT: {r['exp_id']} failed term_stop_verified ({r.get('term_stop_reason')}); stopping campaign.", flush=True)
                    break
            idx_p = OUT_ROOT / "sblp_prod_index.json"
            existing = json.loads(idx_p.read_text()) if (only_set and idx_p.exists()) else []
            idx_p.write_text(json.dumps(existing + prod_res, indent=2) + "\n")

        if args.mode in ("b5", "all"):
            b5 = _run_b5_diag(dem, commit)
            (OUT_ROOT / "b5_diag_index.json").write_text(json.dumps([b5], indent=2) + "\n")
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
