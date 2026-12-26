#!/usr/bin/env python3
"""Task 43 P1/P4/P5: Controlled localization profile comparison (`custom` vs `task24`),
dynamic geofence lifecycle closure (`G1–G10` + near-boundary), and continuous
production SBLP campaign with sim-time dynamic budgets.

Zero hardcoded patrol waypoints! Production `sblp_goal_generator` (launched via
`sblp_nav2.launch.py`) is the SOLE source of patrol waypoints. Ground truth
remains strictly evaluation-only (+ WatchdogV3 safety).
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
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from geometry_msgs.msg import Twist
from tf2_ros import Buffer, TransformListener

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task43_localization_profile_and_sblp_closure"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from nav_supervisor import verify_sustained_stop  # noqa: E402
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at, _pc2_xyz_meta  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    check_motion_permission,
    check_pose_settled_strict,
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
)
from task40_guards import check_single_obstacle_pipeline, gz_topic_info_parsed  # noqa: E402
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


def _dump_node_params(node_name: str, path: Path) -> str:
    try:
        r = subprocess.run(["ros2", "param", "dump", node_name], capture_output=True, text=True, timeout=10)
        path.write_text((r.stdout + r.stderr).strip() + "\n")
        return "ok" if r.returncode == 0 else f"rc={r.returncode}"
    except Exception as exc:
        return str(exc)


def run_schedule_with_stop_gate(schedule: list[Any], run_fn) -> tuple[list[dict[str, Any]], bool]:
    """Production campaign loop enforcing P2.6: halt immediately if stop verification fails."""
    results: list[dict[str, Any]] = []
    halted = False
    for item in schedule:
        res = run_fn(*item)
        results.append(res)
        if not res.get("aborted_preflight") and not res.get("term_stop_verified", False):
            halted = True
            print(f"SAFETY HALT: {res.get('exp_id')} failed term_stop_verified ({res.get('term_stop_reason')}); blocking further motion.", flush=True)
            break
    return results, halted


class Task43Observer(Node):
    """Read-only telemetry + micro_burst/terminate clients with FULL untruncated GIDs & TRN/fuser diag."""

    def __init__(self, tag: str):
        super().__init__(
            f"task43_obs_{tag}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.mb_pub = self.create_publisher(String, "/sblp/micro_burst", 10)
        self.term_cli = self.create_client(Trigger, "/sblp/terminate_session")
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
        self.sblp_events: list[dict[str, Any]] = []
        self.sblp_states: list[dict[str, Any]] = []
        self.polygon_timeline: list[dict[str, Any]] = []
        self._last_poly_ver: int | None = None
        self.imu_raw_cnt = 0
        self.imu_dup_cnt = 0
        self._last_imu_ns: int | None = None
        self.fuser_applied_trn = 0
        self.fuser_gated_trn = 0
        self.fuser_no_trn_fac = 0
        self.trn_eval_cnt = 0
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self._last_est_t = -1.0
        self._last_odom_t = -1.0
        self._last_terra_t = -1.0

        self.create_subscription(Odometry, "/odometry/filtered", self._cb_odom, rq)
        self.create_subscription(Odometry, "/terramechanic_odom", self._cb_terra, rq)
        self.create_subscription(Twist, "/cmd_vel", self._cb_cmd, sq)
        self.create_subscription(JointState, "/joint_states", self._cb_js, sq)
        self.create_subscription(Imu, "/imu", self._cb_imu, rq)
        self.create_subscription(String, "/fuser/correction_diag", self._cb_fuser_diag, rq)
        self.create_subscription(String, "/trn/eval_diag", self._cb_trn_eval, rq)
        self.create_subscription(String, "/sblp/event", self._cb_sblp_event, rq)
        self.create_subscription(String, "/sblp/session_state", self._cb_sblp_state, rq)

    def sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cb_odom(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.2:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_est_t >= 0.2:
            ep = self.current_map_pose()
            if ep is not None:
                self.est_map_hist.append([round(ts, 4), round(ep[0], 4), round(ep[1], 4)])
                self._last_est_t = ts

    def _cb_terra(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_terra_t >= 0.2:
            self.terra_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_terra_t = ts

    def _cb_cmd(self, m: Twist):
        t = self.sim_now_s()
        self.last_cmd_v = float(m.linear.x)
        self.last_cmd_w = float(m.angular.z)
        self.cmd_hist.append([round(t, 4), round(self.last_cmd_v, 4), round(self.last_cmd_w, 4)])

    def _cb_js(self, m: JointState):
        ts = _msg_stamp_s(m)
        if ts is None or not m.name or not m.velocity:
            return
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
            # Correct P0.8 schema parsing: `gated` and `trn_fac` (NOT nonexistent `accepted`!)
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
        # P2.7: FULL untruncated endpoint GIDs!
        gids = sorted({bytes(p.endpoint_gid).hex() for p in info})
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
    tmp = Node(f"task43_estop_{int(time.time()*1000)%100000}")
    pub = tmp.create_publisher(Twist, "/cmd_vel", 10)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.35:
        pub.publish(Twist())
        time.sleep(0.05)
    tmp.destroy_node()


def _spawn_core_stack(out_dir: Path, bot: str, sx: float, sy: float, dem: np.ndarray, *, profile: str) -> dict[str, subprocess.Popen]:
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
        f"localization_profile:={profile}",
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
    ], out_dir / "loc.log")
    owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"], out_dir / "controller.log")
    owned["nav"] = _spawn_owned(["ros2", "launch", "bot_navigation", "nav2_trn.launch.py", "use_sim_time:=true", "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05"], out_dir / "nav.log")
    return owned


def _launch_sblp(out_dir: Path, *, seed: int, session_id: str) -> subprocess.Popen:
    return _spawn_owned([
        "ros2", "launch", "sblp_planner", "sblp_nav2.launch.py",
        "use_sim_time:=true", "use_terrain_gating:=true",
        f"seed:={seed}", f"session_id:={session_id}",
        "l_min:=8.0", "l_max:=80.0", "levy_beta:=1.8",
        "goal_timeout_s:=360.0", "goal_progress_timeout_s:=180.0",
    ], out_dir / "sblp.log")


def _wait_settled(obs: StrictGzPoseObserver, sx: float, sy: float, max_wait_s: float = 24.0):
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


def _compute_signed_lt_error(start_xy: tuple[float, float], goal_xy: tuple[float, float], gt_xy: tuple[float, float], est_xy: tuple[float, float]) -> tuple[float, float]:
    dx, dy = goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1]
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return 0.0, 0.0
    ux, uy = dx / L, dy / L
    vx, vy = -uy, ux
    ex, ey = est_xy[0] - gt_xy[0], est_xy[1] - gt_xy[1]
    return round(ex * ux + ey * uy, 4), round(ex * vx + ey * vy, 4)


def _run_sblp_session(label: str, profile: str, seed: int, target_wps: int, *, use_dynamic_budget: bool, max_wall_s: float, dem: np.ndarray, commit: str) -> dict[str, Any]:
    bot = "alpha"
    sx, sy = 0.0, 0.0
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_id = f"{label}_{ts_tag}"
    exp_id = session_id
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [{exp_id}] prof={profile} seed={seed} wps={target_wps} dyn_budget={use_dynamic_budget} pre={pre['status']} ===", flush=True)

    if not pre["permitted"]:
        s = {"exp_id": exp_id, "fixture": label, "profile": profile, "seed": seed, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        return s

    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: Task43Observer | None = None
    summary: dict[str, Any] = {}
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}

    try:
        obs.start()
        owned = _spawn_core_stack(out_dir, bot, sx, sy, dem, profile=profile)
        settled_ok, start_gt, settled_reason = _wait_settled(obs, sx, sy)
        ok_gi, gi_info, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        sp_imu_pubs = gi_info["publisher_count"] if ok_gi else None
        obs_pipe_ok, obs_info, _ = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))
        perm = check_motion_permission(settled_ok, settled_reason, preflight_verdict=pre["status"], imu_pub_ok=(sp_imu_pubs == 1), obs_pipe_ok=obs_pipe_ok)

        node = Task43Observer(f"t43_{int(time.time()*1000)%1000000}")
        dump_statuses: dict[str, str] = {}
        wd_reason = None
        term_resp = None
        term_reason_cls = "unknown"
        t_start_wall = time.monotonic()
        last_auth_t = 0.0
        last_ev_n = 0
        term_issued = False

        # Dynamic sim-time budget (P5): starts at 300 s, grows per dispatched waypoint distance / 0.35 m/s + 90 s turn margin
        sim_budget_s = 300.0
        t_first_dispatch_sim: float | None = None
        cum_step_m = 0.0

        if not perm["permitted"]:
            print(f"  ABORT {exp_id}: {perm['aborted_reason']}", flush=True)
            term_reason_cls = "preflight_or_settling_abort"
        else:
            node.nav_cli.wait_for_server(timeout_sec=15.0)
            owned["sblp"] = _launch_sblp(out_dir, seed=seed, session_id=session_id)
            t_pd = time.monotonic()
            while time.monotonic() - t_pd < 4.0:
                rclpy.spin_once(node, timeout_sec=0.05)

            # Dump exact effective runtime parameters for all 4 localization/SBLP nodes!
            for nm, fn in [
                ("/factor_graph_fuser", "params_fuser.yaml"),
                ("/local_dem_builder", "params_local_dem.yaml"),
                ("/trn_slam_node", "params_trn.yaml"),
                ("/sblp_goal_generator", "params_sblp.yaml"),
            ]:
                dump_statuses[nm] = _dump_node_params(nm, out_dir / fn)

            wd = SimulationWatchdogV3(WatchdogConfigV3(
                max_wall_duration_s=max_wall_s + 30.0,
                max_sim_duration_s=max_wall_s + 30.0,
                immobilization_window_s=24.0,
                telemetry_timeout_s=5.0,
                startup_grace_s=15.0,
            ))
            seq = 0
            while time.monotonic() - t_start_wall < max_wall_s:
                rclpy.spin_once(node, timeout_sec=0.05)
                if len(node.sblp_events) > last_ev_n:
                    for ev in node.sblp_events[last_ev_n:]:
                        en = ev.get("event")
                        if en == "DISPATCHED":
                            if t_first_dispatch_sim is None:
                                t_first_dispatch_sim = float(ev["sim_t_s"])
                            cum_step_m += float(ev.get("step_len_m") or 0.0)
                            if use_dynamic_budget:
                                sim_budget_s = max(sim_budget_s, cum_step_m / 0.35 + 120.0 * (target_wps))
                        if en in ("DISPATCHED", "ACCEPTED", "SUCCEEDED", "CANCELED", "ABORTED", "REJECTED", "NO_VALID_WAYPOINT"):
                            print(f"    EV {en} {ev.get('wp_id','')} xy=({ev.get('x','')},{ev.get('y','')}) l={ev.get('step_len_m','')} st={ev.get('status','')}", flush=True)
                    last_ev_n = len(node.sblp_events)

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
                        term_reason_cls = f"watchdog_{wd_reason}"
                        print(f"  WATCHDOG {exp_id}: {wd_reason}", flush=True)
                        break

                term_events = [e for e in node.sblp_events if e.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED")]
                if len(term_events) >= target_wps and not term_issued:
                    term_resp = node.call_terminate()
                    term_issued = True
                    term_reason_cls = "target_waypoints_reached"
                    break

                if use_dynamic_budget and t_first_dispatch_sim is not None and (node.sim_now_s() - t_first_dispatch_sim) >= sim_budget_s:
                    term_resp = node.call_terminate()
                    term_issued = True
                    term_reason_cls = "experiment_sim_budget"
                    break

            if not term_issued:
                term_resp = node.call_terminate()
                term_issued = True
                if term_reason_cls == "unknown":
                    term_reason_cls = "experiment_wall_budget"

        # Capture >=2.4 s fresh wheel+chassis source-stamped stop window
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

        # Reconstruct per-waypoint records purely from /sblp/event + raw poses + est_map_hist
        by_wp: dict[str, dict[str, Any]] = {}
        for ev in node.sblp_events:
            wid = ev.get("wp_id")
            if not wid:
                continue
            rec = by_wp.setdefault(wid, {"wp_id": wid})
            en = ev.get("event")
            if en == "DISPATCHED":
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
            elif en == "ACCEPTED":
                rec["action_uuid"] = ev.get("action_uuid")
                rec["accept_src_sim_s"] = ev.get("sim_t_s")
            elif en == "CANCEL_RESPONSE":
                rec["cancel_return_code"] = ev.get("cancel_return_code")
            elif en in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"):
                rec["status"] = ev.get("status")
                rec["action_uuid"] = rec.get("action_uuid") or ev.get("action_uuid")
                rec["result_src_sim_s"] = ev.get("sim_t_s")
                rec["cancel_reason"] = ev.get("cancel_reason")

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
            long_err, trans_err = (0.0, 0.0)
            if gt_end and est_end:
                long_err, trans_err = _compute_signed_lt_error((sx, sy), (gx, gy), (gt_end["x"], gt_end["y"]), (est_end[0], est_end[1]))
            wp_results.append({
                "wp_idx": idx_w, "wp_id": wid, "action_uuid": rec.get("action_uuid"),
                "req_goal_xy": rec["req_goal_xy"], "req_yaw": rec.get("req_yaw"),
                "step_len_m": rec.get("step_len_m"), "source": rec.get("source"),
                "attempts": rec.get("attempts"), "rejection_reasons": rec.get("rejection_reasons"),
                "turn_angle_rad": rec.get("turn_angle_rad"), "terrain_gate": rec.get("terrain_gate"),
                "polygon_version": rec.get("polygon_version"),
                "footprint_contained_at_goal": rec.get("footprint_contained_at_goal"),
                "status": rec.get("status", "IN_FLIGHT"),
                "cancel_reason": rec.get("cancel_reason"),
                "cancel_return_code": rec.get("cancel_return_code"),
                "dispatch_src_sim_s": t_d, "accept_src_sim_s": rec.get("accept_src_sim_s"), "result_src_sim_s": t_r,
                "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
                "est_err_m": round(est_err, 4) if est_err is not None else None,
                "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
                "signed_long_disc_m": long_err, "signed_trans_disc_m": trans_err,
                "phys_closest_m": round(d_act, 4) if d_act is not None else None,
                "phys_closest_lifecycle_m": round(d_lc, 4) if d_lc is not None else None,
                "phys_arrived_1m": bool(phys_err is not None and phys_err <= 1.0),
                "phys_arrived_2m": bool(phys_err is not None and phys_err <= 2.0),
                "gt_end_xy": [round(gt_end["x"], 4), round(gt_end["y"], 4)] if gt_end else None,
                "est_end_xy": est_end,
            })

        # Compute full-trajectory map-vs-GT RMSE
        est_errs = []
        gt_ts = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all if p.get("src_sim_s") is not None]
        if gt_ts:
            for te, ex, ey in node.est_map_hist:
                ng = min(gt_ts, key=lambda g: abs(g[0] - te))
                if abs(ng[0] - te) <= 0.25:
                    est_errs.append(math.hypot(ex - ng[1], ey - ng[2]))
        traj_rmse = math.sqrt(sum(e * e for e in est_errs) / len(est_errs)) if est_errs else None

        poly_tl = node.polygon_timeline or [{"sim_t_s": 0.0, "version": 0, "polygon": [[-150, -150], [150, -150], [150, 150], [-150, 150]]}]
        norm_tl = [(float(i["sim_t_s"]), [(float(v[0]), float(v[1])) for v in i["polygon"]], int(i["version"])) for i in poly_tl]
        s_pose = [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None]
        containment = evaluate_trajectory_containment(s_pose, norm_tl, bounds=ALPHA_FULL_COLLISION_BOUNDS)

        path_len = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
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
            "sblp_events": node.sblp_events,
            "sblp_states": node.sblp_states,
            "polygon_timeline": poly_tl,
            "wp_stop_windows": [{"wp_idx": 0, "wp_id": "SESSION_TERM", "t_stop_req": t_stop_req, "t_eval": t_eval, "status": "TERMINATED"}],
        }) + "\n")

        summary = {
            "exp_id": exp_id, "fixture": label, "profile": profile, "session_id": session_id, "seed": seed,
            "code_commit": commit, "preflight": pre, "param_dumps": dump_statuses,
            "production_sblp": True, "target_wps": target_wps,
            "sim_budget_s": round(sim_budget_s, 1), "term_reason_cls": term_reason_cls,
            "obs_start_xy": [round(start_gt["x"], 4), round(start_gt["y"], 4)] if start_gt else None,
            "path_length_gt_m": round(path_len, 4),
            "map_rmse_m": round(traj_rmse, 4) if traj_rmse is not None else None,
            "fuser_applied_trn": node.fuser_applied_trn,
            "fuser_gated_trn": node.fuser_gated_trn,
            "fuser_no_trn_fac": node.fuser_no_trn_fac,
            "trn_eval_cnt": node.trn_eval_cnt,
            "cmd_vel_max_pubs_continuous": max((c["publisher_count"] for c in node.cmd_auth_hist), default=0),
            "cmd_auth_max_gap_s": round(max(auth_dts), 3) if auth_dts else None,
            "cmd_auth_median_gap_s": round(float(np.median(auth_dts)), 3) if auth_dts else None,
            "imu_raw_cnt": node.imu_raw_cnt, "imu_dup_cnt": node.imu_dup_cnt,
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
            "session_complete_all_suc": sum(1 for w in wp_results if w["status"] == "SUCCEEDED") >= target_wps,
            "session_complete_all_2m": sum(1 for w in wp_results if w["phys_arrived_2m"]) >= target_wps,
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

    summary["cleanup_report"] = cleanup_report
    summary["removal_report"] = rem_report
    summary["all_cleanup_clean"] = all(v["clean"] for v in cleanup_report.values()) and rem_report.get("absent_confirmed", False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    w0 = wp_results[0] if wp_results else {}
    print(f"  DONE {exp_id}: prof={profile} wps={summary['waypoints_succeeded']}/{summary['waypoints_generated']} 2m={summary['waypoints_phys_2m']} rmse={summary['map_rmse_m']}m w0_phys={w0.get('phys_err_m')}m w0_disc={w0.get('loc_disc_m')}m trn={summary['fuser_applied_trn']}/{summary['fuser_gated_trn']} stop={summary['term_stop_verified']} clean={summary['all_cleanup_clean']}", flush=True)
    return summary


def _run_geofence_closure(profile: str, dem: np.ndarray, commit: str) -> dict[str, Any]:
    bot = "alpha"
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"GEOFENCE_T43_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [GEOFENCE CLOSURE {exp_id}] prof={profile} pre={pre['status']} ===", flush=True)
    if not pre["permitted"]:
        return {"exp_id": exp_id, "aborted_preflight": True, "preflight": pre}
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: Task43Observer | None = None
    results = []
    try:
        obs.start()
        owned = _spawn_core_stack(out_dir, bot, 0.0, 0.0, dem, profile=profile)
        settled_ok, start_gt, settled_reason = _wait_settled(obs, 0.0, 0.0)
        node = Task43Observer(f"gf43_{int(time.time()*1000)%1000000}")
        node.nav_cli.wait_for_server(timeout_sec=15.0)
        owned["sblp"] = _launch_sblp(out_dir, seed=42, session_id=exp_id)

        def wait_st(n_prev: int, wait_s: float = 5.0):
            t0 = time.monotonic()
            while time.monotonic() - t0 < wait_s:
                rclpy.spin_once(node, timeout_sec=0.05)
                if len(node.sblp_states) > n_prev:
                    t1 = time.monotonic()
                    while time.monotonic() - t1 < 1.0:
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break

        t0 = time.monotonic()
        while time.monotonic() - t0 < 25.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if any(e.get("event") == "ACCEPTED" for e in node.sblp_events):
                break
        aw = next((e for e in reversed(node.sblp_events) if e.get("event") == "DISPATCHED"), {})
        ax, ay = float(aw.get("x", 0.0)), float(aw.get("y", 0.0))

        # G1 unchanged
        n0 = len(node.sblp_states); node.publish_micro_burst({"polygon": [-150, -150, 150, -150, 150, 150, -150, 150]}); wait_st(n0)
        s1 = node.sblp_states[-1]; results.append({"id": "G1_valid_unchanged", "pass": s1.get("last_event") == "geofence_updated_valid" and s1.get("polygon_version") == 1})
        # G2 expand
        n0 = len(node.sblp_states); node.publish_micro_burst({"polygon": [-200, -200, 200, -200, 200, 200, -200, 200]}); wait_st(n0)
        s2 = node.sblp_states[-1]; results.append({"id": "G2_valid_expansion", "pass": s2.get("last_event") == "geofence_updated_valid" and s2.get("polygon_version") == 2})
        # G6 invalid bowtie rollback
        n0 = len(node.sblp_states); node.publish_micro_burst({"polygon": [0, 0, 10, 10, 10, 0, 0, 10]}); wait_st(n0)
        s6 = node.sblp_states[-1]; results.append({"id": "G6_invalid_atomic_rollback", "pass": s6.get("last_event") == "geofence_update_rejected" and s6.get("polygon_version") == 2})
        # G3 shrink retaining active goal
        cp = node.current_map_pose() or (0.0, 0.0); pad = 5.0
        n0 = len(node.sblp_states); node.publish_micro_burst({"polygon": [min(cp[0], ax)-pad, min(cp[1], ay)-pad, max(cp[0], ax)+pad, min(cp[1], ay)-pad, max(cp[0], ax)+pad, max(cp[1], ay)+pad, min(cp[0], ax)-pad, max(cp[1], ay)+pad]}); wait_st(n0)
        s3 = node.sblp_states[-1]; results.append({"id": "G3_shrink_retain_goal", "pass": s3.get("last_event") == "geofence_updated_valid" and s3.get("polygon_version") == 3})
        # G4 shrink invalidating active goal
        cp = node.current_map_pose() or (0.0, 0.0); ev0 = len(node.sblp_events); n0 = len(node.sblp_states)
        node.publish_micro_burst({"polygon": [cp[0]-1.5, cp[1]-1.5, cp[0]+1.5, cp[1]-1.5, cp[0]+1.5, cp[1]+1.5, cp[0]-1.5, cp[1]+1.5]}); wait_st(n0, 5.0)
        nevs = [e.get("event") for e in node.sblp_events[ev0:]]
        results.append({"id": "G4_shrink_invalidate_goal", "pass": "CANCEL_REQUESTED" in nevs and "CANCEL_RESPONSE" in nevs and "CANCELED" in nevs, "events": nevs})
        # G10 no feasible waypoint
        ev10 = len(node.sblp_events); t_w = time.monotonic()
        while time.monotonic() - t_w < 5.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if any(e.get("event") == "NO_VALID_WAYPOINT" for e in node.sblp_events[ev10:]):
                break
        results.append({"id": "G10_no_feasible_waypoint", "pass": any(e.get("event") == "NO_VALID_WAYPOINT" for e in node.sblp_events[ev10:])})
        # G5 exclude current footprint
        n0 = len(node.sblp_states); node.publish_micro_burst({"polygon": [50, 50, 80, 50, 80, 80, 50, 80]}); wait_st(n0)
        s5 = node.sblp_states[-1]; results.append({"id": "G5_exclude_current_footprint", "pass": s5.get("geofence_hold_reason") == "footprint_outside_geofence"})
        # G9 update after terminate (FIXED in Task 43 P2.1!)
        term_r = node.call_terminate(); ev9 = len(node.sblp_events)
        node.publish_micro_burst({"polygon": [-100, -100, 100, -100, 100, 100, -100, 100]})
        t_w = time.monotonic()
        while time.monotonic() - t_w < 3.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if any(e.get("event") == "GEOFENCE_UPDATE_IGNORED_TERMINATED" for e in node.sblp_events[ev9:]):
                break
        g9_evs = [e.get("event") for e in node.sblp_events[ev9:]]
        results.append({"id": "G9_update_after_terminate", "pass": term_r.get("ok", False) and "GEOFENCE_UPDATE_IGNORED_TERMINATED" in g9_evs, "events": g9_evs})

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

        poly_tl = node.polygon_timeline
        norm_tl = [(float(i["sim_t_s"]), [(float(v[0]), float(v[1])) for v in i["polygon"]], int(i["version"])) for i in poly_tl]
        s_pose = [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None]
        cont = evaluate_trajectory_containment(s_pose, norm_tl, bounds=ALPHA_FULL_COLLISION_BOUNDS)
        path_len = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
        (out_dir / "full_trace.json").write_text(json.dumps({
            "sblp_events": node.sblp_events, "sblp_states": node.sblp_states,
            "polygon_timeline": poly_tl, "est_map_hist": node.est_map_hist,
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
        time.sleep(2.0)

    summ = {
        "exp_id": exp_id, "fixture": "GEOFENCE_T43", "profile": profile, "code_commit": commit, "preflight": pre,
        "production_sblp": False, "path_length_gt_m": round(path_len, 4),
        "fixtures": results, "containment": cont,
        "term_stop_verified": bool(stop_res["verified_stopped"]), "term_stop_reason": str(stop_res["reason"]),
        "all_cleanup_clean": all(v["clean"] for v in cr.values()) and rr.get("absent_confirmed", False),
        "wp_results": [],
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    for r in results:
        print(f"  {r['id']:32s}: pass={r['pass']}", flush=True)
    print(f"  CONTAINMENT: upd_excl={cont['update_induced_exclusions']} mov_cross={cont['movement_induced_crossings']} max_exc={cont['max_excursion_m']}m", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["profile", "geofence", "prod", "all"], default="profile")
    ap.add_argument("--profile", choices=["custom", "task24"], default="task24")
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    rclpy.init()
    try:
        if args.mode in ("profile", "all"):
            # P1: Alternating custom vs task24 on seed 42 w0 (3 reps each) + seed 101 & 2026 controls
            sched = [
                ("P_s42_custom_r1", "custom", 42, 1),
                ("P_s42_task24_r1", "task24", 42, 1),
                ("P_s42_custom_r2", "custom", 42, 1),
                ("P_s42_task24_r2", "task24", 42, 1),
                ("P_s42_custom_r3", "custom", 42, 1),
                ("P_s42_task24_r3", "task24", 42, 1),
                ("P_s101_custom", "custom", 101, 1),
                ("P_s101_task24", "task24", 101, 1),
                ("P_s2026_custom", "custom", 2026, 1),
                ("P_s2026_task24", "task24", 2026, 1),
            ]
            if only_set:
                sched = [s for s in sched if s[0] in only_set]
            rows, halted = run_schedule_with_stop_gate(
                sched, lambda lb, pr, sd, nw: _run_sblp_session(lb, pr, sd, nw, use_dynamic_budget=True, max_wall_s=360.0, dem=dem, commit=commit)
            )
            p_idx = OUT_ROOT / "profile_comparison_index.json"
            prev = json.loads(p_idx.read_text()) if (only_set and p_idx.exists()) else []
            p_idx.write_text(json.dumps(prev + rows, indent=2) + "\n")
            if halted:
                return

        if args.mode in ("geofence", "all"):
            gf = _run_geofence_closure(args.profile, dem, commit)
            (OUT_ROOT / "geofence_fixtures_index.json").write_text(json.dumps([gf], indent=2) + "\n")
            if not gf.get("aborted_preflight") and not gf.get("term_stop_verified", False):
                print("SAFETY HALT: geofence fixture failed term_stop_verified", flush=True)
                return

        if args.mode in ("prod", "all"):
            sched = [
                ("T43_s42_r1", args.profile, 42, 3),
                ("T43_s101_r1", args.profile, 101, 3),
                ("T43_s2026_r1", args.profile, 2026, 3),
                ("T43_s7_r1", args.profile, 7, 3),
                ("T43_s777_r1", args.profile, 777, 3),
                ("T43_s42_r2", args.profile, 42, 3),
                ("T43_s101_r2", args.profile, 101, 3),
            ]
            if only_set:
                sched = [s for s in sched if s[0] in only_set]
            rows, _ = run_schedule_with_stop_gate(
                sched, lambda lb, pr, sd, nw: _run_sblp_session(lb, pr, sd, nw, use_dynamic_budget=True, max_wall_s=720.0, dem=dem, commit=commit)
            )
            p_idx = OUT_ROOT / "sblp_prod_index.json"
            prev = json.loads(p_idx.read_text()) if (only_set and p_idx.exists()) else []
            p_idx.write_text(json.dumps(prev + rows, indent=2) + "\n")
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
