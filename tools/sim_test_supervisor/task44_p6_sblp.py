#!/usr/bin/env python3
"""Task 44 P6: Genuine production SBLP revalidation with Task 44 fixes:
- Configurable `zero_delta_debounce_s` (validated in P4).
- Per-leg dispatch reference for signed longitudinal/transverse projections (fixes P0.6).
- Acquisition-time TF lookup with explicit fallback counter (fixes P0.7).
- Non-blocking background parameter dump keeping `/cmd_vel` authority polling tight (fixes P0.10).
- Strict replay v3 compatibility (`robot_id`, full event UUIDs, SESSION_TERM stop window).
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
OUT_ROOT = REPO / "docs/validation/task44_localization_and_dual_robot_isolation"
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
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    check_motion_permission,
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
    _launch_sblp,
    _msg_stamp_s,
    _ros_info_text,
    _spawn_owned,
    _wait_settled,
)
from task44_p4_campaign import _path_len_xy, _spawn_p4_stack  # noqa: E402
from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3  # noqa: E402


class P6Observer(Node):
    def __init__(self, tag: str):
        super().__init__(
            f"t44_p6_obs_{tag}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.term_cli = self.create_client(Trigger, "/sblp/terminate_session")
        self.nav_cli = ActionClient(self, NavigateToPose, "/navigate_to_pose")

        self.odom_hist: list[list[float]] = []
        self.terra_hist: list[list[float]] = []
        self.est_map_hist: list[list[float]] = []
        self.est_tf_exact_cnt = 0
        self.est_tf_fallback_cnt = 0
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

    def _lookup_map_pose_acq(self, stamp_msg) -> tuple[float, float] | None:
        if stamp_msg is not None:
            try:
                t_acq = Time.from_msg(stamp_msg)
                tf = self.tf_buf.lookup_transform("map", "base_footprint", t_acq, timeout=Duration(seconds=0.0))
                self.est_tf_exact_cnt += 1
                return (float(tf.transform.translation.x), float(tf.transform.translation.y))
            except Exception:
                pass
        try:
            tf = self.tf_buf.lookup_transform("map", "base_footprint", Time())
            self.est_tf_fallback_cnt += 1
            return (float(tf.transform.translation.x), float(tf.transform.translation.y))
        except Exception:
            return None

    def _cb_odom(self, m: Odometry):
        ts = _msg_stamp_s(m) or self.sim_now_s()
        if ts - self._last_odom_t >= 0.2:
            self.odom_hist.append([round(ts, 4), round(float(m.pose.pose.position.x), 4), round(float(m.pose.pose.position.y), 4)])
            self._last_odom_t = ts
        if ts - self._last_est_t >= 0.2:
            ep = self._lookup_map_pose_acq(m.header.stamp)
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
                self.polygon_timeline.append({"sim_t_s": float(st.get("sim_t_s") or self.sim_now_s()), "version": int(pv), "polygon": poly})
        except Exception:
            pass

    def sample_cmd_authority(self) -> dict[str, Any]:
        info = self.get_publishers_info_by_topic("/cmd_vel")
        nodes = sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})
        gids = sorted({bytes(p.endpoint_gid).hex() for p in info})
        rec = {"sim_t_s": round(self.sim_now_s(), 4), "publisher_count": len(info), "nodes": nodes, "gids": gids}
        self.cmd_auth_hist.append(rec)
        return rec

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


def _dump_sblp_params_async(out_dir: Path) -> tuple[threading.Thread, dict[str, str]]:
    statuses: dict[str, str] = {}

    def _run():
        for nm, fn in [
            ("/terramechanic_odometry_node", "params_terra.yaml"),
            ("/factor_graph_fuser", "params_fuser.yaml"),
            ("/local_dem_builder", "params_local_dem.yaml"),
            ("/trn_slam_node", "params_trn.yaml"),
            ("/sblp_goal_generator", "params_sblp.yaml"),
        ]:
            statuses[nm] = _dump_node_params(nm, out_dir / fn)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th, statuses


def _run_session(label: str, seed: int, target_wps: int, debounce_s: float, max_wall_s: float, dem: np.ndarray, commit: str) -> dict[str, Any]:
    bot = "alpha"
    sx, sy = 0.0, 0.0
    pre = preflight_4state_live(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_id = f"{label}_{ts_tag}"
    out_dir = RUNS_DIR / session_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [{session_id}] seed={seed} wps={target_wps} deb={debounce_s} pre={pre['status']} ===", flush=True)
    if not pre["permitted"]:
        s = {"exp_id": session_id, "fixture": label, "seed": seed, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
        return s

    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    owned: dict[str, subprocess.Popen] = {}
    node: P6Observer | None = None
    summary: dict[str, Any] = {}
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}
    wp_results: list[dict[str, Any]] = []

    try:
        obs.start()
        owned = _spawn_p4_stack(out_dir, bot, sx, sy, dem, debounce_s=debounce_s)
        settled_ok, start_gt, settled_reason = _wait_settled(obs, sx, sy)
        ok_gi, gi_info, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        obs_pipe_ok, _, _ = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))
        perm = check_motion_permission(settled_ok, settled_reason, preflight_verdict=pre["status"], imu_pub_ok=(ok_gi and gi_info["publisher_count"] == 1), obs_pipe_ok=obs_pipe_ok)

        node = P6Observer(f"p6_{int(time.time()*1000)%1000000}")
        dump_th: threading.Thread | None = None
        dump_statuses: dict[str, str] = {}
        wd_reason = None
        term_resp = None
        term_reason_cls = "unknown"
        t_start_wall = time.monotonic()
        last_auth_t = 0.0
        last_ev_n = 0
        term_issued = False
        sim_budget_s = 300.0
        t_first_dispatch_sim: float | None = None
        cum_step_m = 0.0

        if not perm["permitted"]:
            term_reason_cls = "preflight_or_settling_abort"
            print(f"  ABORT {session_id}: {perm['aborted_reason']}", flush=True)
        else:
            node.nav_cli.wait_for_server(timeout_sec=20.0)
            owned["sblp"] = _launch_sblp(out_dir, seed=seed, session_id=session_id)
            tp = time.monotonic()
            while time.monotonic() - tp < 3.0:
                rclpy.spin_once(node, timeout_sec=0.05)
            dump_th, dump_statuses = _dump_sblp_params_async(out_dir)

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
                            sim_budget_s = max(sim_budget_s, cum_step_m / 0.35 + 120.0 * target_wps)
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
                        break

                term_events = [e for e in node.sblp_events if e.get("event") in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED")]
                if len(term_events) >= target_wps and not term_issued:
                    term_resp = node.call_terminate()
                    term_issued = True
                    term_reason_cls = "target_waypoints_reached"
                    break
                if t_first_dispatch_sim is not None and (node.sim_now_s() - t_first_dispatch_sim) >= sim_budget_s:
                    term_resp = node.call_terminate()
                    term_issued = True
                    term_reason_cls = "experiment_sim_budget"
                    break

            if not term_issued:
                term_resp = node.call_terminate()
                term_issued = True
                if term_reason_cls == "unknown":
                    term_reason_cls = "experiment_wall_budget"
            if dump_th is not None:
                dump_th.join(timeout=2.0)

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
        stop_res = verify_sustained_stop(node.wheel_mag_hist, gt_ch, t_stop_req, eval_t=t_eval, wheel_complete_hist=node.wheel_cmp_hist, chassis_stamp_source="gz_source_stamp")
        fallback_invoked = False
        if not stop_res["verified_stopped"]:
            fallback_invoked = True
            _emergency_zero_burst()

        # Reconstruct per-waypoint records using PER-LEG DISPATCH REFERENCE (fixes P0.6!)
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
                rec["dispatch_src_sim_s"] = ev.get("sim_t_s")
            elif en == "ACCEPTED":
                rec["action_uuid"] = ev.get("action_uuid")
                rec["accept_src_sim_s"] = ev.get("sim_t_s")
            elif en in ("SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"):
                rec["status"] = ev.get("status")
                rec["action_uuid"] = rec.get("action_uuid") or ev.get("action_uuid")
                rec["result_src_sim_s"] = ev.get("sim_t_s")

        for idx_w, wid in enumerate(sorted(by_wp.keys())):
            rec = by_wp[wid]
            if "req_goal_xy" not in rec:
                continue
            gx, gy = float(rec["req_goal_xy"][0]), float(rec["req_goal_xy"][1])
            t_d = rec.get("dispatch_src_sim_s")
            t_r = rec.get("result_src_sim_s")
            gt_disp = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t_d)), default=None) if t_d is not None else None
            leg_ref = (float(gt_disp["x"]), float(gt_disp["y"])) if gt_disp else (sx, sy)
            gt_end = min((p for p in p_all if p.get("src_sim_s") is not None), key=lambda p: abs(float(p["src_sim_s"]) - float(t_r)), default=(p_all[-1] if p_all else None)) if t_r is not None else (p_all[-1] if p_all else None)
            d_act = min((math.hypot(p["x"] - gx, p["y"] - gy) for p in p_all if p.get("src_sim_s") is not None and t_d is not None and t_r is not None and float(t_d) <= float(p["src_sim_s"]) <= float(t_r)), default=None)
            est_end = None
            if node.est_map_hist and t_r is not None:
                ne = min(node.est_map_hist, key=lambda e: abs(e[0] - float(t_r)))
                est_end = [ne[1], ne[2]]
            phys_err = math.hypot(gt_end["x"] - gx, gt_end["y"] - gy) if gt_end else None
            est_err = math.hypot(est_end[0] - gx, est_end[1] - gy) if est_end else None
            loc_disc = math.hypot(gt_end["x"] - est_end[0], gt_end["y"] - est_end[1]) if (gt_end and est_end) else None
            long_err, trans_err = _compute_signed_lt_error(leg_ref, (gx, gy), (gt_end["x"], gt_end["y"]), (est_end[0], est_end[1])) if (gt_end and est_end) else (0.0, 0.0)
            wp_results.append({
                "wp_idx": idx_w, "wp_id": wid, "action_uuid": rec.get("action_uuid"),
                "leg_ref_xy": [round(leg_ref[0], 4), round(leg_ref[1], 4)],
                "req_goal_xy": rec["req_goal_xy"], "step_len_m": rec.get("step_len_m"),
                "status": rec.get("status", "IN_FLIGHT"),
                "dispatch_src_sim_s": t_d, "accept_src_sim_s": rec.get("accept_src_sim_s"), "result_src_sim_s": t_r,
                "phys_err_m": round(phys_err, 4) if phys_err is not None else None,
                "est_err_m": round(est_err, 4) if est_err is not None else None,
                "loc_disc_m": round(loc_disc, 4) if loc_disc is not None else None,
                "signed_long_disc_m": long_err, "signed_trans_disc_m": trans_err,
                "phys_closest_m": round(d_act, 4) if d_act is not None else None,
                "phys_arrived_1m": bool(phys_err is not None and phys_err <= 1.0),
                "phys_arrived_2m": bool(phys_err is not None and phys_err <= 2.0),
                "gt_end_xy": [round(gt_end["x"], 4), round(gt_end["y"], 4)] if gt_end else None,
                "est_end_xy": est_end,
            })

        gt_ts = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all if p.get("src_sim_s") is not None]
        est_errs = []
        for te, ex, ey in node.est_map_hist:
            if gt_ts:
                ng = min(gt_ts, key=lambda g: abs(g[0] - te))
                if abs(ng[0] - te) <= 0.25:
                    est_errs.append(math.hypot(ex - ng[1], ey - ng[2]))
        traj_rmse = math.sqrt(sum(e * e for e in est_errs) / len(est_errs)) if est_errs else None
        gt_path = sum(math.hypot(p_all[i]["x"] - p_all[i - 1]["x"], p_all[i]["y"] - p_all[i - 1]["y"]) for i in range(1, len(p_all)))
        terra_path = _path_len_xy(node.terra_hist)
        poly_tl = node.polygon_timeline or [{"sim_t_s": 0.0, "version": 0, "polygon": [[-150, -150], [150, -150], [150, 150], [-150, 150]]}]
        norm_tl = [(float(i["sim_t_s"]), [(float(v[0]), float(v[1])) for v in i["polygon"]], int(i["version"])) for i in poly_tl]
        s_pose = [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all if p.get("src_sim_s") is not None]
        containment = evaluate_trajectory_containment(s_pose, norm_tl, bounds=ALPHA_FULL_COLLISION_BOUNDS)
        auth_dts = [node.cmd_auth_hist[i]["sim_t_s"] - node.cmd_auth_hist[i - 1]["sim_t_s"] for i in range(1, len(node.cmd_auth_hist))]

        (out_dir / "full_trace.json").write_text(json.dumps({
            "odom_hist": node.odom_hist, "terra_hist": node.terra_hist, "est_map_hist": node.est_map_hist,
            "cmd_hist": node.cmd_hist, "wheel_mag_hist": node.wheel_mag_hist, "wheel_cmp_hist": node.wheel_cmp_hist,
            "cmd_auth_hist": node.cmd_auth_hist, "fuser_diag_hist": node.fuser_diag_hist, "trn_eval_hist": node.trn_eval_hist,
            "sblp_events": node.sblp_events, "sblp_states": node.sblp_states, "polygon_timeline": poly_tl,
            "wp_stop_windows": [{"wp_idx": 0, "wp_id": "SESSION_TERM", "t_stop_req": t_stop_req, "t_eval": t_eval, "status": "TERMINATED"}],
        }) + "\n")

        summary = {
            "exp_id": session_id, "fixture": label, "profile": "task24", "debounce_s": debounce_s,
            "session_id": session_id, "robot_id": bot, "seed": seed, "code_commit": commit,
            "preflight": pre, "param_dumps": dump_statuses, "production_sblp": True, "target_wps": target_wps,
            "sim_budget_s": round(sim_budget_s, 1), "term_reason_cls": term_reason_cls,
            "path_length_gt_m": round(gt_path, 4), "terra_path_m": round(terra_path, 4),
            "terra_over_gt": round(terra_path / gt_path, 4) if gt_path > 0.5 else None,
            "map_rmse_m": round(traj_rmse, 4) if traj_rmse is not None else None,
            "est_tf_exact_cnt": node.est_tf_exact_cnt, "est_tf_fallback_cnt": node.est_tf_fallback_cnt,
            "fuser_applied_trn": node.fuser_applied_trn, "fuser_gated_trn": node.fuser_gated_trn,
            "cmd_vel_max_pubs_continuous": max((c["publisher_count"] for c in node.cmd_auth_hist), default=0),
            "cmd_auth_max_gap_s": round(max(auth_dts), 3) if auth_dts else None,
            "imu_raw_cnt": node.imu_raw_cnt, "imu_dup_cnt": node.imu_dup_cnt,
            "wd_reason": wd_reason, "terminate_response": term_resp,
            "term_stop_verified": bool(stop_res["verified_stopped"]), "term_stop_reason": str(stop_res["reason"]),
            "fallback_stop_invoked": fallback_invoked, "containment": containment,
            "wp_results": wp_results,
            "waypoints_generated": len(wp_results),
            "waypoints_succeeded": sum(1 for w in wp_results if w["status"] == "SUCCEEDED"),
            "waypoints_canceled": sum(1 for w in wp_results if w["status"] == "CANCELED"),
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
    print(f"  DONE {session_id}: {summary['waypoints_succeeded']}/{summary['waypoints_generated']} 2m={summary['waypoints_phys_2m']} rmse={summary['map_rmse_m']}m t/GT={summary['terra_over_gt']} auth_gap={summary['cmd_auth_max_gap_s']}s stop={summary['term_stop_verified']} clean={summary['all_cleanup_clean']}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debounce-s", type=float, default=0.10)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dem = load_dem_bin(DEM_BIN)
    schedule = [
        ("T44_s42_r1", 42, 3, args.debounce_s, 720.0),
        ("T44_s101_r1", 101, 3, args.debounce_s, 720.0),
        ("T44_s2026_r1", 2026, 3, args.debounce_s, 720.0),
        ("T44_s7_r1", 7, 3, args.debounce_s, 720.0),
        ("T44_s777_r1", 777, 3, args.debounce_s, 720.0),
    ]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        schedule = [s for s in schedule if s[0] in want]

    rclpy.init()
    try:
        for item in schedule:
            res = _run_session(*item, dem=dem, commit=commit)
            if not res.get("aborted_preflight") and not res.get("term_stop_verified", False):
                print(f"SAFETY HALT: {res['exp_id']} failed stop verification!", flush=True)
                return 2
    finally:
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
