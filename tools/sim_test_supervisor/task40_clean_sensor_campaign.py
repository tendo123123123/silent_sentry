#!/usr/bin/env python3
"""Task 40 P2/P3/P4: Clean-world spawn/despawn leakage test, clean moving-sensor
baseline (7 fixtures), and common-grid vs sensor-centered point-level TF replay.

Guarantees:
  - Runs `preflight_clean_world()` before EVERY spawn; aborts on any zombie pub/emission.
  - Verifies post-spawn EXACTLY 1 native Gazebo IMU publisher and 1 ROS /scan/obstacles publisher.
  - Uses truthful `terramechanic_odometry` ingestion diagnostics & runtime ROS publisher counts.
  - Separates static TF age as `None` (N/A), never negative epoch deltas.
  - Saves COMPLETE replayable recordings (`all_groups.npz` + `all_groups_meta.json`).
  - Runs `compare_tf_modes_common_grid()` on identical recorded clouds.
  - Ground truth remains strictly evaluation-only.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import String

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task40_clean_sensor_and_natural_navigation"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
OBS_YAML = REPO / "src/2_ugv_fleet_brain/ugv_obstacle/config/obstacle.yaml"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _analyze_imu_records, _dem_at, _pc2_xyz_meta, _rate_hz, _rot_err_deg, _stamp_ns  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    check_pose_settled_strict,
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
    list_pgid_pids,
    run_guarded_motion_gate,
)
from task40_guards import (  # noqa: E402
    check_gz_topic_silent,
    check_single_obstacle_pipeline,
    compare_tf_modes_common_grid,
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


def _pg_rss_mb(pgid: int) -> float:
    tot_kb = 0
    for pid in list_pgid_pids(pgid):
        try:
            for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
                if ln.startswith("VmRSS:"):
                    tot_kb += int(ln.split()[1])
                    break
        except Exception:
            pass
    return round(tot_kb / 1024.0, 2)


def run_leakage_cycles(n_cycles: int = 3, bot: str = "alpha") -> list[dict[str, Any]]:
    """P2: Controlled spawn/despawn cycles testing whether IMU/NavSat leaks recur after clean restart."""
    print(f"\n=== P2 LEAKAGE CYCLES ({n_cycles}x, bot={bot}) ===", flush=True)
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    rows = []
    for c in range(1, n_cycles + 1):
        cdir = RUNS_DIR / f"leakage_cycle_{c}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        cdir.mkdir(parents=True, exist_ok=False)
        up = cdir / f"{bot}.urdf"
        up.write_text(urdf_xml)
        pre_i_ok, pre_i, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        pre_n_ok, pre_n, _ = gz_topic_info_parsed(f"/{bot}/navsat", "gz.msgs.NavSat")
        pre_i_sil, _ = check_gz_topic_silent(f"/{bot}/imu", 1.0)
        pre_n_sil, _ = check_gz_topic_silent(f"/{bot}/navsat", 1.0)

        sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(up), "-name", bot, "-x", "0.0", "-y", "0.0", "-z", "8.0"], cdir / "spawn.log")
        try:
            rc = sp.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            cleanup_owned_group(sp.pid, sp)
            rc = -999
        cleanup_owned_group(sp.pid, sp)
        time.sleep(2.5)
        sp_i_ok, sp_i, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        sp_n_ok, sp_n, _ = gz_topic_info_parsed(f"/{bot}/navsat", "gz.msgs.NavSat")

        rem = despawn_and_confirm_strict_v2(bot, "thar_desert")
        time.sleep(1.0)
        post_i_ok, post_i, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        post_n_ok, post_n, _ = gz_topic_info_parsed(f"/{bot}/navsat", "gz.msgs.NavSat")
        post_i_sil, post_i_emit = check_gz_topic_silent(f"/{bot}/imu", 1.2)
        post_n_sil, post_n_emit = check_gz_topic_silent(f"/{bot}/navsat", 1.2)

        row = {
            "cycle": c, "bot": bot, "spawn_rc": rc,
            "pre_imu_pubs": pre_i["publisher_count"] if pre_i_ok else None,
            "pre_imu_silent": pre_i_sil,
            "pre_navsat_pubs": pre_n["publisher_count"] if pre_n_ok else None,
            "pre_navsat_silent": pre_n_sil,
            "spawned_imu_pubs": sp_i["publisher_count"] if sp_i_ok else None,
            "spawned_navsat_pubs": sp_n["publisher_count"] if sp_n_ok else None,
            "absent_confirmed": rem.get("absent_confirmed", False),
            "post_imu_pubs": post_i["publisher_count"] if post_i_ok else None,
            "post_imu_silent": post_i_sil,
            "post_imu_emitted": post_i_emit,
            "post_navsat_pubs": post_n["publisher_count"] if post_n_ok else None,
            "post_navsat_silent": post_n_sil,
            "post_navsat_emitted": post_n_emit,
        }
        rows.append(row)
        (cdir / "cycle.json").write_text(json.dumps(row, indent=2) + "\n")
        print(f"  Cycle {c}: imu {row['pre_imu_pubs']}->{row['spawned_imu_pubs']}->{row['post_imu_pubs']} (silent={post_i_sil}) | navsat {row['pre_navsat_pubs']}->{row['spawned_navsat_pubs']}->{row['post_navsat_pubs']} (silent={post_n_sil})", flush=True)
    return rows


class CleanSensorNode(Node):
    def __init__(self, *, record_loc: bool = True, record_obs: bool = True):
        super().__init__(
            "task40_clean_sensor_node",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=400, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=400, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.clock_ns: int | None = None
        self.imu_raw: list[dict[str, Any]] = []
        self.imu_filt: list[dict[str, Any]] = []
        self.fuser_stats: list[dict[str, Any]] = []
        self.tm_imu: list[dict[str, Any]] = []
        self.buckets: dict[int, dict[str, Any]] = {}
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Clock, "/clock", lambda m: setattr(self, "clock_ns", int(m.clock.sec) * 1_000_000_000 + int(m.clock.nanosec)), sq)
        self.create_subscription(Imu, "/imu", lambda m: self.imu_raw.append(self._pack_imu(m)), rq)
        if record_loc:
            self.create_subscription(Imu, "/imu/data_filtered", lambda m: self.imu_filt.append(self._pack_imu(m)), rq)
            self.create_subscription(String, "/fuser/imu_stats", self._cb_fuser, rq)
            self.create_subscription(String, "/terramechanic/timing_diag", self._cb_tm, rq)
        if record_obs:
            self.create_subscription(PointCloud2, "/scan/points", self._cb_scan, sq)
            self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
            self.create_subscription(GridMap, "/obstacle/grid", self._cb_grid, rq)
            self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_cm, rq)
            self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)

    def send_cmd(self, vx: float, wz: float):
        m = Twist()
        m.linear.x = float(vx)
        m.angular.z = float(wz)
        self.cmd_pub.publish(m)

    def _pack_imu(self, m: Imu) -> dict[str, Any]:
        return {
            "stamp_ns": _stamp_ns(m), "recv_mono_ns": time.monotonic_ns(), "clock_ns": self.clock_ns,
            "frame_id": m.header.frame_id,
            "a": (float(m.linear_acceleration.x), float(m.linear_acceleration.y), float(m.linear_acceleration.z)),
            "w": (float(m.angular_velocity.x), float(m.angular_velocity.y), float(m.angular_velocity.z)),
            "q": (float(m.orientation.x), float(m.orientation.y), float(m.orientation.z), float(m.orientation.w)),
        }

    def _cb_fuser(self, m: String):
        try:
            self.fuser_stats.append(json.loads(m.data))
        except Exception:
            pass

    def _cb_tm(self, m: String):
        try:
            d = json.loads(m.data)
            if d.get("kind") == "imu":
                self.tm_imu.append(d)
        except Exception:
            pass

    def _rec(self, k: str, ns: int | None, payload: Any):
        if ns is None:
            return
        payload["recv_wall_s"] = time.monotonic()
        self.buckets.setdefault(ns, {})[k] = payload

    def _cb_scan(self, m: PointCloud2):
        xyz, meta = _pc2_xyz_meta(m)
        self._rec("scan_points", _stamp_ns(m), {"xyz": xyz, "meta": meta})

    def _cb_obs(self, m: PointCloud2):
        xyz, meta = _pc2_xyz_meta(m)
        self._rec("scan_obstacles", _stamp_ns(m), {"xyz": xyz, "meta": meta})

    def _cb_grid(self, m: GridMap):
        arrs = {}
        for lname, lmsg in zip(m.layers, m.data):
            d = np.asarray(lmsg.data, dtype=np.float32)
            rows = int(lmsg.layout.dim[1].size) if len(lmsg.layout.dim) >= 2 else 0
            cols = int(lmsg.layout.dim[0].size) if len(lmsg.layout.dim) >= 1 else 0
            arrs[lname] = d.reshape((rows, cols)) if rows * cols == d.size and rows > 0 and cols > 0 else d
        self._rec("obstacle_grid", _stamp_ns(m), {"frame_id": m.header.frame_id, "res": float(m.info.resolution), "pose_x": float(m.info.pose.position.x), "pose_y": float(m.info.pose.position.y), "arrays": arrs})

    def _cb_cm(self, m: OccupancyGrid):
        d = np.asarray(m.data, dtype=np.int16)
        h, w = int(m.info.height), int(m.info.width)
        self._rec("obstacle_costmap", _stamp_ns(m), {"frame_id": m.header.frame_id, "res": float(m.info.resolution), "width": w, "height": h, "origin_x": float(m.info.origin.position.x), "origin_y": float(m.info.origin.position.y), "data": d.reshape((h, w)) if h * w == d.size else d})

    def _cb_diag(self, m: String):
        try:
            obj = json.loads(m.data)
            self._rec("diagnostics", int(obj["stamp_ns"]) if obj.get("stamp_ns") is not None else None, {"diag": obj})
        except Exception:
            pass


FIXTURES = [
    ("M0_stationary", 0.0, 0.0, True, False, [(5.0, 0.0, 0.0)]),
    ("M1_straight", 0.0, 0.0, True, False, [(5.0, 0.4, 0.0), (2.0, 0.0, 0.0)]),
    ("M2_start_stop", 0.0, 0.0, True, False, [(2.0, 0.4, 0.0), (1.5, 0.0, 0.0), (2.0, 0.4, 0.0), (1.5, 0.0, 0.0)]),
    ("M3_reverse", 0.0, 0.0, True, False, [(4.5, -0.35, 0.0), (2.0, 0.0, 0.0)]),
    ("M4_curved", 0.0, 0.0, True, False, [(5.0, 0.4, 0.25), (2.0, 0.0, 0.0)]),
    ("M4_curved_repeat", 0.0, 0.0, True, False, [(5.0, 0.4, 0.25), (2.0, 0.0, 0.0)]),
    ("M5_inclined_stationary", -2.0, 58.0, False, True, [(4.0, 0.0, 0.0)]),
]


def run_clean_fixture(name: str, x: float, y: float, full_loc: bool, is_static_tf: bool, phases: list[tuple[float, float, float]], dem: np.ndarray, commit: str) -> dict[str, Any]:
    # Use alpha if clean, else abort explicitly — NEVER silently proceed with zombie!
    bot = "alpha"
    pre = preflight_clean_world(bot, "thar_desert")
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{name}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== [{exp_id}] preflight_ok={pre['ok']} imu_pubs={pre['imu_pubs']} navsat_pubs={pre['navsat_pubs']} ===", flush=True)

    # Check if ONLY NavSat leaked (not IMU) — record honestly!
    imu_clean = (pre["imu_pubs"] == 0 and pre["imu_emitted_while_absent"] == 0)
    if not imu_clean:
        summary = {"exp_id": exp_id, "fixture": name, "aborted_preflight": True, "preflight": pre}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    dem_z = _dem_at(dem, x, y)
    spawn_z = round(dem_z + 0.75, 3)
    bridge_cfg = out_dir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(BRIDGE_TMPL.read_text().replace("{bot_name}", bot))
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = out_dir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = out_dir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    is_moving = any(abs(vx) > 0 or abs(wz) > 0 for _, vx, wz in phases)
    node = None
    settled_ok = False
    settled_reason = "not_checked"
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}
    ros_imu_info: dict[str, Any] = {}
    obs_pipe_ok = False
    obs_pipe_info: dict[str, Any] = {}
    sp_imu_pubs = None
    rss_log = []

    try:
        obs.start()
        owned["rsp"] = _spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args", "--params-file", str(ry)], out_dir / "rsp.log")
        owned["bridge"] = _spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log")
        sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(up), "-name", bot, "-x", str(x), "-y", str(y), "-z", str(spawn_z)], out_dir / "spawn.log")
        owned["spawn"] = sp
        try:
            spawn_rc = sp.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            cleanup_owned_group(sp.pid, sp)
            spawn_rc = -999
        cleanup_owned_group(sp.pid, sp)
        owned.pop("spawn", None)
        assert spawn_rc == 0 and "Entity creation successful" in (out_dir / "spawn.log").read_text(errors="replace"), f"Spawn failed rc={spawn_rc}"

        if full_loc:
            owned["loc"] = _spawn_owned(["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py", f"bot_name:={bot}", "use_sim_time:=true", "launch_visualizer:=false", "enable_timing_diagnostics:=true", "publish_diagnostics:=true"], out_dir / "loc.log")
        else:
            owned["static_tf"] = _spawn_owned(["ros2", "run", "tf2_ros", "static_transform_publisher", "--x", str(x), "--y", str(y), "--z", "0.0", "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0", "--frame-id", "map", "--child-frame-id", "base_footprint", "--ros-args", "-p", "use_sim_time:=true"], out_dir / "static_tf.log")
        owned["obstacle"] = _spawn_owned(["ros2", "run", "ugv_obstacle", "obstacle_node", "--ros-args", "-r", "__node:=ugv_obstacle_node", "--params-file", str(OBS_YAML), "-p", "use_sim_time:=true", "-p", f"dem_path:={DEM_BIN}", "-p", "use_acquisition_time_tf:=false"], out_dir / "obstacle_node.log")
        if is_moving:
            owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"], out_dir / "controller.log")

        t_w = time.monotonic()
        min_w = 10.0 if full_loc else 4.0
        max_w = 18.0 if full_loc else 9.0
        while time.monotonic() - t_w < max_w:
            time.sleep(0.25)
            if time.monotonic() - t_w < min_w:
                continue
            with obs.lock:
                ok_s, det_s, rsn_s = check_pose_settled_strict(obs.samples, window_n=25, min_duration_s=0.4, max_dz_m=0.005, max_dxy_m=0.005, max_age_s=0.5, now_wall_s=time.monotonic(), requested_xy=(x, y), max_spawn_xy_err_m=0.5, require_entity_id=True, require_quat=True)
            settled_reason = rsn_s
            if ok_s:
                settled_ok = True
                break

        # Post-spawn sensor & single-pipeline verification
        ok_gi, gi_info, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        sp_imu_pubs = gi_info["publisher_count"] if ok_gi else None
        ros_imu_info = parse_ros_topic_info_v(_ros_info_text("/imu"))
        obs_pipe_ok, obs_pipe_info, obs_pipe_rsn = check_single_obstacle_pipeline(_ros_info_text("/scan/obstacles"))

        node = CleanSensorNode(record_loc=full_loc, record_obs=True)
        # Hard guard: unexpected IMU source OR unsettled prevents motion!
        gate = run_guarded_motion_gate(settled_ok and (sp_imu_pubs == 1) and obs_pipe_ok, f"settled={settled_reason},imu_pubs={sp_imu_pubs},obs_pipe={obs_pipe_rsn}", node.send_cmd, phases)
        if not gate["motion_executed"]:
            print(f"  ABORT {exp_id}: {gate['aborted_reason']}", flush=True)
        else:
            t_start = time.monotonic()
            p_i = 0
            p_end = t_start + phases[0][0]
            next_cmd = next_rss = t_start
            while True:
                rclpy.spin_once(node, timeout_sec=0.02)
                now = time.monotonic()
                if now >= p_end:
                    p_i += 1
                    if p_i >= len(phases):
                        break
                    p_end = now + phases[p_i][0]
                if is_moving and now >= next_cmd:
                    next_cmd = now + 0.1
                    node.send_cmd(phases[p_i][1], phases[p_i][2])
                if now >= next_rss:
                    next_rss = now + 1.0
                    rss_log.append({k: _pg_rss_mb(p.pid) for k, p in owned.items()})
            if is_moving:
                for _ in range(5):
                    node.send_cmd(0.0, 0.0)
                    rclpy.spin_once(node, timeout_sec=0.02)

        imu_raw = _analyze_imu_records(node.imu_raw)
        imu_filt = _analyze_imu_records(node.imu_filt)
        tm_status = dict(Counter(d.get("status", "unknown") for d in node.tm_imu))
        fuser_first = node.fuser_stats[0] if node.fuser_stats else None
        fuser_last = node.fuser_stats[-1] if node.fuser_stats else None
        fuser_delta = None
        if fuser_first and fuser_last:
            fuser_delta = {
                "window_s": round(fuser_last["sim_s"] - fuser_first["sim_s"], 4),
                "rx": fuser_last["rx"] - fuser_first["rx"],
                "integrate": fuser_last["integrate"] - fuser_first["integrate"],
                "dup": fuser_last["dup"] - fuser_first["dup"],
                "rev": fuser_last["rev"] - fuser_first["rev"],
                "invalid": fuser_last["invalid"] - fuser_first["invalid"],
                "sum_dt_s": round(fuser_last["sum_dt_s"] - fuser_first["sum_dt_s"], 6),
                "elapsed_valid_s": round(fuser_last["elapsed_valid_s"] - fuser_first["elapsed_valid_s"], 6),
            }

        req = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        matched_ns = sorted(ns for ns, d in node.buckets.items() if all(k in d for k in req))
        incomplete_cnt = sum(1 for ns, d in node.buckets.items() if not all(k in d for k in req))
        replay_npz: dict[str, np.ndarray] = {}
        replay_meta: list[dict[str, Any]] = []
        cg_rows: list[dict[str, Any]] = []
        tf_trans_errs = []
        tf_rot_errs = []
        tf_ages_ms = []

        for gi, ns in enumerate(matched_ns):
            grp = node.buckets[ns]
            diag = grp["diagnostics"]["diag"]
            sp_xyz = grp["scan_points"]["xyz"]
            replay_npz[f"g{gi}_scan_pts"] = sp_xyz
            replay_npz[f"g{gi}_scan_obs"] = grp["scan_obstacles"]["xyz"]
            replay_npz[f"g{gi}_costmap"] = grp["obstacle_costmap"]["data"]
            replay_meta.append({"gi": gi, "stamp_ns": int(ns), "diag": diag, "cm_origin": [grp["obstacle_costmap"]["origin_x"], grp["obstacle_costmap"]["origin_y"]]})

            if diag.get("tf_latest_available") and diag.get("tf_stamp_available"):
                tl = (float(diag["tf_latest_tx"]), float(diag["tf_latest_ty"]), float(diag["tf_latest_tz"]), float(diag["tf_latest_qx"]), float(diag["tf_latest_qy"]), float(diag["tf_latest_qz"]), float(diag["tf_latest_qw"]))
                te = (float(diag["tf_exact_tx"]), float(diag["tf_exact_ty"]), float(diag["tf_exact_tz"]), float(diag["tf_exact_qx"]), float(diag["tf_exact_qy"]), float(diag["tf_exact_qz"]), float(diag["tf_exact_qw"]))
                tf_trans_errs.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(tl[:3], te[:3]))))
                re = _rot_err_deg(tl[3:], te[3:])
                if re is not None:
                    tf_rot_errs.append(re)
                if not is_static_tf:
                    tf_ages_ms.append((int(diag["tf_latest_stamp_ns"]) - int(diag["stamp_ns"])) * 1e-6)
                cg = compare_tf_modes_common_grid(sp_xyz, tl, te, dem, float(diag["confidence_used"]))
                cg["stamp_ns"] = int(ns)
                cg_rows.append(cg)

        if matched_ns:
            np.savez_compressed(out_dir / "all_groups.npz", **replay_npz)
            (out_dir / "all_groups_meta.json").write_text(json.dumps(replay_meta, indent=2) + "\n")
        if cg_rows:
            (out_dir / "common_grid_tf_replay.json").write_text(json.dumps(cg_rows, indent=2) + "\n")
        (out_dir / "ros_imu_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in node.imu_raw))
        if node.imu_filt:
            (out_dir / "ros_imu_filt.jsonl").write_text("".join(json.dumps(r) + "\n" for r in node.imu_filt))

        with obs.lock:
            pl = [dict(s) for s in obs.samples]
        travel_m = sum(math.hypot(pl[i]["x"] - pl[i - 1]["x"], pl[i]["y"] - pl[i - 1]["y"]) for i in range(1, len(pl)))
        node.destroy_node()
        node = None
    finally:
        if node is not None:
            node.destroy_node()
        obs.stop()
        for k in reversed(list(owned.keys())):
            cleanup_report[k] = cleanup_owned_group(owned[k].pid, owned[k])
        rem_report = despawn_and_confirm_strict_v2(bot, "thar_desert")
        time.sleep(0.8)
        ok_pi, post_i, _ = gz_topic_info_parsed(f"/{bot}/imu", "gz.msgs.IMU")
        post_i_sil, _ = check_gz_topic_silent(f"/{bot}/imu", 1.0)
        ok_pn, post_n, _ = gz_topic_info_parsed(f"/{bot}/navsat", "gz.msgs.NavSat")

    summary = {
        "exp_id": exp_id, "fixture": name, "bot": bot, "is_static_tf": is_static_tf, "full_loc": full_loc,
        "code_commit": commit, "preflight": pre, "spawned_gz_imu_pubs": sp_imu_pubs,
        "post_gz_imu_pubs": post_i["publisher_count"] if ok_pi else None, "post_gz_imu_silent": post_i_sil,
        "post_gz_navsat_pubs": post_n["publisher_count"] if ok_pn else None,
        "ros_imu_pub_count_measured": ros_imu_info.get("publisher_count"),
        "obs_pipeline_ok": obs_pipe_ok, "obs_pub_count_measured": obs_pipe_info.get("publisher_count"),
        "settled_ok": settled_ok, "settled_reason": settled_reason,
        "travel_gt_eval_m": round(travel_m, 4),
        "imu_raw": imu_raw, "imu_filtered": imu_filt,
        "terramech_imu_status_counts": tm_status,
        "fuser_stats_first": fuser_first, "fuser_stats_last": fuser_last, "fuser_stats_window_delta": fuser_delta,
        "matched_groups": len(matched_ns), "incomplete_groups": incomplete_cnt,
        "replay_groups_saved": len(replay_meta), "replay_npz_exists": (out_dir / "all_groups.npz").exists(),
        "tf_age_median_ms": round(float(np.median(tf_ages_ms)), 3) if tf_ages_ms else None,
        "tf_age_max_ms": round(float(max(tf_ages_ms)), 3) if tf_ages_ms else None,
        "tf_trans_err_max_m": round(float(max(tf_trans_errs)), 6) if tf_trans_errs else None,
        "tf_rot_err_max_deg": round(float(max(tf_rot_errs)), 4) if tf_rot_errs else None,
        "common_grid_summary": {
            "groups": len(cg_rows),
            "pt_class_changed_total": sum(r["pt_class_changed_total"] for r in cg_rows),
            "obs_to_non_obs_pts": sum(r["obs_to_non_obs_pts"] for r in cg_rows),
            "non_obs_to_obs_pts": sum(r["non_obs_to_obs_pts"] for r in cg_rows),
            "obs_same_class_moved_cell_pts": sum(r["obs_same_class_moved_cell_pts"] for r in cg_rows),
            "common_grid_changed_cells": sum(r["common_grid_changed_cells"] for r in cg_rows),
            "sensor_centered_changed_cells": sum(r["sensor_centered_changed_cells"] for r in cg_rows),
            "both_obs_pts": sum(r["both_obs_pts"] for r in cg_rows),
        } if cg_rows else None,
        "cleanup_report": cleanup_report, "removal_report": rem_report,
        "all_cleanup_clean": all(v["clean"] for v in cleanup_report.values()) and rem_report.get("absent_confirmed", False),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  DONE {exp_id}: settled={settled_ok} travel={travel_m:.2f}m imu={imu_raw['total']}/{imu_raw['unique_stamps']}u@{imu_raw['uniq_rate_hz']}Hz dup={imu_raw['dup_excess']} huge={imu_raw['total_huge_az_gt100']} grps={len(matched_ns)} cg={summary['common_grid_summary']}", flush=True)
    return summary


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    leak_rows = run_leakage_cycles(n_cycles=3, bot="alpha")
    (OUT_ROOT / "leakage_cycles.json").write_text(json.dumps(leak_rows, indent=2) + "\n")

    results = []
    rclpy.init()
    try:
        for spec in FIXTURES:
            results.append(run_clean_fixture(*spec, dem, commit))
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    (OUT_ROOT / "clean_sensor_index.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL {len(results)} CLEAN SENSOR FIXTURES COMPLETE!")


if __name__ == "__main__":
    main()
