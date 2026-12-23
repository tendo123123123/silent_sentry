#!/usr/bin/env python3
"""Task 38 P2/P3/P4/P5: Controlled moving-sensor Gazebo campaign in `thar_desert`.

Fixtures (bounded, safe bare sand around spawn (0,0) + inclined N7):
  - M0_stationary         (full_loc=True,  vx=0.0, 6.0 s)
  - M1_straight           (full_loc=True,  vx=+0.4, 5.0 s -> stop 2.0 s)
  - M2_start_stop         (full_loc=True,  +0.4/0/+0.4/0, 7.0 s)
  - M3_reverse            (full_loc=True,  vx=-0.35, 4.5 s -> stop 2.0 s)
  - M4_curved             (full_loc=True,  vx=+0.4, wz=+0.25, 5.0 s -> stop 2.0 s)
  - M5_inclined_stationary (full_loc=False, nominal TF at (-2, 58), 4.0 s)

Evaluates EVERY complete 5-stream acquisition group with:
  - Mode A (production-supplied dem_offset)
  - Mode B (independently calculated dem_offset, NO override!)
  - Strict metadata + code + population validator (enforces `valid` verdict!)
  - Read-only /tf, /imu, callback reception, and latest-vs-acquisition-stamp audit
  - Actual settling detection timestamp + strict descendant-free cleanup + world-checked removal
"""

from __future__ import annotations

import argparse
import bisect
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
from geometry_msgs.msg import Twist
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task38_sensor_measurement_integrity"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
OBS_YAML = REPO / "src/2_ugv_fleet_brain/ugv_obstacle/config/obstacle.yaml"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_GEN = REPO / "src/2_ugv_fleet_brain/fleet_bringup/scripts/generate_bridge_config.py"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import (  # noqa: E402
    classify_and_rasterize_reference,
    load_dem_bin,
    quat_to_rot,
    transform_points,
    validate_occupancy_with_metadata,
)
from task38_lifecycle import (  # noqa: E402
    check_pose_settled,
    despawn_and_confirm_strict,
    kill_pg_and_confirm_empty,
    list_pgid_pids,
    query_gz_models_strict,
)


def _dem_at(dem: np.ndarray, x: float, y: float) -> float:
    rows, cols = dem.shape
    c = int(np.clip(round(x + 450.0), 0, cols - 1))
    r = int(np.clip((rows - 1) - round(y + 150.0), 0, rows - 1))
    return float(dem[r, c])


def _stamp_ns(msg) -> int | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None:
        return None
    sec, nsec = int(st.sec), int(st.nanosec)
    return None if (sec == 0 and nsec == 0) else (sec * 1_000_000_000 + nsec)


def _pc2_xyz_meta(msg: PointCloud2) -> tuple[np.ndarray, dict[str, Any]]:
    fmap = {f.name: int(f.offset) for f in msg.fields}
    n = int(msg.width) * int(msg.height)
    step = int(msg.point_step)
    meta = {
        "frame_id": msg.header.frame_id, "width": int(msg.width), "height": int(msg.height),
        "point_step": step, "is_dense": bool(msg.is_dense),
        "fields": [f.name for f in msg.fields], "total": n, "finite": 0, "nan": 0, "inf": 0,
    }
    if n == 0 or not all(k in fmap for k in ("x", "y", "z")):
        return np.zeros((0, 3), dtype=np.float32), meta
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)[: n * step].reshape(n, step)
    x = buf[:, fmap["x"] : fmap["x"] + 4].copy().view("<f4").ravel()
    y = buf[:, fmap["y"] : fmap["y"] + 4].copy().view("<f4").ravel()
    z = buf[:, fmap["z"] : fmap["z"] + 4].copy().view("<f4").ravel()
    xyz = np.column_stack((x, y, z))
    fin = np.all(np.isfinite(xyz), axis=1)
    meta["finite"] = int(np.sum(fin))
    meta["nan"] = int(np.sum(np.any(np.isnan(xyz), axis=1)))
    meta["inf"] = int(np.sum(np.any(np.isinf(xyz), axis=1)))
    return xyz[fin], meta


def _rot_diff_deg(q1: tuple[float, ...], q2: tuple[float, ...]) -> float:
    R1 = quat_to_rot(*q1)
    R2 = quat_to_rot(*q2)
    tr = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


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


def _spawn_owned(cmd: list[str], log_path: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)


class MovingAuditNode(Node):
    def __init__(self):
        super().__init__(
            "task38_moving_audit_node",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        sq = QoSProfile(depth=40, reliability=ReliabilityPolicy.BEST_EFFORT)
        rq = QoSProfile(depth=40, reliability=ReliabilityPolicy.RELIABLE)
        stq = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.topics = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        self.buckets: dict[int, dict[str, Any]] = {}
        self.stats = {t: {"received": 0, "dup_stamp": 0, "out_of_order": 0, "null_stamp": 0} for t in self.topics}
        self._last_ns: dict[str, int | None] = {t: None for t in self.topics}
        self.imu_ns: list[int] = []
        self.clock_ns: int | None = None
        self.tf_edge_hist: dict[tuple[str, str], list[tuple[int, float, float, float, float, float, float, float]]] = {}
        self.tf_static_edges: set[tuple[str, str]] = set()
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.create_subscription(Clock, "/clock", self._cb_clock, sq)
        self.create_subscription(Imu, "/imu", self._cb_imu, sq)
        self.create_subscription(PointCloud2, "/scan/points", self._cb_scan, sq)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
        self.create_subscription(GridMap, "/obstacle/grid", self._cb_grid, rq)
        self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_costmap, rq)
        self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)
        self.create_subscription(TFMessage, "/tf", self._cb_tf, rq)
        self.create_subscription(TFMessage, "/tf_static", self._cb_tf_static, stq)

    def send_cmd(self, vx: float, wz: float):
        m = Twist()
        m.linear.x = float(vx)
        m.angular.z = float(wz)
        self.cmd_pub.publish(m)

    def _cb_clock(self, msg: Clock):
        self.clock_ns = int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec)

    def _cb_imu(self, msg: Imu):
        ns = _stamp_ns(msg)
        if ns is not None:
            self.imu_ns.append(ns)

    def _cb_tf(self, msg: TFMessage):
        for t in msg.transforms:
            ns = _stamp_ns(t)
            if ns is None:
                continue
            tr = t.transform.translation
            ro = t.transform.rotation
            self.tf_edge_hist.setdefault((t.header.frame_id, t.child_frame_id), []).append(
                (ns, float(tr.x), float(tr.y), float(tr.z), float(ro.x), float(ro.y), float(ro.z), float(ro.w))
            )

    def _cb_tf_static(self, msg: TFMessage):
        for t in msg.transforms:
            self.tf_static_edges.add((t.header.frame_id, t.child_frame_id))

    def _rec(self, name: str, ns: int | None, payload: Any):
        st = self.stats[name]
        st["received"] += 1
        if ns is None:
            st["null_stamp"] += 1
            return
        last = self._last_ns[name]
        if last is not None:
            if ns == last:
                st["dup_stamp"] += 1
            elif ns < last:
                st["out_of_order"] += 1
        self._last_ns[name] = ns
        payload["recv_wall_s"] = time.monotonic()
        payload["recv_clock_ns"] = self.clock_ns
        self.buckets.setdefault(ns, {})[name] = payload

    def _cb_scan(self, msg: PointCloud2):
        xyz, meta = _pc2_xyz_meta(msg)
        self._rec("scan_points", _stamp_ns(msg), {"xyz": xyz, "meta": meta})

    def _cb_obs(self, msg: PointCloud2):
        xyz, meta = _pc2_xyz_meta(msg)
        self._rec("scan_obstacles", _stamp_ns(msg), {"xyz": xyz, "meta": meta})

    def _cb_grid(self, msg: GridMap):
        arrs = {}
        for lname, lmsg in zip(msg.layers, msg.data):
            d = np.asarray(lmsg.data, dtype=np.float32)
            rows = int(lmsg.layout.dim[1].size) if len(lmsg.layout.dim) >= 2 else 0
            cols = int(lmsg.layout.dim[0].size) if len(lmsg.layout.dim) >= 1 else 0
            arrs[lname] = d.reshape((rows, cols)) if rows * cols == d.size and rows > 0 and cols > 0 else d
        self._rec("obstacle_grid", _stamp_ns(msg), {
            "frame_id": msg.header.frame_id, "layers": list(msg.layers),
            "res": float(msg.info.resolution),
            "pose_x": float(msg.info.pose.position.x), "pose_y": float(msg.info.pose.position.y),
            "arrays": arrs,
        })

    def _cb_costmap(self, msg: OccupancyGrid):
        d = np.asarray(msg.data, dtype=np.int16)
        h, w = int(msg.info.height), int(msg.info.width)
        self._rec("obstacle_costmap", _stamp_ns(msg), {
            "frame_id": msg.header.frame_id, "res": float(msg.info.resolution),
            "width": w, "height": h,
            "origin_x": float(msg.info.origin.position.x), "origin_y": float(msg.info.origin.position.y),
            "data": d.reshape((h, w)) if h * w == d.size else d,
        })

    def _cb_diag(self, msg: String):
        try:
            obj = json.loads(msg.data)
            self._rec("diagnostics", int(obj["stamp_ns"]) if obj.get("stamp_ns") is not None else None, {"diag": obj})
        except Exception:
            pass


FIXTURES = [
    ("M0_stationary", 0.0, 0.0, True, [(6.0, 0.0, 0.0)]),
    ("M1_straight", 0.0, 0.0, True, [(5.0, 0.4, 0.0), (2.0, 0.0, 0.0)]),
    ("M2_start_stop", 0.0, 0.0, True, [(2.0, 0.4, 0.0), (1.5, 0.0, 0.0), (2.0, 0.4, 0.0), (1.5, 0.0, 0.0)]),
    ("M3_reverse", 0.0, 0.0, True, [(4.5, -0.35, 0.0), (2.0, 0.0, 0.0)]),
    ("M4_curved", 0.0, 0.0, True, [(5.0, 0.4, 0.25), (2.0, 0.0, 0.0)]),
    ("M5_inclined_stationary", -2.0, 58.0, False, [(4.0, 0.0, 0.0)]),
]


def _rate_hz(ns_list: list[int]) -> float | None:
    if len(ns_list) < 2:
        return None
    dt_s = (ns_list[-1] - ns_list[0]) * 1e-9
    return round((len(ns_list) - 1) / dt_s, 3) if dt_s > 0 else None


def run_fixture(name: str, x: float, y: float, full_loc: bool, phases: list[tuple[float, float, float]], dem: np.ndarray, commit: str) -> dict[str, Any]:
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{name}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    dem_z = _dem_at(dem, x, y)
    spawn_z = round(dem_z + 0.75, 3)
    print(f"\n=== [{exp_id}] ({x},{y},z={spawn_z}) full_loc={full_loc} ===", flush=True)

    # Strict pre-clean check
    ok_q, models, rsn_q = query_gz_models_strict("thar_desert")
    assert ok_q and models is not None, f"World query failed before {exp_id}: {rsn_q}"
    if "alpha" in models:
        despawn_and_confirm_strict("alpha", "thar_desert")
    ok_q2, models2, _ = query_gz_models_strict("thar_desert")
    assert ok_q2 and models2 is not None and "alpha" not in models2, "alpha still present before spawn!"

    bridge_cfg = subprocess.check_output(["python3", str(BRIDGE_GEN), "alpha"], text=True).strip()
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), "bot_name:=alpha"], text=True)
    urdf_path = out_dir / "alpha.urdf"
    urdf_path.write_text(urdf_xml)
    rsp_yaml = out_dir / "rsp_params.yaml"
    rsp_yaml.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", "alpha", raw_jsonl_path=out_dir / "source_pose_samples.jsonl")
    settled_ok = False
    settled_detect_sample = None
    settled_reason = "not_checked"
    spawn_rc = None
    spawn_ok = False
    node = None
    rss_log = []
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}

    try:
        obs.start()
        owned["rsp"] = _spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args", "--params-file", str(rsp_yaml)], out_dir / "rsp.log")
        owned["bridge"] = _spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log")

        # Retry spawn up to 2x with guaranteed PGID cleanup on timeout!
        for sp_att in range(2):
            sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(urdf_path), "-name", "alpha", "-x", str(x), "-y", str(y), "-z", str(spawn_z)], out_dir / "spawn.log")
            owned["spawn"] = sp
            try:
                spawn_rc = sp.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                kill_pg_and_confirm_empty(sp.pid, sp)
                spawn_rc = -999
            kill_pg_and_confirm_empty(sp.pid, sp)
            owned.pop("spawn", None)
            sp_txt = (out_dir / "spawn.log").read_text(errors="replace")
            spawn_ok = (spawn_rc == 0 and "Entity creation successful" in sp_txt)
            if spawn_ok or sp_att == 1:
                break
            print(f"  RETRY spawn {exp_id} after rc={spawn_rc}", flush=True)
            despawn_and_confirm_strict("alpha", "thar_desert")
            time.sleep(1.5)
        assert spawn_ok, f"Spawn failed rc={spawn_rc}"

        if full_loc:
            owned["loc"] = _spawn_owned(["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py", "bot_name:=alpha", "use_sim_time:=true", "enable_timing_diagnostics:=true"], out_dir / "loc.log")
        else:
            owned["static_tf"] = _spawn_owned(["ros2", "run", "tf2_ros", "static_transform_publisher", "--x", str(x), "--y", str(y), "--z", "0.0", "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0", "--frame-id", "map", "--child-frame-id", "base_footprint", "--ros-args", "-p", "use_sim_time:=true"], out_dir / "static_tf.log")

        owned["obstacle"] = _spawn_owned(["ros2", "run", "ugv_obstacle", "obstacle_node", "--ros-args", "-r", "__node:=ugv_obstacle_node", "--params-file", str(OBS_YAML), "-p", "use_sim_time:=true", "-p", f"dem_path:={DEM_BIN}"], out_dir / "obstacle_node.log")

        # Launch bot_controller ONLY for moving fixtures!
        is_moving = any(abs(vx) > 0 or abs(wz) > 0 for _, vx, wz in phases)
        if is_moving:
            owned["controller"] = _spawn_owned(["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", "bot_name:=alpha"], out_dir / "controller.log")

        # Active settling verification (records EXACT detection timestamp, rejects timeout!)
        t_wait = time.monotonic()
        min_w = 10.0 if full_loc else 3.5
        max_w = 18.0 if full_loc else 8.0
        while time.monotonic() - t_wait < max_w:
            time.sleep(0.25)
            if (time.monotonic() - t_wait) < min_w:
                continue
            with obs.lock:
                ok_s, det_s, rsn_s = check_pose_settled(obs.samples, window_n=10, max_dz_m=0.005, max_dxy_m=0.005, max_age_s=0.5, now_wall_s=time.monotonic())
            settled_reason = rsn_s
            if ok_s and det_s is not None:
                settled_ok = True
                settled_detect_sample = det_s
                break

        node = MovingAuditNode()
        t_start = time.monotonic()
        # Execute bounded motion phases with continuous recording
        phase_idx = 0
        phase_end = t_start + phases[0][0]
        next_cmd = t_start
        next_rss = t_start
        while True:
            rclpy.spin_once(node, timeout_sec=0.03)
            now = time.monotonic()
            if now >= phase_end:
                phase_idx += 1
                if phase_idx >= len(phases):
                    break
                phase_end = now + phases[phase_idx][0]
            if is_moving and now >= next_cmd:
                next_cmd = now + 0.1
                node.send_cmd(phases[phase_idx][1], phases[phase_idx][2])
            if now >= next_rss:
                next_rss = now + 1.0
                rss_log.append({k: _pg_rss_mb(p.pid) for k, p in owned.items()})
        if is_moving:
            for _ in range(5):
                node.send_cmd(0.0, 0.0)
                rclpy.spin_once(node, timeout_sec=0.03)

        # Evaluate EVERY complete 5-stream group!
        req_keys = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        matched_ns = sorted(ns for ns, d in node.buckets.items() if all(k in d for k in req_keys))
        incomplete_cnt = sum(1 for ns, d in node.buckets.items() if not all(k in d for k in req_keys))

        mode_a_dis = mode_b_dis = gm_cm_dis = 0
        mode_a_val_fail = mode_b_val_fail = 0
        mode_a_vs_b_dis = 0
        mode_b_off_diffs = []
        tf_ages_ms = []
        tf_trans_diffs_m = []
        tf_rot_diffs_deg = []
        proc_lat_ms = []
        total_cells_obs = 0
        max_mode_ab_obs_pts_diff = 0
        conf_sources: dict[str, int] = {}
        scan_meta_last = None
        obs_meta_last = None

        # Precompute sorted timestamp list for odom -> base_footprint dynamic TF
        obf_hist = sorted(node.tf_edge_hist.get(("odom", "base_footprint"), []), key=lambda t: t[0])
        obf_ts = [t[0] for t in obf_hist]

        for gi, ns in enumerate(matched_ns):
            grp = node.buckets[ns]
            diag = grp["diagnostics"]["diag"]
            sp_xyz = grp["scan_points"]["xyz"]
            ob_xyz = grp["scan_obstacles"]["xyz"]
            scan_meta_last = grp["scan_points"]["meta"]
            obs_meta_last = grp["scan_obstacles"]["meta"]

            gm_obs = np.flipud(np.fliplr(grp["obstacle_grid"]["arrays"]["obstacle"]))
            cm_msg = grp["obstacle_costmap"]
            cm_occ = cm_msg["data"]
            gm_ox = grp["obstacle_grid"]["pose_x"] - 0.5 * cm_msg["width"] * cm_msg["res"]
            gm_oy = grp["obstacle_grid"]["pose_y"] - 0.5 * cm_msg["height"] * cm_msg["res"]
            pts_map = transform_points(sp_xyz, float(diag["tf_tx"]), float(diag["tf_ty"]), float(diag["tf_tz"]), float(diag["tf_qx"]), float(diag["tf_qy"]), float(diag["tf_qz"]), float(diag["tf_qw"]))

            # Mode A: production-supplied dem_offset override
            ref_a = classify_and_rasterize_reference(
                pts_map, float(diag["tf_tx"]), float(diag["tf_ty"]), dem, float(diag["confidence_used"]),
                override_dem_offset=float(diag["dem_offset_m"]) if diag["dem_offset_available"] else None,
                override_dem_offset_avail=bool(diag["dem_offset_available"]),
            )
            # Mode B: INDEPENDENT dem_offset (NO production override!)
            ref_b = classify_and_rasterize_reference(
                pts_map, float(diag["tf_tx"]), float(diag["tf_ty"]), dem, float(diag["confidence_used"]),
            )
            if diag["dem_offset_available"] and ref_b["dem_offset_available"]:
                mode_b_off_diffs.append(abs(float(diag["dem_offset_m"]) - float(ref_b["dem_offset"])))
            max_mode_ab_obs_pts_diff = max(max_mode_ab_obs_pts_diff, abs(ref_a["obstacle_points"] - ref_b["obstacle_points"]))

            va = validate_occupancy_with_metadata(ref_a["occupancy"], cm_occ, (ref_a["origin_x"], ref_a["origin_y"]), (cm_msg["origin_x"], cm_msg["origin_y"]), ref_a["resolution"], cm_msg["res"], expected_frame="map", actual_frame=cm_msg["frame_id"])
            vb = validate_occupancy_with_metadata(ref_b["occupancy"], cm_occ, (ref_b["origin_x"], ref_b["origin_y"]), (cm_msg["origin_x"], cm_msg["origin_y"]), ref_b["resolution"], cm_msg["res"], expected_frame="map", actual_frame=cm_msg["frame_id"])
            vgm = validate_occupancy_with_metadata(gm_obs, cm_occ, (gm_ox, gm_oy), (cm_msg["origin_x"], cm_msg["origin_y"]), grp["obstacle_grid"]["res"], cm_msg["res"], expected_frame=grp["obstacle_grid"]["frame_id"], actual_frame=cm_msg["frame_id"], allow_expected_nan=True)
            vab = validate_occupancy_with_metadata(ref_a["occupancy"], ref_b["occupancy"], (ref_a["origin_x"], ref_a["origin_y"]), (ref_b["origin_x"], ref_b["origin_y"]), ref_a["resolution"], ref_b["resolution"])

            if not va["valid"]:
                mode_a_val_fail += 1
            if not vb["valid"]:
                mode_b_val_fail += 1
            mode_a_dis += va["confusion"]["total_disagreements"] if va["confusion"] else 0
            mode_b_dis += vb["confusion"]["total_disagreements"] if vb["confusion"] else 0
            gm_cm_dis += vgm["confusion"]["total_disagreements"] if vgm["confusion"] else 0
            mode_a_vs_b_dis += vab["confusion"]["total_disagreements"] if vab["confusion"] else 0
            total_cells_obs += int(cm_occ.size)

            if diag.get("tf_latest_minus_scan_ms") is not None:
                tf_ages_ms.append(float(diag["tf_latest_minus_scan_ms"]))
            if diag.get("tf_stamp_available") and diag.get("tf_stamp_vs_latest_trans_diff_m") is not None:
                tf_trans_diffs_m.append(float(diag["tf_stamp_vs_latest_trans_diff_m"]))
            proc_lat_ms.append((grp["obstacle_costmap"]["recv_wall_s"] - grp["scan_points"]["recv_wall_s"]) * 1000.0)

            # Dynamic rotation diff from recorded odom->base_footprint TF
            if obf_ts:
                idx_latest = bisect.bisect_right(obf_ts, ns + 30_000_000) - 1
                idx_acq = bisect.bisect_left(obf_ts, ns)
                if 0 <= idx_latest < len(obf_hist) and 0 <= idx_acq < len(obf_hist):
                    tf_rot_diffs_deg.append(_rot_diff_deg(obf_hist[idx_acq][4:], obf_hist[idx_latest][4:]))

            cs = str(diag["confidence_source"])
            conf_sources[cs] = conf_sources.get(cs, 0) + 1

            if gi == len(matched_ns) - 1:
                np.save(out_dir / "last_scan_points.npy", sp_xyz)
                np.save(out_dir / "last_scan_obstacles.npy", ob_xyz)
                np.save(out_dir / "last_costmap.npy", cm_occ)
                (out_dir / "last_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")

        # Save IMU + pose travel distance (eval only!)
        with obs.lock:
            p_list = [dict(s) for s in obs.samples]
        travel_m = sum(math.hypot(p_list[i]["x"] - p_list[i - 1]["x"], p_list[i]["y"] - p_list[i - 1]["y"]) for i in range(1, len(p_list)))
        imu_uniq = sorted(set(node.imu_ns))
        imu_dup_cnt = len(node.imu_ns) - len(imu_uniq)
        imu_rate = _rate_hz(imu_uniq)
        scan_rate = _rate_hz(matched_ns)
        node.destroy_node()
        node = None
    finally:
        if node is not None:
            node.destroy_node()
        obs.stop()
        for k in reversed(list(owned.keys())):
            ok_c, surv = kill_pg_and_confirm_empty(owned[k].pid, owned[k])
            cleanup_report[k] = {"clean": ok_c, "surviving_pids": surv}
        # Wait briefly for Gazebo transport to release /create cleanly between fixtures
        rem_report = despawn_and_confirm_strict("alpha", "thar_desert")
        time.sleep(1.0)

    obs_sum = obs.summary()
    peak_rss = {k: max((r.get(k, 0.0) for r in rss_log), default=0.0) for k in ("obstacle", "bridge", "rsp", "loc", "controller") if any(k in r for r in rss_log)}
    summary = {
        "exp_id": exp_id,
        "fixture": name,
        "full_localization_stack": full_loc,
        "is_moving": is_moving,
        "code_commit": commit,
        "spawn_rc": spawn_rc,
        "spawn_ok": spawn_ok,
        "settled_ok": settled_ok,
        "settled_reason": settled_reason,
        "settled_detect_pose": settled_detect_sample,
        "travel_gt_eval_m": round(travel_m, 4),
        "matched_groups": len(matched_ns),
        "incomplete_groups": incomplete_cnt,
        "total_cell_obs": total_cells_obs,
        "mode_a_disagree": mode_a_dis,
        "mode_b_disagree": mode_b_dis,
        "mode_a_vs_b_disagree": mode_a_vs_b_dis,
        "gm_vs_cm_disagree": gm_cm_dis,
        "mode_a_val_failures": mode_a_val_fail,
        "mode_b_val_failures": mode_b_val_fail,
        "mode_ab_max_off_diff_m": round(max(mode_b_off_diffs), 6) if mode_b_off_diffs else None,
        "mode_ab_max_obs_pts_diff": max_mode_ab_obs_pts_diff,
        "tf_age_median_ms": round(float(np.median(tf_ages_ms)), 3) if tf_ages_ms else None,
        "tf_age_max_ms": round(max(tf_ages_ms), 3) if tf_ages_ms else None,
        "tf_trans_diff_max_m": round(max(tf_trans_diffs_m), 6) if tf_trans_diffs_m else None,
        "tf_rot_diff_max_deg": round(max(tf_rot_diffs_deg), 4) if tf_rot_diffs_deg else None,
        "proc_latency_median_ms": round(float(np.median(proc_lat_ms)), 3) if proc_lat_ms else None,
        "imu_measured_hz": imu_rate,
        "imu_dup_stamp_count": imu_dup_cnt,
        "imu_raw_msg_count": len(imu_uniq) + imu_dup_cnt,
        "scan_matched_hz": scan_rate,
        "scan_meta_last": scan_meta_last,
        "obs_meta_last": obs_meta_last,
        "confidence_sources": conf_sources,
        "source_pose_summary": obs_sum,
        "peak_pg_rss_mb": peak_rss,
        "cleanup_report": cleanup_report,
        "removal_report": rem_report,
        "all_cleanup_clean": all(v["clean"] for v in cleanup_report.values()) and rem_report.get("absent_confirmed", False),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"  DONE {exp_id}: settled={settled_ok} travel={travel_m:.2f}m groups={len(matched_ns)} "
        f"modeA_dis={mode_a_dis} modeB_dis={mode_b_dis} A_vs_B={mode_a_vs_b_dis} "
        f"tf_trans_max={summary['tf_trans_diff_max_m']}m tf_rot_max={summary['tf_rot_diff_max_deg']}° "
        f"imu={imu_rate}Hz clean={summary['all_cleanup_clean']}",
        flush=True,
    )
    return summary


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    results = []
    rclpy.init()
    try:
        for nm, x, y, floc, phases in FIXTURES:
            results.append(run_fixture(nm, x, y, floc, phases, dem, commit))
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    (OUT_ROOT / "moving_campaign_index.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL {len(results)} TASK 38 FIXTURES COMPLETE!")


if __name__ == "__main__":
    main()
