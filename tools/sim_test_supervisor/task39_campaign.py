#!/usr/bin/env python3
"""Task 39 P2/P3/P4/P5/P6/P7: Hardened live Gazebo IMU, exact-TF & replayable campaign.

Key guarantees:
  - Strict physical settling (check_pose_settled_strict) BEFORE any nonzero command.
  - Independent 4-pair occupancy validation (evaluate_four_pairs_strict) enforcing
    `valid` on every pair and never converting confusion=None into zero disagreements.
  - Descendant-aware cleanup (kill_pg_and_confirm_empty) + malformed-list-rejecting
    removal confirmation (despawn_and_confirm_strict_v2).
  - Pre-flight & post-flight Gazebo transport zombie-publisher inspection on IMU & NavSat.
  - Full-payload ROS /imu, /imu/data_filtered, /fuser/imu_stats, /terramechanic/timing_diag.
  - Exact full-transform (map -> laser_link) comparison & offline identical-cloud replay
    through BOTH latest TF (tf2::TimePointZero) and acquisition-time TF.
  - COMPLETE replayable local recording of EVERY evaluated acquisition group (no last-only drop!).
  - Clean single-publisher `beta` control fixtures alongside zombie-affected `alpha` fixtures
    (without restarting the persistent headless `thar_desert` world).
  - Ground truth remains strictly evaluation-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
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
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import String

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task39_imu_and_transform_integrity"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
OBS_YAML = REPO / "src/2_ugv_fleet_brain/ugv_obstacle/config/obstacle.yaml"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import (  # noqa: E402
    classify_and_rasterize_reference,
    load_dem_bin,
    transform_points,
)
from task39_runner_utils import (  # noqa: E402
    check_pose_settled_strict,
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
    evaluate_four_pairs_strict,
    evaluate_occupancy_pair_strict,
    list_pgid_pids,
    query_gz_models_strict_v2,
    run_guarded_motion_gate,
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


def _rot_err_deg(q1: tuple[float, ...], q2: tuple[float, ...]) -> float | None:
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if not (math.isfinite(na) and math.isfinite(nb) and na > 1e-9 and nb > 1e-9):
        return None
    dot = float(np.clip(abs(np.dot(a / na, b / nb)), 0.0, 1.0))
    return math.degrees(2.0 * math.acos(dot))


def _rate_hz(ns_list: list[int]) -> float | None:
    if len(ns_list) < 2:
        return None
    dt_s = (ns_list[-1] - ns_list[0]) * 1e-9
    return round((len(ns_list) - 1) / dt_s, 3) if dt_s > 0 else None


def _gz_topic_pub_count(topic: str, msg_type: str) -> tuple[int | None, str]:
    try:
        r = subprocess.run(["gz", "topic", "-i", "-t", topic], capture_output=True, text=True, timeout=6)
        txt = r.stdout + r.stderr
        if r.returncode != 0:
            return None, txt.strip()
        return txt.count(msg_type), txt.strip()
    except Exception as exc:
        return None, str(exc)


def _ros_topic_info_v(topic: str) -> str:
    try:
        r = subprocess.run(["ros2", "topic", "info", "-v", topic], capture_output=True, text=True, timeout=8)
        return (r.stdout + r.stderr).strip()
    except Exception as exc:
        return str(exc)


def _parse_gz_imu_blocks(txt: str) -> list[dict[str, Any]]:
    blocks = re.split(r"(?=^header\s*\{)", txt, flags=re.M)
    out = []
    for b in blocks:
        ms = re.search(r"stamp\s*\{([^}]*)\}", b)
        if not ms:
            continue
        sm = re.search(r"sec:\s*(\d+)", ms.group(1))
        nm = re.search(r"nsec:\s*(\d+)", ms.group(1))
        ns = (int(sm.group(1)) if sm else 0) * 1_000_000_000 + (int(nm.group(1)) if nm else 0)
        seq_m = re.search(r'key:\s*"seq"\s*value:\s*"(\d+)"', b)
        ent_m = re.search(r'entity_name:\s*"([^"]+)"', b)

        def vec(tag: str, comps: tuple[str, ...]):
            mm = re.search(rf"{tag}\s*\{{([^}}]*)\}}", b)
            if not mm:
                return None
            s = mm.group(1)
            vals = []
            for c in comps:
                cm = re.search(rf"\b{c}:\s*([-+eE0-9.]+)", s)
                vals.append(float(cm.group(1)) if cm else 0.0)
            return tuple(vals)

        out.append({
            "stamp_ns": ns,
            "seq": int(seq_m.group(1)) if seq_m else None,
            "entity_name": ent_m.group(1) if ent_m else "",
            "a": vec("linear_acceleration", ("x", "y", "z")),
            "w": vec("angular_velocity", ("x", "y", "z")),
            "q": vec("orientation", ("x", "y", "z", "w")),
        })
    return out


def _analyze_imu_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {
            "total": 0, "null_stamps": 0, "unique_stamps": 0, "dup_excess": 0,
            "reversals": 0, "mult_hist": {}, "same_payload_stamps": 0, "diff_payload_stamps": 0,
            "total_huge_az_gt100": 0, "dup_first_huge": 0, "dup_second_huge": 0,
            "missing_intervals_gt15ms": 0, "src_dt_median_ms": None, "src_dt_max_ms": None,
            "src_dt_top5_ms": [], "recv_dt_median_ms": None, "recv_dt_p95_ms": None,
            "uniq_rate_hz": None, "raw_rate_hz": None, "t_start_ns": None, "t_end_ns": None,
        }
    by_ns: dict[int, list[dict[str, Any]]] = defaultdict(list)
    reversals = 0
    prev_ns = None
    null_stamps = 0
    for r in recs:
        ns = r.get("stamp_ns")
        if ns is None or ns <= 0:
            null_stamps += 1
            continue
        if prev_ns is not None and ns < prev_ns:
            reversals += 1
        prev_ns = ns
        by_ns[ns].append(r)

    mult = Counter(len(v) for v in by_ns.values())
    same = 0
    diff = 0
    first_huge = 0
    second_huge = 0
    total_huge = sum(1 for r in recs if r.get("a") is not None and abs(r["a"][2]) > 100.0)
    for ns, v in by_ns.items():
        if len(v) > 1:
            keys = {
                (
                    tuple(round(x, 6) for x in r["a"]) if r.get("a") else None,
                    tuple(round(x, 6) for x in r["w"]) if r.get("w") else None,
                    tuple(round(x, 6) for x in r["q"]) if r.get("q") else None,
                )
                for r in v
            }
            if len(keys) == 1:
                same += 1
            else:
                diff += 1
            if v[0].get("a") and abs(v[0]["a"][2]) > 100.0:
                first_huge += 1
            if v[1].get("a") and abs(v[1]["a"][2]) > 100.0:
                second_huge += 1

    uniq = sorted(by_ns.keys())
    dts_ms = [(uniq[i + 1] - uniq[i]) * 1e-6 for i in range(len(uniq) - 1)]
    dt_hist = Counter(round(d, 3) for d in dts_ms)
    missing_10ms = sum(1 for d in dts_ms if d > 15.0)
    recv_dts_ms = [
        (recs[i + 1]["recv_mono_ns"] - recs[i]["recv_mono_ns"]) * 1e-6
        for i in range(len(recs) - 1)
        if recs[i].get("recv_mono_ns") is not None and recs[i + 1].get("recv_mono_ns") is not None
    ]
    return {
        "total": len(recs),
        "null_stamps": null_stamps,
        "unique_stamps": len(uniq),
        "dup_excess": len(recs) - null_stamps - len(uniq),
        "reversals": reversals,
        "mult_hist": {str(k): int(v) for k, v in sorted(mult.items())},
        "same_payload_stamps": same,
        "diff_payload_stamps": diff,
        "total_huge_az_gt100": total_huge,
        "dup_first_huge": first_huge,
        "dup_second_huge": second_huge,
        "missing_intervals_gt15ms": missing_10ms,
        "src_dt_median_ms": round(float(np.median(dts_ms)), 3) if dts_ms else None,
        "src_dt_max_ms": round(float(max(dts_ms)), 3) if dts_ms else None,
        "src_dt_top5_ms": dt_hist.most_common(5),
        "recv_dt_median_ms": round(float(np.median(recv_dts_ms)), 3) if recv_dts_ms else None,
        "recv_dt_p95_ms": round(float(np.percentile(recv_dts_ms, 95)), 3) if recv_dts_ms else None,
        "uniq_rate_hz": _rate_hz(uniq),
        "raw_rate_hz": round((len(recs) - 1) / ((uniq[-1] - uniq[0]) * 1e-9), 3) if len(uniq) >= 2 and uniq[-1] > uniq[0] else None,
        "t_start_ns": uniq[0] if uniq else None,
        "t_end_ns": uniq[-1] if uniq else None,
    }


def _spawn_owned(cmd: list[str], log_path: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)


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


class Task39AuditNode(Node):
    def __init__(self, *, record_perception: bool = True, record_filtered_imu: bool = True, reduced_load: bool = False):
        super().__init__(
            "task39_audit_node",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        depth = 400
        sq = QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT)
        rq = QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE)

        self.clock_ns: int | None = None
        self.imu_raw: list[dict[str, Any]] = []
        self.imu_filt: list[dict[str, Any]] = []
        self.fuser_imu_stats: list[dict[str, Any]] = []
        self.terramech_imu_diag: list[dict[str, Any]] = []
        self.buckets: dict[int, dict[str, Any]] = {}
        self.topics = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        self.stats = {t: {"received": 0, "dup_stamp": 0, "out_of_order": 0, "null_stamp": 0} for t in self.topics}
        self._last_ns: dict[str, int | None] = {t: None for t in self.topics}
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.create_subscription(Clock, "/clock", self._cb_clock, sq)
        # RELIABLE depth=400 matches ros_gz_bridge RELIABLE publisher and eliminates BEST_EFFORT drop bias
        self.create_subscription(Imu, "/imu", self._cb_imu_raw, rq)
        if record_filtered_imu and not reduced_load:
            self.create_subscription(Imu, "/imu/data_filtered", self._cb_imu_filt, rq)
            self.create_subscription(String, "/fuser/imu_stats", self._cb_fuser_stats, rq)
            self.create_subscription(String, "/terramechanic/timing_diag", self._cb_tm_diag, rq)
        if record_perception and not reduced_load:
            self.create_subscription(PointCloud2, "/scan/points", self._cb_scan, sq)
            self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
            self.create_subscription(GridMap, "/obstacle/grid", self._cb_grid, rq)
            self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_costmap, rq)
            self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)

    def send_cmd(self, vx: float, wz: float):
        m = Twist()
        m.linear.x = float(vx)
        m.angular.z = float(wz)
        self.cmd_pub.publish(m)

    def _cb_clock(self, msg: Clock):
        self.clock_ns = int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec)

    def _pack_imu(self, msg: Imu) -> dict[str, Any]:
        return {
            "stamp_ns": _stamp_ns(msg),
            "recv_mono_ns": time.monotonic_ns(),
            "clock_ns": self.clock_ns,
            "frame_id": msg.header.frame_id,
            "a": (float(msg.linear_acceleration.x), float(msg.linear_acceleration.y), float(msg.linear_acceleration.z)),
            "w": (float(msg.angular_velocity.x), float(msg.angular_velocity.y), float(msg.angular_velocity.z)),
            "q": (float(msg.orientation.x), float(msg.orientation.y), float(msg.orientation.z), float(msg.orientation.w)),
            "a_cov0": float(msg.linear_acceleration_covariance[0]),
            "w_cov0": float(msg.angular_velocity_covariance[0]),
            "q_cov0": float(msg.orientation_covariance[0]),
        }

    def _cb_imu_raw(self, msg: Imu):
        self.imu_raw.append(self._pack_imu(msg))

    def _cb_imu_filt(self, msg: Imu):
        self.imu_filt.append(self._pack_imu(msg))

    def _cb_fuser_stats(self, msg: String):
        try:
            self.fuser_imu_stats.append(json.loads(msg.data))
        except Exception:
            pass

    def _cb_tm_diag(self, msg: String):
        try:
            d = json.loads(msg.data)
            if d.get("kind") == "imu":
                self.terramech_imu_diag.append(d)
        except Exception:
            pass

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


FIXTURES: list[dict[str, Any]] = [
    {"name": "S0_raw_bridge_alpha", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "raw_only", "acq_tf": False, "phases": [(5.0, 0.0, 0.0)], "reduced": False, "gz_echo": True},
    {"name": "S0_raw_bridge_beta", "bot": "beta", "x": 0.0, "y": 0.0, "mode": "raw_only", "acq_tf": False, "phases": [(5.0, 0.0, 0.0)], "reduced": False, "gz_echo": True},
    {"name": "S1_loc_alpha", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(5.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "S1_loc_beta", "bot": "beta", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(5.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "S2_nav_idle_alpha", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "nav_idle", "acq_tf": False, "phases": [(4.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "S3_reduced_load_alpha", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "raw_only", "acq_tf": False, "phases": [(5.0, 0.0, 0.0)], "reduced": True, "gz_echo": False},
    {"name": "M1_straight_baseline", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(5.0, 0.4, 0.0), (2.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "M2_start_stop_baseline", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(2.0, 0.4, 0.0), (1.5, 0.0, 0.0), (2.0, 0.4, 0.0), (1.5, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "M3_reverse_baseline", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(4.5, -0.35, 0.0), (2.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "M4_curved_baseline", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(5.0, 0.4, 0.25), (2.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "M4_curved_acq_tf", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": True, "phases": [(5.0, 0.4, 0.25), (2.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "M4_curved_repeat_baseline", "bot": "alpha", "x": 0.0, "y": 0.0, "mode": "loc_obs", "acq_tf": False, "phases": [(5.0, 0.4, 0.25), (2.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
    {"name": "M5_inclined_stationary", "bot": "alpha", "x": -2.0, "y": 58.0, "mode": "static_obs", "acq_tf": False, "phases": [(4.0, 0.0, 0.0)], "reduced": False, "gz_echo": False},
]


def _replay_tf_ab_for_group(sp_xyz: np.ndarray, diag: dict[str, Any], dem: np.ndarray) -> dict[str, Any] | None:
    if not (diag.get("tf_latest_available") and diag.get("tf_stamp_available")):
        return None
    lt = (float(diag["tf_latest_tx"]), float(diag["tf_latest_ty"]), float(diag["tf_latest_tz"]))
    lq = (float(diag["tf_latest_qx"]), float(diag["tf_latest_qy"]), float(diag["tf_latest_qz"]), float(diag["tf_latest_qw"]))
    et = (float(diag["tf_exact_tx"]), float(diag["tf_exact_ty"]), float(diag["tf_exact_tz"]))
    eq = (float(diag["tf_exact_qx"]), float(diag["tf_exact_qy"]), float(diag["tf_exact_qz"]), float(diag["tf_exact_qw"]))

    trans_err_m = math.sqrt(sum((a - b) ** 2 for a, b in zip(lt, et)))
    rot_err_deg = _rot_err_deg(lq, eq)

    pts_l = transform_points(sp_xyz, *lt, *lq)
    pts_e = transform_points(sp_xyz, *et, *eq)
    if pts_l.shape[0] > 0:
        disp = np.linalg.norm((pts_l - pts_e).astype(np.float64), axis=1)
        p_med = float(np.median(disp))
        p_p95 = float(np.percentile(disp, 95))
        p_max = float(np.max(disp))
    else:
        p_med = p_p95 = p_max = 0.0

    conf = float(diag["confidence_used"])
    ref_l = classify_and_rasterize_reference(pts_l, lt[0], lt[1], dem, conf)
    ref_e = classify_and_rasterize_reference(pts_e, et[0], et[1], dem, conf)
    occ_l = ref_l["occupancy"]
    occ_e = ref_e["occupancy"]
    changed_cells = int(np.sum(occ_l != occ_e))
    total_cells = int(occ_l.size)
    off_diff = (
        abs(float(ref_l["dem_offset"]) - float(ref_e["dem_offset"]))
        if ref_l["dem_offset_available"] and ref_e["dem_offset_available"]
        else None
    )
    return {
        "stamp_ns": int(diag["stamp_ns"]),
        "tf_latest_stamp_ns": int(diag["tf_latest_stamp_ns"]),
        "tf_exact_stamp_ns": int(diag["tf_exact_stamp_ns"]),
        "tf_age_ms": (int(diag["tf_latest_stamp_ns"]) - int(diag["stamp_ns"])) * 1e-6,
        "trans_err_m": trans_err_m,
        "rot_err_deg": rot_err_deg,
        "pt_disp_median_m": p_med,
        "pt_disp_p95_m": p_p95,
        "pt_disp_max_m": p_max,
        "dem_offset_latest": ref_l["dem_offset"] if ref_l["dem_offset_available"] else None,
        "dem_offset_exact": ref_e["dem_offset"] if ref_e["dem_offset_available"] else None,
        "dem_offset_diff_m": off_diff,
        "obs_pts_latest": int(ref_l["obstacle_points"]),
        "obs_pts_exact": int(ref_e["obstacle_points"]),
        "obs_pts_delta": int(ref_l["obstacle_points"]) - int(ref_e["obstacle_points"]),
        "occ_cells_latest": int(np.sum(occ_l == 100)),
        "occ_cells_exact": int(np.sum(occ_e == 100)),
        "free_cells_latest": int(np.sum(occ_l == 0)),
        "free_cells_exact": int(np.sum(occ_e == 0)),
        "unk_cells_latest": int(np.sum(occ_l == -1)),
        "unk_cells_exact": int(np.sum(occ_e == -1)),
        "changed_cells": changed_cells,
        "total_cells": total_cells,
        "change_rate_pct": round(100.0 * changed_cells / total_cells, 5) if total_cells > 0 else 0.0,
    }


def _enrich_obs_samples_with_entity(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # StrictGzPoseObserver already stores entity_id, x, y, z, qx..qw, source_stamp_ns, recv_wall_s.
    return samples


def run_fixture(spec: dict[str, Any], dem: np.ndarray, commit: str) -> dict[str, Any]:
    name = spec["name"]
    bot = spec["bot"]
    x, y = float(spec["x"]), float(spec["y"])
    mode = spec["mode"]
    acq_tf = bool(spec["acq_tf"])
    phases = spec["phases"]
    reduced = bool(spec["reduced"])
    do_gz_echo = bool(spec["gz_echo"])

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{name}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)
    dem_z = _dem_at(dem, x, y)
    spawn_z = round(dem_z + 0.75, 3)
    print(f"\n=== [{exp_id}] bot={bot} mode={mode} acq_tf={acq_tf} ({x},{y},z={spawn_z}) ===", flush=True)

    # Pre-flight world check + zombie publisher inventory (bounded retry for transient empty gz reply)
    ok_q, models, rsn_q = False, None, "not_queried"
    for _att in range(4):
        ok_q, models, rsn_q = query_gz_models_strict_v2("thar_desert")
        if ok_q and models is not None:
            break
        time.sleep(0.8)
    assert ok_q and models is not None, f"World query failed before {exp_id}: {rsn_q}"
    if bot in models:
        despawn_and_confirm_strict_v2(bot, "thar_desert")
    pre_imu_pubs, pre_imu_txt = _gz_topic_pub_count(f"/{bot}/imu", "gz.msgs.IMU")
    pre_nav_pubs, _ = _gz_topic_pub_count(f"/{bot}/navsat", "gz.msgs.NavSat")

    # Isolated bridge config in out_dir (never mutates shared repo config when running beta!)
    bridge_cfg = out_dir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(BRIDGE_TMPL.read_text().replace("{bot_name}", bot))
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    urdf_path = out_dir / f"{bot}.urdf"
    urdf_path.write_text(urdf_xml)
    rsp_yaml = out_dir / "rsp_params.yaml"
    rsp_yaml.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    gz_echo_proc: subprocess.Popen | None = None
    gz_echo_path = out_dir / "gz_imu_raw.txt"
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=out_dir / "source_pose_samples.jsonl")

    full_loc = mode in ("loc_obs", "nav_idle")
    has_obs = mode in ("loc_obs", "nav_idle", "static_obs")
    is_moving = any(abs(vx) > 0 or abs(wz) > 0 for _, vx, wz in phases)
    settled_ok = False
    settled_detect_sample = None
    settled_reason = "not_checked"
    spawn_rc = None
    spawn_ok = False
    node = None
    cleanup_report: dict[str, Any] = {}
    rem_report: dict[str, Any] = {}
    gate_result: dict[str, Any] = {}
    ros_introspection: dict[str, str] = {}
    gz_imu_info_spawned = ""
    gz_imu_pubs_spawned = None
    post_imu_pubs = None
    post_nav_pubs = None
    rss_log: list[dict[str, float]] = []

    try:
        obs.start()
        owned["rsp"] = _spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args", "--params-file", str(rsp_yaml)], out_dir / "rsp.log")
        owned["bridge"] = _spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log")

        for sp_att in range(2):
            sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create", "-world", "thar_desert", "-file", str(urdf_path), "-name", bot, "-x", str(x), "-y", str(y), "-z", str(spawn_z)], out_dir / "spawn.log")
            owned["spawn"] = sp
            try:
                spawn_rc = sp.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                cleanup_owned_group(sp.pid, sp)
                spawn_rc = -999
            cl_sp = cleanup_owned_group(sp.pid, sp)
            owned.pop("spawn", None)
            sp_txt = (out_dir / "spawn.log").read_text(errors="replace")
            spawn_ok = (spawn_rc == 0 and "Entity creation successful" in sp_txt and cl_sp["clean"])
            if spawn_ok or sp_att == 1:
                break
            rem_retry = despawn_and_confirm_strict_v2(bot, "thar_desert")
            assert rem_retry["absent_confirmed"], f"Refusing spawn retry; removal unconfirmed: {rem_retry}"
            time.sleep(1.5)
        assert spawn_ok, f"Spawn failed rc={spawn_rc}"

        if full_loc:
            owned["loc"] = _spawn_owned(
                [
                    "ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
                    f"bot_name:={bot}", "use_sim_time:=true", "launch_visualizer:=false",
                    "enable_timing_diagnostics:=true", "publish_diagnostics:=true",
                ],
                out_dir / "loc.log",
            )
        elif has_obs:
            owned["static_tf"] = _spawn_owned(
                [
                    "ros2", "run", "tf2_ros", "static_transform_publisher",
                    "--x", str(x), "--y", str(y), "--z", "0.0",
                    "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
                    "--frame-id", "map", "--child-frame-id", "base_footprint",
                    "--ros-args", "-p", "use_sim_time:=true",
                ],
                out_dir / "static_tf.log",
            )

        if has_obs:
            owned["obstacle"] = _spawn_owned(
                [
                    "ros2", "run", "ugv_obstacle", "obstacle_node",
                    "--ros-args", "-r", "__node:=ugv_obstacle_node",
                    "--params-file", str(OBS_YAML),
                    "-p", "use_sim_time:=true",
                    "-p", f"dem_path:={DEM_BIN}",
                    "-p", f"use_acquisition_time_tf:={'true' if acq_tf else 'false'}",
                    "-p", "tf_wait_timeout_s:=0.05",
                ],
                out_dir / "obstacle_node.log",
            )

        if mode == "nav_idle":
            owned["nav"] = _spawn_owned(
                ["ros2", "launch", "bot_navigation", "nav2_trn.launch.py", "use_sim_time:=true"],
                out_dir / "nav.log",
            )

        if is_moving:
            owned["controller"] = _spawn_owned(
                ["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"bot_name:={bot}"],
                out_dir / "controller.log",
            )

        # P1.A MANDATORY physical settling (hard stop BEFORE any nonzero motion command!)
        t_wait = time.monotonic()
        min_w = 10.0 if full_loc else (4.0 if has_obs else 3.0)
        if mode == "nav_idle":
            min_w = 12.0
        max_w = 22.0 if mode == "nav_idle" else (18.0 if full_loc else 8.0)
        while time.monotonic() - t_wait < max_w:
            time.sleep(0.25)
            if (time.monotonic() - t_wait) < min_w:
                continue
            with obs.lock:
                ok_s, det_s, rsn_s = check_pose_settled_strict(
                    obs.samples,
                    window_n=25,
                    min_duration_s=0.4,
                    max_dz_m=0.005,
                    max_dxy_m=0.005,
                    max_age_s=0.5,
                    now_wall_s=time.monotonic(),
                    requested_xy=(x, y),
                    max_spawn_xy_err_m=0.5,
                    require_entity_id=True,
                    require_quat=True,
                )
            settled_reason = rsn_s
            if ok_s and det_s is not None:
                settled_ok = True
                settled_detect_sample = det_s
                break

        # Topic introspection while spawned
        gz_imu_pubs_spawned, gz_imu_info_spawned = _gz_topic_pub_count(f"/{bot}/imu", "gz.msgs.IMU")
        ros_introspection["imu_raw"] = _ros_topic_info_v("/imu")
        if full_loc:
            ros_introspection["imu_filtered"] = _ros_topic_info_v("/imu/data_filtered")
        (out_dir / "topic_introspection.json").write_text(json.dumps({
            "pre_gz_imu_pubs": pre_imu_pubs,
            "pre_gz_navsat_pubs": pre_nav_pubs,
            "spawned_gz_imu_pubs": gz_imu_pubs_spawned,
            "spawned_gz_imu_info": gz_imu_info_spawned,
            "ros": ros_introspection,
        }, indent=2) + "\n")

        node = Task39AuditNode(record_perception=has_obs, record_filtered_imu=full_loc, reduced_load=reduced)

        # Enforce mandatory settling gate before ANY motion phase!
        if not settled_ok:
            gate_result = run_guarded_motion_gate(False, settled_reason, node.send_cmd, phases)
            print(f"  ABORT {exp_id}: {gate_result['aborted_reason']}", flush=True)
        else:
            gate_result = {"motion_executed": True, "nonzero_cmds_published": 0, "aborted_reason": None}
            if do_gz_echo:
                gz_echo_proc = _spawn_owned(["gz", "topic", "-e", "-t", f"/{bot}/imu"], gz_echo_path)

            t_start = time.monotonic()
            phase_idx = 0
            phase_end = t_start + phases[0][0]
            next_cmd = t_start
            next_rss = t_start
            while True:
                rclpy.spin_once(node, timeout_sec=0.01 if reduced else 0.02)
                now = time.monotonic()
                if now >= phase_end:
                    phase_idx += 1
                    if phase_idx >= len(phases):
                        break
                    phase_end = now + phases[phase_idx][0]
                if is_moving and now >= next_cmd:
                    next_cmd = now + 0.1
                    vx, wz = phases[phase_idx][1], phases[phase_idx][2]
                    node.send_cmd(vx, wz)
                    if abs(vx) > 0.0 or abs(wz) > 0.0:
                        gate_result["nonzero_cmds_published"] += 1
                if now >= next_rss:
                    next_rss = now + 1.0
                    rss_log.append({k: _pg_rss_mb(p.pid) for k, p in owned.items()})
            if is_moving:
                for _ in range(5):
                    node.send_cmd(0.0, 0.0)
                    rclpy.spin_once(node, timeout_sec=0.02)

            if gz_echo_proc is not None:
                cleanup_owned_group(gz_echo_proc.pid, gz_echo_proc)
                gz_echo_proc = None

        # IMU analysis
        imu_raw_analysis = _analyze_imu_records(node.imu_raw)
        imu_filt_analysis = _analyze_imu_records(node.imu_filt)
        gz_raw_analysis = None
        if do_gz_echo and gz_echo_path.exists():
            gz_recs = _parse_gz_imu_blocks(gz_echo_path.read_text(errors="replace"))
            gz_raw_analysis = _analyze_imu_records(gz_recs)
            (out_dir / "gz_imu_analysis.json").write_text(json.dumps(gz_raw_analysis, indent=2) + "\n")

        (out_dir / "ros_imu_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in node.imu_raw))
        if node.imu_filt:
            (out_dir / "ros_imu_filt.jsonl").write_text("".join(json.dumps(r) + "\n" for r in node.imu_filt))
        if node.fuser_imu_stats:
            (out_dir / "fuser_imu_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in node.fuser_imu_stats))
        if node.terramech_imu_diag:
            (out_dir / "terramech_imu_diag.jsonl").write_text("".join(json.dumps(r) + "\n" for r in node.terramech_imu_diag))

        # Perception & COMPLETE replayable recording of EVERY matched acquisition group (P7!)
        req_keys = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        matched_ns = sorted(ns for ns, d in node.buckets.items() if all(k in d for k in req_keys)) if (has_obs and not reduced) else []
        incomplete_cnt = sum(1 for ns, d in node.buckets.items() if not all(k in d for k in req_keys)) if (has_obs and not reduced) else 0

        pair_totals = {
            "mode_a_vs_costmap": {"evaluated": 0, "valid": 0, "invalid": 0, "missing": 0, "disagreements": 0},
            "mode_b_vs_costmap": {"evaluated": 0, "valid": 0, "invalid": 0, "missing": 0, "disagreements": 0},
            "gridmap_vs_costmap": {"evaluated": 0, "valid": 0, "invalid": 0, "missing": 0, "disagreements": 0},
            "mode_a_vs_mode_b": {"evaluated": 0, "valid": 0, "invalid": 0, "missing": 0, "disagreements": 0},
        }
        failure_cat_counts: Counter[str] = Counter()
        tf_ab_rows: list[dict[str, Any]] = []
        disagreement_records: list[dict[str, Any]] = []
        replay_npz: dict[str, np.ndarray] = {}
        replay_diags: list[dict[str, Any]] = []
        total_cells_obs = 0
        proc_lat_ms: list[float] = []
        tf_exact_unavailable_drops = 0

        for gi, ns in enumerate(matched_ns):
            grp = node.buckets[ns]
            diag = grp["diagnostics"]["diag"]
            sp_xyz = grp["scan_points"]["xyz"]
            ob_xyz = grp["scan_obstacles"]["xyz"]
            gm_obs = np.flipud(np.fliplr(grp["obstacle_grid"]["arrays"]["obstacle"]))
            cm_msg = grp["obstacle_costmap"]
            cm_occ = cm_msg["data"]
            gm_ox = grp["obstacle_grid"]["pose_x"] - 0.5 * cm_msg["width"] * cm_msg["res"]
            gm_oy = grp["obstacle_grid"]["pose_y"] - 0.5 * cm_msg["height"] * cm_msg["res"]

            # Save EVERY evaluated acquisition group locally for full offline replay!
            replay_npz[f"g{gi}_scan_pts"] = sp_xyz
            replay_npz[f"g{gi}_scan_obs"] = ob_xyz
            replay_npz[f"g{gi}_costmap"] = cm_occ
            replay_npz[f"g{gi}_gm_obs"] = gm_obs.astype(np.float32)
            replay_diags.append({"gi": gi, "stamp_ns": int(ns), "diag": diag, "cm_meta": {k: cm_msg[k] for k in ("frame_id", "res", "width", "height", "origin_x", "origin_y")}, "gm_meta": {"frame_id": grp["obstacle_grid"]["frame_id"], "res": grp["obstacle_grid"]["res"], "ox": gm_ox, "oy": gm_oy}})

            tf_exact_unavailable_drops = max(tf_exact_unavailable_drops, int(diag.get("tf_exact_unavailable_drops", 0)))
            pts_map = transform_points(sp_xyz, float(diag["tf_tx"]), float(diag["tf_ty"]), float(diag["tf_tz"]), float(diag["tf_qx"]), float(diag["tf_qy"]), float(diag["tf_qz"]), float(diag["tf_qw"]))

            ref_a = classify_and_rasterize_reference(
                pts_map, float(diag["tf_tx"]), float(diag["tf_ty"]), dem, float(diag["confidence_used"]),
                override_dem_offset=float(diag["dem_offset_m"]) if diag["dem_offset_available"] else None,
                override_dem_offset_avail=bool(diag["dem_offset_available"]),
            )
            ref_b = classify_and_rasterize_reference(
                pts_map, float(diag["tf_tx"]), float(diag["tf_ty"]), dem, float(diag["confidence_used"]),
            )

            va = evaluate_occupancy_pair_strict("mode_a_vs_costmap", ref_a["occupancy"], cm_occ, (ref_a["origin_x"], ref_a["origin_y"]), (cm_msg["origin_x"], cm_msg["origin_y"]), ref_a["resolution"], cm_msg["res"], expected_frame="map", actual_frame=cm_msg["frame_id"])
            vb = evaluate_occupancy_pair_strict("mode_b_vs_costmap", ref_b["occupancy"], cm_occ, (ref_b["origin_x"], ref_b["origin_y"]), (cm_msg["origin_x"], cm_msg["origin_y"]), ref_b["resolution"], cm_msg["res"], expected_frame="map", actual_frame=cm_msg["frame_id"])
            vgm = evaluate_occupancy_pair_strict("gridmap_vs_costmap", gm_obs, cm_occ, (gm_ox, gm_oy), (cm_msg["origin_x"], cm_msg["origin_y"]), grp["obstacle_grid"]["res"], cm_msg["res"], expected_frame=grp["obstacle_grid"]["frame_id"], actual_frame=cm_msg["frame_id"], allow_expected_nan=True)
            vab = evaluate_occupancy_pair_strict("mode_a_vs_mode_b", ref_a["occupancy"], ref_b["occupancy"], (ref_a["origin_x"], ref_a["origin_y"]), (ref_b["origin_x"], ref_b["origin_y"]), ref_a["resolution"], ref_b["resolution"])
            four = evaluate_four_pairs_strict(mode_a_vs_cm=va, mode_b_vs_cm=vb, gm_vs_cm=vgm, mode_a_vs_b=vab)

            for pk, pv in four["pairs"].items():
                pt = pair_totals[pk]
                if pv["evaluated"]:
                    pt["evaluated"] += 1
                if pv["valid"]:
                    pt["valid"] += 1
                else:
                    pt["invalid"] += 1
                if pv["disagreements"] is None:
                    pt["missing"] += 1
                else:
                    pt["disagreements"] += int(pv["disagreements"])
                for cat in pv["categories"]:
                    failure_cat_counts[f"{pk}:{cat}"] += 1

            if not four["all_valid"]:
                disagreement_records.append({
                    "exp_id": exp_id, "gi": gi, "stamp_ns": int(ns),
                    "invalid_pairs": four["invalid_pairs"],
                    "disagreements_by_pair": four["disagreements_by_pair"],
                    "dem_offset_prod": diag.get("dem_offset_m"),
                    "dem_offset_mode_b": ref_b.get("dem_offset"),
                })

            total_cells_obs += int(cm_occ.size)
            proc_lat_ms.append((grp["obstacle_costmap"]["recv_wall_s"] - grp["scan_points"]["recv_wall_s"]) * 1000.0)

            tf_ab = _replay_tf_ab_for_group(sp_xyz, diag, dem)
            if tf_ab is not None:
                tf_ab_rows.append(tf_ab)

        if matched_ns:
            np.savez_compressed(out_dir / "all_groups.npz", **replay_npz)
            (out_dir / "all_groups_meta.json").write_text(json.dumps(replay_diags, indent=2) + "\n")
        if tf_ab_rows:
            (out_dir / "tf_ab_replay.json").write_text(json.dumps(tf_ab_rows, indent=2) + "\n")
        if disagreement_records:
            (out_dir / "disagreements.json").write_text(json.dumps(disagreement_records, indent=2) + "\n")

        with obs.lock:
            p_list = [dict(s) for s in obs.samples]
        travel_m = sum(math.hypot(p_list[i]["x"] - p_list[i - 1]["x"], p_list[i]["y"] - p_list[i - 1]["y"]) for i in range(1, len(p_list)))
        fuser_stats_last = node.fuser_imu_stats[-1] if node.fuser_imu_stats else None
        tm_imu_tot = len(node.terramech_imu_diag)
        tm_imu_uniq = len({d.get("src_ns") for d in node.terramech_imu_diag if d.get("src_ns") is not None})
        tm_imu_acc = sum(1 for d in node.terramech_imu_diag if d.get("accepted"))

        node.destroy_node()
        node = None
    finally:
        if gz_echo_proc is not None:
            cleanup_owned_group(gz_echo_proc.pid, gz_echo_proc)
        if node is not None:
            node.destroy_node()
        obs.stop()
        for k in reversed(list(owned.keys())):
            cleanup_report[k] = cleanup_owned_group(owned[k].pid, owned[k])
        rem_report = despawn_and_confirm_strict_v2(bot, "thar_desert")
        time.sleep(0.6)
        post_imu_pubs, _ = _gz_topic_pub_count(f"/{bot}/imu", "gz.msgs.IMU")
        post_nav_pubs, _ = _gz_topic_pub_count(f"/{bot}/navsat", "gz.msgs.NavSat")

    peak_rss = {k: max((r.get(k, 0.0) for r in rss_log), default=0.0) for k in ("obstacle", "bridge", "rsp", "loc", "nav", "controller") if any(k in r for r in rss_log)}
    tf_summary = None
    if tf_ab_rows:
        tf_summary = {
            "groups_compared": len(tf_ab_rows),
            "tf_age_median_ms": round(float(np.median([r["tf_age_ms"] for r in tf_ab_rows])), 3),
            "tf_age_max_ms": round(float(max(r["tf_age_ms"] for r in tf_ab_rows)), 3),
            "trans_err_median_m": round(float(np.median([r["trans_err_m"] for r in tf_ab_rows])), 6),
            "trans_err_max_m": round(float(max(r["trans_err_m"] for r in tf_ab_rows)), 6),
            "rot_err_median_deg": round(float(np.median([r["rot_err_deg"] for r in tf_ab_rows if r["rot_err_deg"] is not None])), 4),
            "rot_err_max_deg": round(float(max(r["rot_err_deg"] for r in tf_ab_rows if r["rot_err_deg"] is not None)), 4),
            "pt_disp_max_m": round(float(max(r["pt_disp_max_m"] for r in tf_ab_rows)), 6),
            "total_changed_cells": sum(r["changed_cells"] for r in tf_ab_rows),
            "total_cells": sum(r["total_cells"] for r in tf_ab_rows),
            "max_changed_cells_per_group": max(r["changed_cells"] for r in tf_ab_rows),
            "max_abs_obs_pts_delta": max(abs(r["obs_pts_delta"]) for r in tf_ab_rows),
        }

    summary = {
        "exp_id": exp_id,
        "fixture": name,
        "bot": bot,
        "mode": mode,
        "acq_tf_enabled": acq_tf,
        "reduced_load": reduced,
        "is_moving": is_moving,
        "code_commit": commit,
        "spawn_rc": spawn_rc,
        "spawn_ok": spawn_ok,
        "settled_ok": settled_ok,
        "settled_reason": settled_reason,
        "settled_detect_pose": settled_detect_sample,
        "gate_result": gate_result,
        "travel_gt_eval_m": round(travel_m, 4),
        "pre_gz_imu_pubs": pre_imu_pubs,
        "spawned_gz_imu_pubs": gz_imu_pubs_spawned,
        "post_gz_imu_pubs": post_imu_pubs,
        "pre_gz_navsat_pubs": pre_nav_pubs,
        "post_gz_navsat_pubs": post_nav_pubs,
        "imu_raw": imu_raw_analysis,
        "imu_filtered": imu_filt_analysis,
        "gz_imu_raw": gz_raw_analysis,
        "fuser_imu_stats_last": fuser_stats_last,
        "terramech_imu_diag": {"total": tm_imu_tot, "unique_stamps": tm_imu_uniq, "accepted": tm_imu_acc},
        "matched_groups": len(matched_ns),
        "incomplete_groups": incomplete_cnt,
        "replay_groups_saved": len(replay_diags),
        "replay_npz_exists": (out_dir / "all_groups.npz").exists(),
        "total_cell_obs": total_cells_obs,
        "pair_totals": pair_totals,
        "failure_categories": dict(failure_cat_counts),
        "tf_exact_unavailable_drops": tf_exact_unavailable_drops,
        "tf_ab_summary": tf_summary,
        "proc_latency_median_ms": round(float(np.median(proc_lat_ms)), 3) if proc_lat_ms else None,
        "scan_matched_hz": _rate_hz(matched_ns),
        "peak_pg_rss_mb": peak_rss,
        "cleanup_report": cleanup_report,
        "removal_report": rem_report,
        "all_cleanup_clean": all(v["clean"] for v in cleanup_report.values()) and rem_report.get("absent_confirmed", False),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"  DONE {exp_id}: settled={settled_ok} travel={travel_m:.2f}m "
        f"imu_raw={imu_raw_analysis['total']}/{imu_raw_analysis['unique_stamps']}u@{imu_raw_analysis['uniq_rate_hz']}Hz "
        f"grps={len(matched_ns)} "
        f"tf_trans_max={tf_summary['trans_err_max_m'] if tf_summary else None} "
        f"tf_rot_max={tf_summary['rot_err_max_deg'] if tf_summary else None} "
        f"chg_cells={tf_summary['total_changed_cells'] if tf_summary else None} "
        f"clean={summary['all_cleanup_clean']}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of fixture names")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    chosen = [f for f in FIXTURES if not args.only or f["name"] in args.only]
    results = []
    rclpy.init()
    try:
        for spec in chosen:
            results.append(run_fixture(spec, dem, commit))
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    idx_path = OUT_ROOT / "campaign_index.json"
    idx_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL {len(results)} TASK 39 FIXTURES COMPLETE!")


if __name__ == "__main__":
    main()
