#!/usr/bin/env python3
"""Task 35 P2/P3/P4: Read-only stationary natural-object perception audit in Gazebo.

Collects synchronized stationary observations for N0..N7 directly in `thar_desert`
WITHOUT:
  - modifying the world, GLB, robot physics, or any production parameter/algorithm
  - feeding Gazebo ground truth into `ugv_obstacle_node`, TF, or localization
  - launching RViz, visualizers, Nav2 controllers, or any motion command
  - touching unrelated processes (tracks owned process groups strictly)

For N0_bare_sand (0, 0), ALSO runs the full production `terramechanic_localization`
stack to audit active runtime parameters, TF chain, and `/trn/match_quality`.
For N1..N7, spawns Alpha cleanly at `(vx, vy, dem_z + 0.75)` on verified bare sand
(>= 3.5 m from non-sand triangles), holds stationary, records raw `/scan/points`,
`/scan/obstacles`, `/obstacle/grid`, `/obstacle/costmap`, `/imu`, `/tf`, `/tf_static`,
`/clock`, AND evaluation-only `StrictGzPoseObserver` (`source_pose_samples.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task35_natural_obstacle_perception_audit"
RUNS_DIR = OUT_ROOT / "runs"
RECON_JSON = OUT_ROOT / "contact_full_reconciliation.json"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
OBS_YAML = REPO / "src/2_ugv_fleet_brain/ugv_obstacle/config/obstacle.yaml"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_GEN = REPO / "src/2_ugv_fleet_brain/fleet_bringup/scripts/generate_bridge_config.py"

sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402


def _dem_at(dem: np.ndarray, x: float, y: float) -> float:
    rows, cols = dem.shape
    c = int(np.clip(round(x + 450.0), 0, cols - 1))
    r = int(np.clip((rows - 1) - round(y + 150.0), 0, rows - 1))
    return float(dem[r, c])


def _load_dem() -> np.ndarray:
    with DEM_BIN.open("rb") as f:
        cols, rows = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(cols * rows * 4), dtype="<f4").reshape((rows, cols), order="F")


def _pc2_to_xyz(msg: PointCloud2) -> tuple[np.ndarray, dict[str, Any]]:
    """Fast exact PointCloud2 -> (N,3) float32 + field/invalid stats."""
    fields = [{"name": f.name, "offset": int(f.offset), "datatype": int(f.datatype), "count": int(f.count)} for f in msg.fields]
    fmap = {f["name"]: f["offset"] for f in fields}
    n_pts = int(msg.width) * int(msg.height)
    step = int(msg.point_step)
    if n_pts == 0 or not all(k in fmap for k in ("x", "y", "z")):
        return np.zeros((0, 3), dtype=np.float32), {
            "width": int(msg.width), "height": int(msg.height), "point_step": step,
            "is_dense": bool(msg.is_dense), "fields": fields,
            "total_points": n_pts, "finite_points": 0, "nan_points": 0, "inf_points": 0,
        }
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    expected = n_pts * step
    if buf.size < expected:
        n_pts = buf.size // step
        buf = buf[: n_pts * step]
    rows = buf.reshape(n_pts, step)
    ox, oy, oz = fmap["x"], fmap["y"], fmap["z"]
    x = rows[:, ox : ox + 4].copy().view("<f4").ravel()
    y = rows[:, oy : oy + 4].copy().view("<f4").ravel()
    z = rows[:, oz : oz + 4].copy().view("<f4").ravel()
    xyz = np.column_stack((x, y, z))
    is_nan = np.any(np.isnan(xyz), axis=1)
    is_inf = np.any(np.isinf(xyz), axis=1)
    is_fin = np.all(np.isfinite(xyz), axis=1)
    return xyz[is_fin], {
        "width": int(msg.width), "height": int(msg.height), "point_step": step,
        "is_dense": bool(msg.is_dense), "fields": fields,
        "total_points": int(n_pts),
        "finite_points": int(np.sum(is_fin)),
        "nan_points": int(np.sum(is_nan)),
        "inf_points": int(np.sum(is_inf)),
    }


def _stamp_ns(msg) -> int | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None:
        return None
    sec, nsec = int(st.sec), int(st.nanosec)
    if sec == 0 and nsec == 0:
        return None
    return sec * 1_000_000_000 + nsec


def _despawn_alpha() -> str:
    r = subprocess.run(
        ["gz", "service", "-s", "/world/thar_desert/remove",
         "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
         "--timeout", "5000", "--req", 'name: "alpha" type: MODEL'],
        capture_output=True, text=True, timeout=10,
    )
    return (r.stdout + r.stderr).strip()


def _spawn_owned(cmd: list[str], log_path: Path) -> subprocess.Popen:
    fh = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, preexec_fn=os.setsid)


def _stop_owned(procs: list[subprocess.Popen]) -> None:
    for p in reversed(procs):
        if p.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGINT)
            p.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=3.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass


def _rss_mb(pid: int) -> float | None:
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        for ln in st.splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return None


class AuditRecorder(Node):
    def __init__(self, out_dir: Path):
        super().__init__("task35_perception_audit_recorder", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.out_dir = out_dir
        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        rel_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        static_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.counts: dict[str, int] = {k: 0 for k in ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "imu", "tf", "tf_static", "clock", "trn_quality")}
        self.stamps_ns: dict[str, list[int]] = {k: [] for k in ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "imu", "clock")}
        self.frames: dict[str, set[str]] = {k: set() for k in ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "imu")}
        self.tf_edges: dict[str, set[str]] = {}
        self.tf_static_edges: dict[str, set[str]] = {}
        self.tf_static_transforms: list[dict[str, Any]] = []
        self.scan_meta_last: dict[str, Any] | None = None
        self.obs_meta_last: dict[str, Any] | None = None
        self.scan_pts_last: np.ndarray | None = None
        self.obs_pts_last: np.ndarray | None = None
        self.scan_pts_stamp_ns: int | None = None
        self.obs_pts_stamp_ns: int | None = None
        self.grid_last: dict[str, Any] | None = None
        self.grid_arrays_last: dict[str, np.ndarray] | None = None
        self.costmap_last: dict[str, Any] | None = None
        self.costmap_arr_last: np.ndarray | None = None
        self.imu_last: dict[str, Any] | None = None
        self.trn_quality_vals: list[float] = []
        self.clock_last_ns: int | None = None
        self.tf_samples_stamp_ns: dict[str, int] = {}

        # Track per-topic reception wall & sim time for sync analysis
        self.sync_log: list[dict[str, Any]] = []

        self.create_subscription(PointCloud2, "/scan/points", self._cb_scan, sensor_qos)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rel_qos)
        self.create_subscription(GridMap, "/obstacle/grid", self._cb_grid, rel_qos)
        self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_costmap, rel_qos)
        self.create_subscription(Imu, "/imu", self._cb_imu, sensor_qos)
        self.create_subscription(TFMessage, "/tf", self._cb_tf, rel_qos)
        self.create_subscription(TFMessage, "/tf_static", self._cb_tf_static, static_qos)
        self.create_subscription(Clock, "/clock", self._cb_clock, sensor_qos)
        self.create_subscription(Float64, "/trn/match_quality", self._cb_trn_q, rel_qos)

    def _rec_sync(self, topic: str, sns: int | None, frame: str | None):
        if len(self.sync_log) < 5000:
            self.sync_log.append({
                "topic": topic, "stamp_ns": sns, "clock_ns": self.clock_last_ns,
                "wall_mono_s": round(time.monotonic(), 6), "frame_id": frame,
            })

    def _cb_clock(self, msg: Clock):
        ns = int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec)
        self.clock_last_ns = ns
        self.counts["clock"] += 1
        self.stamps_ns["clock"].append(ns)

    def _cb_scan(self, msg: PointCloud2):
        self.counts["scan_points"] += 1
        ns = _stamp_ns(msg)
        if ns is not None:
            self.stamps_ns["scan_points"].append(ns)
        self.frames["scan_points"].add(msg.header.frame_id)
        xyz, meta = _pc2_to_xyz(msg)
        self.scan_meta_last = meta
        self.scan_pts_last = xyz
        self.scan_pts_stamp_ns = ns
        self._rec_sync("/scan/points", ns, msg.header.frame_id)

    def _cb_obs(self, msg: PointCloud2):
        self.counts["scan_obstacles"] += 1
        ns = _stamp_ns(msg)
        if ns is not None:
            self.stamps_ns["scan_obstacles"].append(ns)
        self.frames["scan_obstacles"].add(msg.header.frame_id)
        xyz, meta = _pc2_to_xyz(msg)
        self.obs_meta_last = meta
        self.obs_pts_last = xyz
        self.obs_pts_stamp_ns = ns
        self._rec_sync("/scan/obstacles", ns, msg.header.frame_id)

    def _cb_grid(self, msg: GridMap):
        self.counts["obstacle_grid"] += 1
        ns = _stamp_ns(msg)
        if ns is not None:
            self.stamps_ns["obstacle_grid"].append(ns)
        self.frames["obstacle_grid"].add(msg.header.frame_id)
        layers = list(msg.layers)
        info = msg.info
        arrs: dict[str, np.ndarray] = {}
        stats: dict[str, Any] = {}
        for lname, lmsg in zip(layers, msg.data):
            d = np.asarray(lmsg.data, dtype=np.float32)
            rows = int(lmsg.layout.dim[1].size) if len(lmsg.layout.dim) >= 2 else 0
            cols = int(lmsg.layout.dim[0].size) if len(lmsg.layout.dim) >= 1 else 0
            if rows * cols == d.size and rows > 0 and cols > 0:
                arr = d.reshape((rows, cols))
            else:
                arr = d
            arrs[lname] = arr
            fin = np.isfinite(arr)
            stats[lname] = {
                "size": int(arr.size),
                "finite_count": int(np.sum(fin)),
                "nan_count": int(np.sum(np.isnan(arr))),
                "min": round(float(np.min(arr[fin])), 4) if np.any(fin) else None,
                "max": round(float(np.max(arr[fin])), 4) if np.any(fin) else None,
                "gt_0_count": int(np.sum(arr[fin] > 0)) if np.any(fin) else 0,
                "eq_100_count": int(np.sum(arr[fin] >= 99.9)) if np.any(fin) else 0,
            }
        self.grid_arrays_last = arrs
        self.grid_last = {
            "frame_id": msg.header.frame_id,
            "stamp_ns": ns,
            "resolution_m": float(info.resolution),
            "length_x_m": float(info.length_x),
            "length_y_m": float(info.length_y),
            "pose_x": float(info.pose.position.x),
            "pose_y": float(info.pose.position.y),
            "layers": layers,
            "layer_stats": stats,
        }
        self._rec_sync("/obstacle/grid", ns, msg.header.frame_id)

    def _cb_costmap(self, msg: OccupancyGrid):
        self.counts["obstacle_costmap"] += 1
        ns = _stamp_ns(msg)
        if ns is not None:
            self.stamps_ns["obstacle_costmap"].append(ns)
        self.frames["obstacle_costmap"].add(msg.header.frame_id)
        d = np.asarray(msg.data, dtype=np.int16)
        self.costmap_arr_last = d.reshape((int(msg.info.height), int(msg.info.width))) if msg.info.height * msg.info.width == d.size else d
        self.costmap_last = {
            "frame_id": msg.header.frame_id,
            "stamp_ns": ns,
            "resolution_m": float(msg.info.resolution),
            "width": int(msg.info.width),
            "height": int(msg.info.height),
            "origin_x": float(msg.info.origin.position.x),
            "origin_y": float(msg.info.origin.position.y),
            "unknown_neg1_count": int(np.sum(d == -1)),
            "free_0_count": int(np.sum(d == 0)),
            "occupied_gt0_count": int(np.sum(d > 0)),
            "lethal_100_count": int(np.sum(d >= 99)),
        }
        self._rec_sync("/obstacle/costmap", ns, msg.header.frame_id)

    def _cb_imu(self, msg: Imu):
        self.counts["imu"] += 1
        ns = _stamp_ns(msg)
        if ns is not None:
            self.stamps_ns["imu"].append(ns)
        self.frames["imu"].add(msg.header.frame_id)
        self.imu_last = {
            "frame_id": msg.header.frame_id, "stamp_ns": ns,
            "ax": float(msg.linear_acceleration.x), "ay": float(msg.linear_acceleration.y), "az": float(msg.linear_acceleration.z),
            "gx": float(msg.angular_velocity.x), "gy": float(msg.angular_velocity.y), "gz": float(msg.angular_velocity.z),
        }

    def _cb_tf(self, msg: TFMessage):
        self.counts["tf"] += 1
        for t in msg.transforms:
            key = f"{t.header.frame_id} -> {t.child_frame_id}"
            self.tf_edges.setdefault(t.child_frame_id, set()).add(t.header.frame_id)
            ns = _stamp_ns(t)
            if ns is not None:
                self.tf_samples_stamp_ns[key] = ns

    def _cb_tf_static(self, msg: TFMessage):
        self.counts["tf_static"] += 1
        for t in msg.transforms:
            self.tf_static_edges.setdefault(t.child_frame_id, set()).add(t.header.frame_id)
            tr = t.transform.translation
            ro = t.transform.rotation
            rec = {
                "parent": t.header.frame_id, "child": t.child_frame_id,
                "tx": round(float(tr.x), 6), "ty": round(float(tr.y), 6), "tz": round(float(tr.z), 6),
                "qx": round(float(ro.x), 6), "qy": round(float(ro.y), 6), "qz": round(float(ro.z), 6), "qw": round(float(ro.w), 6),
            }
            if rec not in self.tf_static_transforms:
                self.tf_static_transforms.append(rec)

    def _cb_trn_q(self, msg: Float64):
        self.counts["trn_quality"] += 1
        self.trn_quality_vals.append(float(msg.data))


def _rate_stats(ns_list: list[int]) -> dict[str, Any]:
    if len(ns_list) < 2:
        return {"count": len(ns_list), "span_s": None, "rate_hz": None, "dup_count": 0, "rev_count": 0, "median_gap_ms": None, "max_gap_ms": None}
    dups = revs = 0
    gaps_ms = []
    for i in range(1, len(ns_list)):
        dt = ns_list[i] - ns_list[i - 1]
        if dt == 0:
            dups += 1
        elif dt < 0:
            revs += 1
        else:
            gaps_ms.append(dt * 1e-6)
    span_s = (ns_list[-1] - ns_list[0]) * 1e-9
    return {
        "count": len(ns_list),
        "span_s": round(span_s, 4),
        "rate_hz": round((len(ns_list) - 1) / span_s, 3) if span_s > 0 else None,
        "dup_count": dups, "rev_count": revs,
        "median_gap_ms": round(float(np.median(gaps_ms)), 3) if gaps_ms else None,
        "max_gap_ms": round(float(max(gaps_ms)), 3) if gaps_ms else None,
        "first_ns": ns_list[0], "last_ns": ns_list[-1],
    }


def run_viewpoint(vp: dict[str, Any], dem: np.ndarray, capture_s: float = 6.0, full_loc: bool = False) -> dict[str, Any]:
    vp_id = vp["id"]
    x, y = float(vp["x"]), float(vp["y"])
    dem_z = _dem_at(dem, x, y)
    spawn_z = round(dem_z + 0.75, 3)
    out_dir = RUNS_DIR / vp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [{vp_id}] spawn=({x}, {y}, {spawn_z}) dem_z={dem_z:.3f} full_loc={full_loc} ===", flush=True)

    _despawn_alpha()
    time.sleep(0.5)

    # Generate bridge config & URDF once per viewpoint
    bridge_cfg = subprocess.check_output(["python3", str(BRIDGE_GEN), "alpha"], text=True).strip()
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), "bot_name:=alpha"], text=True)
    urdf_path = out_dir / "alpha.urdf"
    urdf_path.write_text(urdf_xml)

    # Build a tiny temporary param file for robot_state_publisher
    rsp_yaml = out_dir / "rsp_params.yaml"
    rsp_yaml.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    procs: list[subprocess.Popen] = []
    obs = StrictGzPoseObserver(
        "/world/thar_desert/dynamic_pose/info", "alpha",
        raw_jsonl_path=out_dir / "source_pose_samples.jsonl",
    )
    obs.start()
    runtime_params_dump: dict[str, str] = {}
    rss_samples: list[dict[str, Any]] = []

    try:
        # 1. robot_state_publisher
        p_rsp = _spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher",
                              "--ros-args", "--params-file", str(rsp_yaml)], out_dir / "rsp.log")
        procs.append(p_rsp)
        # 2. ros_gz_bridge
        p_br = _spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge",
                             "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log")
        procs.append(p_br)
        # 3. spawn alpha at safe bare-sand viewpoint
        p_sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create",
                             "-world", "thar_desert", "-file", str(urdf_path),
                             "-name", "alpha", "-x", str(x), "-y", str(y), "-z", str(spawn_z)], out_dir / "spawn.log")
        p_sp.wait(timeout=20)
        # 4. Nominal spawn-frame static TF (NO dynamic GT feedback!)
        if full_loc:
            p_loc = _spawn_owned(["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
                                  "bot_name:=alpha", "use_sim_time:=true", "enable_timing_diagnostics:=true"], out_dir / "loc.log")
            procs.append(p_loc)
        else:
            # Nominal mission spawn transform: map -> base_footprint (0 GT!)
            # Uses nominal spawn (x, y, 0.0) so ugv_obstacle evaluates DEM at the correct XY region
            # and relies on its own median dem_offset just like production!
            p_tf = _spawn_owned(["ros2", "run", "tf2_ros", "static_transform_publisher",
                                 "--x", str(x), "--y", str(y), "--z", "0.0",
                                 "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
                                 "--frame-id", "map", "--child-frame-id", "base_footprint",
                                 "--ros-args", "-p", "use_sim_time:=true"], out_dir / "static_tf.log")
            procs.append(p_tf)
        # 5. Production ugv_obstacle_node with exact obstacle.yaml + synthetic_dem.bin
        p_obs = _spawn_owned(["ros2", "run", "ugv_obstacle", "obstacle_node",
                              "--ros-args", "-r", "__node:=ugv_obstacle_node",
                              "--params-file", str(OBS_YAML),
                              "-p", "use_sim_time:=true",
                              "-p", f"dem_path:={DEM_BIN}"], out_dir / "obstacle_node.log")
        procs.append(p_obs)

        # Wait for Alpha to spawn & settle stationary in Gazebo
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < (12.0 if full_loc else 6.0):
            time.sleep(0.25)
            with obs.lock:
                if len(obs.samples) >= 30:
                    recent = obs.samples[-10:]
                    dz = abs(recent[-1]["z"] - recent[0]["z"])
                    dxy = math.hypot(recent[-1]["x"] - recent[0]["x"], recent[-1]["y"] - recent[0]["y"])
                    if dz < 0.005 and dxy < 0.005 and (time.monotonic() - t_wait) >= (8.0 if full_loc else 3.5):
                        break

        # Capture runtime params at N0
        if full_loc:
            for node_nm in ("/ugv_obstacle_node", "/factor_graph_fuser", "/trn_node", "/dem_builder_node"):
                r = subprocess.run(["ros2", "param", "dump", node_nm], capture_output=True, text=True, timeout=6)
                if r.returncode == 0 and r.stdout.strip():
                    runtime_params_dump[node_nm] = r.stdout
                    (out_dir / f"param_dump_{node_nm.strip('/')}.yaml").write_text(r.stdout)

        # Record synchronized topics
        rec = AuditRecorder(out_dir)
        t_rec = time.monotonic()
        next_rss = t_rec
        while time.monotonic() - t_rec < capture_s:
            rclpy.spin_once(rec, timeout_sec=0.05)
            now = time.monotonic()
            if now >= next_rss:
                next_rss = now + 1.0
                rss_samples.append({
                    "t_s": round(now - t_rec, 2),
                    "obstacle_node_rss_mb": _rss_mb(p_obs.pid),
                    "bridge_rss_mb": _rss_mb(p_br.pid),
                    "rsp_rss_mb": _rss_mb(p_rsp.pid),
                })

        # Save raw numpy snapshots for exact visual & offline comparison
        if rec.scan_pts_last is not None:
            np.save(out_dir / "scan_points_last.npy", rec.scan_pts_last)
        if rec.obs_pts_last is not None:
            np.save(out_dir / "scan_obstacles_last.npy", rec.obs_pts_last)
        if rec.grid_arrays_last is not None:
            np.savez_compressed(out_dir / "obstacle_grid_last.npz", **rec.grid_arrays_last)
        if rec.costmap_arr_last is not None:
            np.save(out_dir / "obstacle_costmap_last.npy", rec.costmap_arr_last)
        (out_dir / "sync_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rec.sync_log))

        with obs.lock:
            settled = dict(obs.samples[-1]) if obs.samples else None
        obs_summary = obs.summary()

        summary = {
            "viewpoint": vp,
            "full_localization_stack": full_loc,
            "spawn_requested": {"x": x, "y": y, "z": spawn_z, "dem_z_m": round(dem_z, 4)},
            "settled_source_pose": settled,
            "source_pose_summary": obs_summary,
            "message_counts": dict(rec.counts),
            "rates": {k: _rate_stats(v) for k, v in rec.stamps_ns.items()},
            "frames": {k: sorted(v) for k, v in rec.frames.items()},
            "tf_dynamic_parents": {k: sorted(v) for k, v in rec.tf_edges.items()},
            "tf_static_parents": {k: sorted(v) for k, v in rec.tf_static_edges.items()},
            "tf_static_transforms": rec.tf_static_transforms,
            "scan_points_last_meta": rec.scan_meta_last,
            "scan_obstacles_last_meta": rec.obs_meta_last,
            "scan_points_last_stamp_ns": rec.scan_pts_stamp_ns,
            "scan_obstacles_last_stamp_ns": rec.obs_pts_stamp_ns,
            "grid_last": rec.grid_last,
            "costmap_last": rec.costmap_last,
            "imu_last": rec.imu_last,
            "trn_quality_count": len(rec.trn_quality_vals),
            "trn_quality_last": round(rec.trn_quality_vals[-1], 4) if rec.trn_quality_vals else None,
            "runtime_param_dumps_saved": sorted(runtime_params_dump.keys()),
            "rss_samples": rss_samples,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        rec.destroy_node()
        sp_n = summary["scan_points_last_meta"]["finite_points"] if summary["scan_points_last_meta"] else 0
        ob_n = summary["scan_obstacles_last_meta"]["finite_points"] if summary["scan_obstacles_last_meta"] else 0
        print(f"  DONE {vp_id}: settled=({settled['x']:.2f},{settled['y']:.2f},{settled['z']:.2f}) "
              f"scan_pts={sp_n} obs_pts={ob_n} msgs={rec.counts} gz_samples={obs_summary['samples']}", flush=True)
        return summary
    finally:
        obs.stop()
        _stop_owned(procs)
        rem = _despawn_alpha()
        print(f"  CLEANUP {vp_id}: remove={rem}", flush=True)
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-s", type=float, default=6.0)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = _load_dem()
    recon = json.loads(RECON_JSON.read_text())

    # Assemble N0..N7 (N0 = production spawn (0, 0) bare sand reference with full localization stack!)
    viewpoints = [
        {
            "id": "N0_bare_sand",
            "description": "Production spawn bare-sand reference (full localization + obstacle stack)",
            "available": True, "x": 0.0, "y": 0.0, "sand_z": round(_dem_at(dem, 0.0, 0.0), 2),
            "slope_deg": 6.24, "nearby_cats_3p5_to_16m": {},
        }
    ]
    for vp in recon["candidate_viewpoints"]:
        if vp["id"] == "N0_bare_sand":
            continue
        viewpoints.append(vp)

    if args.only:
        viewpoints = [v for v in viewpoints if v["id"] in args.only]

    rclpy.init()
    results = []
    try:
        for vp in viewpoints:
            if not vp.get("available"):
                results.append({"viewpoint": vp, "skipped": True})
                continue
            full_loc = (vp["id"] == "N0_bare_sand")
            results.append(run_viewpoint(vp, dem, capture_s=args.capture_s, full_loc=full_loc))
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    (OUT_ROOT / "perception_audit_index.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL VIEWPOINTS COMPLETE: {len(results)} saved to {OUT_ROOT / 'perception_audit_index.json'}")


if __name__ == "__main__":
    main()
