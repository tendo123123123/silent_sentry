#!/usr/bin/env python3
"""Task 36 P4/P5: Exact integer-ns synchronized live Gazebo validation of the
single-source `ugv_obstacle_node` across Task 35 viewpoints N0–N7 + N7_full_loc.

Records COMPLETE matched 5-stream acquisition groups keyed strictly by exact
integer-nanosecond `header.stamp`:
  - /scan/points
  - /scan/obstacles
  - /obstacle/grid (6 layers including elevation_prior_aligned & support)
  - /obstacle/costmap (-1 unknown, 0 supported free, 100 occupied)
  - /obstacle/diagnostics (DEM offset, support, confidence source, TF diag)

Also tracks unmatched, duplicate, and out-of-order stamps per stream, verifies
100% pixel-exact agreement between /obstacle/grid and /obstacle/costmap, verifies
traversability is all-NaN, and persists `source_pose_samples.jsonl` locally.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import sys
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
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task36_obstacle_grid_consistency"
RUNS_DIR = OUT_ROOT / "runs"
T35_IDX = REPO / "docs/validation/task35_natural_obstacle_perception_audit/perception_audit_index.json"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
OBS_YAML = REPO / "src/2_ugv_fleet_brain/ugv_obstacle/config/obstacle.yaml"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_GEN = REPO / "src/2_ugv_fleet_brain/fleet_bringup/scripts/generate_bridge_config.py"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402


def _load_dem() -> np.ndarray:
    with DEM_BIN.open("rb") as f:
        cols, rows = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(cols * rows * 4), dtype="<f4").reshape((rows, cols), order="F")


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
    if sec == 0 and nsec == 0:
        return None
    return sec * 1_000_000_000 + nsec


def _pc2_xyz(msg: PointCloud2) -> tuple[np.ndarray, int, int, int]:
    fmap = {f.name: int(f.offset) for f in msg.fields}
    n = int(msg.width) * int(msg.height)
    step = int(msg.point_step)
    if n == 0 or not all(k in fmap for k in ("x", "y", "z")):
        return np.zeros((0, 3), dtype=np.float32), n, 0, step
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)[: n * step].reshape(n, step)
    x = buf[:, fmap["x"] : fmap["x"] + 4].copy().view("<f4").ravel()
    y = buf[:, fmap["y"] : fmap["y"] + 4].copy().view("<f4").ravel()
    z = buf[:, fmap["z"] : fmap["z"] + 4].copy().view("<f4").ravel()
    xyz = np.column_stack((x, y, z))
    fin = np.all(np.isfinite(xyz), axis=1)
    return xyz[fin], n, int(np.sum(fin)), step


def _despawn_alpha() -> str:
    r = subprocess.run(
        ["gz", "service", "-s", "/world/thar_desert/remove",
         "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
         "--timeout", "5000", "--req", 'name: "alpha" type: MODEL'],
        capture_output=True, text=True, timeout=10,
    )
    return (r.stdout + r.stderr).strip()


def _spawn_owned(cmd: list[str], log_path: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)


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


class SyncRecorder(Node):
    def __init__(self):
        super().__init__(
            "task36_sync_recorder",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        sq = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        rq = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        self.topics = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        self.buckets: dict[int, dict[str, Any]] = {}
        self.stats: dict[str, dict[str, int]] = {
            t: {"received": 0, "dup_stamp": 0, "out_of_order": 0, "null_stamp": 0}
            for t in self.topics
        }
        self._last_ns: dict[str, int | None] = {t: None for t in self.topics}

        self.create_subscription(PointCloud2, "/scan/points", self._cb_scan, sq)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
        self.create_subscription(GridMap, "/obstacle/grid", self._cb_grid, rq)
        self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_costmap, rq)
        self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)

    def _record(self, name: str, ns: int | None, payload: Any):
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
        self.buckets.setdefault(ns, {})[name] = payload

    def _cb_scan(self, msg: PointCloud2):
        xyz, tot, fin, step = _pc2_xyz(msg)
        self._record("scan_points", _stamp_ns(msg), {
            "xyz": xyz, "total": tot, "finite": fin, "step": step,
            "frame_id": msg.header.frame_id,
            "fields": [f.name for f in msg.fields],
        })

    def _cb_obs(self, msg: PointCloud2):
        xyz, tot, fin, step = _pc2_xyz(msg)
        self._record("scan_obstacles", _stamp_ns(msg), {
            "xyz": xyz, "total": tot, "finite": fin, "step": step,
            "frame_id": msg.header.frame_id,
            "fields": [f.name for f in msg.fields],
        })

    def _cb_grid(self, msg: GridMap):
        arrs = {}
        for lname, lmsg in zip(msg.layers, msg.data):
            d = np.asarray(lmsg.data, dtype=np.float32)
            rows = int(lmsg.layout.dim[1].size) if len(lmsg.layout.dim) >= 2 else 0
            cols = int(lmsg.layout.dim[0].size) if len(lmsg.layout.dim) >= 1 else 0
            arrs[lname] = d.reshape((rows, cols)) if rows * cols == d.size and rows > 0 and cols > 0 else d
        self._record("obstacle_grid", _stamp_ns(msg), {
            "frame_id": msg.header.frame_id,
            "layers": list(msg.layers),
            "resolution": float(msg.info.resolution),
            "pose_x": float(msg.info.pose.position.x),
            "pose_y": float(msg.info.pose.position.y),
            "arrays": arrs,
        })

    def _cb_costmap(self, msg: OccupancyGrid):
        d = np.asarray(msg.data, dtype=np.int16)
        h, w = int(msg.info.height), int(msg.info.width)
        arr = d.reshape((h, w)) if h * w == d.size else d
        self._record("obstacle_costmap", _stamp_ns(msg), {
            "frame_id": msg.header.frame_id,
            "resolution": float(msg.info.resolution),
            "width": w, "height": h,
            "origin_x": float(msg.info.origin.position.x),
            "origin_y": float(msg.info.origin.position.y),
            "data": arr,
        })

    def _cb_diag(self, msg: String):
        try:
            obj = json.loads(msg.data)
            ns = int(obj["stamp_ns"]) if obj.get("stamp_ns") is not None else None
            self._record("diagnostics", ns, obj)
        except Exception:
            pass


def run_vp(label: str, x: float, y: float, dem: np.ndarray, full_loc: bool, capture_s: float) -> dict[str, Any]:
    dem_z = _dem_at(dem, x, y)
    spawn_z = round(dem_z + 0.75, 3)
    out_dir = RUNS_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [{label}] ({x}, {y}, z={spawn_z}) full_loc={full_loc} ===", flush=True)

    _despawn_alpha()
    time.sleep(1.2)

    bridge_cfg = subprocess.check_output(["python3", str(BRIDGE_GEN), "alpha"], text=True).strip()
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), "bot_name:=alpha"], text=True)
    urdf_path = out_dir / "alpha.urdf"
    urdf_path.write_text(urdf_xml)
    rsp_yaml = out_dir / "rsp_params.yaml"
    rsp_yaml.write_text(yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    procs: list[subprocess.Popen] = []
    obs = StrictGzPoseObserver(
        "/world/thar_desert/dynamic_pose/info", "alpha",
        raw_jsonl_path=out_dir / "source_pose_samples.jsonl",
    )
    obs.start()
    try:
        procs.append(_spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher",
                                   "--ros-args", "--params-file", str(rsp_yaml)], out_dir / "rsp.log"))
        procs.append(_spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge",
                                   "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log"))
        for attempt in range(2):
            sp = _spawn_owned(["ros2", "run", "ros_gz_sim", "create",
                               "-world", "thar_desert", "-file", str(urdf_path),
                               "-name", "alpha", "-x", str(x), "-y", str(y), "-z", str(spawn_z)], out_dir / "spawn.log")
            try:
                sp.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                _stop_owned([sp])
                if attempt == 1:
                    raise
                print(f"  RETRY spawn {label} (attempt {attempt + 2})", flush=True)
                _despawn_alpha()
                time.sleep(1.5)
        if full_loc:
            procs.append(_spawn_owned(["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
                                       "bot_name:=alpha", "use_sim_time:=true", "enable_timing_diagnostics:=true"], out_dir / "loc.log"))
        else:
            procs.append(_spawn_owned(["ros2", "run", "tf2_ros", "static_transform_publisher",
                                       "--x", str(x), "--y", str(y), "--z", "0.0",
                                       "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
                                       "--frame-id", "map", "--child-frame-id", "base_footprint",
                                       "--ros-args", "-p", "use_sim_time:=true"], out_dir / "static_tf.log"))
        procs.append(_spawn_owned(["ros2", "run", "ugv_obstacle", "obstacle_node",
                                   "--ros-args", "-r", "__node:=ugv_obstacle_node",
                                   "--params-file", str(OBS_YAML),
                                   "-p", "use_sim_time:=true",
                                   "-p", f"dem_path:={DEM_BIN}"], out_dir / "obstacle_node.log"))

        t_wait = time.monotonic()
        while time.monotonic() - t_wait < (12.0 if full_loc else 6.0):
            time.sleep(0.25)
            with obs.lock:
                if len(obs.samples) >= 30:
                    rec10 = obs.samples[-10:]
                    if abs(rec10[-1]["z"] - rec10[0]["z"]) < 0.005 and (time.monotonic() - t_wait) >= (8.0 if full_loc else 3.5):
                        break

        rec = SyncRecorder()
        t_rec = time.monotonic()
        while time.monotonic() - t_rec < capture_s:
            rclpy.spin_once(rec, timeout_sec=0.04)

        # Find ALL exact 5-stream matched groups (strict integer ns!)
        req = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        matched_ns = sorted(ns for ns, d in rec.buckets.items() if all(k in d for k in req))
        unmatched_4 = sum(1 for ns, d in rec.buckets.items() if not all(k in d for k in req))
        assert matched_ns, f"No complete 5-stream matched acquisition group for {label}! stats={rec.stats}"
        sel_ns = matched_ns[-1]
        grp = rec.buckets[sel_ns]

        # Verify pixel-exact agreement between GridMap["obstacle"] (180° rotated buffer) and OccupancyGrid!
        gm_obs = np.flipud(np.fliplr(grp["obstacle_grid"]["arrays"]["obstacle"]))
        gm_trav = grp["obstacle_grid"]["arrays"]["traversability"]
        cm_data = grp["obstacle_costmap"]["data"]
        gm_as_occ = np.where(np.isnan(gm_obs), -1, np.nan_to_num(gm_obs, nan=-1.0)).astype(np.int16)
        disagree_cells = int(np.sum(gm_as_occ != cm_data))
        trav_all_nan = bool(np.all(np.isnan(gm_trav)))

        # Check all expected cell values ONLY in {-1, 0, 100}
        uniq_occ = sorted(int(v) for v in np.unique(cm_data))
        assert set(uniq_occ).issubset({-1, 0, 100}), f"Unexpected occupancy values: {uniq_occ}"

        # Save complete matched acquisition payload locally (excluded from Git!)
        np.save(out_dir / "matched_scan_points.npy", grp["scan_points"]["xyz"])
        np.save(out_dir / "matched_scan_obstacles.npy", grp["scan_obstacles"]["xyz"])
        np.savez_compressed(out_dir / "matched_obstacle_grid.npz", **grp["obstacle_grid"]["arrays"])
        np.save(out_dir / "matched_costmap.npy", cm_data)
        (out_dir / "matched_diagnostics.json").write_text(json.dumps(grp["diagnostics"], indent=2) + "\n")

        with obs.lock:
            settled = dict(obs.samples[-1]) if obs.samples else None
        diag = grp["diagnostics"]
        n_occ = int(np.sum(cm_data == 100))
        n_free = int(np.sum(cm_data == 0))
        n_unk = int(np.sum(cm_data == -1))
        summary = {
            "label": label,
            "full_localization_stack": full_loc,
            "spawn_requested": {"x": x, "y": y, "z": spawn_z, "dem_z_m": round(dem_z, 4)},
            "settled_source_pose": settled,
            "matched_stamp_ns": int(sel_ns),
            "matched_group_count": len(matched_ns),
            "unmatched_stamp_count": unmatched_4,
            "stream_stats": rec.stats,
            "scan_fields": grp["scan_points"]["fields"],
            "obs_fields": grp["scan_obstacles"]["fields"],
            "scan_point_step": grp["scan_points"]["step"],
            "obs_point_step": grp["scan_obstacles"]["step"],
            "grid_layers": grp["obstacle_grid"]["layers"],
            "grid_frame": grp["obstacle_grid"]["frame_id"],
            "costmap_frame": grp["obstacle_costmap"]["frame_id"],
            "scan_frame": grp["scan_points"]["frame_id"],
            "obs_frame": grp["scan_obstacles"]["frame_id"],
            "grid_costmap_disagree_cells": disagree_cells,
            "traversability_all_nan": trav_all_nan,
            "costmap_unique_values": uniq_occ,
            "costmap_occupied_100": n_occ,
            "costmap_supported_free_0": n_free,
            "costmap_unknown_neg1": n_unk,
            "costmap_total_cells": int(cm_data.size),
            "diagnostics": diag,
            "source_pose_summary": obs.summary(),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        rec.destroy_node()
        print(
            f"  DONE {label}: matched={len(matched_ns)} sel_ns={sel_ns} | "
            f"obs_pts={diag['obstacle_points']} (in_grid={diag['in_grid_obstacle']}) | "
            f"occ={n_occ} free={n_free} unk={n_unk} | disagree={disagree_cells} | "
            f"dem_off={diag['dem_offset_m']} (n={diag['dem_offset_support']}) | "
            f"trav_nan={trav_all_nan}",
            flush=True,
        )
        return summary
    finally:
        obs.stop()
        _stop_owned(procs)
        rem = _despawn_alpha()
        print(f"  CLEANUP {label}: remove={rem}", flush=True)
        time.sleep(0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-s", type=float, default=5.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = _load_dem()
    t35_idx = json.loads(T35_IDX.read_text())

    jobs = []
    for r in t35_idx:
        vp = r["viewpoint"]
        jobs.append((vp["id"], float(vp["x"]), float(vp["y"]), bool(r["full_localization_stack"])))
    # Separately labeled N7 run with FULL estimated attitude & localization TF (zero GT)!
    jobs.append(("N7_sloped_sand_full_loc", -2.0, 58.0, True))

    rclpy.init()
    results = []
    try:
        for lbl, x, y, floc in jobs:
            s_path = RUNS_DIR / lbl / "summary.json"
            if args.resume and s_path.exists():
                print(f"=== [{lbl}] REUSING existing summary.json ===", flush=True)
                results.append(json.loads(s_path.read_text()))
                continue
            results.append(run_vp(lbl, x, y, dem, floc, capture_s=args.capture_s))
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    (OUT_ROOT / "validation_index.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL {len(results)} TASK 36 LIVE VALIDATIONS COMPLETE!")


if __name__ == "__main__":
    main()
