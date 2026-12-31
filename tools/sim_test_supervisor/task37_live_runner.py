#!/usr/bin/env python3
"""Task 37 P2/P4/P5/P6: Hardened stationary Gazebo runner with strict spawn/removal
lifecycle, unique non-overwriting run dirs, entity-ID continuity, XY validation
(tol = 0.25 m justified from Task 35 max settling error 0.1385 m), ALL-group
exact-ns matching, and genuinely independent offline rasterization validation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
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
OUT_ROOT = REPO / "docs/validation/task37_experiment_integrity"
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
    occupancy_confusion_matrix,
    transform_points,
    validate_occupancy_with_metadata,
)
from task37_runner_guards import evaluate_run_validity  # noqa: E402

# Canonical Task 35 viewpoint coordinates
VIEWPOINTS = [
    ("N0_bare_sand", 0.0, 0.0, True),
    ("N1_boulders", 78.0, 86.0, False),
    ("N2_bushes", 74.0, -78.0, False),
    ("N3_trees", 90.0, 58.0, False),
    ("N4_succulents", 42.0, -82.0, False),
    ("N5_yucca_agave", -58.0, 30.0, False),
    ("N6_mixed_veg", 90.0, 46.0, False),
    ("N7_sloped_sand", -2.0, 58.0, False),
]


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


def _pc2_xyz(msg: PointCloud2) -> tuple[np.ndarray, int, int]:
    fmap = {f.name: int(f.offset) for f in msg.fields}
    n = int(msg.width) * int(msg.height)
    step = int(msg.point_step)
    if n == 0 or not all(k in fmap for k in ("x", "y", "z")):
        return np.zeros((0, 3), dtype=np.float32), n, 0
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)[: n * step].reshape(n, step)
    x = buf[:, fmap["x"] : fmap["x"] + 4].copy().view("<f4").ravel()
    y = buf[:, fmap["y"] : fmap["y"] + 4].copy().view("<f4").ravel()
    z = buf[:, fmap["z"] : fmap["z"] + 4].copy().view("<f4").ravel()
    xyz = np.column_stack((x, y, z))
    fin = np.all(np.isfinite(xyz), axis=1)
    return xyz[fin], n, int(np.sum(fin))


def _kill_pg(p: subprocess.Popen, timeout_s: float = 4.0) -> None:
    if p.poll() is not None:
        return
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(os.getpgid(p.pid), sig)
            p.wait(timeout=timeout_s if sig != signal.SIGKILL else 2.0)
            return
        except Exception:
            continue


def _spawn_owned(cmd: list[str], log_path: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)


def _gz_models() -> list[str]:
    r = subprocess.run(["gz", "model", "--list"], capture_output=True, text=True, timeout=10)
    models = []
    in_list = False
    for ln in r.stdout.splitlines():
        if "Available models:" in ln:
            in_list = True
            continue
        if in_list and ln.strip().startswith("-"):
            models.append(ln.strip().lstrip("-").strip())
    return models


def _despawn_and_confirm(name: str = "alpha", timeout_s: float = 12.0) -> tuple[bool, bool, str]:
    """Despawn entity AND confirm `data: true` AND confirm absence from `gz model --list`."""
    t0 = time.monotonic()
    removed_true = False
    last_out = ""
    while time.monotonic() - t0 < timeout_s:
        r = subprocess.run(
            ["gz", "service", "-s", "/world/thar_desert/remove",
             "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
             "--timeout", "4000", "--req", f'name: "{name}" type: MODEL'],
            capture_output=True, text=True, timeout=8,
        )
        last_out = (r.stdout + r.stderr).strip()
        if "data: true" in last_out:
            removed_true = True
            break
        models = _gz_models()
        if name not in models:
            removed_true = True  # already absent cleanly
            break
        time.sleep(0.5)
    time.sleep(0.4)
    absent = (name not in _gz_models())
    return removed_true, absent, last_out


class SyncAllRecorder(Node):
    def __init__(self):
        super().__init__(
            "task37_sync_all_recorder",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        sq = QoSProfile(depth=40, reliability=ReliabilityPolicy.BEST_EFFORT)
        rq = QoSProfile(depth=40, reliability=ReliabilityPolicy.RELIABLE)
        self.topics = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
        self.buckets: dict[int, dict[str, Any]] = {}
        self.stats = {t: {"received": 0, "dup_stamp": 0, "out_of_order": 0, "null_stamp": 0} for t in self.topics}
        self._last_ns: dict[str, int | None] = {t: None for t in self.topics}
        self.create_subscription(PointCloud2, "/scan/points", self._cb_scan, sq)
        self.create_subscription(PointCloud2, "/scan/obstacles", self._cb_obs, rq)
        self.create_subscription(GridMap, "/obstacle/grid", self._cb_grid, rq)
        self.create_subscription(OccupancyGrid, "/obstacle/costmap", self._cb_costmap, rq)
        self.create_subscription(String, "/obstacle/diagnostics", self._cb_diag, rq)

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
        self.buckets.setdefault(ns, {})[name] = payload

    def _cb_scan(self, msg: PointCloud2):
        xyz, tot, fin = _pc2_xyz(msg)
        self._rec("scan_points", _stamp_ns(msg), {"xyz": xyz, "total": tot, "finite": fin})

    def _cb_obs(self, msg: PointCloud2):
        xyz, tot, fin = _pc2_xyz(msg)
        self._rec("scan_obstacles", _stamp_ns(msg), {"xyz": xyz, "total": tot, "finite": fin})

    def _cb_grid(self, msg: GridMap):
        arrs = {}
        for lname, lmsg in zip(msg.layers, msg.data):
            d = np.asarray(lmsg.data, dtype=np.float32)
            rows = int(lmsg.layout.dim[1].size) if len(lmsg.layout.dim) >= 2 else 0
            cols = int(lmsg.layout.dim[0].size) if len(lmsg.layout.dim) >= 1 else 0
            arrs[lname] = d.reshape((rows, cols)) if rows * cols == d.size and rows > 0 and cols > 0 else d
        self._rec("obstacle_grid", _stamp_ns(msg), {
            "layers": list(msg.layers), "res": float(msg.info.resolution),
            "pose_x": float(msg.info.pose.position.x), "pose_y": float(msg.info.pose.position.y),
            "arrays": arrs,
        })

    def _cb_costmap(self, msg: OccupancyGrid):
        d = np.asarray(msg.data, dtype=np.int16)
        h, w = int(msg.info.height), int(msg.info.width)
        self._rec("obstacle_costmap", _stamp_ns(msg), {
            "res": float(msg.info.resolution), "width": w, "height": h,
            "origin_x": float(msg.info.origin.position.x), "origin_y": float(msg.info.origin.position.y),
            "data": d.reshape((h, w)) if h * w == d.size else d,
        })

    def _cb_diag(self, msg: String):
        try:
            obj = json.loads(msg.data)
            self._rec("diagnostics", int(obj["stamp_ns"]) if obj.get("stamp_ns") is not None else None, obj)
        except Exception:
            pass


def _add_cm(dst: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


def run_one(
    order_tag: str,
    label: str,
    x: float,
    y: float,
    full_loc: bool,
    dem: np.ndarray,
    code_commit: str,
    capture_s: float = 4.0,
    xy_tol_m: float = 0.25,
) -> dict[str, Any]:
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{order_tag}_{label}_{ts_tag}"
    out_dir = RUNS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=False)  # NEVER overwrite or append!
    dem_z = _dem_at(dem, x, y)
    spawn_z = round(dem_z + 0.75, 3)
    print(f"\n=== [{exp_id}] req=({x}, {y}, {spawn_z}) full_loc={full_loc} ===", flush=True)

    # Pre-clean & confirm alpha is ABSENT before spawning!
    if "alpha" in _gz_models():
        _despawn_and_confirm("alpha")
    assert "alpha" not in _gz_models(), "alpha still present before spawn!"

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
    spawn_rc: int | None = None
    spawn_ok_logged = False
    spawn_t_wall: float | None = None
    sp_proc: subprocess.Popen | None = None
    removed_true = False
    absent_after = False
    rem_raw = ""
    group_rows: list[dict[str, Any]] = []
    cm_exp_gm = {}
    cm_exp_cm = {}
    cm_gm_cm = {}
    obs_pts_mismatch_groups = 0
    matched_count = 0
    incomplete_count = 0
    settled_sample = None
    init_sample = None
    acq_sample = None
    final_sample = None
    unique_eids: list[int] = []
    conf_sources: dict[str, int] = {}
    conf_vals: list[float] = []
    dem_offs: list[float] = []
    dem_sups: list[int] = []
    distinct_occ_cells: set[tuple[int, int]] = set()
    distinct_free_cells: set[tuple[int, int]] = set()
    last_group_saved = False

    try:
        obs.start()
        procs.append(_spawn_owned(["ros2", "run", "robot_state_publisher", "robot_state_publisher",
                                   "--ros-args", "--params-file", str(rsp_yaml)], out_dir / "rsp.log"))
        procs.append(_spawn_owned(["ros2", "run", "ros_gz_bridge", "parameter_bridge",
                                   "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"], out_dir / "bridge.log"))

        t_sp = time.monotonic()
        sp_proc = _spawn_owned(["ros2", "run", "ros_gz_sim", "create",
                                "-world", "thar_desert", "-file", str(urdf_path),
                                "-name", "alpha", "-x", str(x), "-y", str(y), "-z", str(spawn_z)], out_dir / "spawn.log")
        try:
            spawn_rc = sp_proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            _kill_pg(sp_proc)
            spawn_rc = -999
        spawn_t_wall = round(time.monotonic() - t_sp, 3)
        sp_txt = (out_dir / "spawn.log").read_text(errors="replace")
        spawn_ok_logged = ("Entity creation successful" in sp_txt)
        if spawn_rc != 0 or not spawn_ok_logged:
            print(f"  SPAWN FAILED rc={spawn_rc} ok_logged={spawn_ok_logged}", flush=True)
        else:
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

            # Wait for physical settling (vertical + horizontal)
            t_wait = time.monotonic()
            min_w = 10.0 if full_loc else 3.5
            max_w = 15.0 if full_loc else 7.5
            while time.monotonic() - t_wait < max_w:
                time.sleep(0.25)
                with obs.lock:
                    if len(obs.samples) >= 30 and (time.monotonic() - t_wait) >= min_w:
                        rec10 = obs.samples[-10:]
                        dz = abs(rec10[-1]["z"] - rec10[0]["z"])
                        dxy = math.hypot(rec10[-1]["x"] - rec10[0]["x"], rec10[-1]["y"] - rec10[0]["y"])
                        if dz < 0.005 and dxy < 0.005:
                            break

            rec = SyncAllRecorder()
            t_rec = time.monotonic()
            while time.monotonic() - t_rec < capture_s:
                rclpy.spin_once(rec, timeout_sec=0.04)

            req_keys = ("scan_points", "scan_obstacles", "obstacle_grid", "obstacle_costmap", "diagnostics")
            matched_ns = sorted(ns for ns, d in rec.buckets.items() if all(k in d for k in req_keys))
            incomplete_count = sum(1 for ns, d in rec.buckets.items() if not all(k in d for k in req_keys))
            matched_count = len(matched_ns)

            # Snapshot pose list safely for acquisition association
            with obs.lock:
                pose_list = [dict(s) for s in obs.samples]

            # Evaluate EVERY complete 5-stream acquisition group with our INDEPENDENT rasterizer!
            for gi, ns in enumerate(matched_ns):
                grp = rec.buckets[ns]
                diag = grp["diagnostics"]
                sp_xyz = grp["scan_points"]["xyz"]
                ob_xyz = grp["scan_obstacles"]["xyz"]
                gm_obs = np.flipud(np.fliplr(grp["obstacle_grid"]["arrays"]["obstacle"]))
                gm_occ = np.where(np.isnan(gm_obs), -1, np.nan_to_num(gm_obs, nan=-1.0)).astype(np.int16)
                cm_msg = grp["obstacle_costmap"]
                cm_occ = cm_msg["data"]
                gm_trav = grp["obstacle_grid"]["arrays"]["traversability"]
                gm_ox = grp["obstacle_grid"]["pose_x"] - 0.5 * cm_msg["width"] * cm_msg["res"]
                gm_oy = grp["obstacle_grid"]["pose_y"] - 0.5 * cm_msg["height"] * cm_msg["res"]

                pts_map = transform_points(
                    sp_xyz,
                    float(diag["tf_tx"]), float(diag["tf_ty"]), float(diag["tf_tz"]),
                    float(diag["tf_qx"]), float(diag["tf_qy"]), float(diag["tf_qz"]), float(diag["tf_qw"]),
                )
                ref = classify_and_rasterize_reference(
                    pts_map,
                    sensor_x=float(diag["tf_tx"]),
                    sensor_y=float(diag["tf_ty"]),
                    dem=dem,
                    confidence=float(diag["confidence_used"]),
                    override_dem_offset=float(diag["dem_offset_m"]) if diag["dem_offset_available"] else None,
                    override_dem_offset_avail=bool(diag["dem_offset_available"]),
                )
                res_egm = validate_occupancy_with_metadata(
                    ref["occupancy"], gm_occ,
                    (ref["origin_x"], ref["origin_y"]), (gm_ox, gm_oy),
                    ref["resolution"], grp["obstacle_grid"]["res"],
                )
                res_ecm = validate_occupancy_with_metadata(
                    ref["occupancy"], cm_occ,
                    (ref["origin_x"], ref["origin_y"]), (cm_msg["origin_x"], cm_msg["origin_y"]),
                    ref["resolution"], cm_msg["res"],
                )
                res_gmcm = validate_occupancy_with_metadata(
                    gm_occ, cm_occ,
                    (gm_ox, gm_oy), (cm_msg["origin_x"], cm_msg["origin_y"]),
                    grp["obstacle_grid"]["res"], cm_msg["res"],
                )
                _add_cm(cm_exp_gm, res_egm["confusion"])
                _add_cm(cm_exp_cm, res_ecm["confusion"])
                _add_cm(cm_gm_cm, res_gmcm["confusion"])
                if ref["obstacle_points"] != ob_xyz.shape[0]:
                    obs_pts_mismatch_groups += 1

                # Track confidence & datum metadata
                cs = str(diag["confidence_source"])
                conf_sources[cs] = conf_sources.get(cs, 0) + 1
                conf_vals.append(float(diag["confidence_used"]))
                if diag["dem_offset_available"]:
                    dem_offs.append(float(diag["dem_offset_m"]))
                    dem_sups.append(int(diag["dem_offset_support"]))

                # Track distinct spatial cells (for P5 accounting!)
                for iy, ix in np.argwhere(cm_occ == 100):
                    distinct_occ_cells.add((int(round((cm_msg["origin_x"] + ix * cm_msg["res"]) * 4)), int(round((cm_msg["origin_y"] + iy * cm_msg["res"]) * 4))))
                for iy, ix in np.argwhere(cm_occ == 0):
                    distinct_free_cells.add((int(round((cm_msg["origin_x"] + ix * cm_msg["res"]) * 4)), int(round((cm_msg["origin_y"] + iy * cm_msg["res"]) * 4))))

                group_rows.append({
                    "stamp_ns": int(ns),
                    "obs_pts_cloud": int(ob_xyz.shape[0]),
                    "obs_pts_ref": int(ref["obstacle_points"]),
                    "exp_vs_gm_disagree": res_egm["confusion"]["total_disagreements"],
                    "exp_vs_cm_disagree": res_ecm["confusion"]["total_disagreements"],
                    "gm_vs_cm_disagree": res_gmcm["confusion"]["total_disagreements"],
                    "occ_100": int(np.sum(cm_occ == 100)),
                    "free_0": int(np.sum(cm_occ == 0)),
                    "unk_neg1": int(np.sum(cm_occ == -1)),
                    "trav_all_nan": bool(np.all(np.isnan(gm_trav))),
                    "dem_offset_m": float(diag["dem_offset_m"]),
                    "dem_offset_support": int(diag["dem_offset_support"]),
                    "supported_no_ev": int(diag.get("supported_no_evidence_points", 0)),
                    "conf_source": cs,
                    "conf_val": float(diag["confidence_used"]),
                })
                if gi == len(matched_ns) - 1:
                    np.save(out_dir / "last_scan_points.npy", sp_xyz)
                    np.save(out_dir / "last_scan_obstacles.npy", ob_xyz)
                    np.save(out_dir / "last_costmap.npy", cm_occ)
                    np.save(out_dir / "last_ref_occupancy.npy", ref["occupancy"])
                    (out_dir / "last_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
                    last_group_saved = True
                    if pose_list:
                        acq_sample = min(pose_list, key=lambda s: abs(s["stamp_ns"] - ns))
            rec.destroy_node()
    finally:
        if sp_proc is not None:
            _kill_pg(sp_proc)
        obs.stop()
        for p in reversed(procs):
            _kill_pg(p)
        removed_true, absent_after, rem_raw = _despawn_and_confirm("alpha")
        print(f"  CLEANUP {exp_id}: removed_true={removed_true} absent={absent_after}", flush=True)

    with obs.lock:
        if obs.samples:
            init_sample = dict(obs.samples[0])
            settled_sample = dict(obs.samples[min(len(obs.samples) - 1, max(0, len(obs.samples) - 5))])
            final_sample = dict(obs.samples[-1])
            unique_eids = sorted({int(s["entity_id"]) for s in obs.samples})
    obs_sum = obs.summary()

    def _xy(s):
        return [round(float(s["x"]), 6), round(float(s["y"]), 6)] if s is not None else None

    guard_in = {
        "exp_id": exp_id,
        "code_commit": code_commit,
        "requested_xy": [x, y],
        "spawn_returncode": spawn_rc,
        "spawn_success_logged": spawn_ok_logged,
        "settled_xy": _xy(settled_sample),
        "acquisition_xy": _xy(acq_sample),
        "final_xy": _xy(final_sample),
        "xy_tol_m": xy_tol_m,
        "unique_entity_ids": unique_eids,
        "despawn_count": obs_sum["despawn_count"],
        "respawn_count": obs_sum["respawn_count"],
        "matched_group_count": matched_count,
        "dup_src_ns": obs_sum["dup_src_ns"],
        "rev_src_ns": obs_sum["rev_src_ns"],
        "removal_confirmed_true": removed_true,
        "absent_after_removal": absent_after,
    }
    valid, invalid_reasons = evaluate_run_validity(guard_in)
    settled_err = math.hypot(settled_sample["x"] - x, settled_sample["y"] - y) if settled_sample else None
    summary = {
        "exp_id": exp_id,
        "order_tag": order_tag,
        "label": label,
        "full_localization_stack": full_loc,
        "code_commit": code_commit,
        "valid": valid,
        "invalid_reasons": invalid_reasons,
        "requested_xy": [x, y],
        "spawn_z_m": spawn_z,
        "spawn_returncode": spawn_rc,
        "spawn_success_logged": spawn_ok_logged,
        "spawn_elapsed_s": spawn_t_wall,
        "initial_pose": init_sample,
        "settled_pose": settled_sample,
        "acquisition_pose": acq_sample,
        "final_pose": final_sample,
        "settled_xy_error_m": round(settled_err, 6) if settled_err is not None else None,
        "xy_tol_m": xy_tol_m,
        "unique_entity_ids": unique_eids,
        "source_pose_summary": obs_sum,
        "removal_confirmed_true": removed_true,
        "absent_after_removal": absent_after,
        "removal_raw": rem_raw,
        "matched_group_count": matched_count,
        "incomplete_group_count": incomplete_count,
        "obs_pts_mismatch_groups": obs_pts_mismatch_groups,
        "confusion_exp_vs_gridmap": cm_exp_gm,
        "confusion_exp_vs_costmap": cm_exp_cm,
        "confusion_gridmap_vs_costmap": cm_gm_cm,
        "distinct_occupied_cells": len(distinct_occ_cells),
        "distinct_free_cells": len(distinct_free_cells),
        "confidence_sources": conf_sources,
        "confidence_last": conf_vals[-1] if conf_vals else None,
        "dem_offset_median_m": round(float(np.median(dem_offs)), 6) if dem_offs else None,
        "dem_offset_support_median": int(np.median(dem_sups)) if dem_sups else None,
        "last_group_saved": last_group_saved,
        "group_count_evaluated": len(group_rows),
        "groups": group_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"  RESULT {exp_id}: VALID={valid} ({invalid_reasons}) err={summary['settled_xy_error_m']}m "
        f"eids={unique_eids} groups={matched_count} (incomp={incomplete_count}) "
        f"disagree_egm={cm_exp_gm.get('total_disagreements')} disagree_ecm={cm_exp_cm.get('total_disagreements')} "
        f"disagree_gmcm={cm_gm_cm.get('total_disagreements')}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-s", type=float, default=3.5)
    ap.add_argument("--orders", nargs="+", default=["orderA_fwd", "orderB_rev"])
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    all_results = []
    rclpy.init()
    try:
        if "orderA_fwd" in args.orders:
            for lbl, x, y, floc in VIEWPOINTS:
                all_results.append(run_one("orderA_fwd", lbl, x, y, floc, dem, commit, capture_s=args.capture_s))
            # Separate N7 full-localization diagnostic (inconclusive if map origin mismatch!)
            all_results.append(run_one("orderA_fwd", "N7_sloped_sand_full_loc", -2.0, 58.0, True, dem, commit, capture_s=args.capture_s))
        if "orderB_rev" in args.orders:
            for lbl, x, y, floc in reversed(VIEWPOINTS):
                all_results.append(run_one("orderB_rev", lbl, x, y, floc, dem, commit, capture_s=args.capture_s))
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    (OUT_ROOT / "campaign_index.json").write_text(json.dumps(all_results, indent=2) + "\n")
    n_val = sum(1 for r in all_results if r["valid"])
    print(f"\nTASK 37 CAMPAIGN COMPLETE: {n_val}/{len(all_results)} runs VALID!")


if __name__ == "__main__":
    main()
