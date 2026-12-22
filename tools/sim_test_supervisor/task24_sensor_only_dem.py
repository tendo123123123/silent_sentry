#!/usr/bin/env python3
"""Task 24 P2: Sensor-only live LocalDEM capture & production C++ DEMBuilderCore equivalence.

Captures /scan/points, /imu/data_filtered, /odometry/filtered (ZERO GT!), and live
/elevation_map/local_dem simultaneously on a live robot, exports to SSDM binary using
ONLY sensor/odometry poses, runs `dem_replay_cli`, and computes cell-for-cell numerical
equivalence against the live published LocalDEM grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from silent_sentry_interfaces.msg import LocalDEM

REPO = Path(__file__).resolve().parents[2]
DEM_CLI = REPO / "install" / "ugv_local_dem" / "lib" / "ugv_local_dem" / "dem_replay_cli"


def rpy_from_q(q) -> tuple[float, float, float]:
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    sp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    pitch = math.asin(sp)
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


class SensorOnlyCapture(Node):
    def __init__(self):
        super().__init__("task24_sensor_dem_cap", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.imu_rp = (0.0, 0.0)
        self.imu_ok = False
        self.odom_xyy = None
        self.last_xy = None
        self.odom_travel = 0.0
        self.local_elev = 0.0
        self.scans = []
        self.live_dems = []
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Imu, "/imu/data_filtered", self._imu_cb, be)
        self.create_subscription(Odometry, "/odometry/filtered", self._odom_cb, 20)
        self.create_subscription(PointCloud2, "/scan/points", self._cloud_cb, be)
        self.create_subscription(LocalDEM, "/elevation_map/local_dem", self._dem_cb, 10)

    def _imu_cb(self, m: Imu):
        r, p, _ = rpy_from_q(m.orientation)
        if math.isfinite(r) and math.isfinite(p):
            self.imu_rp = (r, p)
            self.imu_ok = True

    def _odom_cb(self, m: Odometry):
        px, py = float(m.pose.pose.position.x), float(m.pose.pose.position.y)
        _, _, yaw = rpy_from_q(m.pose.pose.orientation)
        self.odom_xyy = (px, py, yaw)
        if self.last_xy is None:
            self.last_xy = (px, py)
            return
        dx, dy = px - self.last_xy[0], py - self.last_xy[1]
        d = math.hypot(dx, dy)
        if math.isfinite(d):
            self.odom_travel += d
            if self.imu_ok:
                ds_s = dx * math.cos(yaw) + dy * math.sin(yaw)
                self.local_elev -= ds_s * math.sin(self.imu_rp[1])
        self.last_xy = (px, py)

    def _cloud_cb(self, m: PointCloud2):
        if self.odom_xyy is None or not self.imu_ok:
            return
        pts = np.array([(x, y, z) for x, y, z in pc2.read_points(m, field_names=("x", "y", "z"), skip_nans=True)], dtype=np.float32)
        if len(pts) < 20:
            return
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.scans.append((st, self.imu_rp[0], self.imu_rp[1], self.odom_xyy[0], self.odom_xyy[1], self.odom_xyy[2], self.odom_travel, self.local_elev, pts))

    def _dem_cb(self, m: LocalDEM):
        arr = np.asarray(m.data, dtype=np.float32).reshape((m.height, m.width)).copy()
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.live_dems.append((st, float(m.origin_x), float(m.origin_y), arr))


def read_grids_bin(path: Path):
    raw = path.read_bytes()
    off = 0
    out = []
    while off < len(raw):
        idx, rows, cols = struct.unpack_from("<iii", raw, off); off += 12
        ox, oy = struct.unpack_from("<dd", raw, off); off += 16
        arr = np.frombuffer(raw, dtype=np.float32, count=rows * cols, offset=off).reshape((rows, cols)).copy()
        off += rows * cols * 4
        out.append((idx, ox, oy, arr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=float, default=18.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = SensorOnlyCapture()
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.duration_s:
        rclpy.spin_once(node, timeout_sec=0.05)
    n_sc = len(node.scans); n_ld = len(node.live_dems)
    node.destroy_node(); rclpy.shutdown()

    if n_sc < 3 or n_ld < 2:
        print(json.dumps({"ok": False, "n_scans": n_sc, "n_live_dems": n_ld}))
        return

    # Write pure sensor-only SSDM binary (ZERO GT!)
    ssdm = args.out_dir / "sensor_only.ssdm"
    with ssdm.open("wb") as f:
        f.write(struct.pack("<IIfff", 0x5353444D, n_sc, 0.6, 0.0, 0.8405))
        for st, r, p, x, y, yaw, tr, el, pts in node.scans:
            f.write(struct.pack("<8d", st, r, p, x, y, yaw, tr, el))
            f.write(struct.pack("<I", pts.shape[0]))
            f.write(pts.tobytes())

    csv_t22 = args.out_dir / "replay_t22.csv"
    grd_t22 = args.out_dir / "replay_t22.grids.bin"
    subprocess.run([str(DEM_CLI), "--in", str(ssdm), "--out-csv", str(csv_t22), "--out-grids", str(grd_t22),
                    "--hmin", "-3.0", "--hmax", "3.0", "--post-gate", "1", "--roll-dist", "10.0",
                    "--max-chunks", "200", "--spawn-elev", "7.2", "--track-prov", "1", "--build-every", "1"], check=True)
    rep_grids = read_grids_bin(grd_t22)
    # Match final live DEM to nearest replay grid by scan timestamp
    live_st, lox, loy, larr = node.live_dems[-1]
    sc_times = np.array([s[0] for s in node.scans])
    best_i = int(np.argmin(np.abs(sc_times - live_st)))
    rep = next((g for g in rep_grids if g[0] == best_i), rep_grids[-1])
    both = np.isfinite(larr) & np.isfinite(rep[3])
    diff = np.abs(larr[both] - rep[3][both]) if np.any(both) else np.array([float("nan")])
    union = np.isfinite(larr) | np.isfinite(rep[3])
    res = {
        "ok": True,
        "sensor_only": True,
        "n_scans": n_sc,
        "n_live_dems": n_ld,
        "matched_scan_idx": int(rep[0]),
        "live_valid_cells": int(np.sum(np.isfinite(larr))),
        "replay_valid_cells": int(np.sum(np.isfinite(rep[3]))),
        "mask_iou": round(float(np.sum(both) / max(1, np.sum(union))), 4),
        "mean_abs_diff_m": round(float(np.nanmean(diff)), 5),
        "max_abs_diff_m": round(float(np.nanmax(diff)), 5),
    }
    (args.out_dir / "sensor_only_dem_equiv.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
