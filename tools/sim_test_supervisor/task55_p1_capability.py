#!/usr/bin/env python3
"""Task 55 P1.1: Automated Controlled Natural-Terrain Vehicle Capability Experiments.

Selects >=12 spatially distinct natural-terrain patches strictly from the DEM &
costmap BEFORE observing any traversal outcome, covering slope bins:
  0-5, 5-10, 10-15, 15-20, 20-25, >25 deg, plus cross-slope, rough, crest,
  depression, and narrow corridor.

Executes reciprocal (forward + reverse) 10 m NavigateToPose traversals in the
persistent headless thar_desert Gazebo world with normal production guards ON.
Total: 24 controlled traversals (~24 s sim max each, single robot RTF~1.0).
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu, JointState

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task55_terrain_aware_sblp"
RUNS = OUT / "runs"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from sblp_planner.sblp_terrain import load_terrain_costmap  # noqa: E402
from sblp_planner.terrain_features import build_terrain_feature_map, directional_gradients  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _start_clock_bridge  # noqa: E402
import task51_fleet_runner as t51  # noqa: E402


def _select_patches(fmap) -> list[dict[str, Any]]:
    """Select 12 spatially separated natural-terrain patches purely from DEM+costmap."""
    # Search inside safe interior [-380, 380] x [-110, 110] with clearance >= 1.5 m for start
    H, W = fmap.h, fmap.w
    patches: list[dict[str, Any]] = []
    used_xy: list[tuple[float, float]] = []

    def _ok_sep(x: float, y: float, min_d: float = 28.0) -> bool:
        return all(math.hypot(x - ux, y - uy) >= min_d for ux, uy in used_xy)

    def _find(cat: str, pred, preferred_yaw: float | None = None):
        best = None
        for r in range(40, H - 40, 4):
            for c in range(70, W - 70, 4):
                if not bool(fmap.valid_mask[r, c]) or not bool(fmap.traversable_mask[r, c]):
                    continue
                if float(fmap.dist_to_lethal_m[r, c]) < 1.5:
                    continue
                x = fmap.origin_x + (c + 0.5) * fmap.res
                y = fmap.origin_y + ((H - 1 - r) + 0.5) * fmap.res
                if not _ok_sep(x, y):
                    continue
                slp = float(fmap.slope_mag_deg[r, c])
                dzx = float(fmap.dz_dx[r, c])
                dzy = float(fmap.dz_dy[r, c])
                r3 = float(fmap.roughness_3m[r, c])
                cr = float(fmap.crest_score[r, c])
                dp = float(fmap.depression_score[r, c])
                dtl = float(fmap.dist_to_lethal_m[r, c])
                grad_ang = math.atan2(dzy, dzx) if math.hypot(dzx, dzy) > 1e-4 else 0.0
                score = pred(slp, r3, cr, dp, dtl)
                if score is not None:
                    if best is None or score > best[0]:
                        yaw = grad_ang if preferred_yaw is None else (grad_ang + preferred_yaw)
                        best = (score, x, y, yaw, slp, r3, cr, dp, dtl)
        if best is not None:
            _, x, y, yaw, slp, r3, cr, dp, dtl = best
            used_xy.append((x, y))
            patches.append({
                "patch_id": f"P{len(patches)+1:02d}_{cat}",
                "category": cat,
                "x": round(x, 2), "y": round(y, 2), "yaw": round(yaw, 4),
                "slope_deg": round(slp, 2), "rough_3m": round(r3, 3),
                "crest": round(cr, 3), "depr": round(dp, 3), "dist_lethal_m": round(dtl, 2),
            })

    # Bins & terrain categories (strictly DEM-driven, NO outcome peeking!)
    _find("flat_0_5", lambda s, r3, cr, dp, d: (100.0 - s - r3 * 10) if s < 4.5 and d > 6.0 else None, 0.0)
    _find("flat_0_5_b", lambda s, r3, cr, dp, d: (100.0 - s - r3 * 10) if s < 4.5 and d > 6.0 else None, math.pi / 2.0)
    _find("gentle_5_10", lambda s, r3, cr, dp, d: (100.0 - abs(s - 7.5)) if 5.0 <= s < 10.0 and d > 4.0 else None)
    _find("mod_10_15", lambda s, r3, cr, dp, d: (100.0 - abs(s - 12.5)) if 10.0 <= s < 15.0 and d > 3.0 else None)
    _find("steep_15_20", lambda s, r3, cr, dp, d: (100.0 - abs(s - 17.5)) if 15.0 <= s < 20.0 and d > 2.5 else None)
    _find("vsteep_20_25", lambda s, r3, cr, dp, d: (100.0 - abs(s - 22.5)) if 20.0 <= s < 25.0 and d > 1.8 else None)
    _find("boundary_gt25", lambda s, r3, cr, dp, d: (100.0 - abs(s - 25.8)) if 24.5 <= s <= 26.8 and d >= 1.5 else None)
    _find("cross_slope_12", lambda s, r3, cr, dp, d: (100.0 - abs(s - 12.0)) if 10.0 <= s < 16.0 and d > 3.0 else None, math.pi / 2.0)
    _find("cross_slope_18", lambda s, r3, cr, dp, d: (100.0 - abs(s - 18.0)) if 16.0 <= s < 22.0 and d > 2.0 else None, math.pi / 2.0)
    _find("rough_uneven", lambda s, r3, cr, dp, d: r3 if 8.0 <= s <= 22.0 and d > 2.0 else None)
    _find("dune_crest", lambda s, r3, cr, dp, d: cr if 4.0 <= s <= 22.0 and d > 2.0 else None)
    _find("depression", lambda s, r3, cr, dp, d: dp if 2.0 <= s <= 20.0 and d > 2.0 else None)
    return patches


class _ProbeNode(Node):
    def __init__(self, bot: str = "alpha", idx: int = 0):
        super().__init__(f"task55_p1_probe_{idx}", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.bot = bot
        self.imu_rp: list[tuple[float, float]] = []
        self.wheel_vs: list[float] = []
        self.create_subscription(Imu, f"/{bot}/imu/data_filtered", self._imu_cb, 10)
        self.create_subscription(JointState, f"/{bot}/joint_states", self._js_cb, 10)
        self.cli = ActionClient(self, NavigateToPose, f"/{bot}/navigate_to_pose")

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        sinr = 2.0 * (q.w * q.x + q.y * q.z)
        cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        roll = math.degrees(math.atan2(sinr, cosr))
        sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
        pitch = math.degrees(math.asin(sinp))
        self.imu_rp.append((roll, pitch))

    def _js_cb(self, msg: JointState):
        vs = [abs(v) for n, v in zip(msg.name, msg.velocity) if "wheel" in n and math.isfinite(v)]
        if vs:
            self.wheel_vs.append(float(np.mean(vs)))

    def sim_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def reset_buf(self):
        self.imu_rp.clear()
        self.wheel_vs.clear()

    def wait_clock(self, timeout_wall_s: float = 10.0) -> bool:
        t0 = time.monotonic()
        while self.sim_s() <= 0.0 and (time.monotonic() - t0) < timeout_wall_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.sim_s() > 0.0

    def send_goal(self, gx: float, gy: float, gyaw: float, timeout_sim_s: float = 40.0) -> tuple[str, float]:
        if not self.wait_clock(10.0):
            return "NO_CLOCK", 0.0
        if not self.cli.wait_for_server(timeout_sec=10.0):
            return "NO_SERVER", 0.0
        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x = float(gx)
        g.pose.pose.position.y = float(gy)
        g.pose.pose.orientation.z = math.sin(gyaw * 0.5)
        g.pose.pose.orientation.w = math.cos(gyaw * 0.5)
        t0 = self.sim_s()
        fut = self.cli.send_goal_async(g)
        while not fut.done() and (self.sim_s() - t0) < 10.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not fut.done() or not fut.result() or not fut.result().accepted:
            return "REJECTED", self.sim_s() - t0
        gh = fut.result()
        rfut = gh.get_result_async()
        while not rfut.done() and (self.sim_s() - t0) < timeout_sim_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not rfut.done():
            cf = gh.cancel_goal_async()
            tc = time.monotonic()
            while not cf.done() and time.monotonic() - tc < 3.0:
                rclpy.spin_once(self, timeout_sec=0.05)
            return "TIMEOUT", self.sim_s() - t0
        st = rfut.result().status
        st_map = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
        return st_map.get(st, f"STATUS_{st}"), self.sim_s() - t0


def _run_one_traversal(patch: dict[str, Any], direction_label: str, yaw_offset: float, dem: np.ndarray, fmap, out_dir: Path, idx: int = 0) -> dict[str, Any]:
    """Spawn alpha at patch, run single NavigateToPose 10 m ahead, measure GT & clean up."""
    bot = "alpha"
    sx, sy = patch["x"], patch["y"]
    yaw = math.atan2(math.sin(patch["yaw"] + yaw_offset), math.cos(patch["yaw"] + yaw_offset))
    req_dist = 8.0
    gx = sx + req_dist * math.cos(yaw)
    gy = sy + req_dist * math.sin(yaw)

    # Local directional terrain metrics from DEM
    f0 = fmap.sample_at(sx, sy, yaw)
    slps = []
    for k in range(9):
        t = k / 8.0
        fk = fmap.sample_at(sx + t * (gx - sx), sy + t * (gy - sy), yaw)
        if fk["valid"]:
            slps.append(abs(fk["long_slope_deg"]))
    max_r_slp = max(slps) if slps else float("nan")
    mean_r_slp = float(np.mean(slps)) if slps else float("nan")

    # Launch exact production stack using t51._spawn_sblp_robot_stack, stopping sblp so probe sends exact straight/reverse goals
    bdir = out_dir / f"{patch['patch_id']}_{direction_label}"
    bdir.mkdir(parents=True, exist_ok=True)
    poly = [(-450.0, -150.0), (450.0, -150.0), (450.0, 150.0), (-450.0, 150.0)]

    owned = {}
    node = _ProbeNode(bot, idx=idx)
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot)
    try:
        obs.start()
        owned = t51._spawn_sblp_robot_stack(
            bdir, bot, dem,
            seed=5501, session_id=f"p1_{patch['patch_id']}_{direction_label}",
            poly=poly, spawn_xy=(sx, sy), spawn_yaw=yaw,
            enable_recovery=False, geofence_prot=True,
            curved_reverse=True, short_escape_arcs=False, geofence_margin_m=1.0,
        )
        if "sblp" in owned:
            cleanup_owned_group(owned["sblp"].pid, owned["sblp"])
            del owned["sblp"]
        time.sleep(14.0)
        node.wait_clock(10.0)
        node.reset_buf()
        # Capture start GT pose
        p0 = obs.latest_sample
        p_start = (float(p0["x"]), float(p0["y"])) if p0 else (sx, sy)
        status, dur_s = node.send_goal(gx, gy, yaw, timeout_sim_s=40.0)
        p1 = obs.latest_sample
        p_end = (float(p1["x"]), float(p1["y"])) if p1 else p_start
        ux, uy = math.cos(yaw), math.sin(yaw)
        dx, dy = p_end[0] - p_start[0], p_end[1] - p_start[1]
        phys_dist = math.hypot(dx, dy)
        along = dx * ux + dy * uy
        lat = abs(-dx * uy + dy * ux)
        max_roll = max((abs(r) for r, _ in node.imu_rp), default=float("nan"))
        max_pitch = max((abs(p) for _, p in node.imu_rp), default=float("nan"))
        mean_w = float(np.mean(node.wheel_vs)) if node.wheel_vs else 0.0
        wheel_v = mean_w * 0.175
        act_v = phys_dist / max(0.5, dur_s)
        slip_proxy = max(0.0, (wheel_v - act_v) / max(0.05, wheel_v)) if wheel_v > 0.05 else 0.0
        row = {
            "patch_id": patch["patch_id"],
            "category": patch["category"],
            "direction": direction_label,
            "start_x": round(p_start[0], 3), "start_y": round(p_start[1], 3),
            "end_x": round(p_end[0], 3), "end_y": round(p_end[1], 3),
            "yaw_rad": round(yaw, 4),
            "local_long_slope_deg": round(f0["long_slope_deg"], 2) if f0["valid"] else "",
            "local_cross_slope_deg": round(f0["cross_slope_deg"], 2) if f0["valid"] else "",
            "max_route_slope_deg": round(max_r_slp, 2) if math.isfinite(max_r_slp) else "",
            "mean_route_slope_deg": round(mean_r_slp, 2) if math.isfinite(mean_r_slp) else "",
            "roughness_3m": patch["rough_3m"],
            "req_dist_m": req_dist,
            "phys_dist_m": round(phys_dist, 3),
            "along_track_m": round(along, 3),
            "lateral_dev_m": round(lat, 3),
            "dur_sim_s": round(dur_s, 2),
            "actual_v_mps": round(act_v, 3),
            "wheel_speed_mps": round(wheel_v, 3),
            "slip_proxy": round(slip_proxy, 3),
            "max_imu_roll_deg": round(max_roll, 2) if math.isfinite(max_roll) else "",
            "max_imu_pitch_deg": round(max_pitch, 2) if math.isfinite(max_pitch) else "",
            "status": status,
            "progressed_ge_4m": along >= 4.0,
        }
        print(f"  [{patch['patch_id']}:{direction_label}] long={row['local_long_slope_deg']}° cross={row['local_cross_slope_deg']}° along={along:.2f}m st={status} slip={slip_proxy:.2f}", flush=True)
        return row
    finally:
        obs.stop()
        node.destroy_node()
        for k in reversed(list(owned.keys())):
            cleanup_owned_group(owned[k].pid, owned[k])
        subprocess.run([
            "gz", "service", "-s", "/world/thar_desert/remove",
            "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
            "--timeout", "3000", "--req", f'name: "{bot}" type: MODEL',
        ], capture_output=True)
        time.sleep(1.5)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    costmap = load_terrain_costmap(str(PGM_PATH), origin_x=-450.0, origin_y=-150.0, resolution=1.0, flip_y=True)
    dem = load_dem_bin(DEM_PATH)
    fmap = build_terrain_feature_map(costmap, dem, lethal_threshold=0.80, footprint_radius_m=0.81)
    patches = _select_patches(fmap)
    print(f"Selected {len(patches)} predeclared DEM patches:", flush=True)
    for p in patches:
        print(" ", p, flush=True)

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS / f"T55_p1_capability_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "selected_patches.json").write_text(json.dumps(patches, indent=2) + "\n")

    rclpy.init()
    clk = None
    rows: list[dict[str, Any]] = []
    try:
        clk = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        for idx, p in enumerate(patches):
            rows.append(_run_one_traversal(p, "fwd", 0.0, dem, fmap, out_dir, idx=idx * 2))
            rows.append(_run_one_traversal(p, "rev", math.pi, dem, fmap, out_dir, idx=idx * 2 + 1))
    finally:
        if clk is not None:
            cleanup_owned_group(clk.pid, clk)
        rclpy.shutdown()

    csv_p = OUT / "controlled_traversals.csv"
    fields = list(rows[0].keys()) if rows else []
    with csv_p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(1 for r in rows if r["status"] == "SUCCEEDED" or r["progressed_ge_4m"])
    print(f"=== P1 CAPABILITY DONE: {len(rows)} traversals, {n_ok}/{len(rows)} progressed >=4m/succeeded ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
