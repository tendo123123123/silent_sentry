#!/usr/bin/env python3
"""Task 56 P4: TRUE Reciprocal Corridor Experiments (A -> B and B -> A on SAME corridor!).

Fixes Task 55 P0.12: for each corridor defined by endpoints A and B (8 m apart),
run 1 spawns at A facing B and drives to B; run 2 spawns at B facing A and drives
back to A over the EXACT same physical terrain corridor!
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

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task56_terrain_mobility_and_sustained_patrol"
RUNS = OUT / "runs"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from sblp_planner.sblp_terrain import load_terrain_costmap  # noqa: E402
from sblp_planner.terrain_features import build_terrain_feature_map, load_dem_bin  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _start_clock_bridge  # noqa: E402
import task51_fleet_runner as t51  # noqa: E402
from task55_p1_capability import _ProbeNode  # noqa: E402


# 6 key high-value corridors (12 true reciprocal A->B & B->A traversals!) incl. P06, P07, P10!
CORRIDORS = [
    ("C01_flat_control", -279.5, -78.5, 1.5708, 8.0),
    ("C02_gentle_7p5", -115.5, -10.5, -1.2068, 8.0),
    ("C03_steep_17p5", -39.5, 109.5, 1.6390, 8.0),
    ("C04_vsteep_P06_22p5", 324.5, -62.5, 1.7414, 8.0),
    ("C05_boundary_P07_25p8", 360.5, 85.5, -1.5869, 8.0),
    ("C06_rough_P10_22p0", 20.5, -62.5, -1.4056, 8.0),
]


def _run_leg(cid: str, leg: str, sx: float, sy: float, gx: float, gy: float, dem, fmap, out_dir: Path, idx: int) -> dict[str, Any]:
    yaw = math.atan2(gy - sy, gx - sx)
    bot = "alpha"
    bdir = out_dir / f"{cid}_{leg}"
    bdir.mkdir(parents=True, exist_ok=True)
    poly = [(-450.0, -150.0), (450.0, -150.0), (450.0, 150.0), (-450.0, 150.0)]
    f0 = fmap.sample_at(sx, sy, yaw)
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot)
    node = _ProbeNode(bot, idx=idx)
    owned = {}
    try:
        obs.start()
        owned = t51._spawn_sblp_robot_stack(
            bdir, bot, dem, seed=5601, session_id=f"p4_{cid}_{leg}",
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
        p0 = obs.latest_sample
        ps = (float(p0["x"]), float(p0["y"])) if p0 else (sx, sy)
        status, dur_s = node.send_goal(gx, gy, yaw, timeout_sim_s=45.0)
        p1 = obs.latest_sample
        pe = (float(p1["x"]), float(p1["y"])) if p1 else ps
        ux, uy = math.cos(yaw), math.sin(yaw)
        dx, dy = pe[0] - ps[0], pe[1] - ps[1]
        along = dx * ux + dy * uy
        lat = abs(-dx * uy + dy * ux)
        err_goal = math.hypot(gx - pe[0], gy - pe[1])
        mw = float(np.mean(node.wheel_vs)) if node.wheel_vs else 0.0
        wv = mw * 0.175
        av = math.hypot(dx, dy) / max(0.5, dur_s)
        slip = max(0.0, (wv - av) / max(0.05, wv)) if wv > 0.05 else 0.0
        phys_ok = (along >= 5.0) and (err_goal <= 2.5)
        row = {
            "corridor_id": cid, "leg": leg,
            "start_x": round(ps[0], 3), "start_y": round(ps[1], 3),
            "goal_x": round(gx, 3), "goal_y": round(gy, 3),
            "end_x": round(pe[0], 3), "end_y": round(pe[1], 3),
            "long_slope_deg": round(f0["long_slope_deg"], 2) if f0["valid"] else "",
            "detrended_rms_3m": round(f0["roughness_3m"], 5) if f0["valid"] else "",
            "along_track_m": round(along, 3), "lateral_dev_m": round(lat, 3),
            "goal_phys_err_m": round(err_goal, 3), "dur_s": round(dur_s, 2),
            "wheel_v_mps": round(wv, 3), "actual_v_mps": round(av, 3),
            "slip_proxy": round(slip, 3), "status": status,
            "phys_completed": phys_ok,
        }
        print(f"  [{cid}:{leg}] long={row['long_slope_deg']}° rms={row['detrended_rms_3m']} along={along:.2f}m err={err_goal:.2f}m st={status} phys_ok={phys_ok} slip={slip:.2f}", flush=True)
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
    costmap = load_terrain_costmap(str(PGM_PATH), origin_x=-450.0, origin_y=-150.0, resolution=1.0, flip_y=True)
    dem = load_dem_bin(DEM_PATH)
    fmap = build_terrain_feature_map(costmap, dem, lethal_threshold=0.80, detrended_roughness=True)
    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS / f"T56_p4_reciprocal_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)

    rclpy.init()
    clk = None
    rows = []
    try:
        clk = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        for i, (cid, ax, ay, yaw, d) in enumerate(CORRIDORS):
            bx, by = ax + d * math.cos(yaw), ay + d * math.sin(yaw)
            rows.append(_run_leg(cid, "A_to_B", ax, ay, bx, by, dem, fmap, out_dir, i * 2))
            rows.append(_run_leg(cid, "B_to_A", bx, by, ax, ay, dem, fmap, out_dir, i * 2 + 1))
    finally:
        if clk is not None:
            cleanup_owned_group(clk.pid, clk)
        rclpy.shutdown()

    with (OUT / "reciprocal_traversals.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"=== P4 RECIPROCAL DONE: {sum(1 for r in rows if r['phys_completed'])}/{len(rows)} physically completed ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
