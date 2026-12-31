#!/usr/bin/env python3
"""Task 25 Group E: Controlled isolated Gazebo obstacle safety evaluation.

Evaluates the existing APFController + ugv_obstacle pipeline against:
  - E0_control_clear: unobstructed control toward (10, 0)
  - E1_box_inline:    stationary 1.2x1.2x1.4 m box at (5.0, 0.0) directly in path to (10, 0)
  - E2_wall_blocked:  wide 0.8x6.0x1.6 m wall at (4.5, 0.0) blocking forward arcs toward (10, 0)

Uses temporary Gazebo models created via /world/thar_desert/create and ALWAYS removed
in a finally block (preserving thar_desert unchanged!). Measures independent physical
clearance from ground truth pose to exact obstacle AABB, checks for physical collision
(robot circumscribed footprint radius 0.82 m vs box surface / half-extents), oscillation,
sustained stopping, and terminal Nav2 status. Ground truth is strictly evaluation-only.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import ClosedLoopSupervisor  # noqa: E402
import rclpy  # noqa: E402

ROVER_HALF_L = 0.70
ROVER_HALF_W = 0.40
ROVER_CIRC_R = math.hypot(ROVER_HALF_L, ROVER_HALF_W)  # 0.806 m


def box_sdf(name: str, x: float, y: float, z: float, sx: float, sy: float, sz: float) -> str:
    return (
        f'<sdf version="1.8"><model name="{name}"><static>true</static>'
        f'<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>'
        f'<link name="link">'
        f'<collision name="col"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>'
        f'<visual name="vis"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>'
        f'<material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material></visual>'
        f'</link></model></sdf>'
    )


def spawn_box(name: str, x: float, y: float, z: float, sx: float, sy: float, sz: float) -> bool:
    sdf = box_sdf(name, x, y, z, sx, sy, sz).replace('"', '\\"')
    req = f'sdf: "{sdf}"'
    res = subprocess.run(
        ["gz", "service", "-s", "/world/thar_desert/create",
         "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
         "--timeout", "4000", "--req", req],
        capture_output=True, text=True, check=False,
    )
    return "data: true" in res.stdout


def remove_model(name: str):
    subprocess.run(
        ["gz", "service", "-s", "/world/thar_desert/remove",
         "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
         "--timeout", "3000", "--req", f'name: "{name}" type: MODEL'],
        capture_output=True, text=True, check=False,
    )


def aabb_clearance_m(px: float, py: float, bx: float, by: float, sx: float, sy: float) -> float:
    dx = max(abs(px - bx) - sx * 0.5, 0.0)
    dy = max(abs(py - by) - sy * 0.5, 0.0)
    return math.hypot(dx, dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["E0_control_clear", "E1_box_inline", "E2_wall_blocked"], required=True)
    ap.add_argument("--goal", default="10,0")
    ap.add_argument("--timeout-s", type=float, default=65.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gx, gy = map(float, args.goal.split(","))
    obs_specs = {
        "E0_control_clear": None,
        "E1_box_inline": {"name": "t25_obs_box", "x": 5.0, "y": 0.0, "sx": 1.2, "sy": 1.2, "sz": 1.6},
        "E2_wall_blocked": {"name": "t25_obs_wall", "x": 4.5, "y": 0.0, "sx": 0.8, "sy": 6.0, "sz": 1.8},
    }
    obs = obs_specs[args.case]

    rclpy.init()
    node = ClosedLoopSupervisor(session_id=args.case)
    spawned = False
    try:
        # Read spawn ground height from GT before placing static obstacle cleanly on ground!
        ready = node._wait_ready(require_nav=True, wall_timeout_s=15.0)
        z_ground = node.gt_pose[2] if node.gt_pose else 7.36
        if obs is not None and ready:
            oz = z_ground + obs["sz"] * 0.5 - 0.10
            remove_model(obs["name"])
            time.sleep(0.5)
            spawned = spawn_box(obs["name"], obs["x"], obs["y"], oz, obs["sx"], obs["sy"], obs["sz"])
            time.sleep(1.5)  # allow LiDAR/ugv_obstacle to observe obstacle
        node.run_goals([(gx, gy)], args.timeout_s, None, args.out_dir)

        # Compute independent obstacle clearance & collision metrics
        ss_p = args.out_dir / "session_summary.json"
        ss = json.loads(ss_p.read_text())
        min_center_dist = None
        min_surface_clear = None
        collision_flag = False
        if obs is not None and node.traj:
            dists = [aabb_clearance_m(p["gt_x"], p["gt_y"], obs["x"], obs["y"], obs["sx"], obs["sy"]) for p in node.traj]
            min_center_dist = round(min(dists), 4)
            min_surface_clear = round(min(dists) - ROVER_CIRC_R, 4)
            collision_flag = min_surface_clear <= 0.0
        # Detect yaw oscillation proxy (sign flips of angular.z while moving)
        wz_flips = 0
        prev_s = 0
        for e in node.cmd_events:
            if abs(e["wz"]) > 0.05:
                s = 1 if e["wz"] > 0 else -1
                if prev_s != 0 and s != prev_s:
                    wz_flips += 1
                prev_s = s
        obs_report = {
            "case": args.case,
            "obstacle": obs,
            "obstacle_spawned": spawned if obs else None,
            "min_center_to_aabb_m": min_center_dist,
            "min_est_surface_clearance_m": min_surface_clear,
            "rover_circ_radius_m": round(ROVER_CIRC_R, 3),
            "potential_collision_by_circ_radius": collision_flag,
            "cmd_wz_sign_flips": wz_flips,
            "goal_status": ss["goals"][0]["status"] if ss.get("goals") else "NONE",
            "phys_err_m": ss["goals"][0].get("phys_err_m") if ss.get("goals") else None,
            "normal_stop_verified": ss["normal_stop"]["verified_stopped"],
            "authority_violation_count": ss["authority_violation_count"],
        }
        ss["obstacle_safety"] = obs_report
        ss_p.write_text(json.dumps(ss, indent=2) + "\n")
        (args.out_dir / "obstacle_safety.json").write_text(json.dumps(obs_report, indent=2) + "\n")
        print("=== OBSTACLE SAFETY ===")
        print(json.dumps(obs_report, indent=2))
    finally:
        if obs is not None:
            remove_model(obs["name"])
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
