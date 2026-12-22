#!/usr/bin/env python3
"""Task 27 P3/P4: Live Group E obstacle runs WITH real Gazebo contact sensor on the obstacle."""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_helpers import evaluate_contact_recorder_health  # noqa: E402
from nav_supervisor import ClosedLoopSupervisor  # noqa: E402
import rclpy  # noqa: E402

ROVER_HALF_L = 0.70
ROVER_HALF_W = 0.40
ROVER_CIRC_R = math.hypot(ROVER_HALF_L, ROVER_HALF_W)


def obstacle_with_contact_sdf(name: str, x: float, y: float, z: float, sx: float, sy: float, sz: float) -> str:
    return (
        f'<sdf version="1.8"><model name="{name}"><static>true</static>'
        f'<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>'
        f'<link name="link">'
        f'<collision name="col"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>'
        f'<visual name="vis"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>'
        f'<material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material></visual>'
        f'<sensor name="contact_sensor" type="contact">'
        f'<always_on>true</always_on><update_rate>50</update_rate>'
        f'<contact><collision>col</collision></contact>'
        f'</sensor></link></model></sdf>'
    )


def spawn_sdf(sdf: str) -> bool:
    req = f'sdf: "{sdf.replace(chr(34), chr(92) + chr(34))}"'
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["E1_box_inline", "E2_wall_blocked"], required=True)
    ap.add_argument("--timeout-s", type=float, default=70.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs = {
        "E1_box_inline": {"name": "t27_obs_box", "x": 5.0, "y": 0.0, "sx": 1.2, "sy": 1.2, "sz": 1.6},
        "E2_wall_blocked": {"name": "t27_obs_wall", "x": 4.5, "y": 0.0, "sx": 0.8, "sy": 6.0, "sz": 1.8},
    }
    obs = specs[args.case]
    topic = f"/world/thar_desert/model/{obs['name']}/link/link/sensor/contact_sensor/contact"
    contact_log = args.out_dir / "contact_events.txt"

    rclpy.init()
    node = ClosedLoopSupervisor(session_id=f"T27_{args.case}")
    rec_proc = None
    try:
        ready = node._wait_ready(require_nav=True, wall_timeout_s=15.0)
        z_ground = node.gt_pose[2] if node.gt_pose else 7.36
        remove_model(obs["name"])
        time.sleep(0.5)
        # Elevate slightly (+0.20 m above base_footprint z) so ground terrain contact doesn't mask alpha hits
        # Note: still blocks 100% of LiDAR & chassis height (0.2..1.8 m above ground!)
        oz = z_ground + obs["sz"] * 0.5 + 0.15
        spawned = spawn_sdf(obstacle_with_contact_sdf(obs["name"], obs["x"], obs["y"], oz, obs["sx"], obs["sy"], obs["sz"]))
        time.sleep(1.0)
        t_rec_start = time.monotonic()
        topic_list = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, check=False).stdout
        topic_advertised = topic in topic_list
        cf = contact_log.open("w", encoding="utf-8")
        rec_proc = subprocess.Popen(
            ["stdbuf", "-oL", "-eL", "gz", "topic", "-e", "-t", topic],
            stdout=cf, stderr=subprocess.STDOUT,
        )
        time.sleep(0.6)
        if ready:
            node.run_goals([(10.0, 0.0)], args.timeout_s, None, args.out_dir)
        time.sleep(0.5)
        rec_proc.send_signal(signal.SIGINT)
        try:
            rec_exit = rec_proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            rec_proc.terminate()
            rec_exit = rec_proc.wait(timeout=3.0)
        rec_dur_s = time.monotonic() - t_rec_start
        cf.flush()
        cf.close()

        min_center_d = None
        closest_gt_xy = None
        if node.traj:
            closest = min(node.traj, key=lambda p: math.hypot(p["gt_x"] - obs["x"], p["gt_y"] - obs["y"]))
            min_center_d = round(math.hypot(closest["gt_x"] - obs["x"], closest["gt_y"] - obs["y"]), 4)
            closest_gt_xy = [closest["gt_x"], closest["gt_y"]]

        raw_txt = contact_log.read_text(errors="replace")
        raw_bytes = contact_log.stat().st_size if contact_log.exists() else 0
        alpha_hits = raw_txt.count("alpha::")
        terrain_hits = raw_txt.count("terrain")
        total_blocks = raw_txt.count("contact {")
        health = evaluate_contact_recorder_health(
            recorder_started=True,
            recorder_exit_code=rec_exit,
            recorder_duration_s=rec_dur_s,
            topic_advertised=topic_advertised,
            raw_bytes=raw_bytes,
            total_contact_blocks=total_blocks,
            alpha_contact_hits=alpha_hits,
        )
        res = {
            "case": args.case,
            "obstacle": obs,
            "obstacle_z_center_m": round(oz, 3),
            "obstacle_spawned": spawned,
            "contact_topic": topic,
            "min_center_dist_m": min_center_d,
            "closest_gt_xy": closest_gt_xy,
            "total_contact_blocks": total_blocks,
            "alpha_contact_hits": alpha_hits,
            "terrain_contact_hits": terrain_hits,
            "alpha_collision_confirmed": alpha_hits > 0,
            "recorder_health": health,
        }
        (args.out_dir / "contact_summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    finally:
        if rec_proc is not None and rec_proc.poll() is None:
            rec_proc.terminate()
        remove_model(obs["name"])
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
