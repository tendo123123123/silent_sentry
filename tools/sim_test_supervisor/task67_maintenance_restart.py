#!/usr/bin/env python3
"""Task 67 — Single explicitly authorized controlled restart of persistent `thar_desert`.

Strict ownership verification before terminating ONLY the project-owned world PGID.
Never touches unrelated Gazebo servers or other users' processes.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment_lifecycle as el
from task38_lifecycle import kill_pg_and_confirm_empty, query_gz_models_strict

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task67_integrated_system_evaluation"
HYG = OUT / "runs/hygiene"
WORLD_PGID_EXPECTED = 375434
WORLD = "thar_desert"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    HYG.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ROS_LOCALHOST_ONLY"] = "1"
    if Path("/tmp/ss_cyclone_fleet3.xml").exists():
        env["CYCLONEDDS_URI"] = "file:///tmp/ss_cyclone_fleet3.xml"

    # 1. Pre-maintenance snapshot
    pre_procs = el.inventory_owned_processes()
    pre_stats = el.check_world_advancing(WORLD, timeout_s=8.0)
    pre_ents = el.inventory_gazebo_entities(el.FLEET_BOTS, world=WORLD, timeout_s=8.0)
    pre_sensors = el.inventory_sensor_publishers(el.FLEET_BOTS, entities=pre_ents)
    pre_ros = el.inventory_ros_graph(env)
    ok_ml, pre_models, pre_ml_rsn = query_gz_models_strict(WORLD, timeout_s=8.0)
    pre_snap = {
        "phase": "pre_maintenance_restart",
        "world_stats": pre_stats,
        "entities": pre_ents,
        "sensors": pre_sensors,
        "ros_graph": pre_ros,
        "model_list_ok": ok_ml,
        "models": pre_models,
        "model_list_reason": pre_ml_rsn,
        "owned_processes": pre_procs,
    }
    el.archive_hygiene_snapshot(HYG / "pre_restart_snapshot.json", pre_snap)

    # Verify exact ownership of WORLD_PGID_EXPECTED before touching anything!
    world_procs = [p for p in pre_procs if p["pgid"] == WORLD_PGID_EXPECTED and p["is_persistent_world"]]
    non_world_in_pg = [p for p in pre_procs if p["pgid"] == WORLD_PGID_EXPECTED and not p["is_persistent_world"]]
    if not world_procs:
        print(f"BLOCKED: expected world PGID {WORLD_PGID_EXPECTED} not verified as persistent thar_desert!", file=sys.stderr)
        return 2
    if non_world_in_pg:
        print(f"BLOCKED: unexpected non-world processes in PGID {WORLD_PGID_EXPECTED}: {non_world_in_pg}", file=sys.stderr)
        return 3
    other_orphans = [p for p in pre_procs if not p["is_persistent_world"]]
    if other_orphans:
        print(f"Cleaning {len(other_orphans)} confirmed orphan project processes before restart...", flush=True)
        orphan_pgs = sorted({p["pgid"] for p in other_orphans if p["pgid"] != os.getpgid(os.getpid())})
        el.terminate_owned_process_groups([(pg, None) for pg in orphan_pgs], protected_pgids={WORLD_PGID_EXPECTED})

    # 2. Terminate ONLY the verified persistent world PGID
    print(f"Terminating verified project world PGID={WORLD_PGID_EXPECTED}...", flush=True)
    ok_kill, rem = kill_pg_and_confirm_empty(WORLD_PGID_EXPECTED, timeout_per_stage_s=4.0)
    print(f"World PGID termination: ok={ok_kill}, remaining={rem}", flush=True)
    if not ok_kill:
        print(f"ERROR: surviving PIDs in PGID {WORLD_PGID_EXPECTED}: {rem}", file=sys.stderr)
        return 4
    time.sleep(2.0)

    # 3. Launch clean persistent headless world
    wlog = OUT / "runs/world_only_t67.log"
    wlog.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        "cd " + str(REPO)
        + " && source /opt/ros/jazzy/setup.bash && source install/setup.bash"
        + " && exec ros2 launch base_station_bringup world_only.launch.xml"
    )
    proc_new = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=open(wlog, "w"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    new_pgid = os.getpgid(proc_new.pid)
    print(f"Launched clean headless thar_desert: leader_pid={proc_new.pid}, pgid={new_pgid}", flush=True)

    # 4. Wait for advancing stats + terrain_with_vegetation
    t0 = time.monotonic()
    post_stats: dict = {"ok": False}
    post_models: list[str] | None = None
    post_ml_ok = False
    while time.monotonic() - t0 < 120.0:
        post_stats = el.check_world_advancing(WORLD, timeout_s=6.0)
        post_ml_ok, post_models, _ = query_gz_models_strict(WORLD, timeout_s=6.0)
        has_terrain = bool(post_ml_ok and post_models and "terrain_with_vegetation" in post_models)
        if post_stats.get("ok") and has_terrain:
            break
        time.sleep(2.0)

    post_ents = el.inventory_gazebo_entities(el.FLEET_BOTS, world=WORLD, timeout_s=8.0)
    post_sensors = el.inventory_sensor_publishers(el.FLEET_BOTS, entities=post_ents)
    post_ros = el.inventory_ros_graph(env)
    post_procs = el.inventory_owned_processes()

    post_snap = {
        "phase": "post_maintenance_restart",
        "new_world_pgid": new_pgid,
        "new_world_leader_pid": proc_new.pid,
        "startup_wait_s": round(time.monotonic() - t0, 2),
        "world_stats": post_stats,
        "model_list_ok": post_ml_ok,
        "models": post_models,
        "terrain_present": bool(post_ml_ok and post_models and "terrain_with_vegetation" in post_models),
        "entities": post_ents,
        "sensors": post_sensors,
        "ros_graph": post_ros,
        "owned_processes": post_procs,
    }
    el.archive_hygiene_snapshot(HYG / "post_restart_snapshot.json", post_snap)

    # Write clean CSV inventories
    proc_rows = []
    for phase, plist in (("pre_restart", pre_procs), ("post_restart", post_procs)):
        for p in plist:
            proc_rows.append({"phase": phase, **p})
    _write_csv(OUT / "process_inventory.csv", proc_rows)

    sens_rows = []
    for phase, smap in (("pre_restart", pre_sensors), ("post_restart", post_sensors)):
        for bot, bdata in smap.items():
            for sk in ("imu", "lidar", "navsat"):
                si = bdata[sk]
                sens_rows.append({
                    "phase": phase, "robot": bot, "entity_state": bdata["entity_state"],
                    "sensor": sk, "topic": si["topic"], "pubs": si["pubs"],
                    "subs": si["subs"], "active_emit": si["active_emit"], "status": si["status"],
                })
    _write_csv(OUT / "sensor_publisher_inventory.csv", sens_rows)

    print(json.dumps({
        "new_pgid": new_pgid,
        "startup_wait_s": post_snap["startup_wait_s"],
        "world_ok": post_stats.get("ok"),
        "sim_s": post_stats.get("sim_s"),
        "rtf": post_stats.get("rtf"),
        "terrain_present": post_snap["terrain_present"],
        "models": post_models,
        "entities": {b: v["state"] for b, v in post_ents.items()},
        "imu_status": {b: v["imu"]["status"] for b, v in post_sensors.items()},
        "lidar_status": {b: v["lidar"]["status"] for b, v in post_sensors.items()},
        "navsat_pubs": {b: v["navsat"]["pubs"] for b, v in post_sensors.items()},
        "ros_nodes": post_ros.get("nodes"),
    }, indent=2), flush=True)
    return 0 if (post_stats.get("ok") and post_snap["terrain_present"] and all(v["state"] == "ABSENT" for v in post_ents.values())) else 5


if __name__ == "__main__":
    raise SystemExit(main())
