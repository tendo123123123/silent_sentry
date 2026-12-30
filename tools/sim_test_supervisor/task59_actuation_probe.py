#!/usr/bin/env python3
"""Task 59 P3/P4: Live actuation pipeline probe & post-fix verification.

Captures ALL 5 pipeline stages cleanly:
  1. /{bot}/cmd_vel published
  2. /{bot}/forward_velocity_controller/commands received
  3. [EMCON_DIAG] counters (act state, valid_writes, skipped_invalid_pub,
     failed_publish, nonfinite_cmd_rejected, actual_vel_clamps, has_conn & readv
     for ALL 4 commanded joints fl/fr/bl/br)
  4. Optional --gz-echo (OFF by default so HasConnections() reflects Gazebo ONLY!)
  5. /{bot}/joint_states wheel/steering velocities & positions + real Pose GT path

If any robot fails to move (bl/br/steer), automatically runs a fresh-process
`gz topic -i` and `gz topic -p` check to separate EMCON publisher bugs from
Gazebo JointController plugin bugs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _spawn_owned, _start_clock_bridge  # noqa: E402
import task51_fleet_runner as t51  # noqa: E402

OUT_ROOT = REPO / "docs/validation/task59_actuation_integrity_and_mobility"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
REGION_DEF = REPO / "docs/validation/task54_sustained_patrol_and_full_map/region_definition.json"

EMCON_DIAG_V2_RE = re.compile(
    r"\[EMCON_DIAG\] bot=(\S+) act=(\S+) (?:pnode_rv=(\d+) )?cycles=(\d+) sim_s=([-\d.]+) healthy=(\d+) ever_valid=(\d+) "
    r"gz_msgs=(\d+) rej=(\d+) "
    r"bl\(raw=([-\d.]+) out=([-\d.]+) vel=([-\d.]+) ok=(\d+) inv=(\d+) fail=(\d+) nf=(\d+) "
    r"clp=(\d+) nz_c=(\d+) nz_p=(\d+) has_conn=(\d+) readv=(\d+) rsn=(\S+)\) "
    r"br\(raw=([-\d.]+) out=([-\d.]+) vel=([-\d.]+) ok=(\d+) inv=(\d+) fail=(\d+) nf=(\d+) "
    r"clp=(\d+) nz_c=(\d+) nz_p=(\d+) has_conn=(\d+) readv=(\d+) rsn=(\S+)\) "
    r"steer\(fl=([-\d.]+) hc=(\d+) rv=(\d+) fr=([-\d.]+) hc=(\d+) rv=(\d+)\)"
)


def _despawn_bot(bot: str) -> bool:
    for _ in range(3):
        try:
            r = subprocess.run(
                [
                    "gz", "service", "-s", "/world/thar_desert/remove",
                    "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
                    "--timeout", "4000", "--req", f'name: "{bot}" type: MODEL',
                ],
                capture_output=True, text=True, timeout=8,
            )
            if "data: true" in (r.stdout + r.stderr):
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _spawn_light_bot(out_dir: Path, bot: str, dem: np.ndarray, sx: float, sy: float, yaw: float = 0.0) -> dict[str, subprocess.Popen]:
    bdir = out_dir / bot
    bdir.mkdir(parents=True, exist_ok=True)
    spawn_z = round(t51._dem_at(dem, sx, sy) + 0.75, 3)

    parsed = yaml.safe_load(t51.BRIDGE_TMPL.read_text().replace("{bot_name}", bot)) or []
    parsed = [e for e in parsed if e.get("ros_topic_name") != "/clock"]
    bridge_cfg = bdir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(yaml.safe_dump(parsed))

    urdf_xml = subprocess.check_output(["xacro", str(t51.URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = bdir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = bdir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({f"/{bot}/robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))

    owned: dict[str, subprocess.Popen] = {}
    owned["rsp"] = _spawn_owned([
        "ros2", "run", "robot_state_publisher", "robot_state_publisher",
        "--ros-args", "-r", f"__ns:=/{bot}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
        "--params-file", str(ry),
    ], bdir / "rsp.log")
    owned["bridge"] = _spawn_owned([
        "ros2", "run", "ros_gz_bridge", "parameter_bridge",
        "--ros-args", "-r", f"__ns:=/{bot}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
        "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true",
    ], bdir / "bridge.log")

    sp_log = ""
    rc = -999
    for attempt in range(4):
        sp = _spawn_owned([
            "ros2", "run", "ros_gz_sim", "create",
            "-world", "thar_desert", "-file", str(up),
            "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z), "-Y", str(yaw),
        ], bdir / "spawn.log")
        try:
            rc = sp.wait(timeout=45.0)
        except subprocess.TimeoutExpired:
            cleanup_owned_group(sp.pid, sp)
            rc = -999
        cleanup_owned_group(sp.pid, sp)
        sp_log = (bdir / "spawn.log").read_text(errors="replace")
        if rc == 0 and "Entity creation successful" in sp_log:
            break
        if attempt < 3:
            _despawn_bot(bot)
            time.sleep(2.0)
    if not (rc == 0 and "Entity creation successful" in sp_log):
        for k in reversed(list(owned.keys())):
            cleanup_owned_group(owned[k].pid, owned[k])
        raise RuntimeError(f"Spawn {bot} failed rc={rc}")

    owned["controller"] = _spawn_owned([
        "ros2", "launch", "bot_controller", "bot_controller.launch.py",
        "use_sim_time:=True", f"namespace:={bot}", f"bot_name:={bot}",
    ], bdir / "controller.log")
    return owned


def _teardown_owned(owned: dict[str, subprocess.Popen], bot: str) -> bool:
    for k in reversed(list(owned.keys())):
        try:
            cleanup_owned_group(owned[k].pid, owned[k])
        except Exception:
            pass
    return _despawn_bot(bot)


def _parse_emcon_diag(controller_log: Path) -> dict[str, Any]:
    if not controller_log.exists():
        return {}
    txt = controller_log.read_text(errors="replace")
    matches = EMCON_DIAG_V2_RE.findall(txt)
    out: dict[str, Any] = {
        "n_diag_lines": len(matches),
        "n_cmd_lines": txt.count("CMD: linear="),
        "n_readv_logs": txt.count("Re-advertising disconnected topic"),
        "n_act_faults": txt.count("ACTUATION_FAULT on"),
        "n_clamp_warns": txt.count("Clamping nonzero cmd"),
        "n_resub": txt.count("Retrying gz-transport subscribe"),
    }
    if matches:
        m = matches[-1]
        out.update({
            "act_last": m[1], "pnode_rv": int(m[2]) if m[2] else 0,
            "cycles": int(m[3]), "healthy": int(m[5]),
            "ever_valid": int(m[6]), "gz_msgs": int(m[7]), "rej": int(m[8]),
            "bl_ok": int(m[12]), "bl_inv": int(m[13]), "bl_fail": int(m[14]),
            "bl_nf": int(m[15]), "bl_clp": int(m[16]), "bl_nz_c": int(m[17]),
            "bl_nz_p": int(m[18]), "bl_hc_last": int(m[19]), "bl_rv": int(m[20]),
            "br_ok": int(m[25]), "br_inv": int(m[26]), "br_fail": int(m[27]),
            "br_nf": int(m[28]), "br_clp": int(m[29]), "br_nz_c": int(m[30]),
            "br_nz_p": int(m[31]), "br_hc_last": int(m[32]), "br_rv": int(m[33]),
            "fl_hc_last": int(m[36]), "fl_rv": int(m[37]),
            "fr_hc_last": int(m[39]), "fr_rv": int(m[40]),
            "bl_hc_max": max(int(x[19]) for x in matches),
            "br_hc_max": max(int(x[32]) for x in matches),
            "fl_hc_max": max(int(x[36]) for x in matches),
            "fr_hc_max": max(int(x[39]) for x in matches),
            "act_states_seen": ",".join(sorted({x[1] for x in matches})),
        })
    return out


def _drive_and_measure(bots: list[str], out_dir: Path, drive_wall_s: float = 10.0) -> dict[str, dict[str, Any]]:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from geometry_msgs.msg import Pose, Twist
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    stats: dict[str, dict[str, Any]] = {}
    for b in bots:
        stats[b] = {
            "fvc_n": 0, "fvc_nz": 0, "fvc_max": 0.0,
            "js_n": 0, "js_bl_max": 0.0, "js_br_max": 0.0, "js_steer_max": 0.0,
            "gt_n": 0, "gt_pts": [],
            "cmd_sent": 0,
            "gz_pub_probe_bl_max": None,
            "gz_topic_info": "",
        }

    rclpy.init()
    node = Node("t59_actuation_probe")
    pubs = {}
    subs = []
    for b in bots:
        pubs[b] = node.create_publisher(Twist, f"/{b}/cmd_vel", 10)

        def _make_fvc(bot):
            def _cb(msg):
                s = stats[bot]
                s["fvc_n"] += 1
                if msg.data:
                    mx = max(abs(float(v)) for v in msg.data if math.isfinite(v))
                    if mx > 1e-3:
                        s["fvc_nz"] += 1
                    s["fvc_max"] = max(s["fvc_max"], mx)
            return _cb

        def _make_js(bot):
            def _cb(msg):
                s = stats[bot]
                s["js_n"] += 1
                idx = {n: i for i, n in enumerate(msg.name)}
                if "base_back_left_wheel_joint" in idx and idx["base_back_left_wheel_joint"] < len(msg.velocity):
                    s["js_bl_max"] = max(s["js_bl_max"], abs(float(msg.velocity[idx["base_back_left_wheel_joint"]])))
                if "base_back_right_wheel_joint" in idx and idx["base_back_right_wheel_joint"] < len(msg.velocity):
                    s["js_br_max"] = max(s["js_br_max"], abs(float(msg.velocity[idx["base_back_right_wheel_joint"]])))
                for sn in ("base_front_left_steering_joint", "base_front_right_steering_joint"):
                    if sn in idx and idx[sn] < len(msg.position):
                        s["js_steer_max"] = max(s["js_steer_max"], abs(float(msg.position[idx[sn]])))
            return _cb

        def _make_gt(bot):
            def _cb(msg):
                s = stats[bot]
                s["gt_n"] += 1
                p = msg.position
                s["gt_pts"].append((float(p.x), float(p.y)))
            return _cb

        subs.append(node.create_subscription(Float64MultiArray, f"/{b}/forward_velocity_controller/commands", _make_fvc(b), 20))
        subs.append(node.create_subscription(JointState, f"/{b}/joint_states", _make_js(b), 20))
        subs.append(node.create_subscription(Pose, f"/{b}/ground_truth/pose", _make_gt(b), 20))

    ex = SingleThreadedExecutor()
    ex.add_node(node)
    stop_flag = threading.Event()
    th = threading.Thread(target=lambda: [ex.spin_once(timeout_sec=0.05) for _ in iter(lambda: not stop_flag.is_set() and rclpy.ok(), False)], daemon=True)
    th.start()

    try:
        t_wait = time.time()
        while time.time() - t_wait < 25.0:
            if all(
                (out_dir / b / "controller.log").exists()
                and "Ackermann Twist Controller started" in (out_dir / b / "controller.log").read_text(errors="replace")
                for b in bots
            ):
                break
            time.sleep(0.25)
        time.sleep(2.5)  # let initial discovery & re-advertise settle

        t0 = time.time()
        while time.time() - t0 < drive_wall_s:
            for b in bots:
                tw = Twist()
                tw.linear.x = 0.35
                tw.angular.z = 0.05
                pubs[b].publish(tw)
                stats[b]["cmd_sent"] += 1
            time.sleep(0.1)

        for _ in range(5):
            for b in bots:
                pubs[b].publish(Twist())
            time.sleep(0.1)
        time.sleep(0.6)

        # If ANY bot failed to spin bl/br or steer, test fresh-process gz topic -i + -p!
        for b in bots:
            s = stats[b]
            if s["js_bl_max"] < 0.2 or s["js_br_max"] < 0.2 or s["js_steer_max"] < 0.08:
                try:
                    info = subprocess.run(
                        ["gz", "topic", "-i", "-t", f"/model/{b}/joint/base_back_left_wheel_joint/cmd_vel"],
                        capture_output=True, text=True, timeout=5,
                    )
                    s["gz_topic_info"] = (info.stdout + info.stderr).strip().replace("\n", " | ")[:300]
                except Exception as e:
                    s["gz_topic_info"] = f"err:{e}"
                before = s["js_bl_max"]
                try:
                    for _ in range(8):
                        subprocess.run(
                            ["gz", "topic", "-t", f"/model/{b}/joint/base_back_left_wheel_joint/cmd_vel",
                             "-m", "gz.msgs.Double", "-p", "data: 2.0"],
                            capture_output=True, timeout=3,
                        )
                        time.sleep(0.15)
                except Exception:
                    pass
                s["gz_pub_probe_bl_max"] = round(s["js_bl_max"] - before, 5)
    finally:
        stop_flag.set()
        th.join(timeout=2.0)
        ex.remove_node(node)
        node.destroy_node()
        rclpy.shutdown()

    res: dict[str, dict[str, Any]] = {}
    for b in bots:
        pts = stats[b].pop("gt_pts")
        path_m = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts))) if len(pts) >= 2 else 0.0
        disp_m = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) if len(pts) >= 2 else 0.0
        r = dict(stats[b])
        r["gt_path_m"] = round(path_m, 4)
        r["gt_disp_m"] = round(disp_m, 4)
        r["fvc_max"] = round(r["fvc_max"], 4)
        r["js_bl_max"] = round(r["js_bl_max"], 5)
        r["js_br_max"] = round(r["js_br_max"], 5)
        r["js_steer_max"] = round(r["js_steer_max"], 5)
        r.update(_parse_emcon_diag(out_dir / b / "controller.log"))
        res[b] = r
    return res


def _classify(r: dict[str, Any]) -> str:
    if r["js_bl_max"] > 0.2 and r["js_br_max"] > 0.2 and r["js_steer_max"] > 0.08 and r["gt_path_m"] > 0.2:
        return "FULL_OK"
    if r["js_bl_max"] < 0.05 and r["js_br_max"] < 0.05:
        return "BOTH_WHEELS_DEAD"
    if r["js_bl_max"] < 0.05:
        return "BL_DEAD"
    if r["js_br_max"] < 0.05:
        return "BR_DEAD"
    if r["js_steer_max"] < 0.08:
        return "STEER_DEAD"
    if r["gt_path_m"] < 0.2:
        return "GT_NO_MOTION"
    return "PARTIAL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-s", type=float, default=10.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--label", default="postfix")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    dem = load_dem_bin(DEM_BIN)
    rd = json.loads(REGION_DEF.read_text())
    spawns = {b: tuple(info["spawn_xy"]) for b, info in rd["regions"].items()}

    run_root = OUT_ROOT / "runs" / f"F_probe_{args.label}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    run_root.mkdir(parents=True, exist_ok=True)
    clk = _start_clock_bridge(run_root)

    cases: list[tuple[str, list[str]]] = [
        ("F4_3bot_norm", ["alpha", "beta", "gamma"]),
        ("F5_3bot_rev", ["gamma", "beta", "alpha"]),
    ]
    for r in range(1, args.rounds + 1):
        cases.append((f"F6_beta_respawn_{r}", ["beta"]))
    for r in range(1, args.rounds + 1):
        cases.append((f"F7_3bot_repeat_{r}", ["alpha", "beta", "gamma"]))

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    if only_set:
        cases = [c for c in cases if c[0] in only_set]

    all_rows: list[dict[str, Any]] = []
    try:
        for cname, bots in cases:
            cdir = run_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            for b in ("alpha", "beta", "gamma"):
                _despawn_bot(b)
            owned_map: dict[str, dict[str, subprocess.Popen]] = {}
            print(f"\n=== [{cname}] spawning {bots} ===", flush=True)
            try:
                for b in bots:
                    sx, sy = spawns[b]
                    owned_map[b] = _spawn_light_bot(cdir, b, dem, sx, sy, 0.0)
                res = _drive_and_measure(bots, cdir, drive_wall_s=args.drive_s)
                for b in bots:
                    v = _classify(res[b])
                    row = {"case": cname, "bot": b, "verdict": v, **res[b]}
                    all_rows.append(row)
                    print(
                        f"  [{v:16s}] {b:5s} js=({row['js_bl_max']:.3f},{row['js_br_max']:.3f}) st={row['js_steer_max']:.3f} "
                        f"path={row['gt_path_m']:.2f}m gt_n={row['gt_n']} "
                        f"hc=({row.get('bl_hc_last','?')},{row.get('br_hc_last','?')},{row.get('fl_hc_last','?')},{row.get('fr_hc_last','?')}) "
                        f"rv=({row.get('bl_rv','?')},{row.get('br_rv','?')},{row.get('fl_rv','?')},{row.get('fr_rv','?')}) "
                        f"pnrv={row.get('pnode_rv','?')} act={row.get('act_last','?')} gz_p={row.get('gz_pub_probe_bl_max')}",
                        flush=True,
                    )
                    if v != "FULL_OK" and row.get("gz_topic_info"):
                        print(f"     gz_info: {row['gz_topic_info']}", flush=True)
            finally:
                for b in reversed(list(owned_map.keys())):
                    if not _teardown_owned(owned_map[b], b):
                        print(f"  WARN: despawn {b} did not return data: true", flush=True)
            time.sleep(0.5 if cname.startswith("F6_") else 1.5)
    finally:
        cleanup_owned_group(clk.pid, clk)
        for b in ("alpha", "beta", "gamma"):
            _despawn_bot(b)

    if all_rows:
        keys = sorted({k for r in all_rows for k in r.keys()})
        with (run_root / "probe_results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)
        (run_root / "probe_results.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    n_ok = sum(1 for r in all_rows if r["verdict"] == "FULL_OK")
    print(f"\nDONE ({args.label}): {n_ok}/{len(all_rows)} FULL_OK. Output: {run_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
