#!/usr/bin/env python3
"""Task 67 P2 — Short Measurement Acceptance Controls (clean single `beta` + simultaneous 3-robot).

Uses `experiment_lifecycle.py` and `task67_measurement_core.py` for:
  - Preflight & post-trial cleanliness gates (all 11 verdicts)
  - Bounded stable-discovery readiness barrier (publisher count == 1)
  - Full-resolution source-time archiving locally (zero ::2 downsampling)
  - Sampling-rate-independent canonical rest verification
  - Canonical 4-wheel validity (VALID_MOVING / VALID_STATIONARY)
  - Impaired-progress slip classification
  - Same-stamp filtered odometry pose differences during movement
  - Simultaneous 3-robot short-motion stream-integrity control
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment_lifecycle as el
import task67_measurement_core as tm
from task66_measurement_checks import audit_imu_streams_separate, compute_gate_active_physical_distance, imu_payload_fingerprint

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task67_integrated_system_evaluation"
RUNS = OUT / "runs/p2_acceptance"
WORLD = "thar_desert"

CONTROLS = [
    ("C0_stationary",      "stationary",       [(4.0,  0.00,  0.00)],  0),
    ("C1_normal_straight", "straight",         [(5.0,  0.40,  0.00)],  0),
    ("C2_gentle_left",     "gentle_left",      [(5.0,  0.40,  0.15)], +1),
    ("C3_gentle_right",    "gentle_right",     [(5.0,  0.40, -0.15)], -1),
    ("C4_sustained_left",  "sustained_left",   [(6.0,  0.40,  0.22)], +1),
    ("C5_sustained_right", "sustained_right",  [(6.0,  0.40, -0.22)], -1),
    ("C6_reverse",         "reverse",          [(4.0, -0.30,  0.00)],  0),
    ("C7_start_stop",      "start_stop",       [(3.0,  0.40,  0.00), (2.0, 0.00, 0.00), (3.0, 0.40, 0.00)], 0),
]


def _yaw_from_q(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _unwrap(vals: list[float]) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        d = v - out[-1]
        while d > math.pi: d -= 2.0 * math.pi
        while d < -math.pi: d += 2.0 * math.pi
        out.append(out[-1] + d)
    return out


def _gen_urdf_sdf(bot: str, out_dir: Path) -> tuple[Path, Path]:
    urdf = out_dir / f"{bot}.urdf"
    sdf = out_dir / f"{bot}.sdf"
    xacro = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
    r = subprocess.run(["xacro", str(xacro), f"bot_name:={bot}", f"namespace:={bot}"], capture_output=True, text=True, check=True)
    urdf.write_text(r.stdout)
    r2 = subprocess.run(["gz", "sdf", "-p", str(urdf)], capture_output=True, text=True, check=True)
    sdf.write_text(r2.stdout)
    return urdf, sdf


def _spawn_gz(bot: str, sdf: Path, x: float, y: float, z: float) -> str:
    req = f'sdf_filename: "{sdf}" name: "{bot}" pose: {{position: {{x: {x} y: {y} z: {z}}} orientation: {{x: 0 y: 0 z: 0 w: 1}}}}'
    r = subprocess.run(
        ["gz", "service", "-s", f"/world/{WORLD}/create",
         "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
         "--timeout", "8000", "--req", req],
        capture_output=True, text=True, timeout=14.0,
    )
    return (r.stdout + r.stderr).strip()


def _gt_stream(bots: tuple[str, ...], stop_evt: threading.Event, out: dict[str, list[dict]]) -> None:
    proc = subprocess.Popen(
        ["gz", "topic", "-e", "-t", f"/world/{WORLD}/dynamic_pose/info"],
        start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    pgid = os.getpgid(proc.pid)
    try:
        block: list[str] = []
        depth = 0
        for line in proc.stdout:  # type: ignore[union-attr]
            if stop_evt.is_set():
                break
            if not line.strip() and depth == 0 and block:
                txt = "".join(block)
                block = []
                ms = re.search(r"stamp\s*\{[^}]*?sec:\s*(\d+)(?:[^}]*?nsec:\s*(\d+))?", txt, re.S)
                if not ms:
                    continue
                stamp_ns = int(ms.group(1)) * 1_000_000_000 + int(ms.group(2) or 0)
                for b in bots:
                    pm = re.search(rf'pose\s*\{{\s*name:\s*"{re.escape(b)}"\s+id:\s*\d+\s+position\s*\{{(.*?)\}}\s*orientation\s*\{{(.*?)\}}', txt, re.S)
                    if not pm:
                        continue
                    def _f(s: str, k: str, d: float = 0.0) -> float:
                        mm = re.search(rf"\b{k}:\s*([-+0-9.eE]+)", s)
                        return float(mm.group(1)) if mm else d
                    px, py, pz = _f(pm.group(1), "x"), _f(pm.group(1), "y"), _f(pm.group(1), "z")
                    qx, qy, qz, qw = _f(pm.group(2), "x"), _f(pm.group(2), "y"), _f(pm.group(2), "z"), _f(pm.group(2), "w", 1.0)
                    out[b].append({"stamp_ns": stamp_ns, "x": px, "y": py, "z": pz, "yaw": _yaw_from_q(qx, qy, qz, qw), "ori": [qx, qy, qz, qw]})
                continue
            block.append(line)
            depth += line.count("{") - line.count("}")
    finally:
        el.terminate_owned_process_groups([(pgid, proc)], timeout_per_stage_s=1.5)


def _odom_dup_stats(odom_rows: list[dict]) -> dict[str, Any]:
    if not odom_rows:
        return {"n": 0, "distinct": 0, "dups": 0, "dup_groups": 0, "max_pos_diff_m": None, "max_ori_diff_deg": None, "max_twist_diff": None}
    cnt = Counter(r["stamp_ns"] for r in odom_rows)
    by_ts: dict[int, list[dict]] = defaultdict(list)
    for r in odom_rows:
        by_ts[r["stamp_ns"]].append(r)
    d_groups = 0
    max_dp = max_do = max_dt = 0.0
    for grp in by_ts.values():
        if len(grp) < 2:
            continue
        d_groups += 1
        g0 = grp[0]
        for g in grp[1:]:
            dp = math.sqrt((g["x"] - g0["x"]) ** 2 + (g["y"] - g0["y"]) ** 2 + (g["z"] - g0["z"]) ** 2)
            do = abs(math.degrees(_unwrap([g0["yaw"], g["yaw"]])[1] - g0["yaw"]))
            dt = max(abs(g["vx"] - g0["vx"]), abs(g["wz"] - g0["wz"]))
            max_dp = max(max_dp, dp)
            max_do = max(max_do, do)
            max_dt = max(max_dt, dt)
    return {
        "n": len(odom_rows),
        "distinct": len(cnt),
        "dups": len(odom_rows) - len(cnt),
        "dup_groups": d_groups,
        "max_pos_diff_m": round(max_dp, 6),
        "max_ori_diff_deg": round(max_do, 6),
        "max_twist_diff": round(max_dt, 6),
    }


def _dedup_strict(rows: list[dict]) -> list[dict]:
    """Keep strictly ordered unique integer-ns samples for canonical rest check."""
    out: list[dict] = []
    last_ns = -1
    for r in rows:
        ns = int(r["stamp_ns"])
        if ns > last_ns:
            out.append(r)
            last_ns = ns
    return out


def _run_fleet_control(
    trial_id: str,
    kind: str,
    bots_cfg: list[tuple[str, float, float, float]],
    segments: list[tuple[float, float, float]],
    expected_turn_sign: int,
    env: dict[str, str],
    world_pgid: int | None,
    enable_trn: bool = False,
) -> tuple[list[dict], dict]:
    tdir = RUNS / trial_id
    tdir.mkdir(parents=True, exist_ok=True)
    bots = tuple(b[0] for b in bots_cfg)

    # 1. Preflight cleanliness gate (bounded 3-attempt retry on transient Gazebo query UNKNOWN)
    pre: dict[str, Any] = {}
    for _att in range(3):
        pre = el.preflight_environment_check(env, bots=bots, world=WORLD, allow_world_pgid=world_pgid)
        if pre["clean"]:
            break
        only_unknown = (
            pre["failed_checks"] == ["ALL_PREVIOUS_ROBOT_ENTITIES_ABSENT"]
            and all(pre["entities"][b]["state"] == "UNKNOWN" for b in bots)
        )
        if not only_unknown or _att == 2:
            break
        time.sleep(1.5)
    if not pre["clean"]:
        raise RuntimeError(f"[{trial_id}] Preflight cleanliness FAILED: {pre['failed_checks']}")

    owned_pgs: list[tuple[int, subprocess.Popen | None]] = []
    gt_out: dict[str, list[dict]] = {b: [] for b in bots}
    stop_gt = threading.Event()
    gt_thr = threading.Thread(target=_gt_stream, args=(bots, stop_gt, gt_out), daemon=True)
    hyg_row: dict[str, Any] = {
        "trial_id": trial_id, "bots": "|".join(bots), "preflight_clean": True,
        "post_clean": False, "epoch_sim_ns": 0, "drained_cb": 0, "rejected_stale": 0,
        "cleanup_s": 0.0, "residual_pids": -1, "entities_absent": False,
        "native_imu_silent": False, "verdict": "INCOMPLETE",
    }
    rows_out: list[dict] = []
    t_clean_start = 0.0

    import rclpy
    from rclpy.parameter import Parameter
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import String

    rclpy.init()
    node = None
    try:
        clk_yaml = tdir / "clock.yaml"
        clk_yaml.write_text(
            "- direction: GZ_TO_ROS\n  gz_topic_name: /clock\n  gz_type_name: gz.msgs.Clock\n"
            "  ros_topic_name: /clock\n  ros_type_name: rosgraph_msgs/msg/Clock\n"
        )
        p_clk = subprocess.Popen(
            ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
             "--ros-args", "-r", "__node:=t67_p2_clk", "-p", f"config_file:={clk_yaml}"],
            env=env, start_new_session=True,
            stdout=open(tdir / "clock.log", "w"), stderr=subprocess.STDOUT,
        )
        owned_pgs.append((os.getpgid(p_clk.pid), p_clk))

        for bot, sx, sy, sz in bots_cfg:
            bdir = tdir / bot
            bdir.mkdir(parents=True, exist_ok=True)
            urdf, sdf = _gen_urdf_sdf(bot, bdir)
            sp = _spawn_gz(bot, sdf, sx, sy, sz)
            print(f"[{trial_id}/{bot}] spawn ({sx},{sy},{sz}) -> {sp}", flush=True)
            # Verify entity PRESENT via strict three-state check
            t_sp = time.monotonic()
            while time.monotonic() - t_sp < 10.0:
                ent = el.inventory_gazebo_entities((bot,), world=WORLD)
                if ent[bot]["state"] == "PRESENT":
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError(f"[{trial_id}/{bot}] failed to confirm PRESENT")

            rsp_yaml = bdir / "rsp.yaml"
            rsp_yaml.write_text(yaml.safe_dump({bot: {"robot_state_publisher": {"ros__parameters": {"robot_description": urdf.read_text(), "use_sim_time": True}}}}))
            byaml = bdir / f"bridge_{bot}.yaml"
            byaml.write_text(
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /model/{bot}/tf\n  gz_type_name: gz.msgs.Pose_V\n  ros_topic_name: tf\n  ros_type_name: tf2_msgs/msg/TFMessage\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /{bot}/imu\n  gz_type_name: gz.msgs.IMU\n  ros_topic_name: imu\n  ros_type_name: sensor_msgs/msg/Imu\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /{bot}/scan\n  gz_type_name: gz.msgs.LaserScan\n  ros_topic_name: scan\n  ros_type_name: sensor_msgs/msg/LaserScan\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /{bot}/scan/points\n  gz_type_name: gz.msgs.PointCloudPacked\n  ros_topic_name: scan/points\n  ros_type_name: sensor_msgs/msg/PointCloud2\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /model/{bot}/pose\n  gz_type_name: gz.msgs.Pose\n  ros_topic_name: ground_truth/pose\n  ros_type_name: geometry_msgs/msg/Pose\n"
            )
            for nm, cmd in (
                ("rsp", ["ros2", "run", "robot_state_publisher", "robot_state_publisher", "--ros-args", "-r", f"__ns:=/{bot}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static", "--params-file", str(rsp_yaml)]),
                ("bridge", ["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-r", f"__ns:=/{bot}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static", "-p", f"config_file:={byaml}", "-p", "use_sim_time:=true"]),
                ("ctrl", ["ros2", "launch", "bot_controller", "bot_controller.launch.py", "use_sim_time:=True", f"namespace:={bot}", f"bot_name:={bot}"]),
                ("loc", ["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
                         f"namespace:={bot}", f"model_name:={bot}", "use_sim_time:=true",
                         f"imu_raw_topic:=/{bot}/imu", f"imu_mag_topic:=/{bot}/imu/mag",
                         f"lidar_topic:=/{bot}/scan/points",
                         "localization_profile:=task24", "zero_delta_debounce_s:=0.10",
                         "publish_diagnostics:=true", "launch_visualizer:=false",
                         f"enable_trn_factors:={'true' if enable_trn else 'false'}",
                         f"initial_map_x:={sx}", f"initial_map_y:={sy}", f"initial_map_z:={sz - 0.8}"]),
            ):
                p = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=open(bdir / f"{nm}.log", "w"), stderr=subprocess.STDOUT)
                owned_pgs.append((os.getpgid(p.pid), p))

        # Bounded startup stabilization barrier
        req_topics = []
        for b in bots:
            req_topics.extend([f"/{b}/imu", f"/{b}/imu/data_filtered", f"/{b}/joint_states", f"/{b}/odometry/filtered"])
        node = rclpy.create_node(
            f"t67_p2_obs_{trial_id}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        cmd_pubs = {b: node.create_publisher(Twist, f"/{b}/cmd_vel", 10) for b in bots}
        data: dict[str, dict[str, list]] = {
            b: {"imu_raw": [], "imu_filt": [], "js": [], "terra": [], "odom": [], "diag": [], "stats": []}
            for b in bots
        }
        sess = {b: el.SessionIsolationBuffer(session_id=trial_id) for b in bots}
        recording = [False]

        for b in bots:
            def _mk_imu(bot: str, sk: str, tp: str):
                def _cb(msg: Imu) -> None:
                    if not recording[0]: return
                    st = msg.header.stamp
                    ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
                    ok, _ = sess[bot].ingest_dynamic(sk, ns, True)
                    if not ok: return
                    la = (float(msg.linear_acceleration.x), float(msg.linear_acceleration.y), float(msg.linear_acceleration.z))
                    av = (float(msg.angular_velocity.x), float(msg.angular_velocity.y), float(msg.angular_velocity.z))
                    ori = (float(msg.orientation.x), float(msg.orientation.y), float(msg.orientation.z), float(msg.orientation.w))
                    data[bot][sk].append({"topic": tp, "stream_kind": "filtered" if "filt" in sk else "raw", "stamp_ns": ns, "gid": sk, "fp": imu_payload_fingerprint(ns, la, av, ori)})
                return _cb

            def _mk_js(bot: str):
                def _cb(msg: JointState) -> None:
                    if not recording[0]: return
                    st = msg.header.stamp
                    ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
                    ok, _ = sess[bot].ingest_dynamic("wheels", ns, True)
                    if not ok: return
                    data[bot]["js"].append({"stamp_ns": ns, "names": list(msg.name), "positions": [float(v) for v in msg.position], "velocities": [float(v) for v in msg.velocity]})
                return _cb

            def _mk_od(bot: str, sk: str):
                def _cb(msg: Odometry) -> None:
                    if not recording[0]: return
                    st = msg.header.stamp
                    ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
                    ok, _ = sess[bot].ingest_dynamic(sk, ns, True)
                    if not ok: return
                    p, q = msg.pose.pose.position, msg.pose.pose.orientation
                    data[bot][sk].append({"stamp_ns": ns, "x": float(p.x), "y": float(p.y), "z": float(p.z), "yaw": _yaw_from_q(q.x, q.y, q.z, q.w), "vx": float(msg.twist.twist.linear.x), "wz": float(msg.twist.twist.angular.z)})
                return _cb

            def _mk_str(bot: str, sk: str):
                def _cb(msg: String) -> None:
                    if not recording[0]: return
                    try:
                        data[bot][sk].append(json.loads(msg.data))
                    except Exception:
                        pass
                return _cb

            node.create_subscription(Imu, f"/{b}/imu", _mk_imu(b, "imu_raw", f"/{b}/imu"), 100)
            node.create_subscription(Imu, f"/{b}/imu/data_filtered", _mk_imu(b, "imu_filt", f"/{b}/imu/data_filtered"), 100)
            node.create_subscription(JointState, f"/{b}/joint_states", _mk_js(b), 100)
            node.create_subscription(Odometry, f"/{b}/terramechanic_odom", _mk_od(b, "terra"), 100)
            node.create_subscription(Odometry, f"/{b}/odometry/filtered", _mk_od(b, "odom"), 100)
            node.create_subscription(String, f"/{b}/fuser/stall_gate_diag", _mk_str(b, "diag"), 200)
            node.create_subscription(String, f"/{b}/fuser/imu_stats", _mk_str(b, "stats"), 50)

        # Wait for cmd_vel subscribers + clock advancing (90 s timeout with diagnostics)
        t_wait = time.monotonic()
        last_dbg = 0.0
        while time.monotonic() - t_wait < 90.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            sim_now = node.get_clock().now().nanoseconds
            if time.monotonic() - last_dbg >= 5.0:
                last_dbg = time.monotonic()
                csubs = {b: node.count_subscribers(f"/{b}/cmd_vel") for b in bots}
                ipubs = {b: node.count_publishers(f"/{b}/imu") for b in bots}
                opubs = {b: node.count_publishers(f"/{b}/odometry/filtered") for b in bots}
                print(f"  [{trial_id} wait {time.monotonic()-t_wait:.1f}s] sim={sim_now*1e-9:.2f}s cmd_subs={csubs} imu_pubs={ipubs} odom_pubs={opubs}", flush=True)
            if sim_now > 1_000_000_000 and all(node.count_subscribers(f"/{b}/cmd_vel") >= 1 for b in bots):
                break
        else:
            raise RuntimeError(f"[{trial_id}] readiness timeout waiting for cmd_vel/clock")

        # Strict publisher count == 1 barrier with bounded retries (fixes Task 66 P0.7)
        pub_chk = el.verify_fresh_sensor_streams(env, req_topics, expected_pub_count=1, retries=6, retry_delay_s=0.8)
        if not pub_chk["ok"]:
            raise RuntimeError(f"[{trial_id}] Publisher contract failed: {pub_chk['reason']}")
        clk_chk = el.detect_duplicate_clock_pubs(env)
        if clk_chk["duplicate"]:
            raise RuntimeError(f"[{trial_id}] Duplicate /clock publishers: {clk_chk}")

        # Drain callbacks & set acquisition epoch barrier
        drained = el.drain_subscription_queues(lambda: 1 if rclpy.spin_once(node, timeout_sec=0.005) else 0, max_iters=10, max_wall_s=0.2)
        epoch_ns = node.get_clock().now().nanoseconds
        for b in bots:
            sess[b].clear_dynamic()
            sess[b].epoch_sim_ns = epoch_ns
        hyg_row["epoch_sim_ns"] = epoch_ns
        hyg_row["drained_cb"] = drained

        gt_thr.start()
        recording[0] = True

        def _spin_for(dur_s: float, vx: float, wz: float) -> None:
            t0 = node.get_clock().now().nanoseconds * 1e-9
            last_p = -1.0
            tw = Twist()
            tw.linear.x = float(vx)
            tw.angular.z = float(wz)
            while True:
                rclpy.spin_once(node, timeout_sec=0.01)
                tn = node.get_clock().now().nanoseconds * 1e-9
                if tn - last_p >= 0.05:
                    for b in bots:
                        cmd_pubs[b].publish(tw)
                    last_p = tn
                if tn - t0 >= dur_s:
                    return

        _spin_for(1.5, 0.0, 0.0)
        t_cmd_s = node.get_clock().now().nanoseconds
        for dur, vx, wz in segments:
            _spin_for(dur, vx, wz)
        t_cmd_e = node.get_clock().now().nanoseconds
        _spin_for(2.5, 0.0, 0.0)
        t_rec_e = node.get_clock().now().nanoseconds
        recording[0] = False
        stop_gt.set()
        gt_thr.join(timeout=3.0)

        hyg_row["rejected_stale"] = sum(sess[b].rejected_stale for b in bots)

        # Save FULL-RESOLUTION raw JSON per robot + compute canonical metrics
        for b in bots:
            raw_p = tdir / b / "full_streams.json"
            raw_p.write_text(json.dumps({
                "trial_id": trial_id, "robot": b, "epoch_sim_ns": epoch_ns,
                "t_cmd_start_ns": t_cmd_s, "t_cmd_end_ns": t_cmd_e, "t_rec_end_ns": t_rec_e,
                "gt": gt_out[b], "js": data[b]["js"],
                "imu_raw": data[b]["imu_raw"], "imu_filt": data[b]["imu_filt"],
                "terra": data[b]["terra"], "odom": data[b]["odom"],
                "diag": data[b]["diag"], "stats": data[b]["stats"],
            }))
            gt_mot = [g for g in gt_out[b] if t_cmd_s <= g["stamp_ns"] <= t_cmd_e]
            th_mot = [x for x in data[b]["terra"] if t_cmd_s <= x["stamp_ns"] <= t_cmd_e]
            od_mot = [x for x in data[b]["odom"] if t_cmd_s <= x["stamp_ns"] <= t_cmd_e]
            raw_aud = audit_imu_streams_separate(data[b]["imu_raw"]).get(f"raw:/{b}/imu", {})
            flt_aud = audit_imu_streams_separate(data[b]["imu_filt"]).get(f"filtered:/{b}/imu/data_filtered", {})
            js_mot = [x for x in data[b]["js"] if t_cmd_s <= x["stamp_ns"] <= t_cmd_e]
            wh_aud = tm.audit_wheel_channels_canonical(js_mot, expected_stationary=(kind == "stationary"))
            odom_dups = _odom_dup_stats(od_mot)

            rest_gt = _dedup_strict([g for g in gt_out[b] if g["stamp_ns"] >= t_cmd_e])
            rest_js = _dedup_strict([x for x in data[b]["js"] if x["stamp_ns"] >= t_cmd_e])
            rest = tm.verify_physical_rest_canonical(rest_gt, rest_js)

            def _plen(arr):
                return sum(math.hypot(arr[i]["x"] - arr[i - 1]["x"], arr[i]["y"] - arr[i - 1]["y"]) for i in range(1, len(arr)))
            gt_p = _plen(gt_mot) if len(gt_mot) >= 2 else None
            od_p = _plen(od_mot) if len(od_mot) >= 2 else None
            th_p = _plen(th_mot) if len(th_mot) >= 2 else None
            y_u = _unwrap([g["yaw"] for g in gt_mot])
            gt_yaw = (y_u[-1] - y_u[0]) if len(y_u) >= 2 else None
            cls = tm.classify_motion_control_outcome(kind, gt_p, od_p, gt_yaw, expected_turn_sign=expected_turn_sign)
            dg_mot = [d for d in data[b]["diag"] if t_cmd_s <= int(d.get("src_ns", 0)) <= t_cmd_e]
            gate_n = sum(1 for d in dg_mot if d.get("evt") == "active") if dg_mot else None
            sup_m = max(0.0, float(dg_mot[-1].get("sup_d", 0.0)) - float(dg_mot[0].get("sup_d", 0.0))) if len(dg_mot) >= 2 else None

            row = {
                "trial_id": trial_id, "robot": b, "kind": kind, "enable_trn": enable_trn,
                "gt_path_m": round(gt_p, 4) if gt_p is not None else "",
                "gt_yaw_signed_rad": round(gt_yaw, 4) if gt_yaw is not None else "",
                "terra_path_m": round(th_p, 4) if th_p is not None else "",
                "odom_path_m": round(od_p, 4) if od_p is not None else "",
                "odom_dups": odom_dups["dups"], "odom_dup_groups": odom_dups["dup_groups"],
                "odom_max_pos_diff_m": odom_dups["max_pos_diff_m"],
                "odom_max_ori_diff_deg": odom_dups["max_ori_diff_deg"],
                "imu_raw_n": raw_aud.get("n", 0), "imu_raw_dups": raw_aud.get("dup_msgs", 0), "imu_raw_revs": raw_aud.get("revs_total", 0),
                "imu_filt_n": flt_aud.get("n", 0), "imu_filt_dups": flt_aud.get("dup_msgs", 0), "imu_filt_revs": flt_aud.get("revs_total", 0),
                "wheel_valid": wh_aud["valid"], "wheel_status": wh_aud["status"],
                "gate_act_n": "" if gate_n is None else gate_n,
                "sup_m": "" if sup_m is None else round(sup_m, 4),
                "rest_verified": rest["verified"], "rest_status": rest["status"], "rest_dur_s": rest["joint_dur_s"],
                "valid": cls["valid"], "classification": cls["classification"],
            }
            rows_out.append(row)
            print(f"[{trial_id}/{b}] gt={row['gt_path_m']}m yaw={row['gt_yaw_signed_rad']} odom={row['odom_path_m']} wh={row['wheel_status']} raw_d={row['imu_raw_dups']}/{row['imu_raw_revs']} rest={row['rest_status']}({row['rest_dur_s']}s) cls={row['classification']}", flush=True)
    finally:
        stop_gt.set()
        if node is not None:
            try: node.destroy_node()
            except Exception: pass
        try: rclpy.shutdown()
        except Exception: pass
        t_clean_start = time.monotonic()
        cl_res = el.terminate_owned_process_groups(owned_pgs, timeout_per_stage_s=2.5, protected_pgids={world_pgid} if world_pgid else set())
        rm_all = [el.verify_robot_removal(b, world=WORLD) for b in bots]
        post = el.preflight_environment_check(env, bots=bots, world=WORLD, allow_world_pgid=world_pgid)
        hyg_row.update({
            "cleanup_s": round(time.monotonic() - t_clean_start, 3),
            "residual_pids": len(cl_res["remaining_pids"]),
            "entities_absent": all(r["entity_state"] == "ABSENT" for r in rm_all),
            "native_imu_silent": all(r["imu_status"] in ("ABSENT_AND_SILENT", "ADVERTISED_BUT_SILENT") for r in rm_all),
            "post_clean": post["clean"],
            "verdict": "CLEAN" if (cl_res["ok"] and post["clean"]) else f"DIRTY:{','.join(post['failed_checks'])}",
        })
        el.archive_hygiene_snapshot(tdir / "hygiene_report.json", {"cleanup": cl_res, "removals": rm_all, "post": post})
    return rows_out, hyg_row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-pgid", type=int, default=1764601)
    ap.add_argument("--skip-3bot", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if Path("/tmp/ss_cyclone_fleet3.xml").exists():
        os.environ["CYCLONEDDS_URI"] = "file:///tmp/ss_cyclone_fleet3.xml"
    env = os.environ.copy()

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    all_rows: list[dict] = []
    hyg_rows: list[dict] = []

    for cid, kind, segs, esign in CONTROLS:
        if only_set and cid not in only_set and cid.split("_")[0] not in only_set:
            continue
        r, h = _run_fleet_control(cid, kind, [("beta", 5.0, 0.0, 9.15)], segs, esign, env, args.world_pgid, enable_trn=False)
        all_rows.extend(r); hyg_rows.append(h)
        # Flush per-trial incrementally so partial progress is never lost
        for csv_path, rows_one in ((OUT / "acceptance_controls.csv", r), (OUT / "inter_trial_cleanliness.csv", [h])):
            hdr = not csv_path.exists()
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_one[0].keys()))
                if hdr:
                    w.writeheader()
                w.writerows(rows_one)

    if not args.skip_3bot and (not only_set or "3BOT" in only_set):
        r, h = _run_fleet_control(
            "3BOT_short_motion",
            "straight",
            [("alpha", -335.0, 0.0, 9.9), ("beta", 5.0, 0.0, 9.15), ("gamma", 300.0, 5.0, 10.6)],
            [(5.0, 0.35, 0.0)], 0, env, args.world_pgid, enable_trn=True,
        )
        all_rows.extend(r); hyg_rows.append(h)
        for csv_path, rows_one in ((OUT / "acceptance_controls.csv", r), (OUT / "inter_trial_cleanliness.csv", [h])):
            hdr = not csv_path.exists()
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_one[0].keys()))
                if hdr:
                    w.writeheader()
                w.writerows(rows_one)

    print(f"P2 done: {len(all_rows)} robot-trials, {len(hyg_rows)} hygiene checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
