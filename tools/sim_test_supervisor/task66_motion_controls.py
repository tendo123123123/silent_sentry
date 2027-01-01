#!/usr/bin/env python3
"""Task 66 P5 — Independent healthy moving controls (H0–H10) on clean `beta`.

Every repetition starts from a freshly spawned, settled `beta` pose with a fresh
estimator stack (`madgwick`, `terramechanic_odometry`, `fuser_node`, `trn_slam`).
Zero sequential trajectory contamination. Zero ground truth fed into production.

Predeclared physical validity criteria enforced via `task66_measurement_checks.py`.
All failed/immobilized trials are preserved and classified separately (never discarded).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task66_measurement_checks import (
    REQUIRED_WHEELS,
    audit_imu_streams_separate,
    audit_wheel_channels,
    compute_gate_active_physical_distance,
    imu_payload_fingerprint,
    validate_motion_fixture,
    verify_terminal_rest_strict,
)

WORLD = "thar_desert"
BOT = "beta"
REPO = Path(__file__).resolve().parents[2]

# Fixture table: (id, kind, segments=[(dur_sim_s, vx, wz)], expected_turn_sign, zone)
FIXTURES = [
    ("H0_stationary",      "stationary",       [(4.0,  0.00,  0.00)],  0, "flat"),
    ("H1_low_straight",    "straight",         [(5.0,  0.25,  0.00)],  0, "flat"),
    ("H2_normal_straight", "straight",         [(5.0,  0.45,  0.00)],  0, "flat"),
    ("H3_gentle_left",     "gentle_left",      [(5.0,  0.40,  0.15)], +1, "flat"),
    ("H4_gentle_right",    "gentle_right",     [(5.0,  0.40, -0.15)], -1, "flat"),
    ("H5_sustained_left",  "sustained_left",   [(7.0,  0.40,  0.22)], +1, "flat"),
    ("H6_sustained_right", "sustained_right",  [(7.0,  0.40, -0.22)], -1, "flat"),
    ("H7_start_stop",      "start_stop",       [(3.0,  0.40,  0.00), (2.0, 0.00, 0.00), (3.0, 0.40, 0.00)], 0, "flat"),
    ("H8_reverse",         "reverse",          [(4.0, -0.30,  0.00)],  0, "flat"),
    ("H9_trav_slope",      "slope",            [(5.0,  0.40,  0.00)],  0, "slope"),
    ("H10_repeat_straight","repeat_straight",  [(5.0,  0.40,  0.00)],  0, "flat"),
]


def _kill_pg(proc: subprocess.Popen | None, timeout: float = 6.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=3.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass


def _dynamic_pose_has(bot: str) -> bool:
    try:
        r = subprocess.run(
            ["gz", "topic", "-e", "-n", "1", "-t", f"/world/{WORLD}/dynamic_pose/info"],
            capture_output=True, text=True, timeout=6.0,
        )
        return re.search(rf'name:\s*"{re.escape(bot)}"', r.stdout) is not None
    except Exception:
        return False


def _gen_urdf_sdf(bot: str, out_dir: Path) -> tuple[Path, Path]:
    urdf = out_dir / f"{bot}.urdf"
    sdf = out_dir / f"{bot}.sdf"
    xacro = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
    r = subprocess.run(["xacro", str(xacro), f"bot_name:={bot}", f"namespace:={bot}"], capture_output=True, text=True, check=True)
    urdf.write_text(r.stdout)
    r2 = subprocess.run(["gz", "sdf", "-p", str(urdf)], capture_output=True, text=True, check=True)
    sdf.write_text(r2.stdout)
    return urdf, sdf


def _spawn_gz(bot: str, sdf: Path, x: float, y: float, z: float, yaw: float = 0.0) -> str:
    qz = math.sin(yaw * 0.5)
    qw = math.cos(yaw * 0.5)
    req = (
        f'sdf_filename: "{sdf}" name: "{bot}" '
        f'pose: {{position: {{x: {x} y: {y} z: {z}}} '
        f'orientation: {{x: 0 y: 0 z: {qz:.8f} w: {qw:.8f}}}}}'
    )
    r = subprocess.run(
        ["gz", "service", "-s", f"/world/{WORLD}/create",
         "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean",
         "--timeout", "8000", "--req", req],
        capture_output=True, text=True, timeout=12.0,
    )
    return (r.stdout + r.stderr).strip()


def _remove_gz(bot: str) -> str:
    r = subprocess.run(
        ["gz", "service", "-s", f"/world/{WORLD}/remove",
         "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
         "--timeout", "5000", "--req", f'name: "{bot}" type: MODEL'],
        capture_output=True, text=True, timeout=8.0,
    )
    return (r.stdout + r.stderr).strip()


def _yaw_from_q(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _unwrap_angle(a: list[float]) -> list[float]:
    if not a:
        return []
    out = [a[0]]
    for v in a[1:]:
        d = v - out[-1]
        while d > math.pi:
            d -= 2.0 * math.pi
        while d < -math.pi:
            d += 2.0 * math.pi
        out.append(out[-1] + d)
    return out


def _gt_reader(stop_evt: threading.Event, out_gt: list[tuple[int, float, float, float, float]]) -> None:
    proc = subprocess.Popen(
        ["gz", "topic", "-e", "-t", f"/world/{WORLD}/dynamic_pose/info"],
        preexec_fn=os.setsid, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        cur_stamp_ns = 0
        in_beta = False
        buf: list[str] = []
        depth = 0
        for line in proc.stdout:  # type: ignore[union-attr]
            if stop_evt.is_set():
                break
            if "stamp {" in line:
                cur_stamp_ns = 0
            if cur_stamp_ns == 0:
                ms = re.search(r"sec:\s*(\d+)", line)
                mn = re.search(r"nsec:\s*(\d+)", line)
                if ms:
                    cur_stamp_ns = int(ms.group(1)) * 1_000_000_000
                elif mn and cur_stamp_ns > 0 and (cur_stamp_ns % 1_000_000_000 == 0):
                    cur_stamp_ns += int(mn.group(1))
            if 'pose {' in line and depth == 0:
                buf = [line]
                depth = 1
                in_beta = False
                continue
            if depth > 0:
                buf.append(line)
                depth += line.count("{") - line.count("}")
                if f'name: "{BOT}"' in line:
                    in_beta = True
                if depth == 0:
                    if in_beta and cur_stamp_ns > 0:
                        txt = "".join(buf)
                        mp = re.search(r"position\s*\{(.*?)\}", txt, re.S)
                        mo = re.search(r"orientation\s*\{(.*?)\}", txt, re.S)
                        if mp and mo:
                            def _f(b: str, k: str, d: float = 0.0) -> float:
                                mm = re.search(rf"\b{k}:\s*([-+0-9.eE]+)", b)
                                return float(mm.group(1)) if mm else d
                            px, py, pz = _f(mp.group(1), "x"), _f(mp.group(1), "y"), _f(mp.group(1), "z")
                            qx, qy, qz, qw = _f(mo.group(1), "x"), _f(mo.group(1), "y"), _f(mo.group(1), "z"), _f(mo.group(1), "w", 1.0)
                            out_gt.append((cur_stamp_ns, px, py, pz, _yaw_from_q(qx, qy, qz, qw)))
                    buf = []
                    in_beta = False
    finally:
        _kill_pg(proc, 2.0)


def _gt_stream_clean(out_gt: list[tuple[int, float, float, float, float]]) -> None:
    """Alternate clean parser — handled directly via block parser below when invoked."""
    pass


def _gt_reader_exact(stop_evt: threading.Event, out_gt: list[tuple[int, float, float, float, float]]) -> None:
    """Exact block-based Gazebo dynamic_pose/info parser with integer ns stamp."""
    proc = subprocess.Popen(
        ["gz", "topic", "-e", "-t", f"/world/{WORLD}/dynamic_pose/info"],
        preexec_fn=os.setsid, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        block: list[str] = []
        depth = 0
        for line in proc.stdout:  # type: ignore[union-attr]
            if stop_evt.is_set():
                break
            if not line.strip() and depth == 0 and block:
                txt = "".join(block)
                block = []
                if f'name: "{BOT}"' not in txt:
                    continue
                ms = re.search(r"stamp\s*\{[^}]*?sec:\s*(\d+)(?:[^}]*?nsec:\s*(\d+))?", txt, re.S)
                if not ms:
                    continue
                stamp_ns = int(ms.group(1)) * 1_000_000_000 + int(ms.group(2) or 0)
                for pm in re.finditer(r"pose\s*\{\s*name:\s*\"beta\"\s+id:\s*\d+\s+position\s*\{(.*?)\}\s*orientation\s*\{(.*?)\}", txt, re.S):
                    def _f(b: str, k: str, d: float = 0.0) -> float:
                        mm = re.search(rf"\b{k}:\s*([-+0-9.eE]+)", b)
                        return float(mm.group(1)) if mm else d
                    px, py, pz = _f(pm.group(1), "x"), _f(pm.group(1), "y"), _f(pm.group(1), "z")
                    qx, qy, qz, qw = _f(pm.group(2), "x"), _f(pm.group(2), "y"), _f(pm.group(2), "z"), _f(pm.group(2), "w", 1.0)
                    out_gt.append((stamp_ns, px, py, pz, _yaw_from_q(qx, qy, qz, qw)))
                    break
                continue
            block.append(line)
            depth += line.count("{") - line.count("}")
    finally:
        _kill_pg(proc, 2.0)


def _pub_count(topic: str, env: dict) -> int:
    r = subprocess.run(
        ["ros2", "topic", "info", "-v", "--no-daemon", topic],
        env=env, capture_output=True, text=True, timeout=6.0,
    )
    m = re.search(r"Publisher count:\s*(\d+)", r.stdout)
    return int(m.group(1)) if m else -1


def _run_single_trial(
    trial_id: str,
    fx_id: str,
    fx_kind: str,
    segments: list[tuple[float, float, float]],
    expected_turn_sign: int,
    spawn_xyz: tuple[float, float, float],
    out_dir: Path,
    env: dict,
    enable_trn: bool = False,
) -> dict:
    tdir = out_dir / trial_id
    tdir.mkdir(parents=True, exist_ok=True)
    if _dynamic_pose_has(BOT):
        raise RuntimeError(f"{BOT} still present before {trial_id}")

    urdf, sdf = _gen_urdf_sdf(BOT, tdir)
    rsp_yaml = tdir / "rsp_params.yaml"
    import yaml
    rsp_yaml.write_text(yaml.safe_dump({BOT: {"robot_state_publisher": {"ros__parameters": {"robot_description": urdf.read_text(), "use_sim_time": True}}}}))
    byaml = tdir / f"gz_bridge_{BOT}.yaml"
    byaml.write_text(
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /model/{BOT}/tf\n  gz_type_name: gz.msgs.Pose_V\n  ros_topic_name: tf\n  ros_type_name: tf2_msgs/msg/TFMessage\n"
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /{BOT}/imu\n  gz_type_name: gz.msgs.IMU\n  ros_topic_name: imu\n  ros_type_name: sensor_msgs/msg/Imu\n"
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /{BOT}/scan\n  gz_type_name: gz.msgs.LaserScan\n  ros_topic_name: scan\n  ros_type_name: sensor_msgs/msg/LaserScan\n"
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /{BOT}/scan/points\n  gz_type_name: gz.msgs.PointCloudPacked\n  ros_topic_name: scan/points\n  ros_type_name: sensor_msgs/msg/PointCloud2\n"
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /model/{BOT}/pose\n  gz_type_name: gz.msgs.Pose\n  ros_topic_name: ground_truth/pose\n  ros_type_name: geometry_msgs/msg/Pose\n"
    )

    sx, sy, sz = spawn_xyz
    procs: list[subprocess.Popen] = []
    gt_rows: list[tuple[int, float, float, float, float]] = []
    stop_gt = threading.Event()
    gt_thr = threading.Thread(target=_gt_reader_exact, args=(stop_gt, gt_rows), daemon=True)
    try:
        sp = _spawn_gz(BOT, sdf, sx, sy, sz, 0.0)
        print(f"[{trial_id}] spawn ({sx:.2f},{sy:.2f},{sz:.2f}) -> {sp}", flush=True)
        time.sleep(2.0)
        if not _dynamic_pose_has(BOT):
            raise RuntimeError(f"{BOT} missing after spawn in {trial_id}")

        procs.append(subprocess.Popen(
            ["ros2", "run", "robot_state_publisher", "robot_state_publisher",
             "--ros-args", "-r", f"__ns:=/{BOT}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
             "--params-file", str(rsp_yaml)],
            env=env, preexec_fn=os.setsid,
            stdout=open(tdir / "rsp.log", "w"), stderr=subprocess.STDOUT,
        ))
        procs.append(subprocess.Popen(
            ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
             "--ros-args", "-r", f"__ns:=/{BOT}", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
             "-p", f"config_file:={byaml}", "-p", "use_sim_time:=true"],
            env=env, preexec_fn=os.setsid,
            stdout=open(tdir / "bridge.log", "w"), stderr=subprocess.STDOUT,
        ))
        procs.append(subprocess.Popen(
            ["ros2", "launch", "bot_controller", "bot_controller.launch.py",
             "use_sim_time:=True", f"namespace:={BOT}", f"bot_name:={BOT}"],
            env=env, preexec_fn=os.setsid,
            stdout=open(tdir / "controller.log", "w"), stderr=subprocess.STDOUT,
        ))
        procs.append(subprocess.Popen(
            ["ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
             f"namespace:={BOT}", f"model_name:={BOT}", "use_sim_time:=true",
             f"imu_raw_topic:=/{BOT}/imu", f"imu_mag_topic:=/{BOT}/imu/mag",
             f"lidar_topic:=/{BOT}/scan/points",
             "localization_profile:=task24", "zero_delta_debounce_s:=0.10",
             "publish_diagnostics:=true", "launch_visualizer:=false",
             f"enable_trn_factors:={'true' if enable_trn else 'false'}",
             f"initial_map_x:={sx}", f"initial_map_y:={sy}", f"initial_map_z:={sz - 0.8}"],
            env=env, preexec_fn=os.setsid,
            stdout=open(tdir / "loc.log", "w"), stderr=subprocess.STDOUT,
        ))

        # Wait up to 25 s for controller + fuser + imu + js readiness
        import rclpy
        from rclpy.parameter import Parameter
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import String

        node = rclpy.create_node(
            f"t66_mc_{trial_id}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        pub_cmd = node.create_publisher(Twist, f"/{BOT}/cmd_vel", 10)
        imu_raw_recs: list[dict] = []
        imu_filt_recs: list[dict] = []
        js_recs: list[dict] = []
        terra_recs: list[tuple[int, float, float, float, float, float]] = []
        odom_recs: list[tuple[int, float, float, float, float, float, float]] = []
        diag_recs: list[dict] = []
        stats_recs: list[dict] = []
        cmd_recs: list[tuple[float, float, float]] = []
        recording = [False]

        def _imu_cb(tgt: list[dict], topic: str, kind: str):
            def _cb(msg: Imu) -> None:
                if not recording[0]:
                    return
                st = msg.header.stamp
                ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
                la = (float(msg.linear_acceleration.x), float(msg.linear_acceleration.y), float(msg.linear_acceleration.z))
                av = (float(msg.angular_velocity.x), float(msg.angular_velocity.y), float(msg.angular_velocity.z))
                ori = (float(msg.orientation.x), float(msg.orientation.y), float(msg.orientation.z), float(msg.orientation.w))
                tgt.append({"topic": topic, "stream_kind": kind, "stamp_ns": ns, "gid": f"{kind}_single", "fp": imu_payload_fingerprint(ns, la, av, ori)})
            return _cb

        def _js_cb(msg: JointState) -> None:
            if not recording[0]:
                return
            st = msg.header.stamp
            ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
            js_recs.append({
                "stamp_ns": ns,
                "sim_s": ns * 1e-9,
                "names": list(msg.name),
                "positions": [float(v) for v in msg.position],
                "velocities": [float(v) for v in msg.velocity],
            })

        def _th_cb(msg: Odometry) -> None:
            if not recording[0]:
                return
            st = msg.header.stamp
            ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            terra_recs.append((ns, float(p.x), float(p.y), _yaw_from_q(q.x, q.y, q.z, q.w), float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z)))

        def _od_cb(msg: Odometry) -> None:
            if not recording[0]:
                return
            st = msg.header.stamp
            ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            odom_recs.append((ns, float(p.x), float(p.y), float(p.z), _yaw_from_q(q.x, q.y, q.z, q.w), float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z)))

        def _dg_cb(msg: String) -> None:
            if not recording[0]:
                return
            try:
                diag_recs.append(json.loads(msg.data))
            except Exception:
                pass

        def _st_cb(msg: String) -> None:
            if not recording[0]:
                return
            try:
                stats_recs.append(json.loads(msg.data))
            except Exception:
                pass

        node.create_subscription(Imu, f"/{BOT}/imu", _imu_cb(imu_raw_recs, f"/{BOT}/imu", "raw"), 100)
        node.create_subscription(Imu, f"/{BOT}/imu/data_filtered", _imu_cb(imu_filt_recs, f"/{BOT}/imu/data_filtered", "filtered"), 100)
        node.create_subscription(JointState, f"/{BOT}/joint_states", _js_cb, 100)
        node.create_subscription(Odometry, f"/{BOT}/terramechanic_odom", _th_cb, 100)
        node.create_subscription(Odometry, f"/{BOT}/odometry/filtered", _od_cb, 100)
        node.create_subscription(String, f"/{BOT}/fuser/stall_gate_diag", _dg_cb, 200)
        node.create_subscription(String, f"/{BOT}/fuser/imu_stats", _st_cb, 50)

        # Wait for initial ready gates (odom + js + ackermann cmd_vel subscriber)
        t_wait = time.monotonic()
        ready = False
        while time.monotonic() - t_wait < 45.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            sim_now = node.get_clock().now().nanoseconds * 1e-9
            if sim_now > 1.0 and node.count_subscribers(f"/{BOT}/cmd_vel") >= 1 and node.count_publishers(f"/{BOT}/odometry/filtered") >= 1 and node.count_publishers(f"/{BOT}/joint_states") >= 1:
                ready = True
                break
        if not ready:
            node.destroy_node()
            raise RuntimeError(f"{trial_id} failed readiness wait (cmd_sub={node.count_subscribers(f'/{BOT}/cmd_vel') if False else -1})")

        imu_pub_n = _pub_count(f"/{BOT}/imu", env)
        filt_pub_n = _pub_count(f"/{BOT}/imu/data_filtered", env)
        odom_pub_n = _pub_count(f"/{BOT}/odometry/filtered", env)

        # Start recording + settle 1.5 s sim
        gt_thr.start()
        recording[0] = True
        def _spin_for(dur_sim: float, vx: float, wz: float) -> tuple[float, float]:
            t0 = node.get_clock().now().nanoseconds * 1e-9
            last_pub = -1.0
            tw = Twist()
            tw.linear.x = float(vx)
            tw.angular.z = float(wz)
            while True:
                rclpy.spin_once(node, timeout_sec=0.01)
                tn = node.get_clock().now().nanoseconds * 1e-9
                if tn - last_pub >= 0.05:
                    pub_cmd.publish(tw)
                    cmd_recs.append((tn, float(vx), float(wz)))
                    last_pub = tn
                if tn - t0 >= dur_sim:
                    return t0, tn

        _spin_for(1.5, 0.0, 0.0)  # settle window
        t_cmd_start = node.get_clock().now().nanoseconds * 1e-9
        for dur, vx, wz in segments:
            _spin_for(dur, vx, wz)
        t_cmd_end = node.get_clock().now().nanoseconds * 1e-9
        _spin_for(2.5, 0.0, 0.0)  # terminal rest window (continuous pose + 4-wheel evidence)
        t_rec_end = node.get_clock().now().nanoseconds * 1e-9

        recording[0] = False
        stop_gt.set()
        gt_thr.join(timeout=2.5)
        node.destroy_node()

        # Analyze streams strictly separated
        raw_audit = audit_imu_streams_separate(imu_raw_recs).get(f"raw:/{BOT}/imu", {})
        filt_audit = audit_imu_streams_separate(imu_filt_recs).get(f"filtered:/{BOT}/imu/data_filtered", {})
        wh_audit = audit_wheel_channels(js_recs)

        # Filter GT to motion window [t_cmd_start, t_cmd_end]
        gt_mot = [g for g in gt_rows if t_cmd_start <= g[0] * 1e-9 <= t_cmd_end]
        th_mot = [t for t in terra_recs if t_cmd_start <= t[0] * 1e-9 <= t_cmd_end]
        od_mot = [o for o in odom_recs if t_cmd_start <= o[0] * 1e-9 <= t_cmd_end]
        dg_mot = [d for d in diag_recs if t_cmd_start <= int(d.get("src_ns", 0)) * 1e-9 <= t_cmd_end]

        def _path2(arr, ix=1, iy=2):
            return sum(math.hypot(arr[i][ix] - arr[i - 1][ix], arr[i][iy] - arr[i - 1][iy]) for i in range(1, len(arr)))

        gt_path = _path2(gt_mot)
        gt_disp = math.hypot(gt_mot[-1][1] - gt_mot[0][1], gt_mot[-1][2] - gt_mot[0][2]) if len(gt_mot) >= 2 else 0.0
        yaws_u = _unwrap_angle([g[4] for g in gt_mot])
        gt_yaw_signed = (yaws_u[-1] - yaws_u[0]) if len(yaws_u) >= 2 else 0.0
        gt_dz = (gt_mot[-1][3] - gt_mot[0][3]) if len(gt_mot) >= 2 else 0.0
        th_path = _path2(th_mot)
        od_path = _path2(od_mot)

        # SE(2)-aligned continuous odom vs GT endpoint error (spawn-aligned start pose & yaw)
        end_err_m = 0.0
        rmse_m = 0.0
        if len(gt_mot) >= 2 and len(od_mot) >= 2:
            gx0, gy0, gyaw0 = gt_mot[0][1], gt_mot[0][2], gt_mot[0][4]
            ox0, oy0, oyaw0 = od_mot[0][1], od_mot[0][2], od_mot[0][4]
            d_yaw = gyaw0 - oyaw0
            c, s = math.cos(d_yaw), math.sin(d_yaw)
            # Sample GT nearest to each odometry timestamp (within 0.1s)
            gt_i = 0
            errs_sq = []
            for o in od_mot:
                ot = o[0] * 1e-9
                while gt_i + 1 < len(gt_mot) and abs(gt_mot[gt_i + 1][0] * 1e-9 - ot) <= abs(gt_mot[gt_i][0] * 1e-9 - ot):
                    gt_i += 1
                if abs(gt_mot[gt_i][0] * 1e-9 - ot) > 0.15:
                    continue
                dx, dy = o[1] - ox0, o[2] - oy0
                mx = gx0 + c * dx - s * dy
                my = gy0 + s * dx + c * dy
                errs_sq.append((mx - gt_mot[gt_i][1]) ** 2 + (my - gt_mot[gt_i][2]) ** 2)
            if errs_sq:
                rmse_m = math.sqrt(sum(errs_sq) / len(errs_sq))
                end_err_m = math.sqrt(errs_sq[-1])

        # Gate-active intervals & matched source-time physical travel
        gate_intervals: list[tuple[float, float]] = []
        g_act_cnt = 0
        cur_s: float | None = None
        last_t: float | None = None
        for d in dg_mot:
            ts = int(d.get("src_ns", 0)) * 1e-9
            evt = d.get("evt", "")
            act = bool(d.get("act", False))
            if evt == "active":
                g_act_cnt += 1
            if act:
                if cur_s is None:
                    cur_s = ts
                last_t = ts
            elif cur_s is not None and last_t is not None:
                gate_intervals.append((cur_s, max(last_t, ts)))
                cur_s = None
                last_t = None
        if cur_s is not None and last_t is not None:
            gate_intervals.append((cur_s, last_t))
        ga = compute_gate_active_physical_distance([(g[0] * 1e-9, g[1], g[2]) for g in gt_mot], gate_intervals)
        sup_start = float(dg_mot[0].get("sup_d", 0.0)) if dg_mot else 0.0
        sup_end = float(dg_mot[-1].get("sup_d", 0.0)) if dg_mot else 0.0
        sup_delta = max(0.0, sup_end - sup_start)

        # Terminal rest verification (continuous pose + all 4 wheels)
        rest_pose = [(g[0] * 1e-9, g[1], g[2]) for g in gt_rows if g[0] * 1e-9 >= t_cmd_end]
        rest_wh = []
        for s in js_recs:
            if s["sim_s"] < t_cmd_end:
                continue
            idx = {nm: i for i, nm in enumerate(s["names"])}
            if all(w in idx for w in REQUIRED_WHEELS):
                rest_wh.append((s["sim_s"],) + tuple(float(s["velocities"][idx[w]]) for w in REQUIRED_WHEELS))
        rest = verify_terminal_rest_strict(rest_pose, rest_wh, min_rest_s=1.0)

        fx_val = validate_motion_fixture(fx_kind, gt_path, gt_disp, gt_yaw_signed, expected_turn_sign=expected_turn_sign)
        wh_diffs = [abs(w["vel_vs_pos_diff_rad"]) for w in wh_audit.get("wheels", {}).values() if "vel_vs_pos_diff_rad" in w]
        max_wh_diff = max(wh_diffs) if wh_diffs else math.nan

        row = {
            "trial_id": trial_id,
            "fixture": fx_id,
            "kind": fx_kind,
            "spawn_x": sx, "spawn_y": sy, "spawn_z": sz,
            "gt_start_x": round(gt_mot[0][1], 4) if gt_mot else "",
            "gt_start_y": round(gt_mot[0][2], 4) if gt_mot else "",
            "gt_start_z": round(gt_mot[0][3], 4) if gt_mot else "",
            "dur_cmd_s": round(t_cmd_end - t_cmd_start, 2),
            "gt_path_m": round(gt_path, 4),
            "gt_disp_m": round(gt_disp, 4),
            "gt_dz_m": round(gt_dz, 4),
            "gt_yaw_signed_rad": round(gt_yaw_signed, 4),
            "terra_path_m": round(th_path, 4),
            "odom_path_m": round(od_path, 4),
            "odom_aligned_rmse_m": round(rmse_m, 4),
            "odom_endpoint_err_m": round(end_err_m, 4),
            "gate_act_transitions": g_act_cnt,
            "gate_active_dur_s": round(ga["active_duration_s"], 3),
            "gate_active_gt_m": round(ga["active_physical_m"], 4),
            "sup_input_m": round(sup_delta, 4),
            "rest_verified": rest["verified"],
            "rest_status": rest["status"],
            "rest_joint_dur_s": rest["joint_dur_s"],
            "imu_raw_pubs": imu_pub_n,
            "imu_filt_pubs": filt_pub_n,
            "odom_pubs": odom_pub_n,
            "imu_raw_n": raw_audit.get("n", 0),
            "imu_raw_dups": raw_audit.get("dup_msgs", 0),
            "imu_raw_revs": raw_audit.get("revs_total", 0),
            "imu_filt_n": filt_audit.get("n", 0),
            "imu_filt_dups": filt_audit.get("dup_msgs", 0),
            "imu_filt_revs": filt_audit.get("revs_total", 0),
            "wheel_valid": wh_audit.get("valid", False),
            "wheel_max_pos_vel_diff_rad": round(max_wh_diff, 4) if math.isfinite(max_wh_diff) else "",
            "fixture_valid": fx_val["valid"],
            "classification": fx_val["classification"],
        }

        # Save compact raw JSON locally under runs/
        raw_out = {
            "summary": row,
            "t_cmd_start": t_cmd_start, "t_cmd_end": t_cmd_end, "t_rec_end": t_rec_end,
            "gt": gt_rows[::2],
            "terra": terra_recs[::2],
            "odom": odom_recs[::2],
            "diag": diag_recs,
            "stats": stats_recs,
            "wheel_audit": wh_audit,
            "rest": rest,
        }
        (tdir / "trial_compact.json").write_text(json.dumps(raw_out))
        print(f"[{trial_id}] DONE gt={row['gt_path_m']}m yaw={row['gt_yaw_signed_rad']} terra={row['terra_path_m']} odom={row['odom_path_m']} gate_gt={row['gate_active_gt_m']} sup={row['sup_input_m']} raw_dup={row['imu_raw_dups']}/{row['imu_raw_revs']} rest={row['rest_status']}({row['rest_joint_dur_s']}s) cls={row['classification']}", flush=True)
        return row
    finally:
        stop_gt.set()
        for p in reversed(procs):
            _kill_pg(p, 5.0)
        _remove_gz(BOT)
        time.sleep(1.2)
        if _dynamic_pose_has(BOT):
            print(f"WARNING: {BOT} still present after {trial_id} remove!", file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--flat-x", type=float, default=-90.0)
    ap.add_argument("--flat-y", type=float, default=-10.0)
    ap.add_argument("--flat-z", type=float, default=3.8)
    ap.add_argument("--slope-x", type=float, default=5.0)
    ap.add_argument("--slope-y", type=float, default=0.0)
    ap.add_argument("--slope-z", type=float, default=9.15)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--cyclone-xml", default="/tmp/ss_cyclone_fleet3.xml")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if args.cyclone_xml and Path(args.cyclone_xml).exists():
        os.environ["CYCLONEDDS_URI"] = f"file://{args.cyclone_xml}"
    env = os.environ.copy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clk_yaml = args.out_dir / "fleet_clock_bridge.yaml"
    clk_yaml.write_text(
        "- direction: GZ_TO_ROS\n  gz_topic_name: /clock\n  gz_type_name: gz.msgs.Clock\n"
        "  ros_topic_name: /clock\n  ros_type_name: rosgraph_msgs/msg/Clock\n"
    )

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    selected = [f for f in FIXTURES if not only_set or f[0].split("_")[0] in only_set or f[0] in only_set]

    import rclpy
    rclpy.init()
    p_clk = subprocess.Popen(
        ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
         "--ros-args", "-r", "__node:=t66_mc_clock", "-p", f"config_file:={clk_yaml}"],
        env=env, preexec_fn=os.setsid,
        stdout=open(args.out_dir / "clock.log", "w"), stderr=subprocess.STDOUT,
    )
    rows: list[dict] = []
    try:
        time.sleep(1.5)
        for fx_id, fx_kind, segs, esign, zone in selected:
            for rep in range(1, args.reps + 1):
                trial_id = f"{fx_id}_r{rep}"
                if zone == "flat":
                    # Small independent offset per rep so reps are distinct starting poses
                    sx = args.flat_x + (rep - 2) * 1.2
                    sy = args.flat_y + (rep - 2) * 0.8
                    sz = args.flat_z
                else:
                    sx = args.slope_x + (rep - 2) * 0.6
                    sy = args.slope_y + (rep - 2) * 0.8
                    sz = args.slope_z
                row = _run_single_trial(trial_id, fx_id, fx_kind, segs, esign, (sx, sy, sz), args.out_dir, env)
                rows.append(row)
                write_hdr = not args.csv.exists()
                with open(args.csv, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if write_hdr:
                        w.writeheader()
                    w.writerow(row)
    finally:
        _kill_pg(p_clk, 4.0)
        rclpy.shutdown()
    print(f"Completed {len(rows)} trials -> {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
