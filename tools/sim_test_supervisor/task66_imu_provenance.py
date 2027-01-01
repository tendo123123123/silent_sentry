#!/usr/bin/env python3
"""Task 66 P2 — 6-stage IMU stream provenance probe for clean robot `beta`.

Separately measures (never mixing raw and filtered streams):
  1. Native Gazebo `/beta/imu` stream (`gz topic -e -t /beta/imu`)
  2. Raw ROS `/beta/imu` topic (with DDS publisher GID & payload SHA-256)
  3. Filtered ROS `/beta/imu/data_filtered` topic (separate subscriber)
  4. `fuser_node` `/beta/fuser/imu_stats` (exact production rx/dup/rev/integrate)
  5. Recorder input summary distinguishing identical vs conflicting duplicates,
     intra-publisher reversals, multi-publisher interleaving, and clock resets.

Also inspects `/beta/imu` native publisher count and ROS publisher count.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

WORLD = "thar_desert"
BOT = "beta"
REPO = Path(__file__).resolve().parents[2]


def _kill_pg(proc: subprocess.Popen | None, timeout: float = 5.0) -> None:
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


def _gz_pub_count(topic: str) -> int:
    try:
        r = subprocess.run(
            ["gz", "topic", "-i", "-t", topic],
            capture_output=True, text=True, timeout=5.0,
        )
        in_pub = False
        cnt = 0
        for line in r.stdout.splitlines():
            if line.startswith("Publishers"):
                in_pub = True
                continue
            if line.startswith("Subscribers") or line.startswith("No publishers"):
                in_pub = False
                continue
            if in_pub and line.strip().startswith("tcp://"):
                cnt += 1
        return cnt
    except Exception:
        return -1


def _gen_urdf_and_sdf(bot: str, out_dir: Path) -> tuple[Path, Path]:
    urdf_path = out_dir / f"{bot}.urdf"
    sdf_path = out_dir / f"{bot}.sdf"
    xacro_file = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
    r = subprocess.run(
        ["xacro", str(xacro_file), f"bot_name:={bot}", f"namespace:={bot}"],
        capture_output=True, text=True, check=True,
    )
    urdf_path.write_text(r.stdout)
    r2 = subprocess.run(
        ["gz", "sdf", "-p", str(urdf_path)],
        capture_output=True, text=True, check=True,
    )
    sdf_path.write_text(r2.stdout)
    return urdf_path, sdf_path


def _spawn_gz(bot: str, sdf_path: Path, x: float, y: float, z: float, yaw: float = 0.0) -> str:
    qz = __import__("math").sin(yaw * 0.5)
    qw = __import__("math").cos(yaw * 0.5)
    req = (
        f'sdf_filename: "{sdf_path}" name: "{bot}" '
        f'pose: {{position: {{x: {x} y: {y} z: {z}}} '
        f'orientation: {{x: 0 y: 0 z: {qz:.8f} w: {qw:.8f}}}}}'
    )
    r = subprocess.run(
        [
            "gz", "service", "-s", f"/world/{WORLD}/create",
            "--reqtype", "gz.msgs.EntityFactory",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "8000", "--req", req,
        ],
        capture_output=True, text=True, timeout=12.0,
    )
    return (r.stdout + r.stderr).strip()


def _remove_gz(bot: str) -> str:
    r = subprocess.run(
        [
            "gz", "service", "-s", f"/world/{WORLD}/remove",
            "--reqtype", "gz.msgs.Entity",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "5000", "--req", f'name: "{bot}" type: MODEL',
        ],
        capture_output=True, text=True, timeout=8.0,
    )
    return (r.stdout + r.stderr).strip()


def _parse_gz_imu_blocks(stdout_iter, stop_evt: threading.Event, out_list: list[dict]) -> None:
    buf: list[str] = []

    def _flush(block: list[str]) -> None:
        if not block:
            return
        txt = "\n".join(block)
        m_sec = re.search(r"stamp\s*\{[^}]*?sec:\s*(\d+)", txt, re.S)
        m_nsec = re.search(r"stamp\s*\{[^}]*?nsec:\s*(\d+)", txt, re.S)
        if not m_sec:
            return
        sec = int(m_sec.group(1))
        nsec = int(m_nsec.group(1)) if m_nsec else 0
        stamp_ns = sec * 1_000_000_000 + nsec
        m_frame = re.search(r'frame_id:\s*"([^"]*)"', txt)
        m_seq = re.search(r"key:\s*\"seq\"\s*value:\s*\"([^\"]*)\"", txt)
        def _vec3(tag: str) -> tuple[float, float, float]:
            m = re.search(rf"{tag}\s*\{{(.*?)\}}", txt, re.S)
            if not m:
                return (0.0, 0.0, 0.0)
            b = m.group(1)
            def _f(k: str) -> float:
                mm = re.search(rf"\b{k}:\s*([-+0-9.eE]+)", b)
                return float(mm.group(1)) if mm else 0.0
            return (_f("x"), _f("y"), _f("z"))
        def _quat() -> tuple[float, float, float, float]:
            m = re.search(r"orientation\s*\{(.*?)\}", txt, re.S)
            if not m:
                return (0.0, 0.0, 0.0, 1.0)
            b = m.group(1)
            def _f(k: str, d: float = 0.0) -> float:
                mm = re.search(rf"\b{k}:\s*([-+0-9.eE]+)", b)
                return float(mm.group(1)) if mm else d
            return (_f("x"), _f("y"), _f("z"), _f("w", 1.0))
        la = _vec3("linear_acceleration")
        av = _vec3("angular_velocity")
        ori = _quat()
        fp = hashlib.sha256(
            f"{stamp_ns}|{la[0]:.6f},{la[1]:.6f},{la[2]:.6f}|{av[0]:.6f},{av[1]:.6f},{av[2]:.6f}|{ori[0]:.6f},{ori[1]:.6f},{ori[2]:.6f},{ori[3]:.6f}".encode()
        ).hexdigest()[:16]
        out_list.append({
            "stamp_ns": stamp_ns,
            "mono_ns": time.monotonic_ns(),
            "frame_id": m_frame.group(1) if m_frame else "",
            "gid": "gz_native",
            "seq": m_seq.group(1) if m_seq else "",
            "fp": fp,
            "la": list(la),
            "av": list(av),
            "ori": list(ori),
        })

    depth = 0
    for line in stdout_iter:
        if stop_evt.is_set():
            break
        s = line.strip()
        if not s and depth == 0 and buf:
            _flush(buf)
            buf = []
            continue
        buf.append(line)
        depth += line.count("{") - line.count("}")
    if buf:
        _flush(buf)


def _analyze_stream(stage: str, topic: str, rows: list[dict], tag: str) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "tag": tag, "stage": stage, "topic": topic, "n": 0, "distinct_ts": 0,
            "dup_msgs": 0, "dup_groups": 0, "dup_identical": 0, "dup_conflicting": 0,
            "revs_total": 0, "revs_intra_gid": 0, "revs_cross_gid": 0,
            "clock_resets": 0, "n_gids": 0, "gids": "", "max_mult": 0,
            "frame_ids": "", "span_s": 0.0, "max_gap_s": 0.0, "rate_sim_hz": 0.0,
        }
    ts_counts = Counter(r["stamp_ns"] for r in rows)
    distinct = len(ts_counts)
    dup_msgs = n - distinct
    by_ts: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_ts[r["stamp_ns"]].append(r)
    dup_groups = 0
    dup_ident = 0
    dup_conf = 0
    for ts, grp in by_ts.items():
        if len(grp) > 1:
            dup_groups += 1
            fps = {g["fp"] for g in grp}
            if len(fps) == 1:
                dup_ident += 1
            else:
                dup_conf += 1

    revs_total = 0
    revs_intra = 0
    revs_cross = 0
    clock_resets = 0
    last_ts = rows[0]["stamp_ns"]
    last_gid = rows[0]["gid"]
    last_by_gid: dict[str, int] = {last_gid: last_ts}
    max_gap_ns = 0
    for r in rows[1:]:
        ts = r["stamp_ns"]
        gid = r["gid"]
        if ts < last_ts:
            if (last_ts - ts) > 5_000_000_000:
                clock_resets += 1
            else:
                revs_total += 1
                if gid == last_gid:
                    revs_intra += 1
                else:
                    revs_cross += 1
        elif ts > last_ts:
            max_gap_ns = max(max_gap_ns, ts - last_ts)
        if gid in last_by_gid and ts < last_by_gid[gid] and (last_by_gid[gid] - ts) <= 5_000_000_000:
            pass
        last_by_gid[gid] = ts
        last_ts = ts
        last_gid = gid

    # Independent strictly-intra-GID reversal count
    revs_strict_intra = 0
    prev_gid_ts: dict[str, int] = {}
    for r in rows:
        g = r["gid"]
        t = r["stamp_ns"]
        if g in prev_gid_ts and t < prev_gid_ts[g] and (prev_gid_ts[g] - t) <= 5_000_000_000:
            revs_strict_intra += 1
        prev_gid_ts[g] = t

    gids = sorted({r["gid"] for r in rows})
    frames = sorted({r["frame_id"] for r in rows})
    span_s = (max(ts_counts) - min(ts_counts)) * 1e-9
    return {
        "tag": tag,
        "stage": stage,
        "topic": topic,
        "n": n,
        "distinct_ts": distinct,
        "dup_msgs": dup_msgs,
        "dup_groups": dup_groups,
        "dup_identical": dup_ident,
        "dup_conflicting": dup_conf,
        "revs_total": revs_total,
        "revs_intra_gid": revs_strict_intra,
        "revs_cross_gid": revs_cross,
        "clock_resets": clock_resets,
        "n_gids": len(gids),
        "gids": "|".join(gids),
        "max_mult": max(ts_counts.values()),
        "frame_ids": "|".join(frames),
        "span_s": round(span_s, 4),
        "max_gap_s": round(max_gap_ns * 1e-9, 4),
        "rate_sim_hz": round((distinct - 1) / span_s, 2) if span_s > 0 else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--duration-s", type=float, default=12.0)
    ap.add_argument("--x", type=float, default=5.0)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--z", type=float, default=9.15)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--cyclone-xml", default="/tmp/ss_cyclone_fleet3.xml")
    ap.add_argument("--reset-csv", action="store_true")
    args = ap.parse_args()

    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if args.cyclone_xml and Path(args.cyclone_xml).exists():
        os.environ["CYCLONEDDS_URI"] = f"file://{args.cyclone_xml}"
    if args.reset_csv and args.csv is not None and args.csv.exists():
        args.csv.unlink()

    out_dir: Path = args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if _dynamic_pose_has(BOT):
        print(f"ERROR: {BOT} already present in dynamic_pose/info", file=sys.stderr)
        return 2

    urdf_path, sdf_path = _gen_urdf_and_sdf(BOT, out_dir)
    clock_yaml = out_dir / "fleet_clock_bridge.yaml"
    clock_yaml.write_text(
        "- direction: GZ_TO_ROS\n  gz_topic_name: /clock\n  gz_type_name: gz.msgs.Clock\n"
        "  ros_topic_name: /clock\n  ros_type_name: rosgraph_msgs/msg/Clock\n"
    )
    bridge_yaml = out_dir / f"gz_bridge_{BOT}.yaml"
    bridge_yaml.write_text(
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /{BOT}/imu\n  gz_type_name: gz.msgs.IMU\n"
        f"  ros_topic_name: imu\n  ros_type_name: sensor_msgs/msg/Imu\n"
        f"- direction: GZ_TO_ROS\n  gz_topic_name: /model/{BOT}/pose\n  gz_type_name: gz.msgs.Pose\n"
        f"  ros_topic_name: ground_truth/pose\n  ros_type_name: geometry_msgs/msg/Pose\n"
    )
    fg_yaml = REPO / "src/2_ugv_fleet_brain/ugv_localization/config/factor_graph.yaml"
    import yaml
    fg_data = yaml.safe_load(fg_yaml.read_text()) or {}
    ns_fg_yaml = out_dir / f"fg_{BOT}.yaml"
    ns_fg_yaml.write_text(yaml.safe_dump({BOT: fg_data}))

    env = os.environ.copy()
    env["ROS_LOCALHOST_ONLY"] = "1"
    if args.cyclone_xml and Path(args.cyclone_xml).exists():
        env["CYCLONEDDS_URI"] = f"file://{args.cyclone_xml}"
    procs: list[subprocess.Popen] = []
    gz_sub: subprocess.Popen | None = None
    gz_rows: list[dict] = []
    stop_evt = threading.Event()
    try:
        sp = _spawn_gz(BOT, sdf_path, args.x, args.y, args.z)
        print(f"[{args.tag}] spawn={sp}", flush=True)
        time.sleep(2.5)
        if not _dynamic_pose_has(BOT):
            print(f"ERROR: {BOT} failed to appear in dynamic_pose/info", file=sys.stderr)
            return 3

        gz_pubs = _gz_pub_count(f"/{BOT}/imu")
        print(f"[{args.tag}] gz /{BOT}/imu pubs={gz_pubs}", flush=True)

        p_clk = subprocess.Popen(
            ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
             "--ros-args", "-r", "__node:=t66_clock_bridge",
             "-p", f"config_file:={clock_yaml}"],
            env=env, preexec_fn=os.setsid,
            stdout=open(out_dir / "clock_bridge.log", "w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_clk)
        p_br = subprocess.Popen(
            ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
             "--ros-args", "-r", f"__ns:=/{BOT}", "-r", "__node:=t66_imu_bridge",
             "-p", f"config_file:={bridge_yaml}", "-p", "use_sim_time:=true"],
            env=env, preexec_fn=os.setsid,
            stdout=open(out_dir / "imu_bridge.log", "w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_br)
        p_mad = subprocess.Popen(
            ["ros2", "run", "imu_filter_madgwick", "imu_filter_madgwick_node",
             "--ros-args", "-r", f"__ns:=/{BOT}", "-r", "__node:=imu_filter_madgwick_node",
             "-p", "use_sim_time:=true", "-p", "use_mag:=false", "-p", "publish_tf:=false",
             "-r", f"imu/data_raw:=/{BOT}/imu", "-r", "imu/data:=imu/data_filtered"],
            env=env, preexec_fn=os.setsid,
            stdout=open(out_dir / "madgwick.log", "w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_mad)
        p_fuser = subprocess.Popen(
            ["ros2", "run", "ugv_estimation", "fuser_node",
             "--ros-args", "-r", f"__ns:=/{BOT}", "-r", "__node:=factor_graph_fuser",
             "--params-file", str(ns_fg_yaml),
             "-p", "use_sim_time:=true", "-p", "enable_trn_factors:=false",
             "-p", "publish_diagnostics:=true",
             "-r", "/odometry/filtered:=odometry/filtered",
             "-r", "/fuser/imu_stats:=fuser/imu_stats",
             "-r", "/fuser/correction_diag:=fuser/correction_diag",
             "-r", "/fuser/stall_gate_diag:=fuser/stall_gate_diag",
             "-r", "/imu/data_filtered:=imu/data_filtered",
             "-r", "/terramechanic_odom:=terramechanic_odom",
             "-r", "/trn/global_correction:=trn/global_correction",
             "-r", "/tf:=tf", "-r", "/tf_static:=tf_static"],
            env=env, preexec_fn=os.setsid,
            stdout=open(out_dir / "fuser.log", "w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_fuser)
        time.sleep(2.0)

        # Configure & activate lifecycle fuser_node (with --no-daemon so CycloneDDS matches)
        for trans in ("configure", "activate"):
            for _ in range(3):
                rc = subprocess.run(
                    ["ros2", "lifecycle", "set", "--no-daemon", f"/{BOT}/factor_graph_fuser", trans],
                    env=env, capture_output=True, text=True, timeout=10.0,
                )
                if rc.returncode == 0 and "successful" in (rc.stdout + rc.stderr).lower():
                    break
                time.sleep(1.0)
        time.sleep(1.5)

        ros_info = subprocess.run(
            ["ros2", "topic", "info", "-v", "--no-daemon", f"/{BOT}/imu"],
            env=env, capture_output=True, text=True, timeout=6.0,
        ).stdout
        (out_dir / "ros_imu_topic_info.txt").write_text(ros_info)
        ros_filt_info = subprocess.run(
            ["ros2", "topic", "info", "-v", "--no-daemon", f"/{BOT}/imu/data_filtered"],
            env=env, capture_output=True, text=True, timeout=6.0,
        ).stdout
        (out_dir / "ros_imu_filtered_topic_info.txt").write_text(ros_filt_info)
        raw_gids_discovered = re.findall(r"Endpoint type: PUBLISHER\s*\nGID:\s*([0-9a-f.]+)", ros_info)
        filt_gids_discovered = re.findall(r"Endpoint type: PUBLISHER\s*\nGID:\s*([0-9a-f.]+)", ros_filt_info)
        raw_pub_count_m = re.search(r"Publisher count:\s*(\d+)", ros_info)
        filt_pub_count_m = re.search(r"Publisher count:\s*(\d+)", ros_filt_info)
        pub_count_raw = int(raw_pub_count_m.group(1)) if raw_pub_count_m else -1
        pub_count_filt = int(filt_pub_count_m.group(1)) if filt_pub_count_m else -1

        # Start native gz IMU capture thread
        gz_sub = subprocess.Popen(
            ["gz", "topic", "-e", "-t", f"/{BOT}/imu"],
            preexec_fn=os.setsid, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        gz_thr = threading.Thread(
            target=_parse_gz_imu_blocks, args=(gz_sub.stdout, stop_evt, gz_rows), daemon=True
        )
        gz_thr.start()

        # Start ROS recorder in-process with publisher GID tracking
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Imu
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String

        rclpy.init()
        node = rclpy.create_node("t66_imu_provenance_rec")
        raw_rows: list[dict] = []
        filt_rows: list[dict] = []
        stats_rows: list[dict] = []
        odom_n = [0]

        def _gid_hex(msg_info: dict | None, fallback_gids: list[str]) -> str:
            if msg_info:
                g = msg_info.get("publisher_gid")
                if isinstance(g, (bytes, bytearray)):
                    return g.hex()[:16]
                if isinstance(g, dict) and "data" in g:
                    return bytes(g["data"]).hex()[:16]
                if g is not None:
                    return str(g)[:16]
            return "|".join(fallback_gids)[:48] if fallback_gids else "unavailable"

        def _rec_imu(target: list[dict], msg: Imu, info: dict | None, fb_gids: list[str]) -> None:
            st = msg.header.stamp
            stamp_ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
            la = (float(msg.linear_acceleration.x), float(msg.linear_acceleration.y), float(msg.linear_acceleration.z))
            av = (float(msg.angular_velocity.x), float(msg.angular_velocity.y), float(msg.angular_velocity.z))
            ori = (float(msg.orientation.x), float(msg.orientation.y), float(msg.orientation.z), float(msg.orientation.w))
            fp = hashlib.sha256(
                f"{stamp_ns}|{la[0]:.6f},{la[1]:.6f},{la[2]:.6f}|{av[0]:.6f},{av[1]:.6f},{av[2]:.6f}|{ori[0]:.6f},{ori[1]:.6f},{ori[2]:.6f},{ori[3]:.6f}".encode()
            ).hexdigest()[:16]
            target.append({
                "stamp_ns": stamp_ns,
                "mono_ns": time.monotonic_ns(),
                "src_ts_dds": info.get("source_timestamp") if info else None,
                "recv_ts_dds": info.get("received_timestamp") if info else None,
                "frame_id": msg.header.frame_id,
                "gid": _gid_hex(info, fb_gids),
                "seq": str(info.get("publication_sequence_number") or "") if info else "",
                "fp": fp,
                "la": list(la),
                "av": list(av),
                "ori": list(ori),
            })

        qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)

        # Separate nodes so spin_once never steals messages from take_message().
        node_stats = rclpy.create_node("t66_imu_stats_rec")
        node_stats.create_subscription(String, f"/{BOT}/fuser/imu_stats", lambda m: stats_rows.append(json.loads(m.data)), 50)
        node_stats.create_subscription(Odometry, f"/{BOT}/odometry/filtered", lambda m: odom_n.__setitem__(0, odom_n[0] + 1), 50)

        raw_sub = node.create_subscription(Imu, f"/{BOT}/imu", lambda _m: None, qos)
        filt_sub = node.create_subscription(Imu, f"/{BOT}/imu/data_filtered", lambda _m: None, qos)
        use_take = hasattr(raw_sub.handle, "take_message")
        if not use_take:
            node.destroy_subscription(raw_sub)
            node.destroy_subscription(filt_sub)
            node.create_subscription(Imu, f"/{BOT}/imu", lambda m: _rec_imu(raw_rows, m, None, raw_gids_discovered), qos)
            node.create_subscription(Imu, f"/{BOT}/imu/data_filtered", lambda m: _rec_imu(filt_rows, m, None, filt_gids_discovered), qos)

        t_end = time.monotonic() + args.duration_s
        while time.monotonic() < t_end:
            if use_take:
                for sub_obj, tgt, fb in ((raw_sub, raw_rows, raw_gids_discovered), (filt_sub, filt_rows, filt_gids_discovered)):
                    for _ in range(100):
                        res = sub_obj.handle.take_message(Imu, False)
                        if res is None:
                            break
                        msg, minfo = res
                        _rec_imu(tgt, msg, minfo, fb)
            else:
                rclpy.spin_once(node, timeout_sec=0.002)
            rclpy.spin_once(node_stats, timeout_sec=0.002)

        stop_evt.set()
        _kill_pg(gz_sub, 3.0)
        gz_thr.join(timeout=2.0)
        node_stats.destroy_node()
        node.destroy_node()
        rclpy.shutdown()

        # Persist compact raw provenance JSONLs
        for nm, arr in (("gz_native_imu.jsonl", gz_rows), ("ros_raw_imu.jsonl", raw_rows), ("ros_filtered_imu.jsonl", filt_rows)):
            with open(out_dir / nm, "w") as f:
                for r in arr:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
        (out_dir / "fuser_imu_stats.json").write_text(json.dumps(stats_rows, indent=2))

        summaries = [
            _analyze_stream("1_native_gz_imu", f"/{BOT}/imu", gz_rows, args.tag),
            _analyze_stream("2_ros_raw_imu", f"/{BOT}/imu", raw_rows, args.tag),
            _analyze_stream("3_ros_filtered_imu", f"/{BOT}/imu/data_filtered", filt_rows, args.tag),
        ]
        # Stage 4: fuser_node imu_stats delta across capture
        if len(stats_rows) >= 2:
            s0, s1 = stats_rows[0], stats_rows[-1]
            drx = s1["rx"] - s0["rx"]
            dint = s1["integrate"] - s0["integrate"]
            ddup = s1["dup"] - s0["dup"]
            drev = s1["rev"] - s0["rev"]
            dinv = s1["invalid"] - s0["invalid"]
            dcr = s1["clock_reset"] - s0["clock_reset"]
            ds_sim = s1["sim_s"] - s0["sim_s"]
            summaries.append({
                "tag": args.tag, "stage": "4_fuser_imu_stats", "topic": f"/{BOT}/fuser/imu_stats",
                "n": drx, "distinct_ts": dint, "dup_msgs": ddup, "dup_groups": -1,
                "dup_identical": -1, "dup_conflicting": -1, "revs_total": drev,
                "revs_intra_gid": -1, "revs_cross_gid": -1, "clock_resets": dcr,
                "n_gids": -1, "gids": f"sum_dt={s1['sum_dt_s'] - s0['sum_dt_s']:.3f}|inv={dinv}",
                "max_mult": -1, "frame_ids": "imu_link", "span_s": round(ds_sim, 4),
                "max_gap_s": -1, "rate_sim_hz": round(dint / ds_sim, 2) if ds_sim > 0 else 0.0,
            })

        # Stage 5: recorder input echo (filtered vs raw publisher counts)
        # Note: tag `gids` field with discovered DDS publisher GIDs for full provenance.
        for s in summaries:
            if s["stage"] == "2_ros_raw_imu":
                s["n_gids"] = pub_count_raw
                s["gids"] = "|".join(raw_gids_discovered)
            elif s["stage"] == "3_ros_filtered_imu":
                s["n_gids"] = pub_count_filt
                s["gids"] = "|".join(filt_gids_discovered)
        meta = {
            "tag": args.tag,
            "gz_imu_pubs": gz_pubs,
            "ros_imu_pubs": pub_count_raw,
            "ros_imu_gids": raw_gids_discovered,
            "ros_filt_pubs": pub_count_filt,
            "ros_filt_gids": filt_gids_discovered,
            "use_take_message_gid": use_take,
            "odom_msgs": odom_n[0],
            "fuser_stats_first": stats_rows[0] if stats_rows else None,
            "fuser_stats_last": stats_rows[-1] if stats_rows else None,
            "summaries": summaries,
        }
        (out_dir / "summary.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2), flush=True)

        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            write_hdr = not args.csv.exists()
            fields = list(summaries[0].keys())
            with open(args.csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if write_hdr:
                    w.writeheader()
                for s in summaries:
                    w.writerow(s)
    finally:
        stop_evt.set()
        _kill_pg(gz_sub, 3.0)
        for p in reversed(procs):
            _kill_pg(p, 5.0)
        rm = _remove_gz(BOT)
        time.sleep(1.0)
        absent = not _dynamic_pose_has(BOT)
        print(f"[{args.tag}] remove={rm} absent={absent} gz_imu_pubs_post={_gz_pub_count(f'/{BOT}/imu')}", flush=True)
        # Save post-cleanup marker
        meta_path = out_dir / "summary.json"
        if meta_path.exists():
            m = json.loads(meta_path.read_text())
            m["beta_absent_post"] = absent
            m["gz_imu_pubs_post"] = _gz_pub_count(f"/{BOT}/imu")
            meta_path.write_text(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
