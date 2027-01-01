#!/usr/bin/env python3
"""Task 66 P3 — Controlled filtered odometry timestamp integrity runner.

Runs clean `1bot_beta` and `2bot_beta_gamma` (reporting 3-robot blocked if zombie
`alpha` persists in `thar_desert`), measuring:
  - observed RTF
  - wall-time & sim-time publication rates
  - distinct timestamps, duplicate messages, duplicate groups, reversals
  - max duplicate multiplicity
  - max same-stamp position, orientation (quat angle), twist, and covariance diffs
  - publisher count and discovered DDS GIDs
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
from collections import Counter, defaultdict
from pathlib import Path

import yaml

WORLD = "thar_desert"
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


def _quat_angle_deg(q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]) -> float:
    dot = abs(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3])
    dot = min(1.0, max(0.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _sample_rtf(stop_evt: threading.Event, out: list[float]) -> None:
    while not stop_evt.is_set():
        try:
            r = subprocess.run(
                ["gz", "topic", "-e", "-n", "1", "-t", f"/world/{WORLD}/stats"],
                capture_output=True, text=True, timeout=3.0,
            )
            m = re.search(r"real_time_factor:\s*([0-9.]+)", r.stdout)
            if m:
                out.append(float(m.group(1)))
        except Exception:
            pass
        time.sleep(0.5)


def run_config(cfg_name: str, bots: list[tuple[str, float, float, float]], duration_s: float, out_root: Path, cyclone_xml: str) -> tuple[list[dict], list[dict]]:
    cfg_dir = out_root / cfg_name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for bot, *_ in bots:
        if _dynamic_pose_has(bot):
            raise RuntimeError(f"{bot} already present before {cfg_name}")

    env = os.environ.copy()
    env["ROS_LOCALHOST_ONLY"] = "1"
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if cyclone_xml and Path(cyclone_xml).exists():
        env["CYCLONEDDS_URI"] = f"file://{cyclone_xml}"
        os.environ["CYCLONEDDS_URI"] = f"file://{cyclone_xml}"

    clk_yaml = cfg_dir / "fleet_clock_bridge.yaml"
    clk_yaml.write_text(
        "- direction: GZ_TO_ROS\n  gz_topic_name: /clock\n  gz_type_name: gz.msgs.Clock\n"
        "  ros_topic_name: /clock\n  ros_type_name: rosgraph_msgs/msg/Clock\n"
    )
    fg_base = yaml.safe_load((REPO / "src/2_ugv_fleet_brain/ugv_localization/config/factor_graph.yaml").read_text()) or {}

    procs: list[subprocess.Popen] = []
    rtf_samples: list[float] = []
    stop_rtf = threading.Event()
    rtf_thr = threading.Thread(target=_sample_rtf, args=(stop_rtf, rtf_samples), daemon=True)
    ts_rows: list[dict] = []
    dp_rows: list[dict] = []
    try:
        p_clk = subprocess.Popen(
            ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
             "--ros-args", "-r", "__node:=t66_p3_clock", "-p", f"config_file:={clk_yaml}"],
            env=env, preexec_fn=os.setsid,
            stdout=open(cfg_dir / "clock.log", "w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_clk)

        for bot, x, y, z in bots:
            bdir = cfg_dir / bot
            bdir.mkdir(parents=True, exist_ok=True)
            urdf, sdf = _gen_urdf_sdf(bot, bdir)
            sp = _spawn_gz(bot, sdf, x, y, z)
            print(f"[{cfg_name}/{bot}] spawn={sp}", flush=True)
            time.sleep(1.5)
            byaml = bdir / f"gz_bridge_{bot}.yaml"
            byaml.write_text(
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /{bot}/imu\n  gz_type_name: gz.msgs.IMU\n"
                f"  ros_topic_name: imu\n  ros_type_name: sensor_msgs/msg/Imu\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /{bot}/scan\n  gz_type_name: gz.msgs.LaserScan\n"
                f"  ros_topic_name: scan\n  ros_type_name: sensor_msgs/msg/LaserScan\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /{bot}/scan/points\n  gz_type_name: gz.msgs.PointCloudPacked\n"
                f"  ros_topic_name: scan/points\n  ros_type_name: sensor_msgs/msg/PointCloud2\n"
                f"- direction: GZ_TO_ROS\n  gz_topic_name: /model/{bot}/tf\n  gz_type_name: gz.msgs.Pose_V\n"
                f"  ros_topic_name: tf\n  ros_type_name: tf2_msgs/msg/TFMessage\n"
            )
            fg_yaml = bdir / f"fg_{bot}.yaml"
            fg_yaml.write_text(yaml.safe_dump({bot: fg_base}))
            procs.append(subprocess.Popen(
                ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
                 "--ros-args", "-r", f"__ns:=/{bot}", "-r", "__node:=t66_p3_bridge",
                 "-p", f"config_file:={byaml}", "-p", "use_sim_time:=true"],
                env=env, preexec_fn=os.setsid,
                stdout=open(bdir / "bridge.log", "w"), stderr=subprocess.STDOUT,
            ))
            procs.append(subprocess.Popen(
                ["ros2", "run", "imu_filter_madgwick", "imu_filter_madgwick_node",
                 "--ros-args", "-r", f"__ns:=/{bot}", "-r", "__node:=imu_filter_madgwick_node",
                 "-p", "use_sim_time:=true", "-p", "use_mag:=false", "-p", "publish_tf:=false",
                 "-r", f"imu/data_raw:=/{bot}/imu", "-r", "imu/data:=imu/data_filtered"],
                env=env, preexec_fn=os.setsid,
                stdout=open(bdir / "madgwick.log", "w"), stderr=subprocess.STDOUT,
            ))
            procs.append(subprocess.Popen(
                ["ros2", "run", "ugv_estimation", "fuser_node",
                 "--ros-args", "-r", f"__ns:=/{bot}", "-r", "__node:=factor_graph_fuser",
                 "--params-file", str(fg_yaml),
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
                stdout=open(bdir / "fuser.log", "w"), stderr=subprocess.STDOUT,
            ))

        time.sleep(2.5)
        for bot, *_ in bots:
            for tr in ("configure", "activate"):
                for _ in range(3):
                    rc = subprocess.run(
                        ["ros2", "lifecycle", "set", "--no-daemon", f"/{bot}/factor_graph_fuser", tr],
                        env=env, capture_output=True, text=True, timeout=10.0,
                    )
                    if rc.returncode == 0 and "successful" in (rc.stdout + rc.stderr).lower():
                        break
                    time.sleep(1.0)
        time.sleep(2.0)

        pub_meta: dict[str, tuple[int, list[str]]] = {}
        for bot, *_ in bots:
            info = subprocess.run(
                ["ros2", "topic", "info", "-v", "--no-daemon", f"/{bot}/odometry/filtered"],
                env=env, capture_output=True, text=True, timeout=6.0,
            ).stdout
            mc = re.search(r"Publisher count:\s*(\d+)", info)
            gids = re.findall(r"Endpoint type: PUBLISHER\s*\nGID:\s*([0-9a-f.]+)", info)
            pub_meta[bot] = (int(mc.group(1)) if mc else -1, gids)

        import rclpy
        from nav_msgs.msg import Odometry

        rclpy.init()
        node = rclpy.create_node(f"t66_p3_rec_{cfg_name}")
        recs: dict[str, list[dict]] = {b: [] for b, *_ in bots}

        def _make_cb(bot: str):
            def _cb(msg: Odometry) -> None:
                st = msg.header.stamp
                ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                tl = msg.twist.twist.linear
                ta = msg.twist.twist.angular
                recs[bot].append({
                    "stamp_ns": ns,
                    "mono_ns": time.monotonic_ns(),
                    "pos": (float(p.x), float(p.y), float(p.z)),
                    "ori": (float(q.x), float(q.y), float(q.z), float(q.w)),
                    "tw": (float(tl.x), float(tl.y), float(tl.z), float(ta.x), float(ta.y), float(ta.z)),
                    "pcov": [float(v) for v in msg.pose.covariance],
                    "tcov": [float(v) for v in msg.twist.covariance],
                })
            return _cb

        for bot, *_ in bots:
            node.create_subscription(Odometry, f"/{bot}/odometry/filtered", _make_cb(bot), 100)

        rtf_thr.start()
        t0 = time.monotonic()
        t_end = t0 + duration_s
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.01)
        wall_dur = time.monotonic() - t0
        stop_rtf.set()
        rtf_thr.join(timeout=3.0)
        node.destroy_node()
        rclpy.shutdown()

        rtf_mean = sum(rtf_samples) / len(rtf_samples) if rtf_samples else 0.0
        for bot, *_ in bots:
            arr = recs[bot]
            (cfg_dir / bot / "filtered_odom_samples.json").write_text(json.dumps(arr))
            n = len(arr)
            cnt = Counter(r["stamp_ns"] for r in arr)
            distinct = len(cnt)
            dups = n - distinct
            revs = sum(1 for i in range(1, n) if arr[i]["stamp_ns"] < arr[i - 1]["stamp_ns"])
            span_sim = (max(cnt) - min(cnt)) * 1e-9 if distinct >= 2 else 0.0
            max_mult = max(cnt.values()) if cnt else 0
            by_ts: dict[int, list[dict]] = defaultdict(list)
            for r in arr:
                by_ts[r["stamp_ns"]].append(r)

            dup_groups = 0
            a_id = b_tw = c_po = d_cv = e_inv = 0
            max_dp = max_do = max_dt = max_dc = 0.0
            for _, grp in by_ts.items():
                if len(grp) < 2:
                    continue
                dup_groups += 1
                bad = any(not all(math.isfinite(x) for x in g["pos"] + g["ori"] + g["tw"]) for g in grp)
                if bad:
                    e_inv += 1
                    continue
                g0 = grp[0]
                ldp = ldo = ldt = ldc = 0.0
                for g in grp[1:]:
                    ldp = max(ldp, math.sqrt(sum((g["pos"][k] - g0["pos"][k]) ** 2 for k in range(3))))
                    ldo = max(ldo, _quat_angle_deg(g["ori"], g0["ori"]))
                    ldt = max(ldt, max(abs(g["tw"][k] - g0["tw"][k]) for k in range(6)))
                    ldc = max(ldc, max(abs(g["pcov"][k] - g0["pcov"][k]) for k in range(36)), max(abs(g["tcov"][k] - g0["tcov"][k]) for k in range(36)))
                max_dp = max(max_dp, ldp)
                max_do = max(max_do, ldo)
                max_dt = max(max_dt, ldt)
                max_dc = max(max_dc, ldc)
                if ldp > 1e-9 or ldo > 1e-6:
                    c_po += 1
                elif ldt > 1e-9:
                    b_tw += 1
                elif ldc > 1e-12:
                    d_cv += 1
                else:
                    a_id += 1

            pub_cnt, gids = pub_meta[bot]
            ts_rows.append({
                "config": cfg_name, "n_robots": len(bots), "robot": bot,
                "pub_count": pub_cnt, "pub_gids": "|".join(gids),
                "n_msgs": n, "distinct_ts": distinct, "dup_msgs": dups,
                "dup_pct": round(100.0 * dups / n, 2) if n else 0.0,
                "dup_groups": dup_groups, "revs": revs, "max_mult": max_mult,
                "rtf_mean": round(rtf_mean, 4),
                "rate_wall_hz": round(n / wall_dur, 2) if wall_dur > 0 else 0.0,
                "rate_sim_hz": round(n / span_sim, 2) if span_sim > 0 else 0.0,
                "span_sim_s": round(span_sim, 3),
                "predicted_dup_pct_100_1m_rtf": round(max(0.0, 100.0 * (1.0 - rtf_mean)), 2),
                "status": "MEASURED",
            })
            dp_rows.append({
                "config": cfg_name, "robot": bot, "dup_groups": dup_groups,
                "A_identical": a_id, "B_pose_same_twist_chg": b_tw,
                "C_pose_chg": c_po, "D_cov_only": d_cv, "E_invalid": e_inv,
                "max_pos_diff_m": round(max_dp, 8),
                "max_ori_diff_deg": round(max_do, 6),
                "max_twist_diff": round(max_dt, 8),
                "max_cov_diff": round(max_dc, 8),
            })
    finally:
        stop_rtf.set()
        for p in reversed(procs):
            _kill_pg(p, 5.0)
        for bot, *_ in bots:
            _remove_gz(bot)
        time.sleep(1.0)
        for bot, *_ in bots:
            print(f"[{cfg_name}/{bot}] absent_post={not _dynamic_pose_has(bot)}", flush=True)
    return ts_rows, dp_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=float, default=15.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ts-csv", type=Path, required=True)
    ap.add_argument("--dp-csv", type=Path, required=True)
    ap.add_argument("--cyclone-xml", default="/tmp/ss_cyclone_fleet3.xml")
    args = ap.parse_args()

    all_ts: list[dict] = []
    all_dp: list[dict] = []

    t1, d1 = run_config("1bot_beta", [("beta", 5.0, 0.0, 9.15)], args.duration_s, args.out_dir, args.cyclone_xml)
    all_ts.extend(t1); all_dp.extend(d1)

    t2, d2 = run_config("2bot_beta_gamma", [("beta", 5.0, 0.0, 9.15), ("gamma", 300.0, 5.0, 10.25)], args.duration_s, args.out_dir, args.cyclone_xml)
    all_ts.extend(t2); all_dp.extend(d2)

    if _dynamic_pose_has("alpha"):
        all_ts.append({
            "config": "3bot_BLOCKED_alpha", "n_robots": 3, "robot": "alpha+beta+gamma",
            "pub_count": "", "pub_gids": "", "n_msgs": 0, "distinct_ts": 0, "dup_msgs": 0,
            "dup_pct": "", "dup_groups": 0, "revs": 0, "max_mult": 0,
            "rtf_mean": "", "rate_wall_hz": "", "rate_sim_hz": "", "span_sim_s": "",
            "predicted_dup_pct_100_1m_rtf": "",
            "status": "BLOCKED_ZOMBIE_ALPHA_ACTIVE_IMU",
        })

    for path, rows in ((args.ts_csv, all_ts), (args.dp_csv, all_dp)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({"ts": all_ts, "dp": all_dp}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
