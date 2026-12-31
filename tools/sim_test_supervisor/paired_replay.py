#!/usr/bin/env python3
"""Deterministic paired sensor-stream replay harness for SE3FuserCore / fuser_node.

Replays an exact recorded `fuser_stream.jsonl` (IMU + wheel + optional TRN + /clock)
into a fresh `fuser_node` on an isolated ROS_DOMAIN_ID so terrain-ON, terrain-OFF,
and zero-TRN-publisher conditions receive the IDENTICAL upstream sensor sequence.

Ground truth is never published or consumed by fuser_node.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from std_msgs.msg import String


def _set_stamp(stamp, ns: int) -> None:
    stamp.sec = int(ns // 1_000_000_000)
    stamp.nanosec = int(ns % 1_000_000_000)


class StreamReplayNode(Node):
    def __init__(self, out_dir: Path) -> None:
        super().__init__("fuser_stream_replayer")
        self.clk_pub = self.create_publisher(Clock, "/clock", 20)
        self.imu_pub = self.create_publisher(Imu, "/imu/data_filtered", 50)
        self.whl_pub = self.create_publisher(Odometry, "/terramechanic_odom", 50)
        self.trn_pub = self.create_publisher(PoseWithCovarianceStamped, "/trn/global_correction", 20)
        self.create_subscription(Odometry, "/odometry/filtered", self._odom_cb, 50)
        self.create_subscription(String, "/fuser/correction_diag", self._diag_cb, 50)
        self.out_dir = out_dir
        self.diags: List[Dict] = []
        self.odoms: List[Dict] = []
        self.lock = threading.Lock()
        self.last_clk_ns = 0

    def _odom_cb(self, m: Odometry) -> None:
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        with self.lock:
            self.odoms.append({
                "ns": m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec,
                "x": p.x, "y": p.y, "z": p.z,
                "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w,
            })

    def _diag_cb(self, m: String) -> None:
        try:
            d = json.loads(m.data)
        except Exception as e:
            d = {"parse_error": str(e)}
        with self.lock:
            self.diags.append(d)

    def publish_event(self, ev: Dict, send_trn: bool) -> None:
        ns = ev.get("s") or ev.get("r")
        if ns is None:
            return
        if ns > self.last_clk_ns:
            self.last_clk_ns = ns
            cm = Clock()
            _set_stamp(cm.clock, ns)
            self.clk_pub.publish(cm)
        t = ev["t"]
        if t == "imu":
            im = Imu()
            _set_stamp(im.header.stamp, ns)
            im.header.frame_id = "imu_link"
            im.orientation.x, im.orientation.y, im.orientation.z, im.orientation.w = ev["q"]
            im.linear_acceleration.x, im.linear_acceleration.y, im.linear_acceleration.z = ev["a"]
            im.angular_velocity.x, im.angular_velocity.y, im.angular_velocity.z = ev["w"]
            self.imu_pub.publish(im)
        elif t == "whl":
            om = Odometry()
            _set_stamp(om.header.stamp, ns)
            om.header.frame_id = "odom"
            om.child_frame_id = "base_footprint"
            om.twist.twist.linear.x = float(ev["vx"])
            om.twist.twist.angular.z = float(ev["wz"])
            self.whl_pub.publish(om)
        elif t == "trn" and send_trn:
            tm = PoseWithCovarianceStamped()
            _set_stamp(tm.header.stamp, ns)
            tm.header.frame_id = "map"
            tm.pose.pose.position.x, tm.pose.pose.position.y, tm.pose.pose.position.z = ev["p"]
            tm.pose.pose.orientation.x, tm.pose.pose.orientation.y, tm.pose.pose.orientation.z, tm.pose.pose.orientation.w = ev["q"]
            tm.pose.covariance = [float(v) for v in ev["c"]]
            self.trn_pub.publish(tm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=("trn_on", "trn_off", "no_trn_pub"), required=True)
    ap.add_argument("--domain-id", default="77")
    ap.add_argument("--speed", type=float, default=20.0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["ROS_DOMAIN_ID"] = str(args.domain_id)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"

    events = [json.loads(l) for l in Path(args.stream).read_text().splitlines() if l.strip()]
    enable_trn = "true" if args.mode != "trn_off" else "false"
    send_trn = (args.mode != "no_trn_pub")

    cfg_path = Path("src/2_ugv_fleet_brain/ugv_localization/config/factor_graph.yaml")
    cmd = [
        "ros2", "run", "ugv_estimation", "fuser_node",
        "--ros-args",
        "-r", "__node:=factor_graph_fuser",
        "--params-file", str(cfg_path),
        "-p", "use_sim_time:=true",
        "-p", "publish_diagnostics:=true",
        "-p", f"enable_trn_factors:={enable_trn}",
    ]
    log_f = open(out / "fuser_replay.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)

    try:
        # Configure & activate lifecycle node
        time.sleep(1.5)
        subprocess.run(["ros2", "lifecycle", "set", "/factor_graph_fuser", "configure"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["ros2", "lifecycle", "set", "/factor_graph_fuser", "activate"], check=True, stdout=subprocess.DEVNULL)

        rclpy.init()
        node = StreamReplayNode(out)
        spin_t = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
        spin_t.start()
        time.sleep(0.5)

        t_prev = None
        sent_counts = {"imu": 0, "whl": 0, "trn": 0}
        for ev in events:
            ns = ev.get("s") or ev.get("r")
            if ns is None:
                continue
            if t_prev is not None and ns > t_prev:
                dt = (ns - t_prev) * 1e-9 / max(args.speed, 1.0)
                if dt > 0.0:
                    time.sleep(min(dt, 0.02))
            t_prev = ns
            node.publish_event(ev, send_trn=send_trn)
            if ev["t"] in sent_counts and (ev["t"] != "trn" or send_trn):
                sent_counts[ev["t"]] += 1

        time.sleep(0.6)
        with node.lock:
            (out / "fuser_correction_diags.jsonl").write_text(
                "\n".join(json.dumps(d) for d in node.diags) + ("\n" if node.diags else "")
            )
            (out / "replay_summary.json").write_text(json.dumps({
                "mode": args.mode,
                "enable_trn_factors": enable_trn == "true",
                "send_trn": send_trn,
                "events_in_stream": len(events),
                "sent_counts": sent_counts,
                "fuser_diags_received": len(node.diags),
                "trn_factors_inserted": sum(1 for d in node.diags if d.get("trn_fac") is True),
                "local_keyframes": sum(1 for d in node.diags if d.get("src") == "local"),
                "mahal_gated": sum(1 for d in node.diags if d.get("gated") is True),
            }, indent=2) + "\n")
        rclpy.shutdown()
        spin_t.join(timeout=2.0)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
    print(f"Replay {args.mode} complete -> {out}")


if __name__ == "__main__":
    main()
