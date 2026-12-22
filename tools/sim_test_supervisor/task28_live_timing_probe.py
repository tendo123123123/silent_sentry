#!/usr/bin/env python3
"""Task 28 P2/P3: Bounded read-only live Gazebo timing, odometry-accounting, and
canonical TRN-to-fuser event probe.

Records source header.stamp, ROS /clock reception time, and monotonic wall time
for every message across:
  /joint_states, /imu, /imu/data_filtered, /terramechanic_odom,
  /odometry/filtered, /trn/eval_diag, /fuser/correction_diag, /tf,
  and evaluation-only /ground_truth/pose.

Never feeds ground truth into localization or control.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage


def stamp_s(msg) -> float | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None:
        return None
    if st.sec == 0 and st.nanosec == 0:
        return None
    return st.sec + st.nanosec * 1e-9


def stamp_ns(msg) -> int | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None or (st.sec == 0 and st.nanosec == 0):
        return None
    return int(st.sec) * 1_000_000_000 + int(st.nanosec)


def timing_stats(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    ts = [float(r[key]) for r in rows if r.get(key) is not None]
    if not ts:
        return {
            "count": 0, "dups": 0, "zero_dt": 0, "neg_dt": 0, "clock_resets": 0,
            "dt_p50_s": None, "dt_p95_s": None, "dt_p99_s": None,
            "dt_min_s": None, "dt_max_s": None, "span_s": None,
        }
    dts = [ts[i] - ts[i - 1] for i in range(1, len(ts))]
    dups = sum(1 for d in dts if abs(d) < 1e-12)
    zdt = sum(1 for d in dts if d == 0.0)
    ndt = sum(1 for d in dts if d < 0.0)
    resets = sum(1 for d in dts if d < -1.0)
    pos = sorted(d for d in dts if d > 0.0)
    def pct(arr, q):
        if not arr:
            return None
        return round(arr[min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))], 6)
    return {
        "count": len(ts),
        "dups": dups,
        "zero_dt": zdt,
        "neg_dt": ndt,
        "clock_resets": resets,
        "dt_p50_s": pct(pos, 0.50),
        "dt_p95_s": pct(pos, 0.95),
        "dt_p99_s": pct(pos, 0.99),
        "dt_min_s": round(min(pos), 6) if pos else None,
        "dt_max_s": round(max(pos), 6) if pos else None,
        "span_s": round(ts[-1] - ts[0], 4) if len(ts) > 1 else 0.0,
    }


def sample_node_resources() -> list[dict[str, Any]]:
    res = subprocess.run(
        ["ps", "-eo", "pid,rss,pcpu,etime,comm,args"],
        capture_output=True, text=True, check=False,
    )
    out = []
    targets = ("terramechanic_odometry", "fuser_node", "trn_node", "dem_builder_node", "ackermann_twist")
    for line in res.stdout.splitlines()[1:]:
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        if any(t in parts[5] for t in targets) and "grep" not in parts[5]:
            out.append({
                "pid": int(parts[0]),
                "rss_mib": round(int(parts[1]) / 1024.0, 2),
                "cpu_pct": float(parts[2]),
                "etime": parts[3],
                "comm": parts[4],
            })
    return out


class TimingProbeNode(Node):
    def __init__(self, drive: bool = True):
        super().__init__(
            "task28_timing_probe",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.drive = drive
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10) if drive else None
        self.streams: dict[str, list[dict[str, Any]]] = {
            "joint_states": [],
            "imu_raw": [],
            "imu_filtered": [],
            "terramechanic_odom": [],
            "odometry_filtered": [],
            "trn_eval_diag": [],
            "fuser_corr_diag": [],
            "tf_map_odom": [],
            "tf_odom_base": [],
            "ground_truth_pose": [],
        }
        self._js_pos_prev: dict[str, float] = {}
        self._raw_wheel_arc_m = {"left": 0.0, "right": 0.0}
        self._r_eff_live: float | None = None
        be = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)

        self.create_subscription(JointState, "/joint_states", self._js_cb, 100)
        self.create_subscription(Imu, "/imu", self._imu_raw_cb, 100)
        self.create_subscription(Imu, "/imu/data_filtered", self._imu_filt_cb, 100)
        self.create_subscription(Odometry, "/terramechanic_odom", self._terra_cb, 100)
        self.create_subscription(Odometry, "/odometry/filtered", self._filt_cb, 100)
        self.create_subscription(String, "/trn/eval_diag", self._trn_cb, 50)
        self.create_subscription(String, "/fuser/correction_diag", self._fuser_cb, 50)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 100)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)

    def _clk(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _js_cb(self, msg: JointState):
        s = stamp_s(msg)
        r = self._clk()
        m = time.monotonic()
        pos_map = {n: float(p) for n, p in zip(msg.name, msg.position)}
        for side, jn in (("left", "base_back_left_wheel_joint"), ("right", "base_back_right_wheel_joint")):
            if jn in pos_map:
                p = pos_map[jn]
                if side in self._js_pos_prev:
                    d = math.atan2(math.sin(p - self._js_pos_prev[side]), math.cos(p - self._js_pos_prev[side]))
                    self._raw_wheel_arc_m[side] += abs(d)
                self._js_pos_prev[side] = p
        self.streams["joint_states"].append({"src": s, "recv": r, "mono": m})

    def _imu_raw_cb(self, msg: Imu):
        self.streams["imu_raw"].append({"src": stamp_s(msg), "recv": self._clk(), "mono": time.monotonic()})

    def _imu_filt_cb(self, msg: Imu):
        self.streams["imu_filtered"].append({"src": stamp_s(msg), "recv": self._clk(), "mono": time.monotonic()})

    def _terra_cb(self, msg: Odometry):
        self.streams["terramechanic_odom"].append({
            "src": stamp_s(msg), "recv": self._clk(), "mono": time.monotonic(),
            "x": round(float(msg.pose.pose.position.x), 5),
            "y": round(float(msg.pose.pose.position.y), 5),
            "vx": round(float(msg.twist.twist.linear.x), 5),
            "wz": round(float(msg.twist.twist.angular.z), 5),
        })

    def _filt_cb(self, msg: Odometry):
        self.streams["odometry_filtered"].append({
            "src": stamp_s(msg), "recv": self._clk(), "mono": time.monotonic(),
            "x": round(float(msg.pose.pose.position.x), 5),
            "y": round(float(msg.pose.pose.position.y), 5),
            "vx": round(float(msg.twist.twist.linear.x), 5),
        })

    def _trn_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            d = {"raw": msg.data}
        d["recv_sim_s"] = self._clk()
        d["recv_mono_s"] = time.monotonic()
        self.streams["trn_eval_diag"].append(d)

    def _fuser_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
        except Exception:
            d = {"raw": msg.data}
        d["recv_sim_s"] = self._clk()
        d["recv_mono_s"] = time.monotonic()
        self.streams["fuser_corr_diag"].append(d)

    def _tf_cb(self, msg: TFMessage):
        r = self._clk()
        m = time.monotonic()
        for tr in msg.transforms:
            key = f"{tr.header.frame_id}->{tr.child_frame_id}"
            s = stamp_s(tr)
            if key == "map->odom":
                self.streams["tf_map_odom"].append({"src": s, "recv": r, "mono": m})
            elif key == "odom->base_footprint":
                self.streams["tf_odom_base"].append({"src": s, "recv": r, "mono": m})

    def _gt_cb(self, msg: Pose):
        p = msg.position
        self.streams["ground_truth_pose"].append({
            "src": None, "recv": self._clk(), "mono": time.monotonic(),
            "x": round(float(p.x), 5), "y": round(float(p.y), 5), "z": round(float(p.z), 5),
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = TimingProbeNode(drive=True)
    try:
        # Wait for all core streams
        tw0 = time.monotonic()
        while time.monotonic() - tw0 < 20.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (node.streams["joint_states"] and node.streams["terramechanic_odom"]
                    and node.streams["odometry_filtered"] and node.streams["ground_truth_pose"]):
                break
        # Reset streams at t0 for clean phase accounting
        for k in node.streams:
            node.streams[k].clear()
        node._js_pos_prev.clear()
        node._raw_wheel_arc_m = {"left": 0.0, "right": 0.0}

        t0 = node._clk()
        res_start = sample_node_resources()
        # Phases: (dur_s, vx, wz, label)
        phases = [
            (10.0, 0.0, 0.0, "stationary_start"),
            (35.0, 0.5, 0.0, "straight_0p5"),
            (10.0, 0.4, 0.25, "turn_left"),
            (25.0, 0.5, 0.0, "straight_post_turn"),
            (8.0, 0.0, 0.0, "stationary_end"),
        ]
        tw_cap = time.monotonic()
        for dur, vx, wz, lbl in phases:
            p0 = node._clk()
            tw = Twist()
            tw.linear.x = vx
            tw.angular.z = wz
            while (node._clk() - p0) < dur and (time.monotonic() - tw_cap) < 180.0:
                if node.cmd_pub is not None:
                    node.cmd_pub.publish(tw)
                rclpy.spin_once(node, timeout_sec=0.01)
        # Guaranteed zero command
        z = Twist()
        for _ in range(10):
            if node.cmd_pub is not None:
                node.cmd_pub.publish(z)
            rclpy.spin_once(node, timeout_sec=0.02)
        t_end = node._clk()
        res_end = sample_node_resources()

        # Per-stream timing stats
        stream_report = {}
        for name in ("joint_states", "imu_raw", "imu_filtered", "terramechanic_odom", "odometry_filtered", "tf_map_odom", "tf_odom_base", "ground_truth_pose"):
            rows = node.streams[name]
            stream_report[name] = {
                "source": timing_stats(rows, "src"),
                "reception_sim": timing_stats(rows, "recv"),
                "reception_mono": timing_stats(rows, "mono"),
            }
            # Skew recv - src
            skews = [r["recv"] - r["src"] for r in rows if r.get("src") is not None and r.get("recv") is not None]
            if skews:
                arr = sorted(skews)
                stream_report[name]["recv_minus_src_s"] = {
                    "min": round(arr[0], 6),
                    "p50": round(arr[len(arr) // 2], 6),
                    "p95": round(arr[int(0.95 * (len(arr) - 1))], 6),
                    "max": round(arr[-1], 6),
                    "neg_count": sum(1 for x in arr if x < 0.0),
                }

        # Canonical TRN-to-fuser accounting
        trn_ev = node.streams["trn_eval_diag"]
        fus_ev = node.streams["fuser_corr_diag"]
        outcome_counts: dict[str, int] = {}
        pub_keys: dict[int, dict[str, Any]] = {}
        unique_grids = set()
        for e in trn_ev:
            oc = str(e.get("outcome", "UNKNOWN"))
            outcome_counts[oc] = outcome_counts.get(oc, 0) + 1
            if e.get("grid_id") is not None:
                unique_grids.add(e["grid_id"])
            if e.get("published") and e.get("corr_pub_ns") is not None:
                pub_keys[int(e["corr_pub_ns"])] = e

        fuser_src_counts: dict[str, int] = {}
        fuser_trn_applied = 0
        fuser_trn_gated = 0
        matched_keys = set()
        unmatched_fuser = 0
        for f in fus_ev:
            src = str(f.get("src", "UNKNOWN"))
            fuser_src_counts[src] = fuser_src_counts.get(src, 0) + 1
            if src == "trn" and f.get("trn_fac"):
                fuser_trn_applied += 1
                sns = f.get("src_ns")
                if sns is not None and int(sns) in pub_keys:
                    matched_keys.add(int(sns))
                else:
                    unmatched_fuser += 1
            elif src == "trn_gated" or f.get("gated"):
                fuser_trn_gated += 1
                sns = f.get("src_ns")
                if sns is not None and int(sns) in pub_keys:
                    matched_keys.add(int(sns))
                else:
                    unmatched_fuser += 1

        # Displacement comparison (GT vs /terramechanic_odom vs /odometry/filtered vs raw wheel arc)
        def path_len(rows, xk="x", yk="y"):
            return round(sum(math.hypot(rows[i][xk] - rows[i - 1][xk], rows[i][yk] - rows[i - 1][yk]) for i in range(1, len(rows))), 4) if len(rows) > 1 else 0.0

        # Use bekker r_eff from production config
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from task28_audit_and_synth import load_production_terramechanic_config
        cfg, _ = load_production_terramechanic_config()
        from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore
        r_eff = TerramechanicOdometryCore(cfg).r_eff
        avg_wheel_arc_m = 0.5 * (node._raw_wheel_arc_m["left"] + node._raw_wheel_arc_m["right"]) * r_eff

        summary = {
            "sim_duration_s": round(t_end - t0, 3),
            "r_eff_m": round(r_eff, 6),
            "displacement_comparison": {
                "gt_path_m": path_len(node.streams["ground_truth_pose"]),
                "raw_wheel_arc_avg_m": round(avg_wheel_arc_m, 4),
                "terramechanic_odom_path_m": path_len(node.streams["terramechanic_odom"]),
                "odometry_filtered_path_m": path_len(node.streams["odometry_filtered"]),
            },
            "streams": stream_report,
            "trn_accounting": {
                "total_eval_diag_msgs": len(trn_ev),
                "unique_grid_ids": len(unique_grids),
                "outcome_counts": outcome_counts,
                "published_corrections": len(pub_keys),
                "fuser_total_diag_msgs": len(fus_ev),
                "fuser_src_counts": fuser_src_counts,
                "fuser_trn_applied": fuser_trn_applied,
                "fuser_trn_gated": fuser_trn_gated,
                "canonical_matched_pub_keys": len(matched_keys),
                "unmatched_pub_keys": len(pub_keys) - len(matched_keys),
                "unmatched_fuser_trn": unmatched_fuser,
            },
            "resources_start": res_start,
            "resources_end": res_end,
        }
        (args.out_dir / "live_timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        # Save compact per-stream JSONL subsets for plotting if needed
        (args.out_dir / "trn_eval_diag.jsonl").write_text("\n".join(json.dumps(r) for r in trn_ev) + "\n")
        (args.out_dir / "fuser_corr_diag.jsonl").write_text("\n".join(json.dumps(r) for r in fus_ev) + "\n")
        print(json.dumps(summary, indent=2))
    finally:
        if node.cmd_pub is not None:
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
