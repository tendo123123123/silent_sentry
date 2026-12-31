#!/usr/bin/env python3
"""Task 29 P3/P4/P5 + RViz Addendum: Clean phase-separated live Gazebo probe.

Captures ALL 9 core streams + production-node /terramechanic/timing_diag +
stall/zupt/slip flags + phase boundaries, AND saves raw /joint_states +
/imu/data_filtered locally for identical-input offline replay (P5).
Ground truth is strictly evaluation-only.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import rclpy
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64, String
from tf2_msgs.msg import TFMessage


def st_ns(msg) -> int | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None or (st.sec == 0 and st.nanosec == 0):
        return None
    return int(st.sec) * 1_000_000_000 + int(st.nanosec)


def path_2d(pts: list[dict], xk="x", yk="y") -> float:
    return sum(math.hypot(pts[i][xk] - pts[i - 1][xk], pts[i][yk] - pts[i - 1][yk]) for i in range(1, len(pts))) if len(pts) > 1 else 0.0


def path_3d(pts: list[dict]) -> float:
    return sum(math.sqrt((pts[i]["x"] - pts[i - 1]["x"]) ** 2 + (pts[i]["y"] - pts[i - 1]["y"]) ** 2 + (pts[i]["z"] - pts[i - 1]["z"]) ** 2) for i in range(1, len(pts))) if len(pts) > 1 else 0.0


def dt_stats(ns_list: list[int]) -> dict[str, Any]:
    if len(ns_list) < 2:
        return {"count": len(ns_list), "dups": 0, "neg": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    dts = [(ns_list[i] - ns_list[i - 1]) * 1e-6 for i in range(1, len(ns_list))]
    dups = sum(1 for d in dts if d == 0.0)
    neg = sum(1 for d in dts if d < 0.0)
    pos = sorted(d for d in dts if d > 0.0)
    def pct(q):
        return round(pos[min(len(pos) - 1, int(round(q * (len(pos) - 1))))], 3) if pos else None
    return {"count": len(ns_list), "dups": dups, "neg": neg, "p50_ms": pct(0.5), "p95_ms": pct(0.95), "p99_ms": pct(0.99), "max_ms": round(max(pos), 3) if pos else None}


def sample_resources() -> list[dict[str, Any]]:
    res = subprocess.run(["ps", "-eo", "pid,rss,pcpu,comm,args"], capture_output=True, text=True, check=False)
    out = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        if any(k in parts[4] for k in ("terramechanic_odometry", "fuser_node", "trn_node", "dem_builder_node", "rviz2", "robot_state_publisher")) and "grep" not in parts[4]:
            out.append({"pid": int(parts[0]), "rss_mib": round(int(parts[1]) / 1024.0, 2), "cpu_pct": float(parts[2]), "comm": parts[3]})
    return out


class CleanProbeNode(Node):
    def __init__(self):
        super().__init__(
            "task29_clean_probe",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.phase = "warmup"
        self.recording = False
        self.t0_sim = 0.0
        self.js_raw: list[dict[str, Any]] = []
        self.imu_filt_raw: list[dict[str, Any]] = []
        self.imu_raw_ts: list[tuple[int | None, int, int]] = []
        self.terra_rows: list[dict[str, Any]] = []
        self.filt_rows: list[dict[str, Any]] = []
        self.gt_rows: list[dict[str, Any]] = []
        self.cmd_rows: list[dict[str, Any]] = []
        self.clock_ns: list[int] = []
        self.tf_rows: list[dict[str, Any]] = []
        self.prod_diag: list[dict[str, Any]] = []
        self.stall_rows: list[dict[str, Any]] = []
        self.zupt_rows: list[dict[str, Any]] = []
        self.slip_rows: list[dict[str, Any]] = []

        be = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 100)
        self.create_subscription(Imu, "/imu", self._imu_raw_cb, 100)
        self.create_subscription(Imu, "/imu/data_filtered", self._imu_filt_cb, 100)
        self.create_subscription(Odometry, "/terramechanic_odom", self._terra_cb, 100)
        self.create_subscription(Odometry, "/odometry/filtered", self._filt_cb, 100)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 50)
        self.create_subscription(Clock, "/clock", self._clk_cb, be)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 100)
        self.create_subscription(String, "/terramechanic/timing_diag", self._pdiag_cb, 200)
        self.create_subscription(Bool, "/terramechanic/stall_active", self._stall_cb, 50)
        self.create_subscription(Bool, "/terramechanic/zupt_active", self._zupt_cb, 50)
        self.create_subscription(Float64, "/terramechanic/slip_ratio", self._slip_cb, 50)

    def _clk_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _rel_s(self) -> float:
        return self._clk_ns() * 1e-9 - self.t0_sim

    def _js_cb(self, msg: JointState):
        if not self.recording:
            return
        self.js_raw.append({
            "phase": self.phase,
            "src_ns": st_ns(msg),
            "recv_sim_ns": self._clk_ns(),
            "recv_mono_ns": time.monotonic_ns(),
            "name": list(msg.name),
            "pos": [float(v) for v in msg.position],
            "vel": [float(v) for v in msg.velocity],
        })

    def _imu_raw_cb(self, msg: Imu):
        if not self.recording:
            return
        self.imu_raw_ts.append((st_ns(msg), self._clk_ns(), time.monotonic_ns()))

    def _imu_filt_cb(self, msg: Imu):
        if not self.recording:
            return
        self.imu_filt_raw.append({
            "phase": self.phase,
            "src_ns": st_ns(msg),
            "recv_sim_ns": self._clk_ns(),
            "recv_mono_ns": time.monotonic_ns(),
            "q": [float(msg.orientation.x), float(msg.orientation.y), float(msg.orientation.z), float(msg.orientation.w)],
            "w": [float(msg.angular_velocity.x), float(msg.angular_velocity.y), float(msg.angular_velocity.z)],
            "a": [float(msg.linear_acceleration.x), float(msg.linear_acceleration.y), float(msg.linear_acceleration.z)],
        })

    def _terra_cb(self, msg: Odometry):
        if not self.recording:
            return
        self.terra_rows.append({
            "phase": self.phase, "src_ns": st_ns(msg), "recv_sim_ns": self._clk_ns(), "recv_mono_ns": time.monotonic_ns(),
            "x": float(msg.pose.pose.position.x), "y": float(msg.pose.pose.position.y),
            "vx": float(msg.twist.twist.linear.x), "wz": float(msg.twist.twist.angular.z),
        })

    def _filt_cb(self, msg: Odometry):
        if not self.recording:
            return
        self.filt_rows.append({
            "phase": self.phase, "src_ns": st_ns(msg), "recv_sim_ns": self._clk_ns(), "recv_mono_ns": time.monotonic_ns(),
            "x": float(msg.pose.pose.position.x), "y": float(msg.pose.pose.position.y),
            "vx": float(msg.twist.twist.linear.x),
        })

    def _gt_cb(self, msg: Pose):
        if not self.recording:
            return
        p = msg.position
        self.gt_rows.append({
            "phase": self.phase, "recv_sim_ns": self._clk_ns(), "recv_mono_ns": time.monotonic_ns(),
            "x": float(p.x), "y": float(p.y), "z": float(p.z),
        })

    def _cmd_cb(self, msg: Twist):
        if not self.recording:
            return
        self.cmd_rows.append({"phase": self.phase, "t_s": round(self._rel_s(), 4), "vx": float(msg.linear.x), "wz": float(msg.angular.z)})

    def _clk_cb(self, msg: Clock):
        if not self.recording:
            return
        self.clock_ns.append(int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec))

    def _tf_cb(self, msg: TFMessage):
        if not self.recording:
            return
        r = self._clk_ns()
        for tr in msg.transforms:
            self.tf_rows.append({"phase": self.phase, "key": f"{tr.header.frame_id}->{tr.child_frame_id}", "src_ns": st_ns(tr), "recv_sim_ns": r})

    def _pdiag_cb(self, msg: String):
        if not self.recording:
            return
        try:
            d = json.loads(msg.data)
            d["phase"] = self.phase
            self.prod_diag.append(d)
        except Exception:
            pass

    def _stall_cb(self, msg: Bool):
        if self.recording:
            self.stall_rows.append({"phase": self.phase, "t_s": round(self._rel_s(), 4), "val": bool(msg.data)})

    def _zupt_cb(self, msg: Bool):
        if self.recording:
            self.zupt_rows.append({"phase": self.phase, "t_s": round(self._rel_s(), 4), "val": bool(msg.data)})

    def _slip_cb(self, msg: Float64):
        if self.recording:
            self.slip_rows.append({"phase": self.phase, "t_s": round(self._rel_s(), 4), "val": float(msg.data)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--save-replay-inputs", action="store_true")
    ap.add_argument("--duration-scale", type=float, default=1.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = CleanProbeNode()
    try:
        tw0 = time.monotonic()
        while time.monotonic() - tw0 < 20.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.get_clock().now().nanoseconds > 0:
                break
        node.t0_sim = node._clk_ns() * 1e-9
        node.recording = True
        res_start = sample_resources()
        sc = args.duration_scale
        phases = [
            ("stationary_start", 10.0 * sc, 0.0, 0.0),
            ("straight_0p5", 35.0 * sc, 0.5, 0.0),
            ("turn_left", 10.0 * sc, 0.4, 0.25),
            ("straight_post_turn", 25.0 * sc, 0.5, 0.0),
            ("stationary_end", 8.0 * sc, 0.0, 0.0),
        ]
        phase_bounds = []
        tw_cap = time.monotonic()
        for pname, dur, vx, wz in phases:
            node.phase = pname
            p_start = node._rel_s()
            tw = Twist(); tw.linear.x = vx; tw.angular.z = wz
            while (node._rel_s() - p_start) < dur and (time.monotonic() - tw_cap) < 220.0:
                node.cmd_pub.publish(tw)
                rclpy.spin_once(node, timeout_sec=0.01)
            phase_bounds.append({"phase": pname, "t_start_s": round(p_start, 3), "t_end_s": round(node._rel_s(), 3)})
        # Stop command
        z = Twist()
        for _ in range(15):
            node.cmd_pub.publish(z)
            rclpy.spin_once(node, timeout_sec=0.02)
        node.recording = False
        res_end = sample_resources()

        # Bekker r_eff
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from task28_audit_and_synth import load_production_terramechanic_config
        from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore
        cfg, _ = load_production_terramechanic_config()
        r_eff = TerramechanicOdometryCore(cfg).r_eff

        # Compute per-phase metrics!
        phase_metrics = []
        for pb in phase_bounds:
            pn = pb["phase"]
            gt_p = [r for r in node.gt_rows if r["phase"] == pn]
            to_p = [r for r in node.terra_rows if r["phase"] == pn]
            fi_p = [r for r in node.filt_rows if r["phase"] == pn]
            js_p = [r for r in node.js_raw if r["phase"] == pn]
            st_p = [r for r in node.stall_rows if r["phase"] == pn]
            # Raw wheel arc for back left & right
            arc_l = 0.0; arc_r = 0.0; max_wheel_standstill = 0.0
            for i in range(1, len(js_p)):
                m0 = dict(zip(js_p[i - 1]["name"], js_p[i - 1]["pos"]))
                m1 = dict(zip(js_p[i]["name"], js_p[i]["pos"]))
                if "base_back_left_wheel_joint" in m0 and "base_back_left_wheel_joint" in m1:
                    d = math.atan2(math.sin(m1["base_back_left_wheel_joint"] - m0["base_back_left_wheel_joint"]), math.cos(m1["base_back_left_wheel_joint"] - m0["base_back_left_wheel_joint"]))
                    arc_l += abs(d) * r_eff
                if "base_back_right_wheel_joint" in m0 and "base_back_right_wheel_joint" in m1:
                    d = math.atan2(math.sin(m1["base_back_right_wheel_joint"] - m0["base_back_right_wheel_joint"]), math.cos(m1["base_back_right_wheel_joint"] - m0["base_back_right_wheel_joint"]))
                    arc_r += abs(d) * r_eff
            for r in js_p:
                if "stationary" in pn:
                    vm = dict(zip(r["name"], r["vel"]))
                    for wn in ("base_back_left_wheel_joint", "base_back_right_wheel_joint", "base_front_left_wheel_joint", "base_front_right_wheel_joint"):
                        if wn in vm:
                            max_wheel_standstill = max(max_wheel_standstill, abs(vm[wn]))
            gt_net = math.hypot(gt_p[-1]["x"] - gt_p[0]["x"], gt_p[-1]["y"] - gt_p[0]["y"]) if len(gt_p) > 1 else 0.0
            gt_dz = (gt_p[-1]["z"] - gt_p[0]["z"]) if len(gt_p) > 1 else 0.0
            gt_dts = [(gt_p[i]["recv_sim_ns"] - gt_p[i - 1]["recv_sim_ns"]) * 1e-9 for i in range(1, len(gt_p))]
            phase_metrics.append({
                "phase": pn, "t_start_s": pb["t_start_s"], "t_end_s": pb["t_end_s"],
                "gt_count": len(gt_p),
                "gt_2d_path_m": round(path_2d(gt_p), 4),
                "gt_3d_path_m": round(path_3d(gt_p), 4),
                "gt_net_disp_m": round(gt_net, 4),
                "gt_dz_m": round(gt_dz, 4),
                "raw_wheel_arc_m": round(0.5 * (arc_l + arc_r), 4),
                "terra_path_m": round(path_2d(to_p), 4),
                "filt_path_m": round(path_2d(fi_p), 4),
                "gt_max_gap_s": round(max(gt_dts), 4) if gt_dts else None,
                "max_wheel_vel_standstill_rad_s": round(max_wheel_standstill, 5) if "stationary" in pn else None,
                "stall_true_count": sum(1 for s in st_p if s["val"]),
            })

        # Production timing diagnostics summary
        p_js = [d for d in node.prod_diag if d.get("kind") == "joint_state"]
        p_od = [d for d in node.prod_diag if d.get("kind") == "odom_out"]
        prod_summary = {
            "total_diag_msgs": len(node.prod_diag),
            "js_count": len(p_js),
            "js_accepted": sum(1 for d in p_js if d.get("accepted")),
            "js_rejected": sum(1 for d in p_js if not d.get("accepted")),
            "js_src_dups": dt_stats([d["src_ns"] for d in p_js if d.get("src_ns") is not None])["dups"],
            "js_recv_sim_dups": dt_stats([d["recv_sim_ns"] for d in p_js if d.get("recv_sim_ns") is not None])["dups"],
            "js_sel_dups": dt_stats([d["sel_ns"] for d in p_js if d.get("sel_ns") is not None])["dups"],
            "js_accel_lim_l": sum(1 for d in p_js if d.get("accel_lim_l")),
            "js_accel_lim_r": sum(1 for d in p_js if d.get("accel_lim_r")),
            "js_reject_reasons": {},
            "js_fallback_reasons": {},
            "js_recv_mono_stats": dt_stats([d["recv_mono_ns"] for d in p_js if d.get("recv_mono_ns") is not None]),
            "odom_count": len(p_od),
        }
        for d in p_js:
            rr = str(d.get("reason", "none"))
            if rr != "none":
                prod_summary["js_reject_reasons"][rr] = prod_summary["js_reject_reasons"].get(rr, 0) + 1
            fb = str(d.get("fb", "none"))
            prod_summary["js_fallback_reasons"][fb] = prod_summary["js_fallback_reasons"].get(fb, 0) + 1

        # External observer timing stats
        obs_js_src = dt_stats([r["src_ns"] for r in node.js_raw if r["src_ns"] is not None])
        obs_js_rec = dt_stats([r["recv_sim_ns"] for r in node.js_raw])
        obs_js_mono = dt_stats([r["recv_mono_ns"] for r in node.js_raw])
        obs_to_src = dt_stats([r["src_ns"] for r in node.terra_rows if r["src_ns"] is not None])
        obs_to_rec = dt_stats([r["recv_sim_ns"] for r in node.terra_rows])
        obs_gt_rec = dt_stats([r["recv_sim_ns"] for r in node.gt_rows])

        summary = {
            "label": args.label,
            "r_eff_m": round(r_eff, 6),
            "totals": {
                "gt_2d_path_m": round(path_2d(node.gt_rows), 4),
                "gt_3d_path_m": round(path_3d(node.gt_rows), 4),
                "raw_wheel_arc_m": round(sum(p["raw_wheel_arc_m"] for p in phase_metrics), 4),
                "terra_path_m": round(path_2d(node.terra_rows), 4),
                "filt_path_m": round(path_2d(node.filt_rows), 4),
                "clock_msgs": len(node.clock_ns),
                "tf_msgs": len(node.tf_rows),
                "cmd_msgs": len(node.cmd_rows),
                "stall_true_total": sum(1 for s in node.stall_rows if s["val"]),
                "zupt_true_total": sum(1 for s in node.zupt_rows if s["val"]),
                "slip_max_abs": round(max((abs(s["val"]) for s in node.slip_rows), default=0.0), 4),
            },
            "phases": phase_metrics,
            "observer_timing": {
                "joint_states_source": obs_js_src,
                "joint_states_recv_sim": obs_js_rec,
                "joint_states_recv_mono": obs_js_mono,
                "terra_odom_source": obs_to_src,
                "terra_odom_recv_sim": obs_to_rec,
                "ground_truth_recv_sim": obs_gt_rec,
            },
            "production_timing_diag": prod_summary,
            "resources_start": res_start,
            "resources_end": res_end,
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.save_replay_inputs:
            (args.out_dir / "replay_joint_states.jsonl").write_text("\n".join(json.dumps(r) for r in node.js_raw) + "\n")
            (args.out_dir / "replay_imu_filtered.jsonl").write_text("\n".join(json.dumps(r) for r in node.imu_filt_raw) + "\n")
        print(json.dumps({"label": args.label, "totals": summary["totals"], "prod_diag_js": {k: prod_summary[k] for k in ("js_count", "js_src_dups", "js_recv_sim_dups", "js_accel_lim_l", "js_accel_lim_r")}}, indent=2))
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
