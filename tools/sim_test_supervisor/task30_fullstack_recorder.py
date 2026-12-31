#!/usr/bin/env python3
"""Task 30 P3/P5 read-only full-stack ROS 2 topic recorder.

Runs alongside nav_supervisor.py (strictly read-only: ZERO /cmd_vel publishers).
Captures compact metrics & raw JSONL for all 18 required topics so P2 production-event
replay and P5 25-metric accounting are 100% grounded in measured data.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import rclpy
from geometry_msgs.msg import Pose, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task28_audit_and_synth import load_production_terramechanic_config  # noqa: E402
from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore  # noqa: E402


def st_ns(msg) -> int | None:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else None
    if st is None or (st.sec == 0 and st.nanosec == 0):
        return None
    return int(st.sec) * 1_000_000_000 + int(st.nanosec)


def dt_dups(ns_list: list[int]) -> dict[str, Any]:
    if len(ns_list) < 2:
        return {"count": len(ns_list), "dups": 0, "neg": 0, "max_ms": None}
    dts = [(ns_list[i] - ns_list[i - 1]) * 1e-6 for i in range(1, len(ns_list))]
    pos = [d for d in dts if d > 0.0]
    return {
        "count": len(ns_list),
        "dups": sum(1 for d in dts if d == 0.0),
        "neg": sum(1 for d in dts if d < 0.0),
        "max_ms": round(max(pos), 3) if pos else None,
    }


class FullStackRecorder(Node):
    def __init__(self, out_dir: Path, save_prod_diag: bool = False):
        super().__init__(
            "task30_fullstack_recorder",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.save_prod_diag = save_prod_diag
        self._pdiag_fh = (out_dir / "prod_timing_diag.jsonl").open("w", encoding="utf-8") if save_prod_diag else None

        self.counts: dict[str, int] = {}
        self.js_src_ns: list[int] = []
        self.js_rec_ns: list[int] = []
        self.js_prev_pos: dict[str, float] = {}
        self.wheel_arc_rad = {"left": 0.0, "right": 0.0}
        self.imu_raw_ns: list[int] = []
        self.imu_filt_ns: list[int] = []
        self.terra_pts: list[tuple[float, float]] = []
        self.filt_pts: list[tuple[float, float]] = []
        self.gt_pts: list[tuple[int, float, float, float]] = []
        self.stall_true = 0
        self.stall_total = 0
        self.stall_gt_immob_agree = 0
        self.stall_gt_moving_disagree = 0
        self.last_gt_speed = 0.0
        self.gt_immob_samples = 0
        self.gt_moving_samples = 0
        self.prod_js_src_ns: list[int] = []
        self.prod_js_rec_ns: list[int] = []
        self.prod_js_acc = 0
        self.prod_js_rej = 0
        self.prod_al_l = 0
        self.prod_al_r = 0
        self.prod_stale_js = 0
        self.prod_stale_imu = 0
        self.trn_outcomes: dict[str, int] = {}
        self.trn_pub_keys: set[int] = set()
        self.fuser_trn_applied = 0
        self.fuser_trn_gated = 0
        self.fuser_local = 0
        self.fuser_matched_keys: set[int] = set()
        self.tf_parents: dict[str, set[str]] = {}
        self.cmd_vel_ns: list[int] = []
        self.cmd_nav_ns: list[int] = []
        self.sblp_ev_count = 0
        self.sblp_ss_count = 0
        self.clock_count = 0
        self.tf_static_count = 0
        self.trn_corr_count = 0

        be = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.create_subscription(Clock, "/clock", self._clk_cb, be)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 100)
        self.create_subscription(Imu, "/imu", self._imu_raw_cb, 100)
        self.create_subscription(Imu, "/imu/data_filtered", self._imu_filt_cb, 100)
        self.create_subscription(Odometry, "/terramechanic_odom", self._terra_cb, 100)
        self.create_subscription(Odometry, "/odometry/filtered", self._filt_cb, 100)
        self.create_subscription(String, "/terramechanic/timing_diag", self._pdiag_cb, 200)
        self.create_subscription(Bool, "/terramechanic/stall_active", self._stall_cb, 50)
        self.create_subscription(String, "/trn/eval_diag", self._trn_cb, 50)
        self.create_subscription(PoseWithCovarianceStamped, "/trn/global_correction", self._trnc_cb, 50)
        self.create_subscription(String, "/fuser/correction_diag", self._fuser_cb, 50)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 100)
        self.create_subscription(TFMessage, "/tf_static", self._tfs_cb, latched)
        self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 50)
        self.create_subscription(Twist, "/cmd_vel_nav", self._cmdn_cb, 50)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(String, "/sblp/event", self._se_cb, 50)
        self.create_subscription(String, "/sblp/session_state", self._ss_cb, 50)

    def _inc(self, k: str):
        self.counts[k] = self.counts.get(k, 0) + 1

    def _clk_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _clk_cb(self, _msg: Clock):
        self._inc("/clock")
        self.clock_count += 1

    def _js_cb(self, msg: JointState):
        self._inc("/joint_states")
        s = st_ns(msg)
        if s is not None:
            self.js_src_ns.append(s)
        self.js_rec_ns.append(self._clk_ns())
        pm = {n: float(p) for n, p in zip(msg.name, msg.position)}
        for side, jn in (("left", "base_back_left_wheel_joint"), ("right", "base_back_right_wheel_joint")):
            if jn in pm and math.isfinite(pm[jn]):
                if side in self.js_prev_pos:
                    d = math.atan2(math.sin(pm[jn] - self.js_prev_pos[side]), math.cos(pm[jn] - self.js_prev_pos[side]))
                    self.wheel_arc_rad[side] += abs(d)
                self.js_prev_pos[side] = pm[jn]

    def _imu_raw_cb(self, msg: Imu):
        self._inc("/imu")
        s = st_ns(msg)
        if s is not None:
            self.imu_raw_ns.append(s)

    def _imu_filt_cb(self, msg: Imu):
        self._inc("/imu/data_filtered")
        s = st_ns(msg)
        if s is not None:
            self.imu_filt_ns.append(s)

    def _terra_cb(self, msg: Odometry):
        self._inc("/terramechanic_odom")
        self.terra_pts.append((float(msg.pose.pose.position.x), float(msg.pose.pose.position.y)))

    def _filt_cb(self, msg: Odometry):
        self._inc("/odometry/filtered")
        self.filt_pts.append((float(msg.pose.pose.position.x), float(msg.pose.pose.position.y)))

    def _pdiag_cb(self, msg: String):
        self._inc("/terramechanic/timing_diag")
        if self._pdiag_fh is not None:
            self._pdiag_fh.write(msg.data + "\n")
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        k = d.get("kind")
        if k == "joint_state":
            if d.get("src_ns") is not None:
                self.prod_js_src_ns.append(int(d["src_ns"]))
            if d.get("recv_sim_ns") is not None:
                self.prod_js_rec_ns.append(int(d["recv_sim_ns"]))
            if d.get("accepted"):
                self.prod_js_acc += 1
            else:
                self.prod_js_rej += 1
            if d.get("accel_lim_l"):
                self.prod_al_l += 1
            if d.get("accel_lim_r"):
                self.prod_al_r += 1
        elif k == "odom_out":
            if d.get("stale_js"):
                self.prod_stale_js += 1
            if d.get("stale_imu"):
                self.prod_stale_imu += 1

    def _stall_cb(self, msg: Bool):
        self._inc("/terramechanic/stall_active")
        self.stall_total += 1
        if msg.data:
            self.stall_true += 1
            if self.last_gt_speed < 0.05:
                self.stall_gt_immob_agree += 1
            else:
                self.stall_gt_moving_disagree += 1

    def _trn_cb(self, msg: String):
        self._inc("/trn/eval_diag")
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        oc = str(d.get("outcome", "UNKNOWN"))
        self.trn_outcomes[oc] = self.trn_outcomes.get(oc, 0) + 1
        if d.get("published") and d.get("corr_pub_ns") is not None:
            self.trn_pub_keys.add(int(d["corr_pub_ns"]))

    def _trnc_cb(self, _msg: PoseWithCovarianceStamped):
        self._inc("/trn/global_correction")
        self.trn_corr_count += 1

    def _fuser_cb(self, msg: String):
        self._inc("/fuser/correction_diag")
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        src = str(d.get("src", "UNKNOWN"))
        if src == "trn" and d.get("trn_fac"):
            self.fuser_trn_applied += 1
            if d.get("src_ns") is not None and int(d["src_ns"]) in self.trn_pub_keys:
                self.fuser_matched_keys.add(int(d["src_ns"]))
        elif src == "trn_gated" or d.get("gated"):
            self.fuser_trn_gated += 1
            if d.get("src_ns") is not None and int(d["src_ns"]) in self.trn_pub_keys:
                self.fuser_matched_keys.add(int(d["src_ns"]))
        elif src == "local":
            self.fuser_local += 1

    def _tf_cb(self, msg: TFMessage):
        self._inc("/tf")
        for tr in msg.transforms:
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def _tfs_cb(self, msg: TFMessage):
        self._inc("/tf_static")
        self.tf_static_count += len(msg.transforms)
        for tr in msg.transforms:
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def _cmd_cb(self, _msg: Twist):
        self._inc("/cmd_vel")
        self.cmd_vel_ns.append(self._clk_ns())

    def _cmdn_cb(self, _msg: Twist):
        self._inc("/cmd_vel_nav")
        self.cmd_nav_ns.append(self._clk_ns())

    def _gt_cb(self, msg: Pose):
        self._inc("/ground_truth/pose")
        ns = self._clk_ns()
        p = msg.position
        cur = (ns, float(p.x), float(p.y), float(p.z))
        if self.gt_pts:
            dt = (ns - self.gt_pts[-1][0]) * 1e-9
            if dt > 0.005:
                v = math.hypot(cur[1] - self.gt_pts[-1][1], cur[2] - self.gt_pts[-1][2]) / dt
                self.last_gt_speed = v
                if v < 0.05:
                    self.gt_immob_samples += 1
                else:
                    self.gt_moving_samples += 1
        self.gt_pts.append(cur)

    def _se_cb(self, _msg: String):
        self._inc("/sblp/event")
        self.sblp_ev_count += 1

    def _ss_cb(self, _msg: String):
        self._inc("/sblp/session_state")
        self.sblp_ss_count += 1

    def write_summary(self):
        if self._pdiag_fh is not None:
            self._pdiag_fh.flush()
            self._pdiag_fh.close()
        cfg, _ = load_production_terramechanic_config()
        r_eff = TerramechanicOdometryCore(cfg).r_eff
        gt_2d = sum(math.hypot(self.gt_pts[i][1] - self.gt_pts[i - 1][1], self.gt_pts[i][2] - self.gt_pts[i - 1][2]) for i in range(1, len(self.gt_pts)))
        gt_3d = sum(math.sqrt((self.gt_pts[i][1] - self.gt_pts[i - 1][1]) ** 2 + (self.gt_pts[i][2] - self.gt_pts[i - 1][2]) ** 2 + (self.gt_pts[i][3] - self.gt_pts[i - 1][3]) ** 2) for i in range(1, len(self.gt_pts)))
        terra_len = sum(math.hypot(self.terra_pts[i][0] - self.terra_pts[i - 1][0], self.terra_pts[i][1] - self.terra_pts[i - 1][1]) for i in range(1, len(self.terra_pts)))
        filt_len = sum(math.hypot(self.filt_pts[i][0] - self.filt_pts[i - 1][0], self.filt_pts[i][1] - self.filt_pts[i - 1][1]) for i in range(1, len(self.filt_pts)))
        gt_net = math.hypot(self.gt_pts[-1][1] - self.gt_pts[0][1], self.gt_pts[-1][2] - self.gt_pts[0][2]) if len(self.gt_pts) > 1 else 0.0
        raw_arc = 0.5 * (self.wheel_arc_rad["left"] + self.wheel_arc_rad["right"]) * r_eff
        expected_18 = [
            "/clock", "/joint_states", "/imu", "/imu/data_filtered", "/terramechanic_odom",
            "/terramechanic/timing_diag", "/terramechanic/stall_active", "/odometry/filtered",
            "/trn/eval_diag", "/trn/global_correction", "/fuser/correction_diag", "/tf", "/tf_static",
            "/cmd_vel", "/cmd_vel_nav", "/ground_truth/pose", "/sblp/event", "/sblp/session_state",
        ]
        summary = {
            "topic_counts": {t: self.counts.get(t, 0) for t in expected_18},
            "paths": {
                "gt_2d_path_m": round(gt_2d, 4),
                "gt_3d_path_m": round(gt_3d, 4),
                "gt_net_disp_m": round(gt_net, 4),
                "raw_wheel_arc_m": round(raw_arc, 4),
                "terra_path_m": round(terra_len, 4),
                "filt_path_m": round(filt_len, 4),
            },
            "timing_observer": {
                "js_source": dt_dups(self.js_src_ns),
                "js_recv": dt_dups(self.js_rec_ns),
                "imu_raw_src": dt_dups(self.imu_raw_ns),
                "imu_filt_src": dt_dups(self.imu_filt_ns),
            },
            "timing_production": {
                "js_source": dt_dups(self.prod_js_src_ns),
                "js_recv": dt_dups(self.prod_js_rec_ns),
                "js_accepted": self.prod_js_acc,
                "js_rejected": self.prod_js_rej,
                "accel_lim_l": self.prod_al_l,
                "accel_lim_r": self.prod_al_r,
                "stale_js_outputs": self.prod_stale_js,
                "stale_imu_outputs": self.prod_stale_imu,
            },
            "stall_accounting": {
                "stall_total": self.stall_total,
                "stall_true": self.stall_true,
                "stall_true_gt_immob_agree": self.stall_gt_immob_agree,
                "stall_true_gt_moving_disagree": self.stall_gt_moving_disagree,
                "gt_immob_samples": self.gt_immob_samples,
                "gt_moving_samples": self.gt_moving_samples,
            },
            "trn_accounting": {
                "outcomes": self.trn_outcomes,
                "published": len(self.trn_pub_keys),
                "trn_global_corr_msgs": self.trn_corr_count,
                "fuser_trn_applied": self.fuser_trn_applied,
                "fuser_trn_gated": self.fuser_trn_gated,
                "fuser_local_kfs": self.fuser_local,
                "canonical_matched": len(self.fuser_matched_keys),
                "unmatched_pub": len(self.trn_pub_keys) - len(self.fuser_matched_keys),
            },
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in self.tf_parents.items() if len(v) > 1},
        }
        (self.out_dir / "recorder_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--save-prod-diag", action="store_true")
    args = ap.parse_args()

    stop = {"flag": False}
    def _sig(_s, _f):
        stop["flag"] = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    rclpy.init()
    node = FullStackRecorder(args.out_dir, save_prod_diag=args.save_prod_diag)
    try:
        while not stop["flag"] and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.04)
    finally:
        node.write_summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
