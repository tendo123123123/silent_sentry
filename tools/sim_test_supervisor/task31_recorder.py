#!/usr/bin/env python3
"""Task 31 P1/P7/P8 read-only 19-topic full-stack recorder with local raw streams.

Zero /cmd_vel publishers. Persists raw time-stamped JSONL streams locally under
the unique run directory (excluded from Git) plus compact recorder_summary.json
distinguishing topic discovery, publisher presence, observed, persisted, and drops.
Also monitors key process RSS/CPU at ~0.5 Hz for endurance analysis (fig36).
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

import psutil
import rclpy
from geometry_msgs.msg import Pose, PoseStamped, PoseWithCovarianceStamped, Twist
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
from task31_metrics import associate_trn_fuser, compute_stall_confusion  # noqa: E402
from ugv_terramechanics.terramechanic_core import TerramechanicOdometryCore  # noqa: E402

REQUIRED_19 = [
    "/clock", "/joint_states", "/imu", "/imu/data_filtered", "/terramechanic_odom",
    "/terramechanic/timing_diag", "/terramechanic/stall_active", "/odometry/filtered",
    "/trn/eval_diag", "/trn/global_correction", "/fuser/correction_diag", "/tf", "/tf_static",
    "/cmd_vel", "/cmd_vel_nav", "/ground_truth/pose", "/sblp/event", "/sblp/session_state",
    "/sblp/current_waypoint",
]

WATCHED_PROC_SUBSTRS = (
    "fuser_node", "trn_node", "dem_builder_node",
    "terramechanic_odometry", "controller_server", "sblp_goal_generator",
)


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


class Task31Recorder(Node):
    def __init__(self, out_dir: Path, save_prod_diag: bool = False):
        super().__init__(
            "task31_fullstack_recorder",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.out_dir = out_dir
        self.raw_dir = out_dir / "raw_streams"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.save_prod_diag = save_prod_diag

        self._fhs: dict[str, Any] = {}
        for fn in (
            "trn_eval_diag.jsonl",
            "fuser_correction_diag.jsonl",
            "sblp_events_raw.jsonl",
            "sblp_waypoints_raw.jsonl",
            "stall_sync.jsonl",
            "resources.jsonl",
            "wheel_stop_raw.jsonl",
        ):
            self._fhs[fn] = (self.raw_dir / fn).open("w", encoding="utf-8")
        if save_prod_diag:
            self._fhs["prod_timing_diag.jsonl"] = (out_dir / "prod_timing_diag.jsonl").open("w", encoding="utf-8")

        self.observed: dict[str, int] = {}
        self.persisted: dict[str, int] = {}
        self.js_src_ns: list[int] = []
        self.js_rec_ns: list[int] = []
        self.js_prev_pos: dict[str, float] = {}
        self.wheel_arc_rad = {"left": 0.0, "right": 0.0}
        self.last_wheel_max_rad_s = 0.0
        self.imu_raw_ns: list[int] = []
        self.imu_filt_ns: list[int] = []
        self.terra_pts: list[tuple[float, float]] = []
        self.filt_pts: list[tuple[float, float]] = []
        self.gt_pts: list[tuple[int, float, float, float]] = []
        self.last_gt_speed = 0.0
        self.prod_js_src_ns: list[int] = []
        self.prod_js_rec_ns: list[int] = []
        self.prod_js_acc = 0
        self.prod_js_rej = 0
        self.prod_stale_js = 0
        self.prod_stale_imu = 0
        self.trn_events: list[dict[str, Any]] = []
        self.fuser_events: list[dict[str, Any]] = []
        self.stall_sync_samples: list[tuple[float, bool, float, float]] = []
        self.tf_parents: dict[str, set[str]] = {}
        self.tf_counts: dict[str, int] = {}
        self._last_res_wall = 0.0
        self._last_stall_write_ns = 0
        self._last_wheel_write_ns = 0
        self.pub_seen_init: dict[str, int] = {}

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
        self.create_subscription(Twist, "/cmd_vel", lambda _: self._inc("/cmd_vel"), 50)
        self.create_subscription(Twist, "/cmd_vel_nav", lambda _: self._inc("/cmd_vel_nav"), 50)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(String, "/sblp/event", self._se_cb, 50)
        self.create_subscription(String, "/sblp/session_state", lambda _: self._inc("/sblp/session_state"), 50)
        self.create_subscription(PoseStamped, "/sblp/current_waypoint", self._wp_cb, 20)

    def _inc(self, k: str, persisted: bool = False):
        self.observed[k] = self.observed.get(k, 0) + 1
        if persisted:
            self.persisted[k] = self.persisted.get(k, 0) + 1

    def _clk_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _clk_cb(self, _msg: Clock):
        self._inc("/clock")
        now_w = time.monotonic()
        if now_w - self._last_res_wall >= 2.0:
            self._last_res_wall = now_w
            self._sample_resources()

    def _sample_resources(self):
        snap: dict[str, Any] = {"sim_ns": self._clk_ns(), "wall_s": round(time.time(), 2), "procs": {}}
        for p in psutil.process_iter(["pid", "cmdline", "memory_info", "cpu_percent"]):
            try:
                cmd = " ".join(p.info["cmdline"] or [])
                for sub in WATCHED_PROC_SUBSTRS:
                    if sub in cmd and "grep" not in cmd:
                        snap["procs"][sub] = {
                            "rss_mib": round(p.info["memory_info"].rss / (1024 * 1024), 2),
                            "cpu_pct": round(float(p.info["cpu_percent"] or 0.0), 1),
                        }
                        break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if snap["procs"]:
            self._fhs["resources.jsonl"].write(json.dumps(snap) + "\n")

    def _js_cb(self, msg: JointState):
        s = st_ns(msg)
        if s is not None:
            self.js_src_ns.append(s)
        cns = self._clk_ns()
        self.js_rec_ns.append(cns)
        pm = {n: float(p) for n, p in zip(msg.name, msg.position)}
        for side, jn in (("left", "base_back_left_wheel_joint"), ("right", "base_back_right_wheel_joint")):
            if jn in pm and math.isfinite(pm[jn]):
                if side in self.js_prev_pos:
                    d = math.atan2(math.sin(pm[jn] - self.js_prev_pos[side]), math.cos(pm[jn] - self.js_prev_pos[side]))
                    self.wheel_arc_rad[side] += abs(d)
                self.js_prev_pos[side] = pm[jn]
        if msg.velocity:
            wm = {n: float(v) for n, v in zip(msg.name, msg.velocity) if "wheel" in n}
            self.last_wheel_max_rad_s = max((abs(v) for v in wm.values()), default=0.0)
            # Persist decimated wheel snapshots (10 Hz) locally for stop diagnosis
            if cns - self._last_wheel_write_ns >= 100_000_000:
                self._last_wheel_write_ns = cns
                self._fhs["wheel_stop_raw.jsonl"].write(json.dumps({
                    "sim_ns": s if s is not None else cns,
                    "wheels": {k: round(v, 5) for k, v in wm.items()},
                }) + "\n")
                self._inc("/joint_states", persisted=True)
                return
        self._inc("/joint_states")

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
        persisted = False
        if "prod_timing_diag.jsonl" in self._fhs:
            self._fhs["prod_timing_diag.jsonl"].write(msg.data + "\n")
            persisted = True
        self._inc("/terramechanic/timing_diag", persisted=persisted)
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
        elif k == "odom_out":
            if d.get("stale_js"):
                self.prod_stale_js += 1
            if d.get("stale_imu"):
                self.prod_stale_imu += 1

    def _stall_cb(self, msg: Bool):
        cns = self._clk_ns()
        self.stall_sync_samples.append((cns * 1e-9, bool(msg.data), self.last_gt_speed, self.last_wheel_max_rad_s))
        persisted = False
        if cns - self._last_stall_write_ns >= 100_000_000:
            self._last_stall_write_ns = cns
            self._fhs["stall_sync.jsonl"].write(json.dumps({
                "sim_ns": cns, "stall": bool(msg.data),
                "gt_v": round(self.last_gt_speed, 4),
                "wheel_max_rads": round(self.last_wheel_max_rad_s, 4),
            }) + "\n")
            persisted = True
        self._inc("/terramechanic/stall_active", persisted=persisted)

    def _trn_cb(self, msg: String):
        self._fhs["trn_eval_diag.jsonl"].write(msg.data + "\n")
        self._inc("/trn/eval_diag", persisted=True)
        try:
            self.trn_events.append(json.loads(msg.data))
        except Exception:
            pass

    def _trnc_cb(self, _msg: PoseWithCovarianceStamped):
        self._inc("/trn/global_correction")

    def _fuser_cb(self, msg: String):
        self._fhs["fuser_correction_diag.jsonl"].write(msg.data + "\n")
        self._inc("/fuser/correction_diag", persisted=True)
        try:
            self.fuser_events.append(json.loads(msg.data))
        except Exception:
            pass

    def _tf_cb(self, msg: TFMessage):
        self._inc("/tf")
        for tr in msg.transforms:
            key = f"{tr.header.frame_id}->{tr.child_frame_id}"
            self.tf_counts[key] = self.tf_counts.get(key, 0) + 1
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def _tfs_cb(self, msg: TFMessage):
        self._inc("/tf_static")
        for tr in msg.transforms:
            self.tf_parents.setdefault(tr.child_frame_id, set()).add(tr.header.frame_id)

    def _gt_cb(self, msg: Pose):
        self._inc("/ground_truth/pose")
        ns = self._clk_ns()
        p = msg.position
        cur = (ns, float(p.x), float(p.y), float(p.z))
        if self.gt_pts:
            dt = (ns - self.gt_pts[-1][0]) * 1e-9
            if dt > 0.005:
                self.last_gt_speed = math.hypot(cur[1] - self.gt_pts[-1][1], cur[2] - self.gt_pts[-1][2]) / dt
        self.gt_pts.append(cur)

    def _se_cb(self, msg: String):
        self._fhs["sblp_events_raw.jsonl"].write(msg.data + "\n")
        self._inc("/sblp/event", persisted=True)

    def _wp_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self._fhs["sblp_waypoints_raw.jsonl"].write(json.dumps({
            "sim_ns": self._clk_ns(), "frame": msg.header.frame_id,
            "x": round(p.x, 4), "y": round(p.y, 4),
        }) + "\n")
        self._inc("/sblp/current_waypoint", persisted=True)

    def snapshot_publishers(self):
        names = dict(self.get_topic_names_and_types())
        for t in REQUIRED_19:
            self.pub_seen_init[t] = len(self.get_publishers_info_by_topic(t)) if t in names else -1

    def write_summary(self):
        for fh in self._fhs.values():
            fh.flush()
            fh.close()
        cfg, _ = load_production_terramechanic_config()
        r_eff = TerramechanicOdometryCore(cfg).r_eff
        gt_2d = sum(math.hypot(self.gt_pts[i][1] - self.gt_pts[i - 1][1], self.gt_pts[i][2] - self.gt_pts[i - 1][2]) for i in range(1, len(self.gt_pts)))
        gt_3d = sum(math.sqrt((self.gt_pts[i][1] - self.gt_pts[i - 1][1]) ** 2 + (self.gt_pts[i][2] - self.gt_pts[i - 1][2]) ** 2 + (self.gt_pts[i][3] - self.gt_pts[i - 1][3]) ** 2) for i in range(1, len(self.gt_pts)))
        terra_len = sum(math.hypot(self.terra_pts[i][0] - self.terra_pts[i - 1][0], self.terra_pts[i][1] - self.terra_pts[i - 1][1]) for i in range(1, len(self.terra_pts)))
        filt_len = sum(math.hypot(self.filt_pts[i][0] - self.filt_pts[i - 1][0], self.filt_pts[i][1] - self.filt_pts[i - 1][1]) for i in range(1, len(self.filt_pts)))
        raw_arc = 0.5 * (self.wheel_arc_rad["left"] + self.wheel_arc_rad["right"]) * r_eff
        retention = {
            t: {
                "discovered": self.pub_seen_init.get(t, -1) >= 0,
                "publisher_present": self.pub_seen_init.get(t, -1) > 0,
                "observed": self.observed.get(t, 0),
                "persisted": self.persisted.get(t, 0),
                "loss_status": "unknown_no_seq_header" if self.observed.get(t, 0) > 0 else "no_messages_observed",
            }
            for t in REQUIRED_19
        }
        summary = {
            "topic_counts": {t: self.observed.get(t, 0) for t in REQUIRED_19},
            "topic_retention": retention,
            "paths": {
                "gt_2d_path_m": round(gt_2d, 4),
                "gt_3d_path_m": round(gt_3d, 4),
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
                "stale_js_outputs": self.prod_stale_js,
                "stale_imu_outputs": self.prod_stale_imu,
            },
            "stall_confusion": compute_stall_confusion(self.stall_sync_samples),
            "trn_association": associate_trn_fuser(self.trn_events, self.fuser_events),
            "tf_counts": self.tf_counts,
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
    node = Task31Recorder(args.out_dir, save_prod_diag=args.save_prod_diag)
    try:
        # Brief discovery spin before snapshotting publishers
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.8 and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
        node.snapshot_publishers()
        while not stop["flag"] and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.04)
    finally:
        node.write_summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
