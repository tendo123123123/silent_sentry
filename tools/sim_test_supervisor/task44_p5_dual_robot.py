#!/usr/bin/env python3
"""Task 44 P5: Stationary dual-robot Alpha/Beta isolation validation (D1–D8).

Tests namespace-isolated ROS 2 stacks against the single shared persistent
`thar_desert` Gazebo Harmonic world (no simultaneous autonomous navigation).
Preserves backward compatibility for single-robot (`namespace=''`) launches.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task44_localization_and_dual_robot_isolation"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import (  # noqa: E402
    cleanup_owned_group,
    despawn_and_confirm_strict_v2,
)
from task40_guards import gz_topic_info_parsed  # noqa: E402
from task41_utils import preflight_4state_live  # noqa: E402
from task43_campaign import _spawn_owned  # noqa: E402


class DualObserver(Node):
    def __init__(self):
        super().__init__(
            f"t44_dual_obs_{int(time.time()*1000)%100000}",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        rq = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        sq = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.counts: dict[str, int] = {}
        self.bad_imu: dict[str, int] = {"alpha": 0, "beta": 0}
        self.states: dict[str, dict[str, Any]] = {}
        self.term_cli: dict[str, Any] = {}

        for bot in ("alpha", "beta"):
            for k in ("imu", "imu_filt", "odom", "js"):
                self.counts[f"{bot}_{k}"] = 0
            self.create_subscription(Imu, f"/{bot}/imu", lambda m, b=bot: self._on_imu(b, m), sq)
            self.create_subscription(Imu, f"/{bot}/imu/data_filtered", lambda _m, b=bot: self._inc(f"{b}_imu_filt"), sq)
            self.create_subscription(Odometry, f"/{bot}/odometry/filtered", lambda _m, b=bot: self._inc(f"{b}_odom"), rq)
            self.create_subscription(JointState, f"/{bot}/joint_states", lambda _m, b=bot: self._inc(f"{b}_js"), sq)
            self.create_subscription(String, f"/{bot}/sblp/session_state", lambda m, b=bot: self._on_state(b, m), rq)
            self.term_cli[bot] = self.create_client(Trigger, f"/{bot}/sblp/terminate_session")

    def _inc(self, key: str):
        self.counts[key] = self.counts.get(key, 0) + 1

    def _on_imu(self, bot: str, m: Imu):
        self._inc(f"{bot}_imu")
        ax, ay, az = float(m.linear_acceleration.x), float(m.linear_acceleration.y), float(m.linear_acceleration.z)
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if not math.isfinite(mag) or mag > 50.0:
            self.bad_imu[bot] += 1

    def _on_state(self, bot: str, m: String):
        try:
            self.states[bot] = json.loads(m.data)
        except Exception:
            pass

    def sample_deltas(self, dur_s: float) -> dict[str, int]:
        # Drain any pre-existing buffered messages queued while the observer was not spinning
        td = time.monotonic()
        while time.monotonic() - td < 0.35:
            rclpy.spin_once(self, timeout_sec=0.02)
        c0 = dict(self.counts)
        t0 = time.monotonic()
        while time.monotonic() - t0 < dur_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        return {k: self.counts[k] - c0[k] for k in self.counts}

    def topic_gids(self, topic: str) -> tuple[int, list[str], list[str]]:
        info = self.get_publishers_info_by_topic(topic)
        nodes = sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})
        gids = sorted({bytes(p.endpoint_gid).hex() for p in info})
        return len(info), nodes, gids

    def sub_nodes(self, topic: str) -> list[str]:
        info = self.get_subscriptions_info_by_topic(topic)
        return sorted({f"{p.node_namespace}/{p.node_name}".replace("//", "/") for p in info})

    def call_terminate(self, bot: str, timeout_s: float = 5.0) -> dict[str, Any]:
        cli = self.term_cli[bot]
        if not cli.wait_for_service(timeout_sec=3.0):
            return {"ok": False, "error": "service_unavailable"}
        fut = cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        if fut.done() and fut.result() is not None:
            return {"ok": bool(fut.result().success), "message": fut.result().message}
        return {"ok": False, "error": "timeout"}


def _gz_pub_count(topic: str, msg_type: str) -> int | None:
    ok, info, _ = gz_topic_info_parsed(topic, msg_type)
    return int(info["publisher_count"]) if ok else None


def _spawn_bot_ns(out_dir: Path, bot: str, sx: float, sy: float, dem: np.ndarray) -> dict[str, subprocess.Popen]:
    bdir = out_dir / bot
    bdir.mkdir(parents=True, exist_ok=True)
    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)

    bridge_cfg = bdir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(BRIDGE_TMPL.read_text().replace("{bot_name}", bot))
    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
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
    sp = _spawn_owned([
        "ros2", "run", "ros_gz_sim", "create",
        "-world", "thar_desert", "-file", str(up),
        "-name", bot, "-x", str(sx), "-y", str(sy), "-z", str(spawn_z),
    ], bdir / "spawn.log")
    try:
        rc = sp.wait(timeout=45.0)
    except subprocess.TimeoutExpired:
        cleanup_owned_group(sp.pid, sp)
        rc = -999
    cleanup_owned_group(sp.pid, sp)
    if not (rc == 0 and "Entity creation successful" in (bdir / "spawn.log").read_text(errors="replace")):
        for k in reversed(list(owned.keys())):
            cleanup_owned_group(owned[k].pid, owned[k])
        raise RuntimeError(f"Spawn {bot} failed rc={rc}")

    owned["controller"] = _spawn_owned([
        "ros2", "launch", "bot_controller", "bot_controller.launch.py",
        "use_sim_time:=True", f"namespace:={bot}", f"bot_name:={bot}",
    ], bdir / "controller.log")
    owned["loc"] = _spawn_owned([
        "ros2", "launch", "ugv_localization", "terramechanic_localization.launch.py",
        f"namespace:={bot}", f"bot_name:={bot}",
        "imu_raw_topic:=imu", "imu_mag_topic:=imu/mag", "lidar_topic:=scan/points",
        "use_sim_time:=true", "launch_visualizer:=false",
        "enable_timing_diagnostics:=true", "publish_diagnostics:=true",
        "localization_profile:=task24",
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
    ], bdir / "loc.log")
    return owned


def _stop_bot(bot: str, owned: dict[str, subprocess.Popen]) -> dict[str, Any]:
    cr = {}
    for k in reversed(list(owned.keys())):
        cr[k] = cleanup_owned_group(owned[k].pid, owned[k])
    rr = despawn_and_confirm_strict_v2(bot, "thar_desert")
    return {"cleanup": cr, "removal": rr, "clean": all(v["clean"] for v in cr.values()) and rr.get("absent_confirmed", False)}


def _check_max_disp(obs: StrictGzPoseObserver, xy0: tuple[float, float]) -> float:
    with obs.lock:
        if not obs.samples:
            return -1.0
        return round(max(math.hypot(s["x"] - xy0[0], s["y"] - xy0[1]) for s in obs.samples), 4)


def _check_cross_talk(node: DualObserver) -> dict[str, Any]:
    a_pubs = set()
    b_pubs = set()
    a_subs = set()
    b_subs = set()
    for suf in ("imu", "imu/data_filtered", "odometry/filtered", "joint_states", "tf", "tf_static", "cmd_vel"):
        _, an, ag = node.topic_gids(f"/alpha/{suf}")
        _, bn, bg = node.topic_gids(f"/beta/{suf}")
        a_pubs.update(ag)
        b_pubs.update(bg)
        a_subs.update(node.sub_nodes(f"/alpha/{suf}"))
        b_subs.update(node.sub_nodes(f"/beta/{suf}"))
    gid_overlap = sorted(a_pubs & b_pubs)
    a_in_b = sorted(n for n in b_subs if n.startswith("/alpha/"))
    b_in_a = sorted(n for n in a_subs if n.startswith("/beta/"))
    return {"gid_overlap_count": len(gid_overlap), "alpha_subs_on_beta": a_in_b, "beta_subs_on_alpha": b_in_a, "isolated": (len(gid_overlap) == 0 and not a_in_b and not b_in_a)}


def main() -> int:
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"P5_dual_isolation_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    pre_a = preflight_4state_live("alpha", "thar_desert")
    pre_b = preflight_4state_live("beta", "thar_desert")
    print(f"=== [P5 DUAL ISOLATION {out_dir.name}] pre_a={pre_a['status']} pre_b={pre_b['status']} ===", flush=True)

    rclpy.init()
    node = DualObserver()
    obs_a = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", "alpha", raw_jsonl_path=out_dir / "alpha_pose.jsonl")
    obs_b = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", "beta", raw_jsonl_path=out_dir / "beta_pose.jsonl")
    owned_a: dict[str, subprocess.Popen] = {}
    owned_b: dict[str, subprocess.Popen] = {}
    sblp_a: subprocess.Popen | None = None
    sblp_b: subprocess.Popen | None = None
    results: list[dict[str, Any]] = []

    try:
        obs_a.start()
        obs_b.start()

        # D1: Alpha alone
        print("\n--- D1: Alpha alone ---", flush=True)
        owned_a = _spawn_bot_ns(out_dir, "alpha", 0.0, 0.0, dem)
        d1 = node.sample_deltas(8.0)
        d1_gz = {"a_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"), "a_scan": _gz_pub_count("/alpha/scan", "gz.msgs.LaserScan"), "b_imu": _gz_pub_count("/beta/imu", "gz.msgs.IMU")}
        a_n_imu, _, _ = node.topic_gids("/alpha/imu")
        d1_pass = (d1["alpha_imu"] > 0 and d1["alpha_js"] > 0 and d1["alpha_odom"] > 0 and d1["beta_imu"] == 0 and d1_gz["a_imu"] == 1 and d1_gz["b_imu"] == 0 and a_n_imu == 1 and node.bad_imu["alpha"] == 0)
        results.append({"id": "D1_alpha_alone", "pass": d1_pass, "deltas": d1, "gz_pubs": d1_gz, "alpha_ros_imu_pubs": a_n_imu, "bad_imu": dict(node.bad_imu)})
        print(f"  D1 pass={d1_pass} d={d1} gz={d1_gz} bad={node.bad_imu}", flush=True)
        stop_a1 = _stop_bot("alpha", owned_a); owned_a = {}
        time.sleep(2.0)

        # D2: Beta alone
        print("\n--- D2: Beta alone ---", flush=True)
        owned_b = _spawn_bot_ns(out_dir, "beta", 12.0, 0.0, dem)
        d2 = node.sample_deltas(8.0)
        d2_gz = {"a_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"), "b_imu": _gz_pub_count("/beta/imu", "gz.msgs.IMU"), "b_scan": _gz_pub_count("/beta/scan", "gz.msgs.LaserScan")}
        b_n_imu, _, _ = node.topic_gids("/beta/imu")
        d2_pass = (d2["beta_imu"] > 0 and d2["beta_js"] > 0 and d2["beta_odom"] > 0 and d2["alpha_imu"] == 0 and d2_gz["b_imu"] == 1 and d2_gz["a_imu"] == 0 and b_n_imu == 1 and node.bad_imu["beta"] == 0)
        results.append({"id": "D2_beta_alone", "pass": d2_pass, "deltas": d2, "gz_pubs": d2_gz, "beta_ros_imu_pubs": b_n_imu, "bad_imu": dict(node.bad_imu)})
        print(f"  D2 pass={d2_pass} d={d2} gz={d2_gz} bad={node.bad_imu}", flush=True)
        stop_b2 = _stop_bot("beta", owned_b); owned_b = {}
        time.sleep(2.0)

        # D3: Both Alpha and Beta simultaneously
        print("\n--- D3: Alpha + Beta simultaneously ---", flush=True)
        owned_a = _spawn_bot_ns(out_dir, "alpha", 0.0, 0.0, dem)
        owned_b = _spawn_bot_ns(out_dir, "beta", 12.0, 0.0, dem)
        d3 = node.sample_deltas(8.0)
        d3_xt = _check_cross_talk(node)
        d3_gz = {"a_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"), "b_imu": _gz_pub_count("/beta/imu", "gz.msgs.IMU")}
        d3_pass = (d3["alpha_imu"] > 0 and d3["beta_imu"] > 0 and d3["alpha_odom"] > 0 and d3["beta_odom"] > 0 and d3_xt["isolated"] and d3_gz["a_imu"] == 1 and d3_gz["b_imu"] == 1 and node.bad_imu["alpha"] == 0 and node.bad_imu["beta"] == 0)
        results.append({"id": "D3_both_active", "pass": d3_pass, "deltas": d3, "cross_talk": d3_xt, "gz_pubs": d3_gz, "bad_imu": dict(node.bad_imu)})
        print(f"  D3 pass={d3_pass} d={d3} xt={d3_xt['isolated']} gz={d3_gz}", flush=True)

        # D5: Remove Beta while Alpha active (measure native leak!)
        print("\n--- D5: Remove Beta while Alpha active ---", flush=True)
        stop_b5 = _stop_bot("beta", owned_b); owned_b = {}
        d5 = node.sample_deltas(5.0)
        d5_gz = {
            "a_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"),
            "b_imu_post_remove": _gz_pub_count("/beta/imu", "gz.msgs.IMU"),
            "b_navsat_post_remove": _gz_pub_count("/beta/navsat", "gz.msgs.NavSat"),
        }
        d5_pass = (d5["alpha_imu"] > 0 and d5["alpha_odom"] > 0 and d5["beta_imu"] == 0 and stop_b5["clean"] and d5_gz["a_imu"] == 1 and node.bad_imu["alpha"] == 0)
        results.append({"id": "D5_remove_beta_alpha_active", "pass": d5_pass, "deltas": d5, "gz_pubs": d5_gz, "beta_removed_clean": stop_b5["clean"]})
        print(f"  D5 pass={d5_pass} d={d5} gz={d5_gz} clean={stop_b5['clean']}", flush=True)

        # D4 & D6: Start/reintroduce Beta while Alpha is already active
        print("\n--- D4/D6: Reintroduce Beta while Alpha active ---", flush=True)
        owned_b = _spawn_bot_ns(out_dir, "beta", 12.0, 0.0, dem)
        d46 = node.sample_deltas(8.0)
        d46_xt = _check_cross_talk(node)
        d46_gz = {"a_imu": _gz_pub_count("/alpha/imu", "gz.msgs.IMU"), "b_imu": _gz_pub_count("/beta/imu", "gz.msgs.IMU")}
        d46_pass = (d46["alpha_imu"] > 0 and d46["alpha_odom"] > 0 and d46["beta_imu"] > 0 and d46["beta_odom"] > 0 and d46_xt["isolated"] and d46_gz["a_imu"] == 1 and d46_gz["b_imu"] == 1 and node.bad_imu["alpha"] == 0 and node.bad_imu["beta"] == 0)
        results.append({"id": "D4_start_beta_while_alpha_active", "pass": d46_pass, "deltas": d46, "cross_talk": d46_xt, "gz_pubs": d46_gz})
        results.append({"id": "D6_reintroduce_beta", "pass": d46_pass, "deltas": d46, "gz_pubs": d46_gz})
        print(f"  D4/D6 pass={d46_pass} d={d46} xt={d46_xt['isolated']} gz={d46_gz}", flush=True)

        # D7: Interrupt Beta's bridge stream only; Alpha must continue undisturbed
        print("\n--- D7: Interrupt Beta observation stream (bridge) ---", flush=True)
        cleanup_owned_group(owned_b["bridge"].pid, owned_b["bridge"])
        owned_b.pop("bridge", None)
        time.sleep(1.0)
        d7 = node.sample_deltas(4.0)
        d7_pass = (d7["alpha_imu"] > 0 and d7["alpha_odom"] > 0 and d7["beta_imu"] == 0)
        results.append({"id": "D7_interrupt_beta_stream", "pass": d7_pass, "deltas": d7})
        print(f"  D7 pass={d7_pass} d={d7}", flush=True)

        # D8: Isolated cancel/terminate of namespaced SBLP nodes (no Nav2 -> zero motion!)
        print("\n--- D8: Isolated SBLP terminate service ---", flush=True)
        sblp_a = _spawn_owned([
            "ros2", "run", "sblp_planner", "sblp_goal_generator",
            "--ros-args", "-r", "__ns:=/alpha", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
            "-p", "use_sim_time:=true", "-p", "session_id:=d8_alpha", "-p", "seed:=42",
        ], out_dir / "sblp_alpha.log")
        sblp_b = _spawn_owned([
            "ros2", "run", "sblp_planner", "sblp_goal_generator",
            "--ros-args", "-r", "__ns:=/beta", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
            "-p", "use_sim_time:=true", "-p", "session_id:=d8_beta", "-p", "seed:=101",
        ], out_dir / "sblp_beta.log")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if "alpha" in node.states and "beta" in node.states:
                break
        term_b = node.call_terminate("beta")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0:
            rclpy.spin_once(node, timeout_sec=0.05)
        st_a = node.states.get("alpha", {})
        st_b = node.states.get("beta", {})
        d8_pass = (term_b.get("ok") is True and st_b.get("state") == "TERMINATED" and st_a.get("state") != "TERMINATED" and bool(st_a))
        results.append({"id": "D8_isolated_terminate", "pass": d8_pass, "term_beta": term_b, "alpha_state": st_a.get("state"), "beta_state": st_b.get("state")})
        print(f"  D8 pass={d8_pass} alpha={st_a.get('state')} beta={st_b.get('state')}", flush=True)

        disp_a = _check_max_disp(obs_a, (0.0, 0.0))
        disp_b = _check_max_disp(obs_b, (12.0, 0.0))
        print(f"  STATIONARY CHECK: max_disp_alpha={disp_a}m max_disp_beta={disp_b}m", flush=True)
    finally:
        if sblp_a is not None:
            cleanup_owned_group(sblp_a.pid, sblp_a)
        if sblp_b is not None:
            cleanup_owned_group(sblp_b.pid, sblp_b)
        if owned_b:
            _stop_bot("beta", owned_b)
        if owned_a:
            _stop_bot("alpha", owned_a)
        obs_a.stop()
        obs_b.stop()
        node.destroy_node()
        rclpy.shutdown()

    post_a = despawn_and_confirm_strict_v2("alpha", "thar_desert")
    post_b = despawn_and_confirm_strict_v2("beta", "thar_desert")
    summary = {
        "exp_id": out_dir.name,
        "code_commit": commit,
        "preflight_alpha": pre_a,
        "preflight_beta": pre_b,
        "fixtures": results,
        "passed": sum(1 for r in results if r["pass"]),
        "total": len(results),
        "max_disp_alpha_m": disp_a,
        "max_disp_beta_m": disp_b,
        "post_alpha_absent": post_a.get("absent_confirmed", False),
        "post_beta_absent": post_b.get("absent_confirmed", False),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== P5 DONE: {summary['passed']}/{summary['total']} passed | alpha_absent={summary['post_alpha_absent']} beta_absent={summary['post_beta_absent']} ===", flush=True)
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
