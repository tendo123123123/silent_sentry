#!/usr/bin/env python3
"""Task 48 M2/M3 Live Campaign Driver (diag / ab / m12 / endurance3 / bench).

Uses `task48_fleet_runner.py` exclusively (active WatchdogV3, zero GT goal leakage,
fresh synced ROS clock, O(1) live containment & exact SAT clearance checks, fail-closed,
replay-v7 compliant).
Never restarts or stops the persistent headless `thar_desert` world!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.parameter import Parameter

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task48_three_robot_endurance_recovery"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
URDF_XACRO = REPO / "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro"
BRIDGE_TMPL = REPO / "src/2_ugv_fleet_brain/fleet_bringup/config/gazebo_bridge.yaml"
BASE_NAV_PARAMS = REPO / "src/2_ugv_fleet_brain/bot_navigation/config/nav2_params.yaml"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_campaign import _dem_at  # noqa: E402
from task39_runner_utils import cleanup_owned_group, despawn_and_confirm_strict_v2  # noqa: E402
from task43_campaign import _spawn_owned  # noqa: E402
from task46_fleet_runner import (  # noqa: E402
    FLEET_CONFIG,
    _ensure_cyclone_cfg,
    _gz_pub_count,
    _pg_resources,
    _start_clock_bridge,
    _stop_robot,
    _sys_mem_used_gib,
    _wait_fleet_ready,
)
from task48_fleet_runner import (  # noqa: E402
    ENDURANCE_ROUTES,
    T48Observer,
    gz_server_stats,
    run_supervised_leg,
    spin_all,
)


def _write_nav_params(out_dir: Path, bot: str, *, clear_turn: bool, clear_turn_speed: float = 0.25) -> Path:
    data = yaml.safe_load(BASE_NAV_PARAMS.read_text()) or {}
    fp = data["controller_server"]["ros__parameters"]["FollowPath"]
    fp["enable_clear_turn_speed"] = bool(clear_turn)
    fp["clear_turn_speed"] = float(clear_turn_speed)
    fp["clear_turn_min_clearance"] = 0.5
    fp["clear_turn_heading_deg"] = 60.0
    p = out_dir / f"nav2_params_{bot}_{'ct' if clear_turn else 'base'}.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def _spawn_bot_cfg(out_dir: Path, bot: str, dem: np.ndarray, *, clear_turn: bool, clear_turn_speed: float = 0.25) -> dict[str, subprocess.Popen]:
    sx, sy = FLEET_CONFIG[bot]["start"]
    bdir = out_dir / bot
    bdir.mkdir(parents=True, exist_ok=True)
    spawn_z = round(_dem_at(dem, sx, sy) + 0.75, 3)

    parsed = yaml.safe_load(BRIDGE_TMPL.read_text().replace("{bot_name}", bot)) or []
    parsed = [e for e in parsed if e.get("ros_topic_name") != "/clock"]
    bridge_cfg = bdir / f"gz_bridge_{bot}.yaml"
    bridge_cfg.write_text(yaml.safe_dump(parsed))

    urdf_xml = subprocess.check_output(["xacro", str(URDF_XACRO), f"bot_name:={bot}"], text=True)
    up = bdir / f"{bot}.urdf"
    up.write_text(urdf_xml)
    ry = bdir / "rsp_params.yaml"
    ry.write_text(yaml.safe_dump({f"/{bot}/robot_state_publisher": {"ros__parameters": {"robot_description": urdf_xml, "use_sim_time": True}}}))
    nav_params = _write_nav_params(bdir, bot, clear_turn=clear_turn, clear_turn_speed=clear_turn_speed)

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

    sp_log = ""
    rc = -999
    for attempt in range(2):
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
        sp_log = (bdir / "spawn.log").read_text(errors="replace")
        if rc == 0 and "Entity creation successful" in sp_log:
            break
        if attempt == 0 and "Waiting for service" in sp_log:
            despawn_and_confirm_strict_v2(bot, "thar_desert")
            time.sleep(2.0)
            continue
        break
    if not (rc == 0 and "Entity creation successful" in sp_log):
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
        "localization_profile:=task24", "zero_delta_debounce_s:=0.10",
        f"initial_map_x:={sx}", f"initial_map_y:={sy}", "initial_map_z:=0.0", "initial_map_yaw:=0.0",
    ], bdir / "loc.log")
    owned["nav"] = _spawn_owned([
        "ros2", "launch", "bot_navigation", "nav2_trn.launch.py",
        f"namespace:={bot}", "use_sim_time:=true",
        f"params_file:={nav_params}",
        "use_acquisition_time_tf:=false", "tf_wait_timeout_s:=0.05",
    ], bdir / "nav.log")
    return owned


def _turn_goal_from_start(base_xy: tuple[float, float], deg: float, dist: float = 5.5) -> tuple[float, float, float]:
    rad = math.radians(deg)
    return (round(base_xy[0] + dist * math.cos(rad), 3), round(base_xy[1] + dist * math.sin(rad), 3), rad)


def _measure_60s(label: str, mode: str, n_robots: int, clk_node: Node, owned: dict[str, dict[str, subprocess.Popen]], nodes: dict[str, T48Observer], dur_wall_s: float = 60.0) -> dict[str, Any]:
    nlist = [clk_node] + list(nodes.values())
    spin_all(nlist, 0.5)
    tw0 = time.monotonic()
    ts0 = clk_node.get_clock().now().nanoseconds * 1e-9
    c0 = {b: (len(nodes[b].unique_imu_stamps), len(nodes[b].unique_lidar_stamps), nodes[b].counts["apf_diag"]) for b in nodes}
    sub_rtfs = []
    tw_p, ts_p = tw0, ts0
    while time.monotonic() - tw0 < dur_wall_s:
        spin_all(nlist, 10.0)
        tw_n = time.monotonic()
        ts_n = clk_node.get_clock().now().nanoseconds * 1e-9
        if tw_n > tw_p:
            sub_rtfs.append(round((ts_n - ts_p) / (tw_n - tw_p), 4))
        tw_p, ts_p = tw_n, ts_n
    el_w = time.monotonic() - tw0
    el_s = clk_node.get_clock().now().nanoseconds * 1e-9 - ts0
    pgs = [p.pid for d in owned.values() for p in d.values()]
    pr = _pg_resources(pgs)
    gz = gz_server_stats()
    imu_hz = {b: round((len(nodes[b].unique_imu_stamps) - c0[b][0]) / max(1e-3, el_s), 2) for b in nodes}
    lidar_hz = {b: round((len(nodes[b].unique_lidar_stamps) - c0[b][1]) / max(1e-3, el_s), 2) for b in nodes}
    apf_hz = {b: round((nodes[b].counts["apf_diag"] - c0[b][2]) / max(1e-3, el_s), 2) for b in nodes}
    cb_p95 = {b: round(float(np.percentile(nodes[b].cb_delays_ms, 95)), 2) if nodes[b].cb_delays_ms else None for b in nodes}
    row = {
        "label": label, "motion_mode": mode, "n_robots": n_robots,
        "wall_s": round(el_w, 2), "sim_s": round(el_s, 2),
        "achieved_rtf": round(el_s / el_w, 4) if el_w > 0 else 0.0,
        "median_10s_rtf": round(float(np.median(sub_rtfs)), 4) if sub_rtfs else 0.0,
        "min_10s_rtf": round(min(sub_rtfs), 4) if sub_rtfs else 0.0,
        "robot_cpu_pct": pr["cpu_pct"], "robot_rss_mib": pr["rss_mib"],
        "gz_cpu_pct": gz["gz_cpu_pct"], "gz_rss_mib": gz["gz_rss_mib"],
        "sys_mem_used_gib": _sys_mem_used_gib(),
        "imu_unique_hz": imu_hz, "lidar_unique_hz": lidar_hz, "apf_diag_hz": apf_hz,
        "cb_delay_p95_ms": cb_p95,
    }
    print(f"  BENCH[{label}/{mode}] n={n_robots} wall={row['wall_s']}s sim={row['sim_s']}s RTF={row['achieved_rtf']} (min10={row['min_10s_rtf']}) cpu={row['robot_cpu_pct']}% gz={row['gz_cpu_pct']}% rss={row['robot_rss_mib']}MiB", flush=True)
    return row


def _run_session(out_dir: Path, bots: list[str], dem: np.ndarray, *, clear_turn: bool, clear_turn_speed: float = 0.25, tag: str, max_sim_s: float = 120.0) -> dict[str, Any]:
    """Run one completely independent fresh-spawn session (new entity IDs!)."""
    sdir = out_dir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    clk_node = Node(f"t48_clk_{tag}", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T48Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    stages: list[dict[str, Any]] = []
    halted = False
    try:
        for b in bots:
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T48Observer(b, sdir)
            owned[b] = _spawn_bot_cfg(sdir, b, dem, clear_turn=clear_turn, clear_turn_speed=clear_turn_speed)
        _wait_fleet_ready(nodes)
        spin_all([clk_node] + list(nodes.values()), 1.0)
        for leg_i in range(3):
            goals = {b: ENDURANCE_ROUTES[b][leg_i] for b in bots}
            sid = f"{tag}_L{leg_i+1}"
            print(f"\n--- {sid} (clear_turn={clear_turn}): {[(b, round(g[0],2), round(g[1],2)) for b, g in goals.items()]} ---", flush=True)
            res = run_supervised_leg(sid, goals, nodes, obs, max_sim_s=max_sim_s)
            stages.append(res)
            print(f"  {sid} pass={res['pass']} halt={res['fail_closed_halt']} ov_phys={res['moving_together_s']}s ov_goal={res['goal_directed_overlap_s']}s clr={res['min_pair_clearance_m']}", flush=True)
            print("   ", {b: (r["status"], r["phys_err_m"], r["term_stop_verified"], r["timeline"]["dispatch_to_accept_s"], r["timeline"]["accept_to_result_s"]) for b, r in res["robots"].items()}, flush=True)
            if res.get("fail_closed_halt"):
                print(f"  FAIL-CLOSED HALT after {sid}: {res.get('halt_reason') or res.get('preflight_errors')}", flush=True)
                halted = True
                break
        for n in nodes.values():
            n.write_trace()
    finally:
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for o in obs.values():
            o.stop()
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()

    post_gz = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in bots for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    summ = {
        "exp_id": sdir.name, "tag": tag, "clear_turn": clear_turn, "clear_turn_speed": clear_turn_speed,
        "expected_robots": bots, "halted_fail_closed": halted, "nav_stages": stages, "post_gz_pubs": post_gz,
    }
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    return summ


def _run_turn_fixture(out_dir: Path, bot: str, dem: np.ndarray, *, clear_turn: bool, tag: str, target_deg: float, max_sim_s: float = 120.0, use_orig_l3: bool = False) -> dict[str, Any]:
    """Run one controlled turn-angle test (A1–A6 or paired candidate repeat)."""
    sdir = out_dir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    obs = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=sdir / f"{bot}_pose.jsonl")
    obs.start()
    n = T48Observer(bot, sdir)
    owned: dict[str, subprocess.Popen] = {}
    stages = []
    try:
        owned = _spawn_bot_cfg(sdir, bot, dem, clear_turn=clear_turn)
        _wait_fleet_ready({bot: n})
        spin_all([n], 0.8)
        # Step 1: drive slightly forward so orientation matches L2 approach (~-14.3 deg) for return legs
        if use_orig_l3:
            g1 = ENDURANCE_ROUTES[bot][0]
            g2 = ENDURANCE_ROUTES[bot][1]
            g3 = ENDURANCE_ROUTES[bot][2]
            for li, gg in enumerate((g1, g2, g3), start=1):
                res = run_supervised_leg(f"{tag}_L{li}", {bot: gg}, {bot: n}, {bot: obs}, max_sim_s=max_sim_s)
                stages.append(res)
                if res.get("fail_closed_halt"):
                    break
        else:
            sx, sy = FLEET_CONFIG[bot]["start"]
            g1 = (sx + 5.0, sy, 0.0)
            res1 = run_supervised_leg(f"{tag}_approach", {bot: g1}, {bot: n}, {bot: obs}, max_sim_s=60.0)
            stages.append(res1)
            if not res1.get("fail_closed_halt"):
                g2 = _turn_goal_from_start((sx + 5.0, sy), target_deg, dist=5.5)
                res2 = run_supervised_leg(f"{tag}_turn_{int(target_deg)}", {bot: g2}, {bot: n}, {bot: obs}, max_sim_s=max_sim_s)
                stages.append(res2)
        n.write_trace()
    finally:
        if owned:
            _stop_robot(bot, owned)
        obs.stop()
        n.destroy_node()

    last_r = stages[-1]["robots"].get(bot, {}) if stages else {}
    print(f"  FIX[{tag}] ct={clear_turn} deg={target_deg} status={last_r.get('status')} err={last_r.get('phys_err_m')} dur={last_r.get('timeline',{}).get('accept_to_result_s')} stop={last_r.get('term_stop_verified')}", flush=True)
    summ = {"exp_id": sdir.name, "tag": tag, "clear_turn": clear_turn, "target_deg": target_deg, "expected_robots": [bot], "nav_stages": stages}
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    return summ


def _run_m12_recovery(out_dir: Path, dem: np.ndarray) -> dict[str, Any]:
    """P6: Gamma bridge interruption with independent /clock source time + recovery check."""
    sdir = out_dir / "m12_recovery"
    sdir.mkdir(parents=True, exist_ok=True)
    clk_node = Node("t48_clk_m12", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T48Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    try:
        for b in ("alpha", "beta", "gamma"):
            obs[b] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", b, raw_jsonl_path=sdir / f"{b}_pose.jsonl")
            obs[b].start()
            nodes[b] = T48Observer(b, sdir)
            owned[b] = _spawn_bot_cfg(sdir, b, dem, clear_turn=True)
        _wait_fleet_ready(nodes)
        spin_all([clk_node] + list(nodes.values()), 1.5)

        g = nodes["gamma"]
        g.record_all_imu = True
        g.imu_recent_stamps.clear()
        spin_all([clk_node] + list(nodes.values()), 0.5)

        # Independent clock sample IMMEDIATELY before sending SIGINT (fixes P0.10!)
        last_pre_imu_ns = g.last_imu_src_ns
        sig_send_clk_ns = clk_node.get_clock().now().nanoseconds
        sig_send_wall = time.monotonic()
        bp = owned["gamma"]["bridge"]
        bp.send_signal(2)  # SIGINT non-blocking so observer KEEPS spinning during shutdown!

        exit_wall = None
        exit_clk_ns = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            spin_all([clk_node] + list(nodes.values()), 0.02)
            if exit_wall is None and bp.poll() is not None:
                exit_wall = time.monotonic()
                exit_clk_ns = clk_node.get_clock().now().nanoseconds
        cleanup_owned_group(bp.pid, bp)
        owned["gamma"].pop("bridge", None)
        if exit_wall is None:
            exit_wall = time.monotonic()
            exit_clk_ns = clk_node.get_clock().now().nanoseconds
        g.record_all_imu = False

        # Classify every post-signal callback strictly into queued vs during-shutdown vs post-exit!
        post_sig = [x for x in g.imu_recent_stamps if x["recv_wall_s"] >= sig_send_wall]
        n_queued = sum(1 for x in post_sig if x["stamp_ns"] <= last_pre_imu_ns)
        n_during = sum(1 for x in post_sig if x["stamp_ns"] > last_pre_imu_ns and x["recv_wall_s"] <= exit_wall)
        n_after_exit = sum(1 for x in post_sig if x["recv_wall_s"] > exit_wall)
        last_cb_ns = post_sig[-1]["stamp_ns"] if post_sig else last_pre_imu_ns
        stale_verdict = (time.monotonic() - g.last_imu_recv_wall) > 1.5
        ab_alive = {b: (time.monotonic() - nodes[b].last_imu_recv_wall) < 1.5 for b in ("alpha", "beta")}

        # Recover Gamma cleanly & verify zero duplicate publishers or cross-talk!
        _stop_robot("gamma", owned.pop("gamma"))
        nodes["gamma"].reset_for_respawn()
        owned["gamma"] = _spawn_bot_cfg(sdir, "gamma", dem, clear_turn=True)
        _wait_fleet_ready(nodes)
        spin_all([clk_node] + list(nodes.values()), 1.5)
        rec_imu_fresh = (time.monotonic() - nodes["gamma"].last_imu_recv_wall) < 1.5
        rec_pubs = {b: len(nodes[b].get_publishers_info_by_topic(f"/{b}/imu")) for b in ("alpha", "beta", "gamma")}
        rec_cmd_pubs = {b: len(nodes[b].get_publishers_info_by_topic(f"/{b}/cmd_vel")) for b in ("alpha", "beta", "gamma")}

        res = {
            "last_pre_kill_imu_ns": last_pre_imu_ns,
            "sig_send_clk_ns": sig_send_clk_ns,
            "sig_send_wall_s": round(sig_send_wall, 4),
            "bridge_exit_clk_ns": exit_clk_ns,
            "bridge_exit_wall_s": round(exit_wall, 4),
            "shutdown_duration_wall_s": round(exit_wall - sig_send_wall, 4),
            "last_callback_imu_ns": last_cb_ns,
            "post_signal_callbacks": len(post_sig),
            "queued_pre_kill_stamps": n_queued,
            "produced_during_shutdown": n_during,
            "received_after_bridge_exit": n_after_exit,
            "final_stale_verdict": stale_verdict,
            "alpha_beta_remained_live": ab_alive,
            "gamma_recovered_fresh_imu": rec_imu_fresh,
            "post_recovery_imu_pubs": rec_pubs,
            "post_recovery_cmd_pubs": rec_cmd_pubs,
            "recovery_clean": bool(rec_imu_fresh and all(v == 1 for v in rec_pubs.values()) and all(v == 1 for v in rec_cmd_pubs.values())),
        }
        (sdir / "m12_result.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"  M12: queued={n_queued} during_shutdown={n_during} after_exit={n_after_exit} stale={stale_verdict} ab={ab_alive} rec_clean={res['recovery_clean']}", flush=True)
        for n in nodes.values():
            n.write_trace()
        return res
    finally:
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for o in obs.values():
            o.stop()
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()


def _run_bench(out_dir: Path, dem: np.ndarray, wall_s: float = 60.0) -> list[dict[str, Any]]:
    """P8: Controlled 60 s wall-time scaling for 0, 1, 2, 3 robots — stationary AND moving!"""
    sdir = out_dir / "bench"
    sdir.mkdir(parents=True, exist_ok=True)
    clk_node = Node("t48_clk_bench", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    nodes: dict[str, T48Observer] = {}
    obs: dict[str, StrictGzPoseObserver] = {}
    owned: dict[str, dict[str, subprocess.Popen]] = {}
    rows: list[dict[str, Any]] = []
    try:
        rows.append(_measure_60s("0_idle", "stationary", 0, clk_node, owned, nodes, wall_s))
        for lbl, bot in [("1_alpha", "alpha"), ("2_ab", "beta"), ("3_abc", "gamma")]:
            obs[bot] = StrictGzPoseObserver("/world/thar_desert/dynamic_pose/info", bot, raw_jsonl_path=sdir / f"{bot}_pose.jsonl")
            obs[bot].start()
            nodes[bot] = T48Observer(bot, sdir)
            owned[bot] = _spawn_bot_cfg(sdir, bot, dem, clear_turn=True)
            _wait_fleet_ready(nodes)
            rows.append(_measure_60s(lbl, "stationary", len(owned), clk_node, owned, nodes, wall_s))
            # Moving benchmark: dispatch gentle 12 m goals while measuring 60 s window!
            goals = {b: (FLEET_CONFIG[b]["start"][0] + 10.0, FLEET_CONFIG[b]["start"][1] - 2.5, -0.24) for b in sorted(owned)}
            nlist = [clk_node] + list(nodes.values())
            for b, (gx, gy, gyaw) in goals.items():
                from task48_fleet_runner import make_goal_fixed_yaw
                if nodes[b].nav_cli.wait_for_server(timeout_sec=20.0):
                    nodes[b].nav_cli.send_goal_async(make_goal_fixed_yaw(gx, gy, gyaw)[0])
            rows.append(_measure_60s(lbl, "moving", len(owned), clk_node, owned, nodes, wall_s))
            # Cancel & return or settle briefly before next robot
            spin_all(nlist, 2.0)
        for n in nodes.values():
            n.write_trace()
    finally:
        for b in list(owned.keys()):
            _stop_robot(b, owned.pop(b))
        for o in obs.values():
            o.stop()
        for n in nodes.values():
            n.destroy_node()
        clk_node.destroy_node()
    (sdir / "resource_scaling.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["matrix_a", "matrix_b", "ab", "m12", "endurance3", "bench"], required=True)
    ap.add_argument("--bench-wall-s", type=float, default=60.0)
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T48_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {"mode": args.mode, "code_commit": commit, "run_id": out_dir.name}
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "matrix_a":
            res = []
            for tag, deg, orig in [("A1_0deg", 0.0, False), ("A2_45deg", 45.0, False), ("A3_90deg", 90.0, False), ("A4_135deg", 135.0, False), ("A5_orig_L3", 148.0, True), ("A6_175deg", 175.0, False)]:
                res.append(_run_turn_fixture(out_dir, "alpha", dem, clear_turn=False, tag=tag, target_deg=deg, use_orig_l3=orig))
            payload["matrix_a"] = res
        elif args.mode == "matrix_b":
            res = []
            for tag, bots in [("B1_alpha", ["alpha"]), ("B2_beta", ["beta"]), ("B3_gamma", ["gamma"]), ("B4_ab", ["alpha", "beta"]), ("B5_abc", ["alpha", "beta", "gamma"])]:
                res.append(_run_session(out_dir, bots, dem, clear_turn=False, tag=tag))
            payload["matrix_b"] = res
        elif args.mode == "ab":
            res = []
            # Candidate (clear_turn=True) repeated 3x on original Alpha route + held-out 135 & 175 deg!
            for r_i in (1, 2, 3):
                res.append(_run_turn_fixture(out_dir, "alpha", dem, clear_turn=True, tag=f"CT_orig_r{r_i}", target_deg=148.0, use_orig_l3=True))
            res.append(_run_turn_fixture(out_dir, "alpha", dem, clear_turn=True, tag="CT_heldout_135", target_deg=135.0))
            res.append(_run_turn_fixture(out_dir, "alpha", dem, clear_turn=True, tag="CT_heldout_175", target_deg=175.0))
            payload["ab_candidate"] = res
        elif args.mode == "m12":
            payload["m12"] = _run_m12_recovery(out_dir, dem)
        elif args.mode == "endurance3":
            sessions = []
            for s_i in (1, 2, 3):
                sessions.append(_run_session(out_dir, ["alpha", "beta", "gamma"], dem, clear_turn=True, tag=f"S{s_i}"))
            payload["sessions"] = sessions
        elif args.mode == "bench":
            payload["bench"] = _run_bench(out_dir, dem, args.bench_wall_s)
    finally:
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 48 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
