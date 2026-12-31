#!/usr/bin/env python3
"""Task 60 P8/P9/P10: Whole-Map Paired Campaign Runner + Single-Robot BETA Diagnostics.

Upgrades over task59_runner.py:
  - Hard-forbids J4 (4931/5003/5101) and J5 (5209/5303/5413).
  - Synchronized sim-time preflight pulse validator (same-sample bl/br direction,
    pre-vs-during steering delta, consecutive post-pulse rest verification).
  - Fail-closed startup gate: exhausted retries mark ACTUATION_UNAVAILABLE and
    BLOCK SBLP launch (fixes Task 59 P0.10 & P0.11).
  - Opt-in Task 60 variants:
      baseline -> A0 frozen baseline
      t59_a3   -> A1 frozen Task 59 TA-SBLP
      t60_a2   -> A2 manoeuvre-aware forward departure + P7 recovery
      t60_a3   -> A3 manoeuvre-aware forward+reverse departure + P7 recovery
  - Measurement v5: exact [m_ws_ns, m_we_ns] clipping, monotonic NPZ scan ordering,
    min_and_end_phys_err_ns, classify_counter_value, raw stop recompute, inter-robot
    min clearance, and fresh-process CLI Replay v19.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability"
RUNS_DIR = OUT_ROOT / "runs"
REGION_DEF = REPO / "docs/validation/task54_sustained_patrol_and_full_map/region_definition.json"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _gz_pub_count, _spawn_owned, _start_clock_bridge  # noqa: E402
import task51_fleet_runner as t51  # noqa: E402
from task53_measurement import (  # noqa: E402
    compare_dual_lidar_projections,
    compute_exact_fleet_patrol_availability,
    compute_exact_operational_durations,
    compute_localization_rmse_families,
    evaluate_projected_lidar_and_revisits,
    reproject_scans_to_gt_extrinsic,
)
from task55_measurement import associate_recovery_lifecycle  # noqa: E402
from task58_measurement import (  # noqa: E402
    check_numerical_consistency_v3,
    compute_verified_fleet_movement_v3,
    extract_canonical_coverage_v3,
)
from task59_measurement import classify_action_status_counts, classify_zero_motion_cause, max_wheel_speed_or_none  # noqa: E402
from task60_actuation_safety import (  # noqa: E402
    PreflightConfig,
    evaluate_synchronized_preflight,
    startup_gate_decision,
)
from task60_measurement import (  # noqa: E402
    classify_counter_value,
    clip_scans_to_window_ns,
    compute_inter_robot_min_clearance,
    compute_safe_hold_breakdown,
    dedup_pose_records_ns,
    min_and_end_phys_err_ns,
    verify_physical_stop_from_raw,
)
from task57_measurement import extract_motion_and_unknown_intervals  # noqa: E402

ALLOWED_SEEDS = {
    "J1": {"alpha": 4001, "beta": 4111, "gamma": 4211},
    "J2": {"alpha": 4327, "beta": 4421, "gamma": 4513},
    "J3": {"alpha": 4621, "beta": 4721, "gamma": 4813},
}
FORBIDDEN_KEYS = {"J4", "J5"}

EMCON_DIAG_RE = re.compile(
    r"\[EMCON_DIAG\] bot=(\S+) act=(\S+) (?:pnode_rv=(\d+) )?cycles=(\d+) sim_s=([-\d.]+) healthy=(\d+) ever_valid=(\d+) "
    r"gz_msgs=(\d+) rej=(\d+) "
    r"bl\(raw=([-\d.]+) out=([-\d.]+) vel=([-\d.]+) ok=(\d+) inv=(\d+) fail=(\d+) nf=(\d+) "
    r"clp=(\d+) nz_c=(\d+) nz_p=(\d+) has_conn=(\d+) readv=(\d+) rsn=(\S+)\) "
    r"br\(raw=([-\d.]+) out=([-\d.]+) vel=([-\d.]+) ok=(\d+) inv=(\d+) fail=(\d+) nf=(\d+) "
    r"clp=(\d+) nz_c=(\d+) nz_p=(\d+) has_conn=(\d+) readv=(\d+) rsn=(\S+)\) "
    r"steer\(fl=([-\d.]+) hc=(\d+) rv=(\d+) fr=([-\d.]+) hc=(\d+) rv=(\d+)\)"
)

_ACTIVE_CFG: dict[str, Any] = {
    "variant": "t60_a3",
    "ta": True, "obs": True, "mem": True, "len_cond": True, "reject_init": True,
    "ma": True, "rev": True,
    "pool_size": 8, "risk_lambda": 4.0, "uniform_mix": 0.10,
}

_ORIG_WRITE_NAV = t51._write_robot_nav_yaml
_ORIG_SPAWN_STACK = t51._spawn_sblp_robot_stack
_PREFLIGHT_RESULTS: dict[str, dict[str, Any]] = {}


def _set_variant(variant: str) -> None:
    _ACTIVE_CFG["variant"] = variant
    _ACTIVE_CFG["ta"] = (variant != "baseline")
    _ACTIVE_CFG["obs"] = (variant in ("t59_a3", "t60_a2", "t60_a3"))
    _ACTIVE_CFG["mem"] = (variant in ("t59_a3", "t60_a2", "t60_a3"))
    _ACTIVE_CFG["len_cond"] = (variant in ("t59_a3", "t60_a2", "t60_a3"))
    _ACTIVE_CFG["reject_init"] = (variant in ("t59_a3", "t60_a2", "t60_a3"))
    _ACTIVE_CFG["ma"] = (variant in ("t60_a2", "t60_a3"))
    _ACTIVE_CFG["rev"] = (variant == "t60_a3")


def _patched_nav(bdir: Path, bot: str, poly: list[tuple[float, float]], **kwargs) -> Path:
    p = _ORIG_WRITE_NAV(bdir, bot, poly, **kwargs)
    data = yaml.safe_load(p.read_text()) or {}
    fp = data["controller_server"]["ros__parameters"]["FollowPath"]
    fp["enable_geofence_supervisor"] = True
    fp["geofence_margin_m"] = 1.0
    fp["geofence_max_margin_m"] = 6.0
    fp["geofence_drift_rate_mps"] = 0.05
    fp["geofence_max_trn_age_s"] = 90.0
    fp["corr_diag_topic"] = "fuser/correction_diag"
    fp["joint_state_topic"] = "joint_states"
    fp["js_stale_timeout_s"] = 1.0
    p.write_text(yaml.safe_dump(data))
    return p


def _patched_launch_sblp(out_dir: Path, bot: str, *, seed: int, session_id: str, enable_recovery: bool = True) -> subprocess.Popen:
    bdir = out_dir / bot
    sblp_yaml = bdir / f"sblp_params_{bot}.yaml"
    cand_log = str(out_dir / f"{bot}_candidates.jsonl")
    return _spawn_owned([
        "ros2", "launch", "sblp_planner", "sblp_nav2.launch.py",
        f"namespace:={bot}", f"params_file:={sblp_yaml}", "use_sim_time:=true",
        "use_terrain_gating:=true", f"seed:={int(seed)}", f"session_id:={session_id}",
        "l_min:=8.0", "l_max:=80.0", "levy_beta:=1.8",
        "goal_timeout_s:=240.0", "goal_progress_timeout_s:=120.0",
        "terrain_cost_threshold:=0.8",
        f"enable_failure_recovery:={'true' if enable_recovery else 'false'}",
        "max_consecutive_aborts:=3", "max_recovery_attempts:=2", "geofence_runtime_margin_m:=0.5",
        f"enable_terrain_aware_sblp:={'true' if _ACTIVE_CFG['ta'] else 'false'}",
        f"terrain_candidate_pool_size:={int(_ACTIVE_CFG['pool_size'])}",
        f"terrain_risk_lambda:={float(_ACTIVE_CFG['risk_lambda'])}",
        f"terrain_uniform_mix:={float(_ACTIVE_CFG['uniform_mix'])}",
        f"enable_detrended_roughness:={'true' if _ACTIVE_CFG['ta'] else 'false'}",
        f"enable_local_obstacle_evidence:={'true' if _ACTIVE_CFG['obs'] else 'false'}",
        f"enable_traversal_memory:={'true' if _ACTIVE_CFG['mem'] else 'false'}",
        f"enable_length_conditioned_selection:={'true' if _ACTIVE_CFG['len_cond'] else 'false'}",
        f"reject_infeasible_initial_arc:={'true' if _ACTIVE_CFG['reject_init'] else 'false'}",
        f"enable_manoeuvre_aware_departure:={'true' if _ACTIVE_CFG['ma'] else 'false'}",
        f"allow_reverse_departure:={'true' if _ACTIVE_CFG['rev'] else 'false'}",
        f"candidate_log_path:={cand_log}",
    ], bdir / "sblp.log")


def _synchronized_preflight_verify_and_recover(
    *, bot: str, bdir: Path, launch_controller_fn, stop_controller_fn, max_attempts: int = 4,
) -> dict[str, Any]:
    """Task 60 P2: Synchronized sim-time preflight with post-pulse stop verification."""
    cfg = PreflightConfig()
    attempts: list[dict[str, Any]] = []
    for attempt in range(1, max(1, int(max_attempts)) + 1):
        ctrl_log = bdir / "controller.log"
        t_wait = time.time()
        while time.time() - t_wait < 45.0:
            if ctrl_log.exists() and "Ackermann Twist Controller started" in ctrl_log.read_text(errors="replace"):
                break
            time.sleep(0.25)
        time.sleep(1.5)

        samples: list[dict[str, float]] = []
        lock = threading.Lock()
        node = Node(f"t60_preflight_{bot}_{attempt}")
        pub = node.create_publisher(Twist, f"/{bot}/cmd_vel", 10)

        def _cb(msg: JointState) -> None:
            idx = {n: i for i, n in enumerate(msg.name)}
            req = ("base_back_left_wheel_joint", "base_back_right_wheel_joint", "base_front_left_steering_joint", "base_front_right_steering_joint")
            if not all(k in idx for k in req):
                return
            st_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if st_s <= 0.0:
                return
            ib, ir, ifl, ifr = (idx[k] for k in req)
            if max(ib, ir) >= len(msg.velocity) or max(ifl, ifr) >= len(msg.position):
                return
            row = {
                "sim_s": st_s,
                "bl": float(msg.velocity[ib]),
                "br": float(msg.velocity[ir]),
                "fl_pos": float(msg.position[ifl]),
                "fr_pos": float(msg.position[ifr]),
            }
            with lock:
                samples.append(row)

        node.create_subscription(JointState, f"/{bot}/joint_states", _cb, 20)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        spin_stop = threading.Event()
        sp = threading.Thread(target=lambda: [ex.spin_once(timeout_sec=0.05) for _ in iter(spin_stop.is_set, True)], daemon=True)
        sp.start()

        # Collect pre-pulse baseline
        t0 = time.time()
        while time.time() - t0 < 1.0:
            time.sleep(0.05)
        with lock:
            p_start = samples[-1]["sim_s"] if samples else 0.0

        # Sim-time pulse bounded by monotonic wall-clock timeout
        tw = Twist()
        tw.linear.x = cfg.pulse_linear_m_s
        tw.angular.z = cfg.pulse_angular_rad_s
        tp0 = time.time()
        p_end = p_start
        while (time.time() - tp0) < cfg.pulse_wall_timeout_s:
            pub.publish(tw)
            time.sleep(0.05)
            with lock:
                if samples:
                    p_end = samples[-1]["sim_s"]
                    if (p_end - p_start) >= cfg.pulse_sim_budget_s:
                        break

        # Stop pulse & wait for consecutive post-pulse rest
        tz = Twist()
        ts0 = time.time()
        while (time.time() - ts0) < 6.0:
            pub.publish(tz)
            time.sleep(0.05)
            with lock:
                if samples and (samples[-1]["sim_s"] - p_end) >= 1.5:
                    # keep publishing zeros at least 1.5 sim-s to verify rest
                    pass
                if samples and (samples[-1]["sim_s"] - p_end) >= cfg.stop_wait_sim_s:
                    break

        spin_stop.set()
        sp.join(timeout=2.0)
        ex.remove_node(node)
        node.destroy_node()

        with lock:
            res = evaluate_synchronized_preflight(
                list(samples), pulse_start_sim_s=p_start, pulse_end_sim_s=p_end, cfg=cfg,
            )
            res["attempt"] = attempt
            res["js_n"] = len(samples)
            res["pulse_sim_s"] = round(p_end - p_start, 4)
        attempts.append(res)
        if res["ok"]:
            return {"ok": True, "bot": bot, "restarts": attempt - 1, "attempts": attempts, "gate": startup_gate_decision(res, restarts_used=attempt - 1, max_attempts=max_attempts)}
        if attempt < max_attempts:
            print(f"  [PREFLIGHT-RETRY] {bot} attempt {attempt} failed {res['failed_checks']}; restarting controller...", flush=True)
            stop_controller_fn()
            time.sleep(1.0)
            launch_controller_fn()
    gate = startup_gate_decision(attempts[-1], restarts_used=len(attempts) - 1, max_attempts=max_attempts)
    return {"ok": False, "bot": bot, "restarts": len(attempts) - 1, "attempts": attempts, "gate": gate}


def _patched_spawn_stack(out_dir: Path, bot: str, dem, **kwargs) -> dict[str, subprocess.Popen]:
    owned = _ORIG_SPAWN_STACK(out_dir, bot, dem, **kwargs)
    bdir = out_dir / bot
    ctrl_box = {"proc": owned["controller"]}
    restart_idx = 0

    def _stop_ctrl() -> None:
        cleanup_owned_group(ctrl_box["proc"].pid, ctrl_box["proc"])

    def _launch_ctrl() -> None:
        nonlocal restart_idx
        restart_idx += 1
        prev_log = bdir / "controller.log"
        if prev_log.exists():
            prev_log.replace(bdir / f"controller_failed_attempt{restart_idx}.log")
        ctrl_box["proc"] = _spawn_owned([
            "ros2", "launch", "bot_controller", "bot_controller.launch.py",
            "use_sim_time:=True", f"namespace:={bot}", f"bot_name:={bot}",
        ], bdir / "controller.log")
        owned["controller"] = ctrl_box["proc"]

    pf = _synchronized_preflight_verify_and_recover(
        bot=bot, bdir=bdir, launch_controller_fn=_launch_ctrl, stop_controller_fn=_stop_ctrl, max_attempts=4,
    )
    _PREFLIGHT_RESULTS[f"{out_dir.name}/{bot}"] = pf
    (bdir / "preflight_actuation.json").write_text(json.dumps(pf, indent=2) + "\n")
    gate = pf["gate"]
    print(f"  [PREFLIGHT] {out_dir.name}/{bot}: ok={pf['ok']} restarts={pf['restarts']} allow_sblp={gate['allow_sblp_launch']}", flush=True)
    if not gate["allow_sblp_launch"]:
        # Task 60 P2 fail-closed gate (fixes Task 59 P0.10): NEVER launch SBLP!
        for k, proc in list(owned.items()):
            cleanup_owned_group(proc.pid, proc)
        raise RuntimeError(f"ACTUATION_UNAVAILABLE: {bot} failed synchronized preflight after {pf['restarts']} restarts")
    return owned


t51._write_robot_nav_yaml = _patched_nav
t51._launch_sblp_node = _patched_launch_sblp
t51._spawn_sblp_robot_stack = _patched_spawn_stack


def _apply_whole_map() -> None:
    rd = json.loads(REGION_DEF.read_text())
    t51.REGIONS_CFG = {
        b: {"spawn": tuple(info["spawn_xy"]), "box": [tuple(pt) for pt in info["polygon"]]}
        for b, info in rd["regions"].items()
    }


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _sort_npz_scans_monotonic(path: Path) -> int:
    """Task 60 P8: Sort NPZ scans strictly by timestamp so Replay v19 passes cleanly."""
    if not path.exists():
        return 0
    z = np.load(path, allow_pickle=False)
    stamps = z["stamps"]
    if len(stamps) <= 1 or np.all(np.diff(stamps) >= 0.0):
        return 0
    order = np.argsort(stamps, kind="mergesort")
    rxy = z["returns_xy"]
    offs = z["offsets"]
    new_rxy_parts = []
    new_offs = [0]
    new_stamps = []
    new_poses = []
    new_modes = []
    new_valid = []
    prev_t = -math.inf
    dropped = 0
    for idx in order:
        t = float(stamps[idx])
        if t < prev_t:
            dropped += 1
            continue
        prev_t = t
        seg = rxy[int(offs[idx]):int(offs[idx + 1])]
        new_rxy_parts.append(seg)
        new_offs.append(new_offs[-1] + len(seg))
        new_stamps.append(t)
        new_poses.append(z["sensor_xy_yaw"][idx])
        new_modes.append(z["tf_modes"][idx])
        new_valid.append(z["valid"][idx])
    new_rxy = np.concatenate(new_rxy_parts, axis=0) if new_rxy_parts else np.zeros((0, 2), dtype=rxy.dtype)
    np.savez_compressed(
        path,
        returns_xy=new_rxy,
        offsets=np.array(new_offs, dtype=np.int64),
        stamps=np.array(new_stamps, dtype=np.float64),
        sensor_xy_yaw=np.array(new_poses, dtype=z["sensor_xy_yaw"].dtype),
        tf_modes=np.array(new_modes, dtype=z["tf_modes"].dtype),
        valid=np.array(new_valid, dtype=bool),
    )
    return len(stamps) - len(new_stamps) + 1


def _load_npz_scans(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    z = np.load(path, allow_pickle=False)
    rxy, offs, stamps, poses, modes, valids = (
        z["returns_xy"], z["offsets"], z["stamps"], z["sensor_xy_yaw"], z["tf_modes"], z["valid"],
    )
    return [
        {
            "src_sim_s": float(stamps[i]),
            "sensor_xy_yaw": [float(v) for v in poses[i]] if all(math.isfinite(float(v)) for v in poses[i]) else None,
            "tf_mode": str(modes[i]),
            "returns_world_xy": rxy[int(offs[i]):int(offs[i + 1])],
            "valid": bool(valids[i]),
        }
        for i in range(len(stamps))
    ]


def _parse_emcon_diag_counters(controller_log: Path) -> dict[str, Any]:
    if not controller_log.exists():
        return {"available": False, "actual_vel_clamps_total": classify_counter_value(None, diag_available=False)}
    txt = controller_log.read_text(errors="replace")
    ms = EMCON_DIAG_RE.findall(txt)
    out: dict[str, Any] = {
        "available": True,
        "n_cmd_lines": txt.count("CMD: linear="),
        "n_diag_lines": len(ms),
        "n_act_fault_logs": txt.count("ACTUATION_FAULT on"),
        "n_readv_logs": txt.count("Re-advertising disconnected topic"),
        "n_pub_node_recreates": txt.count("Recreated gz_pub_node_"),
        "emcon_clamp_warns_throttled": txt.count("Clamping nonzero cmd"),
        "emcon_rt_faults": txt.count("ZERO valid complete") + sum(
            1 for ln in txt.splitlines()
            if "Continuous wheel-feedback fault active" in ln and "awaiting_initial_valid_feedback" not in ln
        ),
    }
    if ms:
        m = ms[-1]
        out.update({
            "pub_node_recreate_count": int(m[2]) if m[2] else 0,
            "bl_valid_writes": int(m[12]), "bl_invalid_pub": int(m[13]), "bl_failed_pub": int(m[14]),
            "bl_nonfinite_cmd": int(m[15]), "bl_actual_vel_clamps": int(m[16]),
            "bl_nz_cmd_cycles": int(m[17]), "bl_nz_pub_cycles": int(m[18]),
            "bl_has_conn_last": int(m[19]), "bl_readv_count": int(m[20]),
            "br_valid_writes": int(m[25]), "br_invalid_pub": int(m[26]), "br_failed_pub": int(m[27]),
            "br_nonfinite_cmd": int(m[28]), "br_actual_vel_clamps": int(m[29]),
            "br_nz_cmd_cycles": int(m[30]), "br_nz_pub_cycles": int(m[31]),
            "br_has_conn_last": int(m[32]), "br_readv_count": int(m[33]),
            "fl_has_conn_last": int(m[36]), "fl_readv_count": int(m[37]),
            "fr_has_conn_last": int(m[39]), "fr_readv_count": int(m[40]),
            "actual_vel_clamps_total": classify_counter_value(int(m[16]) + int(m[29]), diag_available=True),
            "act_last": m[1],
            "act_states_seen": sorted({x[1] for x in ms}),
        })
    else:
        # Task 60 P0.15 fix: missing [EMCON_DIAG] MUST be NOT_RECORDED (None), never 0!
        out["actual_vel_clamps_total"] = classify_counter_value(None, diag_available=False)
    return out


def _enrich_t60(sdir: Path, *, target_sim_s: float, variant: str, grp: str, mode: str = "fleet") -> dict[str, Any]:
    summ = json.loads((sdir / "summary.json").read_text())
    bots = summ.get("expected_robots") or []
    regions = {b: [tuple(p) for p in summ["regions"][b]] for b in bots}
    timelines: dict[str, list[tuple[float, str]]] = {}
    wd_by_bot: dict[str, float | None] = {}
    term_by_bot: dict[str, float | None] = {}
    ws_list, we_list, sr_list = [], [], []
    poses_by_bot, stamps_by_bot, scans_by_bot, dual_proj = {}, {}, {}, {}

    for b in bots:
        _sort_npz_scans_monotonic(sdir / f"{b}_lidar_scans.npz")
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        dp, ds = dedup_pose_records_ns(_load_jsonl(sdir / f"{b}_pose.jsonl"))
        poses_by_bot[b] = dp
        stamps_by_bot[b] = ds
        tl = [(float(t), str(s)) for t, s in (tr.get("state_timeline") or [])]
        timelines[b] = tl
        ws = float(tr.get("window_start_sim_s") or (stamps_by_bot[b][0] * 1e-9 if stamps_by_bot[b] else 0.0))
        we = float(tr.get("window_end_sim_s") or (stamps_by_bot[b][-1] * 1e-9 if stamps_by_bot[b] else 0.0))
        ws_list.append(ws)
        we_list.append(we)
        sr = float(tr["final_stop_request_sim_s"]) if tr.get("final_stop_request_sim_s") is not None else None
        if sr is not None:
            sr_list.append(sr)
        wd_evs = tr.get("watchdog_ack_events") or []
        wd_by_bot[b] = next((float(e["sim_s"]) for e in wd_evs if e.get("state") == "WATCHDOG_TRIGGERED" and e.get("sim_s") is not None), None)
        term_by_bot[b] = sr

    first_acts = []
    for i, b in enumerate(bots):
        ws_i = ws_list[i]
        cur_state = None
        for t, s in timelines[b]:
            if t <= ws_i:
                cur_state = s
            else:
                break
        first_acts.append(ws_i if cur_state == "ACTIVE" else min((t for t, s in timelines[b] if s == "ACTIVE" and t >= ws_i), default=ws_i))
    m_ws = max(first_acts) if first_acts else (max(ws_list) if ws_list else 0.0)
    m_we = min(max(sr_list) if sr_list else (max(we_list) if we_list else 0.0), m_ws + float(target_sim_s))
    m_ws_ns, m_we_ns = int(round(m_ws * 1e9)), int(round(m_we * 1e9))

    motion_by_bot = {b: extract_motion_and_unknown_intervals(poses_by_bot[b], m_ws_ns, m_we_ns) for b in bots}
    for b in bots:
        dp = poses_by_bot[b]
        npzp = sdir / f"{b}_lidar_scans.npz"
        if npzp.exists() and dp:
            raw_es = _load_npz_scans(npzp)
            # Task 60 P0.5 fix: strictly clip scans to [m_ws_ns, m_we_ns]!
            es = clip_scans_to_window_ns(raw_es, m_ws_ns, m_we_ns)
            scans_by_bot[b] = es
            rs_gt = reproject_scans_to_gt_extrinsic(es, dp)
            dual_proj[b] = compare_dual_lidar_projections(es, rs_gt, regions[b], resolution_m=2.0)
    proj_cov = evaluate_projected_lidar_and_revisits(scans_by_bot, regions, resolution_m=2.0, absence_interval_s=10.0) if scans_by_bot else {"available": False}
    min_clr = compute_inter_robot_min_clearance({b: (poses_by_bot[b], stamps_by_bot[b]) for b in bots}, m_ws_ns, m_we_ns) if len(bots) >= 2 else None

    per_bot: dict[str, Any] = {}
    all_actions: list[dict[str, Any]] = []
    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        dp, ds = poses_by_bot[b], stamps_by_bot[b]
        evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
        apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")
        for a in tr.get("actions") or []:
            a.pop("phys_err_m", None)
            a.pop("min_phys_err_m", None)
            rs, gxy = a.get("result_sim_s"), a.get("goal_xy")
            t0 = a.get("dispatch_sim_s") or a.get("accepted_sim_s") or rs
            if rs is not None and gxy and dp:
                me = min_and_end_phys_err_ns(
                    dp, ds,
                    int(round(float(t0) * 1e9)),
                    int(round(float(rs) * 1e9)),
                    float(gxy[0]), float(gxy[1]),
                )
                if me.get("valid") and me.get("end_phys_err_m") is not None:
                    a["phys_err_m"] = me["end_phys_err_m"]
                    a["min_phys_err_m"] = me["min_phys_err_m"]
            all_actions.append({"robot": b, "goal_kind": a.get("goal_kind", "stochastic"), "status": a.get("status", ""), "wp_id": a.get("wp_id", ""), "phys_err_m": a.get("phys_err_m")})

        od = compute_exact_operational_durations(timelines[b], m_ws, m_we, watchdog_stop_s=wd_by_bot[b], termination_s=term_by_bot[b])
        sh_bd = compute_safe_hold_breakdown(timelines[b], m_ws, m_we)
        stop_req_ns = int(round(term_by_bot[b] * 1e9)) if term_by_bot[b] is not None else m_we_ns
        stop_v5 = verify_physical_stop_from_raw(dp, ds, stop_req_ns, tr.get("wheel_mag_hist") or [])
        tr["task60_operational_durations"] = {k: v for k, v in od.items() if k != "intervals"}
        tr["task60_stop_check"] = stop_v5
        (sdir / f"{b}_trace.json").write_text(json.dumps(tr) + "\n")

        stoch = [a for a in (tr.get("actions") or []) if not str(a.get("goal_kind", "")).startswith("recovery")]
        st_counts = classify_action_status_counts(stoch)
        rec_life = associate_recovery_lifecycle(evs)
        rmse = compute_localization_rmse_families(tr.get("tf_provenance") or [], dp, timelines[b], mission_start_s=m_ws, mission_end_s=m_we, termination_s=term_by_bot[b])
        emcon = _parse_emcon_diag_counters(sdir / b / "controller.log")
        sv = sum(
            1 for d in apfs
            if d.get("gf_speed_cap_mps") is not None and float(d["gf_speed_cap_mps"]) >= 0.0
            and d.get("v_cmd") is not None and abs(float(d["v_cmd"])) > float(d["gf_speed_cap_mps"]) + 1e-3
        )
        nw = sum(1 for e in evs if e.get("event") == "NO_VALID_WAYPOINT")
        md = motion_by_bot[b]
        max_wheel = max_wheel_speed_or_none(tr.get("wheel_mag_hist") or [])
        clp_val = emcon.get("actual_vel_clamps_total")
        clp_int = int(clp_val) if isinstance(clp_val, int) else 0
        zm_cause = classify_zero_motion_cause(
            max_wheel_rad_s=max_wheel, n_cmd_vel=int(emcon.get("n_cmd_lines", 0)),
            path_m=float(md["path_m"]), emcon_clamp_count=clp_int,
        )
        # Count Task 60 P6/P7 recovery source types
        rec_sources = [e.get("generation_source") for e in evs if e.get("event") == "DISPATCHED" and "recovery" in str(e.get("generation_source", ""))]
        per_bot[b] = {
            "variant": variant,
            "stoch_total": st_counts["total"],
            "stoch_succeeded": st_counts["succeeded"],
            "stoch_aborted": st_counts["aborted"],
            "stoch_canceled": st_counts["canceled"],
            "stoch_rejected": st_counts["rejected"],
            "stoch_unresolved": st_counts["unresolved"],
            "stoch_suc_le2m": sum(1 for a in stoch if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 2.0),
            "stoch_suc_le1m": sum(1 for a in stoch if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 1.0),
            "stoch_suc_gt10m": sum(1 for a in stoch if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) > 10.0),
            "rec_total": len(rec_life),
            "rec_succeeded": sum(1 for x in rec_life if x["is_action_succeeded"]),
            "rec_sources": rec_sources,
            "no_valid_wp_events": nw,
            "safe_hold_entered": bool((tr.get("recovery_summary") or {}).get("safe_hold_entered")),
            "safe_hold_breakdown": sh_bd,
            "patrol_s": round(od["patrol_duration_s"], 3),
            "safe_hold_s": round(float((od.get("durations_s") or {}).get("SAFE_HOLD", 0.0)), 3),
            "phys_path_m": md["path_m"], "phys_moving_s": md["moving_s"],
            "phys_stationary_s": md["stationary_s"], "phys_unknown_s": md["unknown_s"],
            "max_moving_streak_s": md["max_moving_streak_s"], "max_immob_streak_s": md["max_immob_streak_s"],
            "zero_motion_run": md["path_m"] < 0.05,
            "zero_motion_cause": zm_cause,
            "max_wheel_rad_s": round(max_wheel, 5) if max_wheel is not None else None,
            "crossings": int(tr.get("reported_crossings", 0) or 0),
            "speed_cap_violations": sv,
            "emcon_diag": emcon,
            "preflight_actuation": _PREFLIGHT_RESULTS.get(f"{sdir.name}/{b}") or (
                json.loads((sdir / b / "preflight_actuation.json").read_text())
                if (sdir / b / "preflight_actuation.json").exists() else None
            ),
            "emcon_runtime_faults": int(emcon.get("emcon_rt_faults", 0)),
            "emcon_clamps": clp_val,
            "final_stop_verified": bool(tr.get("final_stop_verified")),
            "stop_v5": stop_v5,
            "rmse_m": rmse["families"]["all_available_combined"]["rmse_m"],
            "coverage": extract_canonical_coverage_v3(proj_cov, dual_proj, b),
        }

    fa = compute_exact_fleet_patrol_availability(timelines, m_ws, m_we, watchdog_stop_by_bot=wd_by_bot, termination_by_bot=term_by_bot)
    mov_v3 = compute_verified_fleet_movement_v3(motion_by_bot, m_ws_ns, m_we_ns)
    summ["region_mode"] = "whole_map"
    summ["experiment_mode"] = mode
    summ["runtime_params"] = dict(summ.get("runtime_params") or {})
    summ["runtime_params"]["enable_terrain_aware_sblp"] = bool(_ACTIVE_CFG["ta"])
    summ["runtime_params"]["t60_cfg"] = dict(_ACTIVE_CFG)
    summ["mission_window_ns"] = {"mission_start_ns": m_ws_ns, "mission_budget_end_ns": int(round((m_ws + float(target_sim_s)) * 1e9)), "mission_end_ns": m_we_ns}
    summ["fleet_patrol_availability"] = {k: v for k, v in fa.items() if k != "intervals"}
    summ["common_mission_window_s"] = round(max(0.0, m_we - m_ws), 4)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")

    out = {
        "session": sdir.name, "group": grp, "variant": variant, "experiment_mode": mode,
        "target_sim_s": float(target_sim_s),
        "common_mission_window_s": round(max(0.0, m_we - m_ws), 4),
        "inter_robot_min_clearance_m": min_clr,
        "per_robot": per_bot,
        "fleet_patrol_availability": {k: v for k, v in fa.items() if k != "intervals"},
        "verified_fleet_movement_v3": mov_v3,
        "projected_lidar_coverage": proj_cov,
        "dual_lidar_projection": dual_proj,
    }
    out["consistency_v3"] = check_numerical_consistency_v3(out, all_actions, mov_v3)
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task60_replay_v19.py"), str(sdir)]
    if summ.get("runtime_params", {}).get("record_lidar"):
        cmd.append("--require-sensor")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    try:
        rv19 = json.loads(p.stdout)
    except Exception:
        rv19 = {"ok": False, "verifier": "task60_replay_v19.py (v19)", "errors": [f"rc={p.returncode}", p.stderr[-300:]]}
    out["replay_v19"] = rv19
    (sdir / "task60_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    vc = rv19.get("counts") or {}
    print(
        f"  [T60 {sdir.name}] v19={rv19.get('ok')}(ta={vc.get('audited_ta',0)}/{vc.get('expected_ta',0)},err={rv19.get('errors',[])[:2]}) "
        f"cons={out['consistency_v3']['ok']} mov_all={mov_v3.get('MOV_3_VERIFIED_s',0):.1f}s "
        f"path={sum(per_bot[b]['phys_path_m'] for b in bots):.1f}m "
        f"<=2m={sum(per_bot[b]['stoch_suc_le2m'] for b in bots)} "
        f"rec={sum(per_bot[b]['rec_succeeded'] for b in bots)}/{sum(per_bot[b]['rec_total'] for b in bots)} "
        f"zm={sum(1 for b in bots if per_bot[b]['zero_motion_run'])}",
        flush=True,
    )
    return out


def _run_spec(out_dir: Path, key: str, variant: str, dur: float, bots: list[str], dem, *, tag_override: str | None = None, mode: str = "fleet") -> dict[str, Any]:
    if key in FORBIDDEN_KEYS:
        raise SystemExit(f"REFUSED: {key} is strictly reserved and forbidden in Task 60!")
    if key not in ALLOWED_SEEDS:
        raise SystemExit(f"Unknown key {key!r}; allowed={sorted(ALLOWED_SEEDS)}")
    _set_variant(variant)
    tag = tag_override or f"{key}_{variant}"
    seeds = {b: ALLOWED_SEEDS[key][b] for b in bots}
    for attempt in range(2):
        try:
            t51.run_async_session(
                out_dir, tag, bots, seeds, dem,
                target_sim_s=dur, curved_reverse=True, short_escape_arcs=False,
            )
            break
        except RuntimeError as exc:
            if attempt == 0 and ("Fleet readiness timeout" in str(exc) or "ACTUATION_UNAVAILABLE" in str(exc)):
                print(f"  [RETRY] {tag}: {exc}; cleaning & retrying once...", flush=True)
                for b in bots:
                    subprocess.run(
                        ["gz", "service", "-s", "/world/thar_desert/remove", "--reqtype", "gz.msgs.Entity",
                         "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", f'name: "{b}" type: MODEL'],
                        capture_output=True,
                    )
                time.sleep(4.0)
                continue
            raise
    return _enrich_t60(out_dir / tag, target_sim_s=dur, variant=variant, grp=key, mode=mode)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="Comma-separated KEY:VARIANT[:DUR[:BOTS[:TAG]]]")
    args = ap.parse_args()
    for item in [x.strip() for x in args.specs.split(",") if x.strip()]:
        if item.split(":")[0] in FORBIDDEN_KEYS:
            raise SystemExit("REFUSED: J4 and J5 are strictly reserved in Task 60!")

    _apply_whole_map()
    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T60_campaign_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    payload: dict[str, Any] = {"code_commit": commit, "specs": args.specs, "sessions": []}
    rclpy.init()
    clk = None
    try:
        clk = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        for item in [x.strip() for x in args.specs.split(",") if x.strip()]:
            parts = item.split(":")
            key, var = parts[0], parts[1]
            dur = float(parts[2]) if len(parts) >= 3 and parts[2] else 600.0
            bots = [b.strip() for b in parts[3].split("+") if b.strip()] if len(parts) >= 4 and parts[3] else ["alpha", "beta", "gamma"]
            tag_ov = parts[4] if len(parts) >= 5 and parts[4] else None
            mode = "diagnostic_single_robot" if len(bots) == 1 else "fleet"
            payload["sessions"].append(_run_spec(out_dir, key, var, dur, bots, dem, tag_override=tag_ov, mode=mode))
    finally:
        if clk is not None:
            cleanup_owned_group(clk.pid, clk)
        rclpy.shutdown()
    payload["post_gz_pubs"] = {
        f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t)
        for b in ("alpha", "beta", "gamma")
        for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))
    }
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"=== TASK 60 DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
