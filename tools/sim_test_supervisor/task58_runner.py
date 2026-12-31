#!/usr/bin/env python3
"""Task 58 P8: Whole-Map Campaign Runner (Measurement v3, Replay v17,
UNKNOWN_FLEET_STATE separation, revisit_count, consistency_v3, J1-J5 held-out).
"""
from __future__ import annotations

import argparse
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

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task58_local_mobility_and_recovery"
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
from task57_measurement import bracketed_pose_at_ns, extract_motion_and_unknown_intervals  # noqa: E402
from task58_measurement import (  # noqa: E402
    check_numerical_consistency_v3,
    compute_verified_fleet_movement_v3,
    extract_canonical_coverage_v3,
)

DEV_SEEDS = {
    "W3": {"alpha": 503, "beta": 607, "gamma": 709},
    "W5": {"alpha": 1013, "beta": 1103, "gamma": 1201},
    "N1": {"alpha": 2203, "beta": 2309, "gamma": 2411},
    "N2": {"alpha": 2503, "beta": 2609, "gamma": 2711},
    "N3": {"alpha": 2801, "beta": 2903, "gamma": 3001},
    "H1": {"alpha": 3109, "beta": 3203, "gamma": 3301},
    "H2": {"alpha": 3407, "beta": 3511, "gamma": 3607},
    "H3": {"alpha": 3701, "beta": 3803, "gamma": 3907},
}
# Verified unused across repository history!
HELDOUT_SEEDS = {
    "J1": {"alpha": 4001, "beta": 4111, "gamma": 4211},
    "J2": {"alpha": 4327, "beta": 4421, "gamma": 4513},
    "J3": {"alpha": 4621, "beta": 4721, "gamma": 4813},
    "J4": {"alpha": 4931, "beta": 5003, "gamma": 5101},
    "J5": {"alpha": 5209, "beta": 5303, "gamma": 5413},
}

_ACTIVE_CFG: dict[str, Any] = {
    "variant": "t58_a5",
    "ta": True, "obs": True, "mem": True, "len_cond": True,
    "pool_size": 8, "risk_lambda": 4.0, "uniform_mix": 0.10,
}

_ORIG_WRITE_NAV = t51._write_robot_nav_yaml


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
        f"candidate_log_path:={cand_log}",
    ], bdir / "sblp.log")


t51._write_robot_nav_yaml = _patched_nav
t51._launch_sblp_node = _patched_launch_sblp


def _apply_whole_map():
    rd = json.loads(REGION_DEF.read_text())
    t51.REGIONS_CFG = {b: {"spawn": tuple(info["spawn_xy"]), "box": [tuple(pt) for pt in info["polygon"]]} for b, info in rd["regions"].items()}


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _load_npz_scans(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    z = np.load(path, allow_pickle=False)
    rxy, offs, stamps, poses, modes, valids = z["returns_xy"], z["offsets"], z["stamps"], z["sensor_xy_yaw"], z["tf_modes"], z["valid"]
    return [
        {"src_sim_s": float(stamps[i]), "sensor_xy_yaw": [float(v) for v in poses[i]] if all(math.isfinite(float(v)) for v in poses[i]) else None, "tf_mode": str(modes[i]), "returns_world_xy": rxy[int(offs[i]):int(offs[i + 1])], "valid": bool(valids[i])}
        for i in range(len(stamps))
    ]


def _enrich_t58(sdir: Path, *, target_sim_s: float, variant: str, grp: str) -> dict[str, Any]:
    summ = json.loads((sdir / "summary.json").read_text())
    bots = summ.get("expected_robots") or []
    regions = {b: [tuple(p) for p in summ["regions"][b]] for b in bots}
    timelines: dict[str, list[tuple[float, str]]] = {}
    wd_by_bot: dict[str, float | None] = {}
    term_by_bot: dict[str, float | None] = {}
    ws_list, we_list, sr_list = [], [], []
    poses_by_bot, stamps_by_bot, scans_by_bot, dual_proj = {}, {}, {}, {}

    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        dp = []
        for p in sorted([q for q in _load_jsonl(sdir / f"{b}_pose.jsonl") if q.get("stamp_ns") is not None], key=lambda q: int(q["stamp_ns"])):
            if not dp or int(p["stamp_ns"]) > int(dp[-1]["stamp_ns"]):
                dp.append(p)
        poses_by_bot[b] = dp
        stamps_by_bot[b] = [int(p["stamp_ns"]) for p in dp]
        tl = [(float(t), str(s)) for t, s in (tr.get("state_timeline") or [])]
        timelines[b] = tl
        ws = float(tr.get("window_start_sim_s") or (stamps_by_bot[b][0] * 1e-9 if stamps_by_bot[b] else 0.0))
        we = float(tr.get("window_end_sim_s") or (stamps_by_bot[b][-1] * 1e-9 if stamps_by_bot[b] else 0.0))
        ws_list.append(ws); we_list.append(we)
        sr = float(tr["final_stop_request_sim_s"]) if tr.get("final_stop_request_sim_s") is not None else None
        if sr is not None: sr_list.append(sr)
        wd_evs = tr.get("watchdog_ack_events") or []
        wd_by_bot[b] = next((float(e["sim_s"]) for e in wd_evs if e.get("state") == "WATCHDOG_TRIGGERED" and e.get("sim_s") is not None), None)
        term_by_bot[b] = sr

    first_acts = [min((t for t, s in timelines[b] if s == "ACTIVE" and t >= ws_list[i] - 10.0), default=ws_list[i]) for i, b in enumerate(bots)]
    m_ws = max(first_acts) if first_acts else (max(ws_list) if ws_list else 0.0)
    m_we = min(max(sr_list) if sr_list else (max(we_list) if we_list else 0.0), m_ws + float(target_sim_s))
    m_ws_ns, m_we_ns = int(round(m_ws * 1e9)), int(round(m_we * 1e9))

    motion_by_bot = {b: extract_motion_and_unknown_intervals(poses_by_bot[b], m_ws_ns, m_we_ns) for b in bots}
    for b in bots:
        dp = poses_by_bot[b]
        npzp = sdir / f"{b}_lidar_scans.npz"
        if npzp.exists() and dp:
            es = _load_npz_scans(npzp)
            scans_by_bot[b] = es
            rs_gt = reproject_scans_to_gt_extrinsic(es, dp)
            dual_proj[b] = compare_dual_lidar_projections(es, rs_gt, regions[b], resolution_m=2.0)
    proj_cov = evaluate_projected_lidar_and_revisits(scans_by_bot, regions, resolution_m=2.0, absence_interval_s=10.0) if scans_by_bot else {"available": False}

    per_bot: dict[str, Any] = {}
    all_actions: list[dict[str, Any]] = []
    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        dp, ds = poses_by_bot[b], stamps_by_bot[b]
        evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
        apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")
        for a in tr.get("actions") or []:
            a.pop("phys_err_m", None)
            rs, gxy = a.get("result_sim_s"), a.get("goal_xy")
            if rs is not None and gxy and dp:
                bp = bracketed_pose_at_ns(dp, int(round(float(rs) * 1e9)), stamps_ns=ds)
                if bp["valid"]:
                    a["phys_err_m"] = round(math.hypot(float(gxy[0]) - bp["x"], float(gxy[1]) - bp["y"]), 5)
            all_actions.append({"robot": b, "goal_kind": a.get("goal_kind", "stochastic"), "status": a.get("status", ""), "wp_id": a.get("wp_id", ""), "phys_err_m": a.get("phys_err_m")})

        od = compute_exact_operational_durations(timelines[b], m_ws, m_we, watchdog_stop_s=wd_by_bot[b], termination_s=term_by_bot[b])
        tr["task58_operational_durations"] = {k: v for k, v in od.items() if k != "intervals"}
        (sdir / f"{b}_trace.json").write_text(json.dumps(tr) + "\n")

        stoch = [a for a in (tr.get("actions") or []) if not str(a.get("goal_kind", "")).startswith("recovery")]
        n_suc = sum(1 for a in stoch if a.get("status") == "SUCCEEDED")
        n_ab = sum(1 for a in stoch if a.get("status") == "ABORTED")
        n_can = sum(1 for a in stoch if a.get("status") == "CANCELED")
        n_unr = sum(1 for a in stoch if a.get("status") not in ("SUCCEEDED", "ABORTED", "CANCELED"))
        rec_life = associate_recovery_lifecycle(evs)
        rmse = compute_localization_rmse_families(tr.get("tf_provenance") or [], dp, timelines[b], mission_start_s=m_ws, mission_end_s=m_we, termination_s=term_by_bot[b])
        cl = (sdir / b / "controller.log").read_text(errors="replace") if (sdir / b / "controller.log").exists() else ""
        emcon_clamp = cl.count("Clamping nonzero cmd=")
        emcon_rt = cl.count("ZERO valid complete") + sum(1 for ln in cl.splitlines() if "Continuous wheel-feedback fault active" in ln and "awaiting_initial_valid_feedback" not in ln)
        sv = sum(1 for d in apfs if d.get("gf_speed_cap_mps") is not None and float(d["gf_speed_cap_mps"]) >= 0.0 and d.get("v_cmd") is not None and abs(float(d["v_cmd"])) > float(d["gf_speed_cap_mps"]) + 1e-3)
        nw = sum(1 for e in evs if e.get("event") == "NO_VALID_WAYPOINT")
        md = motion_by_bot[b]
        wm = tr.get("wheel_mag_hist") or []
        max_wheel = round(max((float(x[1]) for x in wm), default=0.0), 4)
        per_bot[b] = {
            "variant": variant,
            "stoch_total": len(stoch), "stoch_succeeded": n_suc, "stoch_aborted": n_ab, "stoch_canceled": n_can, "stoch_unresolved": n_unr,
            "stoch_suc_le2m": sum(1 for a in stoch if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 2.0),
            "stoch_suc_le1m": sum(1 for a in stoch if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 1.0),
            "stoch_suc_gt10m": sum(1 for a in stoch if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) > 10.0),
            "rec_total": len(rec_life), "rec_succeeded": sum(1 for x in rec_life if x["is_action_succeeded"]),
            "no_valid_wp_events": nw,
            "safe_hold_entered": bool((tr.get("recovery_summary") or {}).get("safe_hold_entered")),
            "patrol_s": round(od["patrol_duration_s"], 3),
            "safe_hold_s": round(float((od.get("durations_s") or {}).get("SAFE_HOLD", 0.0)), 3),
            "phys_path_m": md["path_m"], "phys_moving_s": md["moving_s"],
            "phys_stationary_s": md["stationary_s"], "phys_unknown_s": md["unknown_s"],
            "max_moving_streak_s": md["max_moving_streak_s"], "max_immob_streak_s": md["max_immob_streak_s"],
            "zero_motion_run": md["path_m"] < 0.05,
            "max_wheel_rad_s": max_wheel,
            "crossings": int(tr.get("reported_crossings", 0) or 0),
            "speed_cap_violations": sv, "emcon_runtime_faults": emcon_rt, "emcon_clamps": emcon_clamp,
            "final_stop_verified": bool(tr.get("final_stop_verified")),
            "rmse_m": rmse["families"]["all_available_combined"]["rmse_m"],
            "coverage": extract_canonical_coverage_v3(proj_cov, dual_proj, b),
        }

    fa = compute_exact_fleet_patrol_availability(timelines, m_ws, m_we, watchdog_stop_by_bot=wd_by_bot, termination_by_bot=term_by_bot)
    mov_v3 = compute_verified_fleet_movement_v3(motion_by_bot, m_ws_ns, m_we_ns)
    summ["region_mode"] = "whole_map"
    summ["runtime_params"] = dict(summ.get("runtime_params") or {})
    summ["runtime_params"]["enable_terrain_aware_sblp"] = bool(_ACTIVE_CFG["ta"])
    summ["runtime_params"]["t58_cfg"] = dict(_ACTIVE_CFG)
    summ["mission_window_ns"] = {"mission_start_ns": m_ws_ns, "mission_budget_end_ns": int(round((m_ws + float(target_sim_s)) * 1e9)), "mission_end_ns": m_we_ns}
    summ["fleet_patrol_availability"] = {k: v for k, v in fa.items() if k != "intervals"}
    summ["common_mission_window_s"] = round(max(0.0, m_we - m_ws), 4)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")

    out = {
        "session": sdir.name, "group": grp, "variant": variant,
        "target_sim_s": float(target_sim_s),
        "common_mission_window_s": round(max(0.0, m_we - m_ws), 4),
        "per_robot": per_bot,
        "fleet_patrol_availability": {k: v for k, v in fa.items() if k != "intervals"},
        "verified_fleet_movement_v3": mov_v3,
        "projected_lidar_coverage": proj_cov,
        "dual_lidar_projection": dual_proj,
    }
    out["consistency_v3"] = check_numerical_consistency_v3(out, all_actions, mov_v3)
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task58_replay_v17.py"), str(sdir)]
    if summ.get("runtime_params", {}).get("record_lidar"):
        cmd.append("--require-sensor")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    try:
        rv17 = json.loads(p.stdout)
    except Exception:
        rv17 = {"ok": False, "verifier": "task58_replay_v17.py (v17)", "errors": [f"rc={p.returncode}"]}
    out["replay_v17"] = rv17
    (sdir / "task58_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"  [T58 {sdir.name}] v17={rv17['ok']}(aud={rv17.get('ta_audited',0)}) cons={out['consistency_v3']['ok']} mov3={mov_v3['MOV_3_VERIFIED_s']:.1f}s mov0={mov_v3['MOV_0_VERIFIED_s']:.1f}s unk={mov_v3['UNKNOWN_FLEET_STATE_s']:.1f}s path={sum(per_bot[b]['phys_path_m'] for b in bots):.1f}m <=2m={sum(per_bot[b]['stoch_suc_le2m'] for b in bots)} nw={sum(per_bot[b]['no_valid_wp_events'] for b in bots)} clamp={ {b: per_bot[b]['emcon_clamps'] for b in bots} }", flush=True)
    return out


def _run_spec(out_dir: Path, key: str, variant: str, dur: float, dem) -> dict[str, Any]:
    all_seeds = {**DEV_SEEDS, **HELDOUT_SEEDS}
    _ACTIVE_CFG["variant"] = variant
    _ACTIVE_CFG["ta"] = (variant != "baseline")
    _ACTIVE_CFG["obs"] = (variant == "t58_a5")
    _ACTIVE_CFG["mem"] = (variant == "t58_a5")
    _ACTIVE_CFG["len_cond"] = (variant == "t58_a5")
    tag = f"{key}_{variant}"
    for attempt in range(2):
        try:
            t51.run_async_session(
                out_dir, tag, ["alpha", "beta", "gamma"], all_seeds[key], dem,
                target_sim_s=dur, curved_reverse=True, short_escape_arcs=False,
            )
            break
        except RuntimeError as exc:
            if attempt == 0 and "Fleet readiness timeout" in str(exc):
                print(f"  [RETRY] {tag} readiness timeout; cleaning & retrying once...", flush=True)
                for b in ("alpha", "beta", "gamma"):
                    subprocess.run(["gz", "service", "-s", "/world/thar_desert/remove", "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", f'name: "{b}" type: MODEL'], capture_output=True)
                time.sleep(4.0)
                continue
            raise
    return _enrich_t58(out_dir / tag, target_sim_s=dur, variant=variant, grp=key)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="Comma-separated KEY:VARIANT[:DUR]")
    args = ap.parse_args()
    _apply_whole_map()
    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T58_campaign_{ts}"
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
            dur = float(parts[2]) if len(parts) >= 3 else (1200.0 if key == "W5" else 600.0)
            payload["sessions"].append(_run_spec(out_dir, key, var, dur, dem))
    finally:
        if clk is not None:
            cleanup_owned_group(clk.pid, clk)
        rclpy.shutdown()
    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"=== TASK 58 DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
