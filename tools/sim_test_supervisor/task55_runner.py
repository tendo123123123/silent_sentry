#!/usr/bin/env python3
"""Task 55 P6/P7/P8: Whole-Map Baseline vs TA-SBLP Runner (Replay v14 + Authoritative
Mission-Window Clipping + Numeric Recovery Diversity + UUID Lifecycle Association).

Preserves Task 54 static whole-map 3-fixed-region partition:
  alpha: [-450,-150]x[-150,150], spawn (-335.0, 0.0)
  beta : [-150, 150]x[-150,150], spawn (   5.0, 0.0)
  gamma: [ 150, 450]x[-150,150], spawn ( 300.0, 5.0)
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
OUT_ROOT = REPO / "docs/validation/task55_terrain_aware_sblp"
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
    physical_error_at_ns,
    reproject_scans_to_gt_extrinsic,
)
from task55_measurement import associate_recovery_lifecycle, numeric_recovery_diversity  # noqa: E402

# Whole-map seeds (W2-W5 matched to Task 54; H1-H3 strictly unused held-out!)
MATCHED_SEEDS = {
    "W2": {"alpha": 211, "beta": 307, "gamma": 401},
    "W3": {"alpha": 503, "beta": 607, "gamma": 709},
    "W4": {"alpha": 809, "beta": 907, "gamma": 997},
    "W5": {"alpha": 1013, "beta": 1103, "gamma": 1201},
}
HELDOUT_SEEDS = {
    "H1": {"alpha": 1301, "beta": 1409, "gamma": 1511},
    "H2": {"alpha": 1601, "beta": 1709, "gamma": 1801},
    "H3": {"alpha": 1901, "beta": 2003, "gamma": 2111},
}

_ACTIVE_TA_CFG: dict[str, Any] = {
    "enabled": False,
    "pool_size": 8,
    "risk_lambda": 4.0,
    "uniform_mix": 0.10,
}

_ORIG_WRITE_NAV = t51._write_robot_nav_yaml


def _patched_nav_yaml(bdir: Path, bot: str, poly: list[tuple[float, float]], **kwargs) -> Path:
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


def _patched_launch_sblp(
    out_dir: Path, bot: str, *, seed: int, session_id: str, enable_recovery: bool = True,
) -> subprocess.Popen:
    bdir = out_dir / bot
    sblp_yaml = bdir / f"sblp_params_{bot}.yaml"
    en = "true" if _ACTIVE_TA_CFG["enabled"] else "false"
    return _spawn_owned([
        "ros2", "launch", "sblp_planner", "sblp_nav2.launch.py",
        f"namespace:={bot}",
        f"params_file:={sblp_yaml}",
        "use_sim_time:=true",
        "use_terrain_gating:=true",
        f"seed:={int(seed)}",
        f"session_id:={session_id}",
        "l_min:=8.0", "l_max:=80.0", "levy_beta:=1.8",
        "goal_timeout_s:=240.0", "goal_progress_timeout_s:=120.0",
        "terrain_cost_threshold:=0.8",
        f"enable_failure_recovery:={'true' if enable_recovery else 'false'}",
        "max_consecutive_aborts:=3",
        "max_recovery_attempts:=2",
        "geofence_runtime_margin_m:=0.5",
        f"enable_terrain_aware_sblp:={en}",
        f"terrain_candidate_pool_size:={int(_ACTIVE_TA_CFG['pool_size'])}",
        f"terrain_risk_lambda:={float(_ACTIVE_TA_CFG['risk_lambda'])}",
        f"terrain_uniform_mix:={float(_ACTIVE_TA_CFG['uniform_mix'])}",
    ], bdir / "sblp.log")


t51._write_robot_nav_yaml = _patched_nav_yaml
t51._launch_sblp_node = _patched_launch_sblp


def _apply_whole_map_regions() -> dict[str, Any]:
    rd = json.loads(REGION_DEF.read_text())
    t51.REGIONS_CFG = {
        b: {"spawn": tuple(info["spawn_xy"]), "box": [tuple(pt) for pt in info["polygon"]]}
        for b, info in rd["regions"].items()
    }
    return rd


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def _load_npz_scans(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    z = np.load(path, allow_pickle=False)
    rxy, offs, stamps = z["returns_xy"], z["offsets"], z["stamps"]
    poses, modes, valids = z["sensor_xy_yaw"], z["tf_modes"], z["valid"]
    out = []
    for i in range(len(stamps)):
        p = poses[i]
        ok_p = all(math.isfinite(float(v)) for v in p)
        out.append({
            "src_sim_s": float(stamps[i]),
            "sensor_xy_yaw": [float(p[0]), float(p[1]), float(p[2])] if ok_p else None,
            "tf_mode": str(modes[i]),
            "returns_world_xy": rxy[int(offs[i]):int(offs[i + 1])],
            "valid": bool(valids[i]),
        })
    return out


def _run_replay_v14(sdir: Path, require_sensor: bool = False) -> dict[str, Any]:
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task55_replay_v14.py"), str(sdir)]
    if require_sensor:
        cmd.append("--require-sensor")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"ok": False, "verifier": "task55_replay_v14.py (v14)", "run_dir": sdir.name, "errors": [f"rc={p.returncode}:{p.stderr[:180]}"]}


def _enrich_session_t55(sdir: Path, *, target_sim_s: float, variant: str, group_label: str) -> dict[str, Any]:
    summ = json.loads((sdir / "summary.json").read_text())
    bots = summ.get("expected_robots") or []
    regions = {b: [tuple(p) for p in summ["regions"][b]] for b in bots}
    timelines: dict[str, list[tuple[float, str]]] = {}
    wd_by_bot: dict[str, float | None] = {}
    term_by_bot: dict[str, float | None] = {}
    ws_list, we_list, sr_list = [], [], []
    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    stamps_by_bot: dict[str, list[int]] = {}
    scans_by_bot: dict[str, list[dict[str, Any]]] = {}
    dual_proj: dict[str, Any] = {}

    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        pr = [p for p in _load_jsonl(sdir / f"{b}_pose.jsonl") if p.get("stamp_ns") is not None]
        dp = []
        for p in sorted(pr, key=lambda q: int(q["stamp_ns"])):
            if not dp or int(p["stamp_ns"]) > int(dp[-1]["stamp_ns"]):
                dp.append(p)
        poses_by_bot[b] = dp
        stamps_by_bot[b] = [int(p["stamp_ns"]) for p in dp]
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

    # Authoritative bounded mission window [m_ws, m_we] clipped STRICTLY to target_sim_s (fixes P0.4!)
    first_acts = [min((t for t, s in timelines[b] if s == "ACTIVE" and t >= ws_list[i] - 10.0), default=ws_list[i]) for i, b in enumerate(bots)]
    m_ws = max(first_acts) if first_acts else (max(ws_list) if ws_list else 0.0)
    m_we_raw = min(sr_list) if len(sr_list) == len(bots) and sr_list else (min(we_list) if we_list else 0.0)
    m_we = min(m_we_raw, m_ws + float(target_sim_s))

    per_bot: dict[str, Any] = {}
    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        dp, ds = poses_by_bot[b], stamps_by_bot[b]
        evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
        apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")

        # Update physical error at result timestamp
        for a in tr.get("actions") or []:
            rs, gxy = a.get("result_sim_s"), a.get("goal_xy")
            if rs is not None and gxy and dp:
                pe_rec = physical_error_at_ns(dp, int(round(float(rs) * 1e9)), (float(gxy[0]), float(gxy[1])), _stamps=ds, _monotonic_ok=True)
                if pe_rec["valid"]:
                    a["phys_err_m"] = pe_rec["err_m"]
                    a["along_track_m"] = pe_rec.get("along_track_m")
                    a["cross_track_m"] = pe_rec.get("cross_track_m")

        # Clipped operational durations (STRICTLY inside [m_ws, m_we]!) — leave tr["patrol_duration_s"]
        # untouched for strict Replay v12/v13 unclipped backward compatibility!
        od = compute_exact_operational_durations(timelines[b], m_ws, m_we, watchdog_stop_s=wd_by_bot[b], termination_s=term_by_bot[b])
        tr["task55_operational_durations"] = {k: v for k, v in od.items() if k != "intervals"}
        (sdir / f"{b}_trace.json").write_text(json.dumps(tr) + "\n")

        # Separate stochastic vs recovery actions cleanly (fixes P0.2!)
        stoch_acts = [a for a in (tr.get("actions") or []) if not str(a.get("goal_kind", "")).startswith("recovery")]
        rec_life = associate_recovery_lifecycle(evs)
        rec_div = numeric_recovery_diversity(evs)

        # Physical path length & motion duration inside [m_ws, m_we]
        win_p = [p for p in dp if m_ws <= int(p["stamp_ns"]) * 1e-9 <= m_we]
        path_m = 0.0
        moving_s = 0.0
        for i in range(1, len(win_p)):
            dd = math.hypot(float(win_p[i]["x"]) - float(win_p[i - 1]["x"]), float(win_p[i]["y"]) - float(win_p[i - 1]["y"]))
            dt = (int(win_p[i]["stamp_ns"]) - int(win_p[i - 1]["stamp_ns"])) * 1e-9
            if 0.0 < dt < 1.0 and dd < 5.0:
                path_m += dd
                if dd / dt > 0.05:
                    moving_s += dt

        rmse_fams = compute_localization_rmse_families(tr.get("tf_provenance") or [], dp, timelines[b], mission_start_s=m_ws, mission_end_s=m_we, termination_s=term_by_bot[b])

        npzp = sdir / f"{b}_lidar_scans.npz"
        if npzp.exists() and dp:
            es = _load_npz_scans(npzp)
            scans_by_bot[b] = es
            rs_gt = reproject_scans_to_gt_extrinsic(es, dp)
            dual_proj[b] = compare_dual_lidar_projections(es, rs_gt, regions[b], resolution_m=2.0)

        ctrl_log = (sdir / b / "controller.log").read_text(errors="replace") if (sdir / b / "controller.log").exists() else ""
        emcon_rt = ctrl_log.count("ZERO valid complete") + sum(1 for ln in ctrl_log.splitlines() if "Continuous wheel-feedback fault active" in ln and "awaiting_initial_valid_feedback" not in ln)
        sv = sum(1 for d in apfs if d.get("gf_speed_cap_mps") is not None and float(d["gf_speed_cap_mps"]) >= 0.0 and d.get("v_cmd") is not None and abs(float(d["v_cmd"])) > float(d["gf_speed_cap_mps"]) + 1e-3)
        nca = sum(1 for d in apfs if d.get("rejected") and d.get("reject_reason") == "no_clear_arc")

        # TA-SBLP proposal statistics
        disp_stoch = [e for e in evs if e.get("event") == "DISPATCHED" and e.get("goal_kind") == "stochastic"]
        ta_risks = [float(e["ta_audit"]["selected_risk"]) for e in disp_stoch if isinstance(e.get("ta_audit"), dict) and e["ta_audit"].get("selected_risk") is not None]
        steps = [float(e["step_len_m"]) for e in disp_stoch if e.get("step_len_m") is not None]
        turns = [abs(float(e["turn_angle_rad"])) for e in disp_stoch if e.get("turn_angle_rad") is not None]

        per_bot[b] = {
            "variant": variant,
            "stoch_total": len(stoch_acts),
            "stoch_succeeded": sum(1 for a in stoch_acts if a.get("status") == "SUCCEEDED"),
            "stoch_aborted": sum(1 for a in stoch_acts if a.get("status") == "ABORTED"),
            "stoch_canceled": sum(1 for a in stoch_acts if a.get("status") == "CANCELED"),
            "stoch_suc_le2m": sum(1 for a in stoch_acts if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 2.0),
            "stoch_suc_le1m": sum(1 for a in stoch_acts if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 1.0),
            "rec_total": len(rec_life),
            "rec_succeeded": sum(1 for x in rec_life if x["is_action_succeeded"]),
            "rec_aborted": sum(1 for x in rec_life if x["status"] == "ABORTED"),
            "rec_canceled": sum(1 for x in rec_life if x["is_canceled"]),
            "rec_diversity": rec_div,
            "safe_hold_entered": bool((tr.get("recovery_summary") or {}).get("safe_hold_entered")),
            "patrol_s": round(od["patrol_duration_s"], 3),
            "safe_hold_s": round(float((od.get("durations_s") or {}).get("SAFE_HOLD", 0.0)), 3),
            "phys_path_m": round(path_m, 3),
            "phys_moving_s": round(moving_s, 3),
            "crossings": int(tr.get("reported_crossings", 0) or 0),
            "max_excursion_m": float((tr.get("containment") or {}).get("max_excursion_m", 0.0) or 0.0),
            "speed_cap_violations": sv,
            "no_clear_arc_frames": nca,
            "apf_frames": len(apfs),
            "emcon_runtime_faults": emcon_rt,
            "final_stop_verified": bool(tr.get("final_stop_verified")),
            "rmse_m": rmse_fams["families"]["all_available_combined"]["rmse_m"],
            "rmse_moving_m": rmse_fams["families"]["active_motion"]["rmse_m"],
            "step_lengths_m": steps,
            "abs_turn_angles_rad": turns,
            "ta_selected_risks": ta_risks,
        }

    fa = compute_exact_fleet_patrol_availability(timelines, m_ws, m_we, watchdog_stop_by_bot=wd_by_bot, termination_by_bot=term_by_bot)
    proj_cov = evaluate_projected_lidar_and_revisits(scans_by_bot, regions, resolution_m=2.0, absence_interval_s=10.0) if scans_by_bot else {"available": False}
    summ["region_mode"] = "whole_map"
    summ["runtime_params"] = dict(summ.get("runtime_params") or {})
    summ["runtime_params"]["enable_terrain_aware_sblp"] = bool(_ACTIVE_TA_CFG["enabled"])
    summ["runtime_params"]["ta_sblp_cfg"] = dict(_ACTIVE_TA_CFG)
    summ["mission_window_ns"] = {
        "mission_start_ns": int(round(m_ws * 1e9)),
        "mission_budget_end_ns": int(round((m_ws + float(target_sim_s)) * 1e9)),
        "mission_end_ns": int(round(m_we * 1e9)),
    }
    summ["fleet_patrol_availability"] = {k: v for k, v in fa.items() if k != "intervals"}
    summ["common_mission_window_s"] = round(max(0.0, m_we - m_ws), 4)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")

    out = {
        "session": sdir.name,
        "group": group_label,
        "variant": variant,
        "target_sim_s": float(target_sim_s),
        "common_mission_window_s": round(max(0.0, m_we - m_ws), 4),
        "per_robot": per_bot,
        "fleet_patrol_availability": {k: v for k, v in fa.items() if k != "intervals"},
        "projected_lidar_coverage": proj_cov,
        "dual_lidar_projection": dual_proj,
    }
    (sdir / "task55_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    rv14 = _run_replay_v14(sdir, require_sensor=bool(summ.get("runtime_params", {}).get("record_lidar")))
    out["replay_v14"] = rv14
    (sdir / "task55_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    d3 = float((fa.get("durations_s") or {}).get("3", (fa.get("durations_s") or {}).get(3, 0.0)))
    mw = float(fa.get("window_duration_s") or 1.0)
    print(f"  [T55 {sdir.name}] var={variant} v14={rv14['ok']} 3bot={d3:.1f}/{mw:.1f}s ({100*d3/max(1e-6,mw):.1f}%) suc={ {b: per_bot[b]['stoch_succeeded'] for b in bots} } ab={ {b: per_bot[b]['stoch_aborted'] for b in bots} } cross={ {b: per_bot[b]['crossings'] for b in bots} } errs={rv14['errors'][:2]}", flush=True)
    return out


def _run_pair(out_dir: Path, label: str, seeds: dict[str, int], dur: float, dem: np.ndarray, *, variant: str, ta_on: bool, spawn_overrides=None, bots=None) -> dict[str, Any]:
    _ACTIVE_TA_CFG["enabled"] = bool(ta_on)
    tag = f"{label}_{variant}"
    use_bots = bots or ["alpha", "beta", "gamma"]
    use_seeds = {b: seeds[b] for b in use_bots}
    for attempt in range(2):
        try:
            t51.run_async_session(
                out_dir, tag, use_bots, use_seeds, dem,
                target_sim_s=dur, curved_reverse=True, short_escape_arcs=False,
                spawn_overrides=spawn_overrides,
            )
            break
        except RuntimeError as exc:
            if attempt == 0 and "Fleet readiness timeout" in str(exc):
                print(f"  [RETRY] {tag} transient readiness timeout: {exc}; retrying once after cleanup...", flush=True)
                for b in use_bots:
                    subprocess.run([
                        "gz", "service", "-s", "/world/thar_desert/remove",
                        "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
                        "--timeout", "3000", "--req", f'name: "{b}" type: MODEL',
                    ], capture_output=True)
                time.sleep(4.0)
                continue
            raise
    return _enrich_session_t55(out_dir / tag, target_sim_s=dur, variant=variant, group_label=label)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ta_smoke", "f1_w5beta", "group_b_matched", "group_c_heldout", "group_d_endurance", "custom"], required=True)
    ap.add_argument("--sim-s", type=float, default=None)
    ap.add_argument("--only", type=str, default="", help="Comma-separated key:variant[:dur] specs, e.g. W3:baseline,W4:baseline,W4:tasblp,W5:tasblp:1200")
    args = ap.parse_args()

    _apply_whole_map_regions()
    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T55_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    payload: dict[str, Any] = {"mode": args.mode, "code_commit": commit, "ta_cfg": dict(_ACTIVE_TA_CFG), "sessions": []}

    rclpy.init()
    clk = None
    try:
        clk = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "ta_smoke":
            dur = args.sim_s or 90.0
            payload["sessions"].append(_run_pair(out_dir, "S0", MATCHED_SEEDS["W5"], dur, dem, variant="tasblp", ta_on=True))
        elif args.mode == "f1_w5beta":
            dur = args.sim_s or 180.0
            # Single-robot W5/beta controlled fixture: baseline vs TA-SBLP with exact seed 1103!
            payload["sessions"].append(_run_pair(out_dir, "F1_w5beta", {"beta": 1103}, dur, dem, variant="baseline", ta_on=False, bots=["beta"]))
            payload["sessions"].append(_run_pair(out_dir, "F1_w5beta", {"beta": 1103}, dur, dem, variant="tasblp", ta_on=True, bots=["beta"]))
        elif args.mode == "group_b_matched":
            # Alternating execution order to prevent systematic thermal/order bias!
            for idx, key in enumerate(("W2", "W3", "W4")):
                dur = args.sim_s or 600.0
                order = [("baseline", False), ("tasblp", True)] if idx % 2 == 0 else [("tasblp", True), ("baseline", False)]
                for var, ta in order:
                    payload["sessions"].append(_run_pair(out_dir, key, MATCHED_SEEDS[key], dur, dem, variant=var, ta_on=ta))
        elif args.mode == "group_c_heldout":
            for idx, key in enumerate(("H1", "H2", "H3")):
                dur = args.sim_s or 600.0
                order = [("baseline", False), ("tasblp", True)] if idx % 2 == 0 else [("tasblp", True), ("baseline", False)]
                for var, ta in order:
                    payload["sessions"].append(_run_pair(out_dir, key, HELDOUT_SEEDS[key], dur, dem, variant=var, ta_on=ta))
        elif args.mode == "group_d_endurance":
            dur = args.sim_s or 1200.0
            payload["sessions"].append(_run_pair(out_dir, "W5", MATCHED_SEEDS["W5"], dur, dem, variant="tasblp", ta_on=True))
        elif args.mode == "custom":
            all_seeds = {**MATCHED_SEEDS, **HELDOUT_SEEDS}
            for item in [x.strip() for x in args.only.split(",") if x.strip()]:
                parts = item.split(":")
                key, var = parts[0], parts[1]
                dur = float(parts[2]) if len(parts) >= 3 else (args.sim_s or (1200.0 if key == "W5" else 600.0))
                payload["sessions"].append(_run_pair(out_dir, key, all_seeds[key], dur, dem, variant=var, ta_on=(var == "tasblp")))
    finally:
        if clk is not None:
            cleanup_owned_group(clk.pid, clk)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 55 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
