#!/usr/bin/env python3
"""Task 54 P3/P4/P6/P8: Authoritative-Mission-Window Fleet Runner & Whole-Map
Three-Fixed-Region Evaluation Runner (separate-process Replay v13 + EMCON continuous
feedback health + enforced GeofenceSupervisor + diverse corridor-retrace recovery).

Loads the static whole-map partition directly from:
  docs/validation/task54_sustained_patrol_and_full_map/region_definition.json
Never modifies historical Task 17-53 evidence. Zero ground truth in production control.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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
OUT_ROOT = REPO / "docs/validation/task54_sustained_patrol_and_full_map"
RUNS_DIR = OUT_ROOT / "runs"
REGION_DEF = OUT_ROOT / "region_definition.json"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task37_independent_raster import load_dem_bin  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _gz_pub_count, _start_clock_bridge  # noqa: E402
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

# Predeclared NEVER-USED whole-map seed triples (distinct from Tasks 49-53!)
WHOLE_MAP_SEEDS = {
    "W2_fullmap_211_307_401": {"alpha": 211, "beta": 307, "gamma": 401},
    "W3_fullmap_503_607_709": {"alpha": 503, "beta": 607, "gamma": 709},
    "W4_heldout_809_907_997": {"alpha": 809, "beta": 907, "gamma": 997},
    "W5_endurance_1013_1103_1201": {"alpha": 1013, "beta": 1103, "gamma": 1201},
}

_ORIG_WRITE_NAV_YAML = t51._write_robot_nav_yaml
_ORIG_REGIONS_CFG = {k: dict(v) for k, v in t51.REGIONS_CFG.items()}


def _patched_write_robot_nav_yaml(bdir: Path, bot: str, poly: list[tuple[float, float]], **kwargs) -> Path:
    p = _ORIG_WRITE_NAV_YAML(bdir, bot, poly, **kwargs)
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


t51._write_robot_nav_yaml = _patched_write_robot_nav_yaml


def _apply_region_mode(whole_map: bool) -> dict[str, Any]:
    if not whole_map:
        t51.REGIONS_CFG = {k: dict(v) for k, v in _ORIG_REGIONS_CFG.items()}
        return {"mode": "legacy_small_regions", "regions": t51.REGIONS_CFG}
    rd = json.loads(REGION_DEF.read_text())
    new_cfg = {}
    for b, info in rd["regions"].items():
        new_cfg[b] = {
            "spawn": tuple(info["spawn_xy"]),
            "box": [tuple(pt) for pt in info["polygon"]],
        }
    t51.REGIONS_CFG = new_cfg
    return rd


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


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


def _run_replay_v13_subprocess(sdir: Path, require_sensor: bool = False) -> dict[str, Any]:
    """P4.3: ALWAYS execute Replay v13 in a separate OS process after files are finalized."""
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task54_replay_v13.py"), str(sdir)]
    if require_sensor:
        cmd.append("--require-sensor")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"ok": False, "verifier": "task54_replay_v13.py (v13)", "run_dir": sdir.name, "errors": [f"subproc_rc={p.returncode}:{p.stderr[:200]}"]}


def _enrich_session_t54(sdir: Path, *, target_sim_s: float, region_mode: str) -> dict[str, Any]:
    summ = json.loads((sdir / "summary.json").read_text())
    bots = summ.get("expected_robots") or []
    regions = {b: [tuple(p) for p in summ["regions"][b]] for b in bots}
    timelines: dict[str, list[tuple[float, str]]] = {}
    wd_by_bot: dict[str, float | None] = {}
    term_by_bot: dict[str, float | None] = {}
    scans_by_bot: dict[str, list[dict[str, Any]]] = {}
    dual_proj: dict[str, Any] = {}
    per_bot: dict[str, Any] = {}
    ws_list, we_list, sr_list = [], [], []

    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        poses_raw = [p for p in _load_jsonl(sdir / f"{b}_pose.jsonl") if p.get("stamp_ns") is not None]
        dedup_poses = []
        for p in sorted(poses_raw, key=lambda q: int(q["stamp_ns"])):
            if not dedup_poses or int(p["stamp_ns"]) > int(dedup_poses[-1]["stamp_ns"]):
                dedup_poses.append(p)
        dedup_stamps = [int(p["stamp_ns"]) for p in dedup_poses]
        tl = [(float(t), str(s)) for t, s in (tr.get("state_timeline") or [])]
        timelines[b] = tl
        ws = float(tr.get("window_start_sim_s") or (dedup_stamps[0] * 1e-9 if dedup_stamps else 0.0))
        we = float(tr.get("window_end_sim_s") or (dedup_stamps[-1] * 1e-9 if dedup_stamps else 0.0))
        ws_list.append(ws)
        we_list.append(we)
        sr = float(tr["final_stop_request_sim_s"]) if tr.get("final_stop_request_sim_s") is not None else None
        if sr is not None:
            sr_list.append(sr)
        wd_evs = tr.get("watchdog_ack_events") or []
        wd_t = next((float(e["sim_s"]) for e in wd_evs if e.get("state") == "WATCHDOG_TRIGGERED" and e.get("sim_s") is not None), None)
        wd_by_bot[b] = wd_t
        term_by_bot[b] = sr

        suc_le2 = tot_le2 = 0
        for a in tr.get("actions") or []:
            rs, gxy = a.get("result_sim_s"), a.get("goal_xy")
            if rs is not None and gxy:
                pe_rec = physical_error_at_ns(dedup_poses, int(round(float(rs) * 1e9)), (float(gxy[0]), float(gxy[1])), _stamps=dedup_stamps, _monotonic_ok=True)
                a["phys_err_nearest_m"] = a.get("phys_err_m")
                if pe_rec["valid"]:
                    a["phys_err_m"] = pe_rec["err_m"]
                    a["along_track_m"] = pe_rec.get("along_track_m")
                    a["cross_track_m"] = pe_rec.get("cross_track_m")
                    a["endpoint_bracket_s"] = pe_rec.get("interval_s")
            pv = a.get("phys_err_m")
            if pv is not None and float(pv) <= 2.0:
                tot_le2 += 1
                if a.get("status") == "SUCCEEDED":
                    suc_le2 += 1

        od = compute_exact_operational_durations(tl, ws, we, watchdog_stop_s=wd_t, termination_s=sr)
        tr["patrol_duration_s"] = od["patrol_duration_s"]
        tr["task54_operational_durations"] = {k: v for k, v in od.items() if k != "intervals"}
        tr["total_le_2m"] = tot_le2
        tr["succeeded_le_2m"] = suc_le2
        (sdir / f"{b}_trace.json").write_text(json.dumps(tr) + "\n")

        first_act = min((t for t, s in tl if s == "ACTIVE" and t >= ws - 10.0), default=ws)
        rmse_fams = compute_localization_rmse_families(tr.get("tf_provenance") or [], dedup_poses, tl, mission_start_s=first_act, mission_end_s=sr if sr is not None else we, termination_s=sr)

        npzp = sdir / f"{b}_lidar_scans.npz"
        if npzp.exists() and dedup_poses:
            escans = _load_npz_scans(npzp)
            scans_by_bot[b] = escans
            rscans = reproject_scans_to_gt_extrinsic(escans, dedup_poses)
            dual_proj[b] = compare_dual_lidar_projections(escans, rscans, regions[b], resolution_m=2.0 if region_mode == "whole_map" else 1.0)

        ctrl_log = (sdir / b / "controller.log").read_text(errors="replace") if (sdir / b / "controller.log").exists() else ""
        emcon_startup_holds = ctrl_log.count("awaiting_initial_valid_feedback")
        emcon_faults = (
            ctrl_log.count("ZERO valid complete")
            + sum(1 for ln in ctrl_log.splitlines() if "Continuous wheel-feedback fault active" in ln and "awaiting_initial_valid_feedback" not in ln)
        )
        apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")
        gf_states: dict[str, int] = {}
        apf_rej: dict[str, int] = {}
        speed_violations = 0
        trn_jump_nonzero = 0
        revs = 0
        for d in apfs:
            if d.get("rejected"):
                k = str(d.get("reject_reason", "unknown"))
                apf_rej[k] = apf_rej.get(k, 0) + 1
            if d.get("arc_reverse"):
                revs += 1
            gs = d.get("gf_state")
            if gs:
                gf_states[str(gs)] = gf_states.get(str(gs), 0) + 1
            cap = d.get("gf_speed_cap_mps")
            vc = d.get("v_cmd")
            if cap is not None and float(cap) >= 0.0 and vc is not None and abs(float(vc)) > float(cap) + 1e-3:
                speed_violations += 1
            tj = d.get("trn_applied_jump_m")
            if tj is not None and float(tj) > 0.0:
                trn_jump_nonzero += 1

        # Separate recovery attempt outcomes explicitly (P2.5)
        evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
        rec_targets = [e.get("detail", "") for e in evs if e.get("event") == "RECOVERY_STARTED"]
        wc = tr.get("wheel_cmp_hist") or []
        wc_nz = sum(1 for _, wm in wc if isinstance(wm, dict) and any(abs(float(v)) > 0.05 for v in wm.values()))

        per_bot[b] = {
            "rmse_families": rmse_fams,
            "emcon_faults": emcon_faults,
            "emcon_startup_holds": emcon_startup_holds,
            "wheel_cmp_total": len(wc),
            "wheel_cmp_nonzero": wc_nz,
            "action_counts": tr.get("action_counts"),
            "total_le_2m": tot_le2,
            "succeeded_le_2m": suc_le2,
            "recovery_summary": tr.get("recovery_summary"),
            "recovery_targets": rec_targets,
            "final_stop_verified": tr.get("final_stop_verified"),
            "crossings": tr.get("reported_crossings", 0),
            "max_excursion_m": (tr.get("containment") or {}).get("max_excursion_m", 0.0),
            "min_signed_clearance_m": (tr.get("containment") or {}).get("min_signed_clearance_m"),
            "apf_frames": len(apfs),
            "apf_rejections": apf_rej,
            "apf_reverse_frames": revs,
            "gf_states": gf_states,
            "speed_cap_violations": speed_violations,
            "trn_jump_nonzero_frames": trn_jump_nonzero,
        }

    # Authoritative bounded mission window [m_ws, m_ws + target_sim_s] (fixes P0.12!)
    first_acts = [min((t for t, s in timelines[b] if s == "ACTIVE" and t >= ws_list[i] - 10.0), default=ws_list[i]) for i, b in enumerate(bots)]
    m_ws = max(first_acts) if first_acts else (max(ws_list) if ws_list else 0.0)
    m_we_raw = min(sr_list) if len(sr_list) == len(bots) and sr_list else (min(we_list) if we_list else 0.0)
    m_we = min(m_we_raw, m_ws + float(target_sim_s))
    fa = compute_exact_fleet_patrol_availability(timelines, m_ws, m_we, watchdog_stop_by_bot=wd_by_bot, termination_by_bot=term_by_bot)
    proj_cov = evaluate_projected_lidar_and_revisits(
        scans_by_bot, regions, resolution_m=2.0 if region_mode == "whole_map" else 1.0, absence_interval_s=10.0
    ) if scans_by_bot else {"available": False}

    summ["region_mode"] = region_mode
    summ["mission_window_ns"] = {
        "mission_start_ns": int(round(m_ws * 1e9)),
        "mission_budget_end_ns": int(round((m_ws + float(target_sim_s)) * 1e9)),
        "mission_end_ns": int(round(m_we * 1e9)),
    }
    summ["fleet_patrol_availability"] = {k: v for k, v in fa.items() if k != "intervals"}
    summ["common_mission_window_s"] = round(max(0.0, m_we - m_ws), 4)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")

    # Separate-process Replay v13!
    rv13 = _run_replay_v13_subprocess(sdir, require_sensor=bool(summ.get("runtime_params", {}).get("record_lidar")))
    out = {
        "session": sdir.name,
        "region_mode": region_mode,
        "target_sim_s": float(target_sim_s),
        "common_mission_window_s": round(max(0.0, m_we - m_ws), 4),
        "per_robot": per_bot,
        "fleet_patrol_availability": fa,
        "projected_lidar_coverage": proj_cov,
        "dual_lidar_projection": dual_proj,
        "replay_v13": rv13,
    }
    (sdir / "task54_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    cross = {b: per_bot[b]["crossings"] for b in bots}
    rmses = {b: per_bot[b]["rmse_families"]["families"]["all_available_combined"]["rmse_m"] for b in bots}
    sv = {b: per_bot[b]["speed_cap_violations"] for b in bots}
    print(f"  [T54 {sdir.name}] v13={rv13['ok']} cross={cross} sv={sv} rmse={rmses} errs={rv13['errors'][:3]}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["f2_120s", "group_c", "group_d", "group_u", "group_v", "w0", "w1_boundary", "w2_w3_w4", "w5"],
        required=True,
    )
    ap.add_argument("--sim-s", type=float, default=None)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    is_whole = args.mode in ("w0", "w1_boundary", "w2_w3_w4", "w5")
    reg_info = _apply_region_mode(is_whole)
    reg_mode = "whole_map" if is_whole else "legacy_small"

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T54_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {
        "mode": args.mode,
        "region_mode": reg_mode,
        "code_commit": commit,
        "run_id": out_dir.name,
        "sessions": [],
    }
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "f2_120s":
            dur = args.sim_s or 120.0
            combos = [(a, b, c) for a in (False, True) for b in (False, True) for c in (False, True)]
            rng = random.Random(5403)
            for rep in range(1, max(1, int(args.reps)) + 1):
                order = list(combos)
                rng.shuffle(order)
                for crev, sesc, rec in order:
                    tag = f"F2L_A{int(crev)}B{int(sesc)}C{int(rec)}_r{rep}"
                    t51.run_async_session(
                        out_dir, tag, ["beta"], {"beta": 2026}, dem,
                        target_sim_s=dur, enable_recovery=rec, geofence_prot=True,
                        curved_reverse=crev, short_escape_arcs=sesc,
                        geofence_margin_m=1.0, record_lidar=False,
                        spawn_overrides={"beta": (107.8, -35.0, -2.6)},
                    )
                    payload["sessions"].append(_enrich_session_t54(out_dir / tag, target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "group_c":
            dur = args.sim_s or 600.0
            for tag, seeds in [
                ("C1_42_101_2026", {"alpha": 42, "beta": 101, "gamma": 2026}),
                ("C2_101_2026_42", {"alpha": 101, "beta": 2026, "gamma": 42}),
                ("C3_2026_42_101", {"alpha": 2026, "beta": 42, "gamma": 101}),
            ]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t54(out_dir / tag, target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "group_d":
            dur = args.sim_s or 1200.0
            t51.run_async_session(out_dir, "D1_ext_7_777_31415", ["alpha", "beta", "gamma"], {"alpha": 7, "beta": 777, "gamma": 31415}, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
            payload["sessions"].append(_enrich_session_t54(out_dir / "D1_ext_7_777_31415", target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "group_u":
            dur = args.sim_s or 600.0
            for tag, seeds in [
                ("U1_post_emcon_17_23_37", {"alpha": 17, "beta": 23, "gamma": 37}),
                ("U2_post_emcon_53_89_149", {"alpha": 53, "beta": 89, "gamma": 149}),
            ]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t54(out_dir / tag, target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "group_v":
            dur = args.sim_s or 600.0
            for tag, seeds in [
                ("V1_reg_131_197_257", {"alpha": 131, "beta": 197, "gamma": 257}),
                ("V2_reg_311_409_521", {"alpha": 311, "beta": 409, "gamma": 521}),
                ("V3_reg_613_733_887", {"alpha": 613, "beta": 733, "gamma": 887}),
            ]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t54(out_dir / tag, target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "w0":
            dur = args.sim_s or 60.0
            t51.run_async_session(out_dir, "W0_fullmap_smoke", ["alpha", "beta", "gamma"], {"alpha": 211, "beta": 307, "gamma": 401}, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
            payload["sessions"].append(_enrich_session_t54(out_dir / "W0_fullmap_smoke", target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "w1_boundary":
            dur = args.sim_s or 180.0
            # Spawn near opposite sides of shared vertical borders X=-150 (A|B) and X=+150 (B|C)
            # Clear local spots checked against continuous_planner_map.pgm / region_definition.json
            t51.run_async_session(
                out_dir, "W1_shared_boundary", ["alpha", "beta", "gamma"],
                {"alpha": 173, "beta": 277, "gamma": 389}, dem,
                target_sim_s=dur, curved_reverse=True, short_escape_arcs=False,
                spawn_overrides={"alpha": (-158.0, -20.0, 0.0), "beta": (-142.0, -20.0, math.pi), "gamma": (158.0, -20.0, math.pi)},
            )
            payload["sessions"].append(_enrich_session_t54(out_dir / "W1_shared_boundary", target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "w2_w3_w4":
            dur = args.sim_s or 600.0
            for tag in ("W2_fullmap_211_307_401", "W3_fullmap_503_607_709", "W4_heldout_809_907_997"):
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], WHOLE_MAP_SEEDS[tag], dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t54(out_dir / tag, target_sim_s=dur, region_mode=reg_mode))
        elif args.mode == "w5":
            dur = args.sim_s or 1200.0
            tag = "W5_endurance_1013_1103_1201"
            t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], WHOLE_MAP_SEEDS[tag], dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
            payload["sessions"].append(_enrich_session_t54(out_dir / tag, target_sim_s=dur, region_mode=reg_mode))
    finally:
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 54 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
