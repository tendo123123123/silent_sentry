#!/usr/bin/env python3
"""Task 53 P5: Live Validation Campaign Runner (GeofenceSupervisor + Corridor-Retrace
Recovery + Canonical Measurement Contract + Replay v12).

Writes exclusively under `docs/validation/task53_patrol_reliability_and_containment/runs/`.
Never mutates historical Task 17-52 evidence. Uses GIL-free PoseSubprocProxy for all runs.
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
OUT_ROOT = REPO / "docs/validation/task53_patrol_reliability_and_containment"
RUNS_DIR = OUT_ROOT / "runs"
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
from task53_replay_verify import verify_async_sblp_fleet_v12  # noqa: E402

# Predeclared NEVER-USED held-out seed triples (checked against Tasks 49-52)
UNSEEN_V_SEEDS = {
    "V1_heldout_131_197_257": {"alpha": 131, "beta": 197, "gamma": 257},
    "V2_heldout_311_409_521": {"alpha": 311, "beta": 409, "gamma": 521},
    "V3_heldout_613_733_887": {"alpha": 613, "beta": 733, "gamma": 887},
}

_ORIG_WRITE_NAV_YAML = t51._write_robot_nav_yaml
_CURRENT_SUP_CFG: dict[str, Any] = {"enable_geofence_supervisor": False}


def _patched_write_robot_nav_yaml(bdir: Path, bot: str, poly: list[tuple[float, float]], **kwargs) -> Path:
    p = _ORIG_WRITE_NAV_YAML(bdir, bot, poly, **kwargs)
    if _CURRENT_SUP_CFG.get("enable_geofence_supervisor"):
        data = yaml.safe_load(p.read_text()) or {}
        fp = data["controller_server"]["ros__parameters"]["FollowPath"]
        fp["enable_geofence_supervisor"] = True
        fp["geofence_margin_m"] = float(_CURRENT_SUP_CFG.get("geofence_margin_m", 1.0))
        fp["geofence_max_margin_m"] = float(_CURRENT_SUP_CFG.get("geofence_max_margin_m", 6.0))
        fp["geofence_drift_rate_mps"] = float(_CURRENT_SUP_CFG.get("geofence_drift_rate_mps", 0.05))
        fp["geofence_max_trn_age_s"] = float(_CURRENT_SUP_CFG.get("geofence_max_trn_age_s", 90.0))
        fp["corr_diag_topic"] = "fuser/correction_diag"
        p.write_text(yaml.safe_dump(data))
    return p


t51._write_robot_nav_yaml = _patched_write_robot_nav_yaml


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


def _enrich_session_t53(sdir: Path, *, supervisor_enabled: bool) -> dict[str, Any]:
    """Canonical Task 53 P1 enrichment + Replay v12 verification.

    Fixes Task 52 P0.4: writes bracketed `physical_error_at_ns` DIRECTLY into `tr["actions"]`!
    Fixes Task 52 P0.1/P0.2: uses exact common mission interval & event-boundary intersection!
    Fixes Task 52 P0.12/P0.13: separates RMSE families & applies exact base->laser extrinsics!
    """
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
        # Deduplicate strictly monotonic poses if any rare duplicate exists in observer log
        dedup_poses = []
        for p in sorted(poses_raw, key=lambda q: int(q["stamp_ns"])):
            if not dedup_poses or int(p["stamp_ns"]) > int(dedup_poses[-1]["stamp_ns"]):
                dedup_poses.append(p)
        dedup_stamps = [int(p["stamp_ns"]) for p in dedup_poses]
        if len(dedup_poses) != len(poses_raw):
            (sdir / f"{b}_pose_raw_bak.jsonl").write_text((sdir / f"{b}_pose.jsonl").read_text())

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

        # P0.4 fix: write canonical integer-ns bracketed endpoints directly into tr["actions"]!
        suc_le2_new = 0
        tot_le2_new = 0
        for a in tr.get("actions") or []:
            rs = a.get("result_sim_s")
            gxy = a.get("goal_xy")
            if rs is not None and gxy:
                pe_rec = physical_error_at_ns(
                    dedup_poses,
                    int(round(float(rs) * 1e9)),
                    (float(gxy[0]), float(gxy[1])),
                    _stamps=dedup_stamps,
                    _monotonic_ok=True,
                )
                a["phys_err_nearest_m"] = a.get("phys_err_m")
                if pe_rec["valid"]:
                    a["phys_err_m"] = pe_rec["err_m"]
                    a["along_track_m"] = pe_rec.get("along_track_m")
                    a["cross_track_m"] = pe_rec.get("cross_track_m")
                    a["endpoint_bracket_s"] = pe_rec.get("interval_s")
                    a["endpoint_reason"] = pe_rec.get("reason")
            pe_val = a.get("phys_err_m")
            if pe_val is not None and float(pe_val) <= 2.0:
                tot_le2_new += 1
                if a.get("status") == "SUCCEEDED":
                    suc_le2_new += 1

        od = compute_exact_operational_durations(tl, ws, we, watchdog_stop_s=wd_t, termination_s=sr)
        tr["patrol_duration_s"] = od["patrol_duration_s"]
        tr["task53_operational_durations"] = {k: v for k, v in od.items() if k != "intervals"}
        tr["total_le_2m"] = tot_le2_new
        tr["succeeded_le_2m"] = suc_le2_new
        (sdir / f"{b}_trace.json").write_text(json.dumps(tr) + "\n")

        # P1.4 separated RMSE families
        first_act = min((t for t, s in tl if s == "ACTIVE" and t >= ws - 10.0), default=ws)
        rmse_fams = compute_localization_rmse_families(
            tr.get("tf_provenance") or [],
            dedup_poses,
            tl,
            mission_start_s=first_act,
            mission_end_s=sr if sr is not None else we,
            termination_s=sr,
        )

        # P1.5 extrinsic-aware dual LiDAR projection
        npzp = sdir / f"{b}_lidar_scans.npz"
        if npzp.exists() and dedup_poses:
            escans = _load_npz_scans(npzp)
            scans_by_bot[b] = escans
            rscans = reproject_scans_to_gt_extrinsic(escans, dedup_poses)
            dual_proj[b] = compare_dual_lidar_projections(escans, rscans, regions[b], resolution_m=1.0)

        # Stall-gate + APF diagnostics
        loc_log = (sdir / b / "loc.log").read_text(errors="replace") if (sdir / b / "loc.log").exists() else ""
        stall_triggers = loc_log.count("Wheel-vs-IMU yaw stall gate ACTIVE")
        ctrl_log = (sdir / b / "controller.log").read_text(errors="replace") if (sdir / b / "controller.log").exists() else ""
        emcon_zero_warns = ctrl_log.count("ZERO inbound") + ctrl_log.count("silent inbound joint_state drop")
        apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")
        gf_states: dict[str, int] = {}
        apf_rej: dict[str, int] = {}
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

        wc = tr.get("wheel_cmp_hist") or []
        wc_nz = sum(1 for _, wm in wc if isinstance(wm, dict) and any(abs(float(v)) > 0.05 for v in wm.values()))

        per_bot[b] = {
            "rmse_families": rmse_fams,
            "stall_gate_triggers": stall_triggers,
            "emcon_zero_wheel_warns": emcon_zero_warns,
            "wheel_cmp_total": len(wc),
            "wheel_cmp_nonzero": wc_nz,
            "action_counts": tr.get("action_counts"),
            "total_le_2m": tot_le2_new,
            "succeeded_le_2m": suc_le2_new,
            "recovery_summary": tr.get("recovery_summary"),
            "final_stop_verified": tr.get("final_stop_verified"),
            "crossings": tr.get("reported_crossings", 0),
            "max_excursion_m": (tr.get("containment") or {}).get("max_excursion_m", 0.0),
            "min_signed_clearance_m": (tr.get("containment") or {}).get("min_signed_clearance_m"),
            "apf_frames": len(apfs),
            "apf_rejections": apf_rej,
            "apf_reverse_frames": revs,
            "gf_states": gf_states,
        }

    # Exact common mission window (fleet ready -> earliest stop request)
    first_acts = [
        min((t for t, s in timelines[b] if s == "ACTIVE" and t >= ws_list[i] - 10.0), default=ws_list[i])
        for i, b in enumerate(bots)
    ]
    m_ws = max(first_acts) if first_acts else (max(ws_list) if ws_list else 0.0)
    m_we = min(sr_list) if len(sr_list) == len(bots) and sr_list else (min(we_list) if we_list else 0.0)
    fa = compute_exact_fleet_patrol_availability(
        timelines, m_ws, m_we, watchdog_stop_by_bot=wd_by_bot, termination_by_bot=term_by_bot
    )
    proj_cov = evaluate_projected_lidar_and_revisits(scans_by_bot, regions, resolution_m=1.0, absence_interval_s=10.0) if scans_by_bot else {"available": False}

    summ["geofence_supervisor_enabled"] = bool(supervisor_enabled)
    summ["fleet_patrol_availability"] = {k: v for k, v in fa.items() if k != "intervals"}
    summ["common_mission_window_s"] = round(max(0.0, m_we - m_ws), 4)
    (sdir / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")

    rv12 = verify_async_sblp_fleet_v12(sdir, require_sensor_archive=bool(summ.get("runtime_params", {}).get("record_lidar")))
    out = {
        "session": sdir.name,
        "geofence_supervisor_enabled": bool(supervisor_enabled),
        "common_mission_window_s": round(max(0.0, m_we - m_ws), 4),
        "per_robot": per_bot,
        "fleet_patrol_availability": fa,
        "projected_lidar_coverage": proj_cov,
        "dual_lidar_projection": dual_proj,
        "replay_v12": rv12,
    }
    (sdir / "task53_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    cross = {b: per_bot[b]["crossings"] for b in bots}
    rmses = {b: per_bot[b]["rmse_families"]["families"]["all_available_combined"]["rmse_m"] for b in bots}
    print(f"  [T53 {sdir.name}] v12={rv12['ok']} cross={cross} rmse={rmses} errs={rv12['errors'][:3]}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["f2_factorial", "group_b", "group_c", "group_d", "group_u", "group_v"],
        required=True,
    )
    ap.add_argument("--sim-s", type=float, default=None)
    ap.add_argument("--sup", action="store_true", help="Enable Task 53 GeofenceSupervisor (candidate)")
    args = ap.parse_args()

    _CURRENT_SUP_CFG["enable_geofence_supervisor"] = bool(args.sup)
    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T53_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {
        "mode": args.mode,
        "code_commit": commit,
        "run_id": out_dir.name,
        "geofence_supervisor_enabled": bool(args.sup),
        "sessions": [],
    }
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "f2_factorial":
            # Full 8-combo (A=curved_reverse, B=short_escape_arcs, C=recovery_sm) x 3 reps in randomized order!
            dur = args.sim_s or 60.0
            combos = [
                (a, b, c)
                for a in (False, True)
                for b in (False, True)
                for c in (False, True)
            ]
            rng = random.Random(5302)
            schedule = []
            for rep in range(1, 4):
                order = list(combos)
                rng.shuffle(order)
                for a, b, c in order:
                    schedule.append((rep, a, b, c))
            for rep, crev, sesc, rec in schedule:
                tag = f"F2_A{int(crev)}B{int(sesc)}C{int(rec)}_r{rep}"
                t51.run_async_session(
                    out_dir, tag, ["beta"], {"beta": 2026}, dem,
                    target_sim_s=dur, enable_recovery=rec, geofence_prot=True,
                    curved_reverse=crev, short_escape_arcs=sesc,
                    geofence_margin_m=1.0, record_lidar=False,
                    spawn_overrides={"beta": (107.8, -35.0, -2.6)},
                )
                payload["sessions"].append(_enrich_session_t53(out_dir / tag, supervisor_enabled=bool(args.sup)))
        elif args.mode == "group_b":
            dur = args.sim_s or 240.0
            for tag, seeds in [("B1_ab_42_101", {"alpha": 42, "beta": 101}), ("B2_ab_2026_777", {"alpha": 2026, "beta": 777})]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta"], seeds, dem, target_sim_s=dur, curved_reverse=False, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t53(out_dir / tag, supervisor_enabled=bool(args.sup)))
        elif args.mode == "group_c":
            dur = args.sim_s or 600.0
            for tag, seeds in [
                ("C1_42_101_2026", {"alpha": 42, "beta": 101, "gamma": 2026}),
                ("C2_101_2026_42", {"alpha": 101, "beta": 2026, "gamma": 42}),
                ("C3_2026_42_101", {"alpha": 2026, "beta": 42, "gamma": 101}),
            ]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t53(out_dir / tag, supervisor_enabled=bool(args.sup)))
        elif args.mode == "group_d":
            dur = args.sim_s or 1200.0
            t51.run_async_session(out_dir, "D1_ext_7_777_31415", ["alpha", "beta", "gamma"], {"alpha": 7, "beta": 777, "gamma": 31415}, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
            payload["sessions"].append(_enrich_session_t53(out_dir / "D1_ext_7_777_31415", supervisor_enabled=bool(args.sup)))
        elif args.mode == "group_u":
            dur = args.sim_s or 600.0
            for tag, seeds in [
                ("U1_hist_17_23_37", {"alpha": 17, "beta": 23, "gamma": 37}),
                ("U2_hist_53_89_149", {"alpha": 53, "beta": 89, "gamma": 149}),
            ]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t53(out_dir / tag, supervisor_enabled=bool(args.sup)))
        elif args.mode == "group_v":
            dur = args.sim_s or 600.0
            for tag, seeds in UNSEEN_V_SEEDS.items():
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur, curved_reverse=True, short_escape_arcs=False)
                payload["sessions"].append(_enrich_session_t53(out_dir / tag, supervisor_enabled=bool(args.sup)))
    finally:
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 53 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
