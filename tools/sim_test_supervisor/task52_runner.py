#!/usr/bin/env python3
"""Task 52 P5 + P9: Controlled Recovery Ablations, Wheel-Spin Stall Gate Validation
& Unseen-Seed Fleet Runner (always using GIL-free PoseSubprocProxy + Replay v11).

Reuses task51_fleet_runner primitives cleanly while writing under
`docs/validation/task52_navigation_reliability_and_mobility/runs/` and enriching
every completed session with Task 52 P1/P7 measurement outputs (`task52_summary.json`).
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

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "docs/validation/task52_navigation_reliability_and_mobility"
RUNS_DIR = OUT_ROOT / "runs"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task37_independent_raster import load_dem_bin  # noqa: E402
from task46_fleet_runner import _ensure_cyclone_cfg, _gz_pub_count, _start_clock_bridge  # noqa: E402
from task39_runner_utils import cleanup_owned_group  # noqa: E402
import task51_fleet_runner as t51  # noqa: E402
from task52_measurement import (  # noqa: E402
    compare_dual_lidar_projections,
    compute_fleet_patrol_availability,
    compute_operational_durations,
    evaluate_projected_lidar_and_revisits,
    physical_error_at_ns,
)
from task52_replay_verify import verify_async_sblp_fleet_v11  # noqa: E402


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


def _enrich_session_t52(sdir: Path) -> dict[str, Any]:
    """Compute strict Task 52 P1/P7 metrics + Replay v11 for a finished session."""
    summ = json.loads((sdir / "summary.json").read_text())
    bots = summ.get("expected_robots") or []
    regions = {b: [tuple(p) for p in summ["regions"][b]] for b in bots}
    timelines: dict[str, list[tuple[float, str]]] = {}
    scans_by_bot: dict[str, list[dict[str, Any]]] = {}
    dual_proj: dict[str, Any] = {}
    per_bot_t52: dict[str, Any] = {}
    ws_list, we_list = [], []

    for b in bots:
        tr = json.loads((sdir / f"{b}_trace.json").read_text())
        poses = [p for p in _load_jsonl(sdir / f"{b}_pose.jsonl") if p.get("stamp_ns") is not None]
        tl = [(float(t), str(s)) for t, s in (tr.get("state_timeline") or [])]
        timelines[b] = tl
        ws = float(tr.get("window_start_sim_s") or 0.0)
        we = float(tr.get("window_end_sim_s") or 0.0)
        ws_list.append(ws)
        we_list.append(we)
        # First watchdog trigger time if any
        wd_evs = tr.get("watchdog_ack_events") or []
        wd_t = next((float(e["sim_s"]) for e in wd_evs if e.get("state") == "WATCHDOG_TRIGGERED" and e.get("sim_s") is not None), None)
        od = compute_operational_durations(tl, ws, we, watchdog_stop_s=wd_t)

        # Write corrected patrol_duration_s into trace copy for Replay v11 verification
        tr["patrol_duration_s"] = od["patrol_duration_s"]
        tr["task52_operational_durations"] = od

        # Exact integer-ns endpoint checks for every action
        acts_v2 = []
        for a in tr.get("actions") or []:
            rs = a.get("result_sim_s")
            pe_rec = physical_error_at_ns(
                poses, int(round(float(rs) * 1e9)) if rs is not None else None,
                (float(a["goal_xy"][0]), float(a["goal_xy"][1])),
            ) if a.get("goal_xy") else {"valid": False, "reason": "missing_goal_xy", "err_m": None}
            acts_v2.append({**a, "t52_endpoint": pe_rec})
        tr["actions_t52_endpoint_valid"] = sum(1 for a in acts_v2 if a["t52_endpoint"]["valid"])
        (sdir / f"{b}_trace.json").write_text(json.dumps(tr) + "\n")

        # Localization RMSE + wheel-spin stall gate count from loc.log
        loc_log = (sdir / b / "loc.log").read_text(errors="replace") if (sdir / b / "loc.log").exists() else ""
        stall_triggers = loc_log.count("Wheel-vs-IMU yaw stall gate ACTIVE")
        est = tr.get("est_map_hist") or []
        rmse = None
        if poses and est:
            gt_t = np.array([float(p["src_sim_s"]) for p in poses])
            gt_x = np.array([float(p["x"]) for p in poses])
            gt_y = np.array([float(p["y"]) for p in poses])
            errs = [math.hypot(ex - float(np.interp(t, gt_t, gt_x)), ey - float(np.interp(t, gt_t, gt_y)))
                    for t, ex, ey in est if gt_t[0] <= t <= gt_t[-1]]
            if errs:
                rmse = round(float(np.sqrt(np.mean(np.square(errs)))), 4)

        # Dual projection comparison if LiDAR archive exists
        npzp = sdir / f"{b}_lidar_scans.npz"
        if npzp.exists() and poses:
            escans = _load_npz_scans(npzp)
            scans_by_bot[b] = escans
            gt_t = np.array([float(p["src_sim_s"]) for p in poses])
            gt_x = np.array([float(p["x"]) for p in poses])
            gt_y = np.array([float(p["y"]) for p in poses])
            gt_yaw = np.array([float(p.get("yaw", 0.0)) for p in poses])
            rscans = []
            for sc in escans:
                if not sc["valid"] or sc["sensor_xy_yaw"] is None:
                    rscans.append(sc)
                    continue
                ts = sc["src_sim_s"]
                if ts < gt_t[0] or ts > gt_t[-1]:
                    rscans.append({**sc, "valid": False, "tf_mode": "unavailable"})
                    continue
                ex, ey, eyaw = sc["sensor_xy_yaw"]
                rx = float(np.interp(ts, gt_t, gt_x))
                ry = float(np.interp(ts, gt_t, gt_y))
                ryaw = float(np.interp(ts, gt_t, gt_yaw))
                dy = ryaw - eyaw
                c, s = math.cos(dy), math.sin(dy)
                pts = sc["returns_world_xy"]
                if len(pts) > 0:
                    dx = pts[:, 0].astype(np.float64) - ex
                    d_y = pts[:, 1].astype(np.float64) - ey
                    rpts = np.column_stack([rx + c * dx - s * d_y, ry + s * dx + c * d_y]).astype(np.float32)
                else:
                    rpts = pts
                rscans.append({**sc, "sensor_xy_yaw": [rx, ry, ryaw], "returns_world_xy": rpts})
            dual_proj[b] = compare_dual_lidar_projections(escans, rscans, regions[b], resolution_m=1.0)

        # APF rejection diagnostic counts (Task 52 P6!)
        apfs = _load_jsonl(sdir / f"{b}_apf_diag.jsonl")
        apf_rej = sum(1 for d in apfs if d.get("rejected") is True)
        apf_gfb_frames = sum(1 for d in apfs if int(d.get("geofence_blocked_arcs", 0) or 0) > 0)
        apf_gfb_total = sum(int(d.get("geofence_blocked_arcs", 0) or 0) for d in apfs)
        apf_mins = [float(d["min_obs_dist_m"]) for d in apfs if d.get("min_obs_dist_m") is not None]
        per_bot_t52[b] = {
            "loc_rmse_m": rmse,
            "stall_gate_triggers": stall_triggers,
            "operational_durations": od,
            "action_counts": tr.get("action_counts"),
            "succeeded_le_2m": tr.get("succeeded_le_2m"),
            "recovery_summary": tr.get("recovery_summary"),
            "final_stop_verified": tr.get("final_stop_verified"),
            "crossings": tr.get("reported_crossings", 0),
            "apf_frames": len(apfs),
            "apf_rejected_frames": apf_rej,
            "apf_gf_blocked_frames": apf_gfb_frames,
            "apf_gf_blocked_total": apf_gfb_total,
            "apf_min_obs_m": round(min(apf_mins), 3) if apf_mins else None,
        }

    fa = compute_fleet_patrol_availability(timelines, min(ws_list) if ws_list else 0.0, max(we_list) if we_list else 0.0)
    proj_cov = evaluate_projected_lidar_and_revisits(scans_by_bot, regions, resolution_m=1.0, absence_interval_s=10.0) if scans_by_bot else {"available": False}
    rv11 = verify_async_sblp_fleet_v11(sdir, require_sensor_archive=bool(summ.get("runtime_params", {}).get("record_lidar")))
    out = {
        "session": sdir.name,
        "per_robot": per_bot_t52,
        "fleet_patrol_availability": fa,
        "projected_lidar_coverage": proj_cov,
        "dual_lidar_projection": dual_proj,
        "replay_v11": rv11,
    }
    (sdir / "task52_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    rmses = {b: per_bot_t52[b]["loc_rmse_m"] for b in bots}
    stalls = {b: per_bot_t52[b]["stall_gate_triggers"] for b in bots}
    print(f"  [T52 {sdir.name}] replay_v11={rv11['ok']} rmse={rmses} stall_trig={stalls} errs={rv11['errors'][:3]}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["p5_ablations", "repeat_rb_b", "repeat_c", "group_d", "group_u", "group_u2"], required=True)
    ap.add_argument("--sim-s", type=float, default=None)
    args = ap.parse_args()

    _ensure_cyclone_cfg()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"T52_{args.mode}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    dem = load_dem_bin(DEM_BIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

    rclpy.init()
    clk_proc = None
    payload: dict[str, Any] = {"mode": args.mode, "code_commit": commit, "run_id": out_dir.name, "sessions": []}
    try:
        clk_proc = _start_clock_bridge(out_dir)
        time.sleep(1.5)
        if args.mode == "p5_ablations":
            dur = args.sim_s or 120.0
            specs = [
                ("F1_beta_rec_off", ["beta"], {"beta": 777}, False, True, False, False, 0.6, {"beta": (109.5, -34.0, -2.5)}),
                ("F1_beta_short_esc", ["beta"], {"beta": 777}, True, True, True, True, 1.0, {"beta": (109.5, -34.0, -2.5)}),
                ("F2_beta_base_m06", ["beta"], {"beta": 2026}, False, True, False, False, 0.6, {"beta": (107.8, -35.0, -2.6)}),
                ("F2_beta_margin_m10", ["beta"], {"beta": 2026}, False, True, False, False, 1.0, {"beta": (107.8, -35.0, -2.6)}),
                ("F2_beta_full_cand", ["beta"], {"beta": 2026}, True, True, True, True, 1.0, {"beta": (107.8, -35.0, -2.6)}),
                ("F4_gamma_full_cand", ["gamma"], {"gamma": 42}, True, True, True, True, 1.0, {"gamma": (-2.5, 83.0, 2.8)}),
            ]
            for tag, bots, seeds, rec, gf, crev, sesc, marg, spov in specs:
                t51.run_async_session(
                    out_dir, tag, bots, seeds, dem, target_sim_s=dur,
                    enable_recovery=rec, geofence_prot=gf, curved_reverse=crev,
                    short_escape_arcs=sesc, geofence_margin_m=marg, spawn_overrides=spov,
                )
                payload["sessions"].append(_enrich_session_t52(out_dir / tag))
        elif args.mode == "repeat_rb_b":
            t51.run_async_session(out_dir, "RB_off_alpha_beta", ["alpha", "beta"], {"alpha": 42, "beta": 101}, dem, target_sim_s=90.0, record_lidar=False)
            payload["sessions"].append(_enrich_session_t52(out_dir / "RB_off_alpha_beta"))
            dur = args.sim_s or 240.0
            for tag, seeds in [("B1_ab_42_101", {"alpha": 42, "beta": 101}), ("B2_ab_2026_777", {"alpha": 2026, "beta": 777})]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta"], seeds, dem, target_sim_s=dur)
                payload["sessions"].append(_enrich_session_t52(out_dir / tag))
        elif args.mode == "repeat_c":
            dur = args.sim_s or 600.0
            for tag, seeds in [
                ("C1_42_101_2026", {"alpha": 42, "beta": 101, "gamma": 2026}),
                ("C2_101_2026_42", {"alpha": 101, "beta": 2026, "gamma": 42}),
                ("C3_2026_42_101", {"alpha": 2026, "beta": 42, "gamma": 101}),
            ]:
                t51.run_async_session(out_dir, tag, ["alpha", "beta", "gamma"], seeds, dem, target_sim_s=dur)
                payload["sessions"].append(_enrich_session_t52(out_dir / tag))
        elif args.mode == "group_d":
            dur = args.sim_s or 1200.0
            t51.run_async_session(out_dir, "D1_ext_7_777_31415", ["alpha", "beta", "gamma"], {"alpha": 7, "beta": 777, "gamma": 31415}, dem, target_sim_s=dur)
            payload["sessions"].append(_enrich_session_t52(out_dir / "D1_ext_7_777_31415"))
        elif args.mode == "group_u":
            dur = args.sim_s or 600.0
            t51.run_async_session(out_dir, "U1_hist_17_23_37", ["alpha", "beta", "gamma"], {"alpha": 17, "beta": 23, "gamma": 37}, dem, target_sim_s=dur)
            payload["sessions"].append(_enrich_session_t52(out_dir / "U1_hist_17_23_37"))
        elif args.mode == "group_u2":
            dur = args.sim_s or 600.0
            # Predeclared unseen three-robot seed triple never used in Tasks 49–51!
            t51.run_async_session(out_dir, "U2_unseen_53_89_149", ["alpha", "beta", "gamma"], {"alpha": 53, "beta": 89, "gamma": 149}, dem, target_sim_s=dur)
            payload["sessions"].append(_enrich_session_t52(out_dir / "U2_unseen_53_89_149"))
    finally:
        if clk_proc is not None:
            cleanup_owned_group(clk_proc.pid, clk_proc)
        rclpy.shutdown()

    payload["post_gz_pubs"] = {f"{b}_{s}": _gz_pub_count(f"/{b}/{s}", t) for b in ("alpha", "beta", "gamma") for s, t in (("imu", "gz.msgs.IMU"), ("navsat", "gz.msgs.NavSat"))}
    (out_dir / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== TASK 52 [{args.mode}] DONE: {out_dir.name} gz={payload['post_gz_pubs']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
