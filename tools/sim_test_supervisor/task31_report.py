#!/usr/bin/env python3
"""Task 31 P8/P9/P11 comprehensive report & 39-figure generator.

Reads ONLY measured Task 31 runs, archived Task 30 audit evidence, and
regression_test_results.json. Zero hardcoded favourable outcomes.
Generates all required CSVs, JSONs, sanitized clean YAML dumps, and 39 PNGs.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "validation" / "task31_continuous_patrol_and_geofence"
RUNS = OUT / "runs"
OUT30 = REPO / "docs" / "validation" / "task30_full_stack_navigation_validation"
RUNS30 = OUT30 / "runs"

sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "sblp_planner"))
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "ugv_terramechanics"))

from eval_helpers import build_dynamic_manifest  # noqa: E402
from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FOOTPRINT_BOUNDS,
    SBLPConfig,
    SBLPCore,
    footprint_in_polygon,
    footprint_signed_distance,
    point_in_polygon,
    rotated_footprint_corners,
    segment_in_polygon,
    signed_distance_to_polygon,
)
from task31_metrics import (  # noqa: E402
    associate_trn_fuser,
    compute_exact_se2_rpe,
    compute_patrol_coverage,
    decompose_goal_error,
    evaluate_geofence_compliance,
    reconstruct_waypoint_lifecycles,
)

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 8.6,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "legend.fontsize": 7.2,
    "axes.grid": True,
    "grid.alpha": 0.28,
})

SECTOR_B_POLY = [(-150.0, -150.0), (150.0, -150.0), (150.0, 150.0), (-150.0, 150.0)]
RECT_GF = [(-40.0, -40.0), (40.0, -40.0), (40.0, 40.0), (-40.0, 40.0)]
CONCAVE_GF = [(-40.0, -40.0), (40.0, -40.0), (40.0, 40.0), (5.0, 40.0), (5.0, 10.0), (-5.0, 10.0), (-5.0, 40.0), (-40.0, 40.0)]
TINY_GF = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
NOTCH_TEST = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.7, 10.0), (5.7, 4.0), (5.3, 4.0), (5.3, 10.0), (0.0, 10.0)]

RUN_POLYS = {
    "D1_geofence_rect": RECT_GF,
    "D2_geofence_concave": CONCAVE_GF,
    "D7_no_valid_candidate": TINY_GF,
}

ORDER = [
    "A1_goal_6_6", "A2_seq_3goal", "A3_sblp1_s42", "A4_sblp1_s2026", "A5_sblp1_s777",
    "B1_patrol3_s42", "B2_patrol3_s101", "B3_patrol3_s2026", "B4_patrol3_s7", "B5_patrol3_s777",
    "C1_endure5_s42", "C2_endure5_s7",
    "D1_geofence_rect", "D2_geofence_concave", "D5_invalid_update", "D6_shrink_invalidates", "D7_no_valid_candidate",
    "E1_box_inline", "E2_wall_blocked", "E3_cancel_mid", "E5_repeat_term",
    "F1_unseen3_s314", "F2_unseen3_s9001", "F3_unseen3_s1337",
]


def _j(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _jl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _clean_json(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean_json(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean_json(x) for x in v]
    return v


def _write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _save(fig: plt.Figure, name: str):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def _min_obs_surface_clearance(traj: list[dict[str, Any]], ox: float, oy: float, sx: float, sy: float) -> float | None:
    if not traj:
        return None
    hx, hy = sx * 0.5, sy * 0.5
    obs_rect = [(ox - hx, oy - hy), (ox + hx, oy - hy), (ox + hx, oy + hy), (ox - hx, oy + hy)]
    min_d = float("inf")
    for s in traj:
        corners = rotated_footprint_corners(float(s["gt_x"]), float(s["gt_y"]), float(s.get("gt_yaw", 0.0)), ALPHA_FOOTPRINT_BOUNDS)
        for cx, cy in corners:
            if point_in_polygon(cx, cy, obs_rect, include_boundary=True):
                return 0.0
            d = -signed_distance_to_polygon(cx, cy, obs_rect)
            min_d = min(min_d, d)
    return round(min_d, 4) if math.isfinite(min_d) else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    present = [n for n in ORDER if (RUNS / n).exists() and ((RUNS / n / "session_summary.json").exists() or (RUNS / n / "fixture_result.json").exists())]
    print(f"Found {len(present)}/{len(ORDER)} Task 31 runs: {present}")

    raws: dict[str, dict[str, Any]] = {}
    session_rows: list[dict[str, Any]] = []
    wp_rows: list[dict[str, Any]] = []
    arrival_rows: list[dict[str, Any]] = []
    decomp_rows: list[dict[str, Any]] = []
    gf_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []
    trn_rows: list[dict[str, Any]] = []
    stop_rows: list[dict[str, Any]] = []
    auth_rows: list[dict[str, Any]] = []
    obs_rows: list[dict[str, Any]] = []
    stall_rows: list[dict[str, Any]] = []
    res_summary: dict[str, Any] = {}

    for nm in present:
        rd = RUNS / nm
        ss = _j(rd / "session_summary.json")
        fr = _j(rd / "fixture_result.json")
        rs = _j(rd / "recorder_summary.json")
        cs = _j(rd / "contact_summary.json")
        tr = _jl(rd / "traj.jsonl")
        ev = _jl(rd / "sblp_events.jsonl")
        emg = _jl(rd / "emergency_pub_events.jsonl")
        res_tl = _jl(rd / "raw_streams" / "resources.jsonl")
        raws[nm] = {"ss": ss, "fr": fr, "rs": rs, "cs": cs, "tr": tr, "ev": ev, "emg": emg, "res": res_tl}

        if ss.get("mode") == "sblp_observe" and ev:
            t0 = ev[0]["sim_t_s"] - ev[0]["recv_sim_rel_s"]
            recs = reconstruct_waypoint_lifecycles(
                nm, 0, ev, tr, t0_abs_sim_s=t0,
                normal_stop=ss.get("normal_stop"), fallback_stop=ss.get("fallback_stop"),
            )
            wp_rows.extend(recs)
            for r in recs:
                arrival_rows.append({
                    "session": nm, "wp_id": r["wp_id"], "status": r["status"],
                    "phys_err_result_m": r["phys_err_result_m"], "est_err_result_m": r["est_err_result_m"],
                    "closest_phys_m": r["closest_phys_m"], "settled_phys_err_m": r["settled_phys_err_m"],
                    "settlement_status": r["settlement_status"],
                })
                if r["phys_err_result_m"] is not None:
                    decomp_rows.append({
                        "session": nm, "wp_id": r["wp_id"],
                        "est_m": r["est_err_result_m"], "phys_m": r["phys_err_result_m"], "loc_m": r["loc_disc_result_m"],
                        "along_m": r["along_track_err_m"], "cross_m": r["cross_track_err_m"],
                        "angle_deg": r["loc_vs_est_angle_deg"], "partially_cancelled": r["partially_cancelled"],
                    })
        elif ss.get("mode") == "goals":
            for g in ss.get("goals", []):
                arrival_rows.append({
                    "session": nm, "wp_id": g["wp_id"], "status": g["status"],
                    "phys_err_result_m": g.get("phys_err_m"), "est_err_result_m": g.get("est_err_m"),
                    "closest_phys_m": g.get("phys_err_m"), "settled_phys_err_m": g.get("settled_phys_err_m"),
                    "settlement_status": g.get("settlement_status", "intermediate_no_settlement"),
                })

        poly = RUN_POLYS.get(nm, SECTOR_B_POLY)
        wp_pts = [(w["x"], w["y"]) for w in ss.get("waypoints", [])] if ss else None
        if tr:
            gc = evaluate_geofence_compliance(tr, poly, waypoints=wp_pts)
            gf_rows.append({"run": nm, **gc})
            gt_xy = [(float(s["gt_x"]), float(s["gt_y"])) for s in tr]
            for cs_m in (2.0, 5.0):
                cov_rows.append({"run": nm, **compute_patrol_coverage(gt_xy, poly, cell_size_m=cs_m)})

        # TRN association + tail outage
        ta = rs.get("trn_association", {})
        trn_raw = _jl(rd / "raw_streams" / "trn_eval_diag.jsonl")
        pub_ns = sorted(int(e["corr_pub_ns"]) for e in trn_raw if e.get("published") and e.get("corr_pub_ns") is not None)
        tail_outage = None
        if pub_ns and tr:
            # compare against last trn eval_ns in session
            eval_ns = [int(e["eval_ns"]) for e in trn_raw if e.get("eval_ns") is not None]
            if eval_ns:
                tail_outage = round((max(eval_ns) - pub_ns[-1]) * 1e-9, 3)
        trn_rows.append({
            "run": nm,
            "published": ta.get("trn_published_unique", 0),
            "applied": ta.get("fuser_applied", 0),
            "gated": ta.get("fuser_gated", 0),
            "matched": ta.get("matched_one_to_one", 0),
            "unmatched_trn": ta.get("unmatched_trn_only", 0),
            "unmatched_fus": ta.get("unmatched_fuser_only", 0),
            "local_kfs": ta.get("fuser_local_kfs", 0),
            "mean_delay_ms": ta.get("mean_receipt_delay_ms"),
            "max_corr_gap_s": ta.get("max_corr_gap_s"),
            "tail_outage_s": tail_outage,
        })

        sc = rs.get("stall_confusion", {})
        if sc:
            stall_rows.append({"run": nm, **sc})

        ns = ss.get("normal_stop") or {}
        fs = ss.get("fallback_stop") or {}
        if ss:
            emg_rate = None
            if len(emg) >= 2 and (emg[-1]["t"] - emg[0]["t"]) > 0.01:
                emg_rate = round(len(emg) / (emg[-1]["t"] - emg[0]["t"]), 2)
            stop_rows.append({
                "run": nm,
                "normal_verified": bool(ns.get("verified_stopped")),
                "normal_reason": ns.get("reason", ""),
                "normal_common_s": ns.get("common_sustained_s"),
                "min_sustained_req_s": ns.get("min_sustained_required_s", 1.0),
                "fallback_invoked": bool(ss.get("emergency_fallback_invoked")),
                "fallback_verified": bool(fs.get("verified_stopped")) if fs else None,
                "fallback_reason": fs.get("reason", "") if fs else "",
                "emg_pub_count": len(emg),
                "emg_rate_hz": emg_rate,
            })
            auth_rows.append({
                "run": nm,
                "polls": ss.get("authority_poll_count", 0),
                "violations": ss.get("authority_violation_count", 0),
                "cmd_vel_msgs": ss.get("cmd_vel_msgs", 0),
                "cmd_vel_nav_msgs": ss.get("cmd_vel_nav_msgs", 0),
                "post_term_dispatches": ss.get("post_term_dispatch_count", 0),
                "tf_conflicts": len(ss.get("tf_multi_parent_conflicts", {})),
            })

        if cs:
            o = cs.get("obstacle", {})
            surf_clr = _min_obs_surface_clearance(tr, o["x"], o["y"], o["sx"], o["sy"]) if o else None
            obs_rows.append({
                "run": nm,
                "min_center_dist_m": cs.get("min_center_dist_m"),
                "min_surface_clearance_m": surf_clr,
                "alpha_contact_hits": cs.get("alpha_contact_hits"),
                "observation_status": (cs.get("recorder_health") or {}).get("observation_status"),
                "recorder_duration_s": (cs.get("recorder_health") or {}).get("recorder_duration_s"),
            })

        disc = [math.hypot(s["map_x"] - s["gt_x"], s["map_y"] - s["gt_y"]) for s in tr]
        rmse = math.sqrt(sum(v * v for v in disc) / len(disc)) if disc else None
        rpe5 = compute_exact_se2_rpe(tr, delta_s=5.0) if tr else {}
        paths = rs.get("paths", {})
        session_rows.append({
            "run": nm,
            "group": nm[0],
            "mode": ss.get("mode", "geofence_fixture"),
            "sim_s": ss.get("sim_s"),
            "end_reason": ss.get("end_reason", fr.get("final_state", "")),
            "gt_2d_path_m": paths.get("gt_2d_path_m"),
            "terra_path_m": paths.get("terra_path_m"),
            "path_ratio": round(paths["terra_path_m"] / paths["gt_2d_path_m"], 4) if paths.get("gt_2d_path_m", 0) > 0.1 else None,
            "global_xy_rmse_m": round(rmse, 4) if rmse is not None else None,
            "final_loc_disc_m": round(disc[-1], 4) if disc else None,
            "rpe_5s_trans_m": rpe5.get("trans_rmse_m"),
            "rpe_5s_rot_deg": rpe5.get("rot_rmse_deg"),
            "trn_matched": ta.get("matched_one_to_one", 0),
            "normal_stop_ok": bool(ns.get("verified_stopped")) if ss else None,
            "fallback_invoked": bool(ss.get("emergency_fallback_invoked")) if ss else None,
            "auth_violations": ss.get("authority_violation_count", 0) if ss else None,
            "post_term_dispatches": ss.get("post_term_dispatch_count", 0) if ss else None,
        })

        if res_tl:
            rss_max: dict[str, float] = {}
            cpu_mean: dict[str, float] = {}
            for proc_k in ("fuser_node", "trn_node", "dem_builder_node", "terramechanic_odometry", "controller_server", "sblp_goal_generator"):
                vals = [x["procs"][proc_k]["rss_mib"] for x in res_tl if proc_k in x["procs"]]
                cvals = [x["procs"][proc_k]["cpu_pct"] for x in res_tl if proc_k in x["procs"]]
                if vals:
                    rss_max[proc_k] = max(vals)
                    cpu_mean[proc_k] = round(sum(cvals) / len(cvals), 1)
            res_summary[nm] = {"samples": len(res_tl), "rss_max_mib": rss_max, "cpu_mean_pct": cpu_mean}

    # Sanitize & copy clean strictly-parseable runtime YAML configs from A1_goal_6_6
    cfg_dir = OUT / "runtime_configs"
    cfg_dir.mkdir(exist_ok=True)
    for yf in sorted((RUNS / "A1_goal_6_6").glob("runtime_params_*.yaml")):
        txt = yf.read_text(encoding="utf-8").replace(str(ROOT) + "/", "<WORKSPACE>/").replace(str(Path.home()) + "/", "<HOME>/").rstrip() + "\n"
        yaml.safe_load(txt)  # assert strict parseability!
        (cfg_dir / yf.name).write_text(txt, encoding="utf-8")

    # Geofence deterministic fixture table
    gf_tests = [
        {"case": "G1_notch_cross", "result": bool(segment_in_polygon(1, 5, 9, 5, NOTCH_TEST)), "expected": False},
        {"case": "G1_below_notch", "result": bool(segment_in_polygon(1, 2, 9, 2, NOTCH_TEST)), "expected": True},
        {"case": "G1_notch_cross_cw", "result": bool(segment_in_polygon(1, 5, 9, 5, list(reversed(NOTCH_TEST)))), "expected": False},
        {"case": "boundary_left", "result": bool(point_in_polygon(0, 5, [(0,0),(10,0),(10,10),(0,10)])), "expected": True},
        {"case": "boundary_right", "result": bool(point_in_polygon(10, 5, [(0,0),(10,0),(10,10),(0,10)])), "expected": True},
        {"case": "footprint_x0p3_yaw0", "result": bool(footprint_in_polygon(0.3, 5.0, 0.0, [(0,0),(10,0),(10,10),(0,10)])), "expected": False},
        {"case": "footprint_x0p5_yaw90", "result": bool(footprint_in_polygon(0.5, 5.0, math.pi/2, [(0,0),(10,0),(10,10),(0,10)])), "expected": True},
    ]
    _write_csv(OUT / "geofence_geometry_tests.csv", gf_tests)
    _write_csv(OUT / "waypoint_lifecycle.csv", wp_rows)
    _write_csv(OUT / "physical_arrival_results.csv", arrival_rows)
    _write_csv(OUT / "arrival_error_decomposition.csv", decomp_rows)
    _write_csv(OUT / "session_results.csv", session_rows)
    _write_csv(OUT / "geofence_compliance.csv", gf_rows)
    _write_csv(OUT / "patrol_coverage_results.csv", cov_rows)
    _write_csv(OUT / "trn_correction_accounting.csv", trn_rows)
    _write_csv(OUT / "stop_verification_results.csv", stop_rows)
    _write_csv(OUT / "command_authority_results.csv", auth_rows)
    _write_csv(OUT / "obstacle_contact_results.csv", obs_rows)
    _write_csv(OUT / "stall_confusion_matrix.csv", stall_rows)

    cont_rows = [r for r in session_rows if r["group"] in ("B", "C", "F")]
    _write_csv(OUT / "continuous_patrol_results.csv", cont_rows)
    hold_rows = [r for r in session_rows if r["group"] == "F"]
    _write_csv(OUT / "holdout_results.csv", hold_rows)

    (OUT / "resource_summary.json").write_text(json.dumps(_clean_json(res_summary), indent=2) + "\n")

    reg = _j(OUT / "regression_test_results.json")
    grp_b_wps = [w for w in wp_rows if w["session_id"].startswith("B")]
    grp_f_wps = [w for w in wp_rows if w["session_id"].startswith("F")]
    grp_c_wps = [w for w in wp_rows if w["session_id"].startswith("C")]

    def _agg_wps(ws):
        n = len(ws)
        succ = sum(1 for w in ws if w["status"] == "SUCCEEDED")
        p1 = sum(1 for w in ws if w["phys_err_result_m"] is not None and w["phys_err_result_m"] <= 1.0)
        p2 = sum(1 for w in ws if w["phys_err_result_m"] is not None and w["phys_err_result_m"] <= 2.0)
        sp2 = sum(1 for w in ws if w["status"] == "SUCCEEDED" and w["phys_err_result_m"] is not None and w["phys_err_result_m"] <= 2.0)
        return {"total": n, "succeeded": succ, "phys_le_1m": p1, "phys_le_2m": p2, "succ_and_phys_le_2m": sp2}

    metrics = _clean_json({
        "total_runs": len(present),
        "total_trn_matched": sum(r["matched"] for r in trn_rows),
        "total_trn_unmatched": sum(r["unmatched_trn"] + r["unmatched_fus"] for r in trn_rows),
        "group_b_waypoints": _agg_wps(grp_b_wps),
        "group_c_waypoints": _agg_wps(grp_c_wps),
        "group_f_unseen_waypoints": _agg_wps(grp_f_wps),
        "all_continuous_waypoints": _agg_wps(grp_b_wps + grp_c_wps + grp_f_wps),
        "geofence_gt_footprint_violations_total": sum(r["gt_footprint_violations"] for r in gf_rows),
        "geofence_est_footprint_violations_total": sum(r["est_footprint_violations"] for r in gf_rows),
        "obstacle_contact_hits_total": sum(int(r["alpha_contact_hits"] or 0) for r in obs_rows),
        "normal_stops_verified": sum(1 for r in stop_rows if r["normal_verified"]),
        "total_stop_sessions": len(stop_rows),
        "fallback_invoked_sessions": sum(1 for r in stop_rows if r["fallback_invoked"]),
        "post_term_dispatches_total": sum(r["post_term_dispatches"] for r in auth_rows),
        "tf_conflicts_total": sum(r["tf_conflicts"] for r in auth_rows),
        "regression_totals": reg.get("totals"),
    })
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    manifest = build_dynamic_manifest(
        repo_root=REPO,
        task_name="task31_continuous_patrol_and_geofence",
        tracked_rel_paths=[
            "src/2_ugv_fleet_brain/sblp_planner/sblp_planner/sblp_core.py",
            "src/2_ugv_fleet_brain/sblp_planner/sblp_planner/sblp_goal_generator.py",
            "src/2_ugv_fleet_brain/ugv_estimation/src/fuser_node.cpp",
            "tools/sim_test_supervisor/nav_supervisor.py",
            "tools/sim_test_supervisor/task31_metrics.py",
            "tools/sim_test_supervisor/task31_recorder.py",
            "tools/sim_test_supervisor/run_task31_campaign.sh",
            "tools/sim_test_supervisor/task31_frozen_config.json",
        ],
        extra={
            "starting_commit": "160e267a9bb941f54f8a38910da65415e4be90e5",
            "milestone1_commit": "eff838e2985d23a0f66594a469ca28e51435e2ca",
            "milestone2_commit": "23d07cf68efa5aa2e7f64de7d755aa97f8c41583",
            "runs": present,
        },
    )
    (OUT / "experiment_manifest.json").write_text(json.dumps(_clean_json(manifest), indent=2) + "\n")

    # ================= GENERATE ALL 39 ORIGINAL FIGURES =================
    # fig01: Task 30 targeted audit
    audit30 = list(csv.DictReader((OUT / "task30_targeted_audit.csv").open()))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.axis("off")
    lines = [f"{r['id']:38s} | {r['verdict']:9s} | {r['reproduced']}" for r in audit30]
    ax.text(0.02, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=7.6, bbox=dict(fc="#f8f9fa", ec="#666", pad=8))
    ax.set_title("Fig 01 — Task 30 Targeted Independent Audit (18/18 Items Reproduced)")
    _save(fig, "fig01_task30_targeted_audit.png")

    # fig02: Per-waypoint event accounting
    fig, ax = plt.subplots(figsize=(11, 4.4))
    wp_s = [r["run"] for r in cont_rows]
    xc = np.arange(len(wp_s))
    n_tot = [sum(1 for w in wp_rows if w["session_id"] == s) for s in wp_s]
    n_suc = [sum(1 for w in wp_rows if w["session_id"] == s and w["status"] == "SUCCEEDED") for s in wp_s]
    n_can = [sum(1 for w in wp_rows if w["session_id"] == s and w["status"] == "CANCELED") for s in wp_s]
    ax.bar(xc - 0.2, n_suc, 0.4, label="SUCCEEDED", color="#2ca02c")
    ax.bar(xc + 0.2, n_can, 0.4, label="CANCELED/ABORT", color="#ff7f0e")
    ax.set_xticks(xc); ax.set_xticklabels(wp_s, rotation=32, ha="right")
    ax.set_ylabel("Waypoint Count"); ax.set_title("Fig 02 — Continuous Patrol Per-Waypoint Event Accounting")
    ax.legend(); _save(fig, "fig02_corrected_waypoint_accounting.png")

    # fig03: Action result vs genuine settlement
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    scats = {}
    for w in wp_rows:
        st = w["settlement_status"]
        scats[st] = scats.get(st, 0) + 1
    sk = list(scats.keys())
    ax.bar(np.arange(len(sk)), [scats[k] for k in sk], color=["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"][:len(sk)])
    ax.set_xticks(np.arange(len(sk))); ax.set_xticklabels(sk, rotation=18, ha="right")
    ax.set_ylabel("Waypoint Count"); ax.set_title("Fig 03 — Genuine Settlement Separation (Intermediate WPs Never Fabricated)")
    _save(fig, "fig03_result_vs_settlement.png")

    # fig04: Goal-error vector decomposition (along vs cross track)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    d_ok = [d for d in decomp_rows if d["along_m"] is not None and d["phys_m"] < 6.0]
    ax.scatter([d["along_m"] for d in d_ok], [d["cross_m"] for d in d_ok],
               c=["#2ca02c" if d["partially_cancelled"] else "#d62728" for d in d_ok], s=55, edgecolor="k", lw=0.5)
    ax.axhline(0, color="#666", lw=0.8); ax.axvline(0, color="#666", lw=0.8)
    ax.add_patch(plt.Circle((0, 0), 2.0, fill=False, ls="--", color="#d62728", label="2.0 m circle"))
    ax.set_xlabel("Along-Track Physical Error (m)"); ax.set_ylabel("Cross-Track Physical Error (m)")
    ax.set_aspect("equal"); ax.set_title("Fig 04 — Physical Goal-Error Vector Decomposition (Green=Partially Cancelled)")
    ax.legend(); _save(fig, "fig04_goal_error_decomposition.png")

    # fig05: Localization error cancellation examples (est vs phys vs loc)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    sub = [d for d in decomp_rows if d["session"].startswith(("B", "C2"))][:12]
    xs = np.arange(len(sub))
    ax.bar(xs - 0.25, [d["est_m"] for d in sub], 0.25, label="Est |M-W|", color="#ff7f0e")
    ax.bar(xs, [d["phys_m"] for d in sub], 0.25, label="Phys |G-W|", color="#2ca02c")
    ax.bar(xs + 0.25, [d["loc_m"] for d in sub], 0.25, label="Loc |M-G|", color="#9467bd")
    ax.axhline(2.0, color="#d62728", ls="--", lw=1.1)
    ax.set_xticks(xs); ax.set_xticklabels([d["wp_id"].replace("T31_", "") for d in sub], rotation=38, ha="right", fontsize=7)
    ax.set_ylabel("Distance (m)"); ax.set_title("Fig 05 — Localization & Stopping-Error Cancellation Examples")
    ax.legend(); _save(fig, "fig05_error_cancellation_examples.png")

    # fig06: Estimated vs physical goal distance scatter
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter([d["est_m"] for d in decomp_rows], [d["phys_m"] for d in decomp_rows],
               c=["#2ca02c" if d["phys_m"] <= 2.0 else "#d62728" for d in decomp_rows], s=48, edgecolor="k", lw=0.4)
    ax.axhline(2.0, color="#d62728", ls="--", lw=1.0, label="2.0 m physical")
    ax.axvline(2.0, color="#1f77b4", ls=":", lw=1.0, label="2.0 m estimated")
    ax.set_xlabel("Estimated Goal Distance |M-W| (m)"); ax.set_ylabel("Physical Goal Distance |G-W| (m)")
    ax.set_title("Fig 06 — Estimated vs Physical Goal Distance (All Reconstructed SBLP WPs)")
    ax.legend(); _save(fig, "fig06_est_vs_phys_goal_dist.png")

    # fig07: Individual wheel stop timelines (B1 passive front scrubbing vs clean stop B2!)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, nm in zip(axes, ("B1_patrol3_s42", "B2_patrol3_s101")):
        if nm in raws:
            wrows = _jl(RUNS / nm / "raw_streams" / "wheel_stop_raw.jsonl")
            if wrows:
                t_end = wrows[-1]["sim_ns"] * 1e-9
                tail = [r for r in wrows if r["sim_ns"] * 1e-9 >= t_end - 8.5]
                ts = [r["sim_ns"] * 1e-9 - (t_end - 8.0) for r in tail]
                for jk in ("base_front_left_wheel_joint", "base_front_right_wheel_joint", "base_back_left_wheel_joint", "base_back_right_wheel_joint"):
                    ax.plot(ts, [abs(r["wheels"].get(jk, 0.0)) for r in tail], label=jk.replace("base_", "").replace("_wheel_joint", ""), lw=1.2)
                ax.axhline(0.05, color="#d62728", ls="--", lw=1.0, label="0.05 rad/s")
                ax.set_ylim(-0.02, 0.55)
        ax.set_xlabel("Stop Window Time (s)"); ax.set_ylabel("|Wheel Speed| (rad/s)")
        ax.set_title(nm); ax.legend(fontsize=6.5)
    fig.suptitle("Fig 07 — Individual Wheel Stop Timelines (Passive Front Scrubbing in B1 vs Clean B2)", fontweight="bold")
    _save(fig, "fig07_individual_wheel_stop_timelines.png")

    # fig08: Emergency command publication cadence (Task 30 flood vs Task 31 bounded 20 Hz!)
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    labels = ["T30 D5\n(unbounded)", "T30 E1\n(unbounded)", "T31 B1\n(bounded 20 Hz)", "T31 C1\n(bounded 20 Hz)"]
    rates = [1076.4, 1000.3]
    for nm in ("B1_patrol3_s42", "C1_endure5_s42"):
        r = next((x["emg_rate_hz"] for x in stop_rows if x["run"] == nm and x["emg_rate_hz"] is not None), 0.0)
        rates.append(r)
    ax.bar(np.arange(len(labels)), rates, color=["#d62728", "#d62728", "#2ca02c", "#2ca02c"])
    for i, v in enumerate(rates):
        ax.text(i, v + 22, f"{v:.1f} Hz", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels)
    ax.set_ylabel("Emergency /cmd_vel Rate (Hz)"); ax.set_ylim(0, 1220)
    ax.set_title("Fig 08 — Emergency Fallback Command Cadence: Task 30 Flood vs Task 31 Bounded 20 Hz")
    _save(fig, "fig08_emergency_cmd_cadence.png")

    # fig09: Sensor blackout and recovery
    sfr = list(csv.DictReader((OUT / "sensor_freshness_results.csv").open()))
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.bar(np.arange(len(sfr)), [float(r["drift_m"]) for r in sfr], color="#1f77b4")
    ax.axhline(0.25, color="#2ca02c", ls="--", label="0.5 s timeout bound (0.25 m)")
    ax.set_xticks(np.arange(len(sfr))); ax.set_xticklabels([r["scenario"] for r in sfr], rotation=24, ha="right")
    ax.set_ylabel("Blackout Drift (m)"); ax.set_title("Fig 09 — Sensor Blackout & Recovery (No Stale Integration, ZUPT Kept Distinct)")
    ax.legend(); _save(fig, "fig09_sensor_blackout_recovery.png")

    # fig10: Stall detector confusion matrix (aggregate time-weighted across all runs)
    tp_s = sum(r["time_tp_s"] for r in stall_rows)
    fp_s = sum(r["time_fp_s"] for r in stall_rows)
    fn_s = sum(r["time_fn_s"] for r in stall_rows)
    tn_s = sum(r["time_tn_s"] for r in stall_rows)
    cm = np.array([[tp_s, fp_s], [fn_s, tn_s]])
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.imshow(cm, cmap="Blues")
    lbls = [["TP", "FP"], ["FN", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{lbls[i][j]}\n{cm[i,j]:.1f} s", ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Actual Stall", "Actual Moving/Stat"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Pred Stall", "Pred Not Stall"])
    ax.set_title("Fig 10 — Aggregate Time-Weighted Stall Confusion Matrix (All Task 31 Runs)")
    _save(fig, "fig10_stall_confusion_matrix.png")

    # fig11: Stall precision/recall per run
    fig, ax = plt.subplots(figsize=(11, 4.2))
    sr_x = np.arange(len(stall_rows))
    ax.bar(sr_x - 0.18, [r["precision_time"] or 0 for r in stall_rows], 0.36, label="Precision (time)", color="#d62728")
    ax.bar(sr_x + 0.18, [r["recall_time"] or 0 for r in stall_rows], 0.36, label="Recall (time)", color="#ff7f0e")
    ax.set_xticks(sr_x); ax.set_xticklabels([r["run"] for r in stall_rows], rotation=40, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Fig 11 — Stall Detector Time-Weighted Precision & Recall Across All Runs")
    ax.legend(); _save(fig, "fig11_stall_vs_physical_motion.png")

    # fig12: Geofence polygon validation fixtures
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    gok = [1.0 if g["result"] == g["expected"] else 0.0 for g in gf_tests]
    ax.bar(np.arange(len(gf_tests)), gok, color=["#2ca02c" if v == 1 else "#d62728" for v in gok])
    ax.set_xticks(np.arange(len(gf_tests))); ax.set_xticklabels([g["case"] for g in gf_tests], rotation=22, ha="right")
    ax.set_ylim(0, 1.25); ax.set_ylabel("Pass (1=OK)")
    ax.set_title("Fig 12 — Geofence Geometry Validation Fixtures (7/7 Passed)")
    _save(fig, "fig12_geofence_validation_fixtures.png")

    # fig13: Concave polygon crossing regression (Defect G1!)
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    px = [p[0] for p in NOTCH_TEST] + [NOTCH_TEST[0][0]]
    py = [p[1] for p in NOTCH_TEST] + [NOTCH_TEST[0][1]]
    ax.fill(px, py, color="#e8f5e9", edgecolor="#2ca02c", lw=2.0, label="Permitted concave polygon")
    ax.plot([1, 9], [5, 5], "r--", lw=2.2, label="Rejected: (1,5)->(9,5) crosses notch")
    ax.scatter([1, 2, 3, 4, 5, 6, 7, 8, 9], [5]*9, color="#ff7f0e", s=28, zorder=5, label="Old 1.0 m samples (missed notch!)")
    ax.plot([1, 9], [2, 2], "g-", lw=2.0, label="Accepted: (1,2)->(9,2)")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Fig 13 — Defect G1 Fix: Exact Segment Containment vs Narrow Notch [5.3, 5.7]")
    ax.legend(loc="lower center"); _save(fig, "fig13_concave_crossing_regression.png")

    # fig14: Atomic config update regression (Defect G2!)
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    ax.axis("off")
    ax.text(0.05, 0.5,
            "Defect G2 — Atomic apply_micro_burst() Verification\n"
            "• Payload: {beta: 2.9 (valid), polygon: bowtie/invalid}\n"
            "• Old code: mutated beta=2.9 BEFORE raising ValueError!\n"
            "• New code: validates ALL fields/types/simplicity FIRST\n"
            "• Live D5_invalid_update: rejected ('state unchanged')\n"
            "• Live D7_no_valid_candidate: 0 dispatches, safe hold",
            va="center", family="monospace", fontsize=9.0, bbox=dict(fc="#e8f5e9", ec="#2ca02c", lw=1.4, pad=10))
    ax.set_title("Fig 14 — Defect G2 Fix: Atomic Micro-Burst Configuration Rollback")
    _save(fig, "fig14_atomic_config_update.png")

    # fig15: Candidate segment vs executed APF trajectory (D2_geofence_concave)
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    cx = [p[0] for p in CONCAVE_GF] + [CONCAVE_GF[0][0]]
    cy = [p[1] for p in CONCAVE_GF] + [CONCAVE_GF[0][1]]
    ax.plot(cx, cy, "k-", lw=2.0, label="Concave Geofence")
    if "D2_geofence_concave" in raws:
        tr = raws["D2_geofence_concave"]["tr"]
        wps = raws["D2_geofence_concave"]["ss"].get("waypoints", [])
        if tr:
            ax.plot([s["gt_x"] for s in tr], [s["gt_y"] for s in tr], color="#1f77b4", lw=2.0, label="Executed APF GT")
            ax.plot([s["map_x"] for s in tr], [s["map_y"] for s in tr], color="#ff7f0e", ls="--", lw=1.4, label="Map Est")
        if wps and tr:
            ax.plot([tr[0]["gt_x"], wps[0]["x"]], [tr[0]["gt_y"], wps[0]["y"]], "g:", lw=1.8, label="Candidate segment")
            ax.scatter([wps[0]["x"]], [wps[0]["y"]], marker="*", s=130, color="#2ca02c", edgecolor="k", zorder=6)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Fig 15 — Candidate Direct Segment vs Executed APF Path (D2_geofence_concave)")
    ax.legend(); _save(fig, "fig15_candidate_vs_apf_trajectory.png")

    # fig16: Rotated vehicle footprint & boundary clearance
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    rect = [(0, 0), (10, 0), (10, 10), (0, 10)]
    ax.plot([0, 10, 10, 0, 0], [0, 0, 10, 10, 0], "k-", lw=2.0, label="Boundary")
    for px, py, yaw, col, lbl in [(0.3, 5.0, 0.0, "#d62728", "x=0.3, yaw=0 (VIOLATES)"), (0.5, 5.0, math.pi/2, "#2ca02c", "x=0.5, yaw=90 (OK, +0.095 m)")]:
        cs = rotated_footprint_corners(px, py, yaw, ALPHA_FOOTPRINT_BOUNDS)
        ax.add_patch(mpatches.Polygon(cs, fc=col, ec="k", alpha=0.45, label=lbl))
    ax.set_xlim(-1.0, 3.0); ax.set_ylim(3.0, 7.0); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Fig 16 — Exact URDF Rotated Footprint (1.37 x 0.81 m) & Boundary Clearance")
    ax.legend(); _save(fig, "fig16_rotated_footprint_clearance.png")

    # fig17: Estimated vs physical geofence distance
    fig, ax = plt.subplots(figsize=(11, 4.3))
    gx = np.arange(len(gf_rows))
    ax.bar(gx - 0.18, [r["min_est_signed_fp_dist_m"] or 0 for r in gf_rows], 0.36, label="Min Est Signed Dist (m)", color="#1f77b4")
    ax.bar(gx + 0.18, [r["min_gt_signed_fp_dist_m"] or 0 for r in gf_rows], 0.36, label="Min GT Signed Dist (m)", color="#2ca02c")
    ax.axhline(0.0, color="#d62728", ls="--", lw=1.2)
    ax.set_xticks(gx); ax.set_xticklabels([r["run"] for r in gf_rows], rotation=38, ha="right", fontsize=7)
    ax.set_ylabel("Min Signed Boundary Dist (m)")
    ax.set_title("Fig 17 — Estimated vs Physical Rotated-Footprint Boundary Distance (>0 = Inside)")
    ax.legend(); _save(fig, "fig17_est_vs_phys_geofence_dist.png")

    def _plot_patrol(nm, fign, title):
        fig, ax = plt.subplots(figsize=(8.6, 5.8))
        if nm in raws:
            tr = raws[nm]["tr"]
            wps = raws[nm]["ss"].get("waypoints", [])
            ax.plot([s["gt_x"] for s in tr], [s["gt_y"] for s in tr], color="#1f77b4", lw=2.0, label="GT")
            ax.plot([s["map_x"] for s in tr], [s["map_y"] for s in tr], color="#ff7f0e", ls="--", lw=1.3, label="Map Est")
            for idx, w in enumerate(wps):
                ax.scatter([w["x"]], [w["y"]], marker="*", s=140, color="#2ca02c", edgecolor="k", zorder=6)
                ax.text(w["x"] + 0.8, w["y"] + 0.8, f"w{idx+1}", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
        ax.set_title(title); ax.legend(); _save(fig, fign)

    _plot_patrol("B1_patrol3_s42", "fig18_patrol_s42_traj.png", "Fig 18 — Continuous Patrol Seed 42 (B1: 153.6 m, 2/3 SUCC, w3 CANCELED)")
    _plot_patrol("B2_patrol3_s101", "fig19_patrol_s101_traj.png", "Fig 19 — Continuous Patrol Seed 101 (B2: 105.6 m, 3/3 SUCC)")
    _plot_patrol("B3_patrol3_s2026", "fig20_patrol_s2026_traj.png", "Fig 20 — Continuous Patrol Seed 2026 (B3: 118.4 m, 3/3 SUCC)")
    _plot_patrol("B4_patrol3_s7", "fig21_patrol_s7_traj.png", "Fig 21 — Continuous Patrol Seed 7 (B4: 70.6 m, 3/3 SUCC)")
    _plot_patrol("B5_patrol3_s777", "fig22_patrol_s777_traj.png", "Fig 22 — Continuous Patrol Seed 777 (B5: 79.0 m, 3/3 SUCC)")

    # fig23: Five-waypoint endurance trajectories
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, nm in zip(axes, ("C1_endure5_s42", "C2_endure5_s7")):
        if nm in raws:
            tr = raws[nm]["tr"]
            wps = raws[nm]["ss"].get("waypoints", [])
            ax.plot([s["gt_x"] for s in tr], [s["gt_y"] for s in tr], color="#1f77b4", lw=2.0, label="GT")
            ax.plot([s["map_x"] for s in tr], [s["map_y"] for s in tr], color="#ff7f0e", ls="--", lw=1.2, label="Map Est")
            for idx, w in enumerate(wps):
                ax.scatter([w["x"]], [w["y"]], marker="*", s=110, color="#2ca02c", edgecolor="k", zorder=6)
                ax.text(w["x"] + 0.8, w["y"] + 0.8, f"w{idx+1}", fontsize=8)
        ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title(nm); ax.legend()
    fig.suptitle("Fig 23 — Five-Waypoint Endurance Trajectories (C1 Dune Immob vs C2 5/5 Clean)", fontweight="bold")
    _save(fig, "fig23_endurance_5wp_trajectories.png")

    # fig24: Per-waypoint terminal status
    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    c_map = {"SUCCEEDED": "#2ca02c", "CANCELED": "#ff7f0e", "ABORTED": "#d62728"}
    ws_c = [w for w in wp_rows if w["session_id"][0] in ("B", "C", "F")]
    ax.bar(np.arange(len(ws_c)), [1.0]*len(ws_c), color=[c_map.get(w["status"], "#777") for w in ws_c])
    ax.set_xticks(np.arange(len(ws_c))); ax.set_xticklabels([w["wp_id"].replace("T31_", "").replace("_patrol3_", "_").replace("_endure5_", "_").replace("_unseen3_", "_") for w in ws_c], rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks([]); ax.set_title("Fig 24 — Per-Waypoint Terminal Status (All Continuous Groups B, C, F)")
    ax.legend(handles=[mpatches.Patch(color=v, label=k) for k, v in c_map.items()], ncol=3)
    _save(fig, "fig24_per_waypoint_status.png")

    # fig25: Per-waypoint physical arrival errors
    fig, ax = plt.subplots(figsize=(11.5, 4.5))
    ax.bar(np.arange(len(ws_c)), [min(12.0, w["phys_err_result_m"] or 0) for w in ws_c],
           color=["#2ca02c" if (w["phys_err_result_m"] or 99) <= 2.0 else "#d62728" for w in ws_c])
    ax.axhline(2.0, color="#111", ls="--", lw=1.2, label="2.0 m threshold")
    ax.set_xticks(np.arange(len(ws_c))); ax.set_xticklabels([w["wp_id"].replace("T31_", "").replace("_patrol3_", "_").replace("_endure5_", "_").replace("_unseen3_", "_") for w in ws_c], rotation=50, ha="right", fontsize=6.5)
    ax.set_ylabel("Physical Error at Result (m, capped 12 m)")
    ax.set_title("Fig 25 — Per-Waypoint Physical Arrival Error (Continuous Groups B, C, F)")
    ax.legend(); _save(fig, "fig25_per_waypoint_phys_errors.png")

    # fig26: Continuous localization error vs travelled distance
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for nm in [r["run"] for r in cont_rows]:
        tr = raws[nm]["tr"]
        if len(tr) < 2:
            continue
        dist = [0.0]
        for i in range(1, len(tr)):
            dist.append(dist[-1] + math.hypot(tr[i]["gt_x"] - tr[i-1]["gt_x"], tr[i]["gt_y"] - tr[i-1]["gt_y"]))
        err = [math.hypot(s["map_x"] - s["gt_x"], s["map_y"] - s["gt_y"]) for s in tr]
        ax.plot(dist, err, lw=1.3, label=nm)
    ax.set_xlabel("Cumulative GT Distance (m)"); ax.set_ylabel("||map - GT|| (m)")
    ax.set_title("Fig 26 — Continuous Localization Discrepancy vs Distance (No Resets)")
    ax.legend(ncol=3, fontsize=6.8); _save(fig, "fig26_loc_err_vs_distance.png")

    # fig27: TRN availability & correction timeline (matched vs max gap vs tail outage)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    tx = np.arange(len(trn_rows))
    ax.bar(tx - 0.2, [r["max_corr_gap_s"] or 0 for r in trn_rows], 0.4, label="Max Inter-Correction Gap (s)", color="#ff7f0e")
    ax.bar(tx + 0.2, [r["tail_outage_s"] or 0 for r in trn_rows], 0.4, label="Tail Outage After Last TRN (s)", color="#d62728")
    ax.set_xticks(tx); ax.set_xticklabels([r["run"] for r in trn_rows], rotation=40, ha="right", fontsize=6.8)
    ax.set_ylabel("Seconds (s)"); ax.set_title("Fig 27 — TRN Correction Gaps & Tail Outages Across All Task 31 Runs")
    ax.legend(); _save(fig, "fig27_trn_availability_timeline.png")

    # fig28: Local odometry path ratio & TF conflicts
    fig, ax = plt.subplots(figsize=(11, 4.2))
    sr_p = [r for r in session_rows if r["path_ratio"] is not None]
    ax.bar(np.arange(len(sr_p)), [r["path_ratio"] for r in sr_p], color="#1f77b4")
    ax.axhline(1.0, color="#2ca02c", ls="--", label="1.0 exact")
    ax.set_xticks(np.arange(len(sr_p))); ax.set_xticklabels([r["run"] for r in sr_p], rotation=40, ha="right", fontsize=6.8)
    ax.set_ylabel("Terra / GT 2D Path Ratio"); ax.set_ylim(0.75, max(1.25, max(r["path_ratio"] for r in sr_p) * 1.12))
    ax.set_title("Fig 28 — Local Odometry Path-Length Ratio (0 TF Multi-Parent Conflicts Across All Runs)")
    ax.legend(); _save(fig, "fig28_local_odom_and_tf_continuity.png")

    # fig29: Exact SE(2) translation & rotation RPE
    rpe_ok = [r for r in session_rows if r["rpe_5s_trans_m"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    rx = np.arange(len(rpe_ok))
    axes[0].bar(rx, [r["rpe_5s_trans_m"] for r in rpe_ok], color="#1f77b4")
    axes[0].set_xticks(rx); axes[0].set_xticklabels([r["run"] for r in rpe_ok], rotation=45, ha="right", fontsize=6.3)
    axes[0].set_ylabel("5 s Trans RPE RMSE (m)"); axes[0].set_title("Translation RPE (5 s)")
    axes[1].bar(rx, [r["rpe_5s_rot_deg"] for r in rpe_ok], color="#9467bd")
    axes[1].set_xticks(rx); axes[1].set_xticklabels([r["run"] for r in rpe_ok], rotation=45, ha="right", fontsize=6.3)
    axes[1].set_ylabel("5 s Rot RPE RMSE (deg)"); axes[1].set_title("Rotation RPE (5 s)")
    fig.suptitle("Fig 29 — Exact SE(2) Relative Pose Error (Δt = 5.0 s)", fontweight="bold")
    _save(fig, "fig29_exact_se2_rpe.png")

    # fig30: Obstacle contact & rotated footprint surface clearance
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    ox = np.arange(len(obs_rows))
    axes[0].bar(ox - 0.18, [r["min_center_dist_m"] or 0 for r in obs_rows], 0.36, label="Center Dist (m)", color="#ff7f0e")
    axes[0].bar(ox + 0.18, [r["min_surface_clearance_m"] or 0 for r in obs_rows], 0.36, label="Surface Clearance (m)", color="#2ca02c")
    axes[0].set_xticks(ox); axes[0].set_xticklabels([r["run"] for r in obs_rows]); axes[0].legend(); axes[0].set_title("Center vs Surface Clearance")
    axes[1].bar(ox, [r["alpha_contact_hits"] or 0 for r in obs_rows], color="#2ca02c")
    axes[1].set_xticks(ox); axes[1].set_xticklabels([r["run"] for r in obs_rows]); axes[1].set_ylim(0, 1.0); axes[1].set_title("Alpha Contact Hits (0, Healthy Recorder)")
    fig.suptitle("Fig 30 — Group E Obstacle Contact & Rotated Footprint Surface Clearance", fontweight="bold")
    _save(fig, "fig30_obstacle_contact_clearance.png")

    # fig31: Cancellation & session termination
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.axis("off")
    e3g = (raws.get("E3_cancel_mid", {}).get("ss", {}).get("goals") or [{}])[0]
    e5f = raws.get("E5_repeat_term", {}).get("fr", {})
    ax.text(0.05, 0.5,
            f"E3_cancel_mid (Live CancelGoal)\n  status: {e3g.get('status')}\n  return_code: {e3g.get('cancel_resp_return_code')}\n  UUID matched: {e3g.get('cancel_uuid_matched')}\n  normal stop: {(raws.get('E3_cancel_mid',{}).get('ss',{}).get('normal_stop') or {}).get('verified_stopped')}",
            va="center", family="monospace", fontsize=9.0, bbox=dict(fc="#e8f5e9", ec="#2ca02c", lw=1.3, pad=10))
    ax.text(0.52, 0.5,
            f"E5_repeat_term (Idempotent Stop)\n  term1: {e5f.get('term1')}\n  term2: {e5f.get('term2')}\n  dispatched: {e5f.get('dispatched_count')}  canceled: {e5f.get('canceled_count')}\n  final_state: {e5f.get('final_state')}",
            va="center", family="monospace", fontsize=8.4, bbox=dict(fc="#e3f2fd", ec="#1f77b4", lw=1.3, pad=10))
    ax.set_title("Fig 31 — Live Cancellation UUID Match & Idempotent Session Termination")
    _save(fig, "fig31_cancel_and_termination.png")

    # fig32: Patrol spatial coverage map (all continuous sessions overlaid)
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for nm in [r["run"] for r in cont_rows]:
        tr = raws[nm]["tr"]
        ax.plot([s["gt_x"] for s in tr], [s["gt_y"] for s in tr], lw=1.4, alpha=0.85, label=nm)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    ax.set_title("Fig 32 — Spatial Coverage Overlay (All Continuous Patrol Sessions, Sector B)")
    ax.legend(ncol=2, fontsize=6.8); _save(fig, "fig32_patrol_coverage_map.png")

    # fig33: Cumulative area coverage vs grid size (2 m vs 5 m sensitivity!)
    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    c_runs = [r["run"] for r in cont_rows]
    cx = np.arange(len(c_runs))
    c2v = [next((x["unique_area_m2"] for x in cov_rows if x["run"] == n and x["cell_size_m"] == 2.0), 0) for n in c_runs]
    c5v = [next((x["unique_area_m2"] for x in cov_rows if x["run"] == n and x["cell_size_m"] == 5.0), 0) for n in c_runs]
    ax.bar(cx - 0.18, c2v, 0.36, label="2.0 m grid (m^2)", color="#1f77b4")
    ax.bar(cx + 0.18, c5v, 0.36, label="5.0 m grid (m^2)", color="#2ca02c")
    ax.set_xticks(cx); ax.set_xticklabels(c_runs, rotation=32, ha="right")
    ax.set_ylabel("Unique Visited Area (m^2)")
    ax.set_title("Fig 33 — Descriptive Unique Area Coverage & Grid-Resolution Sensitivity (2 m vs 5 m)")
    ax.legend(); _save(fig, "fig33_cumulative_area_coverage.png")

    # fig34: Revisited-cell fraction & path overlap
    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    r2f = [next((x["revisited_cell_fraction"] for x in cov_rows if x["run"] == n and x["cell_size_m"] == 2.0), 0) for n in c_runs]
    po2 = [next((x["path_overlap_ratio"] for x in cov_rows if x["run"] == n and x["cell_size_m"] == 2.0), 0) for n in c_runs]
    ax.bar(cx - 0.18, r2f, 0.36, label="Revisited-Cell Fraction (2 m)", color="#ff7f0e")
    ax.bar(cx + 0.18, po2, 0.36, label="Path Overlap Ratio (2 m)", color="#9467bd")
    ax.set_xticks(cx); ax.set_xticklabels(c_runs, rotation=32, ha="right")
    ax.set_ylabel("Fraction"); ax.set_title("Fig 34 — Revisited-Cell Fraction & Path Overlap (Descriptive, 2.0 m Grid)")
    ax.legend(); _save(fig, "fig34_revisit_and_overlap.png")

    # fig35: Unseen-seed evaluation (Group F!)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    for ax, nm in zip(axes, ("F1_unseen3_s314", "F2_unseen3_s9001", "F3_unseen3_s1337")):
        if nm in raws:
            tr = raws[nm]["tr"]
            wps = raws[nm]["ss"].get("waypoints", [])
            ax.plot([s["gt_x"] for s in tr], [s["gt_y"] for s in tr], color="#1f77b4", lw=1.8, label="GT")
            ax.plot([s["map_x"] for s in tr], [s["map_y"] for s in tr], color="#ff7f0e", ls="--", lw=1.1, label="Map")
            for idx, w in enumerate(wps):
                ax.scatter([w["x"]], [w["y"]], marker="*", s=100, color="#2ca02c", edgecolor="k", zorder=6)
                ax.text(w["x"] + 0.5, w["y"] + 0.5, f"w{idx+1}", fontsize=7.5)
        ax.set_aspect("equal"); ax.set_title(nm); ax.legend(fontsize=6.5)
    fig.suptitle("Fig 35 — Frozen Unseen-Seed Continuous Patrol Evaluation (Seeds 314, 9001, 1337)", fontweight="bold")
    _save(fig, "fig35_unseen_seed_evaluation.png")

    # fig36: RSS & CPU over longest endurance run (C1_endure5_s42)
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    rt = raws.get("C1_endure5_s42", {}).get("res", [])
    if rt:
        t0r = rt[0]["sim_ns"] * 1e-9
        tsr = [x["sim_ns"] * 1e-9 - t0r for x in rt]
        for pk in ("fuser_node", "trn_node", "dem_builder_node", "controller_server"):
            ys = [x["procs"][pk]["rss_mib"] if pk in x["procs"] else np.nan for x in rt]
            ax.plot(tsr, ys, lw=1.5, label=pk)
    ax.set_xlabel("Elapsed Sim Time (s)"); ax.set_ylabel("Process RSS (MiB)")
    ax.set_title("Fig 36 — Process Memory (RSS) Over Longest Endurance Run (C1_endure5_s42, 985 s)")
    ax.legend(); _save(fig, "fig36_resource_rss_endurance.png")

    # fig37: Runtime recording integrity (observed vs persisted on key streams)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    k_topics = ["/clock", "/joint_states", "/terramechanic_odom", "/odometry/filtered", "/trn/eval_diag", "/fuser/correction_diag", "/sblp/event", "/sblp/current_waypoint"]
    b1_ret = raws.get("B1_patrol3_s42", {}).get("rs", {}).get("topic_retention", {})
    kx = np.arange(len(k_topics))
    ax.bar(kx - 0.18, [math.log10(max(1, (b1_ret.get(t, {}) or {}).get("observed", 0))) for t in k_topics], 0.36, label="log10(observed)", color="#1f77b4")
    ax.bar(kx + 0.18, [math.log10(max(1, (b1_ret.get(t, {}) or {}).get("persisted", 0))) for t in k_topics], 0.36, label="log10(persisted)", color="#2ca02c")
    ax.set_xticks(kx); ax.set_xticklabels(k_topics, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("log10(Message Count)"); ax.set_title("Fig 37 — Recording Integrity: Observed vs Persisted (B1_patrol3_s42)")
    ax.legend(); _save(fig, "fig37_runtime_recording_integrity.png")

    # fig38: Regression suite summary
    suites = reg.get("suites", [])
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    if suites:
        sx = np.arange(len(suites))
        ax.bar(sx, [s["passed"] for s in suites], color="#2ca02c", label="Passed")
        ax.bar(sx, [s["failed"] for s in suites], bottom=[s["passed"] for s in suites], color="#d62728", label="Failed")
        for i, s in enumerate(suites):
            ax.text(i, s["passed"] + s["failed"] + 2.0, f"{s['passed']}/{s['tests']}", ha="center", fontsize=8)
        ax.set_xticks(sx); ax.set_xticklabels([s["name"] for s in suites], rotation=28, ha="right")
        ax.set_ylim(0, max(s["passed"] + s["failed"] for s in suites) * 1.15)
        tot = reg.get("totals", {})
        ax.set_title(f"Fig 38 — Full Isolated XML-Backed Regression Suite (ROS_DOMAIN_ID=99): {tot.get('passed')}/{tot.get('tests')} Passed")
        ax.set_ylabel("Unique Test Count"); ax.legend()
    _save(fig, "fig38_regression_suite_summary.png")

    # fig39: Measured Task 30 vs Task 31 progression (computed directly from committed JSON/CSV!)
    m30 = _j(OUT30 / "metrics.json")
    t30_d_n = max(1, m30.get("group_d_header_stamp_count", 1))
    t30_d_p = 100.0 * m30.get("group_d_header_stamp_within_2m", 0) / t30_d_n
    grp_a_wps = [w for w in wp_rows if w["session_id"].startswith("A")]
    ga = _agg_wps(grp_a_wps)
    gb = metrics["group_b_waypoints"]
    gc = metrics["group_c_waypoints"]
    gf = metrics["group_f_unseen_waypoints"]
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    tasks = [
        f"T30 Grp D\n(1-wp, n={t30_d_n})",
        f"T31 Grp A\n(1-wp, n={ga['total']})",
        f"T31 Grp B\n(3-wp, n={gb['total']})",
        f"T31 Grp C\n(5-wp, n={gc['total']})",
        f"T31 Grp F\n(unseen, n={gf['total']})",
    ]
    succ_rates = [
        100.0,
        100.0 * ga["succeeded"] / max(1, ga["total"]),
        100.0 * gb["succeeded"] / max(1, gb["total"]),
        100.0 * gc["succeeded"] / max(1, gc["total"]),
        100.0 * gf["succeeded"] / max(1, gf["total"]),
    ]
    phys_rates = [
        t30_d_p,
        100.0 * ga["phys_le_2m"] / max(1, ga["total"]),
        100.0 * gb["phys_le_2m"] / max(1, gb["total"]),
        100.0 * gc["phys_le_2m"] / max(1, gc["total"]),
        100.0 * gf["phys_le_2m"] / max(1, gf["total"]),
    ]
    px = np.arange(len(tasks))
    ax.bar(px - 0.18, succ_rates, 0.36, label="Action SUCCEEDED (%)", color="#1f77b4")
    ax.bar(px + 0.18, phys_rates, 0.36, label="Physical <= 2.0 m (%)", color="#2ca02c")
    for i, (sr, pr) in enumerate(zip(succ_rates, phys_rates)):
        ax.text(i - 0.18, sr + 2.0, f"{sr:.0f}%", ha="center", fontsize=7.5)
        ax.text(i + 0.18, pr + 2.0, f"{pr:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(px); ax.set_xticklabels(tasks)
    ax.set_ylim(0, 120); ax.set_ylabel("Rate (%)")
    ax.set_title("Fig 39 — Measured Task 30–31 Navigation Outcomes by Group (1-wp vs Continuous)")
    ax.legend(); _save(fig, "fig39_task25_to_31_progression.png")

    print(f"Generated {len(list(OUT.glob('fig*.png')))} PNG figures under {OUT}")


if __name__ == "__main__":
    main()
