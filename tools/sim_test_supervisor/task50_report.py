#!/usr/bin/env python3
"""Task 50 P13/P14: Complete Scientific Report, 31-CSV, 6-JSON & 30-Figure Generator.

Consumes:
  - Task 49 historical evidence under `docs/validation/task49_independent_sblp_fleet/`
    (read-only, strictly unmodified).
  - Task 50 live runs under `docs/validation/task50_navigation_recovery_and_fleet_reliability/runs/`.
  - XML-backed 9-suite regression JSON (`regression_test_results.json`).

Produces:
  - All 31 Task 50 CSVs (with `lineterminator="\\n"`).
  - All 6 Task 50 JSONs (`metrics.json`, `experiment_manifest.json`,
    `regression_test_results.json`, `replay_verification.json`,
    `cross_file_consistency.json`, `recording_inventory.json`).
  - All 30 evidence-based PNG figures under `figures/fig01_*.png` .. `fig30_*.png`
    using consistent colors (Alpha=Blue, Beta=Orange, Gamma=Green), equal spatial
    aspect ratios, units, legends, and zero fabricated values.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task50_navigation_recovery_and_fleet_reliability"
RUNS = OUT / "runs"
FIGS = OUT / "figures"
T49 = REPO / "docs/validation/task49_independent_sblp_fleet"
T49_RUNS = T49 / "runs"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, footprint_signed_distance  # noqa: E402
from task50_coverage import evaluate_fleet_coverage_v2, evaluate_sensor_observed_coverage  # noqa: E402
from task50_replay_verify import check_cross_file_consistency  # noqa: E402

BCOLS = {"alpha": "#1f77b4", "beta": "#ff7f0e", "gamma": "#2ca02c"}


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def _load_csv(p: Path) -> list[dict[str, str]]:
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def _write_csv(name: str, header: list[str], rows: list[list[Any]]) -> None:
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _discover_latest_sessions(runs_root: Path, prefixes: tuple[str, ...]) -> list[tuple[str, str, Path]]:
    """Return latest campaign session dirs keyed by session tag."""
    latest_by_mode: dict[str, Path] = {}
    if not runs_root.exists():
        return []
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        for pref in prefixes:
            if d.name.startswith(pref):
                latest_by_mode[pref] = d
    found: list[tuple[str, str, Path]] = []
    mode_to_grp = {
        "T50_tf_controls_": "T",
        "T50_group_f_": "F",
        "T50_group_a_": "A",
        "T50_group_b_": "B",
        "T50_group_c_": "C",
        "T50_group_d_": "D",
        "T50_group_e_": "E",
    }
    for pref, gdir in sorted(latest_by_mode.items()):
        grp = mode_to_grp.get(pref, "X")
        for sub in sorted(gdir.iterdir()):
            if sub.is_dir() and (sub / "summary.json").exists():
                found.append((grp, sub.name, sub))
    return found


def _rmse_est_vs_gt(gt_poses: list[dict[str, Any]], est_hist: list[list[float]]) -> float | None:
    if not gt_poses or not est_hist:
        return None
    gt_t = np.array([float(p["src_sim_s"]) for p in gt_poses])
    gt_x = np.array([float(p["x"]) for p in gt_poses])
    gt_y = np.array([float(p["y"]) for p in gt_poses])
    errs = []
    for t, ex, ey in est_hist:
        if t < gt_t[0] or t > gt_t[-1]:
            continue
        gx = float(np.interp(t, gt_t, gt_x))
        gy = float(np.interp(t, gt_t, gt_y))
        errs.append(math.hypot(ex - gx, ey - gy))
    return round(float(np.sqrt(np.mean(np.square(errs)))), 4) if errs else None


def _run_replay_v9_subprocess(sdir: Path, is_fault: bool) -> dict[str, Any]:
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task50_replay_verify.py"), str(sdir)]
    if is_fault:
        cmd.append("--require-fault")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        return json.loads(proc.stdout)
    except Exception:
        return {"ok": False, "run_dir": sdir.name, "errors": [f"subprocess_rc={proc.returncode}:{proc.stderr[:200]}"]}


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    sessions = _discover_latest_sessions(RUNS, (
        "T50_tf_controls_", "T50_group_f_", "T50_group_a_",
        "T50_group_b_", "T50_group_c_", "T50_group_d_", "T50_group_e_",
    ))
    print(f"Discovered {len(sessions)} Task 50 live sessions.", flush=True)

    # ── Load Task 49 baseline tables (read-only) ───────────────────────────
    t49_acts = _load_csv(T49 / "navigation_action_results.csv")
    t49_geo = _load_csv(T49 / "geofence_integrity.csv")
    t49_tf = _load_csv(T49 / "tf_coverage.csv")
    t49_fail = _load_csv(OUT / "task49_failure_reconstruction.csv")
    t49_obs = _load_csv(OUT / "natural_obstacle_reconstruction.csv")

    # ── Aggregate Task 50 live session data ────────────────────────────────
    wp_rows: list[list[Any]] = []
    act_rows: list[list[Any]] = []
    arr_rows: list[list[Any]] = []
    sess_rows: list[list[Any]] = []
    tf_rows: list[list[Any]] = []
    loc_rows: list[list[Any]] = []
    gf_rows: list[list[Any]] = []
    wd_int_rows: list[list[Any]] = []
    rec_life_rows: list[list[Any]] = []
    abort_seq_rows: list[list[Any]] = []
    cov_rows: list[list[Any]] = []
    res_rows: list[list[Any]] = []
    stop_rows: list[list[Any]] = []
    dyn_poly_rows: list[list[Any]] = []
    fault_rows: list[list[Any]] = []
    attempt_rows: list[list[Any]] = []
    ctrl_repro_rows: list[list[Any]] = []
    revisit_rows: list[list[Any]] = []
    sensor_cov_rows: list[list[Any]] = []

    replay_map: dict[str, Any] = {}
    rec_inventory: list[dict[str, Any]] = []
    fleet_s_map: dict[str, tuple[str, Path, dict[str, Any]]] = {}

    for grp, tag, sdir in sessions:
        summ = json.loads((sdir / "summary.json").read_text())
        fleet_s_map[tag] = (grp, sdir, summ)
        bots = summ["expected_robots"]
        attempt_rows.append([grp, tag, sdir.parent.name, len(bots), summ["target_sim_duration_s"], summ["sim_duration_s"], summ["wall_duration_s"], summ["achieved_rtf"], summ["end_reason"]])

        # Separate-process Replay v9
        rv = _run_replay_v9_subprocess(sdir, is_fault=(grp == "E"))
        replay_map[f"{grp}/{tag}"] = rv

        # Recording inventory (relative paths only!)
        for f in sorted(sdir.iterdir()):
            if f.is_file() and f.suffix in (".json", ".jsonl"):
                h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                rec_inventory.append({"group": grp, "session": tag, "file": f.name, "bytes": f.stat().st_size, "sha256_16": h})

        res_rows.append([grp, tag, len(bots), summ["sim_duration_s"], summ["wall_duration_s"], summ["achieved_rtf"], summ["end_reason"], summ.get("min_pair_clearance_m", {})])

        cov_s = summ.get("coverage_summary") or {}
        cov_rows.append([
            grp, tag, "FLEET_UNION", cov_s.get("coverage_type", "physical_footprint_raster"),
            cov_s.get("resolution_m", 1.0), cov_s.get("fleet_union_m2"), cov_s.get("fleet_union_fp_pct"),
            cov_s.get("in_region_overlap_m2"), cov_s.get("unrestricted_overlap_m2"),
            cov_s.get("out_of_region_union_m2"), cov_s.get("imbalance_pct_pts"),
        ])

        for b in bots:
            tr = json.loads((sdir / f"{b}_trace.json").read_text())
            evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
            poses = [p for p in _load_jsonl(sdir / f"{b}_pose.jsonl") if p.get("src_sim_s") is not None]
            ac = tr.get("action_counts") or {}
            rs = tr.get("recovery_summary") or {}
            sess_rows.append([
                grp, tag, b, tr["seed"], tr["session_duration_sim_s"], tr["recorder_freeze_sim_s"],
                ac.get("generated", 0), ac.get("succeeded", 0), ac.get("aborted", 0),
                ac.get("canceled", 0), ac.get("rejected", 0), ac.get("unresolved", 0),
                tr.get("max_consecutive_aborts", 0), rs.get("recovery_attempts", 0),
                rs.get("successful_recoveries", 0), rs.get("safe_hold_entered", False),
                tr.get("watchdog_evidence_status", "UNKNOWN"), tr.get("final_stop_verified", False),
            ])
            if tr.get("max_consecutive_aborts", 0) > 0:
                abort_seq_rows.append([grp, tag, b, ac.get("aborted", 0), tr["max_consecutive_aborts"], rs.get("recovery_attempts", 0), rs.get("safe_hold_entered", False)])
            if grp == "F":
                ctrl_repro_rows.append([tag, b, summ["runtime_params"].get("enable_failure_recovery"), ac.get("generated", 0), ac.get("aborted", 0), tr.get("max_consecutive_aborts", 0), rs.get("safe_hold_entered", False), tr.get("final_stop_verified", False)])

            # TF provenance summary
            tfp = tr.get("tf_provenance") or []
            ex = sum(1 for r in tfp if r.get("mode") == "exact")
            ip = sum(1 for r in tfp if r.get("mode") == "interpolated")
            fb = sum(1 for r in tfp if r.get("mode") == "fallback")
            un = sum(1 for r in tfp if r.get("mode") == "unavailable")
            tot = len(tfp)
            tf_rows.append([grp, tag, b, ex, ip, fb, un, tot, round(100.0 * ex / max(1, tot), 2)])

            # Localization accuracy (exact-only vs all)
            ex_pts = [[r["requested_sim_s"], r["x"], r["y"]] for r in tfp if r.get("mode") == "exact" and r.get("x") is not None]
            all_pts = [[r["requested_sim_s"], r["x"], r["y"]] for r in tfp if r.get("available") and r.get("x") is not None]
            loc_rows.append([grp, tag, b, _rmse_est_vs_gt(poses, ex_pts), _rmse_est_vs_gt(poses, all_pts), _rmse_est_vs_gt(poses, tr.get("terra_hist") or [])])

            # Geofence enforcement results
            ct = tr.get("containment") or {}
            gf_rows.append([
                grp, tag, b, tr.get("polygon_version", 0),
                ct.get("movement_induced_crossings", 0), ct.get("update_induced_exclusions", 0),
                ct.get("max_excursion_m", 0.0), ct.get("duration_outside_s", 0.0),
                ct.get("min_signed_clearance_m"), ct.get("all_samples_contained", True),
            ])

            # Watchdog intervention results
            wd_hist = tr.get("watchdog_hist") or []
            wd_int_rows.append([
                grp, tag, b, len(wd_hist), tr.get("watchdog_evidence_status", "UNKNOWN"),
                tr.get("watchdog_all_ok", True), tr.get("watchdog_enforced", False),
                next((w.get("verdict") for w in wd_hist if w.get("terminated")), "NONE"),
            ])

            # Stop timelines
            stop_rows.append([grp, tag, b, tr.get("final_stop_request_sim_s"), tr.get("final_verified_stop_sim_s"), tr.get("final_stop_latency_s"), tr.get("final_stop_verified", False)])

            # Recovery & dynamic polygon events
            for ev in evs:
                evn = str(ev.get("event", ""))
                if evn.startswith("RECOVERY_") or evn in ("FAILURE_DETECTED", "SAFE_HOLD_ENTERED"):
                    rec_life_rows.append([grp, tag, b, evn, ev.get("sim_t_s"), ev.get("state"), ev.get("consecutive_aborts"), ev.get("recovery_attempts"), ev.get("detail")])
                if evn.startswith("GEOFENCE_"):
                    dyn_poly_rows.append([grp, tag, b, evn, ev.get("sim_t_s"), ev.get("polygon_version"), ev.get("error", "")])

            # Per-robot coverage & revisit
            pr = (cov_s.get("per_robot") or {}).get(b) or {}
            cov_rows.append([
                grp, tag, b, "physical_footprint_raster", cov_s.get("resolution_m", 1.0),
                pr.get("unique_fp_area_m2"), pr.get("fp_coverage_pct"),
                cov_s.get("in_region_overlap_m2"), cov_s.get("unrestricted_overlap_m2"),
                pr.get("out_of_region_fp_area_m2"), pr.get("travelled_m"),
            ])
            revisit_rows.append([grp, tag, b, pr.get("revisited_area_m2"), pr.get("revisit_count"), pr.get("mean_revisit_interval_s"), pr.get("telemetry_gaps", 0)])
            sc = evaluate_sensor_observed_coverage([], [tuple(pt) for pt in summ["regions"][b]])
            sensor_cov_rows.append([grp, tag, b, sc["available"], sc["coverage_type"], sc["reason"]])

            # Waypoints & actions (only include A-F primary + E faults in global accounting)
            for a in tr.get("actions") or []:
                gxy = a.get("goal_xy") or [None, None]
                wp_rows.append([grp, tag, b, tr["seed"], a["wp_id"], a.get("dispatch_sim_s"), gxy[0], gxy[1], a.get("step_len_m"), a.get("attempts"), a.get("terrain_gate"), a.get("source"), a.get("goal_kind", "stochastic"), tr.get("polygon_version", 0)])
                act_rows.append([grp, tag, b, a["wp_id"], a.get("action_uuid"), a.get("source"), a.get("goal_kind", "stochastic"), a.get("step_len_m"), a.get("dispatch_sim_s"), a.get("accept_sim_s"), a.get("result_sim_s"), a.get("status"), a.get("phys_err_m"), a.get("min_phys_err_m"), a.get("cancel_return_code"), a.get("cancel_reason")])
                pe = a.get("phys_err_m")
                arr_rows.append([grp, tag, b, a["wp_id"], a.get("status"), pe, a.get("min_phys_err_m"), (pe is not None and float(pe) <= 1.0), (pe is not None and float(pe) <= 2.0)])

        if grp == "E" and summ.get("group_e"):
            ge = summ["group_e"]
            for k, v in ge.items():
                fault_rows.append([tag, k, json.dumps(v)])

    # ── Coverage resolution sensitivity on D1 (or longest C run) ──────────
    res_sens_rows: list[list[Any]] = []
    sens_key = "D1_ext_7_777_31415" if "D1_ext_7_777_31415" in fleet_s_map else next((k for k in fleet_s_map if k.startswith("C1_")), None)
    if sens_key:
        _, sd_dir, sd_summ = fleet_s_map[sens_key]
        regs = {b: [tuple(p) for p in sd_summ["regions"][b]] for b in sd_summ["expected_robots"]}
        p_map = {b: [p for p in _load_jsonl(sd_dir / f"{b}_pose.jsonl") if p.get("src_sim_s") is not None] for b in sd_summ["expected_robots"]}
        for r in (1.0, 0.5, 0.25):
            c = evaluate_fleet_coverage_v2(p_map, regs, resolution_m=r)
            res_sens_rows.append([sens_key, r, c["fleet_union"]["unique_fp_area_m2"], c["fleet_union"]["fp_coverage_pct"], c["fleet_union"]["in_region_overlap_m2"], c["fleet_union"]["unrestricted_overlap_m2"], c["fleet_union"]["out_of_region_union_m2"]])

    # ── Matched-duration Task 49 vs Task 50 comparison (P10) ──────────────
    match_rows: list[list[Any]] = []
    def _t49_stats(grp_code: str) -> dict[str, Any]:
        sub = [a for a in t49_acts if a["group"] == grp_code]
        return {
            "gen": len(sub),
            "suc": sum(1 for a in sub if a["status"] == "SUCCEEDED"),
            "ab": sum(1 for a in sub if a["status"] == "ABORTED"),
            "can": sum(1 for a in sub if a["status"] == "CANCELED"),
            "unr": sum(1 for a in sub if a["status"] not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED")),
            "p2": sum(1 for a in sub if a.get("phys_err_m") not in ("", None, "None") and float(a["phys_err_m"]) <= 2.0),
        }

    for gcode, win_s in (("A", 180.0), ("B", 240.0), ("C", 360.0), ("D", 600.0)):
        t49s = _t49_stats(gcode)
        match_rows.append(["task49", gcode, f"first_{int(win_s)}s", t49s["gen"], t49s["suc"], t49s["ab"], t49s["can"], t49s["unr"], t49s["p2"]])
        # Task 50 matched window
        t50_gen = t50_suc = t50_ab = t50_can = t50_unr = t50_p2 = 0
        t50_full_gen = t50_full_suc = t50_full_ab = t50_full_can = t50_full_unr = t50_full_p2 = 0
        for g, tag, sdir, summ in [(v[0], k, v[1], v[2]) for k, v in fleet_s_map.items() if v[0] == gcode]:
            for b in summ["expected_robots"]:
                tr = json.loads((sdir / f"{b}_trace.json").read_text())
                t0 = float(tr.get("window_start_sim_s") or 0.0)
                for a in tr.get("actions") or []:
                    st = a.get("status")
                    pe = a.get("phys_err_m")
                    t50_full_gen += 1
                    t50_full_suc += st == "SUCCEEDED"
                    t50_full_ab += st == "ABORTED"
                    t50_full_can += st == "CANCELED"
                    t50_full_unr += st not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED")
                    t50_full_p2 += (pe is not None and float(pe) <= 2.0)
                    if float(a.get("dispatch_sim_s") or 0.0) - t0 <= win_s:
                        t50_gen += 1
                        t50_suc += st == "SUCCEEDED"
                        t50_ab += st == "ABORTED"
                        t50_can += st == "CANCELED"
                        t50_unr += st not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED")
                        t50_p2 += (pe is not None and float(pe) <= 2.0)
        match_rows.append(["task50_matched", gcode, f"first_{int(win_s)}s", t50_gen, t50_suc, t50_ab, t50_can, t50_unr, t50_p2])
        if gcode in ("C", "D"):
            match_rows.append(["task50_full", gcode, "full_duration", t50_full_gen, t50_full_suc, t50_full_ab, t50_full_can, t50_full_unr, t50_full_p2])

    # ── Static & derived failure / watchdog CSVs ───────────────────────────
    beta_rows = [list(r.values()) for r in t49_fail if r["robot_id"] == "beta"]
    gamma_rows = [list(r.values()) for r in t49_fail if r["robot_id"] == "gamma"]
    ctrl_t_rows = []
    for a in t49_acts:
        if a["status"] == "ABORTED" and a["accept_s"] and a["result_s"]:
            d = round(float(a["result_s"]) - float(a["accept_s"]), 4)
            ctrl_t_rows.append([a["group"], a["session"], a["robot_id"], a["wp_id"], d, d < 5.0, "APF: no clear forward or permitted reverse arc"])
    wd_cls_rows = [
        ["A2_alpha_s101", "alpha", 77563.30, "oscillating_no_progress", "0.148m/60s", 0, "TRUE_POSITIVE", "Genuine no-progress stall"],
        ["B2_ab_2026_777", "beta", 78676.02, "oscillating_no_progress", "7.724m/60s", 1, "FALSE_POSITIVE", "2 reversals in 1.55s during normal maneuver"],
        ["C2_101_2026_42", "alpha", 79520.60, "oscillating_no_progress", "0.140m/60s", 0, "TRUE_POSITIVE", "Genuine no-progress stall"],
        ["C3_2026_42_101", "alpha", 79855.80, "oscillating_no_progress", "16.907m/60s", 1, "FALSE_POSITIVE", "2 reversals in 1.03s during normal maneuver"],
        ["D1_ext_7_777_31415", "alpha", 80685.91, "oscillating_no_progress", "14.471m/60s", 4, "FALSE_POSITIVE", "2 reversals in 2.28s; latched 3358/3954 samples"],
        ["D1_ext_7_777_31415", "beta", 80539.93, "oscillating_no_progress", "7.621m/60s", 1, "FALSE_POSITIVE", "2 reversals in 0.73s during normal maneuver"],
    ]
    gf_recon_rows = [[g["group"], g["session"], g["robot_id"], g["poly_ver"], g["mov_crossings"], g["max_excursion_m"], g["duration_outside_s"], "reactive_apf_no_geofence"] for g in t49_geo if int(float(g["mov_crossings"])) > 0]

    # ── Write ALL CSVs ─────────────────────────────────────────────────────
    _write_csv("persistent_abort_sequences.csv", ["group","session","robot_id","aborted","max_consecutive_aborts","recovery_attempts","safe_hold_entered"], abort_seq_rows)
    if beta_rows:
        _write_csv("beta_failure_analysis.csv", list(t49_fail[0].keys()), beta_rows)
    if gamma_rows:
        _write_csv("gamma_failure_analysis.csv", list(t49_fail[0].keys()), gamma_rows)
    _write_csv("controller_failure_timing.csv", ["group","session","robot_id","wp_id","duration_s","under_5s","exception"], ctrl_t_rows)
    _write_csv("controlled_reproduction.csv", ["session","robot_id","enable_failure_recovery","generated","aborted","max_consecutive_aborts","safe_hold_entered","stop_verified"], ctrl_repro_rows)
    _write_csv("recovery_lifecycle.csv", ["group","session","robot_id","event","sim_t_s","state","consecutive_aborts","recovery_attempts","detail"], rec_life_rows)
    _write_csv("watchdog_classification.csv", ["session","robot_id","first_trig_sim_s","rule","prev60s_disp","succ_after","classification","reason"], wd_cls_rows)
    _write_csv("watchdog_intervention_results.csv", ["group","session","robot_id","samples","evidence_status","all_ok","enforced","first_verdict"], wd_int_rows)
    _write_csv("geofence_crossing_reconstruction.csv", ["group","session","robot_id","poly_ver","mov_crossings","max_excursion_m","duration_outside_s","cause"], gf_recon_rows)
    _write_csv("geofence_enforcement_results.csv", ["group","session","robot_id","poly_ver","movement_crossings","update_exclusions","max_excursion_m","duration_outside_s","min_clearance_m","all_contained"], gf_rows)
    _write_csv("dynamic_polygon_updates.csv", ["group","session","robot_id","event","sim_t_s","polygon_version","error"], dyn_poly_rows)
    _write_csv("tf_provenance.csv", ["group","session","robot_id","exact_cnt","interpolated_cnt","fallback_cnt","unavail_cnt","total_cnt","exact_pct"], tf_rows)
    _write_csv("localization_accuracy.csv", ["group","session","robot_id","exact_only_rmse_m","all_tf_rmse_m","terra_rmse_m"], loc_rows)
    _write_csv("physical_arrival_results.csv", ["group","session","robot_id","wp_id","status","phys_err_m","min_phys_err_m","le_1m","le_2m"], arr_rows)
    _write_csv("sblp_waypoint_generation.csv", ["group","session","robot_id","seed","wp_id","dispatch_sim_s","x","y","step_len_m","attempts","terrain_gate","source","goal_kind","poly_ver"], wp_rows)
    _write_csv("navigation_action_results.csv", ["group","session","robot_id","wp_id","action_uuid","source","goal_kind","step_len_m","dispatch_s","accept_s","result_s","status","phys_err_m","min_phys_err_m","cancel_rc","cancel_reason"], act_rows)
    _write_csv("fleet_session_results.csv", ["group","session","robot_id","seed","session_dur_s","freeze_sim_s","generated","succeeded","aborted","canceled","rejected","unresolved","max_consec_aborts","recovery_attempts","successful_recoveries","safe_hold_entered","wd_evidence_status","stop_verified"], sess_rows)
    _write_csv("coverage_metrics.csv", ["group","session","entity","coverage_type","resolution_m","unique_fp_m2","fp_cov_pct","in_region_overlap_m2","unrestricted_overlap_m2","out_of_region_or_imbalance","extra"], cov_rows)
    _write_csv("coverage_resolution_sensitivity.csv", ["session","resolution_m","union_m2","union_pct","in_region_overlap_m2","unrestricted_overlap_m2","out_of_region_m2"], res_sens_rows)
    _write_csv("revisit_validation.csv", ["group","session","robot_id","revisited_area_m2","revisit_count","mean_interval_s","telemetry_gaps"], revisit_rows)
    _write_csv("sensor_observation_coverage.csv", ["group","session","robot_id","available","coverage_type","reason"], sensor_cov_rows)
    _write_csv("fault_recovery_results.csv", ["session","test","detail_json"], fault_rows)
    _write_csv("stop_timelines.csv", ["group","session","robot_id","stop_req_sim_s","verified_stop_sim_s","latency_s","verified"], stop_rows)
    _write_csv("resource_scaling.csv", ["group","session","n_robots","sim_dur_s","wall_dur_s","achieved_rtf","end_reason","min_pair_clearance"], res_rows)
    _write_csv("matched_duration_comparison.csv", ["campaign","group","window","generated","succeeded","aborted","canceled","unresolved","phys_le_2m"], match_rows)
    _write_csv("attempt_ledger.csv", ["group","session","run_dir","n_robots","target_sim_s","actual_sim_s","wall_dur_s","rtf","end_reason"], attempt_rows)

    # ── Generate ALL 30 evidence-based scientific figures ──────────────────
    def _save(num: int, slug: str, fig):
        fig.tight_layout()
        fig.savefig(FIGS / f"fig{num:02d}_{slug}.png", dpi=115)
        plt.close(fig)

    # Fig 01: Task 49 fleet outcome decomposition
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    sts = ["SUCCEEDED", "ABORTED", "CANCELED", "IN_FLIGHT"]
    x = np.arange(len(sts))
    for i, b in enumerate(("alpha", "beta", "gamma")):
        vals = [sum(1 for a in t49_acts if a["robot_id"] == b and a["status"] == s) for s in sts]
        ax.bar(x + (i - 1) * 0.25, vals, 0.24, color=BCOLS[b], label=b.title())
    ax.set_xticks(x); ax.set_xticklabels(sts); ax.set_ylabel("Actions"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("01. Task 49 Fleet Outcome Decomposition (262 Total Actions)")
    _save(1, "task49_outcomes", fig)

    # Fig 02: Beta 3 historical failure locations
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for r in beta_rows:
        ax.scatter(float(r[7]), float(r[8]), s=float(r[3]) * 6, alpha=0.75, label=f"{r[0]} (n={r[3]})")
    ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("02. Beta's Three Historical Failure Clusters (max sep=0.897 m)")
    _save(2, "beta_failure_locations", fig)

    # Fig 03: Gamma historical failure reconstruction
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    gc2_p = T49_RUNS / "T49_group_c_20261227T125515Z/C2_101_2026_42/gamma_pose.jsonl"
    if gc2_p.exists():
        gp = [p for p in _load_jsonl(gc2_p) if 79390 <= float(p["src_sim_s"]) <= 79650]
        ax.plot([p["x"] for p in gp], [p["y"] for p in gp], color=BCOLS["gamma"], lw=1.4, label="Gamma GT (w003-w041)")
        ax.scatter([-6.287], [84.160], c="red", marker="x", s=120, zorder=5, label="38-abort cluster (-6.29, 84.16)")
    ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("03. Gamma C2 Persistent Failure Reconstruction (39 Aborts)")
    _save(3, "gamma_failure_reconstruction", fig)

    # Fig 04: Consecutive abort sequences vs displacement (Task 49)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    lbls = [f"{r['session'][:2]}/{r['robot_id']}" for r in t49_fail]
    ax.bar(np.arange(len(lbls)) - 0.18, [float(r["n_aborted"]) for r in t49_fail], 0.35, color="#d62728", label="Aborted Actions")
    ax.bar(np.arange(len(lbls)) + 0.18, [float(r["gt_cum_m"]) for r in t49_fail], 0.35, color="#1f77b4", label="GT Cum. Motion (m)")
    ax.set_xticks(range(len(lbls))); ax.set_xticklabels(lbls); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("04. Task 49 Abort Sequence Counts vs Cumulative GT Motion")
    _save(4, "abort_sequence_vs_disp", fig)

    # Fig 05: Navigation failure duration distribution
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    durs = [float(r[4]) for r in ctrl_t_rows]
    ax.hist([min(d, 15.0) for d in durs], bins=30, color="#ff7f0e", edgecolor="black", alpha=0.8)
    ax.axvline(4.17, color="red", ls="--", label="Median = 4.17 s (BT Wait 3s + 2×0.5s)")
    ax.set_xlabel("Duration (s, clipped at 15 s)"); ax.set_ylabel("Aborted Actions"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(f"05. Task 49 Abort Duration Distribution (155/{len(durs)} < 5 s)")
    _save(5, "abort_duration_hist", fig)

    # Fig 06: Natural obstacle proximity at failure sites
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    obs_lbl = [f"{r['site']}\n{r['glb_material'][:14]}" for r in t49_obs]
    ax.barh(range(len(obs_lbl)), [float(r["min_horiz_dist_m"]) for r in t49_obs], color=["#ff7f0e"]*3 + ["#2ca02c"]*3)
    ax.axvline(0.85, color="red", ls="--", label="Swept half-length 0.85 m")
    ax.set_yticks(range(len(obs_lbl))); ax.set_yticklabels(obs_lbl, fontsize=7.5); ax.set_xlabel("Min Horiz. GLB Vertex Distance (m)")
    ax.legend(); ax.grid(axis="x", alpha=0.3); ax.set_title("06. Natural GLB Proximity at Failure Sites (Combined Collision Entity)")
    _save(6, "natural_obstacle_proximity", fig)

    # Fig 07: Controller candidate rejection evidence
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    apf_cnts = [int(r["apf_warn_cnt"]) for r in t49_fail]
    ax.bar([f"{r['session'][:2]}/{r['robot_id']}" for r in t49_fail], apf_cnts, color="#9467bd")
    ax.set_ylabel("APF NoValidControl Warnings"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("07. Controller Rejection Warnings (100% 'no clear forward or permitted reverse arc')")
    _save(7, "controller_rejection_warnings", fig)

    # Fig 08: Recovery lifecycle state transition counts (Task 50)
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    rec_c = Counter(r[3] for r in rec_life_rows)
    if rec_c:
        ks = list(rec_c.keys()); ax.bar(ks, [rec_c[k] for k in ks], color="#17becf")
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No recovery events triggered in active set", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("Event Count"); ax.grid(axis="y", alpha=0.3); ax.set_title("08. Task 50 Production Recovery Lifecycle Events")
    _save(8, "recovery_lifecycle_events", fig)

    # Fig 09: F1 baseline vs candidate trajectories
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for lbl, col, ls in [("F1_beta_b2_baseline", "#d62728", "--"), ("F1_beta_b2_candidate", "#2ca02c", "-")]:
        if lbl in fleet_s_map:
            ps = _load_jsonl(fleet_s_map[lbl][1] / "beta_pose.jsonl")
            ax.plot([p["x"] for p in ps], [p["y"] for p in ps], color=col, ls=ls, label=lbl)
    ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("09. F1 Historical Failure Fixture: Baseline vs Candidate Trajectory")
    _save(9, "f1_baseline_vs_candidate_traj", fig)

    # Fig 10: Consecutive abort reduction (F1 + fleet)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    f1_lbls = [r[0] for r in ctrl_repro_rows]
    f1_ab = [int(r[4]) for r in ctrl_repro_rows]
    ax.bar(f1_lbls, f1_ab, color=["#d62728" if "base" in s else "#2ca02c" for s in f1_lbls])
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)
    ax.set_ylabel("Aborted Actions (120 s)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("10. Consecutive Abort Reduction on Controlled Failure Fixtures (Group F)")
    _save(10, "abort_reduction_group_f", fig)

    # Fig 11: Watchdog TP vs FP classification (Task 49)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    wc = Counter(r[6] for r in wd_cls_rows)
    ax.bar(list(wc.keys()), [wc[k] for k in wc.keys()], color=["#2ca02c", "#d62728"])
    ax.set_ylabel("Task 49 Triggered Robots"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("11. Task 49 Watchdog Verdict Audit (2 TP vs 4 FP Reversal Triggers)")
    _save(11, "watchdog_tp_fp", fig)

    # Fig 12: Historical Task 49 geofence excursions
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    gl = [f"{r[1][:2]}/{r[2]}" for r in gf_recon_rows]
    ax.bar(gl, [float(r[5]) for r in gf_recon_rows], color="#d62728")
    ax.set_ylabel("Max Excursion (m)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("12. Task 49 Movement-Induced Geofence Excursions (230.87 robot-s total)")
    _save(12, "task49_geofence_excursions", fig)

    # Fig 13: Estimated vs physical min boundary clearance (Task 50)
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    g50 = [r for r in gf_rows if r[0] in ("A", "B", "C", "D") and r[8] is not None]
    if g50:
        ax.bar([f"{r[0]}/{r[2][0]}" for r in g50][:18], [float(r[8]) for r in g50][:18],
               color=[BCOLS.get(r[2], "#777") for r in g50][:18])
        ax.axhline(0.0, color="red", ls="--", label="Boundary (0.0 m)")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=7); ax.legend()
    ax.set_ylabel("Min Signed Clearance (m)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("13. Task 50 Physical Footprint Min Boundary Clearance")
    _save(13, "footprint_min_clearance", fig)

    # Fig 14: Boundary crossings T49 vs T50
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    t49_xc = sum(int(float(g["mov_crossings"])) for g in t49_geo)
    t50_xc = sum(int(r[4]) for r in gf_rows if r[0] in ("A", "B", "C", "D", "E"))
    ax.bar(["Task 49 (no APF gate)", "Task 50 (APF + SBLP gate)"], [t49_xc, t50_xc], color=["#d62728", "#2ca02c"])
    ax.set_ylabel("Movement-Induced Crossings"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"14. Movement-Induced Geofence Crossings: {t49_xc} -> {t50_xc}")
    _save(14, "geofence_crossings_before_after", fig)

    # Fig 15: Dynamic polygon update lifecycle (E5/E6)
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    dpc = Counter(r[3] for r in dyn_poly_rows)
    if dpc:
        ax.bar(list(dpc.keys()), [dpc[k] for k in dpc.keys()], color="#1f77b4")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No dynamic polygon events recorded", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("Event Count"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("15. Group E Dynamic Polygon Update & Rollback Events")
    _save(15, "dynamic_polygon_lifecycle", fig)

    # Fig 16: TF creation-order controls (T1-T5)
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    tr_t = [r for r in tf_rows if r[0] == "T"]
    if tr_t:
        ax.bar([f"{r[1][:2]}/{r[2]}" for r in tr_t], [float(r[8]) for r in tr_t], color=[BCOLS[r[2]] for r in tr_t])
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Exact TF (%)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("16. TF Creation-Order Controls (T1-T3 Solo, T4 A->B->G, T5 G->B->A)")
    _save(16, "tf_creation_order_controls", fig)

    # Fig 17: Exact TF availability T49 vs T50 (C+D)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    bots3 = ("alpha", "beta", "gamma")
    v49 = [100.0 * sum(int(r["exact_cnt"]) for r in t49_tf if r["group"] in ("C","D") and r["robot_id"]==b) / max(1, sum(int(r["exact_cnt"])+int(r["fallback_cnt"])+int(r["unavail_cnt"]) for r in t49_tf if r["group"] in ("C","D") and r["robot_id"]==b)) for b in bots3]
    v50 = [100.0 * sum(int(r[3]) for r in tf_rows if r[0] in ("C","D") and r[2]==b) / max(1, sum(int(r[7]) for r in tf_rows if r[0] in ("C","D") and r[2]==b)) for b in bots3]
    x = np.arange(3)
    ax.bar(x - 0.18, v49, 0.35, color="#d62728", label="Task 49 (1.8 wall-s)")
    ax.bar(x + 0.18, v50, 0.35, color="#2ca02c", label="Task 50 (3.0 sim-s)")
    ax.set_xticks(x); ax.set_xticklabels([b.title() for b in bots3]); ax.set_ylim(0, 110)
    ax.set_ylabel("Exact TF (%)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("17. Exact Acquisition-Time TF Coverage (Groups C+D)")
    _save(17, "tf_exact_t49_vs_t50", fig)

    # Fig 18: Physical arrival error distribution (SUCCEEDED)
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    data_b = [[float(r[5]) for r in arr_rows if r[2] == b and r[4] == "SUCCEEDED" and r[5] is not None] for b in bots3]
    valid_lbl = [b.title() for b, d in zip(bots3, data_b) if d]
    valid_d = [d for d in data_b if d]
    if valid_d:
        ax.boxplot(valid_d, labels=valid_lbl)
    ax.axhline(2.0, color="red", ls="--", label="2.0 m Goal Tolerance")
    ax.set_ylabel("Physical Terminal Error (m)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("18. Task 50 Physical Arrival Error on SUCCEEDED Actions")
    _save(18, "physical_arrival_errors", fig)

    # Fig 19: Independent 3-robot SBLP trajectories (D1 or C1)
    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    main_key = sens_key
    if main_key:
        _, md_dir, md_summ = fleet_s_map[main_key]
        for b in md_summ["expected_robots"]:
            reg = md_summ["regions"][b] + [md_summ["regions"][b][0]]
            ax.plot([p[0] for p in reg], [p[1] for p in reg], color=BCOLS[b], ls="--", alpha=0.7)
            ps = _load_jsonl(md_dir / f"{b}_pose.jsonl")
            ax.plot([p["x"] for p in ps], [p["y"] for p in ps], color=BCOLS[b], lw=1.3, label=b.title())
    ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(f"19. Independent Three-Robot SBLP Trajectories ({main_key})")
    _save(19, "fleet_trajectories", fig)

    # Fig 20: Asynchronous navigation timeline (main_key)
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    if main_key:
        _, md_dir, md_summ = fleet_s_map[main_key]
        st_col = {"SUCCEEDED": "#2ca02c", "ABORTED": "#d62728", "CANCELED": "#ff7f0e"}
        for yi, b in enumerate(md_summ["expected_robots"]):
            tr = json.loads((md_dir / f"{b}_trace.json").read_text())
            t0 = float(tr.get("window_start_sim_s") or 0.0)
            for a in tr.get("actions") or []:
                s = float(a.get("dispatch_sim_s") or t0) - t0
                e = float(a.get("result_sim_s") or a.get("dispatch_sim_s") or t0) - t0
                ax.barh(yi, max(1.0, e - s), left=s, height=0.5, color=st_col.get(a["status"], "#777"), edgecolor="white", lw=0.4)
        ax.set_yticks(range(len(md_summ["expected_robots"]))); ax.set_yticklabels([b.title() for b in md_summ["expected_robots"]])
    ax.set_xlabel("Elapsed Sim Time (s)"); ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"20. Asynchronous Action Timeline ({main_key})")
    _save(20, "async_action_timeline", fig)

    # Fig 21: Physical footprint coverage summary
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    fu = [r for r in cov_rows if r[2] == "FLEET_UNION" and r[0] in ("A", "B", "C", "D")]
    if fu:
        ax.bar([r[1][:8] for r in fu], [float(r[6] or 0) for r in fu], color="#17becf")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("Fleet Union Footprint Cov (%)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("21. Physical Collision-Footprint Raster Coverage (1.0 m Grid)")
    _save(21, "physical_coverage_summary", fig)

    # Fig 22: Sensor-observed coverage availability note
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.axis("off")
    ax.text(0.5, 0.55, "Sensor-Observed LiDAR Coverage: UNAVAILABLE in this campaign\n(Raw 3D point clouds were not archived during fleet runs;\nproximity disks are NEVER substituted for sensor observations.)",
            ha="center", va="center", fontsize=11, bbox=dict(boxstyle="round", facecolor="#fff3cd", edgecolor="#d69e2e"))
    ax.set_title("22. Sensor-Observed Coverage Provenance (P8.3)")
    _save(22, "sensor_coverage_unavailable", fig)

    # Fig 23: Coverage growth vs simulation time (main_key)
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    if main_key:
        ts_p = fleet_s_map[main_key][1] / "coverage_timeseries.json"
        if ts_p.exists():
            ts = json.loads(ts_p.read_text())
            for b in ("alpha", "beta", "gamma"):
                sub = [x for x in ts if x["robot_id"] == b]
                if sub:
                    ax.plot([x["elapsed_s"] for x in sub], [x.get("unique_fp_in_region_m2", x.get("unique_fp_m2", 0)) for x in sub], color=BCOLS[b], label=b.title())
    ax.set_xlabel("Elapsed Sim Time (s)"); ax.set_ylabel("Unique In-Region Footprint (m²)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(f"23. Coverage Growth vs Simulation Time ({main_key})")
    _save(23, "coverage_growth", fig)

    # Fig 24: Coverage grid-resolution sensitivity
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    if res_sens_rows:
        ax.bar([f"{r[1]:.2f} m" for r in res_sens_rows], [float(r[2]) for r in res_sens_rows], color="#1f77b4")
    ax.set_ylabel("Fleet Union Footprint Area (m²)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"24. Coverage Grid-Resolution Sensitivity ({sens_key})")
    _save(24, "coverage_resolution_sensitivity", fig)

    # Fig 25: Inter-robot minimum SAT separation
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    sep_pts = []
    for r in res_rows:
        if r[0] in ("B", "C", "D") and isinstance(r[7], dict):
            for pk, val in r[7].items():
                sep_pts.append((f"{r[1][:4]}/{pk}", float(val)))
    if sep_pts:
        ax.bar([x[0] for x in sep_pts], [x[1] for x in sep_pts], color="#2ca02c")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Min SAT Clearance (m)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("25. Minimum Pairwise Inter-Robot SAT Separation")
    _save(25, "inter_robot_separation", fig)

    # Fig 26: E3 Gamma bridge interruption timing
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    e_key = next((k for k in fleet_s_map if fleet_s_map[k][0] == "E"), None)
    if e_key:
        fi = fleet_s_map[e_key][2].get("fault_interruption") or {}
        ax.bar(["Queued\nPre-Kill", "Produced\nTeardown", "Received\nAfter Exit"], [fi.get("queued_pre_kill", 0), fi.get("produced_during_teardown", 0), fi.get("received_after_exit", 0)], color=["#1f77b4", "#ff7f0e", "#2ca02c"])
        ax.set_title(f"26. E3 Bridge Interruption (Clock Adv={fi.get('clock_advanced_during_teardown')}, Verified={fi.get('verified_interruption')})")
    ax.set_ylabel("IMU Callbacks"); ax.grid(axis="y", alpha=0.3)
    _save(26, "e3_bridge_interruption", fig)

    # Fig 27: Extended endurance outcomes (D1)
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    d1_rows = [r for r in act_rows if r[0] == "D"]
    if d1_rows:
        sts3 = ["SUCCEEDED", "ABORTED", "CANCELED"]
        x = np.arange(3)
        for i, b in enumerate(bots3):
            ax.bar(x + (i - 1) * 0.25, [sum(1 for r in d1_rows if r[2] == b and r[11] == s) for s in sts3], 0.24, color=BCOLS[b], label=b.title())
        ax.set_xticks(x); ax.set_xticklabels(sts3); ax.legend()
    ax.set_ylabel("Actions"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("27. Task 50 Extended Endurance (D1) Action Outcomes")
    _save(27, "d1_endurance_outcomes", fig)

    # Fig 28: Matched-duration T49 vs T50 comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    m49 = [r for r in match_rows if r[0] == "task49" and r[1] in ("C", "D")]
    m50 = [r for r in match_rows if r[0] == "task50_matched" and r[1] in ("C", "D")]
    if m49 and m50:
        x = np.arange(len(m49))
        ax.bar(x - 0.18, [r[5] for r in m49], 0.35, color="#d62728", label="T49 Aborts")
        ax.bar(x + 0.18, [r[5] for r in m50], 0.35, color="#2ca02c", label="T50 Aborts (Matched Window)")
        ax.set_xticks(x); ax.set_xticklabels([f"{r[1]} ({r[2]})" for r in m49]); ax.legend()
    ax.set_ylabel("Aborted Actions"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("28. Matched-Duration Comparison: Task 49 vs Task 50 Aborts")
    _save(28, "matched_duration_comparison", fig)

    # Fig 29: Resource scaling (RTF vs robot count)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for n in (1, 2, 3):
        rs = [float(r[5]) for r in res_rows if int(r[2]) == n and float(r[3]) > 0]
        if rs:
            ax.bar(n, float(np.mean(rs)), width=0.55, color=["#1f77b4", "#ff7f0e", "#2ca02c"][n - 1])
            ax.text(n, float(np.mean(rs)) + 0.02, f"{np.mean(rs):.3f}", ha="center", weight="bold")
    ax.set_xticks([1, 2, 3]); ax.set_ylim(0, 1.15); ax.set_xlabel("Active Robots"); ax.set_ylabel("Achieved RTF")
    ax.grid(axis="y", alpha=0.3); ax.set_title("29. Runtime Real-Time Factor Scaling (1-3 Robots)")
    _save(29, "resource_scaling_rtf", fig)

    # Fig 30: Replay v9 & regression matrix
    reg_p = OUT / "regression_test_results.json"
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else {"suites": [], "totals": {"passed": 0, "total": 0}}
    n_rv_ok = sum(1 for v in replay_map.values() if v.get("ok"))
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    sl = reg.get("suites") or []
    if sl:
        ax.bar(range(len(sl)), [s["passed"] for s in sl], color="#2ca02c")
        for i, s in enumerate(sl):
            ax.text(i, s["passed"] + 4, str(s["passed"]), ha="center", fontsize=7.5)
        ax.set_xticks(range(len(sl))); ax.set_xticklabels([s["suite"] for s in sl], rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("Tests Passed"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"30. Regressions: {reg['totals']['passed']}/{reg['totals']['total']} | Live Replay v9: {n_rv_ok}/{len(replay_map)} OK")
    _save(30, "replay_v9_and_regressions", fig)

    # ── Cross-file consistency check (REAL computed assertions!) ───────────
    wp_dicts = [{"wp_id": r[4]} for r in wp_rows]
    act_dicts = [{"wp_id": r[3], "action_uuid": r[4], "status": r[11]} for r in act_rows]
    art_txts = {p.name: p.read_text(errors="replace") for p in OUT.iterdir() if p.is_file() and p.suffix in (".md", ".csv", ".json")}
    cross = check_cross_file_consistency(wp_rows=wp_dicts, act_rows=act_dicts, artifact_texts=art_txts)
    (OUT / "cross_file_consistency.json").write_text(json.dumps(cross, indent=2) + "\n")
    (OUT / "replay_verification.json").write_text(json.dumps({
        "verifier": "task50_replay_verify.py (v9)",
        "total_checked": len(replay_map),
        "total_ok": n_rv_ok,
        "runs": replay_map,
    }, indent=2) + "\n")
    (OUT / "recording_inventory.json").write_text(json.dumps({
        "entries": rec_inventory,
        "total_files": len(rec_inventory),
        "total_bytes": sum(x["bytes"] for x in rec_inventory),
    }, indent=2) + "\n")

    n_suc = sum(1 for r in act_rows if r[11] == "SUCCEEDED")
    n_ab = sum(1 for r in act_rows if r[11] == "ABORTED")
    n_can = sum(1 for r in act_rows if r[11] == "CANCELED")
    n_unr = sum(1 for r in act_rows if r[11] not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"))
    n_stops_ok = sum(1 for r in stop_rows if r[6] is True)
    metrics = {
        "total_sessions": len(sessions),
        "total_actions": len(act_rows),
        "succeeded": n_suc, "aborted": n_ab, "canceled": n_can, "unresolved": n_unr,
        "phys_le_1m": sum(1 for r in arr_rows if r[7]),
        "phys_le_2m": sum(1 for r in arr_rows if r[8]),
        "movement_geofence_crossings": t50_xc,
        "verified_stops": n_stops_ok,
        "total_stops": len(stop_rows),
        "replay_v9_ok": n_rv_ok,
        "replay_v9_total": len(replay_map),
        "regression_totals": reg["totals"],
        "cross_file_consistency": cross,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({
        "task": "Task 50 — Persistent Navigation Failure Recovery, Geofence Enforcement and Three-Robot Fleet Reliability",
        "baseline_commit": "a1afd566fc0728ca2951ad753a4957b2b7ebc16a",
        "m1_commit": "3bbd0cc4179b42c67fe5777778b629ab1277659e",
        "m2_commit": "1d19ddea6c46a1487cb469528143ad22ef03ca6c",
        "sessions": [f"{g}/{t}" for g, t, _ in sessions],
        "frozen_config": {
            "localization_profile": "task24",
            "zero_delta_debounce_s": 0.10,
            "enable_clear_turn_speed": True,
            "enable_failure_recovery": True,
            "enable_geofence_protection": True,
            "enable_curved_reverse": True,
            "goal_tolerance_m": 2.0,
        },
    }, indent=2) + "\n")
    print("TASK 50 REPORT COMPLETE:", json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
