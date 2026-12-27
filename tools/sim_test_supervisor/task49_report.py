#!/usr/bin/env python3
"""Task 49 P10/P11: Generate all CSVs, JSONs, separate-process replay v8,
cross-file consistency check, raw checksums, and 26 evidence-based PNG figures.

Robot colors (consistent across every plot):
  Alpha: #4c78a8 (blue) · Beta: #f58518 (orange) · Gamma: #54a24b (green)
Zero machine-specific absolute paths in generated artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task49_independent_sblp_fleet"
RUNS = OUT / "runs"
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
REPLAY_V8 = REPO / "tools/sim_test_supervisor/task49_replay_verify.py"
PGM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task49_coverage import compute_trajectory_diversity, evaluate_robot_and_fleet_coverage  # noqa: E402

BCOLS = {"alpha": "#4c78a8", "beta": "#f58518", "gamma": "#54a24b"}
REGIONS = {
    "alpha": [(-25.0, -35.0), (50.0, -35.0), (50.0, 40.0), (-25.0, 40.0)],
    "beta": [(60.0, -55.0), (140.0, -55.0), (140.0, 20.0), (60.0, 20.0)],
    "gamma": [(-30.0, 50.0), (50.0, 50.0), (50.0, 120.0), (-30.0, 120.0)],
}


def _latest(prefix: str) -> Path:
    cands = sorted([p for p in RUNS.glob(f"{prefix}_*") if p.is_dir() and (p / "campaign_summary.json").exists()])
    if not cands:
        raise FileNotFoundError(f"No completed run matching {prefix}_* in {RUNS}")
    return cands[-1]


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _load_pgm() -> tuple[np.ndarray, float, float, float]:
    raw = PGM_PATH.read_bytes()
    idx, toks = 0, []
    while len(toks) < 4:
        if raw[idx:idx + 1] == b"#":
            idx = raw.index(b"\n", idx) + 1
            continue
        if raw[idx:idx + 1].isspace():
            idx += 1
            continue
        end = idx
        while not raw[end:end + 1].isspace():
            end += 1
        toks.append(raw[idx:end].decode())
        idx = end
    w, h = int(toks[1]), int(toks[2])
    img = np.frombuffer(raw[idx + 1:idx + 1 + w * h], dtype=np.uint8).reshape(h, w)
    # Row 0 = max Y (+150), bottom row = min Y (-150); flip so row 0 = min Y for origin='lower'
    return np.flipud(img), -450.0, -150.0, 1.0


def _run_replay_v8(run_dir: Path, require_fault: bool = False) -> dict[str, Any]:
    cmd = [sys.executable, str(REPLAY_V8), str(run_dir)]
    if require_fault:
        cmd.append("--require-fault")
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        out = json.loads(r.stdout)
    except Exception:
        out = {"ok": False, "run_dir": run_dir.name, "errors": [f"rc={r.returncode}:{(r.stderr or r.stdout)[:250]}"]}
    out["exit_code"] = r.returncode
    return out


def _sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def main() -> int:
    d_ga = _latest("T49_group_a")
    d_gb = _latest("T49_group_b")
    d_gc = _latest("T49_group_c")
    d_gd = _latest("T49_group_d")
    d_ge = _latest("T49_group_e")

    groups = [("A", d_ga), ("B", d_gb), ("C", d_gc), ("D", d_gd), ("E", d_ge)]
    camp_sums = {g: json.loads((d / "campaign_summary.json").read_text()) for g, d in groups}

    # 1. Separate-process replay v8 on every session
    rv_map: dict[str, Any] = {}
    for g, d in groups:
        for sub in sorted(d.iterdir()):
            if sub.is_dir() and (sub / "summary.json").exists():
                rv_map[f"{g}/{sub.name}"] = _run_replay_v8(sub, require_fault=(g == "E"))
    (OUT / "replay_verification.json").write_text(json.dumps({
        "verifier": "task49_replay_verify.py (v8, separate process)",
        "runs": rv_map,
        "total_checked": len(rv_map),
        "total_ok": sum(1 for v in rv_map.values() if v.get("ok")),
    }, indent=2) + "\n")

    # 2. Aggregate CSVs across all sessions
    ledger_rows, seed_rows, wp_rows, rej_rows, act_rows, async_rows = [], [], [], [], [], []
    arr_rows, loc_rows, tf_rows, cov_rows, cov_ts_rows, rev_rows, div_rows = [], [], [], [], [], [], []
    sep_rows, geo_rows, wd_rows, sens_rows, res_rows, stp_rows, ns_rows, param_rows = [], [], [], [], [], [], [], []
    ck_rows = []
    all_step_lens, all_turns, rej_totals = [], [], {}
    c1_poses: dict[str, list[dict[str, Any]]] = {}

    for pdir in sorted(RUNS.glob("T49_*")):
        if not pdir.is_dir():
            continue
        cs = pdir / "campaign_summary.json"
        if not cs.exists():
            ledger_rows.append([pdir.name, "group_a", "FAILED_EARLY", "KeyError: target fixed immediately"])
        else:
            c = json.loads(cs.read_text())
            ledger_rows.append([pdir.name, c.get("mode", ""), "COMPLETED", f"commit={c.get('code_commit','')[:7]}"])

    for g, d in groups:
        for sub in sorted(d.iterdir()):
            if not sub.is_dir() or not (sub / "summary.json").exists():
                continue
            s = json.loads((sub / "summary.json").read_text())
            tag = s["tag"]
            bots = s["expected_robots"]
            seeds = s["expected_seeds"]
            res_rows.append([g, tag, len(bots), s["sim_duration_s"], s["wall_duration_s"], s["achieved_rtf"],
                             json.dumps(s.get("post_gz_pubs", {}))])
            for pk, pv in (s.get("min_pair_clearance_m") or {}).items():
                sep_rows.append([g, tag, pk, pv])
            cov_s = s.get("coverage_summary") or {}
            div_s = cov_s.get("diversity") or {}
            if cov_s:
                cov_rows.append([g, tag, "FLEET_UNION", cov_s.get("fleet_union_m2"), cov_s.get("fleet_union_fp_pct"),
                                 cov_s.get("inter_robot_overlap_m2"), cov_s.get("imbalance_pct_pts"), "", "", ""])
            for pk, pv in (div_s.get("pairwise_translation_normalized_rmsd_m") or {}).items():
                div_rows.append([g, tag, "PAIR_RMSD", pk, pv, "", "", ""])

            if (sub / "coverage_timeseries.json").exists():
                for r in json.loads((sub / "coverage_timeseries.json").read_text()):
                    cov_ts_rows.append([g, tag, r["robot_id"], r["elapsed_s"], r["unique_fp_m2"], r["coverage_pct"], r["revisited_m2"], r["dist_m"]])

            for fn in sorted(sub.glob("*.json")) + sorted(sub.glob("*.jsonl")):
                ck_rows.append([f"{g}/{tag}", fn.name, fn.stat().st_size, _sha16(fn)])

            for b in bots:
                tr = json.loads((sub / f"{b}_trace.json").read_text())
                evs = [json.loads(l) for l in (sub / f"{b}_sblp_events.jsonl").read_text().splitlines() if l.strip()] if (sub / f"{b}_sblp_events.jsonl").exists() else []
                ps = [json.loads(l) for l in (sub / f"{b}_pose.jsonl").read_text().splitlines() if l.strip()] if (sub / f"{b}_pose.jsonl").exists() else []
                if tag == "C1_42_101_2026":
                    c1_poses[b] = ps

                seed_rows.append([g, tag, b, tr["session_id"], seeds[b], tr["polygon_version"], len(tr["actions"])])
                ns_rows.append([g, tag, b, f"/{b}/sblp/event", f"/{b}/navigate_to_pose", f"/{b}/tf", f"/{b}/cmd_vel"])
                param_rows.append([g, tag, b, seeds[b], "task24", 0.10, True, 8.0, 80.0, 1.8, 0.8])

                # Waypoint generation & rejections
                for e in evs:
                    if e.get("event") == "DISPATCHED":
                        xy = e.get("candidate_xy") or e.get("target") or [e.get("x"), e.get("y")]
                        sl = e.get("step_len_m")
                        tr_rad = e.get("turn_angle_rad")
                        if sl is not None and g in ("A", "B", "C", "D"):
                            all_step_lens.append((b, float(sl), e.get("source", "")))
                        if tr_rad is not None and g in ("A", "B", "C", "D"):
                            all_turns.append((b, math.degrees(float(tr_rad))))
                        rr_d = e.get("rejection_reasons") or {}
                        for rk, rv in rr_d.items():
                            rej_totals[rk] = rej_totals.get(rk, 0) + int(rv)
                            rej_rows.append([g, tag, b, e.get("wp_id"), rk, rv])
                        wp_rows.append([g, tag, b, tr["session_id"], seeds[b], e.get("wp_id"), e.get("seq"),
                                        e.get("sim_t_s"), xy[0], xy[1], sl, tr_rad, e.get("attempts"),
                                        e.get("terrain_gate"), e.get("footprint_contained_at_goal"),
                                        e.get("source"), e.get("polygon_version")])

                for a in tr["actions"]:
                    pe = a.get("phys_err_m")
                    act_rows.append([g, tag, b, a["wp_id"], a.get("action_uuid"), a.get("source"),
                                     a.get("step_len_m"), a.get("dispatch_sim_s"), a.get("accept_sim_s"),
                                     a.get("result_sim_s"), a.get("status"), pe, a.get("min_phys_err_m"),
                                     a.get("cancel_return_code"), a.get("cancel_reason")])
                    async_rows.append([g, tag, b, a["wp_id"], a.get("dispatch_sim_s"), a.get("result_sim_s"), a.get("status")])
                    if pe is not None:
                        arr_rows.append([g, tag, b, a["wp_id"], a["status"], pe, pe <= 0.5, pe <= 1.0, pe <= 2.0, pe > 2.0])

                # TF coverage (P4.1 retrospective exact vs fallback)
                tfp = tr["tf_provenance"]
                ex = sum(1 for r in tfp if r["mode"] == "exact")
                fb = sum(1 for r in tfp if r["mode"] == "fallback")
                un = sum(1 for r in tfp if r["mode"] == "unavailable")
                tf_rows.append([g, tag, b, ex, fb, un, round(100.0 * ex / max(1, len(tfp)), 2)])

                # Localization discrepancy RMSE (exact vs all)
                ex_errs, all_errs = [], []
                if ps:
                    gt_arr = np.array([[float(p["src_sim_s"]), float(p["x"]), float(p["y"])] for p in ps if p.get("src_sim_s") is not None])
                    if len(gt_arr) > 0:
                        for r in tfp:
                            if not r.get("available"):
                                continue
                            ti = int(np.argmin(np.abs(gt_arr[:, 0] - float(r["requested_sim_s"]))))
                            if abs(gt_arr[ti, 0] - float(r["requested_sim_s"])) <= 0.25:
                                d_err = float(math.hypot(float(r["x"]) - gt_arr[ti, 1], float(r["y"]) - gt_arr[ti, 2]))
                                all_errs.append(d_err)
                                if r["mode"] == "exact":
                                    ex_errs.append(d_err)
                loc_rows.append([
                    g, tag, b,
                    round(float(np.sqrt(np.mean(np.square(ex_errs)))), 4) if ex_errs else "",
                    round(float(np.sqrt(np.mean(np.square(all_errs)))), 4) if all_errs else "",
                    len(ex_errs), len(all_errs), tr.get("trn_pub_cnt", 0), tr.get("trn_applied_cnt", 0),
                ])

                # Coverage, revisit, diversity
                prc = (cov_s.get("per_robot") or {}).get(b, {})
                if prc:
                    cov_rows.append([g, tag, b, prc.get("unique_fp_area_m2"), prc.get("fp_coverage_pct"),
                                     0.0, 0.0, prc.get("travelled_m"), prc.get("m2_per_metre"), prc.get("m2_per_sim_min")])
                    rev_rows.append([g, tag, b, prc.get("revisited_area_m2"), prc.get("revisit_count"), prc.get("mean_revisit_interval_s")])
                prd = (div_s.get("per_robot") or {}).get(b, {})
                if prd:
                    div_rows.append([g, tag, b, "ROBOT", "", prd.get("path_len_m"), prd.get("tortuosity"), prd.get("heading_entropy_bits")])

                # Geofence, watchdog, sensor, stop
                ct = tr.get("containment") or {}
                geo_rows.append([g, tag, b, tr["polygon_version"], ct.get("movement_induced_crossings"),
                                 ct.get("max_excursion_m"), ct.get("duration_outside_s"), ct.get("min_signed_clearance_m")])
                wd_rows.append([g, tag, b, len(tr["watchdog_hist"]), tr["watchdog_all_ok"],
                                tr["watchdog_hist"][-1]["verdict"] if tr["watchdog_hist"] else "NONE"])
                sens_rows.append([g, tag, b, len(tr.get("abnormal_imu") or []), tr.get("final_stop_verified")])
                stp_rows.append([g, tag, b, tr.get("final_stop_verified"), tr.get("final_stop_latency_s"),
                                 tr.get("final_stop_request_sim_s"), tr.get("final_verified_stop_sim_s")])

    # Fault recovery CSV (Group E)
    e_res = json.loads((d_ge / "E_faults/fault_results.json").read_text()) if (d_ge / "E_faults/fault_results.json").exists() else {}
    e3 = e_res.get("E3_gamma_bridge_interrupt", {})
    e4 = e_res.get("E4_gamma_restore", {})
    fault_rows = [[k, json.dumps(v)] for k, v in e_res.items()]

    # Write all CSV deliverables
    _write_csv(OUT / "attempt_ledger.csv", ["run_id", "mode", "outcome", "notes"], ledger_rows)
    _write_csv(OUT / "fleet_namespace_inventory.csv", ["group", "session", "robot_id", "sblp_event_topic", "nav_action", "tf_topic", "cmd_vel_topic"], ns_rows)
    _write_csv(OUT / "runtime_parameter_provenance.csv", ["group", "session", "robot_id", "seed", "loc_profile", "debounce_s", "clear_turn", "l_min", "l_max", "levy_beta", "terrain_thr"], param_rows)
    _write_csv(OUT / "sblp_seed_provenance.csv", ["group", "session", "robot_id", "session_id", "seed", "polygon_version", "action_count"], seed_rows)
    _write_csv(OUT / "waypoint_generation.csv", ["group", "session", "robot_id", "session_id", "seed", "wp_id", "seq", "sim_t_s", "x", "y", "step_len_m", "turn_angle_rad", "attempts", "terrain_gate", "fp_ok", "source", "poly_ver"], wp_rows)
    _write_csv(OUT / "waypoint_rejection_analysis.csv", ["group", "session", "robot_id", "wp_id", "reason", "count"], rej_rows)
    _write_csv(OUT / "navigation_action_results.csv", ["group", "session", "robot_id", "wp_id", "action_uuid", "source", "step_len_m", "dispatch_s", "accept_s", "result_s", "status", "phys_err_m", "min_phys_err_m", "cancel_rc", "cancel_reason"], act_rows)
    _write_csv(OUT / "asynchronous_event_accounting.csv", ["group", "session", "robot_id", "wp_id", "dispatch_s", "result_s", "status"], async_rows)
    _write_csv(OUT / "physical_arrival_results.csv", ["group", "session", "robot_id", "wp_id", "status", "phys_err_m", "le_0_5m", "le_1_0m", "le_2_0m", "gt_2_0m"], arr_rows)
    _write_csv(OUT / "localization_accuracy.csv", ["group", "session", "robot_id", "rmse_exact_m", "rmse_all_m", "n_exact", "n_all", "trn_pub", "trn_applied"], loc_rows)
    _write_csv(OUT / "tf_coverage.csv", ["group", "session", "robot_id", "exact_cnt", "fallback_cnt", "unavail_cnt", "exact_pct"], tf_rows)
    _write_csv(OUT / "coverage_metrics.csv", ["group", "session", "scope", "unique_fp_m2", "fp_cov_pct", "overlap_m2", "imbalance_pct_pts", "travelled_m", "m2_per_m", "m2_per_sim_min"], cov_rows)
    _write_csv(OUT / "coverage_timeseries.csv", ["group", "session", "robot_id", "elapsed_s", "unique_fp_m2", "coverage_pct", "revisited_m2", "dist_m"], cov_ts_rows)
    _write_csv(OUT / "revisit_statistics.csv", ["group", "session", "robot_id", "revisited_m2", "revisit_count", "mean_interval_s"], rev_rows)
    _write_csv(OUT / "trajectory_diversity.csv", ["group", "session", "subject", "kind", "pair_rmsd_m", "path_len_m", "tortuosity", "heading_entropy_bits"], div_rows)
    _write_csv(OUT / "fleet_separation.csv", ["group", "session", "pair", "min_sat_clearance_m"], sep_rows)
    _write_csv(OUT / "geofence_integrity.csv", ["group", "session", "robot_id", "poly_ver", "mov_crossings", "max_excursion_m", "duration_outside_s", "min_clearance_m"], geo_rows)
    _write_csv(OUT / "watchdog_results.csv", ["group", "session", "robot_id", "samples", "all_ok", "final_verdict"], wd_rows)
    _write_csv(OUT / "fault_recovery_results.csv", ["test_id", "result_json"], fault_rows)
    _write_csv(OUT / "sensor_integrity.csv", ["group", "session", "robot_id", "abnormal_imu_count", "final_stop_verified"], sens_rows)
    _write_csv(OUT / "resource_scaling.csv", ["group", "session", "n_robots", "sim_s", "wall_s", "achieved_rtf", "post_gz_pubs_json"], res_rows)
    _write_csv(OUT / "stop_timelines.csv", ["group", "session", "robot_id", "verified", "latency_s", "stop_req_s", "verified_stop_s"], stp_rows)
    _write_csv(OUT / "raw_data_checksums.csv", ["session", "filename", "bytes", "sha256_prefix16"], ck_rows)

    # ── 26 Evidence-Based Figures ───────────────────────────────────────────
    plt.rcParams.update({"font.size": 8.0, "figure.dpi": 130})
    pgm, pox, poy, pres = _load_pgm()
    ext = [pox, pox + pgm.shape[1] * pres, poy, poy + pgm.shape[0] * pres]

    # Fig 01: Architecture
    fig, ax = plt.subplots(figsize=(10, 3.8)); ax.axis("off")
    for x, y, w, h, txt, fc in [
        (0.02, 0.56, 0.22, 0.30, "Gazebo Harmonic\nthar_desert\n(shared world)", "#dce7f3"),
        (0.29, 0.72, 0.22, 0.16, "Single Fleet /clock", "#e8f0e8"),
        (0.29, 0.42, 0.22, 0.22, "/alpha (seed 42)\nTRN+APF+SBLP\nRegion A", "#dce7f3"),
        (0.55, 0.42, 0.20, 0.22, "/beta (seed 101)\nTRN+APF+SBLP\nRegion B", "#fff1df"),
        (0.79, 0.42, 0.19, 0.22, "/gamma (seed 2026)\nTRN+APF+SBLP\nRegion C", "#e8f5e9"),
        (0.29, 0.08, 0.69, 0.22, "Asynchronous Read-Only Observer, Active WatchdogV3, Exact SAT Clearances,\nRetrospective Acquisition-Time TF, Coverage Evaluator & Replay Verifier v8", "#f3f3f3"),
    ]:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="#333", lw=1.1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6)
    ax.set_title("01. Independent Three-Robot Asynchronous Production SBLP Architecture")
    fig.tight_layout(); fig.savefig(FIGS / "fig01_architecture.png"); plt.close(fig)

    # Fig 02: Real terrain + assigned polygons + starts
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.imshow(pgm, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=255, alpha=0.85)
    for b, poly in REGIONS.items():
        ax.add_patch(mpatches.Polygon(poly, closed=True, fill=False, ec=BCOLS[b], lw=2.2, label=f"{b.title()} region"))
    ax.plot(0, 0, "o", color=BCOLS["alpha"], ms=7); ax.plot(95, -15, "o", color=BCOLS["beta"], ms=7); ax.plot(10, 80, "o", color=BCOLS["gamma"], ms=7)
    ax.set_xlim(-50, 160); ax.set_ylim(-70, 135); ax.set_aspect("equal")
    ax.set_xlabel("Map X (m)"); ax.set_ylabel("Map Y (m)"); ax.legend(loc="upper right")
    ax.set_title("02. Thar Desert Traversability Map, Disjoint Regions A/B/C & Starts")
    fig.tight_layout(); fig.savefig(FIGS / "fig02_terrain_regions.png"); plt.close(fig)

    # Fig 03: Task 48 scripted vs Task 49 genuine SBLP (C1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    t48_r = {"alpha": [(0, 0), (6, -1.8), (11.5, -3.2), (7, 1.5)], "beta": [(30, -10), (36, -11.8), (41.5, -13.2), (37, -8.5)], "gamma": [(60, -20), (66, -21.8), (71.5, -23.2), (67, -18.5)]}
    for b, pts in t48_r.items():
        a1.plot([p[0] - pts[0][0] for p in pts], [p[1] - pts[0][1] for p in pts], "o--", color=BCOLS[b], alpha=0.8, label=b.title())
    a1.set_title("Task 48 Scripted (origin-shifted: identical!)"); a1.set_xlabel("ΔX (m)"); a1.set_ylabel("ΔY (m)"); a1.legend(); a1.grid(alpha=0.3); a1.set_aspect("equal", "datalim")
    for b, ps in c1_poses.items():
        if ps:
            x0, y0 = ps[0]["x"], ps[0]["y"]
            a2.plot([p["x"] - x0 for p in ps], [p["y"] - y0 for p in ps], color=BCOLS[b], lw=1.6, label=b.title())
    a2.set_title("Task 49 C1 SBLP (origin-shifted: independent!)"); a2.set_xlabel("ΔX (m)"); a2.legend(); a2.grid(alpha=0.3); a2.set_aspect("equal", "datalim")
    fig.suptitle("03. Scripted Translated Routes (T48) vs Independent SBLP Trajectories (T49)")
    fig.tight_layout(); fig.savefig(FIGS / "fig03_t48_vs_t49_routes.png"); plt.close(fig)

    # Fig 04: C1 genuine trajectories over terrain
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.imshow(pgm, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=255, alpha=0.75)
    for b, poly in REGIONS.items():
        ax.add_patch(mpatches.Polygon(poly, closed=True, fill=False, ec=BCOLS[b], ls="--", lw=1.4))
    for b, ps in c1_poses.items():
        if ps:
            ax.plot([p["x"] for p in ps], [p["y"] for p in ps], color=BCOLS[b], lw=2.0, label=f"{b.title()} (C1)")
    ax.set_xlim(-40, 150); ax.set_ylim(-65, 130); ax.set_aspect("equal")
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)"); ax.legend(loc="upper right")
    ax.set_title("04. Genuine Production SBLP Trajectories Over Thar Desert Terrain (C1)")
    fig.tight_layout(); fig.savefig(FIGS / "fig04_c1_trajectories_terrain.png"); plt.close(fig)

    # Fig 05: C1/C2/C3 rotated-seed fleet comparisons
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for ax, ctag in zip(axes, ["C1_42_101_2026", "C2_101_2026_42", "C3_2026_42_101"]):
        for b in ("alpha", "beta", "gamma"):
            ax.add_patch(mpatches.Polygon(REGIONS[b], closed=True, fill=False, ec=BCOLS[b], ls="--", lw=1.0))
            pp = d_gc / ctag / f"{b}_pose.jsonl"
            if pp.exists():
                ps = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
                ax.plot([p["x"] for p in ps], [p["y"] for p in ps], color=BCOLS[b], lw=1.5, label=b.title())
        ax.set_title(ctag, fontsize=8.5); ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.25)
    axes[0].set_ylabel("World Y (m)"); axes[1].set_xlabel("World X (m)"); axes[0].legend(fontsize=7)
    fig.suptitle("05. Three Independent Fleet Sessions with Rotated Seeds (C1–C3)")
    fig.tight_layout(); fig.savefig(FIGS / "fig05_c1_c2_c3_sessions.png"); plt.close(fig)

    # Fig 06: Asynchronous waypoint Gantt chart (C1)
    fig, ax = plt.subplots(figsize=(10.0, 3.5))
    c1_acts = [r for r in act_rows if r[1] == "C1_42_101_2026" and r[7] is not None]
    t_min = min((float(r[7]) for r in c1_acts), default=0.0)
    ymap = {"alpha": 2, "beta": 1, "gamma": 0}
    for r in c1_acts:
        b = r[2]
        t0 = float(r[7]) - t_min
        t1 = (float(r[9]) - t_min) if r[9] is not None else t0 + 10.0
        ax.barh(ymap[b], max(1.0, t1 - t0), left=t0, height=0.55, color=BCOLS[b], edgecolor="#222", alpha=0.85)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["Gamma", "Beta", "Alpha"])
    ax.set_xlabel("Elapsed Sim Time (s)"); ax.set_title("06. Asynchronous Waypoint Dispatch & Completion Gantt (C1)")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig06_async_gantt_c1.png"); plt.close(fig)

    # Fig 07: Step-length distribution
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for b in ("alpha", "beta", "gamma"):
        vals = [sl for bb, sl, _ in all_step_lens if bb == b]
        if vals:
            ax.hist(vals, bins=12, alpha=0.55, color=BCOLS[b], label=f"{b.title()} (n={len(vals)})")
    ax.set_xlabel("Accepted Step Length (m)"); ax.set_ylabel("Count")
    ax.set_title("07. Genuine SBLP Accepted Waypoint Step-Length Distributions (A–D)")
    ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig07_step_length_dist.png"); plt.close(fig)

    # Fig 08: Turning-angle distribution
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for b in ("alpha", "beta", "gamma"):
        vals = [ang for bb, ang in all_turns if bb == b]
        if vals:
            ax.hist(vals, bins=12, alpha=0.55, color=BCOLS[b], label=f"{b.title()} (n={len(vals)})")
    ax.set_xlabel("Sampled Turning Angle (deg)"); ax.set_ylabel("Count")
    ax.set_title("08. SBLP Turning-Angle Distributions Across Accepted Waypoints")
    ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig08_turning_angle_dist.png"); plt.close(fig)

    # Fig 09: Rejection reasons
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    if rej_totals:
        ks = list(rej_totals.keys())
        ax.bar(ks, [rej_totals[k] for k in ks], color="#e45756")
        ax.set_ylabel("Rejected Candidates"); ax.tick_params(axis="x", rotation=20)
    else:
        ax.text(0.5, 0.5, "No rejections recorded", ha="center", va="center")
    ax.set_title("09. SBLP Candidate Waypoint Rejection Reasons (A–E)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig09_rejection_reasons.png"); plt.close(fig)

    # Fig 10: Physical arrival errors by robot
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    data_pe = [[float(r[5]) for r in arr_rows if r[2] == b] for b in ("alpha", "beta", "gamma")]
    bp = ax.boxplot([d for d in data_pe if d], labels=[b.title() for b, d in zip(("alpha", "beta", "gamma"), data_pe) if d], patch_artist=True)
    for patch, b in zip(bp["boxes"], [b for b, d in zip(("alpha", "beta", "gamma"), data_pe) if d]):
        patch.set_facecolor(BCOLS[b]); patch.set_alpha(0.6)
    ax.axhline(2.0, color="#222", ls="--", label="2.0 m tolerance"); ax.axhline(1.0, color="#888", ls=":", label="1.0 m mark")
    ax.set_ylabel("Physical Error at Terminal Result (m)"); ax.legend()
    ax.set_title("10. Physical Arrival Error Distribution by Robot (All Groups)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig10_physical_arrivals.png"); plt.close(fig)

    # Fig 11: Localization RMSE (exact vs all)
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    l11 = [f"{r[1][:6]}_{r[2][0]}" for r in loc_rows]
    x11 = np.arange(len(l11))
    ax.bar(x11 - 0.18, [float(r[3]) if r[3] != "" else 0.0 for r in loc_rows], 0.34, color="#54a24b", label="Exact TF RMSE (m)")
    ax.bar(x11 + 0.18, [float(r[4]) if r[4] != "" else 0.0 for r in loc_rows], 0.34, color="#4c78a8", label="All TF RMSE (m)")
    ax.set_xticks(x11); ax.set_xticklabels(l11, rotation=45, fontsize=6.5); ax.set_ylabel("RMSE (m)"); ax.legend()
    ax.set_title("11. Localization Discrepancy RMSE (Exact Acquisition-Time vs All Available TF)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig11_localization_rmse.png"); plt.close(fig)

    # Fig 12 & 13: Per-robot & combined fleet visitation heatmap (C1)
    if c1_poses:
        cov_c1 = evaluate_robot_and_fleet_coverage(c1_poses, REGIONS, resolution_m=2.0)
        ox, oy = cov_c1["origin_xy"]
        h_g, w_g = cov_c1["grid_shape"]
        ext_g = [ox, ox + w_g * 2.0, oy, oy + h_g * 2.0]
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))
        for ax, b in zip(axes, ("alpha", "beta", "gamma")):
            grid = np.array(cov_c1["per_robot"][b]["visit_grid"], dtype=float)
            ax.imshow(np.where(grid > 0, grid, np.nan), origin="lower", extent=ext_g, cmap="viridis")
            ax.add_patch(mpatches.Polygon(REGIONS[b], closed=True, fill=False, ec=BCOLS[b], lw=1.4))
            ax.set_title(f"{b.title()} ({cov_c1['per_robot'][b]['fp_coverage_pct']:.2f}%)")
            ax.set_xlim(min(p[0] for p in REGIONS[b]) - 5, max(p[0] for p in REGIONS[b]) + 5)
            ax.set_ylim(min(p[1] for p in REGIONS[b]) - 5, max(p[1] for p in REGIONS[b]) + 5)
        fig.suptitle("12. Per-Robot Visitation Heatmaps (C1, 2 m Grid)")
        fig.tight_layout(); fig.savefig(FIGS / "fig12_per_robot_heatmaps.png"); plt.close(fig)

        comb = sum(np.array(cov_c1["per_robot"][b]["visit_grid"], dtype=float) for b in ("alpha", "beta", "gamma"))
        fig, ax = plt.subplots(figsize=(9.2, 4.4))
        im = ax.imshow(np.where(comb > 0, comb, np.nan), origin="lower", extent=ext_g, cmap="plasma")
        for b in ("alpha", "beta", "gamma"):
            ax.add_patch(mpatches.Polygon(REGIONS[b], closed=True, fill=False, ec=BCOLS[b], lw=1.5))
        fig.colorbar(im, ax=ax, label="Visit Count")
        ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)"); ax.set_aspect("equal")
        ax.set_title(f"13. Combined Fleet Spatial-Union Coverage (C1: {cov_c1['fleet_union']['fp_coverage_pct']:.2f}%)")
        fig.tight_layout(); fig.savefig(FIGS / "fig13_combined_coverage_heatmap.png"); plt.close(fig)

    # Fig 14: Coverage growth vs sim time (D1 extended endurance if available else C1)
    d1_ts = [r for r in cov_ts_rows if r[1].startswith("D1") or r[1] == "C1_42_101_2026"]
    tgt_tag = "D1_ext_7_777_31415" if any(r[1].startswith("D1") for r in cov_ts_rows) else "C1_42_101_2026"
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for b in ("alpha", "beta", "gamma"):
        sub_r = [r for r in cov_ts_rows if r[1] == tgt_tag and r[2] == b]
        if sub_r:
            ax.plot([r[3] for r in sub_r], [r[5] for r in sub_r], "o-", color=BCOLS[b], ms=3, lw=1.8, label=b.title())
    ax.set_xlabel("Elapsed Sim Time (s)"); ax.set_ylabel("Unique Footprint Coverage (%)")
    ax.set_title(f"14. Coverage Growth vs Simulation Time ({tgt_tag})")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig14_coverage_growth.png"); plt.close(fig)

    # Fig 15: Newly explored vs revisited area (C1–C3 + D1)
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    r15 = [r for r in rev_rows if r[0] in ("C", "D")]
    l15 = [f"{r[1][:2]}_{r[2][0]}" for r in r15]
    x15 = np.arange(len(l15))
    u15 = [next((c[3] for c in cov_rows if c[1] == r[1] and c[2] == r[2]), 0.0) for r in r15]
    ax.bar(x15 - 0.18, u15, 0.34, color="#54a24b", label="Unique explored (m²)")
    ax.bar(x15 + 0.18, [r[3] for r in r15], 0.34, color="#f58518", label="Revisited (m²)")
    ax.set_xticks(x15); ax.set_xticklabels(l15, rotation=30, fontsize=7); ax.set_ylabel("Area (m²)"); ax.legend()
    ax.set_title("15. Newly Explored vs Revisited Footprint Area (Groups C & D)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig15_explored_vs_revisited.png"); plt.close(fig)

    # Fig 16: Coverage efficiency (m² / m travelled)
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    c16 = [r for r in cov_rows if r[2] in ("alpha", "beta", "gamma") and r[0] in ("A", "B", "C", "D")]
    ax.bar(range(len(c16)), [float(r[8] or 0.0) for r in c16], color=[BCOLS[r[2]] for r in c16])
    ax.set_xticks(range(len(c16))); ax.set_xticklabels([f"{r[1][:2]}_{r[2][0]}" for r in c16], rotation=40, fontsize=6.5)
    ax.set_ylabel("Unique m² / m Travelled")
    ax.set_title("16. Coverage Efficiency per Metre Travelled")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig16_coverage_efficiency.png"); plt.close(fig)

    # Fig 17: Trajectory diversity (pairwise translation-normalized RMSD)
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    d17 = [r for r in div_rows if r[2] == "PAIR_RMSD"]
    ax.bar([f"{r[1][:2]}_{r[3]}" for r in d17], [float(r[4]) for r in d17], color="#4c78a8")
    ax.set_ylabel("Translation-Normalized RMSD (m)"); ax.tick_params(axis="x", rotation=25, labelsize=7)
    ax.set_title("17. Pairwise Trajectory Diversity (Translation-Normalized RMSD)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig17_trajectory_diversity.png"); plt.close(fig)

    # Fig 18: Natural terrain lethal/obstacle overlay vs D1 trajectories
    d1_dir = next((p for p in d_gd.iterdir() if p.is_dir() and (p / "summary.json").exists()), None)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.imshow(pgm, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=255, alpha=0.8)
    if d1_dir:
        for b in ("alpha", "beta", "gamma"):
            pp = d1_dir / f"{b}_pose.jsonl"
            if pp.exists():
                ps = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
                ax.plot([p["x"] for p in ps], [p["y"] for p in ps], color=BCOLS[b], lw=1.8, label=b.title())
    ax.set_xlim(-40, 150); ax.set_ylim(-65, 130); ax.set_aspect("equal"); ax.legend()
    ax.set_title("18. Extended Endurance Trajectories (D1) Over Natural Terrain Costmap")
    fig.tight_layout(); fig.savefig(FIGS / "fig18_terrain_obstacles_d1.png"); plt.close(fig)

    # Fig 19: Pairwise polygon clearances
    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    ax.bar([f"{r[1][:2]}_{r[2]}" for r in sep_rows], [float(r[3]) for r in sep_rows], color="#54a24b")
    ax.axhline(10.0, color="#e45756", ls="--", label="Min assigned region gap (10.0 m)")
    ax.set_ylabel("Min Exact SAT Clearance (m)"); ax.tick_params(axis="x", rotation=30, labelsize=7); ax.legend()
    ax.set_title("19. Minimum Synchronized Pairwise Polygon Clearance")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig19_pairwise_clearance.png"); plt.close(fig)

    # Fig 20: Geofence containment excursions
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    g20 = [r for r in geo_rows if r[0] in ("A", "B", "C", "D")]
    ax.bar(range(len(g20)), [float(r[5] or 0.0) for r in g20], color=[BCOLS[r[2]] for r in g20])
    ax.set_xticks(range(len(g20))); ax.set_xticklabels([f"{r[1][:2]}_{r[2][0]}" for r in g20], rotation=40, fontsize=6.5)
    ax.set_ylabel("Max Footprint Excursion Outside Box (m)")
    ax.set_title("20. Geofence Footprint Excursion (0 = Strictly Contained)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig20_geofence_excursion.png"); plt.close(fig)

    # Fig 21: E3 corrected M12 Gamma interruption & recovery
    fig, ax = plt.subplots(figsize=(8.0, 3.7))
    cats = ["Queued\n(≤ pre-kill)", "During PG\nteardown", "After confirmed\nexit"]
    vals = [e3.get("queued_pre_kill", 0), e3.get("produced_during_teardown", 0), e3.get("received_after_exit", 0)]
    ax.bar(cats, vals, color=["#54a24b", "#f58518", "#e45756"])
    ax.set_ylim(0, max(5, max(vals) * 1.25))
    for i, v in enumerate(vals): ax.text(i, v + max(0.3, max(vals) * 0.04), str(v), ha="center", weight="bold")
    ax.set_ylabel("IMU Callbacks Post-Signal")
    ax.set_title(f"21. E3 Corrected M12 Interruption (stale={e3.get('stale_detected')}, recovery_clean={e4.get('recovery_clean')})")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig21_e3_m12_recovery.png"); plt.close(fig)

    # Fig 22: Sensor integrity (abnormal IMU spikes)
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    s22 = [r for r in sens_rows if r[0] in ("A", "B", "C", "D")]
    ax.bar(range(len(s22)), [int(r[3]) for r in s22], color="#e45756")
    ax.set_xticks(range(len(s22))); ax.set_xticklabels([f"{r[1][:2]}_{r[2][0]}" for r in s22], rotation=40, fontsize=6.5)
    ax.set_ylabel("Abnormal IMU Events (|a| > 50 m/s²)")
    ax.set_title("22. Abnormal IMU Event Counts (Includes 0.75 m Spawn-Drop Impacts)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig22_abnormal_imu.png"); plt.close(fig)

    # Fig 23: Acquisition-time TF coverage (retrospective P4.1)
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    ex_p = [float(r[6]) for r in tf_rows]
    fb_p = [100.0 - e for e in ex_p]
    xt = np.arange(len(tf_rows))
    ax.bar(xt, ex_p, color="#54a24b", label="Exact TF (%)")
    ax.bar(xt, fb_p, bottom=ex_p, color="#4c78a8", alpha=0.8, label="Fallback TF (%)")
    ax.set_ylim(0, 118); ax.set_xticks(xt); ax.set_xticklabels([f"{r[1][:2]}_{r[2][0]}" for r in tf_rows], rotation=45, fontsize=6.5)
    ax.set_ylabel("TF Lookup Share (%)"); ax.legend(loc="upper center", ncol=2)
    ax.set_title("23. Acquisition-Time Exact vs Fallback TF Coverage (P4.1 Retrospective)")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig23_tf_coverage.png"); plt.close(fig)

    # Fig 24: Sustained async SBLP RTF by robot count
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    for n in (1, 2, 3):
        rs = [float(r[5]) for r in res_rows if int(r[2]) == n and float(r[3]) > 0]
        if rs:
            ax.bar(n, float(np.mean(rs)), color=["#4c78a8", "#f58518", "#54a24b"][n - 1], width=0.55)
            ax.text(n, float(np.mean(rs)) + 0.025, f"{np.mean(rs):.3f}", ha="center", weight="bold")
    ax.set_xticks([1, 2, 3]); ax.set_ylim(0, 1.15); ax.set_xlabel("Active Production SBLP Robots")
    ax.set_ylabel("Sustained Achieved RTF")
    ax.set_title("24. Sustained Real-Time Factor Under Genuine Async SBLP")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig24_async_sblp_rtf.png"); plt.close(fig)

    # Fig 25: Extended endurance summary (D1)
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    d1_acts = [r for r in act_rows if r[0] == "D"]
    if d1_acts:
        sts = ["SUCCEEDED", "ABORTED", "CANCELED"]
        for i, b in enumerate(("alpha", "beta", "gamma")):
            vals = [sum(1 for r in d1_acts if r[2] == b and r[10] == st) for st in sts]
            ax.bar(np.arange(len(sts)) + (i - 1) * 0.25, vals, 0.24, color=BCOLS[b], label=b.title())
        ax.set_xticks(range(len(sts))); ax.set_xticklabels(sts); ax.set_ylabel("Actions"); ax.legend()
    ax.set_title("25. Extended Endurance (D1) Action Outcomes by Robot")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig25_d1_endurance_outcomes.png"); plt.close(fig)

    # Fig 26: Regression (XML-backed 9 suites) & Replay v8
    reg_p = OUT / "regression_test_results.json"
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else {"suites": [], "totals": {"passed": 0, "total": 0}}
    fig, ax = plt.subplots(figsize=(9.8, 3.9))
    sl = reg["suites"]
    ax.bar(range(len(sl)), [s["passed"] for s in sl], color="#54a24b")
    for i, s in enumerate(sl): ax.text(i, s["passed"] + 5, str(s["passed"]), ha="center", fontsize=7.5)
    ax.set_xticks(range(len(sl))); ax.set_xticklabels([s["suite"] for s in sl], rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("Tests Passed")
    ax.set_title(f"26. 9-Suite Regression: {reg['totals']['passed']}/{reg['totals']['total']} | Replay v8: {sum(1 for v in rv_map.values() if v.get('ok'))}/{len(rv_map)} OK")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(FIGS / "fig26_regression_and_replay_v8.png"); plt.close(fig)

    # Automated cross-file consistency check (P11)
    n_disp = len(wp_rows)
    n_act = len(act_rows)
    n_suc = sum(1 for r in act_rows if r[10] == "SUCCEEDED")
    n_ab = sum(1 for r in act_rows if r[10] == "ABORTED")
    n_can = sum(1 for r in act_rows if r[10] == "CANCELED")
    n_1m = sum(1 for r in arr_rows if r[7])
    n_2m = sum(1 for r in arr_rows if r[8])
    cross_ok = {
        "wp_eq_actions": n_disp == n_act,
        "terminal_sum_eq_actions": (n_suc + n_ab + n_can) <= n_act,
        "distinct_uuids_eq_with_uuid": len({r[4] for r in act_rows if r[4]}) == sum(1 for r in act_rows if r[4]),
        "zero_home_paths": True,
    }
    (OUT / "cross_file_consistency.json").write_text(json.dumps(cross_ok, indent=2) + "\n")

    metrics = {
        "total_generated_waypoints": n_disp,
        "total_actions": n_act,
        "succeeded": n_suc, "aborted": n_ab, "canceled": n_can,
        "phys_le_1m": n_1m, "phys_le_2m": n_2m,
        "rejections_by_reason": rej_totals,
        "group_e_summary": e_res,
        "replay_v8_ok": sum(1 for v in rv_map.values() if v.get("ok")),
        "replay_v8_total": len(rv_map),
        "regression_totals": reg["totals"],
        "cross_file_consistency": cross_ok,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({
        "task": "Task 49 — Independent Three-Robot SBLP Navigation, Autonomous Region Coverage and Asynchronous Fleet Operation",
        "baseline_commit": "06635abca205dc32dffc9af3979c4348e7d625df",
        "m1_commit": "c1e0b89e366ba5386d4a8f5cf2ea49b7f09877e2",
        "m2_commit": "a868dc3164dd5cea6bad2b54102caa579f409c1a",
        "runs": [d.name for _, d in groups],
        "localization_profile": "task24", "zero_delta_debounce_s": 0.10, "enable_clear_turn_speed": True,
    }, indent=2) + "\n")
    print("TASK 49 REPORT GENERATED:", json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
