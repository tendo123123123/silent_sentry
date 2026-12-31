#!/usr/bin/env python3
"""Task 57 P10/P12: Canonical Aggregate Report & Publication-Grade Figure Generator."""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task57_terrain_traversability_and_patrol"
RUNS = OUT / "runs"
FIGS = OUT / "figures"
DEM_BIN = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
REGION_DEF = REPO / "docs/validation/task54_sustained_patrol_and_full_map/region_definition.json"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task37_independent_raster import load_dem_bin  # noqa: E402
from task55_measurement import associate_recovery_lifecycle  # noqa: E402


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        raise ValueError(f"Refusing empty placeholder CSV: {path.name}")
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _roc_auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))


def _collect_sessions() -> list[tuple[Path, dict[str, Any], dict[str, Any]]]:
    latest: dict[str, tuple[Path, dict[str, Any], dict[str, Any]]] = {}
    for cdir in sorted(RUNS.glob("T57_campaign_*")):
        for sdir in sorted(cdir.iterdir()):
            p = sdir / "task57_summary.json"
            sp = sdir / "summary.json"
            if sdir.is_dir() and p.exists() and sp.exists():
                t57 = json.loads(p.read_text())
                summ = json.loads(sp.read_text())
                latest[f"{t57['group']}_{t57['variant']}"] = (sdir, summ, t57)
    return [latest[k] for k in sorted(latest.keys())]


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    sessions = _collect_sessions()
    if not sessions:
        print("ERROR: No completed T57_campaign_* sessions found!", file=sys.stderr)
        return 1

    fleet_rows, prod_rows, arrival_rows, rec_rows, exh_rows = [], [], [], [], []
    cov_rows, dual_rows, gf_rows, risk_rows, risk_comp_rows = [], [], [], [], []
    replay_verdicts, consistency_checks, manifest_sessions = {}, {}, []
    trajs_for_plot: dict[str, dict[str, np.ndarray]] = {}
    auc_buckets: dict[str, dict[str, list[float]]] = {
        "dev_status": {"pos": [], "neg": []}, "dev_phys": {"pos": [], "neg": []},
        "heldout_status": {"pos": [], "neg": []}, "heldout_phys": {"pos": [], "neg": []},
        "all_status": {"pos": [], "neg": []}, "all_phys": {"pos": [], "neg": []},
    }

    for sdir, summ, t57 in sessions:
        tag = f"{t57['group']}_{t57['variant']}"
        grp, var = t57["group"], t57["variant"]
        is_ho = grp.startswith("H")
        mw = float(t57.get("common_mission_window_s") or 0.0)
        fa = t57.get("fleet_patrol_availability") or {}
        sm = t57.get("simultaneous_physical_movement") or {}
        fd = fa.get("durations_s") or {}
        sd = sm.get("durations_s") or {}
        rv16 = t57.get("replay_v16") or {}
        c2 = t57.get("consistency_v2") or {}
        replay_verdicts[tag] = {"ok": bool(rv16.get("ok")), "verifier": rv16.get("verifier"), "error_count": len(rv16.get("errors") or []), "errors": list(rv16.get("errors") or [])[:20]}
        consistency_checks[tag] = c2
        manifest_sessions.append({"tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "window_s": round(mw, 3), "replay_v16_ok": bool(rv16.get("ok")), "consistency_v2_ok": bool(c2.get("ok"))})

        p3 = float(fd.get("3", fd.get(3, 0.0)))
        m3 = float(sd.get("3", 0.0))
        fleet_rows.append({
            "tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "window_s": round(mw, 3),
            "plan_0_s": round(float(fd.get("0", fd.get(0, 0.0))), 3), "plan_1_s": round(float(fd.get("1", fd.get(1, 0.0))), 3),
            "plan_2_s": round(float(fd.get("2", fd.get(2, 0.0))), 3), "plan_3_s": round(p3, 3), "plan_3_pct": round(100.0 * p3 / mw, 2) if mw > 0 else 0.0,
            "mov_0_s": round(float(sd.get("0", 0.0)), 3), "mov_1_s": round(float(sd.get("1", 0.0)), 3),
            "mov_2_s": round(float(sd.get("2", 0.0)), 3), "mov_3_s": round(m3, 3), "mov_3_pct": round(100.0 * m3 / mw, 2) if mw > 0 else 0.0,
            "any_unknown_s": sm.get("any_unknown_s", 0.0),
            "conservation_residual_s": sm.get("conservation_residual_s", 0.0),
            "invariants_ok": sm.get("invariants_ok", False),
        })

        trajs_for_plot[tag] = {}
        for b in summ.get("expected_robots") or []:
            pb = (t57.get("per_robot") or {}).get(b) or {}
            tr = json.loads((sdir / f"{b}_trace.json").read_text())
            evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
            poses = [q for q in _load_jsonl(sdir / f"{b}_pose.jsonl") if q.get("stamp_ns") is not None]
            if poses:
                trajs_for_plot[tag][b] = np.array([[float(q["x"]), float(q["y"])] for q in poses], dtype=float)
            act_by_id = {str(a.get("wp_id") or ""): a for a in tr.get("actions") or []}
            for a in tr.get("actions") or []:
                kind, st = str(a.get("goal_kind") or "stochastic"), str(a.get("status") or "")
                pe = a.get("phys_err_m")
                pe_f = float(pe) if pe is not None and math.isfinite(float(pe)) else None
                if st == "SUCCEEDED" and not kind.startswith("recovery"):
                    arrival_rows.append({
                        "tag": tag, "group": grp, "variant": var, "robot": b, "wp_id": a.get("wp_id", ""),
                        "phys_err_m": round(pe_f, 4) if pe_f is not None else "",
                        "le_1m": pe_f is not None and pe_f <= 1.0,
                        "le_2m": pe_f is not None and pe_f <= 2.0,
                        "gt_5m": pe_f is not None and pe_f > 5.0,
                        "gt_10m": pe_f is not None and pe_f > 10.0,
                    })
            for rc in associate_recovery_lifecycle(evs):
                wid = str(rc.get("wp_id") or "")
                a = act_by_id.get(wid) or {}
                pe = a.get("phys_err_m")
                pe_f = float(pe) if pe is not None and math.isfinite(float(pe)) else None
                rec_rows.append({
                    "tag": tag, "group": grp, "variant": var, "robot": b, "wp_id": wid,
                    "status": a.get("status", ""), "is_action_succeeded": bool(rc.get("is_action_succeeded")),
                    "phys_err_m": round(pe_f, 4) if pe_f is not None else "",
                    "genuine_arrival_le2m": bool(rc.get("is_action_succeeded")) and pe_f is not None and pe_f <= 2.0,
                })
            nw_evs = [e for e in evs if e.get("event") == "NO_VALID_WAYPOINT"]
            exh_rows.append({
                "tag": tag, "group": grp, "variant": var, "robot": b,
                "no_valid_wp_events": len(nw_evs),
                "recovery_proposed": sum(1 for e in evs if e.get("event") == "RECOVERY_PROPOSED"),
                "recovery_rejected": sum(1 for e in evs if e.get("event") == "RECOVERY_DISPATCH_REJECTED"),
                "recovery_unavailable": sum(1 for e in evs if e.get("event") == "RECOVERY_UNAVAILABLE"),
                "safe_hold_entered": bool(pb.get("safe_hold_entered")),
            })
            for e in evs:
                if e.get("event") == "DISPATCHED" and e.get("generation_source") == "ta_levy_flight":
                    wid = str(e.get("wp_id") or "")
                    aud = e.get("ta_audit") or {}
                    st = str((act_by_id.get(wid) or {}).get("status") or "")
                    pe = (act_by_id.get(wid) or {}).get("phys_err_m")
                    pe_f = float(pe) if pe is not None and math.isfinite(float(pe)) else None
                    srisk = aud.get("selected_risk")
                    if srisk is not None and st in ("SUCCEEDED", "ABORTED"):
                        sv = float(srisk)
                        is_st_fail = (st == "ABORTED")
                        is_ph_fail = is_st_fail or (st == "SUCCEEDED" and pe_f is not None and pe_f > 2.0)
                        risk_comp_rows.append({
                            "tag": tag, "group": grp, "split": "heldout" if is_ho else "dev", "robot": b, "wp_id": wid,
                            "selected_risk": round(sv, 5), "status": st, "phys_err_m": round(pe_f, 4) if pe_f is not None else "",
                            "exit_ok_frac": aud.get("selected_exit_ok_frac", ""), "approach_turn_deg": aud.get("selected_approach_turn_deg", ""),
                            "local_obs_status": aud.get("selected_local_obs_status", ""), "memory_penalty": aud.get("selected_memory_penalty", ""),
                        })
                        pfx = "heldout" if is_ho else "dev"
                        auc_buckets[f"{pfx}_status"]["pos" if is_st_fail else "neg"].append(sv)
                        auc_buckets[f"{pfx}_phys"]["pos" if is_ph_fail else "neg"].append(sv)
                        auc_buckets["all_status"]["pos" if is_st_fail else "neg"].append(sv)
                        auc_buckets["all_phys"]["pos" if is_ph_fail else "neg"].append(sv)
            cb = pb.get("coverage") or {}
            cov_rows.append({
                "tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "robot": b,
                "projected_union_in_region_m2": cb.get("projected_union_in_region_m2", ""),
                "projected_pct": cb.get("projected_pct", ""),
                "est_in_region_m2": cb.get("est_in_region_m2", ""),
                "ref_in_region_m2": cb.get("ref_in_region_m2", ""),
                "projection_iou": cb.get("projection_iou", ""),
                "revisit_count": cb.get("revisit_count", ""),
            })
            dual_rows.append({
                "tag": tag, "group": grp, "variant": var, "robot": b,
                "est_in_region_m2": cb.get("est_in_region_m2", ""),
                "ref_in_region_m2": cb.get("ref_in_region_m2", ""),
                "projection_iou": cb.get("projection_iou", ""),
            })
            gf_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "crossings": pb.get("crossings", 0), "speed_cap_violations": pb.get("speed_cap_violations", 0), "final_stop_verified": pb.get("final_stop_verified", False)})
            steps = pb.get("step_lengths_m") or []
            prod_rows.append({
                "tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "robot": b,
                "stoch_total": pb.get("stoch_total", 0), "stoch_succeeded": pb.get("stoch_succeeded", 0),
                "stoch_aborted": pb.get("stoch_aborted", 0), "stoch_canceled": pb.get("stoch_canceled", 0),
                "stoch_unresolved": pb.get("stoch_unresolved", 0),
                "stoch_suc_le2m": pb.get("stoch_suc_le2m", 0), "stoch_suc_le1m": pb.get("stoch_suc_le1m", 0),
                "stoch_suc_gt5m": pb.get("stoch_suc_gt5m", 0), "stoch_suc_gt10m": pb.get("stoch_suc_gt10m", 0),
                "phys_path_m": pb.get("phys_path_m", 0.0), "phys_moving_s": pb.get("phys_moving_s", 0.0),
                "phys_stationary_s": pb.get("phys_stationary_s", 0.0), "phys_unknown_s": pb.get("phys_unknown_s", 0.0),
                "max_moving_streak_s": pb.get("max_moving_streak_s", 0.0), "max_immob_streak_s": pb.get("max_immob_streak_s", 0.0),
                "safe_hold_s": pb.get("safe_hold_s", 0.0), "safe_hold_entered": pb.get("safe_hold_entered", False),
                "no_valid_wp_events": pb.get("no_valid_wp_events", 0),
                "ref_cov_m2": cb.get("ref_in_region_m2", 0.0) or 0.0,
                "mean_step_m": round(float(np.mean(steps)), 2) if steps else 0.0,
                "emcon_runtime_faults": pb.get("emcon_runtime_faults", 0),
                "rmse_m": pb.get("rmse_m"),
            })

    for k, bk in auc_buckets.items():
        a = _roc_auc(bk["pos"], bk["neg"])
        risk_rows.append({"bucket": k, "n_pos": len(bk["pos"]), "n_neg": len(bk["neg"]), "roc_auc": round(a, 4) if a is not None else ""})

    _write_csv(OUT / "fleet_simultaneous_activity.csv", fleet_rows)
    _write_csv(OUT / "mission_productivity.csv", prod_rows)
    _write_csv(OUT / "physical_arrival_results.csv", arrival_rows)
    if rec_rows:
        _write_csv(OUT / "recovery_results.csv", rec_rows)
    _write_csv(OUT / "candidate_exhaustion.csv", exh_rows)
    _write_csv(OUT / "sensor_coverage.csv", cov_rows)
    _write_csv(OUT / "coverage_projection_disagreement.csv", dual_rows)
    _write_csv(OUT / "geofence_containment.csv", gf_rows)
    _write_csv(OUT / "risk_discrimination.csv", risk_rows)
    if risk_comp_rows:
        _write_csv(OUT / "risk_component_analysis.csv", risk_comp_rows)

    def _agg(split_name: str, variant: str) -> dict[str, Any]:
        sf = [r for r in fleet_rows if r["split"] == split_name and r["variant"] == variant]
        sp = [r for r in prod_rows if r["split"] == split_name and r["variant"] == variant]
        sg = [r for r in gf_rows if r["tag"] in {r["tag"] for r in sf}]
        ws = sum(r["window_s"] for r in sf)
        p3 = sum(r["plan_3_s"] for r in sf)
        m3 = sum(r["mov_3_s"] for r in sf)
        m0 = sum(r["mov_0_s"] for r in sf)
        return {
            "split": split_name, "variant": variant, "sessions": len(sf), "window_s": round(ws, 2),
            "plan_3_s": round(p3, 2), "plan_3_pct": round(100.0 * p3 / ws, 2) if ws else 0.0,
            "mov_3_s": round(m3, 2), "mov_3_pct": round(100.0 * m3 / ws, 2) if ws else 0.0,
            "mov_0_s": round(m0, 2),
            "stoch_total": sum(r["stoch_total"] for r in sp),
            "stoch_suc": sum(r["stoch_succeeded"] for r in sp),
            "stoch_ab": sum(r["stoch_aborted"] for r in sp),
            "le2m": sum(r["stoch_suc_le2m"] for r in sp),
            "le1m": sum(r["stoch_suc_le1m"] for r in sp),
            "gt10m": sum(r["stoch_suc_gt10m"] for r in sp),
            "path_m": round(sum(r["phys_path_m"] for r in sp), 2),
            "mov_s": round(sum(r["phys_moving_s"] for r in sp), 2),
            "ref_cov_m2": round(sum(float(r["ref_cov_m2"] or 0.0) for r in sp), 2),
            "nw_events": sum(r["no_valid_wp_events"] for r in sp),
            "crossings": sum(r["crossings"] for r in sg),
            "emcon_faults": sum(r["emcon_runtime_faults"] for r in sp),
        }

    heldout_rows = []
    for spn in ("dev", "heldout"):
        for v in ("baseline", "t57_a5"):
            if any(r["split"] == spn and r["variant"] == v for r in fleet_rows):
                heldout_rows.append(_agg(spn, v))
    _write_csv(OUT / "heldout_comparison.csv", heldout_rows)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    metrics = {
        "schema_version": 1, "code_commit": commit, "session_count": len(sessions),
        "replay_v16_pass_count": sum(1 for v in replay_verdicts.values() if v["ok"]),
        "consistency_v2_pass_count": sum(1 for v in consistency_checks.values() if v.get("ok")),
        "risk_discrimination": risk_rows,
        "aggregates": heldout_rows,
        "blank_coverage_rows": sum(1 for r in cov_rows if r["est_in_region_m2"] == "" and r["ref_in_region_m2"] == ""),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "replay_verification.json").write_text(json.dumps(replay_verdicts, indent=2) + "\n")
    (OUT / "cross_file_consistency.json").write_text(json.dumps(consistency_checks, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({"sessions": manifest_sessions}, indent=2) + "\n")

    _make_figures(fleet_rows, prod_rows, trajs_for_plot, auc_buckets)
    _write_readme_lims(metrics, fleet_rows, heldout_rows, replay_verdicts)
    print(f"=== TASK 57 REPORT DONE: {len(sessions)} sessions, v16={metrics['replay_v16_pass_count']}/{len(sessions)}, blank_cov={metrics['blank_coverage_rows']} ===")
    return 0


def _make_figures(fleet_rows, prod_rows, trajs_for_plot, auc_buckets) -> None:
    tags = [r["tag"] for r in fleet_rows]
    x = np.arange(len(tags))
    fig, ax = plt.subplots(figsize=(max(9, len(tags) * 0.8), 4.6))
    ax.bar(x - 0.18, [r["plan_3_pct"] for r in fleet_rows], 0.36, label="Planner-state 3-bot %", color="#3b82f6")
    ax.bar(x + 0.18, [r["mov_3_pct"] for r in fleet_rows], 0.36, label="True physical moving 3-bot %", color="#10b981")
    ax.set_xticks(x); ax.set_xticklabels(tags, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Simultaneous 3-robot %"); ax.set_title("Task 57: Planner-State vs Measured Simultaneous Physical Movement")
    ax.grid(axis="y", alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(FIGS / "fig01_plan_vs_physical_movement.png", dpi=150); plt.close(fig)

    # DEM trajectories (held-out H1-H3 if present, else up to 4)
    dem = load_dem_bin(DEM_BIN)
    rd = json.loads(REGION_DEF.read_text())
    pick = [t for t in ("H1_baseline", "H1_t57_a5", "H2_baseline", "H2_t57_a5") if t in trajs_for_plot]
    if not pick:
        pick = list(trajs_for_plot.keys())[:4]
    nrows = 1 if len(pick) <= 2 else 2
    ncols = min(2, max(1, len(pick)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, tag in zip(axes.flat, pick):
        ax.imshow(dem, origin="lower", extent=[-450, 450, -150, 150], cmap="terrain", alpha=0.65, aspect="auto")
        for b, info in rd["regions"].items():
            poly = info["polygon"] + [info["polygon"][0]]
            ax.plot([p[0] for p in poly], [p[1] for p in poly], "k--", lw=0.8, alpha=0.6)
        cols = {"alpha": "#2563eb", "beta": "#dc2626", "gamma": "#16a34a"}
        for b, xy in trajs_for_plot[tag].items():
            if len(xy):
                ax.plot(xy[:, 0], xy[:, 1], lw=1.4, color=cols.get(b, "k"), label=b)
                ax.scatter(xy[0, 0], xy[0, 1], c="white", edgecolors="k", s=24, zorder=5)
        ax.set_title(tag, fontsize=10); ax.set_xlim(-450, 450); ax.set_ylim(-150, 150)
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True)
    fig.suptitle("Task 57: Whole-Map Static 3-Region Trajectories over DEM Elevation", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIGS / "fig02_dem_trajectories.png", dpi=150); plt.close(fig)

    # P7 reciprocal corridors
    p7 = OUT / "reciprocal_corridor_results.csv"
    if p7.exists():
        with p7.open() as f:
            rows = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(max(11, len(rows) * 0.55), 4.8))
        xx = np.arange(len(rows))
        cols = ["#6b7280" if r["start_class"] == "START_UNSTABLE" else ("#16a34a" if r["phys_ok_2m"] == "True" else "#dc2626") for r in rows]
        ax.bar(xx, [float(r["along_track_m"]) for r in rows], color=cols)
        ax.axhline(5.0, color="k", ls="--", lw=1.0, label="5.0 m completion threshold")
        ax.set_xticks(xx); ax.set_xticklabels([f"{r['corridor_id']}\n{r['leg']}" for r in rows], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Along-track displacement (m)")
        ax.set_title("Task 57 P7: 12 Distinct Natural Corridors (Green=OK@2m, Red=Fail, Gray=START_UNSTABLE)")
        ax.grid(axis="y", alpha=0.3); ax.legend(); fig.tight_layout()
        fig.savefig(FIGS / "fig03_p7_reciprocal_corridors.png", dpi=150); plt.close(fig)

    # Risk discrimination dev vs heldout
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, key, title in ((axes[0], "dev_status", "Dev Risk (ABORTED vs SUCCEEDED)"), (axes[1], "heldout_status", "Held-Out H1-H3 Risk")):
        bk = auc_buckets[key]
        if bk["pos"] or bk["neg"]:
            bins = np.linspace(0, 1, 21)
            if bk["neg"]: ax.hist(bk["neg"], bins=bins, alpha=0.55, color="#16a34a", label=f"SUCCEEDED (n={len(bk['neg'])})")
            if bk["pos"]: ax.hist(bk["pos"], bins=bins, alpha=0.55, color="#dc2626", label=f"ABORTED (n={len(bk['pos'])})")
            auc = _roc_auc(bk["pos"], bk["neg"])
            ax.set_title(f"{title} (AUC={auc:.3f})" if auc is not None else title)
            ax.legend()
        else:
            ax.set_title(f"{title} (no data)")
        ax.set_xlabel("Selected Risk"); ax.set_ylabel("Count"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig04_risk_discrimination.png", dpi=150); plt.close(fig)

    # Sensor coverage per session & variant (ref_cov_m2)
    by_tag_cov: dict[str, float] = {}
    by_tag_path: dict[str, float] = {}
    for r in prod_rows:
        by_tag_cov[r["tag"]] = by_tag_cov.get(r["tag"], 0.0) + float(r["ref_cov_m2"] or 0.0)
        by_tag_path[r["tag"]] = by_tag_path.get(r["tag"], 0.0) + float(r["phys_path_m"] or 0.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(x, [by_tag_cov.get(t, 0.0) for t in tags], color=["#64748b" if "baseline" in t else "#0ea5e9" for t in tags])
    ax1.set_xticks(x); ax1.set_xticklabels(tags, rotation=35, ha="right", fontsize=8); ax1.set_ylabel("GT-Ref LiDAR Area (m^2)"); ax1.set_title("Combined GT-Reprojected Coverage"); ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x, [by_tag_path.get(t, 0.0) for t in tags], color=["#64748b" if "baseline" in t else "#10b981" for t in tags])
    ax2.set_xticks(x); ax2.set_xticklabels(tags, rotation=35, ha="right", fontsize=8); ax2.set_ylabel("Combined GT Path (m)"); ax2.set_title("Combined Physical Path Length"); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig05_coverage_and_path.png", dpi=150); plt.close(fig)


def _write_readme_lims(metrics, fleet_rows, heldout_rows, replay_verdicts) -> None:
    lines = [
        "# Task 57 — Terrain-Aware SBLP Physical Traversability, False-Arrival Prevention & Sustained Patrol",
        "",
        f"- **Sessions evaluated:** `{metrics['session_count']}`",
        f"- **Replay v16 pass:** `{metrics['replay_v16_pass_count']}/{metrics['session_count']}`",
        f"- **Numerical consistency v2 pass:** `{metrics['consistency_v2_pass_count']}/{metrics['session_count']}`",
        f"- **Blank sensor coverage rows:** `{metrics['blank_coverage_rows']}`",
        "",
        "## Aggregates (Dev vs Held-Out `H1–H3`)",
        "",
        "| Split | Variant | Sessions | Window (s) | Plan-3 % | Mov-3 % | Mov-0 (s) | Stoch Suc/Tot | <=2 m | <=1 m | >10 m | Path (m) | Mov (s) | GT-Ref Cov (m^2) | NW | Cross | EMCON |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in heldout_rows:
        lines.append(f"| {r['split']} | `{r['variant']}` | {r['sessions']} | {r['window_s']:.1f} | {r['plan_3_pct']:.1f}% | {r['mov_3_pct']:.1f}% | {r['mov_0_s']:.1f} | {r['stoch_suc']}/{r['stoch_total']} | {r['le2m']} | {r['le1m']} | {r['gt10m']} | {r['path_m']:.1f} | {r['mov_s']:.1f} | {r['ref_cov_m2']:.0f} | {r['nw_events']} | {r['crossings']} | {r['emcon_faults']} |")
    lines += ["", "## Per-Session Simultaneous Activity", "", "| Session | Window (s) | Plan-3 % | Mov-3 % | Mov-0 (s) | Cons Res (s) | Replay v16 |", "| --- | ---: | ---: | ---: | ---: | ---: | :---: |"]
    for r in fleet_rows:
        rv = "PASS" if replay_verdicts[r["tag"]]["ok"] else "FAIL"
        lines.append(f"| `{r['tag']}` | {r['window_s']:.1f} | {r['plan_3_pct']:.1f}% | {r['mov_3_pct']:.1f}% | {r['mov_0_s']:.1f} | {r['conservation_residual_s']:.6f} | {rv} |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")

    lims = [
        "# Task 57 Limitations & Honest Findings",
        "",
        "- Single Gazebo Harmonic environment (`thar_desert`) with static 3-robot fleet (`alpha`, `beta`, `gamma`); no autonomous region allocation tested.",
        "- `StraightLineSlipDetector` remains strictly shadow-mode pending independent onboard velocity/scan-to-scan validation against live wheel spin.",
        "- Three held-out sessions (`H1–H3`, 600 s each) provide preliminary evidence only, not full production readiness.",
        "- Projected LiDAR coverage is affected by terrain occlusion and estimated TF pose drift during wheel spin; dual GT-reprojected references quantify projection IoU.",
    ]
    (OUT / "limitations.md").write_text("\n".join(lims) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
