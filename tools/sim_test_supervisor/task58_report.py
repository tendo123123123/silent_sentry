#!/usr/bin/env python3
"""Task 58 P9/P11: Aggregate Report & Publication-Grade Figure Generator."""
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
OUT = REPO / "docs/validation/task58_local_mobility_and_recovery"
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
        raise ValueError(f"Refusing empty CSV: {path.name}")
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def _roc_auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    w = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return w / (len(pos) * len(neg))


def _collect_sessions() -> list[tuple[Path, dict[str, Any], dict[str, Any]]]:
    latest: dict[str, tuple[Path, dict[str, Any], dict[str, Any]]] = {}
    for cdir in sorted(RUNS.glob("T58_campaign_*")):
        for sdir in sorted(cdir.iterdir()):
            p, sp = sdir / "task58_summary.json", sdir / "summary.json"
            if sdir.is_dir() and p.exists() and sp.exists():
                t58 = json.loads(p.read_text())
                latest[f"{t58['group']}_{t58['variant']}"] = (sdir, json.loads(sp.read_text()), t58)
    return [latest[k] for k in sorted(latest.keys())]


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    sessions = _collect_sessions()
    if not sessions:
        print("ERROR: No completed T58_campaign_* sessions found!", file=sys.stderr)
        return 1

    fleet_rows, prod_rows, arr_rows, rec_rows, cov_rows, dual_rows, gf_rows, rev_rows, risk_rows = [], [], [], [], [], [], [], [], []
    replay_verdicts, consistency_checks, manifest_sessions = {}, {}, []
    trajs: dict[str, dict[str, np.ndarray]] = {}
    auc_bk = {"dev_status": {"pos": [], "neg": []}, "heldout_status": {"pos": [], "neg": []}, "heldout_phys": {"pos": [], "neg": []}, "all_status": {"pos": [], "neg": []}, "all_phys": {"pos": [], "neg": []}}

    for sdir, summ, t58 in sessions:
        tag = f"{t58['group']}_{t58['variant']}"
        grp, var = t58["group"], t58["variant"]
        is_ho = grp.startswith("J")
        mw = float(t58.get("common_mission_window_s") or 0.0)
        mv = t58.get("verified_fleet_movement_v3") or {}
        rv17 = t58.get("replay_v17") or {}
        c3 = t58.get("consistency_v3") or {}
        replay_verdicts[tag] = {"ok": bool(rv17.get("ok")), "ta_expected": rv17.get("ta_expected", 0), "ta_audited": rv17.get("ta_audited", 0), "errors": list(rv17.get("errors") or [])[:20]}
        consistency_checks[tag] = c3
        manifest_sessions.append({"tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "window_s": round(mw, 3), "replay_v17_ok": bool(rv17.get("ok")), "consistency_v3_ok": bool(c3.get("ok"))})
        fleet_rows.append({
            "tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "window_s": round(mw, 3),
            "MOV_0_VERIFIED_s": mv.get("MOV_0_VERIFIED_s", 0.0), "MOV_1_VERIFIED_s": mv.get("MOV_1_VERIFIED_s", 0.0),
            "MOV_2_VERIFIED_s": mv.get("MOV_2_VERIFIED_s", 0.0), "MOV_3_VERIFIED_s": mv.get("MOV_3_VERIFIED_s", 0.0),
            "UNKNOWN_FLEET_STATE_s": mv.get("UNKNOWN_FLEET_STATE_s", 0.0),
            "lower_bound_robot_moving_s": mv.get("lower_bound_robot_moving_s", 0.0),
            "upper_bound_robot_moving_s": mv.get("upper_bound_robot_moving_s", 0.0),
            "partition_residual_s": mv.get("partition_residual_s", 0.0),
        })
        trajs[tag] = {}
        for b in summ.get("expected_robots") or []:
            pb = (t58.get("per_robot") or {}).get(b) or {}
            tr = json.loads((sdir / f"{b}_trace.json").read_text())
            evs = _load_jsonl(sdir / f"{b}_sblp_events.jsonl")
            poses = [q for q in _load_jsonl(sdir / f"{b}_pose.jsonl") if q.get("stamp_ns") is not None]
            if poses:
                trajs[tag][b] = np.array([[float(q["x"]), float(q["y"])] for q in poses], dtype=float)
            act_by_id = {str(a.get("wp_id") or ""): a for a in tr.get("actions") or []}
            for a in tr.get("actions") or []:
                if a.get("status") == "SUCCEEDED" and not str(a.get("goal_kind", "")).startswith("recovery"):
                    pe = a.get("phys_err_m")
                    pe_f = float(pe) if pe is not None and math.isfinite(float(pe)) else None
                    arr_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "wp_id": a.get("wp_id", ""), "phys_err_m": round(pe_f, 4) if pe_f is not None else "", "le_1m": pe_f is not None and pe_f <= 1.0, "le_2m": pe_f is not None and pe_f <= 2.0, "gt_10m": pe_f is not None and pe_f > 10.0})
            for rc in associate_recovery_lifecycle(evs):
                wid = str(rc.get("wp_id") or "")
                a = act_by_id.get(wid) or {}
                pe = a.get("phys_err_m")
                pe_f = float(pe) if pe is not None and math.isfinite(float(pe)) else None
                rec_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "wp_id": wid, "status": a.get("status", ""), "is_action_succeeded": bool(rc.get("is_action_succeeded")), "phys_err_m": round(pe_f, 4) if pe_f is not None else "", "genuine_escape_le2m": bool(rc.get("is_action_succeeded")) and pe_f is not None and pe_f <= 2.0})
            for e in evs:
                if e.get("event") == "DISPATCHED" and e.get("generation_source") == "ta_levy_flight":
                    wid = str(e.get("wp_id") or "")
                    aud = e.get("ta_audit") or {}
                    st = str((act_by_id.get(wid) or {}).get("status") or "")
                    pe = (act_by_id.get(wid) or {}).get("phys_err_m")
                    pe_f = float(pe) if pe is not None and math.isfinite(float(pe)) else None
                    if aud.get("selected_risk") is not None and st in ("SUCCEEDED", "ABORTED"):
                        sv = float(aud["selected_risk"])
                        is_st = st == "ABORTED"
                        is_ph = is_st or (st == "SUCCEEDED" and pe_f is not None and pe_f > 2.0)
                        pfx = "heldout" if is_ho else "dev"
                        auc_bk[f"{pfx}_status"]["pos" if is_st else "neg"].append(sv)
                        if is_ho: auc_bk["heldout_phys"]["pos" if is_ph else "neg"].append(sv)
                        auc_bk["all_status"]["pos" if is_st else "neg"].append(sv)
                        auc_bk["all_phys"]["pos" if is_ph else "neg"].append(sv)
            cb = pb.get("coverage") or {}
            cov_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "projected_union_in_region_m2": cb.get("projected_union_in_region_m2", ""), "projected_pct": cb.get("projected_pct", ""), "est_in_region_m2": cb.get("est_in_region_m2", ""), "ref_in_region_m2": cb.get("ref_in_region_m2", ""), "projection_iou": cb.get("projection_iou", ""), "revisit_count": cb.get("revisit_count", "")})
            dual_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "est_in_region_m2": cb.get("est_in_region_m2", ""), "ref_in_region_m2": cb.get("ref_in_region_m2", ""), "projection_iou": cb.get("projection_iou", "")})
            rev_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "revisit_count": cb.get("revisit_count", "")})
            gf_rows.append({"tag": tag, "group": grp, "variant": var, "robot": b, "crossings": pb.get("crossings", 0), "speed_cap_violations": pb.get("speed_cap_violations", 0), "final_stop_verified": pb.get("final_stop_verified", False), "emcon_clamps": pb.get("emcon_clamps", 0)})
            prod_rows.append({
                "tag": tag, "group": grp, "variant": var, "split": "heldout" if is_ho else "dev", "robot": b,
                "stoch_total": pb.get("stoch_total", 0), "stoch_succeeded": pb.get("stoch_succeeded", 0),
                "stoch_aborted": pb.get("stoch_aborted", 0), "stoch_canceled": pb.get("stoch_canceled", 0),
                "stoch_unresolved": pb.get("stoch_unresolved", 0),
                "stoch_suc_le2m": pb.get("stoch_suc_le2m", 0), "stoch_suc_le1m": pb.get("stoch_suc_le1m", 0),
                "stoch_suc_gt10m": pb.get("stoch_suc_gt10m", 0),
                "phys_path_m": pb.get("phys_path_m", 0.0), "phys_moving_s": pb.get("phys_moving_s", 0.0),
                "phys_stationary_s": pb.get("phys_stationary_s", 0.0), "phys_unknown_s": pb.get("phys_unknown_s", 0.0),
                "zero_motion_run": pb.get("zero_motion_run", False), "max_wheel_rad_s": pb.get("max_wheel_rad_s", 0.0),
                "safe_hold_s": pb.get("safe_hold_s", 0.0), "safe_hold_entered": pb.get("safe_hold_entered", False),
                "no_valid_wp_events": pb.get("no_valid_wp_events", 0), "ref_cov_m2": cb.get("ref_in_region_m2", 0.0) or 0.0,
                "emcon_runtime_faults": pb.get("emcon_runtime_faults", 0), "emcon_clamps": pb.get("emcon_clamps", 0),
                "rmse_m": pb.get("rmse_m"),
            })

    for k, bk in auc_bk.items():
        a = _roc_auc(bk["pos"], bk["neg"])
        risk_rows.append({"bucket": k, "n_pos": len(bk["pos"]), "n_neg": len(bk["neg"]), "roc_auc": round(a, 4) if a is not None else ""})

    _write_csv(OUT / "fleet_simultaneous_activity.csv", fleet_rows)
    _write_csv(OUT / "mission_productivity.csv", prod_rows)
    _write_csv(OUT / "physical_arrival_results.csv", arr_rows)
    if rec_rows: _write_csv(OUT / "recovery_results.csv", rec_rows)
    _write_csv(OUT / "sensor_coverage.csv", cov_rows)
    _write_csv(OUT / "coverage_projection_disagreement.csv", dual_rows)
    _write_csv(OUT / "revisit_intervals.csv", rev_rows)
    _write_csv(OUT / "geofence_containment.csv", gf_rows)
    _write_csv(OUT / "risk_discrimination.csv", risk_rows)

    def _agg(spn, var):
        sf = [r for r in fleet_rows if r["split"] == spn and r["variant"] == var]
        sp = [r for r in prod_rows if r["split"] == spn and r["variant"] == var]
        ws = sum(r["window_s"] for r in sf)
        return {
            "split": spn, "variant": var, "sessions": len(sf), "window_s": round(ws, 2),
            "MOV_3_VERIFIED_s": round(sum(r["MOV_3_VERIFIED_s"] for r in sf), 2),
            "MOV_0_VERIFIED_s": round(sum(r["MOV_0_VERIFIED_s"] for r in sf), 2),
            "UNKNOWN_FLEET_STATE_s": round(sum(r["UNKNOWN_FLEET_STATE_s"] for r in sf), 2),
            "stoch_suc": sum(r["stoch_succeeded"] for r in sp), "stoch_total": sum(r["stoch_total"] for r in sp),
            "le2m": sum(r["stoch_suc_le2m"] for r in sp), "le1m": sum(r["stoch_suc_le1m"] for r in sp), "gt10m": sum(r["stoch_suc_gt10m"] for r in sp),
            "path_m": round(sum(r["phys_path_m"] for r in sp), 2), "mov_s": round(sum(r["phys_moving_s"] for r in sp), 2),
            "ref_cov_m2": round(sum(float(r["ref_cov_m2"] or 0.0) for r in sp), 2),
            "zero_motion_robot_runs": sum(1 for r in sp if r["zero_motion_run"]),
            "nw_events": sum(r["no_valid_wp_events"] for r in sp),
            "crossings": sum(r["crossings"] for r in gf_rows if r["tag"] in {x["tag"] for x in sf}),
            "emcon_clamps": sum(r["emcon_clamps"] for r in sp),
        }

    ho_rows = [_agg(s, v) for s in ("dev", "heldout") for v in ("baseline", "t58_a5") if any(r["split"] == s and r["variant"] == v for r in fleet_rows)]
    _write_csv(OUT / "heldout_comparison.csv", ho_rows)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    metrics = {
        "schema_version": 1, "code_commit": commit, "session_count": len(sessions),
        "replay_v17_pass_count": sum(1 for v in replay_verdicts.values() if v["ok"]),
        "consistency_v3_pass_count": sum(1 for v in consistency_checks.values() if v.get("ok")),
        "blank_revisit_rows": sum(1 for r in cov_rows if r["revisit_count"] == "" or r["revisit_count"] is None),
        "risk_discrimination": risk_rows, "aggregates": ho_rows,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "replay_verification.json").write_text(json.dumps(replay_verdicts, indent=2) + "\n")
    (OUT / "cross_file_consistency.json").write_text(json.dumps(consistency_checks, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({"sessions": manifest_sessions}, indent=2) + "\n")

    # Figures
    tags = [r["tag"] for r in fleet_rows]
    x = np.arange(len(tags))
    fig, ax = plt.subplots(figsize=(max(9, len(tags) * 0.8), 4.6))
    ax.bar(x, [r["MOV_3_VERIFIED_s"] for r in fleet_rows], 0.5, label="MOV_3_VERIFIED (s)", color="#10b981")
    ax.bar(x, [r["MOV_0_VERIFIED_s"] for r in fleet_rows], 0.5, bottom=[r["MOV_3_VERIFIED_s"] for r in fleet_rows], label="MOV_0_VERIFIED (s)", color="#ef4444")
    ax.bar(x, [r["UNKNOWN_FLEET_STATE_s"] for r in fleet_rows], 0.5, bottom=[r["MOV_3_VERIFIED_s"] + r["MOV_0_VERIFIED_s"] for r in fleet_rows], label="UNKNOWN_FLEET_STATE (s)", color="#6b7280")
    ax.set_xticks(x); ax.set_xticklabels(tags, rotation=35, ha="right", fontsize=8); ax.set_ylabel("Seconds"); ax.set_title("Task 58: Verified Simultaneous Movement vs Stationary vs UNKNOWN")
    ax.grid(axis="y", alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(FIGS / "fig01_verified_fleet_states.png", dpi=150); plt.close(fig)

    dem = load_dem_bin(DEM_BIN); rd = json.loads(REGION_DEF.read_text())
    pick = [t for t in ("J1_baseline", "J1_t58_a5", "J2_baseline", "J2_t58_a5") if t in trajs] or list(trajs.keys())[:4]
    nrows = 1 if len(pick) <= 2 else 2
    fig, axes = plt.subplots(nrows, min(2, max(1, len(pick))), figsize=(13, 3.8 * nrows + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, tag in zip(axes.flat, pick):
        ax.imshow(dem, origin="lower", extent=[-450, 450, -150, 150], cmap="terrain", alpha=0.65, aspect="auto")
        for b, info in rd["regions"].items():
            poly = info["polygon"] + [info["polygon"][0]]
            ax.plot([p[0] for p in poly], [p[1] for p in poly], "k--", lw=0.8, alpha=0.6)
        cols = {"alpha": "#2563eb", "beta": "#dc2626", "gamma": "#16a34a"}
        for b, xy in trajs[tag].items():
            if len(xy): ax.plot(xy[:, 0], xy[:, 1], lw=1.4, color=cols.get(b, "k"), label=b); ax.scatter(xy[0, 0], xy[0, 1], c="white", edgecolors="k", s=24, zorder=5)
        ax.set_title(tag, fontsize=10); ax.set_xlim(-450, 450); ax.set_ylim(-150, 150)
    for ax in axes.flat[len(pick):]: ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    if h: fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True)
    fig.suptitle("Task 58: Whole-Map Static 3-Region Trajectories over DEM Elevation", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(FIGS / "fig02_dem_trajectories.png", dpi=150); plt.close(fig)

    by_t_cov = {t: sum(float(r["ref_cov_m2"] or 0) for r in prod_rows if r["tag"] == t) for t in tags}
    by_t_path = {t: sum(float(r["phys_path_m"] or 0) for r in prod_rows if r["tag"] == t) for t in tags}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(x, [by_t_cov[t] for t in tags], color=["#64748b" if "baseline" in t else "#0ea5e9" for t in tags])
    ax1.set_xticks(x); ax1.set_xticklabels(tags, rotation=35, ha="right", fontsize=8); ax1.set_ylabel("GT-Ref LiDAR Area (m^2)"); ax1.set_title("Combined GT-Ref Coverage"); ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x, [by_t_path[t] for t in tags], color=["#64748b" if "baseline" in t else "#10b981" for t in tags])
    ax2.set_xticks(x); ax2.set_xticklabels(tags, rotation=35, ha="right", fontsize=8); ax2.set_ylabel("Combined GT Path (m)"); ax2.set_title("Combined Physical Path"); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig03_coverage_and_path.png", dpi=150); plt.close(fig)

    lines = [
        "# Task 58 — Local Mobility Feasibility, Physical Recovery & Sustained Patrol",
        "",
        f"- **Sessions:** `{metrics['session_count']}` · **Replay v17:** `{metrics['replay_v17_pass_count']}/{metrics['session_count']}` · **Consistency v3:** `{metrics['consistency_v3_pass_count']}/{metrics['session_count']}` · **Blank revisits:** `{metrics['blank_revisit_rows']}`",
        "",
        "| Split | Variant | Sess | Window (s) | MOV_3 (s) | MOV_0 (s) | UNK (s) | Suc/Tot | <=2 m | Path (m) | Mov (s) | GT-Ref Cov (m^2) | Zero-Mov | NW | Cross | Clamps |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ho_rows:
        lines.append(f"| {r['split']} | `{r['variant']}` | {r['sessions']} | {r['window_s']:.1f} | {r['MOV_3_VERIFIED_s']:.1f} | {r['MOV_0_VERIFIED_s']:.1f} | {r['UNKNOWN_FLEET_STATE_s']:.1f} | {r['stoch_suc']}/{r['stoch_total']} | {r['le2m']} | {r['path_m']:.1f} | {r['mov_s']:.1f} | {r['ref_cov_m2']:.0f} | {r['zero_motion_robot_runs']} | {r['nw_events']} | {r['crossings']} | {r['emcon_clamps']} |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"=== TASK 58 REPORT DONE: {len(sessions)} sessions, v17={metrics['replay_v17_pass_count']}/{len(sessions)}, blank_rev={metrics['blank_revisit_rows']} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
