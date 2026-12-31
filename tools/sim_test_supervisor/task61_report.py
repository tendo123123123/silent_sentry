#!/usr/bin/env python3
"""Task 61 P7: Generate 9 focused, publication-grade figures + metrics.json."""
from __future__ import annotations

import bisect
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task61_system_integrity_and_localization_audit"
FIG = OUT / "figures"
T60_RUN = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability/runs/T60_campaign_20261231T041829Z"
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_measurement import bracketed_pose_ns, dedup_pose_records_ns  # noqa: E402


def _save(fig: plt.Figure, name: str, saved: list[str]) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=140)
    plt.close(fig)
    saved.append(name)


def _gt_at(dp, ds, t_s):
    bp = bracketed_pose_ns(dp, ds, int(round(t_s * 1e9)))
    return (float(bp["x"]), float(bp["y"])) if bp["valid"] else None


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    C_OK, C_WARN, C_BAD, C_BLUE, C_GREY = "#2a9d8f", "#f4a261", "#e76f51", "#457b9d", "#6c757d"

    # 1. Physical stop timelines (all 8 stop_v5 failures!)
    sfail = list(csv.DictReader((OUT / "stop_failure_reconstruction.csv").open()))
    fig, axs = plt.subplots(2, 4, figsize=(13.5, 6.2), sharex=False)
    for ax, r in zip(axs.flat, sfail):
        sd = T60_RUN / r["session"]
        tr = json.loads((sd / f"{r['robot']}_trace.json").read_text())
        sr = float(tr["final_stop_request_sim_s"])
        wh = [(float(x[0]) - sr, abs(float(x[1]))) for x in tr["wheel_mag_hist"] if (sr - 2.0) <= float(x[0]) <= (sr + 12.0)]
        if wh:
            ax.plot([x[0] for x in wh], [x[1] for x in wh], color=C_BLUE, lw=1.2)
        ax.axvline(0.0, color=C_BAD, ls="--", lw=0.9, label="stop_req")
        ax.axvspan(8.0, 10.0, color=C_WARN, alpha=0.22, label="v5 [8,10]s")
        ax.axhline(0.05, color="k", ls=":", lw=0.8)
        col = C_WARN if "GAP" in r["classification"] or "MISSING" in r["classification"] else C_OK
        ax.set_title(f"{r['session']}/{r['robot']}\n({r['stop_v5_reason'].replace('_',' ')})", fontsize=8, color="k")
        ax.set_xlim(-2, 12); ax.set_xlabel("t - stop_req (s)", fontsize=7.5); ax.set_ylabel("|w| (rad/s)", fontsize=7.5)
        ax.grid(alpha=0.25)
    axs.flat[0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle("01 — Physical Stop Timelines for All 8 stop_v5 Failures (0 Genuine Stopping Defects)", fontsize=11)
    _save(fig, "01_physical_stop_timelines.png", saved)

    # 2. Recording completeness (J1_t60_a3 pose gaps vs J2_t60_a3 clean)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, sess in zip(axs, ["J1_t60_a3", "J2_t60_a3"]):
        sd = T60_RUN / sess
        mw = json.loads((sd / "summary.json").read_text())["mission_window_ns"]
        ws_s = mw["mission_start_ns"] * 1e-9
        we_s = mw["mission_end_ns"] * 1e-9
        for i, b in enumerate(["alpha", "beta", "gamma"]):
            raw = [json.loads(l) for l in (sd / f"{b}_pose.jsonl").read_text().splitlines() if l.strip()]
            ts = sorted(int(p["stamp_ns"]) * 1e-9 - ws_s for p in raw if ws_s <= int(p["stamp_ns"]) * 1e-9 <= we_s)
            if not ts: continue
            # Bin into 2 s intervals
            bins = np.zeros(300, dtype=bool)
            for t in ts:
                idx = min(299, max(0, int(t // 2.0)))
                bins[idx] = True
            for bi in range(300):
                c = C_OK if bins[bi] else C_BAD
                ax.barh(i, 2.0, left=bi * 2.0, height=0.55, color=c, edgecolor="none")
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["alpha", "beta", "gamma"])
        ax.set_xlim(0, 600); ax.set_xlabel("Mission time (s)")
        ax.set_title(f"{sess} — Pose Coverage (green=present, red=gap)")
    fig.suptitle("02 — Recording Completeness: J1_t60_a3 Mid-Mission Pose Gaps vs Clean J2_t60_a3")
    _save(fig, "02_recording_completeness.png", saved)

    # 3. Estimated vs Reference Trajectories (J2_t60_a3/alpha vs J1_t60_a3/beta control)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for ax, (sess, b, ttl) in zip(axs, [
        ("J2_t60_a3", "alpha", "J2_t60_a3/alpha (RMSE=22.78 m)"),
        ("J1_t60_a3", "beta", "Control: J1_t60_a3/beta (RMSE=0.93 m)"),
    ]):
        sd = T60_RUN / sess
        dp, ds = dedup_pose_records_ns([json.loads(l) for l in (sd / f"{b}_pose.jsonl").read_text().splitlines() if l.strip()])
        tr = json.loads((sd / f"{b}_trace.json").read_text())
        mw = json.loads((sd / "summary.json").read_text())["mission_window_ns"]
        ws_s, we_s = mw["mission_start_ns"] * 1e-9, mw["mission_end_ns"] * 1e-9
        gxs = [float(p["x"]) for p, s in zip(dp, ds) if ws_s <= s * 1e-9 <= we_s][::10]
        gys = [float(p["y"]) for p, s in zip(dp, ds) if ws_s <= s * 1e-9 <= we_s][::10]
        exs = [float(x["x"]) for x in tr["tf_provenance"] if ws_s <= float(x["requested_sim_s"]) <= we_s]
        eys = [float(x["y"]) for x in tr["tf_provenance"] if ws_s <= float(x["requested_sim_s"]) <= we_s]
        ax.plot(gxs, gys, color=C_OK, lw=1.4, label="GT Reference")
        ax.plot(exs, eys, color=C_BAD, lw=1.2, ls="--", label="Map-Frame Estimate (TF)")
        ax.set_title(ttl); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.legend(fontsize=8); ax.grid(alpha=0.25); ax.axis("equal")
    fig.suptitle("03 — Estimated vs Reference Trajectories (Diverged vs Nominal Control)")
    _save(fig, "03_estimated_vs_ref_trajectories.png", saved)

    # 4 & 5. Localization error vs time & vs cumulative distance (6 high-error + 1 control)
    targets = [
        ("J2_t60_a3", "alpha", C_BAD), ("J2_baseline", "alpha", "#b5179e"),
        ("J1_baseline", "gamma", C_WARN), ("J3_baseline", "alpha", C_BLUE),
        ("J3_t60_a3", "alpha", "#577590"), ("J3_t60_a3", "gamma", "#90be6d"),
        ("J1_t60_a3", "beta", C_OK),
    ]
    fig_t, ax_t = plt.subplots(figsize=(10.4, 4.6))
    fig_d, ax_d = plt.subplots(figsize=(10.4, 4.6))
    for sess, b, col in targets:
        sd = T60_RUN / sess
        dp, ds = dedup_pose_records_ns([json.loads(l) for l in (sd / f"{b}_pose.jsonl").read_text().splitlines() if l.strip()])
        tr = json.loads((sd / f"{b}_trace.json").read_text())
        mw = json.loads((sd / "summary.json").read_text())["mission_window_ns"]
        ws_s, we_s = mw["mission_start_ns"] * 1e-9, mw["mission_end_ns"] * 1e-9
        ts_p, ds_p, es_p = [], [], []
        prev = None; cd = 0.0
        for x in tr["tf_provenance"]:
            t = float(x["requested_sim_s"])
            if not (ws_s <= t <= we_s): continue
            g = _gt_at(dp, ds, t)
            if g is None: continue
            if prev is not None: cd += math.hypot(g[0] - prev[0], g[1] - prev[1])
            prev = g
            ts_p.append(t - ws_s); ds_p.append(cd); es_p.append(math.hypot(float(x["x"]) - g[0], float(x["y"]) - g[1]))
        lbl = f"{sess}/{b}" + (" (ctrl)" if sess == "J1_t60_a3" else "")
        ax_t.plot(ts_p, es_p, color=col, lw=1.25, label=lbl)
        ax_d.plot(ds_p, es_p, color=col, lw=1.25, label=lbl)
    ax_t.axhline(2.0, color="k", ls="--", lw=0.8)
    ax_t.set_xlabel("Mission time (s)"); ax_t.set_ylabel("Position error (m)")
    ax_t.set_title("04 — Localization Position Error vs Mission Time")
    ax_t.legend(fontsize=7.5, ncol=2); ax_t.grid(alpha=0.25)
    _save(fig_t, "04_localization_error_vs_time.png", saved)
    ax_d.axhline(2.0, color="k", ls="--", lw=0.8)
    ax_d.set_xlabel("Cumulative GT distance (m)"); ax_d.set_ylabel("Position error (m)")
    ax_d.set_title("05 — Localization Position Error vs Distance Traveled")
    ax_d.legend(fontsize=7.5, ncol=2); ax_d.grid(alpha=0.25)
    _save(fig_d, "05_localization_error_vs_distance.png", saved)

    # 6. Moving vs Stationary RMSE (THE headline Task 61 discovery!)
    lrows = list(csv.DictReader((OUT / "localization_error_breakdown.csv").open()))
    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in lrows]
    x = np.arange(len(lrows))
    mv = [float(r["moving_rmse_m"] or 0.0) for r in lrows]
    st = [float(r["stationary_rmse_m"] or 0.0) for r in lrows]
    ax.bar(x - 0.19, mv, width=0.36, color=C_OK, label="Moving RMSE (m)")
    ax.bar(x + 0.19, st, width=0.36, color=C_BAD, label="Stationary RMSE (m)")
    ax.axhline(2.0, color="k", ls="--", lw=0.8, label="2.0 m threshold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylabel("RMSE (m)"); ax.set_title("06 — Moving vs Stationary Localization RMSE (5/6 Divergences Surge While Stationary!)")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    _save(fig, "06_moving_vs_stationary_error.png", saved)

    # 7. Exact vs Fallback TF across all 18 fleet robot-runs
    trows = [r for r in csv.DictReader((OUT / "transform_provenance.csv").open()) if not r["session"].startswith("BETA")]
    fig, ax = plt.subplots(figsize=(10.6, 4.2))
    lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in trows]
    fbs = [int(r["n_fallback"]) for r in trows]
    bars = ax.bar(np.arange(len(trows)), fbs, color=C_WARN, width=0.62)
    for b, v in zip(bars, fbs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(trows))); ax.set_xticklabels(lbls, rotation=50, ha="right", fontsize=6.8)
    ax.set_ylabel("Fallback TF samples (out of ~1200)"); ax.set_title("07 — Fallback TF Samples per Fleet Robot-Run (All High-Error Runs Had 0 In-Window)")
    ax.set_ylim(0, max(fbs + [1]) + 1.5); ax.grid(axis="y", alpha=0.25)
    _save(fig, "07_exact_vs_fallback_tf.png", saved)

    # 8. Physical arrival discrepancies (est vs GT phys_end on SUCCEEDED actions)
    arows = [r for r in csv.DictReader((OUT / "physical_arrival_reconciliation.csv").open()) if r["est_err_near_res_m"] not in ("", None) and r["phys_end_m"] not in ("", None)]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    xs = [float(r["est_err_near_res_m"]) for r in arows]
    ys = [float(r["phys_end_m"]) for r in arows]
    ax.scatter(xs, ys, c=[C_BAD if y > 2.0 else C_OK for y in ys], s=28, alpha=0.8)
    ax.axhline(2.0, color=C_BAD, ls="--", lw=0.9, label="2.0 m physical threshold")
    ax.axvline(2.0, color=C_BLUE, ls=":", lw=0.9, label="2.0 m estimated threshold")
    # Annotate w002 and w009
    for r in arows:
        if r["session"] == "J3_t60_a3" and r["robot"] == "gamma" and str(r["wp_id"]).endswith(("w002", "w009")):
            ax.annotate(str(r["wp_id"])[-4:], (float(r["est_err_near_res_m"]), float(r["phys_end_m"])), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Estimated distance to goal near result (m)")
    ax.set_ylabel("Actual GT physical error at result (m)")
    ax.set_title("08 — SUCCEEDED Actions: Estimated vs Actual Physical Arrival Error")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    _save(fig, "08_physical_arrival_discrepancies.png", saved)

    # 9. Whole-system requirements traceability status
    rrows = list(csv.DictReader((OUT / "system_requirements_traceability.csv").open()))
    cats: dict[str, int] = {}
    for r in rrows:
        cats[r["status"]] = cats.get(r["status"], 0) + 1
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    order = ["SUPPORTED", "PARTIALLY SUPPORTED", "IMPLEMENTED_NOT_VALIDATED"]
    ks = [k for k in order if k in cats] + [k for k in cats if k not in order]
    vs = [cats[k] for k in ks]
    cols = [C_OK if k == "SUPPORTED" else (C_WARN if k == "PARTIALLY SUPPORTED" else C_GREY) for k in ks]
    bars = ax.barh(np.arange(len(ks)), vs, color=cols, height=0.55)
    for b, v in zip(bars, vs):
        ax.text(v + 0.12, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9)
    ax.set_yticks(np.arange(len(ks))); ax.set_yticklabels(ks, fontsize=9)
    ax.set_xlabel("Original requirements (n=14)")
    ax.set_title("09 — Whole-System Requirements Verification Status (REQ-01..REQ-14)")
    ax.set_xlim(0, max(vs) + 1.5); ax.grid(axis="x", alpha=0.25)
    _save(fig, "09_system_requirements_status.png", saved)

    # Compact metrics.json
    rv20 = json.loads((OUT / "replay_verification.json").read_text()) if (OUT / "replay_verification.json").exists() else {}
    reg = json.loads((OUT / "regression_test_results.json").read_text()) if (OUT / "regression_test_results.json").exists() else {}
    p5 = json.loads((OUT / "p5_live_controls.json").read_text()) if (OUT / "p5_live_controls.json").exists() else {}
    metrics = {
        "schema_version": "task61_metrics_v1",
        "reference_commit": "ccd4030ecf0c1fe91ef71158b7c59be03459202b",
        "task60_strict_v19_pass": {"total": "4/9", "fleet": "1/6", "beta": "3/3"},
        "task60_stop_reconciliation": {
            "all_21": {"legacy": 21, "stop_v5": 13, "v19_stop": 13},
            "fleet_18": {"legacy": 18, "stop_v5": 10, "v19_stop": 10},
            "genuine_stopping_defects": 0,
            "braking_transients": 4,
            "wheel_teardown_gaps": 4,
        },
        "j2_j3_excluding_j1": {
            "baseline": {"stoch_total": 42, "stoch_succeeded": 29, "le2": 27, "cov_m2": 11236.0, "safe_hold_s": 175.94, "path_m": 752.225},
            "t60_a3": {"stoch_total": 47, "stoch_succeeded": 34, "le2": 22, "cov_m2": 9624.0, "safe_hold_s": 876.90, "path_m": 753.524},
        },
        "replay_v20_on_t60": {
            "PASS": sum(1 for v in rv20.values() if v["overall_verdict"] == "PASS"),
            "PARTIAL": sum(1 for v in rv20.values() if v["overall_verdict"] == "PARTIAL"),
            "FAIL": sum(1 for v in rv20.values() if v["overall_verdict"] == "FAIL"),
        },
        "p5_live_controls_ok": all(c.get("ok") for c in (p5.get("controls") or [])) if p5 else None,
        "regression_passed": reg.get("passed"),
        "regression_total": reg.get("total"),
        "requirements_status": cats,
        "figures": saved,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Generated {len(saved)} figures & metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
