#!/usr/bin/env python3
"""Task 60 P11/P12: Generate ALL compact CSVs, JSONs, fresh-process Replay v19
verification, cross-file consistency checks, and 24 evidence-based PNG figures.

Combines:
  - Diagnostic single-robot BETA controls (separate table, never mixed into fleet aggregates!)
  - Paired J1-J3 3-robot whole-map fleet campaign (baseline vs t60_a3)
  - Retained Task 59 J1-J3 comparison (baseline & t59_a3)
  - Retained Task 60 M1/M2/M3 artifacts (P0 audit, fault matrix E1-E14, J3/beta reconstruction)
"""
from __future__ import annotations

import argparse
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
OUT = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability"
FIG_DIR = OUT / "figures"
T59_OUT = REPO / "docs/validation/task59_actuation_integrity_and_mobility"
T59_RUN = T59_OUT / "runs/T59_campaign_20261230T165229Z"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _run_fresh_v19(sdir: Path, require_sensor: bool = True) -> dict[str, Any]:
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task60_replay_v19.py"), str(sdir)]
    if require_sensor:
        cmd.append("--require-sensor")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"ok": False, "errors": [f"rc={p.returncode}", p.stderr[:240]]}


def _load_t59_fleet_rows() -> list[dict[str, Any]]:
    rows = []
    if not T59_RUN.exists():
        return rows
    for sd in sorted(T59_RUN.glob("J*_*")):
        sj = sd / "task59_summary.json"
        if not sj.exists():
            continue
        d = json.loads(sj.read_text())
        for b, r in d["per_robot"].items():
            rows.append({
                "campaign": "T59", "session": d["session"], "group": d["group"],
                "variant": d["variant"], "robot": b,
                "stoch_total": r["stoch_total"], "stoch_succeeded": r["stoch_succeeded"],
                "stoch_aborted": r["stoch_aborted"], "stoch_suc_le2m": r["stoch_suc_le2m"],
                "stoch_suc_le1m": r["stoch_suc_le1m"], "phys_path_m": r["phys_path_m"],
                "phys_moving_s": r["phys_moving_s"], "safe_hold_s": r["safe_hold_s"],
                "rec_total": r["rec_total"], "rec_succeeded": r["rec_succeeded"],
                "cov_m2": (r.get("coverage") or {}).get("ref_in_region_m2", 0.0),
                "rmse_m": r.get("rmse_m"), "crossings": r["crossings"],
                "zero_motion_run": int(bool(r["zero_motion_run"])),
                "stop_verified": int(bool(r["final_stop_verified"])),
            })
    return rows


def _save(fig: plt.Figure, name: str, saved: list[str]) -> None:
    fig.tight_layout()
    p = FIG_DIR / name
    fig.savefig(p, dpi=140)
    plt.close(fig)
    saved.append(name)


def _make_24_figures(
    *,
    beta_rows: list[dict[str, Any]],
    fleet_prod: list[dict[str, Any]],
    fleet_sim: list[dict[str, Any]],
    arr_rows: list[dict[str, Any]],
    rec_rows: list[dict[str, Any]],
    cov_rows: list[dict[str, Any]],
    emcon_rows: list[dict[str, Any]],
    t59_rows: list[dict[str, Any]],
    replay_map: dict[str, Any],
    campaign_dir: Path,
) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    C0, C1, C2, C3 = "#6c757d", "#457b9d", "#2a9d8f", "#e76f51"

    # Helper to aggregate by (campaign, variant)
    def agg_var(rows, var_filter):
        sub = [r for r in rows if var_filter(r)]
        tot = sum(int(r["stoch_total"]) for r in sub)
        suc = sum(int(r["stoch_succeeded"]) for r in sub)
        le2 = sum(int(r["stoch_suc_le2m"]) for r in sub)
        le1 = sum(int(r["stoch_suc_le1m"]) for r in sub)
        return {
            "n_runs": len(sub), "tot": tot, "suc": suc, "le2": le2, "le1": le1,
            "path": sum(float(r["phys_path_m"]) for r in sub),
            "mov": sum(float(r["phys_moving_s"]) for r in sub),
            "sh": sum(float(r["safe_hold_s"]) for r in sub),
            "cov": sum(float(r["cov_m2"]) for r in sub),
            "rec_t": sum(int(r["rec_total"]) for r in sub),
            "rec_s": sum(int(r["rec_succeeded"]) for r in sub),
            "le2_disp": le2 / tot if tot else 0.0,
            "le2_suc": le2 / suc if suc else 0.0,
        }

    # 01: T60 P0 Audit Outcomes
    p0_csv = OUT / "independent_audit.csv"
    if p0_csv.exists():
        pr = list(csv.DictReader(p0_csv.open()))
        cats: dict[str, int] = {}
        for r in pr:
            v = r.get("verdict") or r.get("status") or "OTHER"
            cats[v] = cats.get(v, 0) + 1
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        ks, vs = list(cats.keys()), [cats[k] for k in cats]
        bars = ax.bar(ks, vs, color=[C2, "#f4a261", C3][:len(ks)], width=0.55)
        for b, v in zip(bars, vs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Findings count (P0.1–P0.22)")
        ax.set_title("01 — Task 60 Independent P0 Audit of Task 59")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "01_p0_audit_verdicts.png", saved)

    # 02: E1-E14 Deterministic Fault Matrix
    fm_csv = OUT / "fault_matrix_e1_e14.csv"
    if fm_csv.exists():
        fr = list(csv.DictReader(fm_csv.open()))
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        x = np.arange(len(fr))
        lats = [float(r["detection_latency_s"] or 0.0) for r in fr]
        cols = [C2 if int(r["passed"]) == 1 else C3 for r in fr]
        ax.bar(x, lats, color=cols, width=0.65)
        ax.set_xticks(x); ax.set_xticklabels([r["case"] for r in fr], fontsize=9)
        ax.set_ylabel("Detection latency (s)")
        ax.set_title("02 — Deterministic Actuation Fault Matrix E1–E14 (14/14 Pass, Test Doubles)")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "02_fault_matrix_e1_e14.png", saved)

    # 03: Replay v19 Strict Audit (Task 59 vs Task 60)
    t59_rv_path = OUT / "replay_v19_task59_audit.json"
    t59_pass = t59_fail = 0
    if t59_rv_path.exists():
        trv = json.loads(t59_rv_path.read_text())
        for _, v in (trv.get("sessions") or trv).items():
            if isinstance(v, dict) and "ok" in v:
                if v["ok"]: t59_pass += 1
                else: t59_fail += 1
    t60_pass = sum(1 for v in replay_map.values() if v.get("ok"))
    t60_fail = sum(1 for v in replay_map.values() if not v.get("ok"))
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(2)
    ax.bar(x - 0.17, [t59_pass, t60_pass], width=0.32, label="Strict v19 PASS", color=C2)
    ax.bar(x + 0.17, [t59_fail, t60_fail], width=0.32, label="Strict v19 FAIL", color=C3)
    ax.set_xticks(x); ax.set_xticklabels(["Retained Task 59\n(n=6)", f"Task 60 Sessions\n(n={t60_pass+t60_fail})"])
    ax.set_ylabel("Sessions")
    ax.set_title("03 — Standalone Replay v19 Strict Verification Outcomes")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _save(fig, "03_replay_v19_outcomes.png", saved)

    # 04: Single-robot BETA1-BETA3 Diagnostic Controls (separate from fleet!)
    if beta_rows:
        fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.0))
        lbls = [r["session"] for r in beta_rows]
        x = np.arange(len(lbls))
        paths = [float(r["phys_path_m"]) for r in beta_rows]
        le2s = [int(r["stoch_suc_le2m"]) for r in beta_rows]
        b0 = axs[0].bar(x, paths, color=[C0, C2, C3][:len(x)], width=0.58)
        for rect, v in zip(b0, paths):
            axs[0].text(rect.get_x()+rect.get_width()/2, v+0.8, f"{v:.1f} m", ha="center", va="bottom", fontsize=8.5)
        axs[0].set_xticks(x); axs[0].set_xticklabels(lbls, fontsize=8.5); axs[0].set_ylabel("GT Path (m)")
        axs[0].set_title("BETA Diagnostic Controls — Path Length"); axs[0].grid(axis="y", alpha=0.3)
        b1 = axs[1].bar(x, le2s, color=[C0, C2, C3][:len(x)], width=0.58)
        for rect, v in zip(b1, le2s):
            axs[1].text(rect.get_x()+rect.get_width()/2, v+0.1, str(v), ha="center", va="bottom", fontsize=9)
        axs[1].set_xticks(x); axs[1].set_xticklabels(lbls, fontsize=8.5); axs[1].set_ylabel("<=2 m Arrivals")
        axs[1].set_title("BETA Controls — Arrivals (180 s, seed 4721)", fontsize=10); axs[1].grid(axis="y", alpha=0.3)
        fig.suptitle("04 — Single-Robot J3/beta Diagnostics (Excluded From Fleet Totals)")
        _save(fig, "04_beta_diagnostic_controls.png", saved)

    # 05: T59 vs T60 Paired Aggregate Comparison
    a_t59_b = agg_var(t59_rows, lambda r: r["variant"] == "baseline")
    a_t59_t = agg_var(t59_rows, lambda r: r["variant"] == "t59_a3")
    a_t60_b = agg_var(fleet_prod, lambda r: r["variant"] == "baseline")
    a_t60_t = agg_var(fleet_prod, lambda r: r["variant"] == "t60_a3")
    groups = [("T59\nbase", a_t59_b), ("T59\nt59_a3", a_t59_t), ("T60\nbase", a_t60_b), ("T60\nt60_a3", a_t60_t)]
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 6.8))
    xs = np.arange(len(groups))
    gl = [g[0] for g in groups]
    for ax, key, yl, title in [
        (axs[0, 0], "path", "Meters", "Total GT Path Length (9 robot-runs)"),
        (axs[0, 1], "cov", "m²", "Total Sensor Coverage (9 robot-runs)"),
        (axs[1, 0], "le2", "Count", "Accurate Arrivals (<=2 m)"),
        (axs[1, 1], "sh", "Seconds", "Total SAFE_HOLD Duration"),
    ]:
        vs = [g[1][key] for g in groups]
        bars = ax.bar(xs, vs, color=[C0, C1, "#8d99ae", C2], width=0.58)
        ax.set_ylim(0, max(vs + [1.0]) * 1.18)
        for rect, v in zip(bars, vs):
            ax.text(rect.get_x()+rect.get_width()/2, v+max(0.1, max(vs)*0.02), f"{v:.0f}" if key != "le2" else f"{int(v)}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels(gl, fontsize=8.5); ax.set_ylabel(yl); ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("05 — Task 59 vs Task 60 Paired J1–J3 Aggregate Comparison")
    _save(fig, "05_t59_vs_t60_aggregate.png", saved)

    # 06-08: Per-sector breakdown (Alpha, Beta, Gamma) path / coverage / <=2m
    bots = ["alpha", "beta", "gamma"]
    for idx, (metric, title, yl, fname) in enumerate([
        ("phys_path_m", "06 — Sector-Level GT Path Length (T60 Baseline vs t60_a3)", "Meters", "06_sector_path_length.png"),
        ("cov_m2", "07 — Sector-Level Sensor Coverage (T60 Baseline vs t60_a3)", "m²", "07_sector_coverage.png"),
        ("stoch_suc_le2m", "08 — Sector-Level <=2 m Arrivals (T60 Baseline vs t60_a3)", "Count", "08_sector_arrivals_le2m.png"),
    ]):
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        x = np.arange(len(bots))
        vb = [sum(float(r[metric]) for r in fleet_prod if r["robot"] == b and r["variant"] == "baseline") for b in bots]
        vt = [sum(float(r[metric]) for r in fleet_prod if r["robot"] == b and r["variant"] == "t60_a3") for b in bots]
        ax.bar(x - 0.18, vb, width=0.34, label="T60 baseline", color=C0)
        ax.bar(x + 0.18, vt, width=0.34, label="T60 t60_a3", color=C2)
        for i in range(len(bots)):
            ax.text(i - 0.18, vb[i] + max(0.05, max(vb + vt + [1]) * 0.02), f"{vb[i]:.0f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + 0.18, vt[i] + max(0.05, max(vb + vt + [1]) * 0.02), f"{vt[i]:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([b.title() for b in bots])
        ax.set_ylabel(yl); ax.set_title(title); ax.legend(); ax.grid(axis="y", alpha=0.3)
        _save(fig, fname, saved)

    # 09: Precision rates (le2/dispatched vs le2|succeeded)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(groups))
    p_disp = [100.0 * g[1]["le2_disp"] for g in groups]
    p_suc = [100.0 * g[1]["le2_suc"] for g in groups]
    ax.bar(x - 0.18, p_disp, width=0.34, label="<=2 m / Dispatched (%)", color=C1)
    ax.bar(x + 0.18, p_suc, width=0.34, label="<=2 m | SUCCEEDED (%)", color=C2)
    ax.set_ylim(0, 108); ax.set_xticks(x); ax.set_xticklabels(gl)
    ax.set_ylabel("Percent (%)"); ax.set_title("09 — Arrival Accuracy Rates (Separating Denominators)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _save(fig, "09_arrival_accuracy_rates.png", saved)

    # 10: Fleet Simultaneous Activity (MOV_0/1/2/3 + UNKNOWN)
    if fleet_sim:
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        sl = [r["session"] for r in fleet_sim]
        x = np.arange(len(sl))
        bot = np.zeros(len(sl))
        for k, col in [("MOV_3_VERIFIED_s", C2), ("MOV_2_VERIFIED_s", "#8ab17d"), ("MOV_1_VERIFIED_s", "#e9c46a"), ("MOV_0_VERIFIED_s", C3), ("UNKNOWN_FLEET_STATE_s", C0)]:
            vs = np.array([float(r.get(k, 0.0)) for r in fleet_sim])
            ax.bar(x, vs, bottom=bot, label=k, color=col, width=0.6)
            bot += vs
        ax.set_xticks(x); ax.set_xticklabels(sl, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Sim seconds"); ax.set_title("10 — Task 60 Simultaneous Fleet Movement (J1–J3)", pad=26)
        ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False)
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "10_fleet_simultaneous_activity.png", saved)

    # 11: Per-session GT Path Length paired
    if fleet_sim:
        sl = [r["session"] for r in fleet_sim]
        fig, ax = plt.subplots(figsize=(9.2, 4.2))
        x = np.arange(len(sl))
        vs = [sum(float(r["phys_path_m"]) for r in fleet_prod if r["session"] == s) for s in sl]
        cs = [C0 if "baseline" in s else C2 for s in sl]
        bars = ax.bar(x, vs, color=cs, width=0.58)
        for rect, v in zip(bars, vs):
            ax.text(rect.get_x()+rect.get_width()/2, v+2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(sl, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Meters (sum across 3 robots)"); ax.set_title("11 — Per-Session Physical Path Length")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "11_per_session_path_length.png", saved)

    # 12: Per-session Moving vs Stationary vs Unknown time
    if fleet_prod and fleet_sim:
        sl = [r["session"] for r in fleet_sim]
        fig, ax = plt.subplots(figsize=(9.2, 4.2))
        x = np.arange(len(sl))
        mv = np.array([sum(float(r["phys_moving_s"]) for r in fleet_prod if r["session"] == s) for s in sl])
        st = np.array([sum(float(r["phys_stationary_s"]) for r in fleet_prod if r["session"] == s) for s in sl])
        uk = np.array([sum(float(r["phys_unknown_s"]) for r in fleet_prod if r["session"] == s) for s in sl])
        ax.bar(x, mv, color=C2, label="Moving")
        ax.bar(x, st, bottom=mv, color="#e9c46a", label="Stationary")
        ax.bar(x, uk, bottom=mv+st, color=C0, label="Unknown")
        ax.set_xticks(x); ax.set_xticklabels(sl, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Sim seconds (sum across 3 robots)")
        ax.set_title("12 — Physical Motion vs Stationarity vs Unknown")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        _save(fig, "12_motion_state_breakdown.png", saved)

    # 13: SAFE_HOLD Duration per Robot-Run
    if fleet_prod:
        fig, ax = plt.subplots(figsize=(10.6, 4.2))
        lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in fleet_prod]
        x = np.arange(len(lbls))
        shs = [float(r["safe_hold_s"]) for r in fleet_prod]
        ax.bar(x, shs, color=[C3 if v > 0 else C2 for v in shs], width=0.65)
        ax.set_xticks(x); ax.set_xticklabels(lbls, rotation=55, ha="right", fontsize=6.5)
        ax.set_ylabel("SAFE_HOLD (sim-s)"); ax.set_title("13 — SAFE_HOLD Duration by Robot-Run")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "13_safe_hold_by_robot_run.png", saved)

    # 14: Recovery Attempts vs Successes
    if fleet_prod:
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        vs_t = [a_t59_b["rec_t"], a_t59_t["rec_t"], a_t60_b["rec_t"], a_t60_t["rec_t"]]
        vs_s = [a_t59_b["rec_s"], a_t59_t["rec_s"], a_t60_b["rec_s"], a_t60_t["rec_s"]]
        x = np.arange(4)
        ax.bar(x - 0.17, vs_t, width=0.32, label="Recovery Attempts", color="#f4a261")
        ax.bar(x + 0.17, vs_s, width=0.32, label="Recovery SUCCEEDED", color=C2)
        ax.set_xticks(x); ax.set_xticklabels(gl)
        ax.set_ylabel("Count"); ax.set_title("14 — Recovery Attempts vs Action Successes (T59 vs T60)")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        _save(fig, "14_recovery_attempts_vs_successes.png", saved)

    # 15: Action Outcome Stack (SUCCEEDED/ABORTED/CANCELED/UNRESOLVED)
    if fleet_prod:
        fig, ax = plt.subplots(figsize=(9.2, 4.2))
        sl = [r["session"] for r in fleet_sim]
        x = np.arange(len(sl))
        bot = np.zeros(len(sl))
        for k, col in [("stoch_succeeded", C2), ("stoch_aborted", C3), ("stoch_canceled", "#e9c46a"), ("stoch_unresolved", C0)]:
            vs = np.array([sum(int(r.get(k, 0)) for r in fleet_prod if r["session"] == s) for s in sl])
            ax.bar(x, vs, bottom=bot, label=k.replace("stoch_", "").upper(), color=col, width=0.58)
            bot += vs
        ax.set_xticks(x); ax.set_xticklabels(sl, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Stochastic waypoints"); ax.set_title("15 — Stochastic Action Status Breakdown")
        ax.legend(ncol=4, fontsize=8); ax.grid(axis="y", alpha=0.3)
        _save(fig, "15_action_status_breakdown.png", saved)

    # 16: Physical Arrival Error Histogram (SUCCEEDED actions)
    errs = [float(a["phys_err_m"]) for a in arr_rows if a["status"] == "SUCCEEDED" and a.get("phys_err_m") not in (None, "")]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    if errs:
        ax.hist(errs, bins=np.linspace(0, min(max(errs) + 0.5, 20.0), 25), color=C1, edgecolor="white")
        ax.axvline(2.0, color=C3, ls="--", lw=1.2, label="2.0 m threshold")
        ax.axvline(1.0, color=C2, ls="--", lw=1.2, label="1.0 m threshold")
        ax.legend()
    ax.set_xlabel("Terminal physical error (m)"); ax.set_ylabel("SUCCEEDED actions")
    ax.set_title("16 — Distribution of Terminal Physical Arrival Errors (v5)")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "16_physical_arrival_error_hist.png", saved)

    # 17: min_phys_err_m <= end_phys_err_m invariant check (P0.6 closure!)
    pairs = [(float(a["min_phys_err_m"]), float(a["phys_err_m"])) for a in arr_rows if a.get("min_phys_err_m") not in (None, "") and a.get("phys_err_m") not in (None, "")]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    if pairs:
        mx = max(max(p[0], p[1]) for p in pairs)
        ax.scatter([p[1] for p in pairs], [p[0] for p in pairs], s=22, alpha=0.75, color=C2)
        ax.plot([0, mx], [0, mx], "k--", lw=0.9, label="min = end (invariant bound)")
        ax.legend()
    ax.set_xlabel("end_phys_err_m"); ax.set_ylabel("min_phys_err_m")
    ax.set_title("17 — Measurement v5 Invariant: min_phys_err <= end_phys_err")
    ax.grid(alpha=0.3)
    _save(fig, "17_min_vs_end_error_invariant.png", saved)

    # 18: Localization RMSE by Robot-Run
    if fleet_prod:
        fig, ax = plt.subplots(figsize=(10.6, 4.2))
        lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in fleet_prod]
        rmses = [float(r["rmse_m"]) if r.get("rmse_m") not in (None, "") else 0.0 for r in fleet_prod]
        ax.bar(np.arange(len(lbls)), rmses, color=C1, width=0.65)
        ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, rotation=55, ha="right", fontsize=6.5)
        ax.set_ylabel("Combined RMSE (m)"); ax.set_title("18 — Localization RMSE per Robot-Run")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "18_localization_rmse_by_run.png", saved)

    # 19: EMCON Max Wheel Speed & Preflight Restarts
    if emcon_rows:
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2))
        lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in emcon_rows]
        x = np.arange(len(lbls))
        mxw = [float(r["max_wheel_rad_s"]) if r["max_wheel_rad_s"] not in (None, "") else 0.0 for r in emcon_rows]
        pfr = [int(r["preflight_restarts"]) for r in emcon_rows]
        ax[0].bar(x, mxw, color=[C2 if w > 0.3 else C3 for w in mxw])
        ax[0].axhline(0.3, ls="--", color="k", lw=0.8)
        ax[0].set_xticks(x); ax[0].set_xticklabels(lbls, rotation=55, ha="right", fontsize=6.0)
        ax[0].set_ylabel("rad/s"); ax[0].set_title("Max Wheel Speed")
        ax[1].bar(x, pfr, color="#f4a261")
        ax[1].set_ylim(0, max(max(pfr + [0]) + 0.5, 1.5))
        ax[1].set_xticks(x); ax[1].set_xticklabels(lbls, rotation=55, ha="right", fontsize=6.0)
        ax[1].set_ylabel("Restarts"); ax[1].set_title("Synchronized Preflight Restarts")
        fig.suptitle("19 — EMCON Actuation Diagnostics Across Task 60 Runs")
        _save(fig, "19_emcon_actuation_diagnostics.png", saved)

    # 20: Sensor Coverage per Robot-Run
    if cov_rows:
        fig, ax = plt.subplots(figsize=(10.6, 4.2))
        lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in cov_rows]
        cv = [float(r["ref_in_region_m2"]) for r in cov_rows]
        ax.bar(np.arange(len(lbls)), cv, color=C1, width=0.65)
        ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, rotation=55, ha="right", fontsize=6.5)
        ax.set_ylabel("m² (2 m grid, GT-extrinsic)"); ax.set_title("20 — Clipped Window Sensor Coverage per Robot-Run")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "20_sensor_coverage_by_run.png", saved)

    # 21: Stop Verification Residual Drift (v5 overlapping window)
    if emcon_rows:
        fig, ax = plt.subplots(figsize=(10.2, 4.0))
        lbls = [f"{r['session'].replace('baseline','B').replace('t60_a3','A3')}\n{r['robot']}" for r in emcon_rows]
        drifts = [float(r["stop_drift_m"]) if r["stop_drift_m"] not in (None, "") else 0.0 for r in emcon_rows]
        cols = [C2 if int(r["stop_v5_verified"]) == 1 else C3 for r in emcon_rows]
        ax.bar(np.arange(len(lbls)), drifts, color=cols, width=0.65)
        ax.axhline(0.05, ls="--", color="k", lw=0.8, label="0.05 m rest threshold")
        ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, rotation=55, ha="right", fontsize=6.0)
        ax.set_ylabel("Post-stop drift (m)"); ax.set_title("21 — Post-Stop Residual Chassis Drift (v5 Raw Recompute)")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        _save(fig, "21_post_stop_drift_v5.png", saved)

    # 22: Inter-Robot Minimum Clearance per Fleet Session
    if fleet_sim:
        fig, ax = plt.subplots(figsize=(8.6, 4.0))
        sl = [r["session"] for r in fleet_sim]
        clrs = [float(r["inter_robot_min_clr_m"]) if r.get("inter_robot_min_clr_m") not in (None, "") else 0.0 for r in fleet_sim]
        bars = ax.bar(np.arange(len(sl)), clrs, color=C2, width=0.55)
        for rect, v in zip(bars, clrs):
            ax.text(rect.get_x()+rect.get_width()/2, v+0.2, f"{v:.1f} m", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(sl))); ax.set_xticklabels(sl, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Minimum clearance (m)"); ax.set_title("22 — Inter-Robot Minimum Surface Clearance")
        ax.grid(axis="y", alpha=0.3)
        _save(fig, "22_inter_robot_min_clearance.png", saved)

    # 23: XY Trajectories of Latest Paired J3 Session (alpha, beta, gamma)
    j3_dir = campaign_dir / "J3_t60_a3"
    if not j3_dir.exists():
        cands = sorted(campaign_dir.glob("J3_*"))
        j3_dir = cands[-1] if cands else campaign_dir
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for b, col in [("alpha", C1), ("beta", C2), ("gamma", C3)]:
        pp = j3_dir / f"{b}_pose.jsonl"
        if pp.exists():
            pts = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
            xs = [float(p["x"]) for p in pts[::10] if "x" in p]
            ys = [float(p["y"]) for p in pts[::10] if "y" in p]
            if xs:
                ax.plot(xs, ys, color=col, lw=1.1, label=b)
                ax.scatter([xs[0]], [ys[0]], color=col, marker="o", s=36)
                ax.scatter([xs[-1]], [ys[-1]], color=col, marker="x", s=42)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title(f"23 — Ground-Truth Trajectories ({j3_dir.name})")
    ax.axis("equal"); ax.legend(); ax.grid(alpha=0.3)
    _save(fig, "23_j3_gt_trajectories.png", saved)

    # 24: Regression Test Suite Breakdown (10 XML-backed suites, 789/789)
    reg_p = OUT / "regression_test_results.json"
    if reg_p.exists():
        rd = json.loads(reg_p.read_text())
        ss = rd["suites"]
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        names = [s["suite"] for s in ss]
        vals = [int(s["passed"]) for s in ss]
        bars = ax.barh(np.arange(len(names)), vals, color=[C1 if s["kind"] == "gtest" else C2 for s in ss])
        for rect, v in zip(bars, vals):
            ax.text(v + 3, rect.get_y() + rect.get_height() / 2, str(v), va="center", fontsize=8.5)
        ax.set_yticks(np.arange(len(names))); ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlabel("Passed tests (XML-backed, ROS_DOMAIN_ID=99)")
        ax.set_title(f"24 — Task 60 Regression Matrix ({rd['passed']}/{rd['total']} Passed @ {rd['code_commit'][:7]})")
        ax.grid(axis="x", alpha=0.3)
        _save(fig, "24_regression_matrix_xml.png", saved)

    return saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet-dir", default="", help="Defaults to latest T60_campaign_* with J* sessions")
    args = ap.parse_args()

    all_cdirs = sorted((OUT / "runs").glob("T60_campaign_*"))
    beta_rows: list[dict[str, Any]] = []
    fleet_prod: list[dict[str, Any]] = []
    fleet_sim: list[dict[str, Any]] = []
    arr_rows: list[dict[str, Any]] = []
    rec_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []
    emcon_rows: list[dict[str, Any]] = []
    replay_map: dict[str, Any] = {}
    fleet_cdir = Path(args.fleet_dir) if args.fleet_dir else None
    if fleet_cdir is None:
        for d in reversed(all_cdirs):
            if list(d.glob("J*_*")):
                fleet_cdir = d
                break

    for cdir in all_cdirs:
        for sdir in sorted(p for p in cdir.iterdir() if p.is_dir() and (p / "task60_summary.json").exists()):
            d = json.loads((sdir / "task60_summary.json").read_text())
            sname = d["session"]
            is_beta_diag = d.get("experiment_mode") == "diagnostic_single_robot" or sname.startswith("BETA")
            rv19 = _run_fresh_v19(sdir, require_sensor=True)
            replay_map[sname] = rv19
            mov = d.get("verified_fleet_movement_v3") or {}
            clr = d.get("inter_robot_min_clearance_m") or {}
            if not is_beta_diag:
                fleet_sim.append({
                    "session": sname, "group": d["group"], "variant": d["variant"],
                    "common_window_s": d["common_mission_window_s"],
                    "MOV_3_VERIFIED_s": mov.get("MOV_3_VERIFIED_s", 0.0),
                    "MOV_2_VERIFIED_s": mov.get("MOV_2_VERIFIED_s", 0.0),
                    "MOV_1_VERIFIED_s": mov.get("MOV_1_VERIFIED_s", 0.0),
                    "MOV_0_VERIFIED_s": mov.get("MOV_0_VERIFIED_s", 0.0),
                    "UNKNOWN_FLEET_STATE_s": mov.get("UNKNOWN_FLEET_STATE_s", 0.0),
                    "inter_robot_min_clr_m": clr.get("min_footprint_clearance_m") if isinstance(clr, dict) else None,
                    "replay_v19_ok": int(bool(rv19.get("ok"))),
                })
            for b, r in d["per_robot"].items():
                prow = {
                    "session": sname, "group": d["group"], "variant": d["variant"], "robot": b,
                    "mode": "diagnostic_single_robot" if is_beta_diag else "fleet",
                    "stoch_total": r["stoch_total"], "stoch_succeeded": r["stoch_succeeded"],
                    "stoch_aborted": r["stoch_aborted"], "stoch_canceled": r["stoch_canceled"],
                    "stoch_unresolved": r["stoch_unresolved"],
                    "stoch_suc_le2m": r["stoch_suc_le2m"], "stoch_suc_le1m": r["stoch_suc_le1m"],
                    "phys_path_m": r["phys_path_m"], "phys_moving_s": r["phys_moving_s"],
                    "phys_stationary_s": r["phys_stationary_s"], "phys_unknown_s": r["phys_unknown_s"],
                    "safe_hold_s": r["safe_hold_s"], "safe_hold_entered": int(bool(r["safe_hold_entered"])),
                    "rec_total": r["rec_total"], "rec_succeeded": r["rec_succeeded"],
                    "cov_m2": (r.get("coverage") or {}).get("ref_in_region_m2", 0.0),
                    "rmse_m": r.get("rmse_m"), "crossings": r["crossings"],
                    "speed_cap_violations": r["speed_cap_violations"],
                    "zero_motion_run": int(bool(r["zero_motion_run"])),
                    "stop_v5_verified": int(bool((r.get("stop_v5") or {}).get("verified"))),
                }
                if is_beta_diag:
                    beta_rows.append(prow)
                else:
                    fleet_prod.append(prow)
                    cov_rows.append({
                        "session": sname, "variant": d["variant"], "robot": b,
                        "ref_in_region_m2": (r.get("coverage") or {}).get("ref_in_region_m2", 0.0),
                    })
                    pf = r.get("preflight_actuation") or {}
                    ed = r.get("emcon_diag") or {}
                    sv5 = r.get("stop_v5") or {}
                    emcon_rows.append({
                        "session": sname, "robot": b, "max_wheel_rad_s": r.get("max_wheel_rad_s"),
                        "preflight_ok": int(bool(pf.get("ok"))), "preflight_restarts": int(pf.get("restarts", 0)),
                        "emcon_clamps": ed.get("actual_vel_clamps_total"),
                        "emcon_rt_faults": r.get("emcon_runtime_faults", 0),
                        "stop_v5_verified": int(bool(sv5.get("verified"))),
                        "stop_drift_m": sv5.get("chassis_drift_m"),
                    })
                tr = json.loads((sdir / f"{b}_trace.json").read_text())
                for a in tr.get("actions") or []:
                    is_rec = str(a.get("goal_kind", "")).startswith("recovery")
                    item = {
                        "session": sname, "variant": d["variant"], "robot": b,
                        "wp_id": a.get("wp_id"), "goal_kind": a.get("goal_kind"),
                        "status": a.get("status"), "min_phys_err_m": a.get("min_phys_err_m"),
                        "phys_err_m": a.get("phys_err_m"),
                    }
                    if is_rec:
                        rec_rows.append(item)
                    elif not is_beta_diag:
                        arr_rows.append(item)

    t59_rows = _load_t59_fleet_rows()
    _write_csv(OUT / "beta_diagnostic_controls.csv", beta_rows)
    _write_csv(OUT / "mission_productivity.csv", fleet_prod)
    _write_csv(OUT / "fleet_simultaneous_activity.csv", fleet_sim)
    _write_csv(OUT / "physical_arrival_results.csv", arr_rows)
    _write_csv(OUT / "recovery_results.csv", rec_rows)
    _write_csv(OUT / "sensor_coverage.csv", cov_rows)
    _write_csv(OUT / "emcon_actuation_diagnostics.csv", emcon_rows)

    # Check P0.6 invariant across all fleet actions
    inv_bad = sum(
        1 for a in arr_rows
        if a.get("min_phys_err_m") not in (None, "") and a.get("phys_err_m") not in (None, "")
        and float(a["min_phys_err_m"]) > float(a["phys_err_m"]) + 1e-4
    )
    cons = {
        "ok": (inv_bad == 0) and all(v.get("ok") for v in replay_map.values()),
        "min_gt_end_violations": inv_bad,
        "replay_v19_sessions_total": len(replay_map),
        "replay_v19_sessions_passed": sum(1 for v in replay_map.values() if v.get("ok")),
        "beta_diagnostic_sessions": len(beta_rows),
        "fleet_sessions": len(fleet_sim),
    }
    (OUT / "cross_file_consistency.json").write_text(json.dumps(cons, indent=2) + "\n")
    (OUT / "replay_verification.json").write_text(json.dumps(replay_map, indent=2) + "\n")

    def _sum_var(rows, v):
        sub = [r for r in rows if r["variant"] == v]
        tot = sum(int(r["stoch_total"]) for r in sub)
        suc = sum(int(r["stoch_succeeded"]) for r in sub)
        le2 = sum(int(r["stoch_suc_le2m"]) for r in sub)
        return {
            "robot_runs": len(sub), "stoch_total": tot, "stoch_succeeded": suc,
            "stoch_suc_le2m": le2, "stoch_suc_le1m": sum(int(r["stoch_suc_le1m"]) for r in sub),
            "le2_over_dispatched": round(le2 / tot, 4) if tot else None,
            "le2_given_succeeded": round(le2 / suc, 4) if suc else None,
            "phys_path_m": round(sum(float(r["phys_path_m"]) for r in sub), 3),
            "phys_moving_s": round(sum(float(r["phys_moving_s"]) for r in sub), 2),
            "safe_hold_s": round(sum(float(r["safe_hold_s"]) for r in sub), 2),
            "cov_m2": round(sum(float(r["cov_m2"]) for r in sub), 1),
            "rec_total": sum(int(r["rec_total"]) for r in sub),
            "rec_succeeded": sum(int(r["rec_succeeded"]) for r in sub),
            "crossings": sum(int(r["crossings"]) for r in sub),
            "zero_motion_runs": sum(int(r["zero_motion_run"]) for r in sub),
        }

    metrics = {
        "schema_version": "task60_metrics_v1",
        "beta_diagnostic_controls": beta_rows,
        "fleet_baseline": _sum_var(fleet_prod, "baseline"),
        "fleet_t60_a3": _sum_var(fleet_prod, "t60_a3"),
        "retained_t59_baseline": _sum_var(t59_rows, "baseline"),
        "retained_t59_t59_a3": _sum_var(t59_rows, "t59_a3"),
        "replay_v19_passed": cons["replay_v19_sessions_passed"],
        "replay_v19_total": cons["replay_v19_sessions_total"],
        "min_gt_end_violations": inv_bad,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    manifest = {
        "schema_version": "task60_manifest_v1",
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "forbidden_seeds_unused": ["J4 (4931/5003/5101)", "J5 (5209/5303/5413)"],
        "production_default_promoted": False,
        "fleet_campaign_dir": fleet_cdir.name if fleet_cdir else None,
        "all_session_dirs": [s for s in sorted(replay_map.keys())],
    }
    (OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    saved = _make_24_figures(
        beta_rows=beta_rows, fleet_prod=fleet_prod, fleet_sim=fleet_sim,
        arr_rows=arr_rows, rec_rows=rec_rows, cov_rows=cov_rows,
        emcon_rows=emcon_rows, t59_rows=t59_rows, replay_map=replay_map,
        campaign_dir=fleet_cdir or (OUT / "runs"),
    )
    print(f"Generated {len(saved)} figures, consistency={cons}")
    print("metrics:", json.dumps({k: metrics[k] for k in ("fleet_baseline", "fleet_t60_a3", "replay_v19_passed", "replay_v19_total", "min_gt_end_violations")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
