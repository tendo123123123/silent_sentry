#!/usr/bin/env python3
"""Task 59 P9: Generate all compact CSVs, JSONs, fresh-process Replay v18
verification, cross-file consistency checks, and publication-grade figures.

Reads the latest Task 59 campaign directory under runs/T59_campaign_* and
compares against retained Task 58 J1-J3 evidence. Runs task59_replay_v18.py
as a fresh CLI subprocess on every session (never reads cached verdicts).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task59_actuation_integrity_and_mobility"
FIG_DIR = OUT / "figures"
T58_DIR = REPO / "docs/validation/task58_local_mobility_and_recovery"
T58_RUN = T58_DIR / "runs/T58_campaign_20261230T111046Z"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _run_fresh_v18(sdir: Path, require_sensor: bool = False) -> dict[str, Any]:
    cmd = [sys.executable, str(REPO / "tools/sim_test_supervisor/task59_replay_v18.py"), str(sdir)]
    if require_sensor:
        cmd.append("--require-sensor")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"ok": False, "errors": [f"rc={p.returncode}", p.stderr[:200]]}


def _make_figures(
    *,
    prod_rows: list[dict[str, Any]],
    fleet_rows: list[dict[str, Any]],
    emcon_rows: list[dict[str, Any]],
    cov_rows: list[dict[str, Any]],
    t58_comp_rows: list[dict[str, Any]],
) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Actuation probe root-cause figure (54 trials across 3 phases)
    probe_csv = OUT / "actuation_probe_summary.csv"
    if probe_csv.exists():
        prows = list(csv.DictReader(probe_csv.open()))
        phases = ["prefix", "postfix_v1", "postfix_v2"]
        verdicts = ["FULL_OK", "BR_DEAD", "BOTH_WHEELS_DEAD", "STEER_DEAD"]
        colors = {"FULL_OK": "#2a9d8f", "BR_DEAD": "#e76f51", "BOTH_WHEELS_DEAD": "#b5179e", "STEER_DEAD": "#f4a261"}
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        x = np.arange(len(phases))
        bot_stack = np.zeros(len(phases))
        for v in verdicts:
            vals = np.array([sum(1 for r in prows if r["phase"] == ph and r["verdict"] == v) for ph in phases], dtype=float)
            ax[0].bar(x, vals, bottom=bot_stack, label=v, color=colors[v])
            bot_stack += vals
        ax[0].set_xticks(x)
        ax[0].set_xticklabels(["Pre-fix\n(n=21)", "Post-fix v1\n(readv, n=18)", "Post-fix v2\n(pub_node, n=15)"])
        ax[0].set_ylabel("Robot-trials")
        ax[0].set_title("EMCON Live Actuation Probe Outcomes (54 Trials)")
        ax[0].legend(fontsize=8)
        ax[0].grid(axis="y", alpha=0.3)

        # Panel 2: Causal isolation proof (in-process vs out-of-process)
        labels = ["In-process\nreadv only\n(n=1)", "In-process\nNode recreate\n(n=2)", "Out-of-process\ngz topic -p\n(n=4)"]
        rec_pct = [100.0, 0.0, 100.0]
        bar_cols = ["#2a9d8f", "#d62828", "#2a9d8f"]
        b = ax[1].bar(np.arange(3), rec_pct, color=bar_cols, width=0.58)
        ax[1].set_ylim(0, 118)
        ax[1].set_xticks(np.arange(3))
        ax[1].set_xticklabels(labels, fontsize=9)
        ax[1].set_ylabel("Recovery success (%)")
        ax[1].set_title("Root-Cause Isolation: gz-transport13 NodeShared")
        for rect, txt in zip(b, ["1/1\n(hc=0)", "0/2\n(hc=1 fake)", "4/4\n(new PID)"]):
            ax[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 3, txt, ha="center", va="bottom", fontsize=8)
        ax[1].grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = FIG_DIR / "01_actuation_probe_root_cause.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    # 2. Task 58 recovery classification (16 actions)
    rec_csv = OUT / "recovery_classification.csv"
    if rec_csv.exists():
        rrows = list(csv.DictReader(rec_csv.open()))
        cats = {}
        for r in rrows:
            cats[r["classification"]] = cats.get(r["classification"], 0) + 1
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        ks = list(cats.keys())
        vs = [cats[k] for k in ks]
        ax.barh(np.arange(len(ks)), vs, color=["#e76f51", "#f4a261", "#457b9d", "#6d597a"][:len(ks)])
        ax.set_yticks(np.arange(len(ks)))
        ax.set_yticklabels(ks, fontsize=9)
        ax.set_xlabel("Recovery actions (out of 16 total, 0 succeeded)")
        ax.set_title("Task 58 Recovery Action Root-Cause Classification")
        for i, v in enumerate(vs):
            ax.text(v + 0.12, i, str(v), va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        p = FIG_DIR / "02_task58_recovery_classification.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    # 3. Paired J1-J3 productivity comparison (Task 58 vs Task 59)
    if t58_comp_rows:
        labels = [r["label"].replace(" ", "\n") for r in t58_comp_rows]
        x = np.arange(len(labels))
        fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.8))
        for ax, col, title, yl in [
            (axs[0, 0], "stoch_suc_le2m", "Physically Accurate Arrivals (<= 2 m)", "Count"),
            (axs[0, 1], "phys_path_m", "Total Physical Path Length", "Meters"),
            (axs[1, 0], "phys_moving_s", "Verified Moving Time (Sum Across 3 Robots)", "Seconds"),
            (axs[1, 1], "zero_motion_runs", "Zero-Motion Robot-Runs", "Count (of 9)"),
        ]:
            vals = [float(r[col]) for r in t58_comp_rows]
            cols = ["#6c757d", "#e9c46a", "#457b9d", "#2a9d8f"][:len(labels)]
            bars = ax.bar(x, vals, color=cols, width=0.58)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.5)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(yl)
            ax.grid(axis="y", alpha=0.3)
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + max(0.05, max(vals) * 0.02),
                        f"{v:.1f}" if col in ("phys_path_m", "phys_moving_s") else f"{int(v)}",
                        ha="center", va="bottom", fontsize=8)
        fig.suptitle("Task 58 vs Task 59 Paired J1–J3 Summary (3 Sessions × 3 Robots)", fontsize=12)
        fig.tight_layout()
        p = FIG_DIR / "03_paired_j1_j3_productivity.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    # 4. Fleet simultaneous activity (MOV_0/1/2/3 + UNKNOWN)
    if fleet_rows:
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        slabels = [r["session"] for r in fleet_rows]
        x = np.arange(len(slabels))
        bot = np.zeros(len(slabels))
        for k, col in [
            ("MOV_3_VERIFIED_s", "#2a9d8f"),
            ("MOV_2_VERIFIED_s", "#8ab17d"),
            ("MOV_1_VERIFIED_s", "#e9c46a"),
            ("MOV_0_VERIFIED_s", "#e76f51"),
            ("UNKNOWN_FLEET_STATE_s", "#6c757d"),
        ]:
            vals = np.array([float(r[k]) for r in fleet_rows])
            ax.bar(x, vals, bottom=bot, label=k, color=col, width=0.62)
            bot += vals
        ax.set_xticks(x)
        ax.set_xticklabels(slabels, rotation=18, ha="right", fontsize=8.5)
        ax.set_ylabel("Sim seconds")
        ax.set_title("Task 59 Fleet Simultaneous Movement Breakdown (J1–J3)")
        ax.legend(fontsize=8, ncol=3)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = FIG_DIR / "04_fleet_simultaneous_activity.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    # 5. Sensor coverage + SAFE_HOLD per session
    if cov_rows and prod_rows:
        sess_order = [r["session"] for r in fleet_rows]
        cov_sum = [sum(float(c["ref_in_region_m2"]) for c in cov_rows if c["session"] == s) for s in sess_order]
        sh_sum = [sum(float(pr["safe_hold_s"]) for pr in prod_rows if pr["session"] == s) for s in sess_order]
        x = np.arange(len(sess_order))
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
        bars = ax[0].bar(x, cov_sum, color="#457b9d", width=0.58)
        for rect, v in zip(bars, cov_sum):
            ax[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + max(1.0, max(cov_sum) * 0.015), f"{int(v)}", ha="center", va="bottom", fontsize=7.5)
        ax[0].set_xticks(x); ax[0].set_xticklabels(sess_order, rotation=18, ha="right", fontsize=8)
        ax[0].set_ylabel("Observed area m^2 (sum across 3 robots)")
        ax[0].set_title("Sensor-Observed Coverage (GT-Extrinsic Ref)")
        ax[0].grid(axis="y", alpha=0.3)
        ax[1].bar(x, sh_sum, color="#d62828", width=0.58)
        ax[1].set_xticks(x); ax[1].set_xticklabels(sess_order, rotation=18, ha="right", fontsize=8)
        ax[1].set_ylabel("SAFE_HOLD sim-s (sum across 3 robots)")
        ax[1].set_title("SAFE_HOLD Duration per Session")
        ax[1].grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = FIG_DIR / "05_sensor_coverage_and_safe_hold.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    # 6. EMCON actuation diagnostics across all Task 59 robot-runs
    if emcon_rows:
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
        lbls = [f"{r['session']}\n{r['robot']}" for r in emcon_rows]
        x = np.arange(len(lbls))
        mxw = [float(r["max_wheel_rad_s"]) if r["max_wheel_rad_s"] not in (None, "") else 0.0 for r in emcon_rows]
        pfr = [int(r["preflight_restarts"]) for r in emcon_rows]
        ax[0].bar(x, mxw, color=["#2a9d8f" if w > 0.5 else "#d62828" for w in mxw])
        ax[0].axhline(0.3, ls="--", color="k", lw=0.8, label="preflight thresh")
        ax[0].set_xticks(x); ax[0].set_xticklabels(lbls, rotation=60, ha="right", fontsize=6.5)
        ax[0].set_ylabel("Max wheel angular speed (rad/s)")
        ax[0].set_title("Task 59 Per-Robot Max Wheel Speed")
        ax[0].legend(fontsize=7); ax[0].grid(axis="y", alpha=0.3)
        ax[1].bar(x, pfr, color="#f4a261")
        ax[1].set_xticks(x); ax[1].set_xticklabels(lbls, rotation=60, ha="right", fontsize=6.5)
        ax[1].set_ylabel("Controller process restarts")
        ax[1].set_title("Preflight Restarts Triggered by 4-Joint Check")
        ax[1].grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = FIG_DIR / "06_emcon_diagnostics_summary.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    return saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", default="", help="Defaults to latest T59_campaign_*")
    args = ap.parse_args()
    if args.campaign_dir:
        cdir = Path(args.campaign_dir)
    else:
        ds = sorted((OUT / "runs").glob("T59_campaign_*"))
        if not ds:
            raise SystemExit("No T59_campaign_* directory found!")
        cdir = ds[-1]
    camp = json.loads((cdir / "campaign_summary.json").read_text())

    prod_rows: list[dict[str, Any]] = []
    fleet_rows: list[dict[str, Any]] = []
    arr_rows: list[dict[str, Any]] = []
    rec_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []
    gf_rows: list[dict[str, Any]] = []
    emcon_rows: list[dict[str, Any]] = []
    replay_results: dict[str, Any] = {}

    for s in camp["sessions"]:
        sname = s["session"]
        sdir = cdir / sname
        # Fresh-process CLI Replay v18 (never trust cached JSON!)
        rv18 = _run_fresh_v18(sdir, require_sensor=True)
        replay_results[sname] = {
            "ok": rv18.get("ok"),
            "expected_from_trace": rv18.get("expected_from_trace"),
            "audited_from_events": rv18.get("audited_from_events"),
            "errors": rv18.get("errors", []),
            "verifier": "task59_replay_v18.py (fresh subprocess)",
        }
        mv = s["verified_fleet_movement_v3"]
        fleet_rows.append({
            "session": sname, "group": s["group"], "variant": s["variant"],
            "window_s": s["common_mission_window_s"],
            "MOV_3_VERIFIED_s": mv["MOV_3_VERIFIED_s"],
            "MOV_2_VERIFIED_s": mv["MOV_2_VERIFIED_s"],
            "MOV_1_VERIFIED_s": mv["MOV_1_VERIFIED_s"],
            "MOV_0_VERIFIED_s": mv["MOV_0_VERIFIED_s"],
            "UNKNOWN_FLEET_STATE_s": mv["UNKNOWN_FLEET_STATE_s"],
        })
        for bot, pr in s["per_robot"].items():
            ed = pr.get("emcon_diag") or {}
            pf = pr.get("preflight_actuation") or {}
            cov = pr.get("coverage") or {}
            prod_rows.append({
                "session": sname, "group": s["group"], "variant": s["variant"], "robot": bot,
                "stoch_total": pr["stoch_total"], "stoch_succeeded": pr["stoch_succeeded"],
                "stoch_aborted": pr["stoch_aborted"], "stoch_canceled": pr["stoch_canceled"],
                "stoch_rejected": pr.get("stoch_rejected", 0),
                "stoch_unresolved": pr["stoch_unresolved"],
                "stoch_suc_le2m": pr["stoch_suc_le2m"], "stoch_suc_le1m": pr["stoch_suc_le1m"],
                "stoch_suc_gt10m": pr["stoch_suc_gt10m"],
                "rec_total": pr["rec_total"], "rec_succeeded": pr["rec_succeeded"],
                "no_valid_wp_events": pr["no_valid_wp_events"],
                "safe_hold_entered": int(pr["safe_hold_entered"]),
                "patrol_s": pr["patrol_s"], "safe_hold_s": pr["safe_hold_s"],
                "phys_path_m": pr["phys_path_m"], "phys_moving_s": pr["phys_moving_s"],
                "phys_stationary_s": pr["phys_stationary_s"], "phys_unknown_s": pr["phys_unknown_s"],
                "zero_motion_run": int(pr["zero_motion_run"]),
                "zero_motion_cause": pr.get("zero_motion_cause", ""),
                "max_wheel_rad_s": pr["max_wheel_rad_s"],
                "rmse_m": pr["rmse_m"],
            })
            emcon_rows.append({
                "session": sname, "robot": bot, "variant": s["variant"],
                "preflight_ok": pf.get("ok"),
                "preflight_restarts": pf.get("restarts", 0),
                "n_cmd_lines": ed.get("n_cmd_lines", 0),
                "actual_vel_clamps_total": ed.get("actual_vel_clamps_total", 0),
                "bl_invalid_pub": ed.get("bl_invalid_pub", 0),
                "bl_failed_pub": ed.get("bl_failed_pub", 0),
                "bl_nonfinite_cmd": ed.get("bl_nonfinite_cmd", 0),
                "bl_readv_count": ed.get("bl_readv_count", 0),
                "br_readv_count": ed.get("br_readv_count", 0),
                "pub_node_recreate_count": ed.get("pub_node_recreate_count", 0),
                "n_act_fault_logs": ed.get("n_act_fault_logs", 0),
                "max_wheel_rad_s": pr["max_wheel_rad_s"],
                "phys_path_m": pr["phys_path_m"],
                "zero_motion_run": int(pr["zero_motion_run"]),
            })
            cov_rows.append({
                "session": sname, "robot": bot, "variant": s["variant"],
                "ref_in_region_m2": cov.get("ref_in_region_m2", 0.0),
                "est_in_region_m2": cov.get("est_in_region_m2", 0.0),
                "projected_pct": cov.get("projected_pct", 0.0),
                "projection_iou": cov.get("projection_iou", 0.0),
                "revisit_count": cov.get("revisit_count", 0),
            })
            gf_rows.append({
                "session": sname, "robot": bot, "variant": s["variant"],
                "crossings": pr["crossings"],
                "speed_cap_violations": pr["speed_cap_violations"],
                "final_stop_verified": int(pr["final_stop_verified"]),
            })
            tr = json.loads((sdir / f"{bot}_trace.json").read_text())
            for a in tr.get("actions") or []:
                row = {
                    "session": sname, "robot": bot, "variant": s["variant"],
                    "wp_id": a.get("wp_id", ""), "source": a.get("source", ""),
                    "status": a.get("status", ""), "step_len_m": a.get("step_len_m"),
                    "min_phys_err_m": a.get("min_phys_err_m"), "phys_err_m": a.get("phys_err_m"),
                }
                arr_rows.append(row)
                if "recovery" in str(a.get("source", "")).lower():
                    rec_rows.append(row)

    # Compare Task 58 J1-J3 vs Task 59 J1-J3
    def _agg(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        return {
            "label": label,
            "n_robot_runs": len(rows),
            "stoch_suc_le2m": sum(int(r["stoch_suc_le2m"]) for r in rows),
            "stoch_suc_le1m": sum(int(r["stoch_suc_le1m"]) for r in rows),
            "phys_path_m": round(sum(float(r["phys_path_m"]) for r in rows), 2),
            "phys_moving_s": round(sum(float(r["phys_moving_s"]) for r in rows), 2),
            "safe_hold_s": round(sum(float(r["safe_hold_s"]) for r in rows), 2),
            "zero_motion_runs": sum(int(r["zero_motion_run"]) for r in rows),
        }

    t58_comp_rows: list[dict[str, Any]] = []
    t58_mp = T58_DIR / "mission_productivity.csv"
    if t58_mp.exists():
        old = list(csv.DictReader(t58_mp.open()))
        for var, lbl in [("baseline", "T58 baseline"), ("t58_a5", "T58 t58_a5")]:
            sub = [r for r in old if r["variant"] == var and r["tag"].startswith(("J1_", "J2_", "J3_"))]
            if sub:
                t58_comp_rows.append({
                    "label": lbl,
                    "n_robot_runs": len(sub),
                    "stoch_suc_le2m": sum(int(r["stoch_suc_le2m"]) for r in sub),
                    "stoch_suc_le1m": sum(int(r["stoch_suc_le1m"]) for r in sub),
                    "phys_path_m": round(sum(float(r["phys_path_m"]) for r in sub), 2),
                    "phys_moving_s": round(sum(float(r["phys_moving_s"]) for r in sub), 2),
                    "safe_hold_s": round(sum(float(r["safe_hold_s"]) for r in sub), 2),
                    "zero_motion_runs": sum(1 for r in sub if float(r["phys_path_m"]) < 0.05),
                })
    for var, lbl in [("baseline", "T59 baseline"), ("t59_a3", "T59 t59_a3")]:
        sub = [r for r in prod_rows if r["variant"] == var]
        if sub:
            t58_comp_rows.append(_agg(sub, lbl))

    _write_csv(OUT / "mission_productivity.csv", prod_rows)
    _write_csv(OUT / "fleet_simultaneous_activity.csv", fleet_rows)
    _write_csv(OUT / "physical_arrival_results.csv", arr_rows)
    _write_csv(OUT / "recovery_results.csv", rec_rows)
    _write_csv(OUT / "sensor_coverage.csv", cov_rows)
    _write_csv(OUT / "geofence_containment.csv", gf_rows)
    _write_csv(OUT / "emcon_actuation_diagnostics.csv", emcon_rows)
    _write_csv(OUT / "task58_vs_task59_paired.csv", t58_comp_rows)

    figs = _make_figures(
        prod_rows=prod_rows, fleet_rows=fleet_rows, emcon_rows=emcon_rows,
        cov_rows=cov_rows, t58_comp_rows=t58_comp_rows,
    )

    all_v18_ok = all(bool(v["ok"]) for v in replay_results.values())
    (OUT / "replay_verification.json").write_text(json.dumps({
        "verifier": "task59_replay_v18.py",
        "fresh_subprocess": True,
        "all_ok": all_v18_ok,
        "sessions": replay_results,
    }, indent=2) + "\n")

    cons_ok = all(bool(s.get("consistency_v3", {}).get("ok")) for s in camp["sessions"])
    (OUT / "cross_file_consistency.json").write_text(json.dumps({
        "all_ok": cons_ok and all_v18_ok,
        "consistency_v3_all_ok": cons_ok,
        "replay_v18_all_ok": all_v18_ok,
        "sessions": {s["session"]: s.get("consistency_v3", {}) for s in camp["sessions"]},
    }, indent=2) + "\n")

    metrics = {
        "task": "task59_actuation_integrity_and_mobility",
        "code_commit": camp["code_commit"],
        "j4_j5_preserved_unused": True,
        "t58_a5_promoted_to_default": False,
        "n_sessions": len(camp["sessions"]),
        "n_robot_runs": len(prod_rows),
        "comparison": t58_comp_rows,
        "total_preflight_restarts": sum(int(r["preflight_restarts"]) for r in emcon_rows),
        "total_zero_motion_runs": sum(int(r["zero_motion_run"]) for r in prod_rows),
        "total_crossings": sum(int(r["crossings"]) for r in gf_rows),
        "total_speed_cap_violations": sum(int(r["speed_cap_violations"]) for r in gf_rows),
        "all_final_stops_verified": all(bool(r["final_stop_verified"]) for r in gf_rows),
        "post_gz_pubs": camp.get("post_gz_pubs", {}),
        "replay_v18_all_ok": all_v18_ok,
        "figures": figs,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    (OUT / "experiment_manifest.json").write_text(json.dumps({
        "task": "task59",
        "code_commit": camp["code_commit"],
        "campaign_id": cdir.name,
        "specs": camp["specs"],
        "reserved_unused_seeds": {"J4": [4931, 5003, 5101], "J5": [5209, 5303, 5413]},
        "localization_profile": "task24",
        "zero_delta_debounce_s": 0.10,
        "short_escape_arcs": False,
        "max_speed_mps": 0.5,
        "figures": figs,
    }, indent=2) + "\n")

    print(f"REPORT OK: {len(prod_rows)} robot-runs, v18_all_ok={all_v18_ok}, cons_ok={cons_ok}, figs={len(figs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
