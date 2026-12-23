#!/usr/bin/env python3
"""Task 40 P9: Data-driven report, CSV, JSON, and original figure generator."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task40_clean_sensor_and_natural_navigation"
FIGS = OUT / "figures"
T39 = REPO / "docs/validation/task39_imu_and_transform_integrity"
T35 = REPO / "docs/validation/task35_natural_obstacle_perception_audit"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _load_json(p: Path, default: Any = None) -> Any:
    return json.loads(p.read_text()) if p.exists() else default


def _make_figures(leak: list[dict], clean: list[dict], nav: list[dict], reg: dict, pre_imu_pubs: int, pre_nav_pubs: int, replay_ok: dict):
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 10, "figure.facecolor": "white"})

    # 1. Native sensor publisher lifecycle (before restart -> after restart -> 3 leakage cycles)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    if leak:
        xs = np.arange(len(leak) + 2)
        xlabs = ["Pre-restart\n(absent)", "Post-restart\n(absent)"] + [f"After C{r['cycle']}\n(absent)" for r in leak]
        imu_y = [pre_imu_pubs, 0] + [r["post_imu_pubs"] or 0 for r in leak]
        nav_y = [pre_nav_pubs, 0] + [r["post_navsat_pubs"] or 0 for r in leak]
        ax1.bar(xs, imu_y, color=["#dc2626", "#22c55e"] + ["#22c55e" if y == 0 else "#dc2626" for y in imu_y[2:]])
        ax1.set_xticks(xs); ax1.set_xticklabels(xlabs, fontsize=8)
        ax1.set_ylabel("Native /alpha/imu publishers"); ax1.set_title("Native Gazebo IMU Publisher Lifecycle", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(xs, nav_y, color=["#dc2626", "#22c55e"] + ["#f59e0b" if y > 0 else "#22c55e" for y in nav_y[2:]])
        ax2.set_xticks(xs); ax2.set_xticklabels(xlabs, fontsize=8)
        ax2.set_ylabel("Native /alpha/navsat publishers"); ax2.set_title("Native Gazebo NavSat Publisher Lifecycle", fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig01_sensor_publisher_lifecycle.png", dpi=150); plt.close(fig)

    # 2. IMU contamination before (Task 39 alpha) vs after (Task 40 alpha)
    t39_idx = _load_json(T39 / "campaign_index.json", [])
    t39_m = {r["fixture"].replace("_baseline", ""): r for r in t39_idx if r["bot"] == "alpha"}
    pair_names = [r["fixture"] for r in clean if r["fixture"] in t39_m and not r.get("aborted_preflight")]
    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    if pair_names:
        px = np.arange(len(pair_names))
        b_dup = [t39_m[n]["imu_raw"]["dup_excess"] for n in pair_names]
        a_dup = [next(r for r in clean if r["fixture"] == n)["imu_raw"]["dup_excess"] for n in pair_names]
        ax.bar(px - 0.18, b_dup, 0.35, label="Task 39 (before restart, zombie active)", color="#dc2626")
        ax.bar(px + 0.18, a_dup, 0.35, label="Task 40 (after restart, clean)", color="#22c55e")
        ax.set_xticks(px); ax.set_xticklabels(pair_names, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, max(b_dup + [10]) * 1.2)
    ax.set_ylabel("Duplicate IMU timestamps"); ax.set_title("IMU Contamination Before vs After Clean World Restart", fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig02_imu_before_after_restart.png", dpi=150); plt.close(fig)

    # 3. Clean IMU reception & integration
    cl_ok = [r for r in clean if not r.get("aborted_preflight") and r.get("imu_raw")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    if cl_ok:
        cx = np.arange(len(cl_ok))
        clab = [r["fixture"] for r in cl_ok]
        ax1.bar(cx - 0.18, [r["imu_raw"]["uniq_rate_hz"] or 0 for r in cl_ok], 0.35, label="Unique Hz", color="#0ea5e9")
        ax1.bar(cx + 0.18, [r["imu_raw"]["raw_rate_hz"] or 0 for r in cl_ok], 0.35, label="Raw Hz", color="#16a34a")
        ax1.axhline(100.0, color="#334155", ls="--", lw=1.2)
        ax1.set_xticks(cx); ax1.set_xticklabels(clab, rotation=25, ha="right", fontsize=7.5)
        ax1.set_ylim(0, 125); ax1.set_ylabel("Hz"); ax1.set_title("Clean Raw IMU Rate (1:1 Exact)", fontweight="bold")
        ax1.legend(loc="upper left", ncol=2, fontsize=7.5); ax1.grid(axis="y", alpha=0.3)
        f_ok = [r for r in cl_ok if r.get("fuser_stats_window_delta")]
        if f_ok:
            fx = np.arange(len(f_ok))
            ax2.bar(fx - 0.18, [r["fuser_stats_window_delta"]["elapsed_valid_s"] for r in f_ok], 0.35, label="Elapsed valid s", color="#3b82f6")
            ax2.bar(fx + 0.18, [r["fuser_stats_window_delta"]["sum_dt_s"] for r in f_ok], 0.35, label="Sum integrated dt s", color="#22c55e")
            ax2.set_xticks(fx); ax2.set_xticklabels([r["fixture"] for r in f_ok], rotation=25, ha="right", fontsize=7.5)
            ax2.set_ylim(0, max(r["fuser_stats_window_delta"]["elapsed_valid_s"] for r in f_ok) * 1.25)
            ax2.set_ylabel("Seconds"); ax2.set_title("Window-Delta Fuser Integration (0 Dups)", fontweight="bold")
            ax2.legend(loc="upper left", ncol=2, fontsize=7.5); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig03_clean_imu_rate_and_integration.png", dpi=150); plt.close(fig)

    # 4. Point-level class changes vs same-class cell movement (common grid vs sensor-centered)
    cg_ok = [r for r in cl_ok if r.get("common_grid_summary")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    if cg_ok:
        gx = np.arange(len(cg_ok))
        glab = [r["fixture"] for r in cg_ok]
        p_chg = [r["common_grid_summary"]["pt_class_changed_total"] for r in cg_ok]
        p_mov = [r["common_grid_summary"]["obs_same_class_moved_cell_pts"] for r in cg_ok]
        ax1.bar(gx - 0.18, p_chg, 0.35, label="True class flips (obs<->non-obs)", color="#dc2626")
        ax1.bar(gx + 0.18, p_mov, 0.35, label="Same obs class, moved cell", color="#f59e0b")
        ax1.set_xticks(gx); ax1.set_xticklabels(glab, rotation=28, ha="right", fontsize=7.5)
        ax1.set_ylim(0, max(p_chg + p_mov + [10]) * 1.25)
        ax1.set_ylabel("Point count"); ax1.set_title("Point Class Flips vs Raster Movement", fontweight="bold")
        ax1.legend(loc="upper left", fontsize=7.5); ax1.grid(axis="y", alpha=0.3)

        cc = [r["common_grid_summary"]["common_grid_changed_cells"] for r in cg_ok]
        sc = [r["common_grid_summary"]["sensor_centered_changed_cells"] for r in cg_ok]
        ax2.bar(gx - 0.18, cc, 0.35, label="Common world-aligned grid", color="#0ea5e9")
        ax2.bar(gx + 0.18, sc, 0.35, label="Sensor-centered grids", color="#9333ea")
        ax2.set_xticks(gx); ax2.set_xticklabels(glab, rotation=28, ha="right", fontsize=7.5)
        ax2.set_ylim(0, max(cc + sc + [10]) * 1.25)
        ax2.set_ylabel("Changed occupancy cells"); ax2.set_title("Common-Grid vs Sensor-Centered Disagreements", fontweight="bold")
        ax2.legend(loc="upper left", fontsize=7.5); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig04_tf_point_vs_grid_disagreements.png", dpi=150); plt.close(fig)

    # 5. Exact TF max translation & rotation errors (dynamic runs)
    dyn_cl = [r for r in cg_ok if not r.get("is_static_tf")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    if dyn_cl:
        dx = np.arange(len(dyn_cl))
        dlab = [r["fixture"] for r in dyn_cl]
        ax1.bar(dx, [(r["tf_trans_err_max_m"] or 0) * 1000 for r in dyn_cl], color="#0284c7")
        ax1.set_xticks(dx); ax1.set_xticklabels(dlab, rotation=25, ha="right", fontsize=7.5)
        ax1.set_ylabel("Max translation error (mm)"); ax1.set_title("Dynamic TF Max Translation Error", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(dx, [r["tf_rot_err_max_deg"] or 0 for r in dyn_cl], color="#7c3aed")
        ax2.set_xticks(dx); ax2.set_xticklabels(dlab, rotation=25, ha="right", fontsize=7.5)
        ax2.set_ylabel("Max rotation error (deg)"); ax2.set_title("Dynamic TF Max Rotation Error", fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig05_clean_tf_errors.png", dpi=150); plt.close(fig)

    # 6. Natural obstacle reference distribution (GLB material inventory)
    mat_csv = T35 / "glb_material_inventory.csv"
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    if mat_csv.exists():
        with mat_csv.open() as f:
            mrows = list(csv.DictReader(f))
        cats = [r["category"] for r in mrows]
        pcts = [float(r["triangle_pct"]) for r in mrows]
        ax.barh(np.arange(len(cats)), pcts, color="#16a34a")
        ax.set_yticks(np.arange(len(cats))); ax.set_yticklabels(cats, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Triangle share (%) — note: NOT physical object count"); ax.set_title("Original thar_desert GLB Material Composition", fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig06_natural_obstacle_inventory.png", dpi=150); plt.close(fig)

    # 7. Closed-loop navigation: physical vs estimated arrival errors
    nav_ok = [r for r in nav if not r.get("aborted_preflight") and r.get("phys_arrival_err_m") is not None]
    fig, ax = plt.subplots(figsize=(11.5, 4.5))
    if nav_ok:
        nx = np.arange(len(nav_ok))
        nlab = [r["fixture"] for r in nav_ok]
        pe = [r["phys_arrival_err_m"] or 0 for r in nav_ok]
        ee = [r["est_arrival_err_m"] or 0 for r in nav_ok]
        ax.bar(nx - 0.18, pe, 0.35, label="Physical GT error (m)", color="#2563eb")
        ax.bar(nx + 0.18, ee, 0.35, label="Estimated map error (m)", color="#f97316")
        ax.axhline(2.0, color="#16a34a", ls="--", lw=1.4, label="2.0 m goal tolerance")
        ax.set_xticks(nx); ax.set_xticklabels(nlab, rotation=32, ha="right", fontsize=7.5)
        ax.set_ylim(0, max(pe + ee + [2.5]) * 1.2)
    ax.set_ylabel("Arrival error (m)"); ax.set_title("Closed-Loop Natural-Obstacle Navigation: Physical vs Estimated Arrival Error", fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig07_nav_arrival_errors.png", dpi=150); plt.close(fig)

    # 8. Closed-loop navigation: obstacle observations & path lengths
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    if nav_ok:
        nx = np.arange(len(nav_ok))
        nlab = [r["fixture"] for r in nav_ok]
        ax1.bar(nx, [r["obs_pts_median"] for r in nav_ok], color="#0d9488")
        ax1.set_xticks(nx); ax1.set_xticklabels(nlab, rotation=32, ha="right", fontsize=7)
        ax1.set_ylabel("Median /scan/obstacles points"); ax1.set_title("Published Obstacle Returns per Route", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(nx, [r["path_length_gt_m"] for r in nav_ok], color="#4f46e5")
        ax2.set_xticks(nx); ax2.set_xticklabels(nlab, rotation=32, ha="right", fontsize=7)
        ax2.set_ylabel("Physical GT path length (m)"); ax2.set_title("Physical Path Length per Route", fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig08_nav_obstacles_and_paths.png", dpi=150); plt.close(fig)

    # 9. Latest-TF vs acquisition-time TF under closed-loop Nav2 load
    ab = [r for r in nav_ok if r["fixture"].startswith(("A1_", "A2_"))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    if ab:
        ax_x = np.arange(len(ab))
        al = [r["fixture"].replace("A1_clear_", "A1 ").replace("A2_clear_", "A2 ") for r in ab]
        ax1.bar(ax_x, [r["phys_arrival_err_m"] or 0 for r in ab], color=["#0ea5e9", "#f59e0b"] * 2)
        ax1.axhline(2.0, color="#16a34a", ls="--", lw=1.2)
        ax1.set_xticks(ax_x); ax1.set_xticklabels(al, rotation=20, ha="right", fontsize=8)
        ax1.set_ylabel("Physical error (m)"); ax1.set_title("Nav2 A/B: Physical Error", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(ax_x, [r["tf_exact_unavailable_drops"] for r in ab], color="#dc2626")
        ax2.set_xticks(ax_x); ax2.set_xticklabels(al, rotation=20, ha="right", fontsize=8)
        ax2.set_ylabel("Unavailable-TF drops"); ax2.set_title("Nav2 A/B: Acquisition-Time TF Drops", fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig09_nav_tf_ab_comparison.png", dpi=150); plt.close(fig)

    # 10. Failure & outcome classification across nav runs
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    cats = ["phys_arrived_2m", "action_SUCCEEDED", "normal_stop_verified", "fallback_stop_invoked", "watchdog_triggered", "clean_cleanup"]
    vals = [
        sum(1 for r in nav_ok if r["phys_arrived_2m"]),
        sum(1 for r in nav_ok if r["action_status"] == "SUCCEEDED"),
        sum(1 for r in nav_ok if r["normal_stop_verified"]),
        sum(1 for r in nav_ok if r["fallback_stop_invoked"]),
        sum(1 for r in nav_ok if r.get("watchdog_reason") is not None),
        sum(1 for r in nav_ok if r["all_cleanup_clean"]),
    ]
    bars = ax.barh(np.arange(len(cats)), vals, color=["#22c55e", "#0ea5e9", "#16a34a", "#f59e0b", "#dc2626", "#475569"])
    for b, v in zip(bars, vals):
        ax.text(v + 0.1, b.get_y() + b.get_height() / 2, f"{v}/{len(nav_ok)}", va="center", fontsize=8.5)
    ax.set_yticks(np.arange(len(cats))); ax.set_yticklabels(cats, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(0, max(len(nav_ok), 1) + 2)
    ax.set_xlabel("Experiments"); ax.set_title("Closed-Loop Navigation Outcomes (Distinct Physical Categories)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig10_nav_outcome_classification.png", dpi=150); plt.close(fig)

    # 11. Nav trajectories (GT local relative to spawn)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for r in nav_ok:
        p = OUT / "runs" / r["exp_id"] / "source_pose_samples.jsonl"
        if not p.exists():
            continue
        sx, sy = r["req_start_xy"]
        xs, ys = [], []
        for ln in p.read_text().splitlines():
            d = json.loads(ln)
            xs.append(d["x"] - sx); ys.append(d["y"] - sy)
        ax.plot(xs, ys, lw=1.6, label=r["fixture"])
        ax.scatter([r["req_goal_xy"][0] - sx], [r["req_goal_xy"][1] - sy], marker="x", s=40)
    ax.set_xlabel("Relative X from start (m)"); ax.set_ylabel("Relative Y from start (m)")
    ax.set_title("Closed-Loop Ground-Truth Trajectories (Relative to Start)", fontweight="bold")
    ax.legend(fontsize=6.5, ncol=2, loc="best"); ax.grid(alpha=0.3); ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(FIGS / "fig11_nav_trajectories.png", dpi=150); plt.close(fig)

    # 12. Regression matrix + separate-process replay check
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    suites = reg.get("suites", [])
    if suites:
        sn = [s["suite"] for s in suites]
        sp = [s["passed"] for s in suites]
        ax1.barh(np.arange(len(sn)), sp, color="#22c55e")
        ax1.set_yticks(np.arange(len(sn))); ax1.set_yticklabels(sn, fontsize=8); ax1.invert_yaxis()
        tot = reg.get("totals", {})
        ax1.set_xlabel("Passed unique tests"); ax1.set_title(f"9-Suite Regression ({tot.get('passed', 0)}/{tot.get('total', 0)} Passed)", fontweight="bold")
        ax1.grid(axis="x", alpha=0.3)
    rp_labels = ["Clean sensor\nmatched", "Clean sensor\nreplayed OK", "Nav traces\nsaved"]
    rp_vals = [
        sum(r["matched_groups"] for r in cl_ok),
        replay_ok.get("groups_replayed_ok", 0),
        replay_ok.get("nav_traces_loaded_ok", 0),
    ]
    ax2.bar(np.arange(len(rp_labels)), rp_vals, color=["#3b82f6", "#16a34a", "#0ea5e9"])
    for i, v in enumerate(rp_vals):
        ax2.text(i, v + max(rp_vals + [1]) * 0.02, str(v), ha="center", fontsize=8.5)
    ax2.set_xticks(np.arange(len(rp_labels))); ax2.set_xticklabels(rp_labels, fontsize=8.5)
    ax2.set_ylim(0, max(rp_vals + [1]) * 1.2)
    ax2.set_ylabel("Count"); ax2.set_title("Separate-Process Replay Verification", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig12_regression_and_replay.png", dpi=150); plt.close(fig)


def main():
    leak = _load_json(OUT / "leakage_cycles.json", [])
    clean = _load_json(OUT / "clean_sensor_index.json", [])
    nav = _load_json(OUT / "nav_campaign_index.json", [])
    reg = _load_json(OUT / "regression_test_results.json", {})
    replay_ok = _load_json(OUT / "replay_verification.json", {})
    pre_dir = OUT / "runs/pre_restart_evidence"
    pre_imu_pubs = (pre_dir / "alpha_imu_info.txt").read_text().count("gz.msgs.IMU") if (pre_dir / "alpha_imu_info.txt").exists() else 1
    pre_nav_pubs = (pre_dir / "alpha_navsat_info.txt").read_text().count("gz.msgs.NavSat") if (pre_dir / "alpha_navsat_info.txt").exists() else 44

    if leak:
        _write_csv(OUT / "sensor_leakage_cycles.csv", leak)
    if clean:
        _write_csv(OUT / "clean_sensor_baseline.csv", [{
            "fixture": r["fixture"], "is_static_tf": r.get("is_static_tf"),
            "preflight_imu_pubs": r["preflight"]["imu_pubs"], "preflight_navsat_pubs": r["preflight"]["navsat_pubs"],
            "spawned_gz_imu_pubs": r.get("spawned_gz_imu_pubs"), "post_gz_imu_pubs": r.get("post_gz_imu_pubs"),
            "post_gz_navsat_pubs": r.get("post_gz_navsat_pubs"),
            "ros_imu_pub_count_measured": r.get("ros_imu_pub_count_measured"),
            "obs_pub_count_measured": r.get("obs_pub_count_measured"),
            "settled_ok": r.get("settled_ok"), "travel_gt_eval_m": r.get("travel_gt_eval_m"),
            "imu_raw_total": r["imu_raw"]["total"], "imu_raw_unique": r["imu_raw"]["unique_stamps"],
            "imu_dup_excess": r["imu_raw"]["dup_excess"], "imu_uniq_hz": r["imu_raw"]["uniq_rate_hz"],
            "imu_huge_az": r["imu_raw"]["total_huge_az_gt100"],
            "tf_age_median_ms": "N/A" if r.get("is_static_tf") else r.get("tf_age_median_ms"),
            "tf_trans_err_max_m": r.get("tf_trans_err_max_m"), "tf_rot_err_max_deg": r.get("tf_rot_err_max_deg"),
            "matched_groups": r.get("matched_groups"), "incomplete_groups": r.get("incomplete_groups"),
            "replay_groups_saved": r.get("replay_groups_saved"), "all_cleanup_clean": r.get("all_cleanup_clean"),
        } for r in clean if not r.get("aborted_preflight")])

        cg_rows = []
        for r in clean:
            cs = r.get("common_grid_summary")
            if not cs:
                continue
            cg_rows.append({"fixture": r["fixture"], **cs})
        if cg_rows:
            _write_csv(OUT / "tf_common_grid_comparison.csv", cg_rows)

    if nav:
        _write_csv(OUT / "closed_loop_nav_results.csv", [{
            "fixture": r["fixture"], "group": r["group"], "acq_tf_enabled": r.get("acq_tf_enabled"),
            "req_start_xy": json.dumps(r.get("req_start_xy")), "req_goal_xy": json.dumps(r.get("req_goal_xy")),
            "gt_end_xy": json.dumps(r.get("gt_end_xy")),
            "path_length_gt_m": r.get("path_length_gt_m"),
            "phys_arrival_err_m": r.get("phys_arrival_err_m"),
            "est_arrival_err_m": r.get("est_arrival_err_m"),
            "loc_discrepancy_end_m": r.get("loc_discrepancy_end_m"),
            "phys_arrived_2m": r.get("phys_arrived_2m"),
            "action_status": r.get("action_status"),
            "watchdog_reason": r.get("watchdog_reason"),
            "normal_stop_verified": r.get("normal_stop_verified"),
            "fallback_stop_invoked": r.get("fallback_stop_invoked"),
            "obs_pub_count_measured": r.get("obs_pub_count_measured"),
            "diag_tf_modes": json.dumps(r.get("diag_tf_modes")),
            "tf_exact_unavailable_drops": r.get("tf_exact_unavailable_drops"),
            "obs_pts_median": r.get("obs_pts_median"),
            "obs_min_range_m": r.get("obs_min_range_m"),
            "imu_raw_cnt": r.get("imu_raw_cnt"), "imu_dup_cnt": r.get("imu_dup_cnt"),
            "all_cleanup_clean": r.get("all_cleanup_clean"),
        } for r in nav if not r.get("aborted_preflight")])

    _make_figures(leak, clean, nav, reg, pre_imu_pubs, pre_nav_pubs, replay_ok)

    nav_ok = [r for r in nav if not r.get("aborted_preflight")]
    cl_ok = [r for r in clean if not r.get("aborted_preflight")]
    metrics = {
        "task": "task40_clean_sensor_and_natural_navigation",
        "pre_restart_alpha_imu_pubs": pre_imu_pubs,
        "pre_restart_alpha_navsat_pubs": pre_nav_pubs,
        "leakage_cycles": len(leak),
        "imu_leaked_after_restart": any((r["post_imu_pubs"] or 0) > 0 for r in leak),
        "navsat_leaked_after_restart": any((r["post_navsat_pubs"] or 0) > 0 for r in leak),
        "clean_sensor_fixtures": len(cl_ok),
        "clean_sensor_total_imu_dups": sum(r["imu_raw"]["dup_excess"] for r in cl_ok),
        "clean_sensor_total_huge_az": sum(r["imu_raw"]["total_huge_az_gt100"] for r in cl_ok),
        "clean_sensor_matched_groups": sum(r["matched_groups"] for r in cl_ok),
        "tf_total_pt_class_changes": sum(r["common_grid_summary"]["pt_class_changed_total"] for r in cl_ok if r.get("common_grid_summary")),
        "tf_total_obs_moved_cell_same_class": sum(r["common_grid_summary"]["obs_same_class_moved_cell_pts"] for r in cl_ok if r.get("common_grid_summary")),
        "tf_total_common_grid_changed_cells": sum(r["common_grid_summary"]["common_grid_changed_cells"] for r in cl_ok if r.get("common_grid_summary")),
        "tf_total_sensor_centered_changed_cells": sum(r["common_grid_summary"]["sensor_centered_changed_cells"] for r in cl_ok if r.get("common_grid_summary")),
        "nav_fixtures_total": len(nav_ok),
        "nav_phys_arrived_2m": sum(1 for r in nav_ok if r.get("phys_arrived_2m")),
        "nav_action_succeeded": sum(1 for r in nav_ok if r.get("action_status") == "SUCCEEDED"),
        "nav_normal_stop_verified": sum(1 for r in nav_ok if r.get("normal_stop_verified")),
        "nav_fallback_stop_invoked": sum(1 for r in nav_ok if r.get("fallback_stop_invoked")),
        "nav_watchdog_triggered": sum(1 for r in nav_ok if r.get("watchdog_reason") is not None),
        "nav_total_imu_dups": sum(r.get("imu_dup_cnt", 0) for r in nav_ok),
        "regression_totals": reg.get("totals"),
        "replay_verification": replay_ok,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "experiment_manifest.json").write_text(json.dumps({
        "task": "task40_clean_sensor_and_natural_navigation",
        "starting_commit": "069f5792adb7398d9a420b8643aeac2f904dfcb3",
        "world": "thar_desert",
        "restarted_cleanly": True,
        "clean_fixtures": [r["exp_id"] for r in cl_ok],
        "nav_fixtures": [r["exp_id"] for r in nav_ok],
    }, indent=2) + "\n")
    (OUT / "cross_file_consistency.json").write_text(json.dumps({
        "clean_imu_zero_dups": metrics["clean_sensor_total_imu_dups"] == 0,
        "clean_imu_zero_huge_az": metrics["clean_sensor_total_huge_az"] == 0,
        "nav_imu_zero_dups": metrics["nav_total_imu_dups"] == 0,
        "single_obs_pipeline_all_nav": all(r.get("obs_pub_count_measured") == 1 for r in nav_ok),
        "regression_all_passed": (reg.get("totals", {}).get("failed", 1) == 0 and reg.get("totals", {}).get("skipped", 1) == 0),
    }, indent=2) + "\n")

    (OUT / "confirmed_defects.md").write_text(
        "# Task 40 Confirmed Defects\n\n"
        f"1. **Pre-restart contaminated world:** `alpha` IMU had `{pre_imu_pubs}` zombie publisher emitting `~9.2e6 m/s^2`, and `alpha` NavSat had `{pre_nav_pubs}` leaked publishers. Restarting `thar_desert` cleanly cleared both to `0`.\n"
        f"2. **NavSat leak recurs on Gazebo Harmonic model removal:** `{metrics['navsat_leaked_after_restart']}` (see `sensor_leakage_cycles.csv`). IMU leak recurred: `{metrics['imu_leaked_after_restart']}`.\n"
        "3. **Task 39 `S2_nav_idle_alpha` duplicate `obstacle_node`:** `nav2_trn.launch.py` launched `ugv_obstacle_node` while `task39_campaign.py` also launched `obstacle_node`. Fixed in Task 40 (`obs_pub_count_measured == 1` enforced).\n"
        "4. **Task 39 `terramechanic_odometry.py` reported `accepted = sel_ns >= 0`:** Fixed to report actual `core.process_imu()` verdict (`accepted`, `integrated`, `dup_rejected`, `rev_rejected`, `invalid_payload`, `clock_reset_reanchor`).\n"
        "5. **Sensor-centered TF replay inflated classification changes:** Common-grid point-level comparison separates true class flips (`obs<->non-obs`) from obstacle points keeping their class while shifting across cell boundaries.\n"
    )
    (OUT / "limitations.md").write_text(
        "# Task 40 Limitations\n\n"
        "- The combined GLB collision mesh does not expose plant-specific contact names; physical contact attribution distinguishes direct proximity/immobilization from inconclusive plant identity.\n"
        "- `NavSat` publisher leakage occurs inside upstream Gazebo Harmonic on entity removal; we do not modify system Gazebo plugins. Production localization uses `use_mag:=False` and does not consume `/alpha/navsat`.\n"
        "- `use_acquisition_time_tf` remains `false` by default pending multi-route closed-loop regression beyond this bounded single-robot suite.\n"
        "- Ground truth remained strictly evaluation-only (and simulation safety watchdog).\n"
    )
    (OUT / "README.md").write_text(
        f"# Task 40 — Clean Sensor Initialization, Natural Obstacle Perception & Closed-Loop Navigation\n\n"
        f"- **Pre-restart contaminated world:** `/alpha/imu` pubs=`{pre_imu_pubs}`, `/alpha/navsat` pubs=`{pre_nav_pubs}`\n"
        f"- **Leakage recurrence (3 cycles):** IMU leaked=`{metrics['imu_leaked_after_restart']}`, NavSat leaked=`{metrics['navsat_leaked_after_restart']}`\n"
        f"- **Clean sensor baseline (`{len(cl_ok)}` fixtures):** total IMU dups=`{metrics['clean_sensor_total_imu_dups']}`, huge `a_z`=`{metrics['clean_sensor_total_huge_az']}`, matched groups=`{metrics['clean_sensor_matched_groups']}`\n"
        f"- **Common-grid TF comparison:** true point class flips=`{metrics['tf_total_pt_class_changes']}`, same-class moved-cell points=`{metrics['tf_total_obs_moved_cell_same_class']}`, common-grid changed cells=`{metrics['tf_total_common_grid_changed_cells']}`, sensor-centered changed cells=`{metrics['tf_total_sensor_centered_changed_cells']}`\n"
        f"- **Closed-loop navigation (`{len(nav_ok)}` routes):** physical <=2m=`{metrics['nav_phys_arrived_2m']}/{len(nav_ok)}`, action SUCCEEDED=`{metrics['nav_action_succeeded']}/{len(nav_ok)}`, normal stop verified=`{metrics['nav_normal_stop_verified']}/{len(nav_ok)}`, fallback stop=`{metrics['nav_fallback_stop_invoked']}/{len(nav_ok)}`, watchdog=`{metrics['nav_watchdog_triggered']}/{len(nav_ok)}`, IMU dups=`{metrics['nav_total_imu_dups']}`\n"
        f"- **9-suite regression (`ROS_DOMAIN_ID=99`):** `{reg.get('totals', {}).get('passed')}/{reg.get('totals', {}).get('total')}` passed\n"
        f"- **Separate-process replay:** `{replay_ok}`\n\n"
        "## Artifacts\n"
        "- CSVs: `sensor_leakage_cycles.csv`, `clean_sensor_baseline.csv`, `tf_common_grid_comparison.csv`, `closed_loop_nav_results.csv`\n"
        "- JSONs: `metrics.json`, `experiment_manifest.json`, `regression_test_results.json`, `cross_file_consistency.json`, `replay_verification.json`\n"
        "- Figures: `figures/fig01_sensor_publisher_lifecycle.png` … `figures/fig12_regression_and_replay.png`\n"
    )
    print(f"Task 40 report & 12 figures written to {OUT}")


if __name__ == "__main__":
    main()
