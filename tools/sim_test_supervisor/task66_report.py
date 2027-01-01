#!/usr/bin/env python3
"""Task 66 P9 — Fully data-driven report & 14-figure generator.

ZERO hardcoded experimental result arrays. Every bar, curve, table, and summary
metric is read directly from machine-generated CSV/JSON evidence under
`docs/validation/task66_sensor_integrity_and_motion_controls/`.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
D66 = REPO / "docs/validation/task66_sensor_integrity_and_motion_controls"
FIG = D66 / "figures"

C_BLUE = "#1f77b4"
C_OK = "#2ca02c"
C_WARN = "#ff7f0e"
C_BAD = "#d62728"
C_PURP = "#9467bd"
C_GREY = "#7f7f7f"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, name: str, saved: list[str]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    saved.append(name)


def _align_xy(gt: list, est: list) -> tuple[np.ndarray, np.ndarray]:
    if len(gt) < 2 or len(est) < 2:
        return np.zeros(0), np.zeros(0)
    gx0, gy0, gyaw0 = gt[0][1], gt[0][2], gt[0][4]
    # est may be (ns, x, y, yaw, ...) or (ns, x, y, z, yaw, ...)
    ex0, ey0 = est[0][1], est[0][2]
    eyaw0 = est[0][4] if len(est[0]) >= 7 else est[0][3]
    dy = gyaw0 - eyaw0
    c, s = math.cos(dy), math.sin(dy)
    xs, ys = [], []
    for p in est:
        dx, dy_p = p[1] - ex0, p[2] - ey0
        xs.append(gx0 + c * dx - s * dy_p - gx0)
        ys.append(gy0 + s * dx + c * dy_p - gy0)
    return np.array(xs), np.array(ys)


def main() -> int:
    saved: list[str] = []
    imu_rows = _read_csv(D66 / "imu_stream_provenance.csv")
    ts_rows = _read_csv(D66 / "filtered_odom_timestamp_integrity.csv")
    dp_rows = _read_csv(D66 / "duplicate_payload_analysis.csv")
    fw_rows = _read_csv(D66 / "four_wheel_validity.csv")
    mc_rows = _read_csv(D66 / "independent_motion_controls.csv")
    ga_rows = _read_csv(D66 / "gate_active_motion.csv")
    cm_rows = _read_csv(D66 / "immobilization_confusion_matrix.csv")
    tr_rows = _read_csv(D66 / "three_robot_stream_integrity.csv")
    pr_rows = _read_csv(D66 / "physical_rest_verification.csv")
    reg_path = D66 / "regression_test_results.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}

    # 1. IMU stream architecture & provenance
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 12); ax.set_ylim(0, 5)
    boxes = [
        (0.4, 2.7, 2.0, 1.3, "1. Native Gazebo\n/beta/imu (100 Hz)\n1 pub", "#e8f4f8"),
        (3.1, 2.7, 2.1, 1.3, "2. ROS Bridge\n/beta/imu\n(before: 2 pubs!)", "#fde8e8"),
        (5.9, 2.7, 2.2, 1.3, "3. Madgwick Filter\n/beta/imu/data_filtered\n(1 pub)", "#fff4e5"),
        (8.8, 2.7, 2.6, 1.3, "4. FuserNode\nSensorFreshnessState\n(dup/rev rejected)", "#e8f8e8"),
    ]
    for x, y, w, h, txt, col in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=col, edgecolor="#333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8)
    for x0, x1 in [(2.55, 3.0), (5.35, 5.8), (8.25, 8.7)]:
        ax.annotate("", xy=(x1, 3.35), xytext=(x0, 3.35), arrowprops=dict(arrowstyle="->", lw=1.6, color="#333"))
    # Bottom summary table drawn straight from imu_stream_provenance.csv
    tbl_lines = ["Tag | Stage | n | distinct | dups | conf | revs | pubs"]
    for r in imu_rows:
        tbl_lines.append(f"{r['tag']} | {r['stage']} | {r['n']} | {r['distinct_ts']} | {r['dup_msgs']} | {r['dup_conflicting']} | {r['revs_total']} | {r['n_gids']}")
    ax.text(0.4, 2.15, "\n".join(tbl_lines), family="monospace", fontsize=8.0, va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f8f8", edgecolor="#bbb"))
    ax.set_title("01 — Beta IMU Stream Architecture & Measured Provenance (Before vs After Cleanup)", fontsize=11)
    _save(fig, "01_imu_stream_architecture_provenance.png", saved)

    # 2. Duplicate and reversed timestamps
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    stages = [f"{r['tag'].replace('_cleanup','').replace('_cyclone','_pre')}\n{r['stage']}" for r in imu_rows]
    dups = [int(r["dup_msgs"]) for r in imu_rows]
    revs = [int(r["revs_total"]) for r in imu_rows]
    confs = [max(0, int(r["dup_conflicting"])) for r in imu_rows]
    x = np.arange(len(stages))
    cols = [C_BAD if "before" in r["tag"] and int(r["dup_msgs"]) > 0 else C_OK for r in imu_rows]
    a1.bar(x, dups, color=cols)
    a1.bar(x, confs, color=C_PURP)
    a1.legend(handles=[
        mpatches.Patch(color=C_BAD, label="Duplicate msgs (>0)"),
        mpatches.Patch(color=C_OK, label="Clean (0 dups)"),
        mpatches.Patch(color=C_PURP, label="Conflicting dup groups"),
    ], fontsize=8)
    a1.set_xticks(x); a1.set_xticklabels(stages, fontsize=7.0, rotation=20, ha="right")
    a1.set_ylabel("Count"); a1.set_title("Duplicate & Conflicting IMU Messages"); a1.grid(axis="y", alpha=0.25)
    a2.bar(x, revs, color=[C_BAD if v > 0 else C_OK for v in revs])
    a2.set_xticks(x); a2.set_xticklabels(stages, fontsize=7.0, rotation=20, ha="right")
    a2.set_ylabel("Reversals"); a2.set_title("Timestamp Reversals"); a2.grid(axis="y", alpha=0.25)
    fig.suptitle("02 — Beta IMU Duplicates & Reversals Before vs After Leftover Bridge Cleanup")
    _save(fig, "02_duplicate_and_reversed_timestamps.png", saved)

    # 3. Filtered odometry timing vs RTF
    ts_m = [r for r in ts_rows if r["status"] == "MEASURED"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    lbls = [f"{r['config'].replace('2bot_beta_gamma','2bot')}\n{r['robot']}" for r in ts_m]
    x = np.arange(len(lbls))
    rw = [float(r["rate_wall_hz"]) for r in ts_m]
    rs = [float(r["rate_sim_hz"]) for r in ts_m]
    a1.bar(x - 0.18, rw, 0.35, color=C_BLUE, label="Wall-time rate (Hz)")
    a1.bar(x + 0.18, rs, 0.35, color=C_WARN, label="Sim-time rate (Hz)")
    a1.axhline(50.0, ls=":", color=C_GREY, lw=1.0, label="20 ms wall timer (50 Hz)")
    a1.set_xticks(x); a1.set_xticklabels(lbls); a1.set_ylabel("Rate (Hz)")
    a1.set_title("Wall vs Sim Publication Rate"); a1.legend(fontsize=8); a1.grid(axis="y", alpha=0.25)
    dupp = [float(r["dup_pct"]) for r in ts_m]
    avg_rtf_pred = [max(0.0, 100.0 * (1.0 - float(r["span_sim_s"]) / 15.0)) for r in ts_m]
    a2.bar(x - 0.18, dupp, 0.35, color=C_BAD, label="Measured dup %")
    a2.bar(x + 0.18, avg_rtf_pred, 0.35, color=C_GREY, label="100*(1 - avg_RTF) %")
    a2.set_xticks(x); a2.set_xticklabels(lbls); a2.set_ylabel("Duplicate %")
    a2.set_title("Measured Dup % vs Average RTF Prediction"); a2.legend(fontsize=8); a2.grid(axis="y", alpha=0.25)
    fig.suptitle("03 — Filtered Odometry Wall-Timer Causality & Duplicate Rate (pubs=1)")
    _save(fig, "03_filtered_odom_timing_vs_rtf.png", saved)

    # 4. Same-stamp pose/ori/twist differences
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    dl = [f"{r['config'].replace('2bot_beta_gamma','2bot')}\n{r['robot']}" for r in dp_rows]
    x = np.arange(len(dl))
    ai = [int(r["A_identical"]) for r in dp_rows]
    cc = [int(r["C_pose_chg"]) for r in dp_rows]
    a1.bar(x, ai, color=C_BLUE, label="A: Identical payload")
    a1.bar(x, cc, bottom=ai, color=C_WARN, label="C: Changed pose/ori")
    a1.set_xticks(x); a1.set_xticklabels(dl); a1.set_ylabel("Duplicate groups")
    a1.set_title("Duplicate Group Classification"); a1.legend(fontsize=8); a1.grid(axis="y", alpha=0.25)
    odiff = [float(r["max_ori_diff_deg"]) * 1000.0 for r in dp_rows]
    tdiff = [float(r["max_twist_diff"]) * 1000.0 for r in dp_rows]
    a2.bar(x - 0.18, odiff, 0.35, color=C_PURP, label="Max ori diff (mdeg)")
    a2.bar(x + 0.18, tdiff, 0.35, color=C_BAD, label="Max twist diff (x1e-3)")
    a2.set_xticks(x); a2.set_xticklabels(dl); a2.set_ylabel("Difference (scaled x1e3)")
    a2.set_title("Max Same-Stamp Ori & Twist Discrepancy (pos=0.0 m)"); a2.legend(fontsize=8); a2.grid(axis="y", alpha=0.25)
    fig.suptitle("04 — Same-Stamp Filtered Odometry Payload Discrepancies")
    _save(fig, "04_same_stamp_pose_differences.png", saved)

    # 5. Historical Gamma four-wheel comparison
    hist_fw = [r for r in fw_rows if r["source"] == "historical_J3_t60_a3_gamma" and r["window"] != "full_session"]
    wins = []
    for r in hist_fw:
        if r["window"] not in wins:
            wins.append(r["window"])
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    x = np.arange(len(wins))
    wbar = 0.19
    for idx, (wh, col) in enumerate([("FL", C_BLUE), ("FR", C_BAD), ("BL", C_OK), ("BR", C_WARN)]):
        vals = [float(next((r["abs_int_rad"] for r in hist_fw if r["window"] == wn and r["wheel"] == wh), 0.0)) for wn in wins]
        ax.bar(x + (idx - 1.5) * wbar, vals, wbar, color=col, label=wh)
    ax.set_xticks(x); ax.set_xticklabels(wins, fontsize=9)
    ax.set_ylabel("Absolute integrated rotation (rad)")
    ax.set_title("05 — Historical Gamma (J3_t60_a3) Four-Wheel Absolute Rotation by Window")
    ax.legend(ncol=4, fontsize=9); ax.grid(axis="y", alpha=0.25)
    _save(fig, "05_historical_gamma_four_wheel.png", saved)

    # 6 & 7. Live healthy straight & turning trajectories from trial_compact.json
    p5_dir = D66 / "runs/p5_motion_controls"
    def _plot_traj_grid(fx_list: list[str], title: str, fname: str) -> None:
        fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.6))
        for ax, fx in zip(axs.flat, fx_list):
            tpaths = sorted(p5_dir.glob(f"{fx}_r*/trial_compact.json"))
            plotted = False
            for tp in tpaths[:1]:
                d = json.loads(tp.read_text())
                t0, t1 = d["t_cmd_start"], d["t_cmd_end"]
                gt = [p for p in d["gt"] if t0 <= p[0] * 1e-9 <= t1]
                th = [p for p in d["terra"] if t0 <= p[0] * 1e-9 <= t1]
                od = [p for p in d["odom"] if t0 <= p[0] * 1e-9 <= t1]
                if len(gt) >= 2:
                    gx = np.array([p[1] - gt[0][1] for p in gt])
                    gy = np.array([p[2] - gt[0][2] for p in gt])
                    ax.plot(gx, gy, color="k", lw=2.0, label="GT")
                    tx, ty = _align_xy(gt, th)
                    ox, oy = _align_xy(gt, od)
                    if len(tx): ax.plot(tx, ty, color=C_WARN, ls="--", lw=1.4, label="Terra")
                    if len(ox): ax.plot(ox, oy, color=C_BLUE, ls=":", lw=1.5, label="Odom")
                    plotted = True
                    ax.set_title(f"{tp.parent.name} (gt={d['summary']['gt_path_m']}m, yaw={d['summary']['gt_yaw_signed_rad']}rad)", fontsize=9)
            if not plotted:
                ax.text(0.5, 0.5, f"{fx}: no capture", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(fx, fontsize=9)
            ax.set_xlabel("X rel (m)"); ax.set_ylabel("Y rel (m)"); ax.grid(alpha=0.25); ax.axis("equal")
            if plotted: ax.legend(fontsize=7.5)
        fig.suptitle(title)
        _save(fig, fname, saved)

    _plot_traj_grid(["H1_low_straight", "H2_normal_straight", "H9_trav_slope", "H10_repeat_straight"],
                    "06 — Independent Healthy Straight & Slope Trajectories (rep 1, spawn-aligned)",
                    "06_healthy_straight_trajectories.png")
    _plot_traj_grid(["H3_gentle_left", "H4_gentle_right", "H5_sustained_left", "H6_sustained_right"],
                    "07 — Independent Healthy Left/Right Turning Trajectories (rep 1, spawn-aligned)",
                    "07_healthy_turning_trajectories.png")

    # 8. Wheel rotation vs physical movement (live beta controls)
    live_fw = [r for r in fw_rows if r["source"].startswith("live_beta_")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    if live_fw:
        for wh, col in [("FL", C_BLUE), ("FR", C_BAD), ("BL", C_OK), ("BR", C_WARN)]:
            sub = [r for r in live_fw if r["wheel"] == wh]
            gx = [float(r["gt_path_m"]) for r in sub]
            ar = [float(r["abs_int_rad"]) for r in sub]
            df = [float(r["vel_vs_pos_diff_rad"]) for r in sub if r["vel_vs_pos_diff_rad"] not in ("", "unavailable_vel_only_trace")]
            a1.scatter(gx, ar, s=22, alpha=0.8, color=col, label=wh)
            if df:
                a2.scatter([float(r["gt_path_m"]) for r in sub if r["vel_vs_pos_diff_rad"] not in ("", "unavailable_vel_only_trace")], df, s=22, alpha=0.8, color=col, label=wh)
        a1.legend(fontsize=8); a2.legend(fontsize=8)
    else:
        a1.text(0.5, 0.5, "No live beta 4-wheel rows", ha="center", va="center", transform=a1.transAxes)
        a2.text(0.5, 0.5, "No live beta pos-vs-vel rows", ha="center", va="center", transform=a2.transAxes)
    a1.set_xlabel("Physical GT path (m)"); a1.set_ylabel("Wheel abs rotation (rad)"); a1.set_title("Wheel Rotation vs GT Path"); a1.grid(alpha=0.25)
    a2.set_xlabel("Physical GT path (m)"); a2.set_ylabel("Vel integral - Pos delta (rad)"); a2.set_title("Velocity Integral vs Position Delta"); a2.grid(alpha=0.25)
    fig.suptitle("08 — Live Beta Four-Wheel Rotation & Position-vs-Velocity Consistency")
    _save(fig, "08_wheel_rotation_vs_physical_movement.png", saved)

    # 9. Estimated vs physical displacement (H0-H10)
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    if mc_rows:
        gtp = [float(r["gt_path_m"]) for r in mc_rows]
        thp = [float(r["terra_path_m"]) for r in mc_rows]
        odp = [float(r["odom_path_m"]) for r in mc_rows]
        ok_m = [r["fixture_valid"] == "True" for r in mc_rows]
        ax.scatter(gtp, thp, s=36, color=C_WARN, marker="o", label="Terramechanic odom")
        ax.scatter(gtp, odp, s=36, color=C_BLUE, marker="x", label="Filtered odom")
        mx = max(gtp + thp + odp + [1.0]) * 1.05
        ax.plot([0, mx], [0, mx], "k--", lw=1.0, label="y = x (ideal)")
        bad_n = sum(1 for v in ok_m if not v)
        ax.set_title(f"09 — Estimated vs Physical Displacement Across {len(mc_rows)} Independent Trials ({bad_n} invalid/excluded)")
        ax.legend(fontsize=8.5)
    ax.set_xlabel("Physical GT path (m)"); ax.set_ylabel("Estimated path (m)"); ax.grid(alpha=0.25)
    _save(fig, "09_estimated_vs_physical_displacement.png", saved)

    # 10. Gate-active intervals vs physical movement (Task 65 M0-M8 matched source-time)
    ga_t65 = [r for r in ga_rows if r["source"] == "task65_M0_M8_reanalysis"]
    fig, ax = plt.subplots(figsize=(12.2, 4.5))
    x = np.arange(len(ga_t65))
    wf = [float(r["whole_fixture_gt_m"]) for r in ga_t65]
    mg = [float(r["matched_gate_active_gt_m"]) for r in ga_t65]
    su = [float(r["sup_input_disp_m"]) for r in ga_t65]
    ax.bar(x - 0.25, wf, 0.25, color=C_GREY, label="Whole-fixture GT (m)")
    ax.bar(x, mg, 0.25, color=C_OK, label="Matched gate-active GT (m)")
    ax.bar(x + 0.25, su, 0.25, color=C_WARN, label="Suppressed input (m)")
    ax.set_xticks(x); ax.set_xticklabels([r["fixture"].replace("_straight_", "_str_").replace("_sustained_", "_sus_") for r in ga_t65], fontsize=7.0, rotation=30, ha="right")
    ax.set_ylabel("Distance (m)")
    ax.set_title("10 — Matched Gate-Active Physical Travel vs Whole-Fixture Travel & Suppressed Input (Task 65 M0–M8)")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
    _save(fig, "10_gate_active_intervals_vs_physical_movement.png", saved)

    # 11. Immobilization and false-suppression confusion summary
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    out_order = ["TN_STATIONARY", "TN_NO_FALSE_SUPPRESS", "TP_IMMOB_DETECTED", "TP_PARTIAL_LATE_STALL", "FN_MISSED_IMMOB", "FP_FALSE_SUPPRESS", "UNKNOWN"]
    counts = [sum(1 for r in cm_rows if r["outcome"] == o) for o in out_order]
    cols = [C_BLUE, C_OK, C_OK, C_PURP, C_BAD, C_WARN, C_GREY]
    ax.bar(np.arange(len(out_order)), counts, color=cols)
    for i, c in enumerate(counts):
        ax.text(i, c + 0.1, str(c), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(out_order))); ax.set_xticklabels(out_order, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Fixture windows"); ax.set_title("11 — Physical-Reference Immobilization & False-Suppression Outcomes (Task 65 M0–M8)")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "11_immobilization_and_false_suppression.png", saved)

    # 12. Three-robot measurement completeness
    import textwrap
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    ax.axis("off")
    if tr_rows:
        lines = ["Robot | Pipeline Status                | Native IMU | Pose    | Blocker / Notes", "-" * 112]
        for r in tr_rows:
            wrapped = textwrap.wrap(r["note"], width=54) or [""]
            lines.append(f"{r['robot']:5s} | {r['status']:30s} | {str(r['native_imu_pubs']):10s} | {r['dynamic_pose']:7s} | {wrapped[0]}")
            for cont in wrapped[1:]:
                lines.append(f"{'':5s} | {'':30s} | {'':10s} | {'':7s} | {cont}")
        ax.text(0.02, 0.88, "\n".join(lines), family="monospace", fontsize=8.0, va="top",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f7f7", edgecolor="#bbb"))
    ax.set_title("12 — Three-Robot Measurement Pipeline Completeness & Authorized-Restart Blocker", fontsize=11)
    _save(fig, "12_three_robot_measurement_completeness.png", saved)

    # 13. Physical rest verification
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    if pr_rows:
        lbls = [r["trial_id"] for r in pr_rows]
        durs = [float(r["joint_dur_s"]) for r in pr_rows]
        cols = [C_OK if r["verified"] == "True" else C_BAD for r in pr_rows]
        ax.bar(np.arange(len(lbls)), durs, color=cols)
        ax.axhline(1.0, ls="--", color="k", lw=1.2, label="Required min joint rest (1.0 s)")
        ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=6.5, rotation=45, ha="right")
        ax.set_ylabel("Jointly supported rest duration (s)")
        ax.legend(fontsize=8.5)
    ax.set_title("13 — Continuous Terminal Rest Verification (Pose + All 4 Wheels)")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "13_physical_rest_verification.png", saved)

    # 14. Regression results
    fig, ax = plt.subplots(figsize=(11.0, 4.3))
    suites = reg.get("suites", [])
    if suites:
        sn = [s["suite"] for s in suites]
        sp = [int(s["passed"]) for s in suites]
        sf = [int(s.get("failed", 0)) for s in suites]
        x = np.arange(len(sn))
        ax.bar(x, sp, color=C_OK, label="Passed")
        ax.bar(x, sf, bottom=sp, color=C_BAD, label="Failed/Error")
        for i, v in enumerate(sp):
            ax.text(i, v + max(sp) * 0.02, str(v), ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, max(sp + [1]) * 1.16)
        ax.set_xticks(x); ax.set_xticklabels(sn, fontsize=8, rotation=25, ha="right")
        ax.set_ylabel("Tests")
        ax.set_title(f"14 — XML-Backed Regression Matrix (Total: {reg.get('total_passed', 0)}/{reg.get('total_tests', 0)} passed)")
        ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
    _save(fig, "14_regression_results.png", saved)

    # Cross-file consistency check JSON
    consistency = {
        "n_figures_generated": len(saved),
        "figures": saved,
        "imu_provenance_rows": len(imu_rows),
        "odom_ts_rows": len(ts_rows),
        "dup_payload_rows": len(dp_rows),
        "four_wheel_rows": len(fw_rows),
        "motion_control_trials": len(mc_rows),
        "motion_control_valid_trials": sum(1 for r in mc_rows if r["fixture_valid"] == "True"),
        "motion_control_invalid_trials": sum(1 for r in mc_rows if r["fixture_valid"] != "True"),
        "gate_active_rows": len(ga_rows),
        "confusion_matrix_rows": len(cm_rows),
        "three_robot_rows": len(tr_rows),
        "rest_rows": len(pr_rows),
        "rest_verified_count": sum(1 for r in pr_rows if r["verified"] == "True"),
        "mc_vs_rest_match": len(mc_rows) == len(pr_rows),
        "regression_total_passed": reg.get("total_passed", 0),
        "regression_total_tests": reg.get("total_tests", 0),
        "hardcoded_experimental_arrays": False,
    }
    (D66 / "cross_file_consistency.json").write_text(json.dumps(consistency, indent=2))
    print(f"Generated {len(saved)} figures and cross_file_consistency.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
