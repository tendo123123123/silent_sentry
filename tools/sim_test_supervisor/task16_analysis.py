#!/usr/bin/env python3
"""Reusable offline analysis & plotting suite for Task 16 (Phases 5, 8, 9, 12).

Applies documented initial SE(2) spawn alignment ONLY (no full-trajectory best-fit).
Separates terramechanic odometry, filtered odometry, and map-frame TF estimates.
Evaluates stall/slip/ZUPT diagnostic reliability against physical ground truth.
Generates all 12 required plots and compact JSON/CSV summaries.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXP_ORDER = [
    "task15_10phase",
    "A_stationary_300s",
    "B_low_speed_180s",
    "C_steer_rev_180s",
    "D_start_stop_180s",
    "E_mixed_600s",
    "F_mixed_repeat_600s",
    "G_wide_explore_300s",
]

COLORS = {
    "gt": "#1b7837",
    "terra": "#e66101",
    "filt": "#2b83ba",
    "map": "#762a83",
    "rear": "#d7191c",
    "front": "#2c7bb6",
    "cmd": "#222222",
}


def _wrap_deg(a_deg: float) -> float:
    r = math.radians(a_deg)
    return math.degrees(math.atan2(math.sin(r), math.cos(r)))


def _percentile(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _se2_align(rows: List[Dict], xk: str, yk: str, yawk: str) -> List[Tuple[Optional[float], Optional[float], Optional[float]]]:
    """Initial SE(2) spawn alignment: map est[0] onto gt[0] (no full-trajectory fit)."""
    first_idx = next(
        (i for i, r in enumerate(rows)
         if r.get(xk) is not None and r.get(yk) is not None and r.get(yawk) is not None
         and r.get("gt_x") is not None and r.get("gt_y") is not None and r.get("gt_yaw_deg") is not None),
        None,
    )
    if first_idx is None:
        return [(None, None, None)] * len(rows)

    e0x, e0y, e0yaw = rows[first_idx][xk], rows[first_idx][yk], math.radians(rows[first_idx][yawk])
    g0x, g0y, g0yaw = rows[first_idx]["gt_x"], rows[first_idx]["gt_y"], math.radians(rows[first_idx]["gt_yaw_deg"])
    dth = g0yaw - e0yaw
    c, s = math.cos(dth), math.sin(dth)

    out = []
    for r in rows:
        ex, ey, eyaw = r.get(xk), r.get(yk), r.get(yawk)
        if ex is None or ey is None or eyaw is None:
            out.append((None, None, None))
            continue
        dx, dy = ex - e0x, ey - e0y
        ax = g0x + c * dx - s * dy
        ay = g0y + s * dx + c * dy
        ayaw = _wrap_deg(eyaw + math.degrees(dth))
        out.append((ax, ay, ayaw))
    return out


def _err_metrics(rows: List[Dict], aligned: List[Tuple], est_dist_key_pair: Tuple[str, str]) -> Dict:
    errs: List[float] = []
    yaw_errs: List[float] = []
    stat_disp: List[float] = []
    valid = 0
    for r, (ax, ay, ayaw) in zip(rows, aligned):
        if ax is None or r.get("gt_x") is None or r.get("gt_y") is None:
            continue
        valid += 1
        errs.append(math.hypot(ax - r["gt_x"], ay - r["gt_y"]))
        if ayaw is not None and r.get("gt_yaw_deg") is not None:
            yaw_errs.append(abs(_wrap_deg(ayaw - r["gt_yaw_deg"])))
        if abs(r.get("cmd_v", 0.0)) < 0.05 and abs(r.get("cmd_w", 0.0)) < 0.05:
            stat_disp.append(errs[-1])

    xk, yk = est_dist_key_pair
    pts = [(r[xk], r[yk]) for r in rows if r.get(xk) is not None and r.get(yk) is not None]
    est_dist = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))

    if not errs:
        return {"valid": 0, "coverage_pct": 0.0, "est_distance_m": round(est_dist, 4)}

    return {
        "valid": valid,
        "coverage_pct": round(100.0 * valid / max(1, len(rows)), 2),
        "est_distance_m": round(est_dist, 4),
        "rmse_m": round(math.sqrt(sum(e * e for e in errs) / len(errs)), 4),
        "mae_m": round(sum(errs) / len(errs), 4),
        "median_m": round(statistics.median(errs), 4),
        "p95_m": round(_percentile(errs, 0.95), 4),
        "max_m": round(max(errs), 4),
        "final_m": round(errs[-1], 4),
        "mean_abs_yaw_err_deg": round(sum(yaw_errs) / len(yaw_errs), 3) if yaw_errs else None,
        "max_abs_yaw_err_deg": round(max(yaw_errs), 3) if yaw_errs else None,
        "stationary_mean_err_m": round(sum(stat_disp) / len(stat_disp), 4) if stat_disp else None,
    }


def analyze_run(run_dir: Path) -> Optional[Dict]:
    raw_p = run_dir / "samples.jsonl"
    sum_p = run_dir / "run_summary.json"
    if not (raw_p.exists() and sum_p.exists()):
        return None
    summary = json.loads(sum_p.read_text())
    rows = [json.loads(l) for l in raw_p.read_text().splitlines() if l.strip()]
    if not rows:
        return None

    # Physical GT distance & gaps
    gt_pts = [(r["gt_x"], r["gt_y"]) for r in rows if r.get("gt_x") is not None and r.get("gt_y") is not None]
    gt_dist = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(gt_pts, gt_pts[1:]))
    dts = [b["sim_rel_s"] - a["sim_rel_s"] for a, b in zip(rows, rows[1:])]
    max_gap = max(dts) if dts else 0.0

    # Aligned localization estimates (initial SE(2) spawn alignment)
    al_terra = _se2_align(rows, "terra_x", "terra_y", "terra_yaw_deg")
    al_filt = _se2_align(rows, "filt_x", "filt_y", "filt_yaw_deg")
    al_map = _se2_align(rows, "map_x", "map_y", "map_yaw_deg")

    loc = {
        "gt_distance_m": round(gt_dist, 4),
        "max_sample_gap_s": round(max_gap, 3),
        "terramechanic_odom": _err_metrics(rows, al_terra, ("terra_x", "terra_y")),
        "filtered_odom": _err_metrics(rows, al_filt, ("filt_x", "filt_y")),
        "map_tf": _err_metrics(rows, al_map, ("map_x", "map_y")),
    }

    # Diagnostic reliability (stall_active, slip_ratio, zupt_active)
    stall_dur = 0.0
    stall_fp_dur = 0.0
    zupt_dur = 0.0
    stall_activations = 0
    prev_stall = False
    missed_immob = 0
    slip_vals: List[float] = []
    slip_sat = 0
    for a, b in zip(rows, rows[1:]):
        dt = max(0.0, b["sim_rel_s"] - a["sim_rel_s"])
        gt_spd = 0.0
        if dt > 1e-6 and a.get("gt_x") is not None and b.get("gt_x") is not None:
            gt_spd = math.hypot(b["gt_x"] - a["gt_x"], b["gt_y"] - a["gt_y"]) / dt
        cmd_active = abs(a.get("cmd_v", 0.0)) >= 0.05 or abs(a.get("cmd_w", 0.0)) >= 0.05
        st_act = bool(a.get("stall_active"))
        if st_act:
            stall_dur += dt
            if not prev_stall:
                stall_activations += 1
            if gt_spd >= 0.08:  # Clearly moving physically!
                stall_fp_dur += dt
        prev_stall = st_act
        if cmd_active and gt_spd < 0.02 and not st_act:
            missed_immob += 1
        if a.get("zupt_active"):
            zupt_dur += dt
        sv = a.get("slip_ratio")
        if sv is not None and math.isfinite(sv):
            slip_vals.append(sv)
            if abs(sv) >= 0.94:
                slip_sat += 1

    diag = {
        "stall_active_duration_s": round(stall_dur, 2),
        "stall_activations": stall_activations,
        "stall_false_positive_duration_s": round(stall_fp_dur, 2),
        "missed_stationary_while_cmd_samples": missed_immob,
        "zupt_active_duration_s": round(zupt_dur, 2),
        "slip_samples": len(slip_vals),
        "slip_mean": round(sum(slip_vals) / len(slip_vals), 4) if slip_vals else None,
        "slip_median": round(statistics.median(slip_vals), 4) if slip_vals else None,
        "slip_p95": round(_percentile(slip_vals, 0.95), 4) if slip_vals else None,
        "slip_max": round(max(slip_vals), 4) if slip_vals else None,
        "slip_saturated_pct": round(100.0 * slip_sat / max(1, len(slip_vals)), 2),
    }

    # Source-to-reception timing skews
    skews = {}
    for k, sk, rk in [("imu", "imu_src_s", "imu_recv_s"), ("joint_states", "js_src_s", "js_recv_s"),
                      ("terra_odom", "terra_src_s", "terra_recv_s"), ("filt_odom", "filt_src_s", "filt_recv_s")]:
        vs = [(r[rk] - r[sk]) * 1000.0 for r in rows if r.get(sk) is not None and r.get(rk) is not None]
        if vs:
            skews[k] = {"mean_ms": round(sum(vs) / len(vs), 2), "min_ms": round(min(vs), 2), "max_ms": round(max(vs), 2)}

    # Resource summary from resource_timeline.csv
    res_summary = {}
    res_p = run_dir / "resource_timeline.csv"
    if res_p.exists():
        with open(res_p) as f:
            rrows = list(csv.DictReader(f))
        by_proc: Dict[str, List[Dict]] = {}
        for rr in rrows:
            by_proc.setdefault(rr["proc"], []).append(rr)
        clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"]) if hasattr(os, "sysconf") else 100
        for pname, pr in by_proc.items():
            rss = [int(x["rss_kib"]) / 1024.0 for x in pr]
            t0, t1 = float(pr[0]["wall_rel_s"]), float(pr[-1]["wall_rel_s"])
            tk0, tk1 = int(pr[0]["cpu_ticks"]), int(pr[-1]["cpu_ticks"])
            cpu_pct = 100.0 * ((tk1 - tk0) / clk_tck) / max(1e-3, t1 - t0)
            stat_rss = [int(x["rss_kib"]) / 1024.0 for x in pr if "stat" in x["phase"] or "pause" in x["phase"] or "stop" in x["phase"]]
            res_summary[pname] = {
                "pid": int(pr[0]["pid"]),
                "rss_start_mib": round(rss[0], 2),
                "rss_end_mib": round(rss[-1], 2),
                "rss_max_mib": round(max(rss), 2),
                "rss_delta_mib": round(rss[-1] - rss[0], 2),
                "stat_rss_span_mib": round(max(stat_rss) - min(stat_rss), 2) if len(stat_rss) >= 2 else None,
                "cpu_avg_pct_1core": round(cpu_pct, 2),
            }

    return {
        "profile": summary["profile"],
        "summary": summary,
        "localization": loc,
        "diagnostics": diag,
        "timing_skew_ms": skews,
        "resources": res_summary,
        "rows": rows,
        "al_terra": al_terra,
        "al_filt": al_filt,
        "al_map": al_map,
    }


def _plot_all(results: List[Dict], out_dir: Path) -> None:
    by_name = {r["profile"]: r for r in results}
    # Prefer E_mixed_600s for detailed time-series plots, fall back to longest available run
    ref = by_name.get("E_mixed_600s") or max(results, key=lambda r: r["summary"]["actual_sim_s"])
    rows = ref["rows"]
    t = [r["sim_rel_s"] for r in rows]

    # 1. XY trajectories (E & F or all moving runs)
    mv = [r for r in results if r["profile"] != "A_stationary_300s" and r["localization"]["gt_distance_m"] > 0.5]
    n = min(4, len(mv))
    if n > 0:
        fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.4))
        if n == 1:
            axes = [axes]
        for ax, rec in zip(axes, mv[-n:]):
            rs = rec["rows"]
            ax.plot([x["gt_x"] for x in rs if x["gt_x"] is not None], [x["gt_y"] for x in rs if x["gt_y"] is not None], color=COLORS["gt"], lw=1.8, label="GT (eval)")
            ax.plot([p[0] for p in rec["al_terra"] if p[0] is not None], [p[1] for p in rec["al_terra"] if p[1] is not None], color=COLORS["terra"], lw=1.0, alpha=0.8, label="Terra odom")
            ax.plot([p[0] for p in rec["al_filt"] if p[0] is not None], [p[1] for p in rec["al_filt"] if p[1] is not None], color=COLORS["filt"], lw=1.2, ls="--", label="Filt odom")
            ax.plot([p[0] for p in rec["al_map"] if p[0] is not None], [p[1] for p in rec["al_map"] if p[1] is not None], color=COLORS["map"], lw=1.2, ls=":", label="Map TF")
            ax.set_title(rec["profile"], fontsize=9.5)
            ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc="best")
        fig.suptitle("Task 16 — XY Trajectories (Initial SE(2) Spawn Aligned)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / "01_xy_trajectories.png", dpi=130)
        plt.close(fig)

    # 2. Horizontal error vs simulation time (ref run)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for label, al, c, ls in [("Terramechanic odom", ref["al_terra"], COLORS["terra"], "-"),
                             ("Filtered odom", ref["al_filt"], COLORS["filt"], "--"),
                             ("Map TF", ref["al_map"], COLORS["map"], ":")]:
        tx, ex = [], []
        for r, p in zip(rows, al):
            if p[0] is not None and r["gt_x"] is not None:
                tx.append(r["sim_rel_s"])
                ex.append(math.hypot(p[0] - r["gt_x"], p[1] - r["gt_y"]))
        ax.plot(tx, ex, color=c, ls=ls, lw=1.5, label=label)
    ax.set_xlabel("Relative simulation time (s)")
    ax.set_ylabel("Horizontal error (m)")
    ax.set_title(f"Task 16 — Horizontal Error vs. Time ({ref['profile']}, SE(2) Spawn Aligned)")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(out_dir / "02_horizontal_error_vs_time.png", dpi=130); plt.close(fig)

    # 3. Yaw discrepancy vs simulation time
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for label, al, c, ls in [("Terramechanic odom", ref["al_terra"], COLORS["terra"], "-"),
                             ("Filtered odom", ref["al_filt"], COLORS["filt"], "--"),
                             ("Map TF", ref["al_map"], COLORS["map"], ":")]:
        tx, yx = [], []
        for r, p in zip(rows, al):
            if p[2] is not None and r["gt_yaw_deg"] is not None:
                tx.append(r["sim_rel_s"])
                yx.append(_wrap_deg(p[2] - r["gt_yaw_deg"]))
        ax.plot(tx, yx, color=c, ls=ls, lw=1.4, label=label)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("Relative simulation time (s)"); ax.set_ylabel("Yaw error (deg)")
    ax.set_title(f"Task 16 — Yaw Discrepancy vs. Time ({ref['profile']})")
    ax.grid(True, alpha=0.3); ax.legend(loc="best", fontsize=9)
    fig.tight_layout(); fig.savefig(out_dir / "03_yaw_discrepancy_vs_time.png", dpi=130); plt.close(fig)

    # 4. Wheel rotation vs physical movement
    fig, ax = plt.subplots(figsize=(11, 4.8))
    gt_spd = [0.0]
    for a, b in zip(rows, rows[1:]):
        dt = b["sim_rel_s"] - a["sim_rel_s"]
        gt_spd.append(math.hypot(b["gt_x"] - a["gt_x"], b["gt_y"] - a["gt_y"]) / dt if (dt > 1e-6 and a["gt_x"] is not None and b["gt_x"] is not None) else float("nan"))
    rw = [0.5 * (abs(r["bl_vel"] or 0.0) + abs(r["br_vel"] or 0.0)) * 0.175 for r in rows]
    fw = [0.5 * (abs(r["fl_vel"] or 0.0) + abs(r["fr_vel"] or 0.0)) * 0.175 for r in rows]
    ax.plot(t, [abs(r["cmd_v"]) for r in rows], color=COLORS["cmd"], ls="--", lw=1.2, label="|cmd_v| (m/s)")
    ax.plot(t, gt_spd, color=COLORS["gt"], lw=1.6, label="GT speed (m/s)")
    ax.plot(t, rw, color=COLORS["rear"], lw=1.1, alpha=0.85, label="Rear |ω|·r (m/s)")
    ax.plot(t, fw, color=COLORS["front"], lw=1.1, ls=":", label="Front |ω|·r (m/s)")
    ax.set_xlabel("Relative simulation time (s)"); ax.set_ylabel("Speed (m/s)")
    ax.set_title(f"Task 16 — Wheel Rotation vs. Physical Speed ({ref['profile']})")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    fig.tight_layout(); fig.savefig(out_dir / "04_wheel_rotation_vs_physical_motion.png", dpi=130); plt.close(fig)

    # 5. Stall diagnostic vs observed motion
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    ax0.plot(t, gt_spd, color=COLORS["gt"], lw=1.4, label="Physical GT speed (m/s)")
    ax0.set_ylabel("Speed (m/s)"); ax0.grid(True, alpha=0.3); ax0.legend(loc="upper right", fontsize=8.5)
    ax0.set_title(f"Task 16 — Existing stall_active Diagnostic vs. Physical Motion ({ref['profile']})")
    ax1.step(t, [1.0 if r.get("stall_active") else 0.0 for r in rows], where="post", color=COLORS["rear"], lw=1.6, label="/terramechanic/stall_active")
    ax1.set_ylim(-0.15, 1.25); ax1.set_ylabel("Flag (0/1)"); ax1.set_xlabel("Relative simulation time (s)")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out_dir / "05_stall_diagnostic_vs_motion.png", dpi=130); plt.close(fig)

    # 6. Slip-ratio distribution across runs
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    labels, data_s = [], []
    for rec in results:
        sv = [r["slip_ratio"] for r in rec["rows"] if r.get("slip_ratio") is not None]
        if sv:
            labels.append(rec["profile"].replace("_", "\n"))
            data_s.append(sv)
    if data_s:
        ax.boxplot(data_s, labels=labels, showfliers=False)
        ax.axhline(0.7, color="orange", ls="--", lw=1.2, label="stall_slip_ratio_thresh (0.7)")
        ax.axhline(0.95, color="red", ls=":", lw=1.2, label="max_slip_ratio (0.95)")
    ax.set_ylabel("Slip ratio"); ax.set_title("Task 16 — /terramechanic/slip_ratio Distribution Across Experiments")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out_dir / "06_slip_ratio_distribution.png", dpi=130); plt.close(fig)

    # 7. ZUPT activation timeline
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)
    ax0.plot(t, [abs(r["cmd_v"]) for r in rows], color=COLORS["cmd"], lw=1.3, label="|cmd_v| (m/s)")
    ax0.plot(t, gt_spd, color=COLORS["gt"], lw=1.2, alpha=0.85, label="GT speed (m/s)")
    ax0.set_ylabel("Speed (m/s)"); ax0.grid(True, alpha=0.3); ax0.legend(loc="upper right", fontsize=8.5)
    ax0.set_title(f"Task 16 — ZUPT Activation Timeline ({ref['profile']})")
    ax1.step(t, [1.0 if r.get("zupt_active") else 0.0 for r in rows], where="post", color="teal", lw=1.5, label="/terramechanic/zupt_active")
    ax1.set_ylim(-0.15, 1.25); ax1.set_ylabel("Flag (0/1)"); ax1.set_xlabel("Relative simulation time (s)")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out_dir / "07_zupt_activation_timeline.png", dpi=130); plt.close(fig)

    # 8. Steering and reversal validation (task15_10phase or C_steer_rev_180s)
    st_rec = by_name.get("task15_10phase") or by_name.get("C_steer_rev_180s") or ref
    sr = st_rec["rows"]; st_t = [r["sim_rel_s"] for r in sr]
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    ax0.plot(st_t, [r["fl_steer_deg"] for r in sr], "b-", lw=1.4, label="Meas steer j0 (y<0, RIGHT, deg)")
    ax0.plot(st_t, [r["fr_steer_deg"] for r in sr], "r-", lw=1.4, label="Meas steer j1 (y>0, LEFT, deg)")
    ax0.axhline(14.989, color="k", ls=":", lw=1.1, label="URDF limit (±14.99°)")
    ax0.axhline(-14.989, color="k", ls=":", lw=1.1)
    ax0.set_ylabel("Steering (deg)"); ax0.grid(True, alpha=0.3); ax0.legend(loc="lower left", fontsize=8, ncol=3)
    ax0.set_title(f"Task 16 — Steering & Reversal Validation ({st_rec['profile']}, exit={st_rec['summary']['termination_reason']})")
    ax1.plot(st_t, [r["cmd_v"] for r in sr], "k--", lw=1.4, label="cmd_v (m/s)")
    ax1.plot(st_t, [r["imu_gz"] for r in sr], "g-", lw=1.4, label="IMU gyro_z (rad/s)")
    ax1.axhline(0, color="gray", lw=0.6)
    ax1.set_ylabel("cmd_v / gyro_z"); ax1.set_xlabel("Relative simulation time (s)")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out_dir / "08_steering_and_reversal_validation.png", dpi=130); plt.close(fig)

    # 9. Watchdog v3 detection & stoppage summary bar chart
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    xl = [r["profile"].replace("_", "\n") for r in results]
    planned = [r["summary"]["planned_sim_s"] for r in results]
    actual = [r["summary"]["actual_sim_s"] for r in results]
    ix = list(range(len(results)))
    ax0.bar([i - 0.18 for i in ix], planned, width=0.35, label="Planned (s)", color="#bdbdbd")
    ax0.bar([i + 0.18 for i in ix], actual, width=0.35, label="Actual (s)", color="#31a354")
    ax0.set_xticks(ix); ax0.set_xticklabels(xl, fontsize=7.5)
    ax0.set_ylabel("Sim duration (s)"); ax0.set_title("Planned vs. Actual Duration")
    ax0.grid(True, axis="y", alpha=0.3); ax0.legend(fontsize=8)
    settling = [(r["summary"].get("wheel_stop") or {}).get("settling_duration_s") or 0.0 for r in results]
    resid = [(r["summary"].get("wheel_stop") or {}).get("final_residual_wheel_vel_rad_s") or 0.0 for r in results]
    ax1.bar([i - 0.18 for i in ix], settling, width=0.35, label="Settling time (s)", color="#2b83ba")
    ax1.bar([i + 0.18 for i in ix], resid, width=0.35, label="Final |ω| (rad/s)", color="#d7191c")
    ax1.set_xticks(ix); ax1.set_xticklabels(xl, fontsize=7.5)
    ax1.set_title("Watchdog v3 Post-Stop Verification")
    ax1.grid(True, axis="y", alpha=0.3); ax1.legend(fontsize=8)
    fig.suptitle("Task 16 — Watchdog v3 Completion & Wheel Stoppage Summary", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(out_dir / "09_watchdog_detection_and_stoppage.png", dpi=130); plt.close(fig)

    # 10. CPU and memory consumption (ref run)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    res_p = Path(out_dir) / "runs" / ref["profile"] / "resource_timeline.csv"
    if res_p.exists():
        with open(res_p) as f:
            rrows = list(csv.DictReader(f))
        by_p: Dict[str, List[Dict]] = {}
        for rr in rrows:
            by_p.setdefault(rr["proc"], []).append(rr)
        clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"]) if hasattr(os, "sysconf") else 100
        for pname, pr in sorted(by_p.items()):
            rt = [float(x["sim_rel_s"]) for x in pr]
            rss = [int(x["rss_kib"]) / 1024.0 for x in pr]
            ax0.plot(rt, rss, lw=1.5, label=pname)
            cpu = []
            ct = []
            for a, b in zip(pr, pr[1:]):
                dt = float(b["wall_rel_s"]) - float(a["wall_rel_s"])
                if dt > 0.1:
                    cpu.append(100.0 * ((int(b["cpu_ticks"]) - int(a["cpu_ticks"])) / clk) / dt)
                    ct.append(float(b["sim_rel_s"]))
            if ct:
                ax1.plot(ct, cpu, lw=1.2, alpha=0.85, label=pname)
    ax0.set_ylabel("RSS (MiB)"); ax0.grid(True, alpha=0.3); ax0.legend(loc="best", fontsize=8, ncol=2)
    ax0.set_title(f"Task 16 — Process Memory & CPU Usage ({ref['profile']})")
    ax1.set_ylabel("CPU (% of 1 core)"); ax1.set_xlabel("Relative simulation time (s)")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out_dir / "10_cpu_and_memory.png", dpi=130); plt.close(fig)

    # 11. Measurement timing discrepancies
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for k, sk, rk, c in [("IMU", "imu_src_s", "imu_recv_s", "#2b83ba"),
                         ("Joint states", "js_src_s", "js_recv_s", "#e66101"),
                         ("Terra odom", "terra_src_s", "terra_recv_s", "#1b7837"),
                         ("Filt odom", "filt_src_s", "filt_recv_s", "#762a83")]:
        tx = [r["sim_rel_s"] for r in rows if r.get(sk) is not None and r.get(rk) is not None]
        yx = [(r[rk] - r[sk]) * 1000.0 for r in rows if r.get(sk) is not None and r.get(rk) is not None]
        if tx:
            ax.plot(tx, yx, lw=1.2, alpha=0.85, color=c, label=k)
    ax.set_xlabel("Relative simulation time (s)"); ax.set_ylabel("sim_recv - header.stamp (ms)")
    ax.set_title(f"Task 16 — Source-to-Reception Timing Discrepancies ({ref['profile']})")
    ax.grid(True, alpha=0.3); ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out_dir / "11_timing_discrepancies.png", dpi=130); plt.close(fig)

    # 12. Cross-experiment comparison (RMSE by estimator)
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    t_rmse = [r["localization"]["terramechanic_odom"].get("rmse_m") or 0.0 for r in results]
    f_rmse = [r["localization"]["filtered_odom"].get("rmse_m") or 0.0 for r in results]
    m_rmse = [r["localization"]["map_tf"].get("rmse_m") or 0.0 for r in results]
    ax.bar([i - 0.25 for i in ix], t_rmse, width=0.25, color=COLORS["terra"], label="Terramechanic odom RMSE (m)")
    ax.bar(ix, f_rmse, width=0.25, color=COLORS["filt"], label="Filtered odom RMSE (m)")
    ax.bar([i + 0.25 for i in ix], m_rmse, width=0.25, color=COLORS["map"], label="Map TF RMSE (m)")
    ax.set_xticks(ix); ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel("Horizontal RMSE (m, SE(2) spawn aligned)")
    ax.set_title("Task 16 — Cross-Experiment Horizontal RMSE Comparison", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(out_dir / "12_cross_experiment_comparison.png", dpi=130); plt.close(fig)


def main() -> None:
    out_dir = Path("docs/validation/task16_extended_reliability")
    runs_dir = out_dir / "runs"
    results = []
    for name in EXP_ORDER:
        rec = analyze_run(runs_dir / name)
        if rec is not None:
            results.append(rec)
    if not results:
        raise SystemExit("No completed run directories found.")

    # Save compact JSON summaries (excluding raw rows)
    manifest = {
        "task": "task16_extended_reliability",
        "experiments": [
            {
                "profile": r["profile"],
                "planned_sim_s": r["summary"]["planned_sim_s"],
                "actual_sim_s": r["summary"]["actual_sim_s"],
                "actual_wall_s": r["summary"]["actual_wall_s"],
                "termination_reason": r["summary"]["termination_reason"],
                "terminated_normally": r["summary"]["terminated_normally"],
                "samples": r["summary"]["samples"],
                "raw_samples_bytes": r["summary"]["raw_samples_bytes"],
                "alignment": "initial SE(2) spawn alignment only (no full-trajectory best-fit)",
            }
            for r in results
        ],
    }
    (out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    metrics = {r["profile"]: {"localization": r["localization"], "timing_skew_ms": r["timing_skew_ms"], "integrity": r["summary"]["integrity"]} for r in results}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    diag_sum = {r["profile"]: r["diagnostics"] for r in results}
    (out_dir / "diagnostic_summary.json").write_text(json.dumps(diag_sum, indent=2) + "\n")

    wd_sum = {
        r["profile"]: {
            "termination_reason": r["summary"]["termination_reason"],
            "terminated_normally": r["summary"]["terminated_normally"],
            "direction_reversals_seen": r["summary"]["direction_reversals_seen"],
            "cleanup": r["summary"]["cleanup"],
            "wheel_stop": r["summary"]["wheel_stop"],
        }
        for r in results
    }
    (out_dir / "watchdog_v3_results.json").write_text(json.dumps(wd_sum, indent=2) + "\n")

    res_sum = {r["profile"]: r["resources"] for r in results}
    (out_dir / "resource_summary.json").write_text(json.dumps(res_sum, indent=2) + "\n")

    # comparison_table.csv
    with open(out_dir / "comparison_table.csv", "w", newline="") as f:
        cols = [
            "profile", "planned_sim_s", "actual_sim_s", "termination_reason", "wheel_stop_status",
            "gt_distance_m", "terra_rmse_m", "filt_rmse_m", "map_rmse_m", "map_p95_m", "map_max_m",
            "map_final_m", "stall_fp_s", "slip_sat_pct", "zupt_s", "tf_conflicts", "clock_resets",
        ]
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in results:
            ws = r["summary"].get("wheel_stop") or {}
            w.writerow({
                "profile": r["profile"],
                "planned_sim_s": r["summary"]["planned_sim_s"],
                "actual_sim_s": r["summary"]["actual_sim_s"],
                "termination_reason": r["summary"]["termination_reason"],
                "wheel_stop_status": ws.get("status"),
                "gt_distance_m": r["localization"]["gt_distance_m"],
                "terra_rmse_m": r["localization"]["terramechanic_odom"].get("rmse_m"),
                "filt_rmse_m": r["localization"]["filtered_odom"].get("rmse_m"),
                "map_rmse_m": r["localization"]["map_tf"].get("rmse_m"),
                "map_p95_m": r["localization"]["map_tf"].get("p95_m"),
                "map_max_m": r["localization"]["map_tf"].get("max_m"),
                "map_final_m": r["localization"]["map_tf"].get("final_m"),
                "stall_fp_s": r["diagnostics"]["stall_false_positive_duration_s"],
                "slip_sat_pct": r["diagnostics"]["slip_saturated_pct"],
                "zupt_s": r["diagnostics"]["zupt_active_duration_s"],
                "tf_conflicts": len(r["summary"]["integrity"].get("tf_conflicts", {})),
                "clock_resets": r["summary"]["integrity"].get("clock_resets", 0),
            })

    _plot_all(results, out_dir)
    print(f"Analyzed {len(results)} experiments and generated 12 plots in {out_dir}")


if __name__ == "__main__":
    main()
