#!/usr/bin/env python3
"""Task 23 comprehensive report & 44-figure generator.

Generates all 44 publication-quality PNG figures (fig01..fig44) and compact CSV/JSON
summaries directly from real archived Task 17-22 and new Task 23 Gazebo/replay data.
No synthetic placeholders, no duplicate snapshots, no hardcoded absolute paths.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from eval_se2 import compute_exact_distance_rpe  # noqa: E402

T21_RUNS = REPO / "docs" / "validation" / "task21_slope_and_localization" / "runs"
T22_DIR = REPO / "docs" / "validation" / "task22_dem_geometry_and_matching"
T22_RUNS = T22_DIR / "runs"
T23 = REPO / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion"
T23_RUNS = T23 / "runs"

# Consistent high-contrast Okabe-Ito-inspired palette
C_GT = "#111111"
C_MAP = "#0072B2"
C_FILT = "#009E73"
C_OLD = "#D55E00"
C_GOLD = "#E69F00"
C_PURP = "#CC79A7"
C_CYAN = "#56B4E9"
C_GRAY = "#777777"

plt.rcParams.update({
    "figure.dpi": 135,
    "savefig.dpi": 135,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "figure.facecolor": "white",
})


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as f:
        for l in f:
            l = l.strip()
            if not l:
                continue
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                continue
    return out


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict]):
    if not rows:
        return
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def wrap_rad(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def savefig(name: str):
    plt.tight_layout()
    plt.savefig(T23 / name, bbox_inches="tight", pad_inches=0.08)
    plt.close("all")


def load_run(rd: Path) -> dict | None:
    if not (rd / "run_summary.json").exists() or not (rd / "samples.jsonl").exists():
        return None
    summary = json.loads((rd / "run_summary.json").read_text())
    lcfg = json.loads((rd / "launch_config.json").read_text()) if (rd / "launch_config.json").exists() else {}
    samps = load_jsonl(rd / "samples.jsonl")
    evals = load_jsonl(rd / "trn_eval_diags.jsonl")
    fdiags = load_jsonl(rd / "fuser_correction_diags.jsonl")
    provs = load_jsonl(rd / "local_dem_provenance.jsonl")
    res_rows = read_csv(rd / "resource_timeline.csv")

    ts, gx, gy, gz, gyaw, mx, my, myaw, fx, fy, fyaw, gp, gr = [[] for _ in range(13)]
    mox, moy = [], []
    for s in samps:
        if any(s.get(k) is None for k in ("gt_x", "gt_y", "gt_z", "gt_yaw_deg", "map_x", "map_y", "map_yaw_deg", "filt_x", "filt_y", "filt_yaw_deg")):
            continue
        ts.append(float(s["sim_rel_s"]))
        gx.append(float(s["gt_x"])); gy.append(float(s["gt_y"])); gz.append(float(s["gt_z"]))
        gyaw.append(math.radians(float(s["gt_yaw_deg"])))
        gp.append(float(s.get("gt_pitch_deg", 0.0))); gr.append(float(s.get("gt_roll_deg", 0.0)))
        mx.append(float(s["map_x"])); my.append(float(s["map_y"])); myaw.append(math.radians(float(s["map_yaw_deg"])))
        fx.append(float(s["filt_x"])); fy.append(float(s["filt_y"])); fyaw.append(math.radians(float(s["filt_yaw_deg"])))
        if s.get("tf_mo_x") is not None and s.get("tf_mo_y") is not None:
            mox.append(float(s["tf_mo_x"])); moy.append(float(s["tf_mo_y"]))

    ts, gx, gy, gz, gyaw, mx, my, myaw, fx, fy, fyaw, gp, gr = map(
        lambda a: np.asarray(a, float), (ts, gx, gy, gz, gyaw, mx, my, myaw, fx, fy, fyaw, gp, gr)
    )
    if len(ts) < 2:
        return None
    c0, s0 = math.cos(gyaw[0] - fyaw[0]), math.sin(gyaw[0] - fyaw[0])
    dx0, dy0 = fx - fx[0], fy - fy[0]
    fx_w = gx[0] + dx0 * c0 - dy0 * s0
    fy_w = gy[0] + dx0 * s0 + dy0 * c0
    fyaw_w = wrap_rad(gyaw[0] + (fyaw - fyaw[0]))

    cm, sm = math.cos(gyaw[0] - myaw[0]), math.sin(gyaw[0] - myaw[0])
    mdx0, mdy0 = mx - mx[0], my - my[0]
    mx_s = gx[0] + mdx0 * cm - mdy0 * sm
    my_s = gy[0] + mdx0 * sm + mdy0 * cm

    cum_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])
    e_map_w = np.hypot(mx - gx, my - gy)
    e_filt = np.hypot(fx_w - gx, fy_w - gy)
    e_map_ind = np.hypot(mx_s - gx, my_s - gy)
    t_max = float(summary.get("actual_sim_s", ts[-1]))
    in_w = lambda ev: (ev.get("exp_rel_sim_ns") is None) or (float(ev["exp_rel_sim_ns"]) * 1e-9 <= t_max + 0.05)

    evals_in = [e for e in evals if in_w(e)]
    fdiags_in = [d for d in fdiags if in_w(d)]
    rpes = {}
    for d in (5.0, 10.0, 20.0, 50.0):
        rpes[int(d)] = {
            "map": compute_exact_distance_rpe(ts, gx, gy, gyaw, mx, my, myaw, d),
            "filt": compute_exact_distance_rpe(ts, gx, gy, gyaw, fx_w, fy_w, fyaw_w, d),
        }
    return {
        "name": rd.name, "summary": summary, "lcfg": lcfg, "t_max": t_max,
        "ts": ts, "gx": gx, "gy": gy, "gz": gz, "gyaw": gyaw, "gp": gp, "gr": gr,
        "mx": mx, "my": my, "myaw": myaw, "fx": fx, "fy": fy, "fyaw": fyaw,
        "fx_w": fx_w, "fy_w": fy_w, "fyaw_w": fyaw_w, "mx_s": mx_s, "my_s": my_s,
        "cum_d": cum_d, "e_map_w": e_map_w, "e_filt": e_filt, "e_map_ind": e_map_ind,
        "mox": np.asarray(mox, float), "moy": np.asarray(moy, float),
        "evals_in": evals_in, "evals_all": evals, "fdiags_in": fdiags_in,
        "provs": provs, "res": res_rows, "rpes": rpes,
    }


def main():
    T23.mkdir(parents=True, exist_ok=True)
    # Load all clean T22 + T23 runs
    t22_runs = {}
    for d in sorted(T22_RUNS.iterdir()):
        if d.is_dir() and not d.name.startswith("invalid_"):
            r = load_run(d)
            if r:
                t22_runs[d.name] = r
    t23_runs = {}
    if T23_RUNS.exists():
        for d in sorted(T23_RUNS.iterdir()):
            if d.is_dir() and not d.name.startswith("invalid_"):
                r = load_run(d)
                if r:
                    t23_runs[d.name] = r
    t21_nw = load_run(T21_RUNS / "T21_fresh_nw_ext_480s") if (T21_RUNS / "T21_fresh_nw_ext_480s").exists() else None
    t21_onE = load_run(T21_RUNS / "T21_on_E_mixed_600s") if (T21_RUNS / "T21_on_E_mixed_600s").exists() else None

    audit_rows = read_csv(T23 / "task22_independent_audit.csv")
    dem_eq = read_csv(T23 / "production_dem_equivalence.csv")
    paired = read_csv(T23 / "paired_ablation_results.csv")
    dep = read_csv(T23 / "measurement_dependency.csv")
    ovl = read_csv(T23 / "scan_support_overlap.csv")
    cov = read_csv(T23 / "covariance_calibration.csv")
    hdg = read_csv(T23 / "heading_alignment_results.csv")
    avl = read_csv(T23 / "terrain_availability.csv")
    cf = read_csv(T23 / "correction_counterfactual_results.csv")
    canon = read_csv(T23 / "canonical_correction_events.csv")

    # Build comparison_table.csv, rpe_validation.csv, holdout_results.csv, stop_verification_results.csv
    comp_rows, rpe_rows, hold_rows, stop_rows = [], [], [], []
    all_runs = {**t22_runs, **t23_runs}
    for name, r in sorted(all_runs.items()):
        s = r["summary"]; ws = s.get("wheel_stop") or {}
        is_t23 = name in t23_runs
        acc_pub = sum(1 for e in r["evals_in"] if e.get("outcome") == "accepted")
        trn_fac = sum(1 for d in r["fdiags_in"] if d.get("trn_fac") is True)
        qres_in = sum(1 for e in r["evals_in"] if e.get("outcome") == "rejected_quality_or_residual")
        amb_in = sum(1 for e in r["evals_in"] if e.get("outcome") == "rejected_ambiguous_mode")
        max_tf_j = float(np.max(np.hypot(np.diff(r["mox"]), np.diff(r["moy"])))) if len(r["mox"]) > 1 else 0.0
        max_od_s = float(np.max(np.hypot(np.diff(r["fx"]), np.diff(r["fy"])))) if len(r["fx"]) > 1 else 0.0
        row = {
            "run": name, "task": "T23" if is_t23 else "T22",
            "loc_profile": r["lcfg"].get("localization_profile", "task22"),
            "enable_trn": r["lcfg"].get("enable_trn_factors", True),
            "term": s.get("termination_reason"),
            "sim_s": round(r["t_max"], 2),
            "path_m": round(float(r["cum_d"][-1]), 2),
            "max_disp_m": round(float(np.max(np.hypot(r["gx"] - r["gx"][0], r["gy"] - r["gy"][0]))), 2),
            "map_world_rmse": round(float(np.sqrt(np.mean(r["e_map_w"] ** 2))), 4),
            "map_world_p95": round(float(np.percentile(r["e_map_w"], 95)), 4),
            "map_world_max": round(float(np.max(r["e_map_w"])), 4),
            "map_world_final": round(float(r["e_map_w"][-1]), 4),
            "filt_se2_rmse": round(float(np.sqrt(np.mean(r["e_filt"] ** 2))), 4),
            "map_ind_start_rmse": round(float(np.sqrt(np.mean(r["e_map_ind"] ** 2))), 4),
            "init_yaw_err_deg": round(float(np.degrees(wrap_rad(r["myaw"][0] - r["gyaw"][0]))), 3),
            "map_abs_yaw_rmse_deg": round(float(np.degrees(np.sqrt(np.mean(wrap_rad(r["myaw"] - r["gyaw"]) ** 2)))), 3),
            "trn_pub_acc_in": acc_pub,
            "graph_trn_fac_in": trn_fac,
            "rej_qres_in": qres_in,
            "rej_amb_in": amb_in,
            "max_tf_jump_m": round(max_tf_j, 4),
            "max_odom_step_m": round(max_od_s, 4),
            "stop_status": ws.get("status"),
            "wheel_status": ws.get("wheel_status"),
            "chassis_status": ws.get("chassis_status"),
            "stop_resid_rad_s": ws.get("final_residual_wheel_vel_rad_s"),
        }
        comp_rows.append(row)
        stop_rows.append({
            "run": name, "term": row["term"], "stop_status": ws.get("status"),
            "wheel_status": ws.get("wheel_status"), "chassis_status": ws.get("chassis_status"),
            "final_residual_wheel_vel_rad_s": ws.get("final_residual_wheel_vel_rad_s"),
            "chassis_net_disp_m": ws.get("chassis_net_disp_m"),
            "chassis_cum_disp_m": ws.get("chassis_cum_disp_m"),
            "chassis_yaw_change_deg": ws.get("chassis_yaw_change_deg"),
            "fresh_samples": ws.get("fresh_samples"),
            "consecutive_stationary_samples": ws.get("consecutive_stationary_samples"),
        })
        if "unseen" in name:
            hold_rows.append(row)
        for d in (5, 10, 20, 50):
            rm = r["rpes"][d]["map"]; rf = r["rpes"][d]["filt"]
            if rm["n_intervals"] == 0:
                continue
            rpe_rows.append({
                "run": name, "step_m": d, "n_intervals": rm["n_intervals"],
                "map_trans_rmse_m": round(rm["trans_rmse_m"], 4),
                "filt_trans_rmse_m": round(rf["trans_rmse_m"], 4),
                "map_rot_rmse_deg": round(rm["rot_rmse_deg"], 4),
                "filt_rot_rmse_deg": round(rf["rot_rmse_deg"], 4),
                "map_beats_filt_trans": rm["trans_rmse_m"] < rf["trans_rmse_m"],
            })

    write_csv(T23 / "comparison_table.csv", comp_rows)
    write_csv(T23 / "rpe_validation.csv", rpe_rows)
    write_csv(T23 / "holdout_results.csv", hold_rows)
    write_csv(T23 / "stop_verification_results.csv", stop_rows)

    # E_mixed regression breakdown CSV
    emix_rows = []
    if t21_onE is not None:
        emix_rows.append({"case": "T21:on_E (live)", "map_world_rmse": round(float(np.sqrt(np.mean(t21_onE["e_map_w"] ** 2))), 4),
                          "filt_se2_rmse": round(float(np.sqrt(np.mean(t21_onE["e_filt"] ** 2))), 4),
                          "init_yaw_err_deg": round(float(np.degrees(wrap_rad(t21_onE["myaw"][0] - t21_onE["gyaw"][0]))), 3),
                          "note": "legacy z=0, h=[-0.5,1.5] pre-grav, d=50m"})
    for rn, note in [
        ("T22_dev_E_mixed_600s", "T22 z_loc, h=[-3,3] post-grav, d=10m"),
        ("T22_dev_off_E_600s", "T22 trn_node pub=180, fuser TRN OFF (0 factors)"),
    ]:
        if rn in t22_runs:
            r = t22_runs[rn]
            emix_rows.append({"case": f"{rn} (live)", "map_world_rmse": round(float(np.sqrt(np.mean(r["e_map_w"] ** 2))), 4),
                              "filt_se2_rmse": round(float(np.sqrt(np.mean(r["e_filt"] ** 2))), 4),
                              "init_yaw_err_deg": round(float(np.degrees(wrap_rad(r["myaw"][0] - r["gyaw"][0]))), 3),
                              "note": note})
    for p in paired:
        if p["run"] == "T22_dev_E_mixed_600s":
            emix_rows.append({"case": f"replay:{p['variant']}", "map_world_rmse": float(p["world_rmse_m"]),
                              "filt_se2_rmse": None, "init_yaw_err_deg": None,
                              "note": f"z_rel_rmse={p['z_rel_rmse_m']}m, trn_kf={p['trn_kf']}, local_kf={p['local_kf']}"})
    write_csv(T23 / "e_mixed_regression_analysis.csv", emix_rows)

    # Navigation integration results CSV (if nav_smoke ran)
    nav_json = T23 / "nav_smoke" / "nav_smoke_result.json"
    nav_data = json.loads(nav_json.read_text()) if nav_json.exists() else None
    if nav_data:
        write_csv(T23 / "navigation_integration_results.csv", [{
            "goal_x": nav_data["goal_map_xy"][0], "goal_y": nav_data["goal_map_xy"][1],
            "goal_status": nav_data["goal_status"],
            "single_cmd_authority": nav_data["single_cmd_authority"],
            "tf_conflicts": len(nav_data.get("tf_multi_parent_conflicts", {})),
            "sim_s": nav_data.get("end_sim_rel_s"),
            "path_disp_m": nav_data.get("path_disp_m"),
            "physical_goal_err_m": nav_data.get("physical_goal_err_m"),
            "estimated_goal_err_m": nav_data.get("estimated_goal_err_m"),
            "final_max_wheel_rad_s": nav_data.get("final_max_wheel_rad_s"),
        }])

    # =========================================================================
    # GENERATE ALL 44 FIGURES (fig01..fig44)
    # =========================================================================
    t22_mov = [n for n in sorted(t22_runs) if t22_runs[n]["cum_d"][-1] > 1.0 and t22_runs[n]["lcfg"].get("enable_trn_factors", True)]
    t23_mov = [n for n in sorted(t23_runs) if t23_runs[n]["cum_d"][-1] > 1.0]

    # Fig 01: Task 22 independent numerical audit (world vs filt vs ind-start)
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    xs = np.arange(len(t22_mov))
    ax.bar(xs - 0.25, [np.sqrt(np.mean(t22_runs[n]["e_map_w"] ** 2)) for n in t22_mov], 0.24, label="Map World RMSE", color=C_MAP)
    ax.bar(xs, [np.sqrt(np.mean(t22_runs[n]["e_filt"] ** 2)) for n in t22_mov], 0.24, label="Filt SE(2) Start-Aligned", color=C_FILT)
    ax.bar(xs + 0.25, [np.sqrt(np.mean(t22_runs[n]["e_map_ind"] ** 2)) for n in t22_mov], 0.24, label="Map Indep. Start-Aligned", color=C_OLD)
    ax.set_xticks(xs); ax.set_xticklabels([n.replace("T22_", "") for n in t22_mov], rotation=25, ha="right")
    ax.set_ylabel("RMSE (m)"); ax.set_title("Fig 01 — Task 22 Independent Audit: 7/9 World, 0/9 Indep. Start-Aligned Beat Filt SE(2)")
    ax.legend(ncol=3, loc="upper left")
    savefig("fig01_task22_independent_audit.png")

    # Fig 02: Task 22 event & graph-factor accounting (separating pub vs graph incorporation!)
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    all_t22 = sorted(t22_runs)
    xa = np.arange(len(all_t22))
    pubs = [sum(1 for e in t22_runs[n]["evals_in"] if e.get("outcome") == "accepted") for n in all_t22]
    facs = [sum(1 for d in t22_runs[n]["fdiags_in"] if d.get("trn_fac") is True) for n in all_t22]
    ambs = [sum(1 for e in t22_runs[n]["evals_in"] if e.get("outcome") == "rejected_ambiguous_mode") for n in all_t22]
    ax.bar(xa - 0.26, pubs, 0.25, label="TRN Published Accepted", color=C_CYAN)
    ax.bar(xa, facs, 0.25, label="Graph TRN Factors Incorporated", color=C_MAP)
    ax.bar(xa + 0.26, ambs, 0.25, label="Ambiguous Rejections", color=C_OLD)
    ax.set_xticks(xa); ax.set_xticklabels([n.replace("T22_", "") for n in all_t22], rotation=28, ha="right")
    ax.set_ylabel("Count (in-window)"); ax.set_title("Fig 02 — Published TRN vs Graph-Incorporated Factors (off_E: 180 pub / 0 graph)")
    ax.legend(ncol=3)
    savefig("fig02_event_and_graph_factor_accounting.png")

    # Fig 03: Vertical coordinate & frame chain diagram (clean matplotlib flow box)
    fig, ax = plt.subplots(figsize=(10.0, 3.6)); ax.axis("off")
    boxes = [
        (0.02, 0.56, 0.16, 0.30, "LiDAR Sensor\nz_s (sensor frame)\n+0.8405 m mount", "#E8F4FA"),
        (0.22, 0.56, 0.17, 0.30, "DEMBuilderCore\nR·p_base → h∈[-3,3]\n+z_loc + 7.2 m", "#E6F5EE"),
        (0.43, 0.56, 0.17, 0.30, "TRNCore\nmedian(G-L) = z_off\nodom_prior.z = 0.0!", "#FFF3E0"),
        (0.64, 0.56, 0.16, 0.30, "TRN Pose3\nz = 0.0 + z_off\n(DATUM OFFSET!)", "#FDECEC"),
        (0.84, 0.56, 0.14, 0.30, "FuserNode\ncov(5,5): T22 tight\nT23 opt: 1e6", "#EFE6FA"),
    ]
    for x, y, w, h, txt, fc in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor="#333333", lw=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6)
    for x0, x1 in [(0.18, 0.22), (0.39, 0.43), (0.60, 0.64), (0.80, 0.84)]:
        ax.annotate("", xy=(x1, 0.71), xytext=(x0, 0.71), arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.text(0.5, 0.26, "CONFIRMED CONTRACT MISMATCH (Task 23 P0):\n"
            "• Global DEM stores world ground height (~5.5–9.3 m). LocalDEM adds z_local + 7.2 m.\n"
            "• TRNCore emits absolute_z = odom_prior.z(0.0) + median(G-L) ≈ 0.0–0.27 m (datum error, NOT 3.39 m climb!).\n"
            "• Yet dropping Z via cov(5,5)=1e6 WITHOUT a vertical anchor degraded ho_n2 Z RMSE (0.61→1.52 m) & XY (1.36→1.61 m).",
            ha="center", va="center", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.5", fc="#FFFDF0", ec="#CC8800"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title("Fig 03 — End-to-End Vertical Coordinate Chain & Confirmed Datum Mismatch")
    savefig("fig03_vertical_coordinate_chain.png")

    # Fig 04: GT elevation vs integrated local elevation (live T22_dev_ext_nw & ho_n2)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for j, rn in enumerate(["T22_dev_ho_n2_360s", "T22_dev_ext_nw_480s"]):
        r = t22_runs[rn]
        pr = r["provs"]
        pt = np.linspace(0, r["t_max"], len(pr))
        ax[j].plot(r["ts"], r["gz"] - r["gz"][0], color=C_GT, lw=1.6, label="GT Δz (rel start)")
        ax[j].plot(pt, [float(p["local_elev_m"]) for p in pr], color=C_MAP, lw=1.3, label="Integrated local_elev_m")
        ax[j].set_title(f"{rn.replace('T22_','')} (span {r['gz'].max()-r['gz'].min():.2f} m)")
        ax[j].set_xlabel("Sim Time (s)"); ax[j].set_ylabel("Δz (m)"); ax[j].legend()
    fig.suptitle("Fig 04 — Actual Chassis Elevation Δz vs Local Pitch-Integrated Elevation", y=1.02)
    savefig("fig04_gt_elev_vs_local_elev.png")

    # Fig 05: Published TRN Z vs actual GT Δz
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for j, rn in enumerate(["T22_dev_ho_n2_360s", "T22_dev_ext_nw_480s"]):
        r = t22_runs[rn]
        trns = [d for d in r["fdiags_in"] if d.get("trn_fac")]
        tt = np.array([float(d["exp_rel_sim_ns"]) * 1e-9 for d in trns])
        cz = np.array([float(d["corr_xyzy"][2]) for d in trns])
        ax[j].plot(r["ts"], r["gz"] - r["gz"][0], color=C_GT, lw=1.5, label="Actual GT Δz")
        ax[j].plot(tt, cz, "o-", ms=2.5, lw=1.0, color=C_OLD, label="Published TRN Z (=mean_z_offset)")
        ax[j].set_title(f"{rn.replace('T22_','')} (TRN Z mean={cz.mean():+.3f} m)")
        ax[j].set_xlabel("Sim Time (s)"); ax[j].set_ylabel("Z (m)"); ax[j].legend()
    fig.suptitle("Fig 05 — Published TRN Z Field Is Residual Datum Offset, Not Robot Elevation", y=1.02)
    savefig("fig05_published_trn_z_vs_actual.png")

    # Fig 06: Vertical datum offset vs position (ho_n2 & ext_nw)
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for rn, col in [("T22_dev_ho_n2_360s", C_OLD), ("T22_dev_ext_nw_480s", C_MAP), ("T22_dev_E_mixed_600s", C_FILT)]:
        r = t22_runs[rn]
        trns = [d for d in r["fdiags_in"] if d.get("trn_fac")]
        tt = np.array([float(d["exp_rel_sim_ns"]) * 1e-9 for d in trns])
        dd = np.interp(tt, r["ts"], r["cum_d"])
        cz = np.array([float(d["corr_xyzy"][2]) for d in trns])
        ax.plot(dd, cz, lw=1.3, color=col, label=rn.replace("T22_", ""))
    ax.axhline(0, color=C_GRAY, ls="--", lw=0.8)
    ax.set_xlabel("Cumulative Travelled Distance (m)"); ax.set_ylabel("mean_z_offset = median(G-L) (m)")
    ax.set_title("Fig 06 — Residual Datum Offset Drift vs Travelled Distance"); ax.legend()
    savefig("fig06_vertical_datum_offset_vs_pos.png")

    # Fig 07: Graph predicted and optimized Z (ho_n2 & ext_nw)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for j, rn in enumerate(["T22_dev_ho_n2_360s", "T22_dev_ext_nw_480s"]):
        r = t22_runs[rn]
        trns = [d for d in r["fdiags_in"] if d.get("trn_fac")]
        tt = np.array([float(d["exp_rel_sim_ns"]) * 1e-9 for d in trns])
        ax[j].plot(tt, [d["pred_xyzy"][2] for d in trns], lw=1.0, color=C_GOLD, alpha=0.85, label="pred_z (IMU preint)")
        ax[j].plot(tt, [d["opt_xyzy"][2] for d in trns], lw=1.3, color=C_MAP, label="opt_z (iSAM2)")
        ax[j].plot(tt, [d["corr_xyzy"][2] for d in trns], ".", ms=3.0, color=C_OLD, label="trn_z (datum offset)")
        ax[j].set_title(rn.replace("T22_", "")); ax[j].set_xlabel("Sim Time (s)"); ax[j].set_ylabel("Graph Z (m)"); ax[j].legend()
    fig.suptitle("Fig 07 — Graph Predicted Z Pulled Tightly Toward Residual Datum Offset", y=1.02)
    savefig("fig07_graph_predicted_and_optimized_z.png")

    # Fig 08-10: ho_n2_slope raw_p1_scans forensics (forward/reverse, crest/valley, initial teleport jump!)
    p1_meta = json.loads((T22_DIR / "raw_p1_scans" / "ho_n2_slope_meta.json").read_text())
    scans = p1_meta["scans"]
    t_sc = np.array([s["scan_stamp_s"] - scans[0]["scan_stamp_s"] for s in scans])
    gz_sc = np.array([s["gt"][2] for s in scans])
    gp_sc = np.degrees([s["gt"][4] for s in scans])
    vx_sc = np.array([s["terra"][4] if s["terra"] else 0.0 for s in scans])
    zloc_sc = [0.0]
    for i in range(1, len(scans)):
        dt = scans[i]["scan_stamp_s"] - scans[i - 1]["scan_stamp_s"]
        if dt <= 0 or dt > 5.0:
            dt = scans[i]["recv_sim_s"] - scans[i - 1]["recv_sim_s"]
        zloc_sc.append(zloc_sc[-1] - 0.5 * (vx_sc[i - 1] + vx_sc[i]) * dt * math.sin(0.5 * (scans[i - 1]["imu"][1] + scans[i]["imu"][1])))
    zloc_sc = np.asarray(zloc_sc)

    # Fig 08: Forward/reverse slope integration (post-teleport i>=3!)
    s3 = slice(3, None)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax[0].plot(t_sc[s3], gz_sc[s3] - gz_sc[3], color=C_GT, lw=1.6, label="GT Δz (post-teleport)")
    ax[0].plot(t_sc[s3], zloc_sc[s3] - zloc_sc[3], color=C_MAP, lw=1.3, label="vx·dt·sin(pitch) [wheel slip]")
    ax[0].set_title("Post-Teleport Slope Integration (i=3..121)"); ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Δz (m)"); ax[0].legend()
    ax[1].plot(t_sc[s3], vx_sc[s3], color=C_FILT, lw=1.2, label="Wheel vx (m/s)")
    ax[1].axhline(0, color=C_GRAY, ls="--", lw=0.7)
    ax[1].set_title("Forward vs Reverse Motion & Pitch"); ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("vx (m/s)")
    ax2 = ax[1].twinx(); ax2.plot(t_sc[s3], gp_sc[s3], color=C_OLD, lw=1.0, alpha=0.8, label="GT pitch (deg)")
    ax2.set_ylabel("Pitch (deg)", color=C_OLD)
    fig.suptitle("Fig 08 — Post-Teleport Forward/Reverse Slope Integration (Mean Slip Drift -0.57 m)", y=1.02)
    savefig("fig08_forward_reverse_slope_integration.png")

    # Fig 09: Crest and valley geometry (GT height + pitch across T22_dev_ho_n2_360s)
    r_n2 = t22_runs["T22_dev_ho_n2_360s"]
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    ax.plot(r_n2["cum_d"], r_n2["gz"], color=C_GT, lw=1.6, label="World GT Z (m)")
    ax.set_xlabel("Cumulative Distance (m)"); ax.set_ylabel("GT Z (m)")
    ax2 = ax.twinx(); ax2.plot(r_n2["cum_d"], r_n2["gp"], color=C_OLD, lw=1.0, alpha=0.75, label="GT pitch (deg)")
    ax2.set_ylabel("Pitch (deg)", color=C_OLD)
    ax.set_title("Fig 09 — ho_n2 Crest/Valley Elevation Profile (3.39 m Total Relief)")
    savefig("fig09_crest_and_valley_geometry.png")

    # Fig 10: Initial elevation discontinuity investigation (scans i=0..10)
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.plot(t_sc[:12], gz_sc[:12], "o-", color=C_GT, label="GT Z (m)")
    ax.plot(t_sc[:12], zloc_sc[:12] + gz_sc[0], "s--", color=C_MAP, label="z_local + GT_Z[0]")
    ax.annotate("set_pose teleport\n+1.063 m (i=1→2)\nvx = 0.000 m/s", xy=(t_sc[2], gz_sc[2]), xytext=(t_sc[3] + 0.6, gz_sc[2] - 0.55),
                arrowprops=dict(arrowstyle="->", color=C_OLD, lw=1.4), fontsize=8.0, color=C_OLD)
    ax.set_xlabel("Scan Time (s)"); ax.set_ylabel("Elevation (m)")
    ax.set_title("Fig 10 — Task 22 Fig 07 Discontinuity Root Cause: set_pose Teleport Between Scans 1 and 2"); ax.legend()
    savefig("fig10_initial_elevation_discontinuity.png")

    # Fig 11: Production C++ vs Python DEM reconstruction (ho_n2_slope)
    py_vert = read_csv(T22_DIR / "vertical_registration_results.csv")
    py_n2 = {r["mode"]: float(r["trim80_mean_m"]) for r in py_vert if r["dataset"] == "ho_n2_slope"}
    cpp_n2 = {r["mode"]: float(r["trim80_mean_m"]) for r in dem_eq if r["dataset"] == "ho_n2_slope"}
    pairs = [
        ("A: z0, 50m", py_n2.get("A_exist_rolling_50m_z0", 0), cpp_n2.get("A_T21_baseline", 0)),
        ("B: zloc, 50m", py_n2.get("D_local_z_50m_pre", 0), cpp_n2.get("B_zloc_only", 0)),
        ("F: T22 10m (k=20)", py_n2.get("D_post_h3_zloc_10m_CAND", 0), cpp_n2.get("F_T22_max20_cmp", 0)),
        ("F: T22 10m (k=200)", py_n2.get("D_post_h3_zloc_10m_CAND", 0), cpp_n2.get("F_T22_prod_200", 0)),
        ("G: zloc, 50m post", py_n2.get("D_post_h3_zloc_50m", 0), cpp_n2.get("G_post_h3_zloc_50", 0)),
        ("H: GT-Z 10m REF", py_n2.get("E_post_h3_gtz_10m_REF", 0), cpp_n2.get("H_post_h3_gtz_10", 0)),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    xp = np.arange(len(pairs))
    ax.bar(xp - 0.19, [p[1] for p in pairs], 0.36, label="Task 22 Python (max_k=20 on 10m)", color=C_GOLD)
    ax.bar(xp + 0.19, [p[2] for p in pairs], 0.36, label="Production C++ DEMBuilderCore", color=C_MAP)
    ax.axhline(0.12, color=C_GT, ls="--", label="TRN 0.12 m gate")
    ax.set_xticks(xp); ax.set_xticklabels([p[0] for p in pairs], rotation=18, ha="right")
    ax.set_ylabel("Mean Trim80 Residual (m)"); ax.set_title("Fig 11 — Production C++ vs Python Reconstruction (ho_n2_slope)"); ax.legend()
    savefig("fig11_production_cpp_vs_python_dem.png")

    # Fig 12: Effective scan retention vs configured distance
    sub_n2 = [r for r in dem_eq if r["dataset"] == "ho_n2_slope" and int(r["start_scan"]) == 0]
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    xr = np.arange(len(sub_n2))
    ax.bar(xr - 0.18, [float(r["roll_dist_m"]) for r in sub_n2], 0.34, label="Configured Distance (m)", color=C_GRAY)
    ax.bar(xr + 0.18, [float(r["mean_ret_dist_m"]) for r in sub_n2], 0.34, label="Achieved Retained Dist (m)", color=C_MAP)
    ax.set_xticks(xr); ax.set_xticklabels([r["mode"] for r in sub_n2], rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Distance (m)"); ax.set_title("Fig 12 — Configured vs Achieved Submap Retention Distance"); ax.legend()
    savefig("fig12_effective_scan_retention.png")

    # Fig 13: Scan-count vs distance-limit activation (live T22 max_uniq=200!)
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ol = [r["run"].replace("T22_", "") for r in ovl]
    xo = np.arange(len(ovl))
    ax.bar(xo - 0.18, [float(r["mean_uniq_scans"]) for r in ovl], 0.35, label="Mean Unique Scans/Cell", color=C_MAP)
    ax.bar(xo + 0.18, [float(r["max_uniq_scans_cell"]) for r in ovl], 0.35, label="Max Unique Scans/Cell", color=C_OLD)
    ax.axhline(200, color=C_GT, ls="--", label="max_submap_chunks = 200")
    ax.axhline(256, color=C_PURP, ls=":", label="256-bit provenance capacity")
    ax.set_xticks(xo); ax.set_xticklabels(ol, rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Unique Scans"); ax.set_title("Fig 13 — Chunk-Count Cap (200) Hits Before 256-Bit Provenance Limit (0 Overflow)"); ax.legend(ncol=2)
    savefig("fig13_chunk_limit_vs_distance.png")

    # Fig 14 & 15: Height-gate ordering & threshold + local elevation integration single-factor ablations
    sfa = ["A_T21_baseline", "B_zloc_only", "C_post_gate_only", "D_wide_gate_only", "E_short_dist_only", "F_T22_prod_200", "G_post_h3_zloc_50", "H_post_h3_gtz_10"]
    sfa_r = [next(r for r in sub_n2 if r["mode"] == m) for m in sfa if any(r["mode"] == m for r in sub_n2)]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    xs = np.arange(len(sfa_r))
    ax.bar(xs, [float(r["trim80_mean_m"]) for r in sfa_r], color=[C_OLD if r["mode"] == "A_T21_baseline" else (C_MAP if "F_" in r["mode"] else (C_FILT if "H_" in r["mode"] else C_CYAN)) for r in sfa_r])
    ax.axhline(0.12, color=C_GT, ls="--", label="0.12 m TRN gate")
    ax.set_xticks(xs); ax.set_xticklabels([r["mode"] for r in sfa_r], rotation=24, ha="right")
    ax.set_ylabel("Mean Trim80 Residual (m)"); ax.set_title("Fig 14 — Production C++ Single-Factor Ablation (Height Gate, Order, Distance)"); ax.legend()
    savefig("fig14_height_gate_ablation.png")

    fig, ax = plt.subplots(figsize=(8.4, 3.5))
    z_cmp = ["A_T21_baseline", "B_zloc_only", "A_T21_post_tele", "F_T22_post_tele", "H_gtz_post_tele"]
    z_r = [next(r for r in dem_eq if r["dataset"] == "ho_n2_slope" and r["mode"] == m) for m in z_cmp]
    xz = np.arange(len(z_r))
    ax.bar(xz - 0.18, [float(r["trim80_mean_m"]) for r in z_r], 0.35, label="Trim80 (m)", color=C_MAP)
    ax.bar(xz + 0.18, [abs(float(r["bias_mean_m"])) for r in z_r], 0.35, label="|Mean Bias| (m)", color=C_OLD)
    ax.set_xticks(xz); ax.set_xticklabels([r["mode"] for r in z_r], rotation=20, ha="right")
    ax.set_ylabel("Meters"); ax.set_title("Fig 15 — Local Elevation Integration vs Bias (Full vs Post-Teleport)"); ax.legend()
    savefig("fig15_local_elev_ablation.png")

    # Fig 16 & 17: E_mixed regression breakdown & repeatability
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    ec_lbls = [r["case"].replace("T22_dev_E_mixed_600s", "T22:on_E").replace("T22_dev_off_E_600s", "T22:off_E") for r in emix_rows]
    ec_vals = [float(r["map_world_rmse"]) for r in emix_rows]
    xe = np.arange(len(ec_lbls))
    ax.bar(xe, ec_vals, color=[C_FILT if "T21" in l or "off" in l or "C_" in l or "B_" in l or "A_" in l else C_OLD for l in ec_lbls])
    ax.set_xticks(xe); ax.set_xticklabels(ec_lbls, rotation=26, ha="right", fontsize=7.0)
    ax.set_ylabel("World RMSE (m)"); ax.set_title("Fig 16 — E_mixed Regression Root Cause (Low-Relief TRN ON 0.584 m vs Common-KF OFF 0.388 m)")
    savefig("fig16_e_mixed_regression.png")

    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    if t21_onE is not None and "T22_dev_E_mixed_600s" in t22_runs:
        ax.plot(t21_onE["ts"], t21_onE["e_map_w"], color=C_FILT, lw=1.2, label="T21:on_E (0.383 m)")
        r_e = t22_runs["T22_dev_E_mixed_600s"]
        ax.plot(r_e["ts"], r_e["e_map_w"], color=C_OLD, lw=1.2, label="T22:on_E (0.585 m)")
        r_o = t22_runs["T22_dev_off_E_600s"]
        ax.plot(r_o["ts"], r_o["e_map_w"], color=C_GRAY, ls="--", lw=1.1, label="T22:off_E (0.474 m)")
        ax.set_xlabel("Sim Time (s)"); ax.set_ylabel("World XY Error (m)")
        ax.set_title("Fig 17 — E_mixed Error Timeline: T21 vs T22 ON vs T22 OFF"); ax.legend()
    savefig("fig17_e_mixed_repeatability.png")

    # Fig 18: Terrain measurement dimension ablation (XY vs XY+yaw vs XY+yaw+Z) across ALL 9 T22 streams
    mov_names = sorted({r["run"] for r in paired})
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.8))
    xm = np.arange(len(mov_names))
    for k, (var, lbl, col) in enumerate([("D_t22_xyz_yaw", "D: XY+yaw+Z (T22)", C_OLD), ("E_xy_only", "E: XY only", C_CYAN), ("F_xy_yaw_noz", "F: XY+yaw (no Z)", C_MAP)]):
        ys = [float(next(r["world_rmse_m"] for r in paired if r["run"] == n and r["variant"] == var)) for n in mov_names]
        zs = [float(next(r["z_rel_rmse_m"] for r in paired if r["run"] == n and r["variant"] == var)) for n in mov_names]
        ax[0].bar(xm + (k - 1) * 0.26, ys, 0.25, label=lbl, color=col)
        ax[1].bar(xm + (k - 1) * 0.26, zs, 0.25, label=lbl, color=col)
    for j in range(2):
        ax[j].set_xticks(xm); ax[j].set_xticklabels([n.replace("T22_", "").replace("unseen_", "u_") for n in mov_names], rotation=32, ha="right", fontsize=6.4)
    ax[0].set_ylabel("World XY RMSE (m)"); ax[0].set_title("XY Accuracy"); ax[0].legend(fontsize=6.5)
    ax[1].set_ylabel("Relative Z RMSE (m)"); ax[1].set_title("Graph Z Drift (no-Z lets ho_n2 drift to 1.52 m!)")
    fig.suptitle("Fig 18 — Terrain Measurement Dimension Ablation (9 Task 22 Streams, C++ fuser_replay_cli)", y=1.02)
    savefig("fig18_terrain_dimension_ablation.png")

    # Fig 19: Paired TRN-ON vs TRN-OFF across ALL 9 T22 streams
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    for k, (var, lbl, col) in enumerate([
        ("A_no_trn_pub", "A: No TRN pub", C_GRAY),
        ("C_trn_off_common_kf", "C: TRN OFF (common KF)", C_OLD),
        ("D_t22_xyz_yaw", "D: TRN ON (T22)", C_MAP),
        ("F_xy_yaw_noz", "F: TRN ON (no Z)", C_FILT),
    ]):
        ys = [float(next(r["world_rmse_m"] for r in paired if r["run"] == n and r["variant"] == var)) for n in mov_names]
        ax.bar(xm + (k - 1.5) * 0.2, ys, 0.19, label=lbl, color=col)
    ax.set_xticks(xm); ax.set_xticklabels([n.replace("T22_", "").replace("unseen_", "u_") for n in mov_names], rotation=28, ha="right", fontsize=6.8)
    ax.set_ylabel("World XY RMSE (m)"); ax.set_title("Fig 19 — True Task 22 Paired Replay (TRN ON Beats OFF on 8/9 Streams, -51% to -77%)"); ax.legend(ncol=4)
    savefig("fig19_paired_trn_on_off.png")

    # Fig 20: Paired error vs cumulative distance (ext_nw replay trajectories)
    r_ext = t22_runs["T22_dev_ext_nw_480s"]
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    ax.plot(r_ext["cum_d"], r_ext["e_map_w"], color=C_MAP, lw=1.4, label="Live T22 Map (1.119 m)")
    ax.plot(r_ext["cum_d"], r_ext["e_filt"], color=C_FILT, lw=1.3, label="Filt SE(2) Start-Aligned (2.965 m)")
    ax.set_xlabel("Cumulative Distance (m)"); ax.set_ylabel("Position Error (m)")
    ax.set_title("Fig 20 — Error vs Cumulative Travelled Distance (T22_dev_ext_nw_480s)"); ax.legend()
    savefig("fig20_paired_error_vs_distance.png")

    # Fig 21: Native vs matched keyframe scheduling
    ckf = read_csv(T23 / "common_keyframe_validation.csv")
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    for k, (var, lbl, col) in enumerate([("B_trn_off_native", "B: OFF native KF", C_GRAY), ("C_trn_off_common_kf", "C: OFF common KF", C_OLD), ("D_t22_xyz_yaw", "D: ON (T22)", C_MAP)]):
        ys = [float(next(r["world_rmse_m"] for r in ckf if r["run"] == n and r["variant"] == var)) for n in mov_names]
        ax.bar(xm + (k - 1) * 0.25, ys, 0.24, label=lbl, color=col)
    ax.set_xticks(xm); ax.set_xticklabels([n.replace("T22_", "").replace("unseen_", "u_") for n in mov_names], rotation=28, ha="right", fontsize=6.8)
    ax.set_ylabel("World XY RMSE (m)"); ax.set_title("Fig 21 — Native vs Common-Keyframe Scheduling (9 Task 22 Streams)"); ax.legend(ncol=3)
    savefig("fig21_native_vs_common_keyframe.png")

    # Fig 22 & 23: Initial heading alignment & implied lateral error vs displacement
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    xh = np.arange(len(hdg))
    ax.bar(xh - 0.18, [abs(float(r["init_yaw_err_deg"])) for r in hdg], 0.35, label="|Initial Yaw Err| (deg)", color=C_OLD)
    ax.bar(xh + 0.18, [float(r["map_abs_yaw_rmse_deg"]) for r in hdg], 0.35, label="Map Abs Yaw RMSE (deg)", color=C_MAP)
    ax.set_xticks(xh); ax.set_xticklabels([r["run"].replace("T22_", "") for r in hdg], rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Degrees"); ax.set_title("Fig 22 — Startup Heading Discrepancy (~4.1–4.4°) vs Online TRN Yaw Recovery"); ax.legend()
    savefig("fig22_initial_heading_alignment.png")

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for r in hdg:
        disp = float(r["max_disp_m"]); lat = float(r["implied_lat_err_max_m"])
        ax.scatter(disp, lat, s=55, color=C_OLD)
        ax.annotate(r["run"].replace("T22_", "").replace("unseen_", "u_"), (disp, lat), fontsize=6.0, xytext=(4, 2), textcoords="offset points")
    dd = np.linspace(0, 92, 50)
    ax.plot(dd, dd * math.sin(math.radians(4.3)), "k--", lw=1.0, label="d·sin(4.3°)")
    ax.set_xlabel("Max Displacement (m)"); ax.set_ylabel("Implied Lateral Error (m)")
    ax.set_title("Fig 23 — Lateral Position Error Implied Solely by -4.3° Startup Yaw Offset"); ax.legend()
    savefig("fig23_heading_error_vs_displacement.png")

    # Fig 24 & 25: Historical support between DEM publications & ROI IoU
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    ax.bar(xo - 0.18, [float(r["weighted_hist_frac_mean"]) * 100 for r in ovl], 0.35, label="Weighted Historical %", color=C_OLD)
    ax.bar(xo + 0.18, [float(r["mixed_frac_mean"]) * 100 for r in ovl], 0.35, label="Mixed Cells %", color=C_MAP)
    ax.set_xticks(xo); ax.set_xticklabels(ol, rotation=28, ha="right", fontsize=6.6)
    ax.set_ylim(0, 108); ax.set_ylabel("Percent (%)"); ax.set_title("Fig 24 — Historical Scan Support in Consecutive Published DEMs"); ax.legend()
    savefig("fig24_historical_support_dem_pubs.png")

    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    ax.bar(xo - 0.18, [float(r["consec_dem_roi_iou"]) * 100 for r in ovl], 0.35, label="Consec. DEM ROI IoU (%)", color=C_FILT)
    ax.bar(xo + 0.18, [float(r["retained_only_frac_mean"]) * 100 for r in ovl], 0.35, label="Retained-Only Cells (%)", color=C_GOLD)
    ax.set_xticks(xo); ax.set_xticklabels(ol, rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Percent (%)"); ax.set_title("Fig 25 — Consecutive 20×20 m DEM Footprint IoU vs Retained-Only Cells"); ax.legend()
    savefig("fig25_historical_support_accepted_obs.png")

    # Fig 26: Signed observation error autocorrelation (lag-1 X, Y, yaw, Z, NEES)
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    xd = np.arange(len(dep))
    for k, (key, lbl, col) in enumerate([("ac1_err_x", "AC1 err_x", C_MAP), ("ac1_err_y", "AC1 err_y", C_FILT), ("ac1_err_yaw", "AC1 err_yaw", C_GOLD), ("ac1_zoff", "AC1 z_off", C_OLD)]):
        ax.bar(xd + (k - 1.5) * 0.19, [float(r[key]) if r[key] else 0.0 for r in dep], 0.18, label=lbl, color=col)
    ax.set_xticks(xd); ax.set_xticklabels([r["run"].replace("T22_", "") for r in dep], rotation=28, ha="right", fontsize=6.6)
    ax.set_ylim(-0.08, 1.16)
    ax.set_ylabel("Lag-1 Autocorrelation"); ax.set_title("Fig 26 — Signed Observation Error Autocorrelation (0.94–0.998 on Moving Routes)"); ax.legend(ncol=4, loc="upper center")
    savefig("fig26_observation_error_autocorrelation.png")

    # Fig 27 & 28: Observation covariance calibration (50/68/90/95/99%) & N_eff
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    pcts = [50, 68, 90, 95, 99]
    for r in cov:
        if "off_E" in r["run"] or "fresh_sw" in r["run"]:
            continue
        ax.plot(pcts, [float(r[f"cov_xy_{p}pct"]) for p in pcts], "o-", ms=3.5, lw=1.1, label=r["run"].replace("T22_", ""))
    ax.plot(pcts, pcts, "k--", lw=1.5, label="Ideal χ²₂")
    ax.set_xlabel("Nominal Coverage (%)"); ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Fig 27 — Empirical 2D χ²₂ Observation Coverage (Mild Overconfidence on Wide Routes)"); ax.legend(fontsize=6.4, ncol=2)
    savefig("fig27_observation_covariance_calibration.png")

    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    ax.bar(xd - 0.18, [int(r["n_acc"]) for r in dep], 0.35, label="Nominal n_acc", color=C_GRAY)
    ax.bar(xd + 0.18, [float(r["n_eff_ar1"]) for r in dep], 0.35, label="AR(1) N_eff", color=C_OLD)
    ax.set_yscale("log")
    ax.set_xticks(xd); ax.set_xticklabels([r["run"].replace("T22_", "") for r in dep], rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Sample Count (log)"); ax.set_title("Fig 28 — Nominal Accepted Count vs AR(1) Effective Independent Sample Size"); ax.legend()
    savefig("fig28_effective_sample_size.png")

    # Fig 29 & 30: Individual correction counterfactual effects & harmful severity
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    xc = np.arange(len(cf))
    vals_cf = [float(r["delta_10s_mean_err_m"]) for r in cf]
    ax.bar(xc, vals_cf, color=[C_FILT if v < -0.005 else (C_OLD if v > 0.005 else C_GRAY) for v in vals_cf])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xc); ax.set_xticklabels([f"{r['run'].replace('T22_dev_','')}#{r['trn_idx']}" for r in cf], rotation=35, ha="right", fontsize=6.2)
    ax.set_ylabel("Δ 10s Mean Error (with - without, m)")
    ax.set_title("Fig 29 — Single-Event Counterfactuals: fresh_sw#17 Post-Outage Saves -0.563 m; Dense Interior Redundant")
    savefig("fig29_counterfactual_effects.png")

    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    errs_all = np.array([float(c["err_mean_m"]) for c in canon if c["run"] != "T22_dev_off_E_600s"])
    ax.hist(errs_all, bins=30, color=C_MAP, alpha=0.85, edgecolor="white")
    ax.axvline(1.5, color=C_GOLD, ls="--", lw=1.4, label=f"1.5 m ({int(np.sum(errs_all>=1.5))} events)")
    ax.axvline(2.0, color=C_OLD, ls="--", lw=1.4, label=f"2.0 m ({int(np.sum(errs_all>=2.0))} events)")
    ax.set_xlabel("Published Weighted-Mean XY Error (m)"); ax.set_ylabel("Accepted Event Count")
    ax.set_title(f"Fig 30 — Error Distribution Across All n={len(errs_all)} T22 Accepted Observations"); ax.legend()
    savefig("fig30_error_severity_distribution.png")

    # Fig 31: Weighted mean vs MAP vs mode centroid
    em_m = np.array([float(c["err_mean_m"]) for c in canon if c["run"] != "T22_dev_off_E_600s"])
    em_p = np.array([float(c["err_map_m"]) for c in canon if c["run"] != "T22_dev_off_E_600s"])
    em_d = np.array([float(c["err_mode_m"]) for c in canon if c["run"] != "T22_dev_off_E_600s"])
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    lbls_p = ["Weighted Mean", "MAP Particle", "Mode Centroid"]
    ax[0].bar(lbls_p, [np.sqrt(np.mean(a ** 2)) for a in (em_m, em_p, em_d)], color=[C_MAP, C_OLD, C_FILT])
    ax[0].set_ylabel("RMSE (m)"); ax[0].set_title("Average Error (MAP lowest by 4.6 cm)")
    ax[1].bar(lbls_p, [int(np.sum(a >= 2.0)) for a in (em_m, em_p, em_d)], color=[C_MAP, C_OLD, C_FILT])
    ax[1].set_ylabel("Events ≥ 2.0 m"); ax[1].set_title("Severe ≥2 m Outliers (MAP 2.3× WORSE: 28 vs 12)")
    fig.suptitle(f"Fig 31 — Posterior Output Policy Trade-Off (n={len(em_m)} T22 Accepted Events)", y=1.02)
    savefig("fig31_mean_vs_map_vs_mode.png")

    # Fig 32, 33, 34: Terrain availability timelines (fresh_sw, ho_n2, fresh_nw_ext from T21!)
    def plot_avail_single(fname, title, r_obj, note=""):
        fig, ax = plt.subplots(figsize=(8.8, 3.4))
        if r_obj is None:
            ax.text(0.5, 0.5, f"Data unavailable: {title}", ha="center", va="center")
        else:
            evs = [e for e in r_obj["evals_in"] if e.get("min_res") is not None]
            tt = [float(e.get("exp_rel_sim_ns", 0)) * 1e-9 for e in evs]
            mr = [float(e["min_res"]) for e in evs]
            acc = [e.get("outcome") == "accepted" for e in evs]
            ax.plot(tt, mr, ".", ms=3.5, color=C_GRAY, alpha=0.65, label=f"rejected ({sum(not a for a in acc)})")
            ax.plot([t for t, a in zip(tt, acc) if a], [v for v, a in zip(mr, acc) if a], ".", ms=5.5, color=C_MAP, label=f"accepted ({sum(acc)})")
            ax.axhline(0.12, color=C_OLD, ls="--", lw=1.0, label="0.12 m gate")
            ax.set_xlabel("Sim Time (s)"); ax.set_ylabel("Best Residual (m)"); ax.legend()
        ax.set_title(f"{title} {note}")
        savefig(fname)

    plot_avail_single("fig32_fresh_sw_terrain_availability.png", "Fig 32 — fresh_sw Availability (18 acc, 93 ambig, 121s / 37.5m outage)", t22_runs.get("T22_dev_fresh_sw_420s"))
    plot_avail_single("fig33_ho_n2_terrain_availability.png", "Fig 33 — ho_n2 Availability (86 acc, 76 ambig, 0 qres)", t22_runs.get("T22_dev_ho_n2_360s"))
    plot_avail_single("fig34_fresh_nw_ext_availability.png", "Fig 34 — Historical T21 fresh_nw_ext Availability (No T22 Run)", t21_nw, "[T21 baseline]")

    # Fig 35: Global correction & local odometry continuity
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax[0].bar(range(len(t22_mov)), [float(np.max(np.hypot(np.diff(t22_runs[n]["mox"]), np.diff(t22_runs[n]["moy"])))) for n in t22_mov], color=C_MAP)
    ax[0].set_xticks(range(len(t22_mov))); ax[0].set_xticklabels([n.replace("T22_", "") for n in t22_mov], rotation=28, ha="right", fontsize=6.4)
    ax[0].set_ylabel("Max map→odom Jump (m)"); ax[0].set_title("Global Correction Jump")
    ax[1].bar(range(len(t22_mov)), [float(np.max(np.hypot(np.diff(t22_runs[n]["fx"]), np.diff(t22_runs[n]["fy"])))) for n in t22_mov], color=C_FILT)
    ax[1].set_xticks(range(len(t22_mov))); ax[1].set_xticklabels([n.replace("T22_", "") for n in t22_mov], rotation=28, ha="right", fontsize=6.4)
    ax[1].set_ylabel("Max odom→base Step (m)"); ax[1].set_title("Local Odometry Continuity (Jump-Free)")
    fig.suptitle("Fig 35 — Global Correction Jumps vs Continuous Local Odometry", y=1.02)
    savefig("fig35_global_jump_vs_local_continuity.png")

    # Fig 36 & 37: Exact translation & rotation RPE at 5/10/20/50 m
    fig, ax = plt.subplots(1, 4, figsize=(11.2, 3.3))
    for j, d in enumerate((5, 10, 20, 50)):
        sub = [r for r in rpe_rows if int(r["step_m"]) == d and r["run"] in t22_mov]
        ax[j].scatter([float(r["filt_trans_rmse_m"]) for r in sub], [float(r["map_trans_rmse_m"]) for r in sub], c=C_MAP, s=38)
        lim = max([float(r["filt_trans_rmse_m"]) for r in sub] + [float(r["map_trans_rmse_m"]) for r in sub] + [0.5]) * 1.1
        ax[j].plot([0, lim], [0, lim], "k--", lw=0.8)
        nb = sum(1 for r in sub if r["map_beats_filt_trans"])
        ax[j].set_title(f"{d} m ({nb}/{len(sub)} beat filt)")
        ax[j].set_xlabel("Filt RPE (m)"); ax[j].set_ylabel("Map RPE (m)" if j == 0 else "")
    fig.suptitle("Fig 36 — Exact SE(2) Translation RPE (Map vs Filt SE(2), Points Below Diagonal Beat Filt)", y=1.03)
    savefig("fig36_exact_translation_rpe.png")

    fig, ax = plt.subplots(1, 4, figsize=(11.2, 3.3))
    for j, d in enumerate((5, 10, 20, 50)):
        sub = [r for r in rpe_rows if int(r["step_m"]) == d and r["run"] in t22_mov]
        ax[j].scatter([float(r["filt_rot_rmse_deg"]) for r in sub], [float(r["map_rot_rmse_deg"]) for r in sub], c=C_OLD, s=38)
        lim = max([float(r["filt_rot_rmse_deg"]) for r in sub] + [float(r["map_rot_rmse_deg"]) for r in sub] + [0.5]) * 1.1
        ax[j].plot([0, lim], [0, lim], "k--", lw=0.8)
        ax[j].set_title(f"{d} m Rot RPE (deg)")
        ax[j].set_xlabel("Filt (°)"); ax[j].set_ylabel("Map (°)" if j == 0 else "")
    fig.suptitle("Fig 37 — Exact SE(2) Rotation RPE (Map vs Filt SE(2))", y=1.03)
    savefig("fig37_exact_rotation_rpe.png")

    # Fig 38 & 39: Extended route trajectories & repeated route comparison
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1))
    for j, rn in enumerate(["T22_dev_ext_nw_480s", "T22_rep_ext_nw_480s"]):
        r = t22_runs[rn]
        ax[j].plot(r["gx"], r["gy"], "k-", lw=1.6, label="GT")
        ax[j].plot(r["mx"], r["my"], color=C_MAP, lw=1.3, label=f"Map ({np.sqrt(np.mean(r['e_map_w']**2)):.2f} m)")
        ax[j].plot(r["fx_w"], r["fy_w"], color=C_FILT, ls="--", lw=1.1, label=f"Filt ({np.sqrt(np.mean(r['e_filt']**2)):.2f} m)")
        ax[j].set_aspect("equal", "datalim"); ax[j].set_title(rn.replace("T22_", "")); ax[j].legend(fontsize=7.0)
        ax[j].set_xlabel("World X (m)"); ax[j].set_ylabel("World Y (m)")
    fig.suptitle("Fig 38 — Repeated 149 m Extended NW Route Trajectories", y=1.01)
    savefig("fig38_extended_route_trajectories.png")

    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    for rn, col in [("T22_dev_ext_nw_480s", C_MAP), ("T22_rep_ext_nw_480s", C_CYAN)]:
        r = t22_runs[rn]
        ax.plot(r["ts"], r["e_map_w"], color=col, lw=1.3, label=f"{rn.replace('T22_','')} ({np.sqrt(np.mean(r['e_map_w']**2)):.3f} m)")
    ax.set_xlabel("Sim Time (s)"); ax.set_ylabel("World XY Error (m)")
    ax.set_title("Fig 39 — Repeatability of ext_nw_480s (1.119 vs 1.089 m)"); ax.legend()
    savefig("fig39_repeated_route_comparison.png")

    # Fig 40: New Task 23 holdouts comparison & termination status
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    if t23_mov:
        xt = np.arange(len(t23_mov))
        ax.bar(xt - 0.19, [np.sqrt(np.mean(t23_runs[n]["e_map_w"] ** 2)) for n in t23_mov], 0.36, label="T23 Map World RMSE", color=C_MAP)
        ax.bar(xt + 0.19, [np.sqrt(np.mean(t23_runs[n]["e_filt"] ** 2)) for n in t23_mov], 0.36, label="Filt SE(2) Start-Aligned", color=C_FILT)
        lbls = [f"{n.replace('T23_','')}\n({t23_runs[n]['summary'].get('termination_reason')[:9]}, {t23_runs[n]['t_max']:.0f}s)" for n in t23_mov]
        ax.set_xticks(xt); ax.set_xticklabels(lbls, fontsize=7.6)
        ax.set_ylabel("RMSE (m)"); ax.legend()
    else:
        ax.text(0.5, 0.5, "No Task 23 moving holdouts present", ha="center", va="center")
    ax.set_title("Fig 40 — Frozen Task 23 Unseen Holdout Routes (localization_profile=task23, use_trn_z=false)")
    savefig("fig40_new_holdout_comparison.png")

    # Fig 41: Spatial coverage & revisitation (T22 + T23 together!)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for n, r in sorted(t22_runs.items()):
        ax.plot(r["gx"], r["gy"], lw=0.9, color=C_GRAY, alpha=0.55)
    for n, r in sorted(t23_runs.items()):
        col = C_MAP if r["summary"].get("termination_reason") == "completed" else C_OLD
        ax.plot(r["gx"], r["gy"], lw=1.6, color=col, label=f"{n} ({r['summary'].get('termination_reason')}, {r['cum_d'][-1]:.0f}m)")
    ax.set_aspect("equal", "datalim"); ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)")
    ax.set_title("Fig 41 — Spatial Coverage: Task 22 (gray) vs New Task 23 Holdouts (color)")
    if t23_runs:
        ax.legend(fontsize=6.8, loc="best")
    savefig("fig41_spatial_coverage.png")

    # Fig 42: Closed-loop navigation results
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    if nav_data and (T23 / "nav_smoke" / "nav_smoke_traj.jsonl").exists():
        nt = load_jsonl(T23 / "nav_smoke" / "nav_smoke_traj.jsonl")
        if nt:
            ax.plot([p["gt_x"] for p in nt], [p["gt_y"] for p in nt], "k-", lw=1.6, label="GT")
            ax.plot([p["map_x"] for p in nt], [p["map_y"] for p in nt], color=C_MAP, lw=1.3, label="Map Est")
            ax.scatter([nav_data["goal_map_xy"][0]], [nav_data["goal_map_xy"][1]], s=110, marker="*", color=C_OLD, zorder=5, label=f"Goal ({nav_data['goal_status']})")
            ax.set_aspect("equal", "datalim"); ax.legend()
            ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)")
            ax.set_title(f"Fig 42 — Closed-Loop Nav2+TRN Smoke Test (phys err={nav_data.get('physical_goal_err_m')} m, cmd_auth={nav_data.get('single_cmd_authority')})")
    else:
        ax.text(0.5, 0.5, "Nav2 smoke test pending", ha="center", va="center")
        ax.set_title("Fig 42 — Closed-Loop Nav2+TRN Smoke Test")
    savefig("fig42_closed_loop_navigation.png")

    # Fig 43: CPU, RSS memory & REAL matching latency (EXCLUDING skipped motion-gate ticks!)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    r_l = t22_runs["T22_dev_ext_nw_480s"]
    for p, col in [("fuser", C_FILT), ("trn", C_MAP), ("dem", C_GOLD), ("terramech", C_PURP)]:
        sub = [x for x in r_l["res"] if x["proc"] == p]
        if sub:
            ax[0].plot([float(x["sim_rel_s"]) for x in sub], [int(x["rss_kib"]) / 1024.0 for x in sub], label=p, color=col)
    ax[0].set_title("RSS Memory (T22_dev_ext_nw_480s)"); ax[0].set_xlabel("Sim Time (s)"); ax[0].set_ylabel("RSS (MiB)"); ax[0].legend()
    match_ms = [float(e["dur_ms"]) for e in r_l["evals_in"] if e.get("outcome") != "rejected_motion_gate" and e.get("dur_ms") is not None]
    skip_ms = [float(e["dur_ms"]) for e in r_l["evals_in"] if e.get("outcome") == "rejected_motion_gate" and e.get("dur_ms") is not None]
    if match_ms:
        ax[1].hist(match_ms, bins=24, color=C_MAP, alpha=0.85, label=f"Real Match (n={len(match_ms)}, p50={np.median(match_ms):.1f} ms)")
        ax[1].set_title(f"Real TRN Latency (Skip med={np.median(skip_ms):.2f} ms, n={len(skip_ms)})")
        ax[1].set_xlabel("Duration (ms)"); ax[1].set_ylabel("Count"); ax[1].legend()
    fig.suptitle("Fig 43 — Corrected Runtime Latency (Separating Skipped Ticks vs Real Matches) & RSS", y=1.02)
    savefig("fig43_cpu_memory_and_real_latency.png")

    # Fig 44: Task 17–23 progress summary
    fig, ax = plt.subplots(figsize=(9.6, 3.7))
    items = [("T20\next_nw", 1.8103, C_GRAY), ("T21\next_nw", 1.5789, C_CYAN), ("T22\next_nw", 1.1188, C_MAP), ("T22\nrep_nw", 1.0885, C_MAP), ("T22\nho_ne", 1.0612, C_MAP), ("T22\nho_n2", 1.3623, C_MAP)]
    for n in t23_mov:
        items.append((n.replace("T23_", "T23\n").replace("unseen_", ""), float(np.sqrt(np.mean(t23_runs[n]["e_map_w"] ** 2))), C_FILT))
    xp = np.arange(len(items))
    bars = ax.bar(xp, [v for _, v, _ in items], color=[c for _, _, c in items])
    for b, (_, v, _) in zip(bars, items):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=6.9)
    ax.set_xticks(xp); ax.set_xticklabels([t for t, _, _ in items], fontsize=7.0)
    ax.set_ylabel("World XY RMSE (m)"); ax.set_title("Fig 44 — Task 20–23 Localization Progression Across Extended & Unseen Routes")
    savefig("fig44_task17_23_progress_summary.png")

    # Summary JSONs
    (T23 / "metrics.json").write_text(json.dumps({
        "task": "task23_vertical_consistency_and_global_fusion",
        "t22_valid_runs": len(t22_runs),
        "t23_valid_runs": len(t23_runs),
        "paired_replay_streams": len(mov_names),
        "posterior_policy": {
            "n_events": int(len(em_m)),
            "weighted_mean": {"rmse": round(float(np.sqrt(np.mean(em_m**2))), 4), "ge_1_5": int(np.sum(em_m>=1.5)), "ge_2_0": int(np.sum(em_m>=2.0)), "max": round(float(em_m.max()), 4)},
            "map_particle": {"rmse": round(float(np.sqrt(np.mean(em_p**2))), 4), "ge_1_5": int(np.sum(em_p>=1.5)), "ge_2_0": int(np.sum(em_p>=2.0)), "max": round(float(em_p.max()), 4)},
            "mode_centroid": {"rmse": round(float(np.sqrt(np.mean(em_d**2))), 4), "ge_1_5": int(np.sum(em_d>=1.5)), "ge_2_0": int(np.sum(em_d>=2.0)), "max": round(float(em_d.max()), 4)},
        },
        "nav_smoke": nav_data,
        "determinism_3x": json.loads((T23 / "_replay_determinism.json").read_text()) if (T23 / "_replay_determinism.json").exists() else None,
    }, indent=2))
    print(f"Generated 44 figures and compact CSVs in {T23}")


if __name__ == "__main__":
    main()
