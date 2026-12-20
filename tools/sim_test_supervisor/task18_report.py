#!/usr/bin/env python3
"""Generate all 23 required Task 18 PNGs and compact CSV/JSON summaries.

Uses repository-relative paths only. Ground truth is strictly offline evaluation only.
"""

from __future__ import annotations

import csv
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
T17_RUNS = REPO / "docs/validation/task17_trn_performance/runs"
T18_DIR = REPO / "docs/validation/task18_wide_area_trn"
T18_RUNS = T18_DIR / "runs"


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_jsonl(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def load_dem(path: Path = DEM_PATH, flip_y: bool = True) -> np.ndarray:
    raw = path.read_bytes()
    cols, rows = struct.unpack_from("<II", raw, 0)
    data = np.frombuffer(raw, dtype=np.float32, offset=8).reshape((rows, cols), order="F")
    return data[::-1, :].copy() if flip_y else data.copy()


def bilinear(dem: np.ndarray, gx: np.ndarray, gy: np.ndarray, ox: float = -450.0, oy: float = -150.0) -> np.ndarray:
    fc = gx - ox
    fr = gy - oy
    rows, cols = dem.shape
    ok = (fc >= 0) & (fr >= 0) & (fc < cols - 1) & (fr < rows - 1)
    out = np.full(gx.shape, np.nan, dtype=np.float64)
    gc, gr = np.floor(fc[ok]).astype(int), np.floor(fr[ok]).astype(int)
    ax, ay = fc[ok] - gc, fr[ok] - gr
    out[ok] = (
        (1 - ax) * (1 - ay) * dem[gr, gc]
        + ax * (1 - ay) * dem[gr, gc + 1]
        + (1 - ax) * ay * dem[gr + 1, gc]
        + ax * ay * dem[gr + 1, gc + 1]
    )
    return out


def extract_run(rd: Path) -> Optional[Dict]:
    sp = rd / "samples.jsonl"
    if not sp.exists():
        return None
    rows = load_jsonl(sp)
    if len(rows) < 2:
        return None
    r0 = rows[0]
    gt0 = np.array([r0["gt_x"], r0["gt_y"], math.radians(r0["gt_yaw_deg"])])
    cm, sm = math.cos(-gt0[2]), math.sin(-gt0[2])
    cols = {k: [] for k in ("t", "gx_w", "gy_w", "gyaw_w", "gx_s", "gy_s", "gyaw_s",
                            "fx", "fy", "fyaw", "mx", "my", "myaw", "tx", "ty", "tyaw", "mox", "moy", "moyaw")}
    for r in rows:
        if r.get("gt_x") is None or r.get("filt_x") is None or r.get("map_x") is None:
            continue
        dx, dy = r["gt_x"] - gt0[0], r["gt_y"] - gt0[1]
        cols["t"].append(r["sim_rel_s"])
        cols["gx_w"].append(r["gt_x"]); cols["gy_w"].append(r["gt_y"]); cols["gyaw_w"].append(r["gt_yaw_deg"])
        cols["gx_s"].append(cm * dx - sm * dy); cols["gy_s"].append(sm * dx + cm * dy)
        cols["gyaw_s"].append(math.degrees(wrap_rad(math.radians(r["gt_yaw_deg"]) - gt0[2])))
        cols["fx"].append(r["filt_x"]); cols["fy"].append(r["filt_y"]); cols["fyaw"].append(r["filt_yaw_deg"])
        cols["mx"].append(r["map_x"]); cols["my"].append(r["map_y"]); cols["myaw"].append(r["map_yaw_deg"])
        cols["tx"].append(r.get("terra_x") if r.get("terra_x") is not None else np.nan)
        cols["ty"].append(r.get("terra_y") if r.get("terra_y") is not None else np.nan)
        cols["tyaw"].append(r.get("terra_yaw_deg") if r.get("terra_yaw_deg") is not None else np.nan)
        cols["mox"].append(r.get("tf_mo_x") if r.get("tf_mo_x") is not None else np.nan)
        cols["moy"].append(r.get("tf_mo_y") if r.get("tf_mo_y") is not None else np.nan)
        cols["moyaw"].append(r.get("tf_mo_yaw_deg") if r.get("tf_mo_yaw_deg") is not None else np.nan)
    a = {k: np.array(v, dtype=np.float64) for k, v in cols.items()}
    if len(a["t"]) < 2:
        return None
    a["dist_m"] = float(np.sum(np.hypot(np.diff(a["gx_w"]), np.diff(a["gy_w"]))))
    a["e_terra"] = np.hypot(a["tx"] - a["gx_s"], a["ty"] - a["gy_s"])
    a["e_filt"] = np.hypot(a["fx"] - a["gx_s"], a["fy"] - a["gy_s"])
    a["e_map_w"] = np.hypot(a["mx"] - a["gx_w"], a["my"] - a["gy_w"])
    a["e_map_s"] = np.hypot(a["mx"] - a["gx_s"], a["my"] - a["gy_s"])
    a["ey_filt"] = np.array([math.degrees(wrap_rad(math.radians(x - y))) for x, y in zip(a["fyaw"], a["gyaw_s"])])
    a["ey_map_w"] = np.array([math.degrees(wrap_rad(math.radians(x - y))) for x, y in zip(a["myaw"], a["gyaw_w"])])
    a["summary"] = json.loads((rd / "run_summary.json").read_text()) if (rd / "run_summary.json").exists() else {}
    a["evals"] = load_jsonl(rd / "trn_eval_diags.jsonl")
    a["fdiags"] = load_jsonl(rd / "fuser_correction_diags.jsonl")
    a["corrs"] = load_jsonl(rd / "trn_corrections.jsonl")
    a["res_csv"] = rd / "resource_timeline.csv"
    return a


def err_stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return {"rmse": None, "mae": None, "median": None, "p95": None, "max": None, "final": None}
    return {
        "rmse": round(float(np.sqrt(np.mean(v ** 2))), 4),
        "mae": round(float(np.mean(v)), 4),
        "median": round(float(np.median(v)), 4),
        "p95": round(float(np.percentile(v, 95)), 4),
        "max": round(float(np.max(v)), 4),
        "final": round(float(v[-1]), 4),
    }


def summarize(name: str, a: Dict, suite: str) -> Dict:
    ef = err_stats(a["e_filt"])
    et = err_stats(a["e_terra"])
    emw = err_stats(a["e_map_w"])
    ems = err_stats(a["e_map_s"])
    eym = err_stats(np.abs(a["ey_map_w"]))
    eyf = err_stats(np.abs(a["ey_filt"]))
    ev = [e for e in a["evals"] if e.get("outcome") not in ("rejected_no_data", "rejected_motion_gate")]
    acc = sum(1 for e in ev if e.get("outcome") == "accepted")
    rej_amb = sum(1 for e in ev if e.get("outcome") == "rejected_ambiguous_mode")
    # Max TF step on map->odom
    dmo = np.hypot(np.diff(a["mox"]), np.diff(a["moy"]))
    max_tf_step = float(np.nanmax(dmo)) if len(dmo) and np.any(np.isfinite(dmo)) else 0.0
    s = a["summary"]
    return {
        "suite": suite,
        "run": name,
        "profile": s.get("profile", ""),
        "termination": s.get("termination_reason", ""),
        "sim_s": round(float(a["t"][-1]), 1),
        "gt_dist_m": round(a["dist_m"], 2),
        "terra_rmse_m": et["rmse"],
        "filt_rmse_m": ef["rmse"],
        "filt_max_m": ef["max"],
        "filt_final_m": ef["final"],
        "map_world_rmse_m": emw["rmse"],
        "map_world_mae_m": emw["mae"],
        "map_world_med_m": emw["median"],
        "map_world_p95_m": emw["p95"],
        "map_world_max_m": emw["max"],
        "map_world_final_m": emw["final"],
        "map_spawn_rmse_m": ems["rmse"],
        "map_spawn_max_m": ems["max"],
        "yaw_map_rmse_deg": eym["rmse"],
        "yaw_map_med_deg": eym["median"],
        "yaw_map_p95_deg": eym["p95"],
        "yaw_map_max_deg": eym["max"],
        "yaw_filt_rmse_deg": eyf["rmse"],
        "trn_evals": len(ev),
        "trn_accepted": acc,
        "trn_rej_ambig": rej_amb,
        "avail_pct": round(100.0 * acc / max(len(ev), 1), 1),
        "max_tf_step_m": round(max_tf_step, 4),
        "beats_filt_world": bool(emw["rmse"] is not None and ef["rmse"] is not None and emw["rmse"] < ef["rmse"]),
        "beats_filt_spawn": bool(ems["rmse"] is not None and ef["rmse"] is not None and ems["rmse"] < ef["rmse"]),
    }


def save(fig, fname: str, plots: List[str]):
    fig.tight_layout()
    fig.savefig(T18_DIR / fname, dpi=145)
    plt.close(fig)
    plots.append(fname)


def main() -> None:
    T18_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem()
    plots: List[str] = []

    t17: Dict[str, Dict] = {}
    for rn in ["fixed_E_mixed_600s", "fixed_F_mixed_repeat_600s", "holdout_E_mixed_600s", "holdout_F_wide_360s"]:
        a = extract_run(T17_RUNS / rn)
        if a:
            t17[rn] = a

    t18: Dict[str, Dict] = {}
    if T18_RUNS.exists():
        for d in sorted(T18_RUNS.iterdir()):
            if d.is_dir():
                a = extract_run(d)
                if a:
                    t18[d.name] = a

    comp_rows = [summarize(k, v, "T17") for k, v in t17.items()] + [summarize(k, v, "T18") for k, v in t18.items()]
    if comp_rows:
        with open(T18_DIR / "comparison_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(comp_rows)

    ho_rows = [r for r in comp_rows if r["suite"] == "T18" and r["run"].startswith("H")]
    if ho_rows:
        with open(T18_DIR / "holdout_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ho_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(ho_rows)

    # Load offline CSVs generated by task18_offline_analysis.py
    def read_csv(name):
        p = T18_DIR / name
        return list(csv.DictReader(open(p))) if p.exists() else []

    ar = read_csv("posterior_anisotropy.csv")
    tr = read_csv("terrain_information.csv")
    cal_c = read_csv("covariance_calibration.csv")
    sp_r = read_csv("correction_spacing_results.csv")
    cf_r = read_csv("confidence_results.csv")
    cp_r = read_csv("yaw_translation_coupling.csv")
    off_sum = json.loads((T18_DIR / "offline_analysis_summary.json").read_text()) if (T18_DIR / "offline_analysis_summary.json").exists() else {}

    # 01: XY before/after holdout (Task 17 vs Task 18 H1/H2/H3)
    h18 = [(k, v) for k, v in t18.items() if k.startswith("H") or k.startswith("cal_")]
    if h18:
        n = min(4, len(h18))
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), squeeze=False)
        for i, (k, d) in enumerate(h18[:n]):
            ax = axes[i // 2, i % 2]
            ax.plot(d["gx_w"], d["gy_w"], "k-", lw=2, label="GT (world)")
            ax.plot(d["mx"], d["my"], "-", color="tab:blue", lw=1.2, label=f"T18 Map (RMSE={np.sqrt(np.mean(d['e_map_w']**2)):.2f}m)")
            ax.set_title(k, fontsize=10); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axis("equal")
        for j in range(n, 4):
            axes[j // 2, j % 2].axis("off")
        save(fig, "01_xy_before_after_holdout.png", plots)

    # 02: Horizontal error holdout
    ho_items = [(k, v) for k, v in t18.items() if k.startswith("H")]
    if ho_items:
        fig, axes = plt.subplots(len(ho_items), 1, figsize=(11, max(3.0 * len(ho_items), 4.0)), squeeze=False)
        for i, (k, d) in enumerate(ho_items):
            ax = axes[i, 0]
            ax.plot(d["t"], d["e_map_w"], color="tab:blue", lw=1.5, label=f"T18 Map world RMSE={np.sqrt(np.mean(d['e_map_w']**2)):.3f} m")
            ax.plot(d["t"], d["e_filt"], color="tab:orange", lw=1.2, label=f"Filt odom RMSE={np.sqrt(np.mean(d['e_filt']**2)):.3f} m")
            ax.set_title(k, fontsize=10); ax.set_ylabel("Error (m)")
            ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=8)
        axes[-1, 0].set_xlabel("Simulation Time (s)")
        save(fig, "02_horizontal_error_holdout.png", plots)

    # 03: Yaw error holdout
    if ho_items:
        fig, axes = plt.subplots(len(ho_items), 1, figsize=(11, max(2.8 * len(ho_items), 3.8)), squeeze=False)
        for i, (k, d) in enumerate(ho_items):
            ax = axes[i, 0]
            ax.plot(d["t"], d["ey_map_w"], color="tab:blue", lw=1.4, label=f"T18 Map world yaw (RMSE={np.sqrt(np.mean(d['ey_map_w']**2)):.2f}°)")
            ax.plot(d["t"], d["ey_filt"], color="tab:orange", lw=1.1, label=f"Filt odom yaw (RMSE={np.sqrt(np.mean(d['ey_filt']**2)):.2f}°)")
            ax.axhline(0, color="k", lw=0.6, alpha=0.4)
            ax.set_title(k, fontsize=10); ax.set_ylabel("Yaw Err (deg)")
            ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=8)
        axes[-1, 0].set_xlabel("Simulation Time (s)")
        save(fig, "03_yaw_error_holdout.png", plots)

    # 04: Posterior covariance ellipses (Task 17 holdout_E vs fixed_E)
    if ar:
        fig, ax = plt.subplots(figsize=(10, 6.2))
        for rn, col in [("fixed_E_mixed_600s", "tab:green"), ("holdout_E_mixed_600s", "tab:red"), ("holdout_F_wide_360s", "tab:blue")]:
            sub = [r for r in ar if r["run"] == rn][::max(1, sum(1 for r in ar if r["run"] == rn) // 18)]
            if sub:
                xs = [float(r["gt_x"]) for r in sub]; ys = [float(r["gt_y"]) for r in sub]
                ax.plot(xs, ys, "-", color=col, lw=1.2, alpha=0.5, label=rn)
                for r in sub:
                    w = 2.0 * math.sqrt(max(float(r["lam_major"]), 1e-4))
                    h = 2.0 * math.sqrt(max(float(r["lam_minor"]), 1e-4))
                    el = Ellipse((float(r["gt_x"]), float(r["gt_y"])), width=w, height=h, angle=float(r["major_axis_deg"]),
                                 edgecolor=col, facecolor="none", lw=1.1, alpha=0.75)
                    ax.add_patch(el)
        ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)")
        ax.set_title("1-sigma Posterior Covariance Ellipses Along Routes (Task 17 Baseline)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axis("equal")
        save(fig, "04_posterior_covariance_ellipses.png", plots)

    # 05: Posterior anisotropy vs error
    if ar:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
        for rn, col in [("fixed_E_mixed_600s", "tab:green"), ("holdout_E_mixed_600s", "tab:red"), ("holdout_F_wide_360s", "tab:blue")]:
            sub = [r for r in ar if r["run"] == rn]
            if sub:
                axes[0].scatter([float(r["anisotropy"]) for r in sub], [float(r["err_m"]) for r in sub], s=14, alpha=0.6, c=col, label=rn)
                axes[1].scatter([float(r["lam_major"]) for r in sub], [float(r["err_m"]) for r in sub], s=14, alpha=0.6, c=col, label=rn)
        axes[0].axvline(5.0, color="k", ls="--", lw=1, label="max_aniso=5.0")
        axes[1].axvline(2.0, color="k", ls="--", lw=1, label="max_lam_maj=2.0")
        axes[0].set_xlabel("Anisotropy (lam_maj / lam_min)"); axes[0].set_ylabel("TRN Posterior Error (m)")
        axes[1].set_xlabel("Major Eigenvalue lam_major (m²)"); axes[1].set_ylabel("TRN Posterior Error (m)")
        for ax in axes:
            ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
        save(fig, "05_posterior_anisotropy_vs_error.png", plots)

    # 06: Terrain weak-gradient axis vs posterior major axis
    if tr:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
        ang = [float(r["axis_align_deg"]) for r in tr]
        axes[0].hist(ang, bins=18, range=(0, 90), color="tab:blue", alpha=0.8, edgecolor="k")
        axes[0].axvline(float(np.median(ang)), color="tab:red", ls="--", lw=1.8, label=f"Median={np.median(ang):.1f}°")
        axes[0].axvline(45.0, color="k", ls=":", lw=1.2, label="Random=45°")
        axes[0].set_xlabel("Angle Between Weak Terrain Axis & Posterior Major Axis (deg)")
        axes[0].set_ylabel("Count"); axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
        axes[1].scatter([float(r["grad_aniso"]) for r in tr], [float(r["post_aniso"]) for r in tr], s=14, alpha=0.55)
        axes[1].set_xlabel("Terrain Gradient Tensor Anisotropy"); axes[1].set_ylabel("Posterior Covariance Anisotropy")
        axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].grid(True, alpha=0.3)
        save(fig, "06_terrain_gradient_axes_vs_posterior_axes.png", plots)

    # 07 & 08: Good vs ambiguous terrain residual surface from synthetic_dem.bin
    for fname, (cx, cy), title in [
        ("07_good_match_likelihood_surface.png", (0.0, 0.0), "Good-Lock Terrain Residual Surface (0, 0) m"),
        ("08_ambiguous_match_likelihood_surface.png", (-2.0, 17.7), "Ambiguous E-W Ridge Residual Surface (-2.0, 17.7) m"),
    ]:
        c0, r0 = int(cx + 450) - 10, int(cy + 150) - 10
        p = dem[r0:r0 + 20, c0:c0 + 20]
        xs = np.linspace(-6, 6, 25); ys = np.linspace(-6, 6, 25)
        Z = np.zeros((len(ys), len(xs)))
        for iy, dy in enumerate(ys):
            for ix, dx in enumerate(xs):
                ci, ri = int(round(c0 + dx)), int(round(r0 + dy))
                q = dem[ri:ri + 20, ci:ci + 20]
                d = (q - q.mean()) - (p - p.mean())
                Z[iy, ix] = float(np.sqrt(np.mean(d ** 2)))
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        im = ax.contourf(xs, ys, Z, levels=20, cmap="viridis_r")
        ax.contour(xs, ys, Z, levels=[0.12, 0.25], colors=["white", "red"], linewidths=1.2)
        plt.colorbar(im, ax=ax, label="De-meaned RMS Residual (m)")
        ax.set_xlabel("Shift dx (m)"); ax.set_ylabel("Shift dy (m)"); ax.set_title(title, fontsize=10)
        save(fig, fname, plots)

    # 09: Directional correction error (major vs minor axis)
    if ar:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        rns = ["fixed_E_mixed_600s", "fixed_F_mixed_repeat_600s", "holdout_E_mixed_600s", "holdout_F_wide_360s"]
        maj = [float(np.median([float(r["err_major_m"]) for r in ar if r["run"] == rn])) for rn in rns]
        mnr = [float(np.median([float(r["err_minor_m"]) for r in ar if r["run"] == rn])) for rn in rns]
        x = np.arange(len(rns))
        ax.bar(x - 0.18, maj, 0.35, label="Median |err| along major (ambiguous) axis")
        ax.bar(x + 0.18, mnr, 0.35, label="Median |err| along minor (constrained) axis")
        ax.set_xticks(x); ax.set_xticklabels(rns, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("Median Error (m)"); ax.set_title("Directional Error Projected Onto Posterior Eigenvectors")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        save(fig, "09_directional_correction_error.png", plots)

    # 10: Covariance consistency (1s/2s/3s containment)
    if cal_c:
        fig, ax = plt.subplots(figsize=(10.0, 4.8))
        rns = [r["run"] for r in cal_c]
        x = np.arange(len(rns))
        ax.bar(x - 0.25, [float(r["chi2_le_1_frac"]) for r in cal_c], 0.24, label="chi2<=1 (ideal 0.39)")
        ax.bar(x, [float(r["chi2_le_4_frac"]) for r in cal_c], 0.24, label="chi2<=4 (ideal 0.86)")
        ax.bar(x + 0.25, [float(r["chi2_le_9_frac"]) for r in cal_c], 0.24, label="chi2<=9 (ideal 0.99)")
        ax.axhline(0.393, color="tab:blue", ls=":", lw=1); ax.axhline(0.865, color="tab:orange", ls=":", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(rns, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("Containment Fraction"); ax.set_ylim(0, 1.08)
        ax.set_title("2D Covariance Consistency (Task 17 Calibration vs Holdout)")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        save(fig, "10_covariance_consistency.png", plots)

    # 11: Yaw initialization timeline (Task 17 coupled vs Task 18 decoupled)
    d17 = t17.get("fixed_E_mixed_600s")
    d18 = t18.get("cal_E_mixed_600s")
    if d17 or d18:
        fig, ax = plt.subplots(figsize=(10.5, 4.6))
        if d17:
            ax.plot(d17["t"], d17["ey_map_w"], lw=1.6, label=f"T17 coupled ahrs_yaw=0.05 (mean={np.mean(d17['ey_map_w']):+.2f}°)")
        if d18:
            ax.plot(d18["t"], d18["ey_map_w"], lw=1.6, label=f"T18 decoupled ahrs_yaw=1e6 (mean={np.mean(d18['ey_map_w']):+.2f}°)")
        ax.axhline(0, color="k", lw=0.7, alpha=0.5)
        ax.set_xlabel("Simulation Time (s)"); ax.set_ylabel("World-Frame Map Yaw Error (deg)")
        ax.set_title("Startup Yaw Alignment: Coupled vs Decoupled Local AHRS Yaw Prior (E_mixed_600s)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        save(fig, "11_yaw_initialization_timeline.png", plots)

    # 12: Yaw vs translation ambiguity coupling
    if cp_r:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
        by_t: Dict[str, List[Dict]] = {}
        for r in cp_r:
            by_t.setdefault(r["sim_rel_s"], []).append(r)
        for t_s, rs in sorted(by_t.items(), key=lambda z: float(z[0]))[:5]:
            ang = [float(r["dyaw_deg"]) for r in rs]
            axes[0].plot(ang, [float(r["best_err_m"]) for r in rs], "o-", label=f"t={float(t_s):.0f}s")
            axes[1].plot(ang, [float(r["best_trim80_res_m"]) for r in rs], "s-", label=f"t={float(t_s):.0f}s")
        axes[0].set_xlabel("Assumed Yaw Offset (deg)"); axes[0].set_ylabel("Best Match Shift |dxy| (m)")
        axes[1].set_xlabel("Assumed Yaw Offset (deg)"); axes[1].set_ylabel("Min Trim80 Residual (m)")
        for ax in axes:
            ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
        fig.suptitle("Yaw-Translation Coupling on Real LocalDEM Snapshots (fixed_E_mixed_600s)")
        save(fig, "12_yaw_vs_translation_ambiguity.png", plots)

    # 13 & 14: Correction spacing vs RMSE / Max error
    if sp_r:
        pols = ["all", "every_2nd", "every_4th", "lam_maj_le_2.0", "lam_maj_le_1.2", "lam_maj_le_2.0_and_aniso_le_4", "aniso_le_3.0"]
        for fname, col, ylab in [
            ("13_correction_spacing_vs_rmse.png", "rmse_m", "Kept Fix RMSE (m)"),
            ("14_correction_spacing_vs_final_error.png", "max_m", "Kept Fix Max Error (m)"),
        ]:
            fig, ax = plt.subplots(figsize=(10.0, 4.8))
            for rn, mkr in [("fixed_E_mixed_600s", "o-"), ("holdout_E_mixed_600s", "s-"), ("holdout_F_wide_360s", "^-")]:
                av, yv = [], []
                for p in pols:
                    hit = [r for r in sp_r if r["run"] == rn and r["policy"] == p]
                    if hit and hit[0][col]:
                        av.append(float(hit[0]["avail_pct"])); yv.append(float(hit[0][col]))
                if av:
                    ax.plot(av, yv, mkr, lw=1.6, label=rn)
            ax.set_xlabel("Correction Availability (%)"); ax.set_ylabel(ylab)
            ax.set_title(f"Correction Spacing / Filtering Tradeoff — {ylab}")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
            save(fig, fname, plots)

    # 15 & 16: Confidence reliability & precision-recall
    if cf_r:
        ho_c = [r for r in cf_r if r["split"] == "holdout"]
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
        axes[0].scatter([float(r["sel_ncc"]) for r in ho_c], [float(r["err_m"]) for r in ho_c], s=14, alpha=0.6, c="tab:red")
        axes[0].set_xlabel("Shifted NCC"); axes[0].set_ylabel("Error (m)"); axes[0].set_title("Holdout: NCC vs Error")
        axes[1].scatter([float(r["anisotropy"]) for r in ho_c], [float(r["err_m"]) for r in ho_c], s=14, alpha=0.6, c="tab:blue")
        axes[1].axvline(5.0, color="k", ls="--"); axes[1].set_xlabel("Posterior Anisotropy"); axes[1].set_ylabel("Error (m)")
        axes[1].set_title("Holdout: Anisotropy vs Error")
        for ax in axes: ax.grid(True, alpha=0.3)
        save(fig, "15_confidence_reliability.png", plots)

        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        rules = [
            ("NCC>=0.60", lambda r: float(r["sel_ncc"]) >= 0.60),
            ("res<=0.12", lambda r: float(r["sel_res"]) <= 0.12),
            ("lam<=2.0", lambda r: float(r["lam_major"]) <= 2.0),
            ("aniso<=5.0", lambda r: float(r["anisotropy"]) <= 5.0),
            ("lam<=2 & aniso<=5", lambda r: float(r["lam_major"]) <= 2.0 and float(r["anisotropy"]) <= 5.0),
            ("res<=.12 & lam<=2 & aniso<=5", lambda r: float(r["sel_res"]) <= 0.12 and float(r["lam_major"]) <= 2.0 and float(r["anisotropy"]) <= 5.0),
        ]
        for lbl, fn in rules:
            tp = sum(1 for r in ho_c if fn(r) and int(r["good_lt_1p5m"]) == 1)
            fp = sum(1 for r in ho_c if fn(r) and int(r["good_lt_1p5m"]) == 0)
            fn_c = sum(1 for r in ho_c if not fn(r) and int(r["good_lt_1p5m"]) == 1)
            pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn_c, 1)
            ax.scatter([rc], [pr], s=95, label=f"{lbl} (P={pr:.2f}, R={rc:.2f})")
        ax.set_xlabel("Recall (good < 1.5 m)"); ax.set_ylabel("Precision (good < 1.5 m)")
        ax.set_title("Held-Out Reliability Rules (Calibrated on CAL Only)")
        ax.set_xlim(0.5, 1.05); ax.set_ylim(0.45, 0.80); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)
        save(fig, "16_confidence_precision_recall.png", plots)

    # 17: map->odom components
    md = d18 or d17
    if md:
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
        axes[0].plot(md["t"], md["mox"], lw=1.4); axes[0].set_ylabel("map->odom X (m)")
        axes[1].plot(md["t"], md["moy"], lw=1.4); axes[1].set_ylabel("map->odom Y (m)")
        axes[2].plot(md["t"], md["moyaw"], lw=1.4); axes[2].set_ylabel("map->odom Yaw (deg)")
        axes[2].set_xlabel("Simulation Time (s)")
        for ax in axes: ax.grid(True, alpha=0.3)
        fig.suptitle("map -> odom Correction Transform Components (E_mixed_600s)")
        save(fig, "17_map_odom_components.png", plots)

    # 18: Fuser anisotropic covariance response (analytic verification of 2D information fusion)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    angs = np.linspace(0, 2 * math.pi, 100)
    # Prior P = I (sigma=1m), TRN = R(45) diag(16, 0.04) R(45)^T
    c45 = math.cos(math.pi / 4); s45 = math.sin(math.pi / 4)
    R = np.array([[c45, -s45], [s45, c45]])
    Rt = R @ np.diag([16.0, 0.04]) @ R.T
    P_post = np.linalg.inv(np.eye(2) + np.linalg.inv(Rt))
    for mat, lbl, col in [(np.eye(2), "Prior (isotropic 1m)", "tab:gray"), (Rt, "TRN R (45° aniso 16:0.04)", "tab:red"), (P_post, "Fused posterior", "tab:blue")]:
        vs, ws = np.linalg.eigh(mat)
        pts = ws @ np.diag(np.sqrt(vs)) @ np.vstack([np.cos(angs), np.sin(angs)])
        ax.plot(pts[0], pts[1], lw=2, color=col, label=lbl)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_title("Anisotropic 2D Covariance Fusion (Rotated 45°)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axis("equal")
    save(fig, "18_fuser_anisotropic_covariance_response.png", plots)

    # 19: Memory vs keyframes + linear fit
    kfs, rss = [], []
    for dct in (t17, t18):
        for rn, a in dct.items():
            if a["res_csv"].exists():
                for row in csv.DictReader(open(a["res_csv"])):
                    if row["proc"] == "fuser_node":
                        kfs.append(int(row.get("trn_corr_count", 0)))
                        rss.append(int(row["rss_kib"]) / 1024.0)
    if kfs:
        ka, ra = np.array(kfs, float), np.array(rss, float)
        sl, ic = np.polyfit(ka, ra, 1)
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        ax.scatter(ka, ra, s=10, alpha=0.35, label=f"Observed (n={len(ka)})")
        xx = np.linspace(0, max(ka), 50)
        ax.plot(xx, ic + sl * xx, "r-", lw=2, label=f"Fit: {ic:.1f} + {sl:.3f}*kf MiB")
        ax.set_xlabel("iSAM2 Keyframes (TRN Corrections)"); ax.set_ylabel("fuser_node RSS (MiB)")
        ax.set_title("iSAM2 Memory Growth vs Keyframe Count (No Fixed-Lag Smoothing)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        save(fig, "19_memory_vs_keyframes.png", plots)

    # 20: Update runtime (fuser opt_ms & TRN dur_ms)
    opt_ms, trn_ms = [], []
    for a in list(t17.values()) + list(t18.values()):
        opt_ms += [f["opt_ms"] for f in a["fdiags"] if f.get("opt_ms") is not None]
        trn_ms += [e["dur_ms"] for e in a["evals"] if e.get("outcome") not in ("rejected_no_data", "rejected_motion_gate") and e.get("dur_ms") is not None]
    if opt_ms or trn_ms:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        if opt_ms: axes[0].hist(opt_ms, bins=25, color="tab:purple", alpha=0.8, edgecolor="k"); axes[0].set_title(f"Fuser iSAM2 opt_ms (med={np.median(opt_ms):.2f} ms)")
        if trn_ms: axes[1].hist(trn_ms, bins=25, color="tab:cyan", alpha=0.8, edgecolor="k"); axes[1].set_title(f"TRN eval dur_ms (med={np.median(trn_ms):.2f} ms)")
        for ax in axes: ax.set_xlabel("Duration (ms)"); ax.set_ylabel("Count"); ax.grid(True, alpha=0.3)
        save(fig, "20_update_runtime.png", plots)

    # 21, 22, 23: Calibration, Holdout, and Task 17 vs Task 18 summary bars
    def bar_cmp(rows: List[Dict], fname: str, title: str):
        if not rows:
            return
        names = [f"{r['suite']}:{r['run']}" for r in rows]
        x = np.arange(len(rows)); w = 0.27
        fig, ax = plt.subplots(figsize=(max(9.0, 1.45 * len(rows)), 5.2))
        fv = [r["filt_rmse_m"] or 0 for r in rows]
        mw = [r["map_world_rmse_m"] or 0 for r in rows]
        ms = [r["map_spawn_rmse_m"] or 0 for r in rows]
        ax.bar(x - w, fv, w, label="Filt odom (spawn-aligned)")
        ax.bar(x, mw, w, label="Map (world-frame)")
        ax.bar(x + w, ms, w, label="Map (spawn-aligned)")
        for i in range(len(rows)):
            ax.text(x[i] - w, fv[i] + 0.03, f"{fv[i]:.2f}", ha="center", va="bottom", fontsize=7)
            ax.text(x[i], mw[i] + 0.03, f"{mw[i]:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=24, ha="right", fontsize=8)
        ax.set_ylabel("Horizontal RMSE (m)"); ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        save(fig, fname, plots)

    bar_cmp([r for r in comp_rows if r["suite"] == "T18" and r["run"].startswith("cal_")], "21_calibration_comparison.png", "Task 18 Calibration Campaign RMSE")
    bar_cmp(ho_rows, "22_holdout_cross_run_comparison.png", "Task 18 Frozen Held-Out Campaign RMSE")
    bar_cmp(comp_rows, "23_task17_vs_task18_summary.png", "Task 17 vs Task 18 — Full Cross-Run RMSE Summary")

    out_m = {"runs": comp_rows, "plots": plots, "offline_summary": off_sum}
    (T18_DIR / "metrics.json").write_text(json.dumps(out_m, indent=2) + "\n")
    print(json.dumps({"n_runs": len(comp_rows), "n_plots": len(plots), "plots": plots}, indent=2))


if __name__ == "__main__":
    main()
