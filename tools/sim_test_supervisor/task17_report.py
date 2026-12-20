#!/usr/bin/env python3
"""Generate compact Task 17 A/B validation artifacts, plots, and tables.

Produces compact CSV/JSON summaries and PNG plots under docs/validation/task17_trn_performance/
using repository-relative paths only. Ground truth is strictly offline evaluation only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_global_dem(dem_path: Path, flip_y: bool = True) -> np.ndarray:
    raw = dem_path.read_bytes()
    cols, rows = struct.unpack_from("<II", raw, 0)
    data = np.frombuffer(raw, dtype=np.float32, offset=8).reshape((rows, cols), order="F")
    return data[::-1, :].copy() if flip_y else data.copy()


def bilinear_sample(dem: np.ndarray, gx: np.ndarray, gy: np.ndarray, ox: float = -450.0, oy: float = -150.0, res: float = 1.0) -> np.ndarray:
    fc = (gx - ox) / res
    fr = (gy - oy) / res
    rows, cols = dem.shape
    ok = (fc >= 0.0) & (fr >= 0.0) & (fc < cols - 1) & (fr < rows - 1)
    out = np.full(gx.shape, np.nan, dtype=np.float64)
    if not np.any(ok):
        return out
    gc = np.floor(fc[ok]).astype(int)
    gr = np.floor(fr[ok]).astype(int)
    ax = fc[ok] - gc
    ay = fr[ok] - gr
    out[ok] = (
        (1.0 - ax) * (1.0 - ay) * dem[gr, gc]
        + ax * (1.0 - ay) * dem[gr, gc + 1]
        + (1.0 - ax) * ay * dem[gr + 1, gc]
        + ax * ay * dem[gr + 1, gc + 1]
    )
    return out


def stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    if arr is None or len(arr) == 0:
        return {"n": 0, "rmse": None, "mean": None, "median": None, "p95": None, "max": None, "final": None}
    return {
        "n": int(len(arr)),
        "rmse": round(float(np.sqrt(np.mean(arr ** 2))), 4),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "final": round(float(arr[-1]), 4),
    }


def extract_series(run_dir: Path) -> Optional[Dict]:
    sp = run_dir / "samples.jsonl"
    if not sp.exists():
        return None
    samples = load_jsonl(sp)
    if not samples:
        return None
    r0 = samples[0]
    gt0 = np.array([r0["gt_x"], r0["gt_y"], math.radians(r0["gt_yaw_deg"])])
    cm, sm = math.cos(-gt0[2]), math.sin(-gt0[2])
    cols = {k: [] for k in ("t", "gx_w", "gy_w", "gz", "gyaw_w", "gx_s", "gy_s", "gyaw_s",
                            "fx", "fy", "fyaw", "mx", "my", "myaw", "tx", "ty", "cmd_v")}
    for r in samples:
        if r.get("gt_x") is None or r.get("filt_x") is None or r.get("map_x") is None:
            continue
        dx, dy = r["gt_x"] - gt0[0], r["gt_y"] - gt0[1]
        cols["t"].append(r["sim_rel_s"])
        cols["gx_w"].append(r["gt_x"]); cols["gy_w"].append(r["gt_y"]); cols["gz"].append(r["gt_z"])
        cols["gyaw_w"].append(r["gt_yaw_deg"])
        cols["gx_s"].append(cm * dx - sm * dy); cols["gy_s"].append(sm * dx + cm * dy)
        cols["gyaw_s"].append(math.degrees(wrap_rad(math.radians(r["gt_yaw_deg"]) - gt0[2])))
        cols["fx"].append(r["filt_x"]); cols["fy"].append(r["filt_y"]); cols["fyaw"].append(r["filt_yaw_deg"])
        cols["mx"].append(r["map_x"]); cols["my"].append(r["map_y"]); cols["myaw"].append(r["map_yaw_deg"])
        cols["tx"].append(r.get("terra_x") if r.get("terra_x") is not None else np.nan)
        cols["ty"].append(r.get("terra_y") if r.get("terra_y") is not None else np.nan)
        cols["cmd_v"].append(r.get("cmd_v", 0.0))
    arr = {k: np.array(v, dtype=np.float64) for k, v in cols.items()}
    if len(arr["t"]) < 2:
        return None
    arr["gt_dist_m"] = float(np.sum(np.hypot(np.diff(arr["gx_w"]), np.diff(arr["gy_w"]))))
    arr["e_filt"] = np.hypot(arr["fx"] - arr["gx_s"], arr["fy"] - arr["gy_s"])
    arr["e_map_w"] = np.hypot(arr["mx"] - arr["gx_w"], arr["my"] - arr["gy_w"])
    arr["e_map_s"] = np.hypot(arr["mx"] - arr["gx_s"], arr["my"] - arr["gy_s"])
    arr["e_terra"] = np.hypot(arr["tx"] - arr["gx_s"], arr["ty"] - arr["gy_s"])
    arr["ey_filt"] = np.array([math.degrees(wrap_rad(math.radians(a - b))) for a, b in zip(arr["fyaw"], arr["gyaw_s"])])
    arr["ey_map_w"] = np.array([math.degrees(wrap_rad(math.radians(a - b))) for a, b in zip(arr["myaw"], arr["gyaw_w"])])
    arr["ey_map_s"] = np.array([math.degrees(wrap_rad(math.radians(a - b))) for a, b in zip(arr["myaw"], arr["gyaw_s"])])
    arr["summary"] = json.loads((run_dir / "run_summary.json").read_text()) if (run_dir / "run_summary.json").exists() else {}
    arr["evals"] = load_jsonl(run_dir / "trn_eval_diags.jsonl")
    arr["corrs"] = load_jsonl(run_dir / "trn_corrections.jsonl")
    arr["fdiags"] = load_jsonl(run_dir / "fuser_correction_diags.jsonl")
    arr["timings"] = load_jsonl(run_dir / "timing_events.jsonl")
    return arr


def summarize_run(name: str, data: Dict) -> Dict:
    s = data["summary"]
    ev = [e for e in data["evals"] if e.get("outcome") not in ("rejected_no_data", "rejected_motion_gate")]
    ev_acc = sum(1 for e in ev if e.get("outcome") == "accepted")
    fd_gated = sum(1 for f in data["fdiags"] if f.get("gated"))
    fd_gap = sum(1 for f in data["fdiags"] if f.get("imu_gap"))
    ef = stats(data["e_filt"])
    emw = stats(data["e_map_w"])
    ems = stats(data["e_map_s"])
    wins_vs_w = (emw["rmse"] < ef["rmse"]) if (emw["rmse"] is not None and ef["rmse"] is not None) else False
    wins_vs_s = (ems["rmse"] < ef["rmse"]) if (ems["rmse"] is not None and ef["rmse"] is not None) else False
    return {
        "run": name,
        "profile": s.get("profile", ""),
        "termination": s.get("termination_reason", ""),
        "sim_s": round(float(data["t"][-1]), 1),
        "gt_dist_m": round(data["gt_dist_m"], 2),
        "filt_rmse_m": ef["rmse"],
        "filt_max_m": ef["max"],
        "filt_final_m": ef["final"],
        "map_world_rmse_m": emw["rmse"],
        "map_world_med_m": emw["median"],
        "map_world_p95_m": emw["p95"],
        "map_world_max_m": emw["max"],
        "map_world_final_m": emw["final"],
        "map_spawn_rmse_m": ems["rmse"],
        "map_spawn_max_m": ems["max"],
        "filt_yaw_std_deg": round(float(np.std(data["ey_filt"])), 3),
        "map_yaw_world_std_deg": round(float(np.std(data["ey_map_w"])), 3),
        "map_yaw_world_mean_deg": round(float(np.mean(data["ey_map_w"])), 3),
        "trn_evals": len(ev),
        "trn_accepted": ev_acc,
        "trn_corr_pub": len(data["corrs"]),
        "fuser_gated": fd_gated,
        "fuser_imu_gap_guarded": fd_gap,
        "beats_filt_world": wins_vs_w,
        "beats_filt_spawn": wins_vs_s,
    }


def make_ab_plots(runs: Dict[str, Dict], out_dir: Path, dem_path: Path) -> List[str]:
    plots: List[str] = []

    def save(fig, fname: str):
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)
        plots.append(fname)

    b = runs.get("baseline_E_mixed_600s")
    fx = runs.get("fixed_E_mixed_600s")

    # 1. Baseline vs Fixed XY trajectory
    if b and fx:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=False, sharey=False)
        for ax, d, title in [(axes[0], b, "Baseline E_mixed_600s (L2, morph=3, unguarded IMU)"),
                             (axes[1], fx, "Fixed E_mixed_600s (Trim80, morph=1/5, IMU gap guard)")]:
            ax.plot(d["gx_w"], d["gy_w"], "k-", lw=2, label="GT (world)")
            ax.plot(d["mx"], d["my"], "-", color="tab:blue", lw=1.2, alpha=0.85, label="Map (TRN+fuser)")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axis("equal")
        save(fig, "01_ab_xy_trajectories.png")

    # 2. Baseline vs Fixed error vs time
    if b and fx:
        fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
        for ax, d, title in [(axes[0], b, "Baseline E_mixed_600s — Catastrophic 23.4 m Spike + ~2.8 m Bias"),
                             (axes[1], fx, "Fixed E_mixed_600s — Error vs Simulation Time")]:
            ax.plot(d["t"], d["e_map_w"], color="tab:blue", lw=1.6, label=f"Map world RMSE={np.sqrt(np.mean(d['e_map_w']**2)):.3f} m")
            ax.plot(d["t"], d["e_filt"], color="tab:orange", lw=1.4, label=f"Filt odom (spawn-aligned) RMSE={np.sqrt(np.mean(d['e_filt']**2)):.3f} m")
            ax.set_ylabel("Horiz. Error (m)"); ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=8)
        axes[1].set_xlabel("Simulation Time (s)")
        save(fig, "02_ab_error_vs_time.png")

    # 3. Earliest-layer catastrophic event pipeline decomposition (baseline vs fixed around t=270..360 s)
    if b and fx:
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), sharex=True)
        for col_i, (d, label) in enumerate([(b, "Baseline (unguarded 62.9 s IMU)"), (fx, "Fixed (max_imu_preint_dt=5 s)")]):
            m = (d["t"] >= 270.0) & (d["t"] <= 365.0)
            ax = axes[0, col_i]
            ax.plot(d["t"][m], d["e_map_w"][m], lw=1.8, label="Map world err")
            ax.plot(d["t"][m], d["e_filt"][m], lw=1.4, label="Filt odom err")
            fd = [f for f in d["fdiags"] if f.get("exp_rel_sim_ns") is not None and 270.0 <= f["exp_rel_sim_ns"]*1e-9 <= 365.0 and f.get("gt_at_recv") and f.get("corr_xyzy")]
            if fd:
                ts = [f["exp_rel_sim_ns"]*1e-9 for f in fd]
                ce = [math.hypot(f["corr_xyzy"][0]-f["gt_at_recv"][0], f["corr_xyzy"][1]-f["gt_at_recv"][1]) for f in fd]
                oe = [math.hypot(f["opt_xyzy"][0]-f["gt_at_recv"][0], f["opt_xyzy"][1]-f["gt_at_recv"][1]) for f in fd if f.get("opt_xyzy")]
                ts_o = [f["exp_rel_sim_ns"]*1e-9 for f in fd if f.get("opt_xyzy")]
                ax.scatter(ts, ce, c="tab:green", s=34, zorder=5, label="TRN corr err")
                if oe:
                    ax.scatter(ts_o, oe, c="tab:purple", marker="+", s=50, zorder=5, label="iSAM2 opt err")
            ax.set_title(label, fontsize=10); ax.set_ylabel("Horiz. Error (m)")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

            ax2 = axes[1, col_i]
            if fd:
                ts = [f["exp_rel_sim_ns"]*1e-9 for f in fd if f.get("pred_xyzy")]
                pe = [math.hypot(f["pred_xyzy"][0]-f["gt_at_recv"][0], f["pred_xyzy"][1]-f["gt_at_recv"][1]) for f in fd if f.get("pred_xyzy")]
                ax2.stem(ts, pe, basefmt=" ")
            ax2.set_ylabel("IMU pim_->predict err (m)"); ax2.set_xlabel("Simulation Time (s)")
            ax2.grid(True, alpha=0.3)
        save(fig, "03_catastrophic_event_pipeline.png")

    # 4. Yaw error comparison (baseline vs fixed)
    if b and fx:
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
        for ax, d, title in [(axes[0], b, "Baseline E_mixed_600s — Yaw Error"),
                             (axes[1], fx, "Fixed E_mixed_600s — Yaw Error")]:
            ax.plot(d["t"], d["ey_map_w"], lw=1.4, label=f"Map world yaw err (std={np.std(d['ey_map_w']):.2f}°)")
            ax.plot(d["t"], d["ey_filt"], lw=1.2, label=f"Filt odom yaw err (std={np.std(d['ey_filt']):.2f}°)")
            ax.axhline(0, color="k", lw=0.6, alpha=0.4)
            ax.set_ylabel("Yaw Error (deg)"); ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        axes[1].set_xlabel("Simulation Time (s)")
        save(fig, "04_ab_yaw_error.png")

    # 5. Summary RMSE bar chart across ALL Task 17 runs
    order = [k for k in runs.keys()]
    if order:
        filt_v = [float(np.sqrt(np.mean(runs[k]["e_filt"] ** 2))) for k in order]
        mapw_v = [float(np.sqrt(np.mean(runs[k]["e_map_w"] ** 2))) for k in order]
        maps_v = [float(np.sqrt(np.mean(runs[k]["e_map_s"] ** 2))) for k in order]
        x = np.arange(len(order))
        w = 0.27
        fig, ax = plt.subplots(figsize=(max(9, 1.35 * len(order)), 5.4))
        ax.bar(x - w, filt_v, w, label="Filtered odom (spawn-aligned)")
        ax.bar(x, mapw_v, w, label="Map TRN+fuser (world-frame)")
        ax.bar(x + w, maps_v, w, label="Map TRN+fuser (spawn-aligned)")
        for i in range(len(order)):
            ax.text(x[i] - w, filt_v[i] + 0.04, f"{filt_v[i]:.2f}", ha="center", va="bottom", fontsize=7)
            ax.text(x[i], mapw_v[i] + 0.04, f"{mapw_v[i]:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("Horizontal RMSE (m)")
        ax.set_title("Task 17 — Horizontal RMSE Across Baseline, Calibration & Holdout Runs")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        save(fig, "05_campaign_rmse_comparison.png")

    # 6. Holdout trajectories (any run with holdout or wide or 900s in name)
    ho = [(k, v) for k, v in runs.items() if any(tag in k for tag in ("holdout", "wide", "900s", "start_stop"))]
    if ho:
        n = len(ho)
        cols_n = min(2, n)
        rows_n = math.ceil(n / cols_n)
        fig, axes = plt.subplots(rows_n, cols_n, figsize=(6.2 * cols_n, 4.8 * rows_n), squeeze=False)
        for i, (k, d) in enumerate(ho):
            ax = axes[i // cols_n, i % cols_n]
            ax.plot(d["gx_w"], d["gy_w"], "k-", lw=2, label="GT (world)")
            ax.plot(d["mx"], d["my"], "-", color="tab:blue", lw=1.2, label=f"Map RMSE={np.sqrt(np.mean(d['e_map_w']**2)):.2f} m")
            ax.set_title(k, fontsize=10); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8); ax.axis("equal")
        for j in range(n, rows_n * cols_n):
            axes[j // cols_n, j % cols_n].axis("off")
        save(fig, "06_holdout_xy_trajectories.png")

    # 7. Holdout error vs time
    if ho:
        n = len(ho)
        fig, axes = plt.subplots(n, 1, figsize=(11, max(3.2 * n, 4.0)), sharex=False, squeeze=False)
        for i, (k, d) in enumerate(ho):
            ax = axes[i, 0]
            ax.plot(d["t"], d["e_map_w"], lw=1.5, label=f"Map world RMSE={np.sqrt(np.mean(d['e_map_w']**2)):.3f} m")
            ax.plot(d["t"], d["e_filt"], lw=1.2, label=f"Filt odom RMSE={np.sqrt(np.mean(d['e_filt']**2)):.3f} m")
            ax.set_title(k, fontsize=10); ax.set_ylabel("Error (m)")
            ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=8)
        axes[-1, 0].set_xlabel("Simulation Time (s)")
        save(fig, "07_holdout_error_vs_time.png")

    # 8. Confidence calibration (baseline vs fixed eval_diags)
    if b or fx:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        for d, lbl, col in [(b, "Baseline (L2)", "tab:red"), (fx, "Fixed (Trim80)", "tab:blue")]:
            if not d:
                continue
            xs_r, xs_n, xs_m, ys = [], [], [], []
            for e in d["evals"]:
                if e.get("outcome") in ("rejected_no_data", "rejected_motion_gate") or not e.get("gt_at_recv") or not e.get("mean_xyy"):
                    continue
                if e["mean_xyy"][0] is None:
                    continue
                err = math.hypot(e["mean_xyy"][0] - e["gt_at_recv"][0], e["mean_xyy"][1] - e["gt_at_recv"][1])
                if e.get("sel_res") is not None: xs_r.append(e["sel_res"])
                else: continue
                xs_n.append(e.get("sel_ncc") or 0.0)
                xs_m.append(e.get("mode_mass") or 0.0)
                ys.append(err)
            axes[0].scatter(xs_r, ys, s=18, alpha=0.65, c=col, label=lbl)
            axes[1].scatter(xs_n, ys, s=18, alpha=0.65, c=col, label=lbl)
            axes[2].scatter(xs_m, ys, s=18, alpha=0.65, c=col, label=lbl)
        axes[0].set_xlabel("Selected Residual (m)"); axes[0].set_ylabel("TRN Posterior Error (m)")
        axes[1].set_xlabel("Shifted NCC Score"); axes[2].set_xlabel("Mode Mass")
        for ax in axes:
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        fig.suptitle("TRN Confidence Signals vs Offline Ground-Truth Error", fontsize=11)
        save(fig, "08_confidence_calibration.png")

    # 9. Stationary-to-motion regression (any stat_motion_* runs)
    sm_runs = [(int(k.split("_")[2][:-1]), k, v) for k, v in runs.items() if k.startswith("stat_motion_")]
    if sm_runs:
        sm_runs.sort()
        ds = [x[0] for x in sm_runs]
        pmax_m = [float(np.max(x[2]["e_map_w"])) for x in sm_runs]
        prmse_m = [float(np.sqrt(np.mean(x[2]["e_map_w"] ** 2))) for x in sm_runs]
        pmax_f = [float(np.max(x[2]["e_filt"])) for x in sm_runs]
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        ax.plot(ds, pmax_m, "o-", lw=1.8, label="Map max error (m)")
        ax.plot(ds, prmse_m, "s-", lw=1.6, label="Map RMSE (m)")
        ax.plot(ds, pmax_f, "^--", lw=1.4, label="Filt odom max error (m)")
        ax.set_xlabel("Pre-Motion Stationary Duration (s)")
        ax.set_ylabel("Horizontal Error (m)")
        ax.set_title("Stationary-to-Motion Regression (Fixed Stack)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        save(fig, "09_stationary_duration_regression.png")

    # 10. Timing quantization summary (from fixed_E_mixed_600s or baseline)
    td = fx or b
    if td and td["timings"]:
        by_s: Dict[str, List[float]] = {}
        for tr in td["timings"]:
            if tr.get("sim_age_ms") is not None:
                by_s.setdefault(tr["stream"], []).append(tr["sim_age_ms"])
        if by_s:
            names = sorted(by_s.keys())
            p95 = [float(np.percentile(by_s[n], 95)) for n in names]
            mx = [float(np.max(by_s[n])) for n in names]
            x = np.arange(len(names))
            fig, ax = plt.subplots(figsize=(9.5, 4.5))
            ax.bar(x - 0.18, p95, 0.35, label="p95 sim age (ms)")
            ax.bar(x + 0.18, mx, 0.35, label="max sim age (ms)")
            ax.set_xticks(x); ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
            ax.set_ylabel("Sim Clock Age (ms, 10 ms /clock step)")
            ax.set_title("Message Source-to-Reception Sim Age (100 Hz Gazebo /clock Quantization)")
            ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
            save(fig, "10_timing_sim_age.png")

    return plots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="docs/validation/task17_trn_performance/runs")
    ap.add_argument("--out-dir", default="docs/validation/task17_trn_performance")
    ap.add_argument("--dem", default="src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin")
    args = ap.parse_args()

    runs_root = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: Dict[str, Dict] = {}
    for d in sorted(runs_root.iterdir()):
        if d.is_dir():
            s = extract_series(d)
            if s is not None:
                runs[d.name] = s

    rows = [summarize_run(k, v) for k, v in runs.items()]
    if rows:
        with open(out_dir / "comparison_table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    plots = make_ab_plots(runs, out_dir, Path(args.dem))
    metrics = {"runs": rows, "plots": plots}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
