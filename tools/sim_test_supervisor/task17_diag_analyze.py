#!/usr/bin/env python3
"""Offline Task 17 diagnostic analyzer for instrumented Gazebo runs.

Strictly offline analysis: ground truth is used ONLY for evaluation,
calibration diagnostics, and counterfactual posterior ablation.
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


def bilinear_sample_dem(dem: np.ndarray, gx: np.ndarray, gy: np.ndarray, ox: float = -450.0, oy: float = -150.0, res: float = 1.0) -> np.ndarray:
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
    vals = (
        (1.0 - ax) * (1.0 - ay) * dem[gr, gc]
        + ax * (1.0 - ay) * dem[gr, gc + 1]
        + (1.0 - ax) * ay * dem[gr + 1, gc]
        + ax * ay * dem[gr + 1, gc + 1]
    )
    out[ok] = vals
    return out


def eval_patch_pose(
    local_grid: np.ndarray,
    no_data: float,
    local_ox: float,
    local_oy: float,
    local_res: float,
    dem: np.ndarray,
    map_to_odom_x: float,
    map_to_odom_y: float,
    map_to_odom_yaw: float,
) -> Optional[Dict]:
    rows, cols = local_grid.shape
    valid = np.isfinite(local_grid) & (np.abs(local_grid - no_data) >= 1e-4)
    if int(valid.sum()) < 10:
        return None
    rr, cc = np.nonzero(valid)
    u = local_ox + (cc + 0.5) * local_res
    v = local_oy + (rr + 0.5) * local_res
    c, s = math.cos(map_to_odom_yaw), math.sin(map_to_odom_yaw)
    gx = map_to_odom_x + u * c - v * s
    gy = map_to_odom_y + u * s + v * c
    g = bilinear_sample_dem(dem, gx, gy)
    l = local_grid[rr, cc].astype(np.float64)
    ok = np.isfinite(g)
    if int(ok.sum()) < max(10, int(0.5 * len(l))):
        return None
    lv, gv = l[ok], g[ok]
    lm, gm = float(lv.mean()), float(gv.mean())
    zoff = gm - lm
    res_rms = float(np.sqrt(np.mean(((lv - lm) - (gv - gm)) ** 2)))
    lv0 = lv - lm
    gv0 = gv - gm
    denom = float(np.sqrt(np.sum(lv0 ** 2) * np.sum(gv0 ** 2)))
    ncc = float(np.sum(lv0 * gv0) / denom) if denom > 1e-8 else 0.0
    score = max((ncc + 1.0) / 2.0, 1e-12)
    return {
        "n_overlap": int(ok.sum()),
        "z_offset_m": zoff,
        "residual_rms_m": res_rms,
        "ncc": ncc,
        "score": score,
        "local_std_m": float(np.std(lv)),
    }


def analyze_run(run_dir: Path, dem_path: Path, out_dir: Path) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_jsonl(run_dir / "samples.jsonl")
    corrs = load_jsonl(run_dir / "trn_corrections.jsonl")
    evals = load_jsonl(run_dir / "trn_eval_diags.jsonl")
    fdiags = load_jsonl(run_dir / "fuser_correction_diags.jsonl")
    timings = load_jsonl(run_dir / "timing_events.jsonl")
    ldems = load_jsonl(run_dir / "local_dem_snapshots.jsonl")
    summary = json.loads((run_dir / "run_summary.json").read_text())

    if not samples:
        raise RuntimeError(f"No samples in {run_dir}")

    r0 = samples[0]
    gt0 = np.array([r0["gt_x"], r0["gt_y"], math.radians(r0["gt_yaw_deg"])])
    cm, sm = math.cos(-gt0[2]), math.sin(-gt0[2])

    # Time series arrays
    t, gx_w, gy_w, gyaw_w, gx_s, gy_s, gyaw_s, fx, fy, fyaw, mx, my, myaw = (
        [], [], [], [], [], [], [], [], [], [], [], [], []
    )
    for r in samples:
        if r.get("gt_x") is None or r.get("filt_x") is None or r.get("map_x") is None:
            continue
        dx, dy = r["gt_x"] - gt0[0], r["gt_y"] - gt0[1]
        t.append(r["sim_rel_s"])
        gx_w.append(r["gt_x"]); gy_w.append(r["gt_y"]); gyaw_w.append(r["gt_yaw_deg"])
        gx_s.append(cm * dx - sm * dy); gy_s.append(sm * dx + cm * dy)
        gyaw_s.append(math.degrees(wrap_rad(math.radians(r["gt_yaw_deg"]) - gt0[2])))
        fx.append(r["filt_x"]); fy.append(r["filt_y"]); fyaw.append(r["filt_yaw_deg"])
        mx.append(r["map_x"]); my.append(r["map_y"]); myaw.append(r["map_yaw_deg"])

    t, gx_w, gy_w, gyaw_w, gx_s, gy_s, gyaw_s, fx, fy, fyaw, mx, my, myaw = map(
        np.array, (t, gx_w, gy_w, gyaw_w, gx_s, gy_s, gyaw_s, fx, fy, fyaw, mx, my, myaw)
    )
    e_filt = np.hypot(fx - gx_s, fy - gy_s)
    e_map_w = np.hypot(mx - gx_w, my - gy_w)
    e_map_s = np.hypot(mx - gx_s, my - gy_s)
    ey_filt = np.array([math.degrees(wrap_rad(math.radians(a - b))) for a, b in zip(fyaw, gyaw_s)])
    ey_map_w = np.array([math.degrees(wrap_rad(math.radians(a - b))) for a, b in zip(myaw, gyaw_w)])

    def stats(arr: np.ndarray) -> Dict:
        return {
            "rmse": float(np.sqrt(np.mean(arr ** 2))),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
            "final": float(arr[-1]),
        }

    # Analyze fuser correction diagnostics (earliest-layer decomposition)
    fuser_jumps = []
    for fd in fdiags:
        gt = fd.get("gt_at_recv")
        if gt is None or fd.get("corr_xyzy") is None or fd.get("pred_xyzy") is None or fd.get("opt_xyzy") is None:
            continue
        gx, gy = gt[0], gt[1]
        cx, cy = fd["corr_xyzy"][0], fd["corr_xyzy"][1]
        px, py = fd["pred_xyzy"][0], fd["pred_xyzy"][1]
        ox, oy = fd["opt_xyzy"][0], fd["opt_xyzy"][1]
        po_x, po_y = fd["prev_opt"][0], fd["prev_opt"][1]
        fuser_jumps.append({
            "seq": fd["seq"],
            "sim_rel_s": fd["exp_rel_sim_ns"] * 1e-9 if fd.get("exp_rel_sim_ns") is not None else None,
            "imu_dt": fd.get("imu_dt"),
            "imu_n": fd.get("imu_n"),
            "corr_err_m": float(math.hypot(cx - gx, cy - gy)),
            "pred_err_m": float(math.hypot(px - gx, py - gy)),
            "opt_err_m": float(math.hypot(ox - gx, oy - gy)),
            "prev_opt_err_m": float(math.hypot(po_x - gx, po_y - gy)),
            "pred_minus_prev_m": float(math.hypot(px - po_x, py - po_y)),
            "opt_minus_corr_m": float(math.hypot(ox - cx, oy - cy)),
            "pred_vx": fd["pred_v"][0] if fd.get("pred_v") else None,
            "opt_vx": fd["opt_v"][0] if fd.get("opt_v") else None,
            "slip": fd.get("slip"),
            "cov_raw_xx": fd["cov_raw_d"][0] if fd.get("cov_raw_d") else None,
            "cov_scl_xx": fd["cov_scl_d"][0] if fd.get("cov_scl_d") else None,
            "opt_ms": fd.get("opt_ms"),
        })

    # Posterior & confidence calibration from eval diags
    eval_rows = []
    for ev in evals:
        gt = ev.get("gt_at_recv")
        if gt is None or ev.get("outcome") in ("rejected_no_data", "rejected_motion_gate"):
            continue
        gx, gy, gyaw = gt[0], gt[1], gt[5]
        mean_xyy = ev.get("mean_xyy") or [None, None, None]
        map_xyy = ev.get("map_xyy") or [None, None, None]
        mode_xyy = ev.get("mode_xyy") or [None, None, None]
        def err_of(xyy):
            if xyy[0] is None or xyy[1] is None:
                return None
            return float(math.hypot(xyy[0] - gx, xyy[1] - gy))
        eval_rows.append({
            "eval_id": ev.get("eval_id"),
            "sim_rel_s": ev["exp_rel_sim_ns"] * 1e-9 if ev.get("exp_rel_sim_ns") is not None else None,
            "outcome": ev.get("outcome"),
            "published": ev.get("published"),
            "max_ncc": ev.get("max_ncc"),
            "min_res": ev.get("min_res"),
            "sel_res": ev.get("sel_res"),
            "sel_ncc": ev.get("sel_ncc"),
            "ess": ev.get("ess"),
            "mode_mass": ev.get("mode_mass"),
            "mode_mass_map": ev.get("mode_mass_map"),
            "mode2_mass": ev.get("mode2_mass"),
            "mode_sep_m": ev.get("mode_sep_m"),
            "elev_std": ev.get("elev_std"),
            "entropy": ev.get("entropy"),
            "mean_err_m": err_of(mean_xyy),
            "map_err_m": err_of(map_xyy),
            "mode_err_m": err_of(mode_xyy),
            "dur_ms": ev.get("dur_ms"),
        })

    # Timing summary by stream
    timing_summary: Dict[str, Dict] = {}
    by_stream: Dict[str, List[float]] = {}
    for tr in timings:
        if tr.get("sim_age_ms") is not None:
            by_stream.setdefault(tr["stream"], []).append(tr["sim_age_ms"])
    for st, vals in by_stream.items():
        a = np.array(vals)
        timing_summary[st] = {
            "n": len(a),
            "min_ms": float(np.min(a)),
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(np.max(a)),
            "mean_ms": float(np.mean(a)),
        }

    # Optional LocalDEM vs global DEM analysis
    ldem_report = []
    if ldems and dem_path.exists():
        dem = load_global_dem(dem_path, flip_y=True)
        for snap in ldems[::max(1, len(ldems) // 40)]:
            gt = snap.get("gt_at_recv")
            fo = snap.get("filt_at_recv")
            mo = snap.get("map_odom_at_recv")
            if gt is None or fo is None:
                continue
            grid = np.array(snap["data"], dtype=np.float32).reshape((snap["height"], snap["width"]))
            # True map->odom transform implied by gt and filt_odom
            tyaw = wrap_rad(gt[5] - fo[2])
            ct, st_ = math.cos(tyaw), math.sin(tyaw)
            tx = gt[0] - (ct * fo[0] - st_ * fo[1])
            ty = gt[1] - (st_ * fo[0] + ct * fo[1])
            at_gt = eval_patch_pose(grid, snap["no_data_value"], snap["origin_x"], snap["origin_y"], snap["resolution"], dem, tx, ty, tyaw)
            at_cur = eval_patch_pose(grid, snap["no_data_value"], snap["origin_x"], snap["origin_y"], snap["resolution"], dem, mo[0], mo[1], mo[2]) if mo else None
            if at_gt is None:
                continue
            ldem_report.append({
                "sim_rel_s": snap["exp_rel_sim_ns"] * 1e-9 if snap.get("exp_rel_sim_ns") is not None else None,
                "gt_pitch_deg": math.degrees(gt[4]),
                "gt_roll_deg": math.degrees(gt[3]),
                "gt_z": gt[2],
                "gt_n_overlap": at_gt["n_overlap"],
                "gt_res_rms_m": at_gt["residual_rms_m"],
                "gt_ncc": at_gt["ncc"],
                "gt_score": at_gt["score"],
                "gt_zoff_m": at_gt["z_offset_m"],
                "local_std_m": at_gt["local_std_m"],
                "cur_res_rms_m": at_cur["residual_rms_m"] if at_cur else None,
                "cur_score": at_cur["score"] if at_cur else None,
            })

    # Plot pipeline diagnostic around peak map error
    imax = int(np.argmax(e_map_w))
    t_peak = float(t[imax])
    win_lo, win_hi = max(0.0, t_peak - 70.0), min(float(t[-1]), t_peak + 20.0)
    mask = (t >= win_lo) & (t <= win_hi)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    axes[0].plot(t[mask], e_map_w[mask], label="map (world-frame) error", lw=2)
    axes[0].plot(t[mask], e_filt[mask], label="filt_odom (spawn-aligned) error", lw=1.5)
    fsub = [fj for fj in fuser_jumps if fj["sim_rel_s"] is not None and win_lo <= fj["sim_rel_s"] <= win_hi]
    if fsub:
        axes[0].scatter([f["sim_rel_s"] for f in fsub], [f["corr_err_m"] for f in fsub], c="tab:green", s=36, label="TRN corr error", zorder=5)
        axes[0].scatter([f["sim_rel_s"] for f in fsub], [f["pred_err_m"] for f in fsub], c="tab:red", marker="x", s=44, label="IMU pred error", zorder=5)
        axes[0].scatter([f["sim_rel_s"] for f in fsub], [f["opt_err_m"] for f in fsub], c="tab:purple", marker="+", s=50, label="iSAM2 opt error", zorder=5)
    axes[0].set_ylabel("Horiz. Error (m)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f"{run_dir.name} — Earliest-Layer Error Decomposition Around Peak (t={t_peak:.1f}s)")

    if fsub:
        axes[1].stem([f["sim_rel_s"] for f in fsub], [f["imu_dt"] for f in fsub], basefmt=" ")
        axes[1].set_ylabel("IMU Preint dt (s)")
        axes[1].grid(True, alpha=0.3)
        axes[2].plot([f["sim_rel_s"] for f in fsub], [f["pred_vx"] for f in fsub], "o-", color="tab:red", label="pred_vx (m/s)")
        axes[2].plot([f["sim_rel_s"] for f in fsub], [f["opt_vx"] for f in fsub], "s-", color="tab:purple", label="opt_vx (m/s)")
        axes[2].set_ylabel("Velocity X (m/s)")
        axes[2].legend(loc="upper left", fontsize=8)
        axes[2].grid(True, alpha=0.3)
    axes[2].set_xlabel("Simulation Time (s)")
    fig.tight_layout()
    fig.savefig(out_dir / "pipeline_trace.png", dpi=150)
    plt.close(fig)

    report = {
        "run_dir": str(run_dir.name),
        "termination_reason": summary.get("termination_reason"),
        "actual_sim_s": summary.get("actual_sim_s"),
        "integrity": summary.get("integrity"),
        "filt_odom_spawn_aligned": stats(e_filt),
        "map_world_frame": stats(e_map_w),
        "map_spawn_aligned": stats(e_map_s),
        "filt_yaw_err_deg": {"mean": float(np.mean(ey_filt)), "std": float(np.std(ey_filt)), "max_abs": float(np.max(np.abs(ey_filt)))},
        "map_yaw_err_world_deg": {"mean": float(np.mean(ey_map_w)), "std": float(np.std(ey_map_w)), "max_abs": float(np.max(np.abs(ey_map_w)))},
        "top_fuser_jumps": sorted(fuser_jumps, key=lambda x: -max(x["opt_err_m"], x["pred_err_m"], x["corr_err_m"]))[:10],
        "eval_outcome_counts": {
            k: sum(1 for e in evals if e.get("outcome") == k)
            for k in sorted({e.get("outcome", "unknown") for e in evals})
        },
        "posterior_ablation_accepted": {},
        "timing_summary": timing_summary,
        "local_dem_vs_global_summary": {},
    }
    acc = [e for e in eval_rows if e["outcome"] == "accepted" and e["mean_err_m"] is not None]
    if acc:
        for col in ("mean_err_m", "map_err_m", "mode_err_m"):
            vals = np.array([e[col] for e in acc if e[col] is not None])
            report["posterior_ablation_accepted"][col] = stats(vals)
    all_post = [e for e in eval_rows if e["mean_err_m"] is not None]
    if all_post:
        report["posterior_ablation_all_evaluated"] = {
            col: stats(np.array([e[col] for e in all_post if e[col] is not None]))
            for col in ("mean_err_m", "map_err_m", "mode_err_m")
        }
    if ldem_report:
        gt_rms = np.array([x["gt_res_rms_m"] for x in ldem_report])
        gt_sc = np.array([x["gt_score"] for x in ldem_report])
        gt_z = np.array([x["gt_zoff_m"] for x in ldem_report])
        report["local_dem_vs_global_summary"] = {
            "n_snapshots_sampled": len(ldem_report),
            "gt_res_rms_m": stats(gt_rms),
            "gt_score": stats(gt_sc),
            "gt_zoff_m": {"min": float(gt_z.min()), "max": float(gt_z.max()), "mean": float(gt_z.mean()), "std": float(gt_z.std())},
        }
        with open(out_dir / "local_dem_residuals.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ldem_report[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(ldem_report)

    if fuser_jumps:
        with open(out_dir / "fuser_events.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fuser_jumps[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(fuser_jumps)
    if eval_rows:
        with open(out_dir / "eval_events.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(eval_rows)

    (out_dir / "diag_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dem", default="src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    analyze_run(Path(args.run_dir), Path(args.dem), Path(args.out_dir))


if __name__ == "__main__":
    main()
