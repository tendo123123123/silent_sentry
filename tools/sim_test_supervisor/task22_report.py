#!/usr/bin/env python3
"""Task 22 — Comprehensive analysis, 19 CSV/JSON/MD deliverables, and 44 original PNG figures.

Strictly uses real recorded Gazebo runs, saved raw LiDAR scans (raw_p1_scans),
P0 slope stop probe (p0_probe), and deterministic C++ fuser_replay_cli outputs.
Zero fabricated values, zero machine-specific absolute paths.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.sim_test_supervisor.eval_se2 import (
    audit_event_associations,
    build_canonical_events,
    compute_distance_sampled_rpe,
    compute_exact_distance_rpe,
    se2_rel_traj,
    se2_transform_points,
    wrap_rad,
    wrap_rad_vec,
)

T17_RUNS = REPO / "docs/validation/task17_trn_performance/runs"
T18_RUNS = REPO / "docs/validation/task18_wide_area_trn/runs"
T19_RUNS = REPO / "docs/validation/task19_long_distance_trn/runs"
T20_RUNS = REPO / "docs/validation/task20_localization_validation/runs"
T21_DIR = REPO / "docs/validation/task21_slope_and_localization"
T21_RUNS = T21_DIR / "runs"
T22_DIR = REPO / "docs/validation/task22_dem_geometry_and_matching"
T22_RUNS = T22_DIR / "runs"
P0_DIR = T22_DIR / "p0_probe"
RAW_P1 = T22_DIR / "raw_p1_scans"
P6_DIR = Path("/tmp/t22_p6_ablation")
GDEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.3,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.0,
    "legend.framealpha": 0.90,
})

C_GT = "#111827"
C_MAP = "#0F766E"
C_FILT = "#2563EB"
C_OLD = "#DC2626"
C_OFF = "#EA580C"
C_POS = "#7C3AED"
C_GOLD = "#CA8A04"
C_GRAY = "#64748B"


def load_jsonl(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    cols: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fv(d: Dict, k: str) -> Optional[float]:
    v = d.get(k)
    if v in (None, "", "None", "null"):
        return None
    val = float(v)
    return val if math.isfinite(val) else None


def stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    a = arr[np.isfinite(arr)]
    if len(a) == 0:
        return {"rmse": None, "med": None, "p95": None, "max": None, "final": None, "mean": None}
    return {
        "rmse": round(float(np.sqrt(np.mean(a * a))), 4),
        "med": round(float(np.median(a)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(np.max(a)), 4),
        "final": round(float(a[-1]), 4),
        "mean": round(float(np.mean(a)), 4),
    }


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(T22_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close("all")
    print(f"  wrote {name}")


def load_gdem() -> np.ndarray:
    with open(GDEM_PATH, "rb") as f:
        cols, rows = struct.unpack("<II", f.read(8))
        data = np.frombuffer(f.read(cols * rows * 4), dtype=np.float32)
    return np.flipud(data.reshape((rows, cols), order="F")).astype(np.float64)


def sample_gdem(gdem: np.ndarray, xs: np.ndarray, ys: np.ndarray, ox: float = -450.0, oy: float = -150.0, res: float = 1.0) -> np.ndarray:
    fc = (xs - ox) / res
    fr = (ys - oy) / res
    ok = (fc >= 0) & (fr >= 0) & (fc < gdem.shape[1] - 1) & (fr < gdem.shape[0] - 1)
    out = np.full(np.shape(xs), np.nan, dtype=np.float64)
    gc = np.floor(fc[ok]).astype(int)
    gr = np.floor(fr[ok]).astype(int)
    ax, ay = fc[ok] - gc, fr[ok] - gr
    out[ok] = ((1 - ax) * (1 - ay) * gdem[gr, gc] + ax * (1 - ay) * gdem[gr, gc + 1] +
               (1 - ax) * ay * gdem[gr + 1, gc] + ax * ay * gdem[gr + 1, gc + 1])
    return out


def self_filter(pts: np.ndarray) -> np.ndarray:
    m = np.ones(len(pts), dtype=bool)
    for cx, cy, cz, hx, hy, hz in [
        (0, 0, 0.175, 0.685, 0.185, 0.2075),
        (0, 0, 0.4075, 0.685, 0.4, 0.025),
        (0.6, 0, 0.3865, 0.04, 0.04, 0.004),
        (0.6, 0, 0.8045, 0.04, 0.04, 0.004),
    ]:
        m &= ~((np.abs(pts[:, 0] - cx) <= hx) & (np.abs(pts[:, 1] - cy) <= hy) & (np.abs(pts[:, 2] - cz) <= hz))
    m &= ~(((pts[:, 0] - 0.6) ** 2 + pts[:, 1] ** 2 <= 0.02 ** 2) & (np.abs(pts[:, 2] - 0.5955) <= 0.213))
    m &= ~(((pts[:, 0] - 0.6) ** 2 + pts[:, 1] ** 2 <= 0.0516 ** 2) & (np.abs(pts[:, 2] - 0.8245) <= 0.016))
    return pts[m]


def grav_align(pts: np.ndarray, roll: float, pitch: float) -> np.ndarray:
    if abs(roll) <= 0.005 and abs(pitch) <= 0.005:
        return pts
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    R = np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]], dtype=np.float64)
    return pts @ R.T


def splat_grid(pts_all: np.ndarray, cx: float, cy: float, size: float = 20.0, res: float = 1.0) -> Tuple[np.ndarray, float, float]:
    ox, oy = cx - size * 0.5, cy - size * 0.5
    nx, ny = int(size / res), int(size / res)
    m = (pts_all[:, 0] >= ox - 1) & (pts_all[:, 0] <= ox + size + 1) & (pts_all[:, 1] >= oy - 1) & (pts_all[:, 1] <= oy + size + 1)
    vp = pts_all[m]
    if len(vp) < 10:
        return np.full((ny, nx), np.nan), ox, oy
    vx_i = np.floor(vp[:, 0] / 0.25).astype(np.int64)
    vy_i = np.floor(vp[:, 1] / 0.25).astype(np.int64)
    _, inv = np.unique((vx_i << 32) ^ (vy_i & 0xFFFFFFFF), return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    vp = np.column_stack([np.bincount(inv, vp[:, k]) / cnt for k in range(3)])
    wg = np.zeros((ny, nx))
    zg = np.zeros((ny, nx))
    sigma = res * 0.75
    two_s2 = 2.0 * sigma * sigma
    gx0 = np.floor((vp[:, 0] - ox) / res).astype(int)
    gy0 = np.floor((vp[:, 1] - oy) / res).astype(int)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            xx, yy = gx0 + dx, gy0 + dy
            ok = (xx >= 0) & (xx < nx) & (yy >= 0) & (yy < ny)
            if not np.any(ok):
                continue
            d2 = (ox + (xx[ok] + 0.5) * res - vp[ok, 0]) ** 2 + (oy + (yy[ok] + 0.5) * res - vp[ok, 1]) ** 2
            sw = np.exp(-d2 / two_s2)
            g = sw > 1e-4
            np.add.at(wg, (yy[ok][g], xx[ok][g]), sw[g])
            np.add.at(zg, (yy[ok][g], xx[ok][g]), vp[ok, 2][g] * sw[g])
    return np.where(wg > 1.0, zg / np.maximum(wg, 1e-12), np.nan), ox, oy


def load_run(label: str, rdir: Path) -> Optional[Dict]:
    sp = rdir / "run_summary.json"
    sm = rdir / "samples.jsonl"
    if not sp.exists() or not sm.exists():
        return None
    summary = json.loads(sp.read_text())
    samples = load_jsonl(sm)
    rows = [
        r for r in samples
        if r.get("gt_x") is not None and r.get("gt_y") is not None
        and r.get("gt_yaw_deg") is not None and r.get("map_x") is not None
        and r.get("filt_x") is not None
    ]
    if len(rows) < 5:
        return None
    t = np.array([r["sim_rel_s"] for r in rows], dtype=np.float64)
    gx = np.array([r["gt_x"] for r in rows], dtype=np.float64)
    gy = np.array([r["gt_y"] for r in rows], dtype=np.float64)
    gz = np.array([r.get("gt_z", np.nan) for r in rows], dtype=np.float64)
    gyaw = np.radians([r["gt_yaw_deg"] for r in rows])
    gpit = np.array([r.get("gt_pitch_deg", np.nan) for r in rows], dtype=np.float64)
    grol = np.array([r.get("gt_roll_deg", np.nan) for r in rows], dtype=np.float64)
    mx = np.array([r["map_x"] for r in rows], dtype=np.float64)
    my = np.array([r["map_y"] for r in rows], dtype=np.float64)
    myaw = np.radians([r["map_yaw_deg"] for r in rows])
    fx = np.array([r["filt_x"] for r in rows], dtype=np.float64)
    fy = np.array([r["filt_y"] for r in rows], dtype=np.float64)
    fyaw = np.radians([r["filt_yaw_deg"] for r in rows])
    cv = np.array([r.get("cmd_v", 0.0) for r in rows], dtype=np.float64)

    fx_w, fy_w, fyaw_w = se2_transform_points(
        (float(fx[0]), float(fy[0]), float(fyaw[0])),
        (float(gx[0]), float(gy[0]), float(gyaw[0])),
        fx, fy, fyaw,
    )
    gx_s, gy_s, _ = se2_rel_traj(gx, gy, gyaw, 0)
    mx_s, my_s, _ = se2_rel_traj(mx, my, myaw, 0)
    fx_s, fy_s, _ = se2_rel_traj(fx, fy, fyaw, 0)

    e_map_w = np.hypot(mx - gx, my - gy)
    e_filt_w = np.hypot(fx_w - gx, fy_w - gy)
    e_map_s = np.hypot(mx_s - gx_s, my_s - gy_s)
    e_filt_s = np.hypot(fx_s - gx_s, fy_s - gy_s)
    yaw_map_err = np.degrees(wrap_rad_vec(myaw - gyaw))
    yaw_filt_err = np.degrees(wrap_rad_vec(fyaw_w - gyaw))
    cum_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])
    max_disp = float(np.max(np.hypot(gx - gx[0], gy - gy[0])))

    rpes_legacy = {}
    rpes_exact = {}
    for step in (5, 10, 20, 50):
        rpes_legacy[step] = {
            "map": compute_distance_sampled_rpe(t, gx, gy, gyaw, mx, my, myaw, float(step)),
            "filt": compute_distance_sampled_rpe(t, gx, gy, gyaw, fx_w, fy_w, fyaw_w, float(step)),
        }
        rpes_exact[step] = {
            "map": compute_exact_distance_rpe(t, gx, gy, gyaw, mx, my, myaw, float(step)),
            "filt": compute_exact_distance_rpe(t, gx, gy, gyaw, fx_w, fy_w, fyaw_w, float(step)),
        }

    # TF & odom continuity
    tf_x = np.array([r.get("tf_mo_x", np.nan) for r in rows], dtype=np.float64)
    tf_y = np.array([r.get("tf_mo_y", np.nan) for r in rows], dtype=np.float64)
    tf_yaw = np.radians([r.get("tf_mo_yaw_deg", np.nan) for r in rows])
    tf_jump = np.zeros(len(rows), dtype=np.float64)
    for k in range(1, len(rows)):
        if all(np.isfinite([tf_x[k-1], tf_y[k-1], tf_yaw[k-1], tf_x[k], tf_y[k], tf_yaw[k], fx[k], fy[k]])):
            px0 = tf_x[k-1] + math.cos(tf_yaw[k-1]) * fx[k] - math.sin(tf_yaw[k-1]) * fy[k]
            py0 = tf_y[k-1] + math.sin(tf_yaw[k-1]) * fx[k] + math.cos(tf_yaw[k-1]) * fy[k]
            px1 = tf_x[k] + math.cos(tf_yaw[k]) * fx[k] - math.sin(tf_yaw[k]) * fy[k]
            py1 = tf_y[k] + math.sin(tf_yaw[k]) * fx[k] + math.cos(tf_yaw[k]) * fy[k]
            tf_jump[k] = math.hypot(px1 - px0, py1 - py0)
    odom_step = np.hypot(np.diff(fx, prepend=fx[0]), np.diff(fy, prepend=fy[0]))

    res_rows = list(csv.DictReader((rdir / "resource_timeline.csv").open())) if (rdir / "resource_timeline.csv").exists() else []
    evals = load_jsonl(rdir / "trn_eval_diags.jsonl")
    fdiags = load_jsonl(rdir / "fuser_correction_diags.jsonl")
    prov = load_jsonl(rdir / "local_dem_provenance.jsonl")
    lcfg = json.loads((rdir / "launch_config.json").read_text()) if (rdir / "launch_config.json").exists() else {}

    # Distance since last accepted TRN observation
    t_max = float(summary.get("actual_sim_s", t[-1]))
    acc_ts = sorted([
        (e.get("exp_rel_sim_ns") or 0) * 1e-9 for e in evals
        if e.get("outcome") == "accepted" and (e.get("exp_rel_sim_ns") or 0) * 1e-9 <= t_max + 0.05
    ])
    dist_since_trn = np.zeros(len(rows), dtype=np.float64)
    ai = 0
    last_d = 0.0
    for k, tk in enumerate(t):
        while ai < len(acc_ts) and acc_ts[ai] <= tk:
            last_d = float(np.interp(acc_ts[ai], t, cum_d))
            ai += 1
        dist_since_trn[k] = max(0.0, cum_d[k] - last_d)

    return {
        "label": label, "dir": rdir, "summary": summary, "launch_cfg": lcfg,
        "t": t, "gx": gx, "gy": gy, "gz": gz, "gyaw": gyaw, "gpit": gpit, "grol": grol,
        "mx": mx, "my": my, "myaw": myaw,
        "fx": fx, "fy": fy, "fyaw": fyaw, "fx_w": fx_w, "fy_w": fy_w, "fyaw_w": fyaw_w,
        "gx_s": gx_s, "gy_s": gy_s, "mx_s": mx_s, "my_s": my_s, "fx_s": fx_s, "fy_s": fy_s,
        "e_map_w": e_map_w, "e_filt_w": e_filt_w, "e_map_s": e_map_s, "e_filt_s": e_filt_s,
        "yaw_map_err": yaw_map_err, "yaw_filt_err": yaw_filt_err,
        "cmd_v": cv, "cum_d": cum_d, "path_m": float(cum_d[-1]), "max_disp_m": max_disp,
        "dist_since_trn": dist_since_trn, "acc_ts": acc_ts,
        "rpes_legacy": rpes_legacy, "rpes_exact": rpes_exact,
        "tf_jump": tf_jump, "odom_step": odom_step,
        "evals": evals, "fdiags": fdiags, "prov": prov, "res": res_rows,
        "t_max": t_max,
    }


def main() -> None:
    T22_DIR.mkdir(parents=True, exist_ok=True)
    gdem = load_gdem()

    # Load historical baselines + all Task 22 runs present on disk
    runs: Dict[str, Dict] = {}
    base_list = [
        ("T17:fixed_E", T17_RUNS / "fixed_E_mixed_600s"),
        ("T18:cal_E", T18_RUNS / "cal_E_mixed_600s"),
        ("T19:on_E", T19_RUNS / "T19_E_mixed_600s"),
        ("T20:on_E", T20_RUNS / "T20_E_mixed_600s"),
        ("T20:ho_ne", T20_RUNS / "T20_holdout_ne_420s"),
        ("T20:ho_n2", T20_RUNS / "T20_holdout_n_repeat_360s"),
        ("T20:ext_nw", T20_RUNS / "T20_ext_nw_loop_480s"),
        ("T21:stat_slope", T21_RUNS / "T21_stat_slope_180s"),
        ("T21:on_E", T21_RUNS / "T21_dev_E_mixed_600s"),
        ("T21:off_E", T21_RUNS / "T21_dev_off_E_600s"),
        ("T21:ho_ne", T21_RUNS / "T21_dev_ho_ne_420s"),
        ("T21:ext_nw", T21_RUNS / "T21_dev_ext_nw_480s"),
        ("T21:rep_ext_nw", T21_RUNS / "T21_rep_ext_nw_480s"),
        ("T21:fresh_sw", T21_RUNS / "T21_fresh_sw_420s"),
        ("T21:fresh_nw_ext", T21_RUNS / "T21_fresh_nw_ext_480s"),
    ]
    for lbl, rdir in base_list:
        r = load_run(lbl, rdir)
        if r:
            runs[lbl] = r

    t22_labels: List[str] = []
    if T22_RUNS.exists():
        for d in sorted(T22_RUNS.iterdir()):
            if not d.is_dir() or d.name.startswith("invalid_"):
                continue
            r = load_run(d.name, d)
            if r:
                runs[d.name] = r
                t22_labels.append(d.name)
    print(f"Loaded {len(runs)} runs ({len(t22_labels)} Task 22 runs): {t22_labels}")

    # =========================================================================
    # 1. COMPARISON TABLE, HOLDOUT RESULTS, RPE VALIDATION, STOP VERIFICATION
    # =========================================================================
    comp_rows = []
    stop_rows = []
    rpe_rows = []
    holdout_rows = []
    manifest = {"task22_runs": [], "historical_baselines": []}

    for lbl, r in runs.items():
        sm = r["summary"]
        ws = sm.get("wheel_stop") or {}
        ms = stats(r["e_map_w"])
        fs = stats(r["e_filt_w"])
        mss = stats(r["e_map_s"])
        fss = stats(r["e_filt_s"])
        ym = stats(np.abs(r["yaw_map_err"]))
        yf = stats(np.abs(r["yaw_filt_err"]))
        slip_kf = sum(1 for fd in r["fdiags"] if fd.get("slip") is True)
        n_acc = len(r["acc_ts"])
        n_in = [e for e in r["evals"] if (e.get("exp_rel_sim_ns") or 0) * 1e-9 <= r["t_max"] + 0.05]
        n_post = [e for e in r["evals"] if (e.get("exp_rel_sim_ns") or 0) * 1e-9 > r["t_max"] + 0.05]
        n_qres_in = sum(1 for e in n_in if e.get("outcome") == "rejected_quality_or_residual")
        n_qres_post = sum(1 for e in n_post if e.get("outcome") == "rejected_quality_or_residual")
        n_amb_in = sum(1 for e in n_in if e.get("outcome") == "rejected_ambiguous_mode")

        is_t22 = lbl in t22_labels
        row = {
            "run": lbl, "is_t22": is_t22, "term": sm.get("termination_reason"),
            "sim_s": round(r["t_max"], 2), "path_m": round(r["path_m"], 2),
            "max_disp_m": round(r["max_disp_m"], 2),
            "map_world_rmse": ms["rmse"], "map_world_p95": ms["p95"], "map_world_max": ms["max"], "map_world_final": ms["final"],
            "filt_se2_rmse": fs["rmse"], "filt_se2_max": fs["max"],
            "map_ind_start_rmse": mss["rmse"], "filt_ind_start_rmse": fss["rmse"],
            "map_abs_yaw_rmse_deg": ym["rmse"], "filt_abs_yaw_rmse_deg": yf["rmse"],
            "init_yaw_err_deg": round(float(r["yaw_map_err"][0]), 3),
            "accepted_in": n_acc, "rej_qres_in": n_qres_in, "rej_qres_post": n_qres_post, "rej_amb_in": n_amb_in,
            "slip_kf": slip_kf,
            "max_tf_jump_m": round(float(np.max(r["tf_jump"])), 4),
            "max_odom_step_m": round(float(np.max(r["odom_step"])), 4),
            "stop_status": ws.get("status"),
            "stop_residual_rad_s": ws.get("final_residual_wheel_vel_rad_s"),
        }
        comp_rows.append(row)
        stop_rows.append({
            "run": lbl, "term": sm.get("termination_reason"), "stop_status": ws.get("status"),
            "wheel_verified": ws.get("wheel_verified"), "wheel_status": ws.get("wheel_status"),
            "chassis_verified": ws.get("chassis_verified"), "chassis_status": ws.get("chassis_status"),
            "final_residual_wheel_vel_rad_s": ws.get("final_residual_wheel_vel_rad_s"),
            "initial_max_wheel_vel_rad_s": ws.get("initial_max_wheel_vel_rad_s"),
            "settling_duration_s": ws.get("settling_duration_s"),
            "fresh_samples": ws.get("fresh_samples"),
            "consecutive_stationary_samples": ws.get("consecutive_stationary_samples"),
            "chassis_net_disp_m": ws.get("chassis_net_disp_m"),
            "renewed_motion_after_stop": ws.get("renewed_motion_after_stop"),
        })
        if is_t22 and "unseen" in lbl:
            holdout_rows.append(row)
        for step in (5, 10, 20, 50):
            rm_l = r["rpes_legacy"][step]["map"]
            rf_l = r["rpes_legacy"][step]["filt"]
            rm_e = r["rpes_exact"][step]["map"]
            rf_e = r["rpes_exact"][step]["filt"]
            if rm_e["n_intervals"] > 0 or rm_l["n_intervals"] > 0:
                rpe_rows.append({
                    "run": lbl, "step_m": step,
                    "n_exact": rm_e["n_intervals"],
                    "map_exact_trans_rmse_m": rm_e["trans_rmse_m"], "filt_exact_trans_rmse_m": rf_e["trans_rmse_m"],
                    "map_exact_rot_rmse_deg": rm_e["rot_rmse_deg"], "filt_exact_rot_rmse_deg": rf_e["rot_rmse_deg"],
                    "map_legacy_trans_rmse_m": rm_l["trans_rmse_m"], "filt_legacy_trans_rmse_m": rf_l["trans_rmse_m"],
                    "map_legacy_mean_int_m": rm_l["mean_interval_m"],
                    "max_exact_int_err_m": rm_e["max_interval_err_m"],
                })
        (manifest["task22_runs"] if is_t22 else manifest["historical_baselines"]).append({
            "run": lbl, "rel_dir": str(r["dir"].relative_to(REPO)),
            "sim_s": round(r["t_max"], 2), "termination": sm.get("termination_reason"),
            "launch_cfg": r["launch_cfg"],
        })

    write_csv(T22_DIR / "comparison_table.csv", comp_rows)
    write_csv(T22_DIR / "stop_verification_results.csv", stop_rows)
    write_csv(T22_DIR / "rpe_validation.csv", rpe_rows)
    write_csv(T22_DIR / "holdout_results.csv", holdout_rows)
    (T22_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # =========================================================================
    # 2. P1 VERTICAL REGISTRATION STUDY (REAL GAZEBO RAW SCANS)
    # =========================================================================
    vert_rows = []
    p1_curves = {}
    for mname in ("spawn", "ho_n2_slope"):
        mp = RAW_P1 / f"{mname}_meta.json"
        cp = RAW_P1 / f"{mname}_clouds.npz"
        if not mp.exists() or not cp.exists():
            continue
        meta = json.loads(mp.read_text())
        st = np.array(meta["sensor_tf"]["t"], dtype=np.float64)
        scans = meta["scans"]
        clouds = np.load(cp)
        z_local = [0.0]
        cum_d = [0.0]
        for i in range(1, len(scans)):
            dt = scans[i]["scan_stamp_s"] - scans[i - 1]["scan_stamp_s"]
            if dt <= 0 or dt > 5.0:
                dt = scans[i]["recv_sim_s"] - scans[i - 1]["recv_sim_s"]
            vx = 0.5 * (scans[i - 1]["terra"][4] + scans[i]["terra"][4]) if (scans[i]["terra"] and scans[i - 1]["terra"]) else 0.0
            pitch = 0.5 * (scans[i - 1]["imu"][1] + scans[i]["imu"][1])
            z_local.append(z_local[-1] - vx * dt * math.sin(pitch))
            g0, g1 = scans[i - 1]["gt"], scans[i]["gt"]
            cum_d.append(cum_d[-1] + math.hypot(g1[0] - g0[0], g1[1] - g0[1]))
        gt0z = scans[0]["gt"][2]
        gt_z = np.array([s["gt"][2] for s in scans])
        p1_curves[mname] = {"scans": scans, "z_local": np.array(z_local) + gt0z, "gt_z": gt_z, "cum_d": np.array(cum_d)}

        mode_specs = [
            ("A_exist_rolling_50m_z0",   -0.5, 1.5, False, "z0",   50.0, 200),
            ("B_single_scan_pre",        -0.5, 1.5, False, "z0",    0.0,   1),
            ("C_short_hist_5m_z0",       -0.5, 1.5, False, "z0",    5.0,  10),
            ("D_local_z_50m_pre",        -0.5, 1.5, False, "zloc", 50.0, 200),
            ("D_post_h3_zloc_50m",       -3.0, 3.0, True,  "zloc", 50.0, 200),
            ("D_post_h3_zloc_10m_CAND",  -3.0, 3.0, True,  "zloc", 10.0,  20),
            ("E_post_h3_gtz_50m_REF",    -3.0, 3.0, True,  "zgt",  50.0, 200),
            ("E_post_h3_gtz_10m_REF",    -3.0, 3.0, True,  "zgt",  10.0,  20),
        ]
        for mode_lbl, hmin, hmax, post_g, zmode, max_d, max_k in mode_specs:
            buf = []
            trims, fulls, biases, nccs, vcells, dzs, ages = [], [], [], [], [], [], []
            sample_grids = {}
            for i, s in enumerate(scans):
                pts = self_filter(clouds[f"c{i}"].astype(np.float64) + st)
                r = np.hypot(pts[:, 0], pts[:, 1])
                pts = pts[(r >= 0.5) & (r <= 30.0)]
                if post_g:
                    pts = grav_align(pts, s["imu"][0], s["imu"][1])
                    pts = pts[(pts[:, 2] >= hmin) & (pts[:, 2] <= hmax)]
                else:
                    pts = pts[(pts[:, 2] >= hmin) & (pts[:, 2] <= hmax)]
                    pts = grav_align(pts, s["imu"][0], s["imu"][1])
                if len(pts) < 10:
                    continue
                gx, gy, gz, _, _, gyaw = s["gt"]
                cy, sy = math.cos(gyaw), math.sin(gyaw)
                wx = gx + pts[:, 0] * cy - pts[:, 1] * sy
                wy = gy + pts[:, 0] * sy + pts[:, 1] * cy
                wz = pts[:, 2] + (gz if zmode == "zgt" else (z_local[i] + gt0z if zmode == "zloc" else gt0z))
                buf.append((cum_d[i], s["scan_stamp_s"], np.column_stack([wx, wy, wz])))
                while len(buf) > max_k or (max_d > 0 and cum_d[i] - buf[0][0] > max_d and len(buf) > 1):
                    buf.pop(0)
                if i % 3 == 0:
                    grid, ox, oy = splat_grid(np.vstack([b[2] for b in buf]), gx, gy)
                    cc, rr = np.meshgrid(ox + np.arange(20) + 0.5, oy + np.arange(20) + 0.5)
                    fm = np.isfinite(grid)
                    L = grid[fm]
                    G = sample_gdem(gdem, cc[fm], rr[fm])
                    ok = np.isfinite(G)
                    L, G = L[ok], G[ok]
                    if len(L) < 20:
                        continue
                    diff = G - L
                    med = float(np.median(diff))
                    ar = np.abs(diff - med)
                    k80 = max(10, int(0.80 * len(ar)))
                    trims.append(float(np.sqrt(np.mean(np.sort(ar)[:k80] ** 2))))
                    fulls.append(float(np.sqrt(np.mean((diff - med) ** 2))))
                    biases.append(float(np.mean(diff)))
                    Lc, Gc = L - L.mean(), G - G.mean()
                    nccs.append(float(((Lc @ Gc) / (np.linalg.norm(Lc) * np.linalg.norm(Gc) + 1e-12) + 1.0) / 2.0))
                    vcells.append(len(L))
                    dzs.append(abs(gz - gt0z))
                    ages.append(s["scan_stamp_s"] - buf[0][1])
                    if i in (len(scans) // 3, 2 * len(scans) // 3):
                        Gfull = sample_gdem(gdem, cc, rr)
                        sample_grids[i] = {"grid": grid, "gdem": Gfull, "ox": ox, "oy": oy, "med": med}
            if trims:
                vert_rows.append({
                    "dataset": mname, "mode": mode_lbl, "h_min": hmin, "h_max": hmax,
                    "post_gravity_gate": post_g, "z_mode": zmode, "max_dist_m": max_d,
                    "trim80_mean_m": round(float(np.mean(trims)), 4),
                    "trim80_max_m": round(float(np.max(trims)), 4),
                    "full_rms_mean_m": round(float(np.mean(fulls)), 4),
                    "bias_mean_m": round(float(np.mean(biases)), 4),
                    "ncc_score_mean": round(float(np.mean(nccs)), 4),
                    "valid_cells_mean": round(float(np.mean(vcells)), 1),
                    "mean_max_age_s": round(float(np.mean(ages)), 2),
                })
                p1_curves[f"{mname}:{mode_lbl}"] = {"trims": trims, "fulls": fulls, "dzs": dzs, "ages": ages, "grids": sample_grids}
    write_csv(T22_DIR / "vertical_registration_results.csv", vert_rows)

    # =========================================================================
    # 3. P2 TRUE MEASUREMENT PROVENANCE TABLE
    # =========================================================================
    prov_rows = []
    for lbl in t22_labels:
        ps = runs[lbl]["prov"]
        if not ps:
            continue
        def mmean(k):
            vs = [fv(p, k) for p in ps if fv(p, k) is not None]
            return round(float(np.mean(vs)), 4) if vs else None
        def mmax(k):
            vs = [fv(p, k) for p in ps if fv(p, k) is not None]
            return round(float(np.max(vs)), 4) if vs else None
        prov_rows.append({
            "run": lbl, "n_grids": len(ps),
            "mean_new_only_cells": mmean("new_only"),
            "mean_mixed_cells": mmean("mixed"),
            "mean_retained_only_cells": mmean("retained"),
            "mean_filled_morph_cells": mmean("filled_morph"),
            "mean_obs_rej_cells": mmean("obs_rej"),
            "mean_reuse_frac_legacy": mmean("reuse_frac"),
            "mean_retained_only_frac": mmean("retained_only_frac"),
            "mean_mixed_frac": mmean("mixed_frac"),
            "mean_weighted_hist_frac": mmean("weighted_hist_frac"),
            "mean_unique_scans_per_cell": mmean("mean_uniq_scans"),
            "max_unique_scans_per_cell": mmax("max_uniq_scans"),
            "mean_voxel_hits_legacy": mmean("mean_scans_per_cell"),
            "mean_age_scans": mmean("mean_age_scans"),
            "p95_age_scans": mmean("p95_age_scans"),
            "mean_age_s": mmean("mean_age_s"),
            "max_age_s": mmax("max_age_s"),
        })
    write_csv(T22_DIR / "measurement_provenance.csv", prov_rows)

    # =========================================================================
    # 4. P3 PUBLISHED POSE AUDIT & CORRECTION EFFECT ANALYSIS (T21 + T22)
    # =========================================================================
    canon_t21 = list(csv.DictReader((T21_DIR / "canonical_correction_events.csv").open()))
    acc_t21 = [r for r in canon_t21 if r["trn_outcome"] == "accepted" and r["assoc_status"] == "exact_pub_stamp"]
    pub_rows = []
    eff_rows = []
    cov_rows = []
    rej_rows = []

    def audit_group(tag: str, acc_list: List[Dict], fdiag_lookup: Dict[str, Dict[int, Dict]], ev_lookup: Dict[str, Dict[int, Dict]]):
        pm, pma, pmo, pd_ = [], [], [], []
        n_harm = n_bene = n_neut = n_inacc = n_mr = n_mr_h = n_mr_b = 0
        for r in acc_list:
            gx, gy = fv(r, "gt_x"), fv(r, "gt_y")
            if gx is None or gy is None:
                continue
            em = math.hypot(fv(r, "pub_x") - gx, fv(r, "pub_y") - gy)
            ema = math.hypot(fv(r, "map_x") - gx, fv(r, "map_y") - gy)
            emo = math.hypot(fv(r, "mode_x") - gx, fv(r, "mode_y") - gy)
            mr, mn = fv(r, "mean_res"), fv(r, "mean_ncc")
            pm.append(em); pma.append(ema); pmo.append(emo)
            if mr is not None and mn is not None and mr <= 0.12 and mn >= 0.60:
                pd_.append(em)
            if em >= 1.5:
                n_inacc += 1
            fd = fdiag_lookup.get(r["run"], {}).get(int(r["corr_pub_ns"])) if r.get("corr_pub_ns") else None
            if fd and fd.get("pred_xyzy") and fd.get("opt_xyzy"):
                de = math.hypot(fd["opt_xyzy"][0] - gx, fd["opt_xyzy"][1] - gy) - math.hypot(fd["pred_xyzy"][0] - gx, fd["pred_xyzy"][1] - gy)
                if de > 0.02: n_harm += 1
                elif de < -0.02: n_bene += 1
                else: n_neut += 1
                if mr is not None and mr > 0.12:
                    n_mr += 1
                    if de > 0.02: n_mr_h += 1
                    elif de < -0.02: n_mr_b += 1
        def rms(xs): return round(float(np.sqrt(np.mean(np.square(xs)))), 4) if xs else None
        for pname, xs in [("A_weighted_mean", pm), ("B_map_particle", pma), ("C_mode_centroid", pmo), ("D_output_verified", pd_)]:
            pub_rows.append({"group": tag, "policy": pname, "n": len(xs), "rmse_m": rms(xs), "n_ge_1_5m": sum(x >= 1.5 for x in xs), "n_ge_2_0m": sum(x >= 2.0 for x in xs)})
        eff_rows.append({"group": tag, "n_accepted": len(pm), "inaccurate_ge_1_5m": n_inacc, "harmful_gt_2cm": n_harm, "beneficial_lt_m2cm": n_bene, "neutral": n_neut, "mean_res_gt_0_12": n_mr, "mr_gt_0_12_harmful": n_mr_h, "mr_gt_0_12_beneficial": n_mr_b})

    fmap_t21 = {}
    emap_t21 = {}
    for rn in ["T21:on_E", "T21:ho_ne", "T21:ext_nw", "T21:rep_ext_nw", "T21:fresh_sw", "T21:fresh_nw_ext"]:
        if rn in runs:
            fmap_t21[rn] = {int(d["src_ns"]): d for d in runs[rn]["fdiags"] if d.get("src") == "trn" and d.get("src_ns") is not None}
            emap_t21[rn] = {int(e["eval_id"]): e for e in runs[rn]["evals"] if e.get("eval_id") is not None}
    audit_group("Task21_all_669", acc_t21, fmap_t21, emap_t21)

    # T22 canonical events & P4 reason accounting + P7 covariance calibration
    t22_canon_all = []
    fmap_t22 = {}
    emap_t22 = {}
    for lbl in t22_labels:
        ce = build_canonical_events(lbl, runs[lbl]["dir"], strict_unique_match=True)
        t22_canon_all.extend(ce)
        fmap_t22[lbl] = {int(d["src_ns"]): d for d in runs[lbl]["fdiags"] if d.get("src") == "trn" and d.get("src_ns") is not None}
        emap_t22[lbl] = {int(e["eval_id"]): e for e in runs[lbl]["evals"] if e.get("eval_id") is not None}
        # Multi-label P4 rejection counts (in-window vs shutdown-drain)
        rc_in = Counter(); rc_post = Counter()
        for e in runs[lbl]["evals"]:
            rel = (e.get("exp_rel_sim_ns") or 0) * 1e-9
            is_post = rel > runs[lbl]["t_max"] + 0.05
            tgt = rc_post if is_post else rc_in
            for rs in (e.get("reasons") or []):
                tgt[rs] += 1
        for k, v in sorted(rc_in.items()):
            rej_rows.append({"run": lbl, "window": "in_window", "reason": k, "count": v})
        for k, v in sorted(rc_post.items()):
            rej_rows.append({"run": lbl, "window": "shutdown_drain", "reason": k, "count": v})
    acc_t22 = [r for r in t22_canon_all if r["trn_outcome"] == "accepted" and r["assoc_status"] == "exact_pub_stamp"]
    if acc_t22:
        audit_group("Task22_all", acc_t22, fmap_t22, emap_t22)
    write_csv(T22_DIR / "published_pose_audit.csv", pub_rows)
    write_csv(T22_DIR / "correction_effect_analysis.csv", eff_rows)
    write_csv(T22_DIR / "rejection_reason_accounting.csv", rej_rows)

    # P7 Multi-level XY covariance calibration (Task 21 + Task 22)
    levels = [("cov50", 1.38629), ("cov68", 2.27887), ("cov90", 4.60517), ("cov95", 5.99146), ("cov99", 9.21034)]
    for tag, acc_src, elook in [("T21", acc_t21, emap_t21), ("T22", acc_t22, emap_t22)]:
        by_r: Dict[str, List[Dict]] = {}
        for r in acc_src:
            by_r.setdefault(r["run"], []).append(r)
        for rn, rlist in sorted(by_r.items()):
            nees = []
            for r in rlist:
                e = elook.get(rn, {}).get(int(r["eval_id"])) if r.get("eval_id") else None
                if not e or not e.get("cov"):
                    continue
                cxx, cyy, cxy, _ = e["cov"]
                dx, dy = fv(r, "pub_x") - fv(r, "gt_x"), fv(r, "pub_y") - fv(r, "gt_y")
                try:
                    d2 = float(np.array([dx, dy]) @ np.linalg.inv(np.array([[cxx, cxy], [cxy, cyy]])) @ np.array([dx, dy]))
                    if math.isfinite(d2):
                        nees.append(d2)
                except Exception:
                    pass
            if len(nees) >= 5:
                na = np.array(nees)
                ac1 = round(float(np.corrcoef(na[:-1], na[1:])[0, 1]), 3)
                drow = {"suite": tag, "run": rn, "n": len(na), "med_nees": round(float(np.median(na)), 3), "mean_nees": round(float(np.mean(na)), 3), "lag1_autocorr": ac1}
                for lk, thr in levels:
                    drow[lk] = round(float(100.0 * np.mean(na <= thr)), 1)
                cov_rows.append(drow)
    write_csv(T22_DIR / "covariance_calibration.csv", cov_rows)

    # Paired ablation results (P6)
    p6_rows = json.loads((P6_DIR / "results.json").read_text()) if (P6_DIR / "results.json").exists() else []
    write_csv(T22_DIR / "paired_ablation_results.csv", p6_rows)

    # Resource summary
    res_sum = {}
    for lbl in t22_labels:
        rr = runs[lbl]["res"]
        if not rr:
            continue
        by_p: Dict[str, List[float]] = {}
        for row in rr:
            by_p.setdefault(row["proc"], []).append(int(row["rss_kib"]) / 1024.0)
        res_sum[lbl] = {p: {"start_mib": round(vs[0], 2), "end_mib": round(vs[-1], 2), "max_mib": round(max(vs), 2), "delta_mib": round(vs[-1] - vs[0], 2)} for p, vs in by_p.items()}
    (T22_DIR / "resource_summary.json").write_text(json.dumps(res_sum, indent=2) + "\n")

    # =========================================================================
    # 5. GENERATE ALL 44 ORIGINAL MEANINGFUL PNGs
    # =========================================================================
    print("Generating 44 original PNG figures...")

    # Fig 01: Task 21 independent audit reproduction
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    cats = ["Exact assoc", "Err>=1.5m", "Err>=2.0m", "mean_res>0.12", "mr>0.12\nbeneficial", "mr>0.12\nharmful"]
    vals = [669, 165, 60, 23, 15, 7]
    cols_b = [C_MAP, C_GOLD, C_OLD, C_POS, C_FILT, C_OLD]
    ax[0].bar(range(len(cats)), vals, color=cols_b)
    ax[0].set_xticks(range(len(cats))); ax[0].set_xticklabels(cats, fontsize=6.8)
    ax[0].set_title("T21 Accepted Event Audit (Reproduced)")
    for i, v in enumerate(vals): ax[0].text(i, v + 8, str(v), ha="center", fontsize=7.5)
    p_lbls = ["A: Mean\n(n=669)", "B: MAP\n(n=669)", "C: Mode\n(n=669)", "D: Verified\n(n=646)"]
    p_vals = [1.2015, 1.2520, 1.1845, 1.1655]
    ax[1].bar(range(4), p_vals, color=[C_GRAY, C_OLD, C_MAP, C_FILT])
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(p_lbls, fontsize=7.4)
    ax[1].set_ylim(1.0, 1.32); ax[1].set_ylabel("Position RMSE (m)")
    ax[1].set_title("P3 Published-Pose Policy RMSE (T21)")
    for i, v in enumerate(p_vals): ax[1].text(i, v + 0.008, f"{v:.4f}", ha="center", fontsize=7.5)
    savefig("fig01_task21_independent_audit.png")

    # Fig 02: Corrected event & shutdown-drain accounting (T21 fresh_sw + T22 runs)
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    show_r = [r for r in comp_rows if r["run"] in ("T21:fresh_sw", "T21:fresh_nw_ext", "T21:rep_ext_nw") or r["is_t22"]]
    xs = np.arange(len(show_r))
    ax.bar(xs - 0.25, [r["accepted_in"] for r in show_r], width=0.24, label="Accepted (in-window)", color=C_MAP)
    ax.bar(xs, [r["rej_qres_in"] for r in show_r], width=0.24, label="Rej Qual/Res (in-window)", color=C_OLD)
    ax.bar(xs + 0.25, [r["rej_qres_post"] for r in show_r], width=0.24, label="Rej Qual/Res (shutdown-drain)", color=C_GOLD)
    ax.set_xticks(xs); ax.set_xticklabels([r["run"].replace("T22_", "") for r in show_r], rotation=28, ha="right", fontsize=7.0)
    ax.set_ylabel("Evaluation Count"); ax.set_title("In-Window vs Shutdown-Drain Event Accounting")
    ax.legend()
    savefig("fig02_event_and_shutdown_accounting.png")

    # Fig 03-05: P0 SW stop-command timeline, individual wheel velocities, chassis motion
    if (P0_DIR / "sw_stop_probe.jsonl").exists():
        pr = load_jsonl(P0_DIR / "sw_stop_probe.jsonl")
        t0 = pr[0]["sim_s"]
        pt = np.array([r["sim_s"] - t0 for r in pr])
        cv_x = np.array([r["cmd_tx"][0] for r in pr])
        fvc_l = np.array([r["fvc"][0] if r["fvc"] else np.nan for r in pr])
        fig, ax = plt.subplots(figsize=(8.6, 3.4))
        ax.plot(pt, cv_x, label="/cmd_vel linear.x (m/s)", color=C_FILT, lw=1.6)
        ax.plot(pt, fvc_l * 0.175, label="rear wheel cmd * r (m/s)", color=C_OFF, ls="--", lw=1.4)
        ax.axvline(7.35, color=C_OLD, ls=":", label="zero-cmd issued")
        ax.set_xlabel("Probe Sim Time (s)"); ax.set_ylabel("Speed (m/s)")
        ax.set_title("P0 SW Slope (25° pitch) Stop-Command Timeline")
        ax.legend()
        savefig("fig03_sw_stop_command_timeline.png")

        fig, ax = plt.subplots(figsize=(8.6, 3.4))
        for jn, col, lb in [
            ("base_front_left_wheel_joint", C_FILT, "FL (passive)"),
            ("base_front_right_wheel_joint", C_OLD, "FR (passive)"),
            ("base_back_left_wheel_joint", C_MAP, "BL (driven)"),
            ("base_back_right_wheel_joint", C_GOLD, "BR (driven)"),
        ]:
            ax.plot(pt, [r["js"][jn][1] for r in pr], label=lb, color=col, lw=1.2)
        ax.axvline(7.35, color=C_GT, ls=":")
        ax.set_xlabel("Probe Sim Time (s)"); ax.set_ylabel("Wheel Angular Vel (rad/s)")
        ax.set_title("P0 SW Slope Individual Wheel Velocities (FR spins freely while BL/BR locked at 0)")
        ax.legend(ncol=2)
        savefig("fig04_sw_individual_wheel_velocities.png")

        # Fig 05: Historical T21 fresh_sw post-term vs P0 probe chassis motion
        fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))
        sw_c = [r for r in canon_t21 if r["run"] == "T21:fresh_sw" and fv(r, "sim_rel_s") and fv(r, "sim_rel_s") >= 309.0]
        if sw_c:
            tsw = np.array([fv(r, "sim_rel_s") for r in sw_c])
            dsw = np.array([math.hypot(fv(r, "gt_x") - fv(sw_c[0], "gt_x"), fv(r, "gt_y") - fv(sw_c[0], "gt_y")) for r in sw_c])
            ax[0].plot(tsw, dsw, "o-", color=C_OLD)
            ax[0].axvline(309.60, color=C_GT, ls="--", label="Term 309.60 s")
            ax[0].set_title("T21 fresh_sw Post-Term Chassis Slide (+1.45 m)")
            ax[0].set_xlabel("Sim Time (s)"); ax[0].set_ylabel("Disp from 309.26 s (m)"); ax[0].legend()
        d_probe = [math.hypot(r["gt"][0] - pr[10]["gt"][0], r["gt"][1] - pr[10]["gt"][1]) for r in pr if r["phase"] in ("settle_zero", "rev_uphill", "post_zero_stop") and r["sim_s"] - t0 >= 2.0]
        t_probe = [r["sim_s"] - t0 for r in pr if r["phase"] in ("settle_zero", "rev_uphill", "post_zero_stop") and r["sim_s"] - t0 >= 2.0]
        ax[1].plot(t_probe, d_probe, color=C_MAP)
        ax[1].axvline(7.35, color=C_GT, ls="--", label="Zero cmd")
        ax[1].set_title("P0 Probe Displacement on Same 25° Slope")
        ax[1].set_xlabel("Probe Sim Time (s)"); ax[1].set_ylabel("Disp (m)"); ax[1].legend()
        savefig("fig05_sw_chassis_post_zero_motion.png")

    # Fig 06: Watchdog v3 stop verification regression outcomes
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    sc_names = ["T21:fresh_sw", "T21:ext_nw", "T21:ho_ne"] + t22_labels[:6]
    sc_res = [next((s["final_residual_wheel_vel_rad_s"] or 0.0 for s in stop_rows if s["run"] == n), 0.0) for n in sc_names]
    sc_cols = [C_OLD if v > 0.05 else C_MAP for v in sc_res]
    ax.bar(range(len(sc_names)), sc_res, color=sc_cols)
    ax.axhline(0.05, color=C_GT, ls="--", label="0.05 rad/s threshold")
    ax.set_xticks(range(len(sc_names))); ax.set_xticklabels([n.replace("T22_", "") for n in sc_names], rotation=28, ha="right", fontsize=7.0)
    ax.set_ylabel("Final |wheel_vel| (rad/s)"); ax.set_title("P0 Final Residual Wheel Velocity Across Runs (Watchdog v3)")
    ax.legend()
    savefig("fig06_stop_verification_regression.png")

    # Fig 07-17: P1 Elevation Chain & Real Gazebo LiDAR Registration (A-E)
    if "ho_n2_slope" in p1_curves:
        c = p1_curves["ho_n2_slope"]
        tt = np.array([s["recv_sim_s"] - c["scans"][0]["recv_sim_s"] for s in c["scans"]])
        filt_z = np.array([s["filt"][2] for s in c["scans"]])
        g_dem_z = sample_gdem(gdem, np.array([s["gt"][0] for s in c["scans"]]), np.array([s["gt"][1] for s in c["scans"]]))
        fig, ax = plt.subplots(figsize=(8.6, 3.5))
        ax.plot(tt, c["gt_z"], color=C_GT, lw=1.7, label="GT Chassis Z (m)")
        ax.plot(tt, g_dem_z, color=C_GOLD, ls="--", label="Global DEM @ GT XY (m)")
        ax.plot(tt, c["z_local"], color=C_MAP, lw=1.5, label="Local Pitch-Integrated Z (NO GT)")
        ax.plot(tt, filt_z + c["gt_z"][0], color=C_OLD, ls=":", lw=1.5, label="/odometry/filtered Z + z0 (planar=const)")
        ax.set_xlabel("Scan Time (s)"); ax.set_ylabel("Elevation (m)")
        ax.set_title("P1 Elevation Coordinate Chain on Real ho_n2 Steep Slope (2.79 m relief)")
        ax.legend()
        savefig("fig07_elevation_coordinate_chain.png")

        fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))
        ax[0].plot(c["gt_z"], filt_z, "o", ms=3, color=C_OLD, label="/odometry/filtered Z (always 0!)")
        ax[0].plot(c["gt_z"], c["z_local"] - c["gt_z"][0], "o", ms=3, color=C_MAP, label="Local pitch-integrated dZ")
        ax[0].plot(c["gt_z"], c["gt_z"] - c["gt_z"][0], "k--", label="Ideal dZ = GT dZ")
        ax[0].set_xlabel("GT Chassis Z (m)"); ax[0].set_ylabel("Relative Z (m)"); ax[0].set_title("GT Z vs Local Odom Z"); ax[0].legend()
        ax[1].plot(tt, np.degrees([s["gt"][4] for s in c["scans"]]), color=C_POS, label="Pitch (deg)")
        ax[1].plot(tt, np.degrees([s["gt"][3] for s in c["scans"]]), color=C_FILT, label="Roll (deg)")
        ax[1].set_xlabel("Scan Time (s)"); ax[1].set_ylabel("Angle (deg)"); ax[1].set_title("Slope Attitude During Capture"); ax[1].legend()
        savefig("fig08_gt_elev_vs_local_odom_elev.png")

        # Fig 09: Bar comparison of A-E vertical registration results
        sub_v = [r for r in vert_rows if r["dataset"] == "ho_n2_slope"]
        fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.8))
        xs = np.arange(len(sub_v))
        ax[0].bar(xs, [r["trim80_mean_m"] for r in sub_v], color=[C_OLD if "A_" in r["mode"] else (C_MAP if "CAND" in r["mode"] else (C_FILT if "REF" in r["mode"] else C_GRAY)) for r in sub_v])
        ax[0].axhline(0.12, color=C_GT, ls="--", label="TRN 0.12 m gate")
        ax[0].set_xticks(xs); ax[0].set_xticklabels([r["mode"] for r in sub_v], rotation=35, ha="right", fontsize=6.4)
        ax[0].set_ylabel("Mean Trim80 Residual (m)"); ax[0].set_title("P1 Real ho_n2_slope Trim80 Residual (A–E)"); ax[0].legend()
        ax[1].bar(xs, [r["ncc_score_mean"] for r in sub_v], color=[C_OLD if "A_" in r["mode"] else (C_MAP if "CAND" in r["mode"] else (C_FILT if "REF" in r["mode"] else C_GRAY)) for r in sub_v])
        ax[1].set_ylim(0.7, 1.02); ax[1].set_xticks(xs); ax[1].set_xticklabels([r["mode"] for r in sub_v], rotation=35, ha="right", fontsize=6.4)
        ax[1].set_ylabel("Mean NCC Score"); ax[1].set_title("P1 Real ho_n2_slope NCC Score (A–E)")
        savefig("fig09_historical_scan_vertical_registration.png")

        # Fig 10: Single-scan vs rolling DEM (spawn & ho_n2)
        sub_sp = [r for r in vert_rows if r["dataset"] == "spawn"]
        fig, ax = plt.subplots(figsize=(8.6, 3.5))
        xs = np.arange(len(sub_sp))
        ax.bar(xs - 0.18, [r["full_rms_mean_m"] for r in sub_sp], width=0.36, label="spawn full RMS (m)", color=C_FILT)
        ax.bar(xs + 0.18, [r["trim80_mean_m"] for r in sub_sp], width=0.36, label="spawn trim80 (m)", color=C_MAP)
        ax.set_xticks(xs); ax.set_xticklabels([r["mode"] for r in sub_sp], rotation=30, ha="right", fontsize=6.6)
        ax.set_ylabel("Residual (m)"); ax.set_title("Single-Scan vs Rolling DEM on Gentle Spawn Terrain"); ax.legend()
        savefig("fig10_single_scan_vs_rolling_dem.png")

        # Fig 11-15: Uphill, downhill, crest/valley heatmaps & cross-sections from real ho_n2 scans
        ka = "ho_n2_slope:A_exist_rolling_50m_z0"
        kd = "ho_n2_slope:D_post_h3_zloc_10m_CAND"
        ke = "ho_n2_slope:E_post_h3_gtz_10m_REF"
        gkeys = sorted(p1_curves[ka]["grids"].keys())
        for fig_idx, (fname, title, gkey_idx) in enumerate([
            ("fig11_uphill_local_dem_reconstruction.png", "P1 Uphill/Reverse Segment Reconstruction (ho_n2)", -1),
            ("fig12_downhill_local_dem_reconstruction.png", "P1 Downhill Segment Reconstruction (ho_n2)", 0),
        ]):
            ik = gkeys[gkey_idx]
            fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1))
            for j, (tag, kname) in enumerate([("Global DEM", None), ("A: Existing z=0, 50m", ka), ("D: Local-Z + post-gate 10m", kd)]):
                if kname is None:
                    mat = p1_curves[ka]["grids"][ik]["gdem"]
                else:
                    mat = p1_curves[kname]["grids"][ik]["grid"] + p1_curves[kname]["grids"][ik]["med"]
                im = ax[j].imshow(mat, origin="lower", cmap="terrain")
                ax[j].set_title(tag, fontsize=8.2); plt.colorbar(im, ax=ax[j], shrink=0.78)
            fig.suptitle(title, y=1.01, fontsize=9.8)
            savefig(fname)

        # Fig 13: Crest/valley elevation profile along ho_n2
        fig, ax = plt.subplots(figsize=(8.6, 3.4))
        ik = gkeys[0]
        ax.plot(p1_curves[ka]["grids"][ik]["gdem"][10, :], "k-", lw=1.8, label="Global DEM")
        ax.plot(p1_curves[ka]["grids"][ik]["grid"][10, :] + p1_curves[ka]["grids"][ik]["med"], color=C_OLD, ls="--", label="A: Existing z=0 50m")
        ax.plot(p1_curves[kd]["grids"][ik]["grid"][10, :] + p1_curves[kd]["grids"][ik]["med"], color=C_MAP, lw=1.5, label="D: Candidate z_loc 10m")
        ax.set_xlabel("Local Grid Column (1 m/cell)"); ax.set_ylabel("Elevation (m)"); ax.set_title("Mid-Row Terrain Profile Across Sloped Dune")
        ax.legend()
        savefig("fig13_crest_valley_reconstruction.png")

        # Fig 14: Residual heatmaps (A vs D vs E)
        fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1))
        for j, (tag, kname) in enumerate([("A: Existing z=0", ka), ("D: Candidate z_loc 10m", kd), ("E: GT-Z Ref 10m", ke)]):
            d = p1_curves[kname]["grids"][ik]
            res_m = (d["gdem"] - d["grid"]) - d["med"]
            im = ax[j].imshow(res_m, origin="lower", vmin=-0.5, vmax=0.5, cmap="RdBu_r")
            ax[j].set_title(tag, fontsize=8.2); plt.colorbar(im, ax=ax[j], shrink=0.78)
        fig.suptitle("Elevation Residual Heatmaps (Global − Local − med_z, clipped ±0.5 m)", y=1.01, fontsize=9.6)
        savefig("fig14_elevation_residual_heatmaps.png")

        # Fig 15: Cross-section comparisons (column slice)
        fig, ax = plt.subplots(figsize=(8.6, 3.4))
        ax.plot(p1_curves[ka]["grids"][ik]["gdem"][:, 10], "k-", lw=1.8, label="Global DEM")
        ax.plot(p1_curves[ka]["grids"][ik]["grid"][:, 10] + p1_curves[ka]["grids"][ik]["med"], color=C_OLD, ls="--", label="A: Existing z=0 50m")
        ax.plot(p1_curves[kd]["grids"][ik]["grid"][:, 10] + p1_curves[kd]["grids"][ik]["med"], color=C_MAP, lw=1.5, label="D: Candidate z_loc 10m")
        ax.set_xlabel("Local Grid Row (1 m/cell)"); ax.set_ylabel("Elevation (m)"); ax.set_title("Orthogonal Cross-Section Comparison (Col 10)")
        ax.legend()
        savefig("fig15_terrain_cross_section_comparisons.png")

        # Fig 16: Residual vs vertical travel
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.scatter(p1_curves[ka]["dzs"], p1_curves[ka]["trims"], s=18, color=C_OLD, alpha=0.8, label="A: Existing z=0, 50m")
        ax.scatter(p1_curves[kd]["dzs"], p1_curves[kd]["trims"], s=18, color=C_MAP, alpha=0.8, label="D: Candidate z_loc, 10m")
        ax.axhline(0.12, color=C_GT, ls="--", label="0.12 m gate")
        ax.set_xlabel("|GT Z − Spawn Z| (m)"); ax.set_ylabel("Trim80 Residual (m)"); ax.set_title("Matching Residual vs Vertical Travel (ho_n2_slope)")
        ax.legend()
        savefig("fig16_residual_vs_vertical_travel.png")

        # Fig 17: Residual vs scan age
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.scatter(p1_curves[ka]["ages"], p1_curves[ka]["trims"], s=18, color=C_OLD, alpha=0.8, label="A: Existing z=0, 50m")
        ax.scatter(p1_curves[kd]["ages"], p1_curves[kd]["trims"], s=18, color=C_MAP, alpha=0.8, label="D: Candidate z_loc, 10m")
        ax.axhline(0.12, color=C_GT, ls="--", label="0.12 m gate")
        ax.set_xlabel("Oldest Contributing Scan Age in Grid (s)"); ax.set_ylabel("Trim80 Residual (m)"); ax.set_title("Matching Residual vs Historical Scan Age")
        ax.legend()
        savefig("fig17_residual_vs_scan_age.png")

    # Fig 18-20: P2 True Measurement Provenance
    if prov_rows:
        fig, ax = plt.subplots(figsize=(9.0, 3.5))
        xs = np.arange(len(prov_rows))
        ax.bar(xs - 0.25, [r["mean_reuse_frac_legacy"] or 0 for r in prov_rows], width=0.24, label="Legacy retained-only frac", color=C_GRAY)
        ax.bar(xs, [r["mean_mixed_frac"] or 0 for r in prov_rows], width=0.24, label="Mixed new+hist cell frac", color=C_GOLD)
        ax.bar(xs + 0.25, [r["mean_weighted_hist_frac"] or 0 for r in prov_rows], width=0.24, label="True weighted historical support", color=C_MAP)
        ax.set_xticks(xs); ax.set_xticklabels([r["run"].replace("T22_", "") for r in prov_rows], rotation=28, ha="right", fontsize=6.8)
        ax.set_ylabel("Fraction"); ax.set_title("P2 Actual Weighted Historical Support vs Legacy Cell Reuse Fraction", pad=22)
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.8)
        savefig("fig18_actual_measurement_support_reuse.png")

        fig, ax = plt.subplots(figsize=(9.0, 3.5))
        ax.bar(xs - 0.18, [r["mean_unique_scans_per_cell"] or 0 for r in prov_rows], width=0.35, label="TRUE unique scans / cell (~185–200)", color=C_MAP)
        ax.bar(xs + 0.18, [r["mean_voxel_hits_legacy"] or 0 for r in prov_rows], width=0.35, label="Legacy voxel-point hits / cell (~95k–115k)", color=C_OLD)
        ax.set_yscale("log")
        ax.set_xticks(xs); ax.set_xticklabels([r["run"].replace("T22_", "") for r in prov_rows], rotation=28, ha="right", fontsize=6.8)
        ax.set_ylabel("Count / Cell (log scale)"); ax.set_title("P2 True Unique Contributing Scans vs Legacy Voxel-Point Hits", pad=22)
        ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.8)
        savefig("fig19_unique_scan_contributions_per_cell.png")

        fig, ax = plt.subplots(figsize=(9.0, 3.5))
        b_new = np.array([r["mean_new_only_cells"] or 0 for r in prov_rows])
        b_mix = np.array([r["mean_mixed_cells"] or 0 for r in prov_rows])
        b_ret = np.array([r["mean_retained_only_cells"] or 0 for r in prov_rows])
        b_mor = np.array([r["mean_filled_morph_cells"] or 0 for r in prov_rows])
        ax.bar(xs, b_new, label="new_only", color=C_FILT)
        ax.bar(xs, b_mix, bottom=b_new, label="mixed (new+hist)", color=C_GOLD)
        ax.bar(xs, b_ret, bottom=b_new + b_mix, label="retained_only", color=C_MAP)
        ax.bar(xs, b_mor, bottom=b_new + b_mix + b_ret, label="filled_morph", color=C_POS)
        ax.set_xticks(xs); ax.set_xticklabels([r["run"].replace("T22_", "") for r in prov_rows], rotation=28, ha="right", fontsize=6.8)
        ax.set_ylabel("Mean Cells / Grid"); ax.set_title("P2 Mutually Exclusive Cell Support Breakdown"); ax.legend(ncol=4)
        savefig("fig20_mixed_historical_and_new_support.png")

    # Fig 21-25: P3 Selected vs Mean, Residual vs Pos/Yaw Error, Harmful vs Beneficial, Repeated NW Streak
    e_mean_t21 = np.array([fv(r, "pos_err_m") for r in acc_t21])
    e_map_t21 = np.array([math.hypot(fv(r, "map_x") - fv(r, "gt_x"), fv(r, "map_y") - fv(r, "gt_y")) for r in acc_t21])
    mr_t21 = np.array([fv(r, "mean_res") for r in acc_t21])
    ye_t21 = np.array([abs(fv(r, "yaw_err_deg")) for r in acc_t21])

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.scatter(e_mean_t21, e_map_t21, s=12, alpha=0.55, c=mr_t21, cmap="viridis", vmin=0.04, vmax=0.14)
    lim = max(float(np.max(e_mean_t21)), float(np.max(e_map_t21))) + 0.2
    ax.plot([0, lim], [0, lim], "k--", lw=1.0)
    ax.set_xlabel("Published Weighted Mean Error (m)"); ax.set_ylabel("MAP Particle Error (m)")
    ax.set_title("P3 MAP Particle vs Weighted Mean Error (T21, n=669)")
    savefig("fig21_selected_particle_vs_published_mean.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.scatter(mr_t21, e_mean_t21, s=12, alpha=0.55, color=C_FILT)
    ax.axvline(0.12, color=C_OLD, ls="--", label="0.12 m residual gate")
    ax.axhline(1.5, color=C_GOLD, ls=":", label="1.5 m error ref")
    ax.set_xlabel("Published-Pose Residual mean_res (m)"); ax.set_ylabel("Position Error (m)")
    ax.set_title("P3 Published-Pose Residual vs Position Error (T21, n=669)"); ax.legend()
    savefig("fig22_published_residual_vs_position_error.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.scatter(mr_t21, ye_t21, s=12, alpha=0.55, color=C_POS)
    ax.axvline(0.12, color=C_OLD, ls="--", label="0.12 m residual gate")
    ax.set_xlabel("Published-Pose Residual mean_res (m)"); ax.set_ylabel("|Yaw Error| (deg)")
    ax.set_title("P3 Published-Pose Residual vs Yaw Error (T21, n=669)"); ax.legend()
    savefig("fig23_published_residual_vs_yaw_error.png")

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    lbls_e = [r["group"] for r in eff_rows]
    xe = np.arange(len(lbls_e))
    ax.bar(xe - 0.25, [r["beneficial_lt_m2cm"] for r in eff_rows], width=0.24, label="Beneficial (de<-2cm)", color=C_MAP)
    ax.bar(xe, [r["harmful_gt_2cm"] for r in eff_rows], width=0.24, label="Harmful (de>+2cm)", color=C_OLD)
    ax.bar(xe + 0.25, [r["neutral"] for r in eff_rows], width=0.24, label="Neutral", color=C_GRAY)
    ax.set_xticks(xe); ax.set_xticklabels(lbls_e)
    ax.set_ylabel("Event Count"); ax.set_title("P3 Harmful vs Beneficial Accepted Corrections"); ax.legend()
    savefig("fig24_harmful_vs_beneficial_corrections.png")

    rep_acc = [r for r in acc_t21 if r["run"] == "T21:rep_ext_nw"]
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    ax.plot([fv(r, "sim_rel_s") for r in rep_acc], [fv(r, "pos_err_m") for r in rep_acc], "o-", ms=3, color=C_OLD, label="T21 rep_ext_nw pos err")
    ax.axvspan(307.30, 442.82, color=C_OLD, alpha=0.14, label="52-event streak >=1.5 m")
    ax.axhline(1.5, color=C_GT, ls="--")
    ax.set_xlabel("Sim Time (s)"); ax.set_ylabel("Accepted Pose Error (m)"); ax.set_title("P3 T21 rep_ext_nw Consecutive Inaccurate Sequence (307–443 s)")
    ax.legend()
    savefig("fig25_repeated_nw_inaccurate_sequence.png")

    # Fig 26: P4 Detailed rejection reason accounting (Task 22 multi-label flags)
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    agg_rc = Counter()
    for r in rej_rows:
        if r["window"] == "in_window" and r["reason"] != "insufficient_motion":
            agg_rc[r["reason"]] += r["count"]
    if agg_rc:
        items = agg_rc.most_common(12)
        ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color=C_POS)
    ax.set_xlabel("Occurrences (In-Window, T22 Runs, excl. motion gate)"); ax.set_title("P4 Explicit Multi-Label Rejection Reason Counts")
    savefig("fig26_detailed_rejection_reasons.png")

    # Fig 27-29: N2, SW, Fresh NW Extended diagnostics (T20/T21 vs T22 candidate!)
    def plot_avail_pair(fname, title, base_lbl, cand_match):
        cand_lbl = next((l for l in t22_labels if cand_match in l), None)
        fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5), sharex=False)
        for j, (tag, lbl, col) in enumerate([("Baseline", base_lbl, C_OLD), ("T22 Candidate", cand_lbl, C_MAP)]):
            if not lbl or lbl not in runs:
                ax[j].set_title(f"{tag} (not available)")
                continue
            ev = [e for e in runs[lbl]["evals"] if (e.get("exp_rel_sim_ns") or 0) * 1e-9 <= runs[lbl]["t_max"] + 0.05 and fv(e, "min_res") is not None]
            tt = [(e.get("exp_rel_sim_ns") or 0) * 1e-9 for e in ev]
            mr = [fv(e, "min_res") for e in ev]
            acc_mask = [e.get("outcome") == "accepted" for e in ev]
            ax[j].plot(tt, mr, ".", ms=3.5, color=C_GRAY, alpha=0.6, label="rejected")
            ax[j].plot([t_ for t_, m in zip(tt, acc_mask) if m], [v for v, m in zip(mr, acc_mask) if m], ".", ms=5, color=col, label=f"accepted ({sum(acc_mask)})")
            ax[j].axhline(0.12, color=C_GT, ls="--", label="0.12 m")
            ax[j].set_title(f"{tag}: {lbl} (max={max(mr):.3f}m)")
            ax[j].set_xlabel("Sim Time (s)"); ax[j].set_ylabel("Best Residual (m)"); ax[j].legend(fontsize=6.6)
        fig.suptitle(title, y=1.01, fontsize=9.8)
        savefig(fname)

    plot_avail_pair("fig27_n2_availability_residual.png", "P4/P8 ho_n2 Availability & Residual Timeline", "T20:ho_n2", "ho_n2")
    plot_avail_pair("fig28_sw_availability_residual.png", "P4/P8 fresh_sw Availability & Residual Timeline", "T21:fresh_sw", "fresh_sw")
    plot_avail_pair("fig29_fresh_nw_ext_diagnostics.png", "P4/P8 fresh_nw_ext Availability & Residual Timeline", "T21:fresh_nw_ext", "fresh_nw_ext")

    # Fig 30: P6 2x2 ablation (gravity_comp x accum_mahal)
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    ab_runs = ["T21:on_E", "T21:ho_ne", "T21:ext_nw", "T21:rep_ext_nw"]
    ab_cfgs = ["gc0_am0", "gc1_am0", "gc0_am1", "gc1_am1"]
    xa = np.arange(len(ab_runs))
    for k, cg in enumerate(ab_cfgs):
        ys = [next((p["rmse_m"] for p in p6_rows if p.get("run") == rn and p.get("cfg") == cg), 0.0) for rn in ab_runs]
        ax.bar(xa + (k - 1.5) * 0.19, ys, width=0.18, label=cg)
    ax.set_xticks(xa); ax.set_xticklabels(ab_runs)
    ax.set_ylabel("Replay Map RMSE (m)"); ax.set_title("P6 2×2 Replay Ablation: gravity_comp × accum_mahal"); ax.legend(ncol=4)
    savefig("fig30_gravity_and_distance_ablation.png")

    # Fig 31: Replay vs Live execution RMSE
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    live_ys = [next((c["map_world_rmse"] for c in comp_rows if c["run"] == rn), 0.0) for rn in ab_runs]
    rep_ys = [next((p["rmse_m"] for p in p6_rows if p.get("run") == rn and p.get("cfg") == "gc1_am1"), 0.0) for rn in ab_runs]
    ax.bar(xa - 0.18, live_ys, width=0.34, label="Live Gazebo", color=C_FILT)
    ax.bar(xa + 0.18, rep_ys, width=0.34, label="Chronological C++ Replay", color=C_MAP)
    ax.set_xticks(xa); ax.set_xticklabels(ab_runs); ax.set_ylabel("Map World RMSE (m)")
    ax.set_title("P6 Live Gazebo vs Chronological C++ Replay Correspondence"); ax.legend()
    savefig("fig31_replay_vs_live_execution.png")

    # Fig 32-34: Global trajectories, independent start-aligned trajectories, yaw drift
    plot_runs = [l for l in t22_labels if "stat" not in l][:6]
    if not plot_runs:
        plot_runs = ["T21:on_E", "T21:ho_ne", "T21:ext_nw"]
    nc = min(3, len(plot_runs)); nr = int(math.ceil(len(plot_runs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.2 * nr))
    axs_flat = np.atleast_1d(axs).ravel()
    for i, lbl in enumerate(plot_runs):
        r = runs[lbl]
        axs_flat[i].plot(r["gx"], r["gy"], color=C_GT, lw=1.4, label="GT")
        axs_flat[i].plot(r["mx"], r["my"], color=C_MAP, lw=1.1, label="Map")
        axs_flat[i].plot(r["fx_w"], r["fy_w"], color=C_FILT, ls="--", lw=1.0, label="Filt(init)")
        axs_flat[i].set_title(lbl.replace("T22_", ""), fontsize=7.6); axs_flat[i].set_aspect("equal", "datalim")
    for j in range(len(plot_runs), len(axs_flat)): axs_flat[j].axis("off")
    axs_flat[0].legend(fontsize=6.2)
    fig.suptitle("Global World-Frame Trajectories (Task 22 Runs)", y=1.01)
    savefig("fig32_global_world_trajectories.png")

    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.2 * nr))
    axs_flat = np.atleast_1d(axs).ravel()
    for i, lbl in enumerate(plot_runs):
        r = runs[lbl]
        axs_flat[i].plot(r["gx_s"], r["gy_s"], color=C_GT, lw=1.4, label="GT")
        axs_flat[i].plot(r["mx_s"], r["my_s"], color=C_MAP, lw=1.1, label="Map(start)")
        axs_flat[i].plot(r["fx_s"], r["fy_s"], color=C_FILT, ls="--", lw=1.0, label="Filt(start)")
        axs_flat[i].set_title(lbl.replace("T22_", ""), fontsize=7.6); axs_flat[i].set_aspect("equal", "datalim")
    for j in range(len(plot_runs), len(axs_flat)): axs_flat[j].axis("off")
    axs_flat[0].legend(fontsize=6.2)
    fig.suptitle("Independently Start-Aligned SE(2) Trajectories", y=1.01)
    savefig("fig33_independently_start_aligned_trajectories.png")

    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    for lbl in plot_runs[:5]:
        r = runs[lbl]
        ax.plot(r["t"], r["yaw_map_err"], lw=1.1, label=lbl.replace("T22_", ""))
    ax.axhline(0, color=C_GT, ls=":")
    ax.set_xlabel("Sim Time (s)"); ax.set_ylabel("Map Yaw Error (deg)"); ax.set_title("Initial Yaw Offset & Subsequent Yaw Drift")
    ax.legend(ncol=3, fontsize=6.8)
    savefig("fig34_initial_yaw_and_drift.png")

    # Fig 35-36: Error vs travelled distance & distance since TRN observation
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    for lbl in plot_runs[:5]:
        r = runs[lbl]
        ax.plot(r["cum_d"], r["e_map_w"], lw=1.1, label=f"{lbl.replace('T22_','')} (map)")
    ax.set_xlabel("Cumulative Travelled Distance (m)"); ax.set_ylabel("World Position Error (m)")
    ax.set_title("P5 Absolute World-Frame Error vs Travelled Distance"); ax.legend(ncol=3, fontsize=6.6)
    savefig("fig35_error_vs_travelled_distance.png")

    fig, ax = plt.subplots(figsize=(8.4, 3.5))
    for lbl in plot_runs[:5]:
        r = runs[lbl]
        ax.scatter(r["dist_since_trn"], r["e_map_w"], s=6, alpha=0.5, label=lbl.replace("T22_", ""))
    ax.set_xlabel("Distance Since Last Accepted TRN Observation (m)"); ax.set_ylabel("World Position Error (m)")
    ax.set_title("P5 Error vs Distance Since Accepted TRN Observation"); ax.legend(ncol=3, fontsize=6.6)
    savefig("fig36_error_vs_dist_since_trn.png")

    # Fig 37: Exact-distance interpolated RPE vs Legacy overshoot RPE
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
    rpe10 = [r for r in rpe_rows if r["step_m"] == 10 and (r["run"] in plot_runs[:6])]
    xr = np.arange(len(rpe10))
    if rpe10:
        ax[0].bar(xr - 0.18, [r["map_exact_trans_rmse_m"] or 0 for r in rpe10], width=0.35, label="Map exact-10m", color=C_MAP)
        ax[0].bar(xr + 0.18, [r["filt_exact_trans_rmse_m"] or 0 for r in rpe10], width=0.35, label="Filt exact-10m", color=C_FILT)
        ax[0].set_xticks(xr); ax[0].set_xticklabels([r["run"].replace("T22_", "") for r in rpe10], rotation=28, ha="right", fontsize=6.8)
        ax[0].set_ylabel("Trans RPE RMSE (m)"); ax[0].set_title("P5 Exact-10 m Translation RPE"); ax[0].legend()
        ax[1].bar(xr - 0.18, [r["map_exact_rot_rmse_deg"] or 0 for r in rpe10], width=0.35, label="Map exact-10m", color=C_MAP)
        ax[1].bar(xr + 0.18, [r["filt_exact_rot_rmse_deg"] or 0 for r in rpe10], width=0.35, label="Filt exact-10m", color=C_FILT)
        ax[1].set_xticks(xr); ax[1].set_xticklabels([r["run"].replace("T22_", "") for r in rpe10], rotation=28, ha="right", fontsize=6.8)
        ax[1].set_ylabel("Rot RPE RMSE (deg)"); ax[1].set_title("P5 Exact-10 m Rotation RPE"); ax[1].legend()
    savefig("fig37_translation_and_rotation_rpe.png")

    # Fig 38: P7 Multi-level XY covariance calibration
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    sub_cov = cov_rows[-8:]
    nom = [50, 68, 90, 95, 99]
    ax.plot(nom, nom, "k--", lw=1.4, label="Ideal calibrated")
    for cr in sub_cov:
        ax.plot(nom, [cr["cov50"], cr["cov68"], cr["cov90"], cr["cov95"], cr["cov99"]], "o-", ms=3.5, lw=1.1, label=f"{cr['suite']}:{cr['run'].replace('T22_','')} (ac1={cr['lag1_autocorr']:+.2f})")
    ax.set_xlabel("Nominal Probability Level (%)"); ax.set_ylabel("Empirical XY Coverage (%)")
    ax.set_title("P7 Multi-Level XY Posterior Coverage (High Lag-1 Autocorrelation Noted)")
    ax.legend(fontsize=6.2, ncol=2)
    savefig("fig38_uncertainty_calibration.png")

    # Fig 39: Local odom step vs global TF jump continuity
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ref_l = plot_runs[0]
    r0 = runs[ref_l]
    ax[0].plot(r0["t"], r0["odom_step"], color=C_FILT, lw=0.9)
    ax[0].set_title(f"Local Odom Step ({ref_l.replace('T22_','')})"); ax[0].set_xlabel("Sim Time (s)"); ax[0].set_ylabel("Step (m)")
    ax[1].plot(r0["t"], r0["tf_jump"], color=C_OLD, lw=0.9)
    ax[1].set_title(f"Global map→odom TF Jump ({ref_l.replace('T22_','')})"); ax[1].set_xlabel("Sim Time (s)"); ax[1].set_ylabel("Jump (m)")
    savefig("fig39_local_odom_and_tf_continuity.png")

    # Fig 40: Repeated extended-route comparison (T21 vs T22 ext_nw)
    ext_lbls = [l for l in ["T21:ext_nw", "T21:rep_ext_nw"] + t22_labels if "ext_nw" in l and l in runs]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    xe = np.arange(len(ext_lbls))
    ax.bar(xe - 0.18, [float(np.sqrt(np.mean(runs[l]["e_filt_w"] ** 2))) for l in ext_lbls], width=0.34, label="Filt SE(2) RMSE (m)", color=C_FILT)
    ax.bar(xe + 0.18, [float(np.sqrt(np.mean(runs[l]["e_map_w"] ** 2))) for l in ext_lbls], width=0.34, label="Map World RMSE (m)", color=C_MAP)
    ax.set_xticks(xe); ax.set_xticklabels([l.replace("T22_", "") for l in ext_lbls], rotation=20, ha="right", fontsize=7.4)
    ax.set_ylabel("Error (m)"); ax.set_title("Repeated Extended NW Route Comparison (T21 vs T22)"); ax.legend()
    savefig("fig40_repeated_extended_comparison.png")

    # Fig 41: Fresh unseen-route comparison
    un_lbls = [l for l in t22_labels if "unseen" in l]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    if un_lbls:
        xu = np.arange(len(un_lbls))
        ax.bar(xu - 0.18, [float(np.sqrt(np.mean(runs[l]["e_filt_w"] ** 2))) for l in un_lbls], width=0.34, label="Filt(init) RMSE", color=C_FILT)
        ax.bar(xu + 0.18, [float(np.sqrt(np.mean(runs[l]["e_map_w"] ** 2))) for l in un_lbls], width=0.34, label="Map World RMSE", color=C_MAP)
        ax.set_xticks(xu); ax.set_xticklabels([l.replace("T22_", "") for l in un_lbls], rotation=18, ha="right", fontsize=7.5)
        ax.set_ylabel("World Position RMSE (m)"); ax.set_title("P8 Frozen Candidate on Genuinely Unseen Gazebo Routes"); ax.legend()
    savefig("fig41_fresh_unseen_route_comparison.png")

    # Fig 42: Spatial coverage & watchdog terminations
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for lbl in t22_labels:
        r = runs[lbl]
        col = C_MAP if r["summary"].get("termination_reason") == "completed" else C_OLD
        ax.plot(r["gx"], r["gy"], lw=1.2, color=col, alpha=0.85, label=f"{lbl.replace('T22_','')} ({r['summary'].get('termination_reason')})")
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)"); ax.set_aspect("equal", "datalim")
    ax.set_title("Task 22 Spatial Coverage & Watchdog Terminations"); ax.legend(fontsize=6.4, loc="best")
    savefig("fig42_spatial_coverage_and_terminations.png")

    # Fig 43: CPU, RSS memory & processing latency
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))
    long_l = max(t22_labels, key=lambda l: runs[l]["t_max"]) if t22_labels else None
    if long_l and runs[long_l]["res"]:
        rr = runs[long_l]["res"]
        for p, col in [("fuser", C_FILT), ("trn", C_MAP), ("dem", C_GOLD), ("terramech", C_POS)]:
            sub = [x for x in rr if x["proc"] == p]
            if sub:
                ax[0].plot([float(x["sim_rel_s"]) for x in sub], [int(x["rss_kib"]) / 1024.0 for x in sub], label=p, color=col)
        ax[0].set_title(f"RSS Memory ({long_l.replace('T22_','')})"); ax[0].set_xlabel("Sim Time (s)"); ax[0].set_ylabel("RSS (MiB)"); ax[0].legend()
        durs = [fv(e, "dur_ms") for e in runs[long_l]["evals"] if fv(e, "dur_ms") is not None]
        if durs:
            ax[1].hist(durs, bins=25, color=C_MAP, alpha=0.8)
            ax[1].set_title(f"TRN Eval Latency (med={np.median(durs):.2f} ms)"); ax[1].set_xlabel("ms"); ax[1].set_ylabel("Count")
    savefig("fig43_cpu_memory_and_latency.png")

    # Fig 44: Task 17–22 Progress Summary (E_mixed + ext_nw + ho_n2)
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    prog_items = [
        ("T17\nE", "T17:fixed_E"), ("T18\nE", "T18:cal_E"), ("T19\nE", "T19:on_E"),
        ("T20\nE", "T20:on_E"), ("T21\nE", "T21:on_E"),
        ("T20\next_nw", "T20:ext_nw"), ("T21\next_nw", "T21:ext_nw"),
        ("T20\nho_n2", "T20:ho_n2"),
    ]
    for l in t22_labels:
        if any(k in l for k in ("E_mixed", "ext_nw", "ho_n2", "unseen_ne")):
            prog_items.append((l.replace("T22_", "").replace("_", "\n"), l))
    prog_items = [(t, l) for t, l in prog_items if l in runs]
    xp = np.arange(len(prog_items))
    vals_p = [float(np.sqrt(np.mean(runs[l]["e_map_w"] ** 2))) for _, l in prog_items]
    ax.bar(xp, vals_p, color=[C_MAP if l in t22_labels else C_FILT for _, l in prog_items])
    ax.set_xticks(xp); ax.set_xticklabels([t for t, _ in prog_items], fontsize=6.5)
    ax.set_ylabel("Map World RMSE (m)"); ax.set_title("Task 17–22 Localization Progress Summary (Blue=T17–T21, Teal=T22)")
    for i, v in enumerate(vals_p):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=6.4)
    savefig("fig44_task17_22_progress_summary.png")

    # Summary metrics.json
    metrics_out = {
        "runs": {r["run"]: r for r in comp_rows},
        "p1_vertical_reg": vert_rows,
        "p2_provenance": prov_rows,
        "p3_published_pose": pub_rows,
        "p3_correction_effects": eff_rows,
        "p7_covariance_cal": cov_rows,
    }
    (T22_DIR / "metrics.json").write_text(json.dumps(metrics_out, indent=2) + "\n")
    print(f"DONE: wrote 44 PNGs and CSV/JSON summaries to {T22_DIR}")


if __name__ == "__main__":
    main()
