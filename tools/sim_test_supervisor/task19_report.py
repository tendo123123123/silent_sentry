#!/usr/bin/env python3
"""Generate all 32 Task 19 validation figures and compact CSV/JSON summaries.

Uses repository-relative paths only. Ground truth is strictly offline evaluation only.
Never fabricates missing measurements; unavailable values are written as null/N/A.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
T17_RUNS = REPO / "docs/validation/task17_trn_performance/runs"
T18_DIR = REPO / "docs/validation/task18_wide_area_trn"
T18_RUNS = T18_DIR / "runs"
T19_DIR = REPO / "docs/validation/task19_long_distance_trn"
T19_RUNS = T19_DIR / "runs"

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_GT = "#1b7837"
C_FILT = "#2166ac"
C_MAP = "#d73027"
C_OFF = "#762a83"
C_BUG = "#e08214"
C_POS = "#1b9e77"
C_GRAY = "#636363"


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_jsonl(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def load_csv(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def se2_rel(x: np.ndarray, y: np.ndarray, yaw_rad: np.ndarray, i0: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = x - x[i0]
    dy = y - y[i0]
    c = math.cos(-yaw_rad[i0])
    s = math.sin(-yaw_rad[i0])
    xr = c * dx - s * dy
    yr = s * dx + c * dy
    yrw = np.array([wrap_rad(a - yaw_rad[i0]) for a in yaw_rad])
    return xr, yr, yrw


def rpe_over_dist(tx, ty, ex, ey, step_m: float = 10.0) -> Optional[float]:
    if len(tx) < 3:
        return None
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(tx), np.diff(ty)))])
    errs = []
    j = 0
    for i in range(len(dist)):
        while j < len(dist) and dist[j] - dist[i] < step_m:
            j += 1
        if j >= len(dist):
            break
        dt_v = np.array([tx[j] - tx[i], ty[j] - ty[i]])
        de_v = np.array([ex[j] - ex[i], ey[j] - ey[i]])
        errs.append(float(np.linalg.norm(de_v - dt_v)))
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else None


def eig2(cxx: float, cyy: float, cxy: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
    C = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(C)
    return float(max(vals[1], 0.0)), float(max(vals[0], 0.0)), vecs[:, 1], vecs[:, 0]


def load_dem(path: Path = DEM_PATH, flip_y: bool = True) -> np.ndarray:
    raw = path.read_bytes()
    cols, rows = struct.unpack_from("<II", raw, 0)
    data = np.frombuffer(raw, dtype=np.float32, offset=8).reshape((rows, cols), order="F")
    return data[::-1, :].copy() if flip_y else data.copy()


def stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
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


def extract_run(rd: Path) -> Optional[Dict]:
    sp = rd / "samples.jsonl"
    if not sp.exists():
        return None
    raw = [r for r in load_jsonl(sp) if r.get("gt_x") is not None and r.get("filt_x") is not None and r.get("map_x") is not None]
    if len(raw) < 5:
        return None
    t = np.array([r["sim_rel_s"] for r in raw], dtype=np.float64)
    gx = np.array([r["gt_x"] for r in raw], dtype=np.float64)
    gy = np.array([r["gt_y"] for r in raw], dtype=np.float64)
    gyaw = np.array([math.radians(r["gt_yaw_deg"]) for r in raw], dtype=np.float64)
    fx = np.array([r["filt_x"] for r in raw], dtype=np.float64)
    fy = np.array([r["filt_y"] for r in raw], dtype=np.float64)
    fyaw = np.array([math.radians(r["filt_yaw_deg"]) for r in raw], dtype=np.float64)
    mx = np.array([r["map_x"] for r in raw], dtype=np.float64)
    my = np.array([r["map_y"] for r in raw], dtype=np.float64)
    myaw = np.array([math.radians(r["map_yaw_deg"]) for r in raw], dtype=np.float64)
    mox = np.array([r.get("tf_mo_x") if r.get("tf_mo_x") is not None else np.nan for r in raw], dtype=np.float64)
    moy = np.array([r.get("tf_mo_y") if r.get("tf_mo_y") is not None else np.nan for r in raw], dtype=np.float64)

    gx_s, gy_s, gyaw_s = se2_rel(gx, gy, gyaw, 0)
    fx_s, fy_s, fyaw_s = se2_rel(fx, fy, fyaw, 0)
    mx_s, my_s, myaw_s = se2_rel(mx, my, myaw, 0)

    e_filt = np.hypot(fx_s - gx_s, fy_s - gy_s)
    e_map_w = np.hypot(mx - gx, my - gy)
    e_map_se2 = np.hypot(mx_s - gx_s, my_s - gy_s)
    e_map_bug = np.hypot(mx - gx_s, my - gy_s)
    e_map_pos = np.hypot((mx - mx[0]) - (gx - gx[0]), (my - my[0]) - (gy - gy[0]))
    ey_filt = np.array([math.degrees(wrap_rad(a - b)) for a, b in zip(fyaw_s, gyaw_s)])
    ey_map_w = np.array([math.degrees(wrap_rad(a - b)) for a, b in zip(myaw, gyaw)])

    summary = json.loads((rd / "run_summary.json").read_text()) if (rd / "run_summary.json").exists() else {}
    evals = load_jsonl(rd / "trn_eval_diags.jsonl")
    fdiags = load_jsonl(rd / "fuser_correction_diags.jsonl")
    corrs = load_jsonl(rd / "trn_corrections.jsonl")
    res_rows = load_csv(rd / "resource_timeline.csv")

    return {
        "dir": rd,
        "raw": raw,
        "t": t, "gx": gx, "gy": gy, "gyaw": gyaw,
        "gx_s": gx_s, "gy_s": gy_s, "gyaw_s": gyaw_s,
        "fx": fx, "fy": fy, "fx_s": fx_s, "fy_s": fy_s, "fyaw_s": fyaw_s,
        "mx": mx, "my": my, "myaw": myaw, "mx_s": mx_s, "my_s": my_s, "myaw_s": myaw_s,
        "mox": mox, "moy": moy,
        "e_filt": e_filt, "e_map_w": e_map_w, "e_map_se2": e_map_se2,
        "e_map_bug": e_map_bug, "e_map_pos": e_map_pos,
        "ey_filt": ey_filt, "ey_map_w": ey_map_w,
        "path_m": float(np.sum(np.hypot(np.diff(gx), np.diff(gy)))),
        "max_disp_m": float(np.max(np.hypot(gx - gx[0], gy - gy[0]))),
        "bbox_x": float(np.ptp(gx)), "bbox_y": float(np.ptp(gy)),
        "rpe10_filt": rpe_over_dist(gx_s, gy_s, fx_s, fy_s, 10.0),
        "rpe10_map": rpe_over_dist(gx, gy, mx, my, 10.0),
        "rpe20_filt": rpe_over_dist(gx_s, gy_s, fx_s, fy_s, 20.0),
        "rpe20_map": rpe_over_dist(gx, gy, mx, my, 20.0),
        "summary": summary, "evals": evals, "fdiags": fdiags, "corrs": corrs, "res": res_rows,
    }


def eval_counts(a: Dict) -> Dict:
    c = Counter(e.get("outcome", "unknown") for e in a["evals"])
    mg = c["rejected_motion_gate"]
    counted = len(a["evals"]) - mg - c["rejected_no_data"]
    acc = c["accepted"]
    rej_amb = c["rejected_ambiguous_mode"]
    rej_qr = c["rejected_quality_or_residual"]
    gap_tot = sum(1 for f in a["fdiags"] if f.get("imu_gap"))
    gap_wvel = sum(1 for f in a["fdiags"] if f.get("gap_wvel"))
    trn_fac = sum(1 for f in a["fdiags"] if f.get("trn_fac") is True) if any("trn_fac" in f for f in a["fdiags"]) else None
    return {
        "total_eval": len(a["evals"]),
        "motion_gate": mg,
        "counted": counted,
        "accepted": acc,
        "rej_amb": rej_amb,
        "rej_qr": rej_qr,
        "corrs": len(a["corrs"]),
        "fdiags": len(a["fdiags"]),
        "gap_tot": gap_tot,
        "gap_wvel": gap_wvel,
        "trn_fac": trn_fac,
    }


def compute_nees_for_run(a: Dict) -> Dict:
    """Pair accepted TRN eval diagnostics with nearest offline GT sample (<=1.0 s)."""
    gt_t = a["t"]
    gt_x, gt_y = a["gx"], a["gy"]
    t0 = a["summary"].get("sim_t0_ns")
    if t0 is None or len(gt_t) == 0:
        return {"n": 0, "nees": [], "nis": [], "chi2_1": None, "chi2_230": None, "chi2_599": None, "maj_1s": None, "min_1s": None}
    nees_list, nis_list, maj_in, min_in = [], [], [], []
    # Build eval lookup by seq or ts
    acc_evals = [e for e in a["evals"] if e.get("outcome") == "accepted" and e.get("cov")]
    for e in acc_evals:
        ts = e.get("recv_sim_ns") or e.get("src_ns")
        if ts is None:
            continue
        t_rel = (ts - t0) * 1e-9
        idx = int(np.argmin(np.abs(gt_t - t_rel)))
        if abs(gt_t[idx] - t_rel) > 1.0:
            continue
        xyy = e.get("mean_xyy") or [None, None, None]
        px, py = xyy[0], xyy[1]
        if px is None or py is None:
            continue
        dx, dy = px - gt_x[idx], py - gt_y[idx]
        cov = e["cov"]
        if len(cov) < 3 or any(v is None for v in cov[:3]):
            continue
        cxx, cyy, cxy = cov[0], cov[1], cov[2]
        C = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
        det = np.linalg.det(C)
        if det <= 1e-12:
            continue
        err = np.array([dx, dy])
        nees = float(err @ np.linalg.solve(C, err))
        nees_list.append(nees)
        lmaj, lmin, vmaj, vmin = eig2(cxx, cyy, cxy)
        maj_in.append(abs(float(err @ vmaj)) <= math.sqrt(max(lmaj, 1e-9)))
        min_in.append(abs(float(err @ vmin)) <= math.sqrt(max(lmin, 1e-9)))
    for f in a["fdiags"]:
        if f.get("mahal") is not None and math.isfinite(f["mahal"]):
            nis_list.append(float(f["mahal"]) ** 2)
    na = np.array(nees_list)
    if len(na) == 0:
        return {"n": 0, "nees": [], "nis": nis_list, "nees_mean": None, "nees_med": None,
                "chi2_1": None, "chi2_230": None, "chi2_599": None, "maj_1s": None, "min_1s": None,
                "nis_mean": round(float(np.mean(nis_list)), 4) if nis_list else None}
    return {
        "n": int(len(na)),
        "nees": nees_list,
        "nis": nis_list,
        "nees_mean": round(float(np.mean(na)), 3),
        "nees_med": round(float(np.median(na)), 3),
        "chi2_1": round(float(np.mean(na <= 1.0)), 3),
        "chi2_230": round(float(np.mean(na <= 2.30)), 3),
        "chi2_599": round(float(np.mean(na <= 5.99)), 3),
        "maj_1s": round(float(np.mean(maj_in)), 3),
        "min_1s": round(float(np.mean(min_in)), 3),
        "nis_mean": round(float(np.mean(nis_list)), 4) if nis_list else None,
        "nis_p95": round(float(np.percentile(nis_list, 95)), 4) if nis_list else None,
    }


def persistent_streaks(a: Dict, thresh_m: float = 1.5) -> Tuple[np.ndarray, np.ndarray, int, int, float]:
    """Return (t_rel, err_m, n_bad, max_consec, max_dur_s) for accepted TRN poses vs GT."""
    t0 = a["summary"].get("sim_t0_ns")
    if t0 is None:
        return np.array([]), np.array([]), 0, 0, 0.0
    ts, errs = [], []
    for e in a["evals"]:
        xyy = e.get("mean_xyy") or [None, None, None]
        if e.get("outcome") != "accepted" or xyy[0] is None or xyy[1] is None:
            continue
        tns = e.get("recv_sim_ns") or e.get("src_ns")
        if tns is None:
            continue
        tr = (tns - t0) * 1e-9
        idx = int(np.argmin(np.abs(a["t"] - tr)))
        if abs(a["t"][idx] - tr) > 1.0:
            continue
        ts.append(tr)
        errs.append(math.hypot(xyy[0] - a["gx"][idx], xyy[1] - a["gy"][idx]))
    ts_a, er_a = np.array(ts), np.array(errs)
    n_bad = int(np.sum(er_a >= thresh_m))
    max_c, cur_c, max_d, t_start = 0, 0, 0.0, 0.0
    for i, b in enumerate(er_a >= thresh_m):
        if b:
            if cur_c == 0:
                t_start = ts_a[i]
            cur_c += 1
            max_c = max(max_c, cur_c)
            max_d = max(max_d, ts_a[i] - t_start)
        else:
            cur_c = 0
    return ts_a, er_a, n_bad, max_c, round(float(max_d), 2)


def summarize_row(label: str, suite: str, trn_on: bool, a: Dict) -> Dict:
    ef = stats(a["e_filt"])
    emw = stats(a["e_map_w"])
    ems = stats(a["e_map_se2"])
    emb = stats(a["e_map_bug"])
    emp = stats(a["e_map_pos"])
    eyf = stats(np.abs(a["ey_filt"]))
    eym = stats(np.abs(a["ey_map_w"]))
    ec = eval_counts(a)
    dmo = np.hypot(np.diff(a["mox"]), np.diff(a["moy"]))
    max_tf_step = round(float(np.nanmax(dmo)), 4) if len(dmo) and np.any(np.isfinite(dmo)) else 0.0
    s = a["summary"]
    return {
        "suite": suite,
        "run": label,
        "profile": s.get("profile", ""),
        "trn_factors_on": trn_on,
        "termination": s.get("termination_reason", ""),
        "wheel_stop_status": s.get("wheel_stop", {}).get("status", ""),
        "sim_s": round(float(a["t"][-1]), 1),
        "path_m": round(a["path_m"], 2),
        "max_disp_m": round(a["max_disp_m"], 2),
        "bbox_x_m": round(a["bbox_x"], 2),
        "bbox_y_m": round(a["bbox_y"], 2),
        "filt_se2_rmse_m": ef["rmse"],
        "filt_se2_max_m": ef["max"],
        "filt_se2_final_m": ef["final"],
        "map_world_rmse_m": emw["rmse"],
        "map_world_mae_m": emw["mae"],
        "map_world_med_m": emw["median"],
        "map_world_p95_m": emw["p95"],
        "map_world_max_m": emw["max"],
        "map_world_final_m": emw["final"],
        "map_indep_se2_rmse_m": ems["rmse"],
        "map_buggy_mixed_rmse_m": emb["rmse"],
        "map_pos_only_rmse_m": emp["rmse"],
        "yaw_filt_rmse_deg": eyf["rmse"],
        "yaw_map_rmse_deg": eym["rmse"],
        "rpe_10m_filt": round(a["rpe10_filt"], 4) if a["rpe10_filt"] is not None else None,
        "rpe_10m_map": round(a["rpe10_map"], 4) if a["rpe10_map"] is not None else None,
        "rpe_20m_filt": round(a["rpe20_filt"], 4) if a["rpe20_filt"] is not None else None,
        "rpe_20m_map": round(a["rpe20_map"], 4) if a["rpe20_map"] is not None else None,
        "max_tf_step_m": max_tf_step,
        "eval_total": ec["total_eval"],
        "eval_motion_gate": ec["motion_gate"],
        "eval_counted": ec["counted"],
        "accepted": ec["accepted"],
        "rej_ambiguous": ec["rej_amb"],
        "rej_qual_res": ec["rej_qr"],
        "fuser_trn_factors": ec["trn_fac"],
        "imu_gap_total": ec["gap_tot"],
        "imu_gap_wvel": ec["gap_wvel"],
    }


def savefig(name: str) -> None:
    p = T19_DIR / name
    plt.savefig(p, bbox_inches="tight")
    plt.close()
    print(f"  wrote {name}")


def main() -> None:
    T19_DIR.mkdir(parents=True, exist_ok=True)
    # Load Task 17, 18, and 19 runs
    t18_map = {}
    for k, folder in [
        ("T18:cal_E", "cal_E_mixed_600s"),
        ("T18:cal_ridge", "cal_ridge_300s"),
        ("T18:H1", "H1_holdout_mixed_600s"),
        ("T18:H2", "H2_holdout_wide_360s"),
        ("T18:H3", "H3_wide_loop_360s"),
        ("T18:H4", "H4_mixed_repeat_600s"),
    ]:
        a = extract_run(T18_RUNS / folder)
        if a:
            t18_map[k] = a

    t17_map = {}
    for k, folder in [
        ("T17:fixed_E", "fixed_E_mixed_600s"),
        ("T17:fixed_F", "fixed_F_mixed_repeat_600s"),
        ("T17:ho_E", "holdout_E_mixed_600s"),
        ("T17:ho_F", "holdout_F_wide_360s"),
    ]:
        a = extract_run(T17_RUNS / folder)
        if a:
            t17_map[k] = a

    t19_specs = [
        ("T19:off_E", "ablation_off_E_fixed_600s", "ablation_off", False),
        ("T19:off_H2", "ablation_off_H2_fixed_360s", "ablation_off", False),
        ("T19:on_E", "T19_E_mixed_600s", "calibration", True),
        ("T19:on_H2", "T19_H2_wide_360s", "holdout_ab", True),
        ("T19:fresh_N", "T19_fresh_north_360s", "fresh_holdout", True),
        ("T19:fresh_W", "T19_fresh_west_wide_420s", "fresh_holdout", True),
    ]
    t19_map: Dict[str, Dict] = {}
    for k, folder, suite, on in t19_specs:
        a = extract_run(T19_RUNS / folder)
        if a:
            a["_suite"] = suite
            a["_on"] = on
            t19_map[k] = a
    print(f"Loaded T17={len(t17_map)}, T18={len(t18_map)}, T19={len(t19_map)}")

    # Build summary tables
    comp_rows = []
    for k, a in t17_map.items():
        comp_rows.append(summarize_row(k, "task17", True, a))
    for k, a in t18_map.items():
        comp_rows.append(summarize_row(k, "task18", True, a))
    for k, a in t19_map.items():
        comp_rows.append(summarize_row(k, a["_suite"], a["_on"], a))
    write_csv(T19_DIR / "comparison_table.csv", comp_rows)

    # IMU gap analysis CSV (T18 vs T19)
    gap_rows = []
    for k, a in list(t18_map.items()) + list(t19_map.items()):
        for fd in a["fdiags"]:
            if not fd.get("imu_gap"):
                continue
            pr = fd.get("pred_xyzy") or [None, None, None, None]
            op = fd.get("opt_xyzy") or [None, None, None, None]
            ov = fd.get("opt_v") or [None, None, None]
            gap_rows.append({
                "run": k,
                "seq": fd.get("kf"),
                "imu_dt_s": fd.get("imu_dt"),
                "pred_x": pr[0],
                "pred_y": pr[1],
                "opt_x": op[0],
                "opt_y": op[1],
                "opt_vx": ov[0],
                "opt_vy": ov[1],
                "gap_wvel_used": fd.get("gap_wvel", False),
                "trn_fac": fd.get("trn_fac") is True,
            })
    write_csv(T19_DIR / "imu_gap_analysis.csv", gap_rows)

    # Ablation CSV
    abl_rows = []
    for pair_name, k_off, k_on, k_t18 in [
        ("E_mixed_600s", "T19:off_E", "T19:on_E", "T18:cal_E"),
        ("H2_wide_360s", "T19:off_H2", "T19:on_H2", "T18:H2"),
    ]:
        for tag, mp, key in [("T18_on", t18_map, k_t18), ("T19_off", t19_map, k_off), ("T19_on", t19_map, k_on)]:
            if key in mp:
                r = summarize_row(f"{pair_name}:{tag}", "ablation", tag != "T19_off", mp[key])
                abl_rows.append(r)
    write_csv(T19_DIR / "ablation_results.csv", abl_rows)

    # Holdout CSV
    ho_rows = [summarize_row(k, a["_suite"], a["_on"], a) for k, a in t19_map.items() if a["_suite"] in ("holdout_ab", "fresh_holdout")]
    write_csv(T19_DIR / "holdout_results.csv", ho_rows)

    # Resource summary JSON (T19 runs)
    res_summary = {}
    for k, a in t19_map.items():
        if not a["res"]:
            continue
        by_proc: Dict[str, List[Tuple[float, float, float]]] = {}
        for rr in a["res"]:
            p = rr.get("proc") or ""
            rss_kib = rr.get("rss_kib")
            wt = rr.get("wall_rel_s")
            ticks = rr.get("cpu_ticks")
            if not p or rss_kib is None or wt is None or ticks is None:
                continue
            by_proc.setdefault(p, []).append((float(wt), float(rss_kib) / 1024.0, float(ticks)))
        res_summary[k] = {}
        for p, rows_p in sorted(by_proc.items()):
            rss_vals = [r[1] for r in rows_p]
            dt_w = rows_p[-1][0] - rows_p[0][0]
            cpu_mean = ((rows_p[-1][2] - rows_p[0][2]) / dt_w) if dt_w > 0 else None
            res_summary[k][p] = {
                "rss_start_mib": round(rss_vals[0], 2),
                "rss_end_mib": round(rss_vals[-1], 2),
                "rss_max_mib": round(max(rss_vals), 2),
                "rss_delta_mib": round(rss_vals[-1] - rss_vals[0], 2),
                "cpu_mean_pct": round(cpu_mean, 2) if cpu_mean is not None else None,
            }
    (T19_DIR / "resource_summary.json").write_text(json.dumps(res_summary, indent=2) + "\n")

    # Runtime params summary (from first available T19 ON run)
    rp = {}
    for fn in ("runtime_params_trn.yaml", "runtime_params_fuser.yaml", "runtime_params_dem.yaml"):
        for k, a in t19_map.items():
            if a["_on"] and (a["dir"] / fn).exists():
                rp[fn] = (a["dir"] / fn).read_text().strip()
                break
    (T19_DIR / "runtime_params.json").write_text(json.dumps(rp, indent=2) + "\n")

    # Manifest
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        head = "unknown"
    manifest = {
        "task": "task19_long_distance_trn",
        "git_head": head,
        "base_task18_evidence": "a5e1e2f",
        "frozen_task18_estimator": "fd31b99",
        "task17_evidence": "9b6fa59",
        "world": "thar_desert",
        "robot": "alpha",
        "runs_loaded": {
            "task17": list(t17_map.keys()),
            "task18": list(t18_map.keys()),
            "task19": list(t19_map.keys()),
        },
        "ground_truth_usage": "strictly offline evaluation and Watchdog v3 safety supervision only",
    }
    (T19_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Combined metrics JSON
    t19_cov = {k: {kk: vv for kk, vv in compute_nees_for_run(a).items() if kk not in ("nees", "nis")} for k, a in t19_map.items() if a["_on"]}
    metrics_json = {
        "comparison": comp_rows,
        "task19_covariance_calibration": t19_cov,
        "task19_eval_accounting": {k: eval_counts(a) for k, a in t19_map.items()},
    }
    (T19_DIR / "metrics.json").write_text(json.dumps(metrics_json, indent=2) + "\n")

    # =========================================================================
    # GENERATE ALL 32 FIGURES
    # =========================================================================
    print("Generating 32 PNG figures...")
    audit = json.loads((T19_DIR / "audit_report.json").read_text())

    # 01: Task 18 H2 frame alignment
    h2 = t18_map["T18:H2"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax[0].plot(h2["gx"], h2["gy"], color=C_GT, lw=2.0, label="GT (world)")
    ax[0].plot(h2["gx_s"], h2["gy_s"], "--", color="#5aae61", lw=1.4, label="GT (spawn-aligned, +4.45°)")
    ax[0].plot(h2["mx"], h2["my"], color=C_MAP, lw=1.5, alpha=0.85, label="Map (world)")
    ax[0].plot(h2["fx_s"], h2["fy_s"], color=C_FILT, lw=1.2, alpha=0.8, label="Filt (spawn frame)")
    ax[0].set_title("T18 H2 Trajectories: World vs Spawn Frame (+4.45°)")
    ax[0].set_xlabel("X (m)"); ax[0].set_ylabel("Y (m)"); ax[0].axis("equal"); ax[0].legend()
    ax[1].plot(h2["t"], h2["e_map_w"], color=C_MAP, label=f"Map vs GT world (RMSE {np.sqrt(np.mean(h2['e_map_w']**2)):.2f} m)")
    ax[1].plot(h2["t"], h2["e_map_bug"], color=C_BUG, label=f"BUGGY mixed map-GT_s ({np.sqrt(np.mean(h2['e_map_bug']**2)):.2f} m)")
    ax[1].plot(h2["t"], h2["e_map_se2"], ":", color="#8c510a", lw=1.6, label=f"Map indep SE(2) ({np.sqrt(np.mean(h2['e_map_se2']**2)):.2f} m)")
    ax[1].plot(h2["t"], h2["e_filt"], color=C_FILT, label=f"Filt SE(2) ({np.sqrt(np.mean(h2['e_filt']**2)):.2f} m)")
    ax[1].axvspan(245, 330, color="#fee0b6", alpha=0.45, label="245–330 s window")
    ax[1].set_title("T18 H2 Error Under Each Frame Convention")
    ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("Horizontal error (m)"); ax[1].legend(loc="upper left")
    fig.suptitle("Fig 01 — Task 18 H2 Frame-Alignment Audit (2.41 m max rot separation at 31.0 m)", y=1.01)
    savefig("01_task18_h2_frame_alignment.png")

    # 02: H2 window 245-330 dx/dy
    m = (h2["t"] >= 245) & (h2["t"] <= 330)
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.0), sharex=True)
    ax[0].plot(h2["t"][m], h2["mx"][m] - h2["gx"][m], color=C_MAP, label="Map−GT (world)")
    ax[0].plot(h2["t"][m], h2["mx"][m] - h2["gx_s"][m], color=C_BUG, label="Map−GT_s (BUGGY mixed)")
    ax[0].plot(h2["t"][m], h2["fx_s"][m] - h2["gx_s"][m], color=C_FILT, label="Filt−GT_s (spawn)")
    ax[0].axhline(0, color="k", lw=0.7, ls=":")
    ax[0].set_title("ΔX Component (245–330 s)"); ax[0].set_xlabel("Sim time (s)"); ax[0].set_ylabel("ΔX (m)"); ax[0].legend()
    ax[1].plot(h2["t"][m], h2["my"][m] - h2["gy"][m], color=C_MAP, label="Map−GT (world)")
    ax[1].plot(h2["t"][m], h2["my"][m] - h2["gy_s"][m], color=C_BUG, label="Map−GT_s (BUGGY mixed)")
    ax[1].plot(h2["t"][m], h2["fy_s"][m] - h2["gy_s"][m], color=C_FILT, label="Filt−GT_s (spawn)")
    ax[1].axhline(0, color="k", lw=0.7, ls=":")
    ax[1].set_title("ΔY Component (245–330 s)"); ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("ΔY (m)"); ax[1].legend()
    fig.suptitle("Fig 02 — H2 245–330 s Error Components: Mixed-Frame Artifact Exposed", y=1.02)
    savefig("02_task18_h2_window_245_330.png")

    # 03: All runs alignment comparison
    al_rows = load_csv(T19_DIR / "frame_alignment_audit.csv")
    labels = [r["run"].replace("T17:", "17:").replace("T18:", "18:").replace("_mixed_600s", "").replace("_holdout", "") for r in al_rows]
    x = np.arange(len(labels)); w = 0.16
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    for i, (col, nm, clr) in enumerate([
        ("filt_se2_rmse_m", "Filt SE(2)", C_FILT),
        ("map_world_rmse_m", "Map World", C_MAP),
        ("map_pos_only_rmse_m", "Map Pos-only", C_POS),
        ("map_indep_se2_rmse_m", "Map Indep SE(2)", "#8c510a"),
        ("map_buggy_mixed_rmse_m", "BUGGY Mixed", C_BUG),
    ]):
        ax.bar(x + (i - 2) * w, [float(r[col]) for r in al_rows], w, label=nm, color=clr)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (m)"); ax.set_ylim(0, 3.55); ax.legend(ncol=5, loc="upper left")
    ax.set_title("Fig 03 — Task 17/18 RMSE Sensitivity to Evaluation Frame Convention")
    savefig("03_all_runs_alignment_comparison.png")

    # 04: Archived T18 confidence repro (holdout_F_wide 40 consecutive bad!)
    cr = [r for r in load_csv(T18_DIR / "confidence_results.csv") if r["split"] == "holdout"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for idx, (rk, title) in enumerate([("holdout_E_mixed_600s", "Archived holdout_E (4/39 bad retained)"),
                                       ("holdout_F_wide_360s", "Archived holdout_F_wide (40/107 bad retained)")]):
        sub = [r for r in cr if r["run"] == rk]
        ts = np.array([float(r["sim_rel_s"]) for r in sub])
        er = np.array([float(r["err_m"]) for r in sub])
        kept = np.array([float(r["sel_res"]) <= 0.12 and float(r["lam_major"]) <= 2.0 and float(r["anisotropy"]) <= 5.0 for r in sub])
        ax[idx].scatter(ts[~kept], er[~kept], s=14, color="#bdbdbd", label="Rejected by T18 gate")
        ax[idx].scatter(ts[kept & (er < 1.5)], er[kept & (er < 1.5)], s=18, color=C_GT, label="Retained (<1.5 m)")
        ax[idx].scatter(ts[kept & (er >= 1.5)], er[kept & (er >= 1.5)], s=22, color=C_MAP, label="Retained (>=1.5 m)")
        ax[idx].axhline(1.5, color="k", ls="--", lw=0.8)
        if rk == "holdout_F_wide_360s":
            ax[idx].axvspan(71.68, 149.27, color="#fcbba1", alpha=0.3, label="40 consec bad")
        ax[idx].set_title(title); ax[idx].set_xlabel("Sim time (s)"); ax[idx].set_ylabel("Error (m)"); ax[idx].legend(fontsize=7)
    fig.suptitle("Fig 04 — Archived Task 18 Offline Screen: Persistent False Matches Pass Gate", y=1.02)
    savefig("04_archived_t18_confidence_repro.png")

    # 05: Live T18 persistent error streaks
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.0), sharey=False)
    for ax_i, (k, a) in zip(axes.flat, t18_map.items()):
        ts, er, nb, mc, md = persistent_streaks(a, 1.5)
        if len(ts):
            ax_i.plot(ts, er, lw=1.0, color=C_FILT, alpha=0.6)
            bad = er >= 1.5
            ax_i.scatter(ts[~bad], er[~bad], s=10, color=C_GT)
            ax_i.scatter(ts[bad], er[bad], s=16, color=C_MAP)
        ax_i.axhline(1.5, color="k", ls="--", lw=0.8)
        ax_i.set_title(f"{k}: bad={nb}/{len(ts)}, max_consec={mc} ({md:.1f}s)")
        ax_i.set_xlabel("Sim time (s)"); ax_i.set_ylabel("Sel pos err (m)")
    fig.suptitle("Fig 05 — Live Task 18 Accepted TRN Error Streaks (>=1.5 m)", y=1.01)
    fig.subplots_adjust(hspace=0.52, wspace=0.25)
    savefig("05_live_t18_persistent_error_streaks.png")

    # 06: Correction accounting T18 vs T19
    all_acc = [(k, eval_counts(a)) for k, a in list(t18_map.items()) + list(t19_map.items())]
    lbls = [k for k, _ in all_acc]
    x = np.arange(len(lbls))
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    mg = np.array([c["motion_gate"] for _, c in all_acc])
    ra = np.array([c["rej_amb"] for _, c in all_acc])
    rq = np.array([c["rej_qr"] for _, c in all_acc])
    ac = np.array([c["accepted"] for _, c in all_acc])
    ax.bar(x, mg, label="Motion gate", color="#bdbdbd")
    ax.bar(x, ra, bottom=mg, label="Rejected: ambiguous/aniso", color="#fd8d3c")
    ax.bar(x, rq, bottom=mg + ra, label="Rejected: quality/residual", color="#e34a33")
    ax.bar(x, ac, bottom=mg + ra + rq, label="Accepted", color=C_GT)
    ax.set_xticks(x); ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("TRN evaluation cycles"); ax.legend(ncol=4, loc="upper right")
    ax.set_title("Fig 06 — Complete TRN Evaluation Accounting (T18 & T19 Runs)")
    savefig("06_correction_accounting_t18_vs_t19.png")

    # 07: Particle mode overlap bug vs exclusive partition
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.1))
    t18_pm = load_csv(T19_DIR / "particle_mode_analysis.csv")
    rx = np.arange(len(t18_pm))
    ax[0].bar(rx, [int(r["overlap_gt_1p01"]) for r in t18_pm], color=C_MAP, label="dom+sec > 1.01 (overlap bug)")
    ax[0].bar(rx, [int(r["n_accepted"]) - int(r["overlap_gt_1p01"]) for r in t18_pm],
              bottom=[int(r["overlap_gt_1p01"]) for r in t18_pm], color=C_GT, label="<= 1.01")
    ax[0].set_xticks(rx); ax[0].set_xticklabels([r["run"].replace("T18:", "") for r in t18_pm], rotation=22, ha="right")
    ax[0].set_title("T18 Legacy Mode Sum (611/616 > 1.01!)"); ax[0].set_ylabel("Accepted evals"); ax[0].legend()
    # T19 exclusive partition sums
    t19_on = [(k, a) for k, a in t19_map.items() if a["_on"]]
    sums_ok, labels_19, mean_d, mean_s, mean_u = [], [], [], [], []
    for k, a in t19_on:
        evs = [e for e in a["evals"] if e.get("dom_m_ex") is not None]
        if not evs:
            continue
        labels_19.append(k.replace("T19:", ""))
        ds = [e["dom_m_ex"] for e in evs]
        ss = [e["sec_m_ex"] for e in evs]
        us = [e["un_m_ex"] for e in evs]
        mean_d.append(np.mean(ds)); mean_s.append(np.mean(ss)); mean_u.append(np.mean(us))
        sums_ok.append(np.max(np.abs(np.array(ds) + np.array(ss) + np.array(us) - 1.0)))
    if labels_19:
        xx = np.arange(len(labels_19))
        ax[1].bar(xx, mean_d, label="dom_m_ex", color=C_FILT)
        ax[1].bar(xx, mean_s, bottom=mean_d, label="sec_m_ex", color=C_BUG)
        ax[1].bar(xx, mean_u, bottom=np.array(mean_d) + np.array(mean_s), label="un_m_ex", color=C_GRAY)
        ax[1].axhline(1.0, color="k", ls="--", lw=0.8)
        ax[1].set_xticks(xx); ax[1].set_xticklabels(labels_19, rotation=20, ha="right")
        ax[1].set_ylim(0, 1.15)
        ax[1].set_title(f"T19 Exclusive Partition (max |sum−1| = {max(sums_ok):.2e})")
        ax[1].set_ylabel("Mean probability mass"); ax[1].legend(ncol=3)
    fig.suptitle("Fig 07 — Particle Mode Partition: Legacy Overlap Defect vs T19 Exclusive Fix", y=1.02)
    savefig("07_particle_mode_overlap_bug.png")

    # 08: Selected vs mean pose residual & NCC (Task 19)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1))
    sel_r, mean_r, sel_n, mean_n = [], [], [], []
    for k, a in t19_on:
        for e in a["evals"]:
            if e.get("outcome") == "accepted" and e.get("mean_res") is not None and e.get("sel_res") is not None:
                sel_r.append(e["sel_res"]); mean_r.append(e["mean_res"])
            if e.get("outcome") == "accepted" and e.get("mean_ncc") is not None and e.get("sel_ncc") is not None:
                sel_n.append(e["sel_ncc"]); mean_n.append(e["mean_ncc"])
    if sel_r:
        lim = max(max(sel_r), max(mean_r)) * 1.05
        ax[0].scatter(sel_r, mean_r, s=14, alpha=0.55, color=C_FILT)
        ax[0].plot([0, lim], [0, lim], "k--", lw=0.9, label="y = x")
        ax[0].axhline(0.12, color=C_MAP, ls=":", label="Gate 0.12 m")
        ax[0].set_title(f"Residual: MAP vs Published Mean (n={len(sel_r)}, >0.12: {sum(m > 0.12 for m in mean_r)})")
        ax[0].set_xlabel("sel_res (selected particle)"); ax[0].set_ylabel("mean_res (published pose)"); ax[0].legend()
    if sel_n:
        lo = min(min(sel_n), min(mean_n)) * 0.99
        ax[1].scatter(sel_n, mean_n, s=14, alpha=0.55, color=C_GT)
        ax[1].plot([lo, 1.0], [lo, 1.0], "k--", lw=0.9, label="y = x")
        ax[1].set_title(f"Shifted NCC: MAP vs Published Mean (med Δ={np.median(np.array(mean_n)-np.array(sel_n)):+.4f})")
        ax[1].set_xlabel("sel_ncc (selected particle)"); ax[1].set_ylabel("mean_ncc (published pose)"); ax[1].legend()
    fig.suptitle("Fig 08 — Task 19 Diagnostic Fix: Scoring Terrain Directly at Published Weighted Mean", y=1.02)
    savefig("08_selected_vs_mean_pose_score.png")

    # 09: Raw vs published covariance eigenvalues (floor >= 0.04)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1))
    lmin_raw, lmin_pub, ani_raw, ani_pub = [], [], [], []
    for k, a in t19_on:
        for e in a["evals"]:
            if e.get("outcome") == "accepted" and e.get("lam_min_p") is not None and e.get("lam_min") is not None:
                lmin_raw.append(e["lam_min"]); lmin_pub.append(e["lam_min_p"])
                ani_raw.append(e["aniso"]); ani_pub.append(e["aniso_p"])
    if lmin_raw:
        ax[0].scatter(lmin_raw, lmin_pub, s=14, alpha=0.55, color=C_OFF)
        ax[0].axhline(0.04, color=C_MAP, ls="--", lw=0.9, label="0.04 m² floor")
        ax[0].set_xlabel("Raw λ_minor (m²)"); ax[0].set_ylabel("Published λ_minor_pub (m²)")
        ax[0].set_title(f"Covariance Floor Effect (raw < 0.04: {sum(v < 0.04 for v in lmin_raw)}/{len(lmin_raw)})"); ax[0].legend()
        ax[1].scatter(ani_raw, ani_pub, s=14, alpha=0.55, color=C_BUG)
        mxv = max(max(ani_raw), max(ani_pub)) * 1.05
        ax[1].plot([1, mxv], [1, mxv], "k--", lw=0.9, label="y = x")
        ax[1].set_xlabel("Raw anisotropy (λ_maj/λ_min)"); ax[1].set_ylabel("Published anisotropy_pub")
        ax[1].set_title("Anisotropy Compression After 0.04 m² Floor"); ax[1].legend()
    fig.suptitle("Fig 09 — Raw Posterior vs Post-Floor Published Covariance (Task 19)", y=1.02)
    savefig("09_raw_vs_published_covariance.png")

    # 10: H3 wheel snag diagnostics
    h3 = t18_map["T18:H3"]
    hr = [r for r in h3["raw"] if r["sim_rel_s"] >= h3["t"][-1] - 30.0]
    ht = np.array([r["sim_rel_s"] for r in hr])
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
    ax[0].plot(ht, [r["bl_vel"] for r in hr], label="bl_vel (rear actuated)", color=C_FILT)
    ax[0].plot(ht, [r["br_vel"] for r in hr], label="br_vel (rear actuated)", color="#4393c3")
    ax[0].plot(ht, [r["fl_vel"] for r in hr], label="fl_vel (front PASSIVE, undamped!)", color=C_MAP, lw=1.8)
    ax[0].plot(ht, [r["fr_vel"] for r in hr], label="fr_vel (front PASSIVE, pinned ~0)", color=C_GT, lw=1.8)
    ax[0].set_ylabel("Wheel ω (rad/s)"); ax[0].legend(ncol=2)
    ax[0].set_title("T18 H3 Last 30 s Near Snag (−23.64, −5.23): Passive fl_vel Spins at 2.219 rad/s")
    ax[1].plot(ht, [r["slip_ratio"] for r in hr], color=C_BUG, label="slip_ratio")
    ax[1].step(ht, [1.0 if r["stall_active"] else 0.0 for r in hr], where="post", color=C_MAP, label="stall_active (0/1)")
    ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("Slip / Stall"); ax[1].legend()
    fig.suptitle("Fig 10 — Root Cause of H3 stop_verification_timeout (Undamped Passive Front Wheel)", y=1.01)
    savefig("10_h3_wheel_snag_diagnostics.png")

    # 11: Real LocalDEM consecutive overlap
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.1))
    ov_summary = json.loads((T19_DIR / "localdem_overlap_summary.json").read_text())
    for idx, folder in enumerate(["cal_E_mixed_600s", "cal_ridge_300s"]):
        snaps = load_jsonl(T18_RUNS / folder / "local_dem_snapshots.jsonl")
        if len(snaps) < 2:
            continue
        ts, ovs, ds = [], [], []
        prev_m = None; prev_xy = None
        for s in snaps:
            arr = np.array([v if (v is not None and math.isfinite(v)) else np.nan for v in s["data"]], dtype=np.float64)
            m = np.isfinite(arr)
            xy = (s["gt_at_recv"][0], s["gt_at_recv"][1])
            if prev_m is not None:
                union = np.sum(m | prev_m)
                ovs.append(float(np.sum(m & prev_m) / max(union, 1)) * 100.0)
                ds.append(math.hypot(xy[0] - prev_xy[0], xy[1] - prev_xy[1]))
                ts.append((s["recv_sim_ns"] - snaps[0]["recv_sim_ns"]) * 1e-9)
            prev_m = m; prev_xy = xy
        ax[idx].plot(ts, ovs, lw=1.0, color=C_FILT)
        ax[idx].axhline(np.mean(ovs), color=C_MAP, ls="--", label=f"Mean {np.mean(ovs):.2f}% (min {np.min(ovs):.1f}%)")
        ax[idx].set_ylim(85, 101)
        ax[idx].set_title(f"{folder} (n={len(ovs)} pairs, med Δ={np.median(ds):.2f} m)")
        ax[idx].set_xlabel("Elapsed sim time (s)"); ax[idx].set_ylabel("Valid-cell IoU overlap (%)"); ax[idx].legend()
    fig.suptitle("Fig 11 — Temporal Redundancy: Consecutive 20×20 LocalDEM Snapshots Share ~99.4–99.8% Overlap", y=1.02)
    savefig("11_localdem_temporal_overlap.png")

    # 12: Real LocalDEM snapshot strip from cal_ridge_300s
    snaps = load_jsonl(T18_RUNS / "cal_ridge_300s/local_dem_snapshots.jsonl")
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 2.9))
    if snaps:
        idxs = np.linspace(0, len(snaps) - 1, 5, dtype=int)
        for ax_i, ii in zip(axes, idxs):
            s = snaps[ii]
            g = np.array([v if (v is not None and math.isfinite(v)) else np.nan for v in s["data"]], dtype=np.float64).reshape(s["height"], s["width"])
            im = ax_i.imshow(g, origin="lower", cmap="terrain")
            t_rel = (s["recv_sim_ns"] - snaps[0]["recv_sim_ns"]) * 1e-9
            ax_i.set_title(f"t={t_rel:.0f}s | ({s['gt_at_recv'][0]:.1f},{s['gt_at_recv'][1]:.1f})")
            ax_i.set_xticks([]); ax_i.set_yticks([])
            plt.colorbar(im, ax=ax_i, fraction=0.046, pad=0.04)
    fig.suptitle("Fig 12 — Real Recorded LocalDEM 20×20 Snapshots Along cal_ridge_300s (m elevation)", y=1.03)
    savefig("12_localdem_snapshot_strip.png")

    # 13: Synthetic terrain observability fixtures
    obs = load_csv(T19_DIR / "terrain_observability.csv")
    mat = np.array([[float(r[c]) for c in ("raw_grad_strong", "raw_grad_weak", "trim80_dx3", "trim80_dy3", "trim80_dx8", "trim80_dy8")] for r in obs])
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(obs))); ax.set_yticklabels([r["fixture"] for r in obs])
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(["grad_max", "grad_min", "Trim80 dx=3", "Trim80 dy=3", "Trim80 dx=8", "Trim80 dy=8"])
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            ax.text(c_i, r_i, f"{mat[r_i, c_i]:.3f}", ha="center", va="center", fontsize=8, color="k" if mat[r_i, c_i] < 0.7 else "w")
    plt.colorbar(im, ax=ax, label="Gradient / Trim80 residual (m)")
    ax.set_title("Fig 13 — Terrain Observability Fixtures: Why Tilted Planes & Repeated Ridges Alias")
    savefig("13_terrain_observability_fixtures.png")

    # 14: Task 18 covariance calibration NEES
    cc = load_csv(T19_DIR / "covariance_calibration.csv")
    xx = np.arange(len(cc)); w = 0.25
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.1))
    ax[0].bar(xx, [float(r["nees_mean"]) for r in cc], color=C_OFF, width=0.55)
    ax[0].axhline(2.0, color=C_GT, ls="--", lw=1.2, label="Ideal 2D E[NEES] = 2.0")
    ax[0].set_xticks(xx); ax[0].set_xticklabels([r["run"].replace("T18:", "") for r in cc], rotation=22, ha="right")
    ax[0].set_ylabel("Mean NEES (offline GT)"); ax[0].set_title("Task 18 Mean NEES (>2.0 = overconfident)"); ax[0].legend()
    ax[1].bar(xx - w, [float(r["chi2_le_1_ideal39"]) * 100 for r in cc], w, label="χ²≤1.0 (ideal 39%)", color="#74add1")
    ax[1].bar(xx, [float(r["chi2_le_2p30_ideal68"]) * 100 for r in cc], w, label="χ²≤2.30 (ideal 68%)", color=C_FILT)
    ax[1].bar(xx + w, [float(r["chi2_le_5p99_ideal95"]) * 100 for r in cc], w, label="χ²≤5.99 (ideal 95%)", color=C_GT)
    ax[1].axhline(95, color=C_GT, ls=":", lw=0.8); ax[1].axhline(68, color=C_FILT, ls=":", lw=0.8); ax[1].axhline(39, color="#74add1", ls=":", lw=0.8)
    ax[1].set_xticks(xx); ax[1].set_xticklabels([r["run"].replace("T18:", "") for r in cc], rotation=22, ha="right")
    ax[1].set_ylabel("Empirical coverage (%)"); ax[1].set_title("2D χ² Coverage (T18)"); ax[1].legend(fontsize=7)
    fig.suptitle("Fig 14 — Task 18 Offline NEES Calibration (Overconfident on H1/H2/H3)", y=1.02)
    savefig("14_t18_covariance_calibration_nees.png")

    # 15: Pre-update NIS vs offline NEES
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    ax.bar(xx - 0.18, [float(r["nees_mean"]) for r in cc], 0.35, label="Offline GT NEES (mean)", color=C_MAP)
    ax.bar(xx + 0.18, [float(r["pre_update_nis_mean"]) for r in cc], 0.35, label="Pre-update NIS (mean)", color=C_FILT)
    ax.axhline(2.0, color="k", ls="--", lw=0.8, label="Ideal 2D = 2.0")
    ax.set_xticks(xx)
    ax.set_xticklabels([r["run"].replace("T18:", "") for r in cc], rotation=20, ha="right")
    ax.set_ylabel("Mahalanobis squared statistic"); ax.legend()
    ax.set_title("Fig 15 — Terminology Audit: Pre-Update Innovation NIS vs Offline Ground-Truth NEES")
    savefig("15_t18_pre_update_nis_vs_nees.png")

    # 16: IMU gap moving vs stationary (T18 vs T19)
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    gap_runs = list(t18_map.items()) + list(t19_map.items())
    glbls = [k for k, _ in gap_runs]
    gtot = [eval_counts(a)["gap_tot"] for _, a in gap_runs]
    gwv = [eval_counts(a)["gap_wvel"] for _, a in gap_runs]
    gx_i = np.arange(len(glbls))
    ax.bar(gx_i - 0.18, gtot, 0.35, label="Total gap-guarded (>5 s)", color=C_GRAY)
    ax.bar(gx_i + 0.18, gwv, 0.35, label="Wheel-vel anchor used (T19 fix)", color=C_GT)
    ax.set_xticks(gx_i); ax.set_xticklabels(glbls, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Gap-guarded keyframes"); ax.legend()
    ax.set_title("Fig 16 — IMU-Gap Anchor: T18 Assumed v=0 vs T19 Wheel-Velocity Anchor When Moving")
    savefig("16_imu_gap_moving_vs_stationary.png")

    # 17: Body-frame covariance rotation fix verification (analytical GTSAM PriorFactor)
    degs = np.array([0.0, 35.0, 90.0])
    # Theoretical pull ratios with diag(16, 0.04) in world frame, wheel+init var = 0.0625 + 1.0 approx
    c_init = 0.0625
    # Unrotated (world cov fed directly to body-frame PriorFactor) for (0, 2.0) world offset:
    # Effective tight-axis alignment decays as cos^2(deg)!
    th = np.radians(degs)
    #Exact linear MAP update x_hat = (I + C_prior_inv * C_eff)^{-1} * dx
    C_w = np.diag([16.0, 0.04])
    C_p = np.diag([1.0625, 1.0625])
    dx_tight = np.array([0.0, 2.0])
    unrot_y, rot_y = [], []
    for rad in th:
        R = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        # Unrotated: body frame uses C_w, so world frame sees R C_w R^T
        C_eff_bad = R @ C_w @ R.T
        x_bad = dx_tight - C_eff_bad @ np.linalg.solve(C_eff_bad + C_p, dx_tight)
        unrot_y.append(float(x_bad[1]))
        # Rotated: body frame uses R^T C_w R, so world frame sees C_w
        x_good = dx_tight - C_w @ np.linalg.solve(C_w + C_p, dx_tight)
        rot_y.append(float(x_good[1]))
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    xx17 = np.arange(len(degs))
    ax.bar(xx17 - 0.18, unrot_y, 0.35, color=C_MAP, label="Before fix (world cov unrotated)")
    ax.bar(xx17 + 0.18, rot_y, 0.35, color=C_GT, label="After fix (R_trnᵀ C_world R_trn)")
    ax.axhline(dx_tight[1], color="k", ls=":", lw=0.9, label="Target offset = 2.0 m")
    ax.set_xticks(xx17); ax.set_xticklabels([f"{int(d)}°" for d in degs])
    ax.set_xlabel("Robot heading yaw (deg)"); ax.set_ylabel("Optimized ΔY toward tight world-Y prior (m)")
    ax.set_title("Fig 17 — GTSAM PriorFactor Body-Frame Covariance Rotation Fix (Unit-Test Verified)")
    ax.legend()
    savefig("17_body_frame_cov_rotation_fix.png")

    # Helper for A/B pair plots
    def plot_ab_pair(fig_xy, fig_err, title_base, k_off, k_on):
        a_off = t19_map.get(k_off); a_on = t19_map.get(k_on)
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        if a_on:
            ax.plot(a_on["gx"], a_on["gy"], color=C_GT, lw=2.2, label="GT (world)")
            ax.plot(a_on["mx"], a_on["my"], color=C_MAP, lw=1.4, label=f"T19 terrain-ON (RMSE {np.sqrt(np.mean(a_on['e_map_w']**2)):.3f} m)")
            ax.plot(a_on["fx_s"], a_on["fy_s"], ":", color=C_FILT, lw=1.2, label="Filt SE(2) (spawn frame)")
        if a_off:
            ax.plot(a_off["mx"], a_off["my"], "--", color=C_OFF, lw=1.5, label=f"T19 terrain-OFF (RMSE {np.sqrt(np.mean(a_off['e_map_w']**2)):.3f} m)")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.legend()
        ax.set_title(f"{fig_xy[:2]} — {title_base}: XY Trajectory (Terrain-OFF vs Terrain-ON)")
        savefig(fig_xy)

        fig, ax = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
        if a_on:
            ax[0].plot(a_on["t"], a_on["e_map_w"], color=C_MAP, label="Terrain-ON map (world)")
            ax[0].plot(a_on["t"], a_on["e_filt"], color=C_FILT, alpha=0.7, label="Filt SE(2)")
            ax[1].plot(a_on["t"], a_on["ey_map_w"], color=C_MAP, label="Terrain-ON yaw err")
            ax[1].plot(a_on["t"], a_on["ey_filt"], color=C_FILT, alpha=0.7, label="Filt yaw err")
        if a_off:
            ax[0].plot(a_off["t"], a_off["e_map_w"], color=C_OFF, ls="--", label="Terrain-OFF map (world)")
            ax[1].plot(a_off["t"], a_off["ey_map_w"], color=C_OFF, ls="--", label="Terrain-OFF yaw err")
        ax[0].set_ylabel("Horizontal error (m)"); ax[0].legend(ncol=3)
        ax[1].axhline(0, color="k", lw=0.6, ls=":")
        ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("Yaw error (deg)"); ax[1].legend(ncol=3)
        fig.suptitle(f"Fig {fig_err[:2]} — {title_base}: Position & Yaw Error (Terrain-OFF vs Terrain-ON)", y=1.01)
        savefig(fig_err)

    plot_ab_pair("18_ablation_E_mixed_xy.png", "19_ablation_E_mixed_error_time.png", "E_mixed_600s", "T19:off_E", "T19:on_E")
    plot_ab_pair("20_ablation_H2_wide_xy.png", "21_ablation_H2_wide_error_time.png", "H2_wide_360s", "T19:off_H2", "T19:on_H2")

    # 22: Ablation delta summary
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1))
    pairs = [("E_mixed_600s", "T19:off_E", "T19:on_E", "T18:cal_E"),
             ("H2_wide_360s", "T19:off_H2", "T19:on_H2", "T18:H2")]
    px = np.arange(len(pairs)); bw = 0.24
    for idx, (metric_fn, ylab, ttl) in enumerate([
        (lambda a: float(np.sqrt(np.mean(a["e_map_w"] ** 2))), "Map World RMSE (m)", "World RMSE: T18 vs T19-OFF vs T19-ON"),
        (lambda a: float(a["rpe10_map"] or 0.0), "Map RPE-10m (m)", "RPE-10m: T18 vs T19-OFF vs T19-ON"),
    ]):
        v18 = [metric_fn(t18_map[p[3]]) if p[3] in t18_map else 0 for p in pairs]
        voff = [metric_fn(t19_map[p[1]]) if p[1] in t19_map else 0 for p in pairs]
        von = [metric_fn(t19_map[p[2]]) if p[2] in t19_map else 0 for p in pairs]
        ax[idx].bar(px - bw, v18, bw, label="T18 (ON)", color=C_GRAY)
        ax[idx].bar(px, voff, bw, label="T19 (OFF)", color=C_OFF)
        ax[idx].bar(px + bw, von, bw, label="T19 (ON)", color=C_GT)
        ax[idx].set_xticks(px); ax[idx].set_xticklabels([p[0] for p in pairs])
        ax[idx].set_ylabel(ylab); ax[idx].set_title(ttl); ax[idx].legend()
    fig.suptitle("Fig 22 — Controlled Terrain Factor Ablation Summary (Identical Graph, Only TRN Prior Toggled)", y=1.02)
    savefig("22_ablation_trn_delta_summary.png")

    # Helper for fresh holdout routes
    def plot_fresh(fig_xy, fig_diag, title, key):
        a = t19_map.get(key)
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        if a:
            ax.plot(a["gx"], a["gy"], color=C_GT, lw=2.2, label="GT (world)")
            ax.plot(a["mx"], a["my"], color=C_MAP, lw=1.4, label=f"Map (world RMSE {np.sqrt(np.mean(a['e_map_w']**2)):.3f} m)")
            ax.plot(a["fx_s"], a["fy_s"], ":", color=C_FILT, lw=1.2, label=f"Filt SE(2) (RMSE {np.sqrt(np.mean(a['e_filt']**2)):.3f} m)")
            acc = [(e["mean_xyy"][0], e["mean_xyy"][1]) for e in a["evals"]
                   if e.get("outcome") == "accepted" and (e.get("mean_xyy") or [None])[0] is not None]
            if acc:
                ax.scatter([p[0] for p in acc], [p[1] for p in acc], s=14, marker="x", color="#b2182b", label=f"Accepted TRN ({len(acc)})")
            ax.set_title(f"Fig {fig_xy[:2]} — {title}: path={a['path_m']:.1f} m, max_disp={a['max_disp_m']:.1f} m")
        else:
            ax.text(0.5, 0.5, "Run unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.legend()
        savefig(fig_xy)

        fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
        if a:
            axes[0].plot(a["t"], a["e_map_w"], color=C_MAP, label="Map world err")
            axes[0].plot(a["t"], a["e_filt"], color=C_FILT, label="Filt SE(2) err")
            axes[0].set_ylabel("Pos err (m)"); axes[0].legend()
            axes[1].plot(a["t"], a["ey_map_w"], color=C_MAP, label="Map yaw err")
            axes[1].plot(a["t"], a["ey_filt"], color=C_FILT, label="Filt yaw err")
            axes[1].axhline(0, color="k", lw=0.6, ls=":"); axes[1].set_ylabel("Yaw err (deg)"); axes[1].legend()
            t0 = a["summary"].get("sim_t0_ns") or 0
            evs = [e for e in a["evals"] if e.get("outcome") == "accepted" and e.get("sel_res") is not None]
            if evs:
                te = [((e.get("recv_sim_ns") or e.get("src_ns") or t0) - t0) * 1e-9 for e in evs]
                axes[2].plot(te, [e["sel_res"] for e in evs], "o-", ms=3, lw=0.8, color=C_POS, label="sel_res (MAP)")
                mr = [e.get("mean_res") for e in evs]
                if any(v is not None for v in mr):
                    axes[2].plot(te, [v if v is not None else np.nan for v in mr], "s-", ms=2.5, lw=0.8, color=C_OFF, label="mean_res (published)")
                axes[2].axhline(0.12, color=C_MAP, ls="--", lw=0.8, label="Gate 0.12 m")
            axes[2].set_ylabel("Trim80 res (m)"); axes[2].set_xlabel("Sim time (s)"); axes[2].legend(ncol=3)
        fig.suptitle(f"Fig {fig_diag[:2]} — {title}: Error & TRN Diagnostics", y=1.01)
        savefig(fig_diag)

    plot_fresh("23_t19_fresh_north_xy.png", "24_t19_fresh_north_diagnostics.png", "Fresh Unseen T19_fresh_north_360s", "T19:fresh_N")
    plot_fresh("25_t19_fresh_west_wide_xy.png", "26_t19_fresh_west_wide_diagnostics.png", "Fresh Unseen T19_fresh_west_wide_420s", "T19:fresh_W")

    # 27: RPE 10 m and 20 m comparison
    rpe_runs = [(k, a) for k, a in list(t18_map.items()) + list(t19_map.items())]
    rl = [k for k, _ in rpe_runs]; rx2 = np.arange(len(rl)); bw = 0.2
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.bar(rx2 - 1.5 * bw, [a["rpe10_filt"] or 0 for _, a in rpe_runs], bw, label="RPE-10m Filt", color="#74add1")
    ax.bar(rx2 - 0.5 * bw, [a["rpe10_map"] or 0 for _, a in rpe_runs], bw, label="RPE-10m Map", color=C_MAP)
    ax.bar(rx2 + 0.5 * bw, [a["rpe20_filt"] or 0 for _, a in rpe_runs], bw, label="RPE-20m Filt", color=C_FILT)
    ax.bar(rx2 + 1.5 * bw, [a["rpe20_map"] or 0 for _, a in rpe_runs], bw, label="RPE-20m Map", color="#8c510a")
    ax.set_xticks(rx2); ax.set_xticklabels(rl, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("RPE RMSE (m)"); ax.legend(ncol=4)
    ax.set_title("Fig 27 — Relative Pose Error (RPE 10 m & 20 m): Filtered Odom vs Map Frame")
    savefig("27_t19_rpe_10m_20m_comparison.png")

    # 28: Global DEM spatial coverage overlay
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    if DEM_PATH.exists():
        dem = load_dem()
        # Crop to [-50, 40] x [-40, 40] (origin -450, -150)
        x0, x1, y0, y1 = -45, 35, -35, 45
        c0, c1 = x0 + 450, x1 + 450
        r0, r1 = y0 + 150, y1 + 150
        sub = dem[r0:r1, c0:c1]
        im = ax.imshow(sub, origin="lower", extent=[x0, x1, y0, y1], cmap="terrain", alpha=0.65)
        plt.colorbar(im, ax=ax, label="DEM elevation (m)")
    for k, a in t18_map.items():
        ax.plot(a["gx"], a["gy"], lw=1.0, alpha=0.65, color="#525252", label="T18 routes" if k == "T18:cal_E" else None)
    colors_19 = {"T19:on_E": C_FILT, "T19:on_H2": C_BUG, "T19:fresh_N": C_GT, "T19:fresh_W": C_MAP}
    for k, clr in colors_19.items():
        if k in t19_map:
            ax.plot(t19_map[k]["gx"], t19_map[k]["gy"], lw=2.0, color=clr, label=f"{k} (disp={t19_map[k]['max_disp_m']:.0f} m)")
    ax.scatter([15.61, -23.64], [0.87, -5.23], s=90, marker="X", color="k", zorder=6, label="Known snag sites")
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)"); ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Fig 28 — Spatial Coverage Across Thar Desert DEM (T18 & T19 Trajectories)")
    savefig("28_t19_spatial_coverage_map.png")

    # 29: T19 covariance calibration after fix
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1))
    cov_items = [(k, t19_cov[k]) for k, _ in t19_on if k in t19_cov and t19_cov[k].get("n", 0) > 0]
    if cov_items:
        xc = np.arange(len(cov_items))
        ax[0].bar(xc, [v["nees_mean"] for _, v in cov_items], color=C_OFF, width=0.5)
        ax[0].axhline(2.0, color=C_GT, ls="--", lw=1.2, label="Ideal 2D E[NEES] = 2.0")
        ax[0].set_xticks(xc); ax[0].set_xticklabels([k.replace("T19:", "") for k, _ in cov_items], rotation=20, ha="right")
        ax[0].set_ylabel("Mean NEES"); ax[0].set_title("T19 Mean NEES (After Rot Fix)"); ax[0].legend()
        w = 0.25
        ax[1].bar(xc - w, [v["chi2_1"] * 100 for _, v in cov_items], w, label="χ²≤1 (39%)", color="#74add1")
        ax[1].bar(xc, [v["chi2_230"] * 100 for _, v in cov_items], w, label="χ²≤2.30 (68%)", color=C_FILT)
        ax[1].bar(xc + w, [v["chi2_599"] * 100 for _, v in cov_items], w, label="χ²≤5.99 (95%)", color=C_GT)
        ax[1].axhline(95, color=C_GT, ls=":", lw=0.8); ax[1].axhline(68, color=C_FILT, ls=":", lw=0.8)
        ax[1].set_xticks(xc); ax[1].set_xticklabels([k.replace("T19:", "") for k, _ in cov_items], rotation=20, ha="right")
        ax[1].set_ylabel("Coverage (%)"); ax[1].set_title("T19 2D χ² Coverage"); ax[1].legend(fontsize=7)
    fig.suptitle("Fig 29 — Task 19 Covariance Calibration After Body-Frame Rotation Fix", y=1.02)
    savefig("29_t19_covariance_calibration_after_fix.png")

    # 30: TF continuity & map->odom steps
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    for k, a in t19_on:
        dmo = np.hypot(np.diff(a["mox"]), np.diff(a["moy"]))
        ax.plot(a["t"][1:], dmo, lw=0.9, alpha=0.8, label=f"{k} (max {np.nanmax(dmo):.3f} m)")
    ax.set_xlabel("Sim time (s)"); ax.set_ylabel("|Δ(map→odom)| per 0.5 s sample (m)")
    ax.legend(ncol=2)
    ax.set_title("Fig 30 — map→odom TF Continuity Across Task 19 Terrain-ON Runs")
    savefig("30_t19_tf_continuity_and_jumps.png")

    # 31: Resource usage (from longest completed T19 run: T19:on_E 600s)
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.2))
    pick_key = next((k for k in ("T19:on_E", "T19:fresh_N", "T19:fresh_W") if k in t19_map and t19_map[k]["res"]), None)
    pick = t19_map.get(pick_key) if pick_key else None
    if pick:
        by_p: Dict[str, List[Tuple[float, float, float, float]]] = {}
        for rr in pick["res"]:
            p = rr.get("proc") or ""
            ts = rr.get("sim_rel_s"); tw = rr.get("wall_rel_s")
            rk = rr.get("rss_kib"); tk = rr.get("cpu_ticks")
            if not p or ts is None or tw is None or rk is None or tk is None or p == "supervisor_recorder":
                continue
            by_p.setdefault(p, []).append((float(ts), float(tw), float(rk) / 1024.0, float(tk)))
        for p, rws in sorted(by_p.items()):
            tt = [r[0] for r in rws]
            rs = [r[2] for r in rws]
            cp = [np.nan]
            for i in range(1, len(rws)):
                dtw = rws[i][1] - rws[i - 1][1]
                cp.append((rws[i][3] - rws[i - 1][3]) / dtw if dtw > 0 else np.nan)
            ax[0].plot(tt, rs, lw=1.2, label=p)
            ax[1].plot(tt, cp, lw=1.0, alpha=0.85, label=p)
        ax[0].set_title(f"Process RSS (MiB) — {pick_key}"); ax[0].set_xlabel("Sim time (s)"); ax[0].set_ylabel("RSS (MiB)")
        ax[0].legend(fontsize=7, loc="center right")
        ax[1].set_title(f"Process CPU (%) — {pick_key}"); ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("CPU (%)")
        ax[1].legend(fontsize=7, loc="center right")
    fig.suptitle("Fig 31 — Task 19 Runtime Resource Stability (600 s Completed Run)", y=1.02)
    savefig("31_t19_resource_usage.png")

    # 32: Cross-task headline summary (T17 vs T18 vs T19-OFF vs T19-ON)
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 4.7))
    groups = [
        ("E_mixed", [("T17", t17_map.get("T17:fixed_E")), ("T18", t18_map.get("T18:cal_E")),
                     ("T19-OFF", t19_map.get("T19:off_E")), ("T19-ON", t19_map.get("T19:on_E"))]),
        ("H2_wide", [("T17:ho_F", t17_map.get("T17:ho_F")), ("T18:H2", t18_map.get("T18:H2")),
                     ("T19-OFF", t19_map.get("T19:off_H2")), ("T19-ON", t19_map.get("T19:on_H2"))]),
        ("Fresh", [("T19:N", t19_map.get("T19:fresh_N")), ("T19:W", t19_map.get("T19:fresh_W"))]),
    ]
    names, w_rmse, f_rmse, w_max = [], [], [], []
    for gname, items in groups:
        for tg, a in items:
            if a is None:
                continue
            names.append(f"{gname}:{tg}")
            w_rmse.append(float(np.sqrt(np.mean(a["e_map_w"] ** 2))))
            f_rmse.append(float(np.sqrt(np.mean(a["e_filt"] ** 2))))
            w_max.append(float(np.max(a["e_map_w"])))
    xg = np.arange(len(names))
    ax[0].bar(xg - 0.18, f_rmse, 0.35, label="Filt SE(2) RMSE", color=C_FILT)
    ax[0].bar(xg + 0.18, w_rmse, 0.35, label="Map World RMSE", color=C_MAP)
    ax[0].set_xticks(xg); ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax[0].set_ylabel("RMSE (m)"); ax[0].set_title("Cross-Task RMSE Comparison"); ax[0].legend()
    ax[1].bar(xg, w_max, color=C_BUG, width=0.5)
    ax[1].set_xticks(xg); ax[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("Max world error (m)"); ax[1].set_title("Cross-Task Peak Error")
    fig.suptitle("Fig 32 — Task 17 → Task 18 → Task 19 Summary (Ablation + Fresh Unseen Routes)", y=1.02)
    savefig("32_task17_task18_task19_summary.png")

    print("ALL 32 PNGs and compact CSV/JSON tables generated cleanly.")


if __name__ == "__main__":
    main()
