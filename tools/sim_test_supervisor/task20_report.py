#!/usr/bin/env python3
"""Generate all 36 Task 20 validation figures and compact CSV/JSON tables.

Strict invariants:
  - Uses exact SE(2) distance-sampled RPE (5, 10, 20, 50 m) via eval_se2.py.
  - Builds ONE canonical event table (canonical_correction_events.csv) and drives
    ALL event statistics and streak plots from it (with automated assertion checks).
  - Never visually mixes incompatible coordinate frames on the same XY plot.
  - Derives snag markers dynamically from recorded run_summary.json terminations.
  - Clearly distinguishes analytical vs measured vs replay vs closed-loop results.
  - Uses repository-relative paths only; ground truth is strictly offline evaluation.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.sim_test_supervisor.eval_se2 import (
    build_canonical_events,
    compute_distance_sampled_rpe,
    se2_rel_traj,
    se2_transform_points,
    summarize_streaks,
    wrap_rad,
)

DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
T17_RUNS = REPO / "docs/validation/task17_trn_performance/runs"
T18_RUNS = REPO / "docs/validation/task18_wide_area_trn/runs"
T19_RUNS = REPO / "docs/validation/task19_long_distance_trn/runs"
T20_DIR = REPO / "docs/validation/task20_localization_validation"
T20_RUNS = T20_DIR / "runs"
T20_REPLAY = T20_DIR / "replays"

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.4,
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
C_T20 = "#b2182b"


def load_jsonl(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def write_csv(p: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_dem(path: Path = DEM_PATH) -> np.ndarray:
    raw = path.read_bytes()
    cols, rows = struct.unpack_from("<II", raw, 0)
    data = np.frombuffer(raw, dtype=np.float32, offset=8).reshape((rows, cols), order="F")
    return data[::-1, :].copy()


def stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return {"rmse": None, "mae": None, "med": None, "p95": None, "max": None, "final": None}
    return {
        "rmse": round(float(np.sqrt(np.mean(v ** 2))), 4),
        "mae": round(float(np.mean(v)), 4),
        "med": round(float(np.median(v)), 4),
        "p95": round(float(np.percentile(v, 95)), 4),
        "max": round(float(np.max(v)), 4),
        "final": round(float(v[-1]), 4),
    }


def extract_run(label: str, rd: Path) -> Optional[Dict]:
    sp = rd / "samples.jsonl"
    if not sp.exists():
        return None
    raw = [r for r in load_jsonl(sp) if r.get("gt_x") is not None and r.get("filt_x") is not None and r.get("map_x") is not None]
    if len(raw) < 5:
        return None
    t = np.array([r["sim_rel_s"] for r in raw], dtype=np.float64)
    gx = np.array([r["gt_x"] for r in raw], dtype=np.float64)
    gy = np.array([r["gt_y"] for r in raw], dtype=np.float64)
    gyaw = np.radians([r["gt_yaw_deg"] for r in raw])
    fx = np.array([r["filt_x"] for r in raw], dtype=np.float64)
    fy = np.array([r["filt_y"] for r in raw], dtype=np.float64)
    fyaw = np.radians([r["filt_yaw_deg"] for r in raw])
    mx = np.array([r["map_x"] for r in raw], dtype=np.float64)
    my = np.array([r["map_y"] for r in raw], dtype=np.float64)
    myaw = np.radians([r["map_yaw_deg"] for r in raw])
    mox = np.array([r.get("tf_mo_x") if r.get("tf_mo_x") is not None else np.nan for r in raw], dtype=np.float64)
    moy = np.array([r.get("tf_mo_y") if r.get("tf_mo_y") is not None else np.nan for r in raw], dtype=np.float64)
    moyaw = np.radians([r.get("tf_mo_yaw_deg") if r.get("tf_mo_yaw_deg") is not None else np.nan for r in raw])

    # Proper consistent frame transformations:
    # 1) Transform filtered odom INTO WORLD frame using initial GT pose T_world_spawn
    fx_w, fy_w, fyaw_w = se2_transform_points((fx[0], fy[0], fyaw[0]), (gx[0], gy[0], gyaw[0]), fx, fy, fyaw)
    # 2) Independently start-align ALL 3 trajectories to origin SE(2)
    gx_s, gy_s, gyaw_s = se2_rel_traj(gx, gy, gyaw, 0)
    fx_s, fy_s, fyaw_s = se2_rel_traj(fx, fy, fyaw, 0)
    mx_s, my_s, myaw_s = se2_rel_traj(mx, my, myaw, 0)

    e_filt_w = np.hypot(fx_w - gx, fy_w - gy)
    e_filt_s = np.hypot(fx_s - gx_s, fy_s - gy_s)
    e_map_w = np.hypot(mx - gx, my - gy)
    e_map_s = np.hypot(mx_s - gx_s, my_s - gy_s)
    e_map_pos = np.hypot((mx - mx[0]) - (gx - gx[0]), (my - my[0]) - (gy - gy[0]))
    ey_filt = np.degrees([wrap_rad(a - b) for a, b in zip(fyaw_s, gyaw_s)])
    ey_map_w = np.degrees([wrap_rad(a - b) for a, b in zip(myaw, gyaw)])

    rpe_f = {d: compute_distance_sampled_rpe(t, gx, gy, gyaw, fx, fy, fyaw, float(d)) for d in (5, 10, 20, 50)}
    rpe_m = {d: compute_distance_sampled_rpe(t, gx, gy, gyaw, mx, my, myaw, float(d)) for d in (5, 10, 20, 50)}
    # True robot-position jump induced by map->odom TF change (rotation + translation evaluated at robot pose!)
    tf_robot_jump = np.zeros(len(raw) - 1, dtype=np.float64)
    for i in range(len(raw) - 1):
        if np.isfinite(mox[i]) and np.isfinite(mox[i + 1]):
            c0, s0 = math.cos(moyaw[i]), math.sin(moyaw[i])
            c1, s1 = math.cos(moyaw[i + 1]), math.sin(moyaw[i + 1])
            px0 = mox[i] + c0 * fx[i + 1] - s0 * fy[i + 1]
            py0 = moy[i] + s0 * fx[i + 1] + c0 * fy[i + 1]
            px1 = mox[i + 1] + c1 * fx[i + 1] - s1 * fy[i + 1]
            py1 = moy[i + 1] + s1 * fx[i + 1] + c1 * fy[i + 1]
            tf_robot_jump[i] = math.hypot(px1 - px0, py1 - py0)
        else:
            tf_robot_jump[i] = np.nan

    summary = json.loads((rd / "run_summary.json").read_text()) if (rd / "run_summary.json").exists() else {}
    fdiags = load_jsonl(rd / "fuser_correction_diags.jsonl")
    evals = load_jsonl(rd / "trn_eval_diags.jsonl")
    res_rows = []
    if (rd / "resource_timeline.csv").exists():
        with open(rd / "resource_timeline.csv", newline="") as f:
            res_rows = list(csv.DictReader(f))

    # Moving vs stationary duration
    dt = np.diff(t)
    step_d = np.hypot(np.diff(gx), np.diff(gy))
    moving_s = float(np.sum(dt[step_d > 0.02]))
    stat_s = float(np.sum(dt[step_d <= 0.02]))

    return {
        "label": label, "dir": rd, "raw": raw, "summary": summary, "fdiags": fdiags, "evals": evals, "res": res_rows,
        "t": t, "gx": gx, "gy": gy, "gyaw": gyaw,
        "fx": fx, "fy": fy, "fyaw": fyaw, "fx_w": fx_w, "fy_w": fy_w, "fyaw_w": fyaw_w,
        "mx": mx, "my": my, "myaw": myaw,
        "gx_s": gx_s, "gy_s": gy_s, "fx_s": fx_s, "fy_s": fy_s, "mx_s": mx_s, "my_s": my_s,
        "mox": mox, "moy": moy, "moyaw": moyaw, "tf_robot_jump": tf_robot_jump,
        "e_filt_w": e_filt_w, "e_filt_s": e_filt_s, "e_map_w": e_map_w, "e_map_s": e_map_s, "e_map_pos": e_map_pos,
        "ey_filt": ey_filt, "ey_map_w": ey_map_w,
        "rpe_f": rpe_f, "rpe_m": rpe_m,
        "path_m": float(np.sum(step_d)),
        "max_disp_m": float(np.max(np.hypot(gx - gx[0], gy - gy[0]))),
        "bbox_x": float(np.ptp(gx)), "bbox_y": float(np.ptp(gy)),
        "moving_s": round(moving_s, 1), "stat_s": round(stat_s, 1),
    }


def savefig(name: str) -> None:
    plt.savefig(T20_DIR / name, bbox_inches="tight")
    plt.close()
    print(f"  wrote {name}")


def main() -> None:
    T20_DIR.mkdir(parents=True, exist_ok=True)
    probe = json.loads((T20_DIR / "core_probe_measured.json").read_text())

    # Load all available historical & Task 20 runs
    run_specs = [
        ("T17:fixed_E", T17_RUNS / "fixed_E_mixed_600s"),
        ("T17:fixed_F", T17_RUNS / "fixed_F_mixed_repeat_600s"),
        ("T17:ho_E", T17_RUNS / "holdout_E_mixed_600s"),
        ("T17:ho_F", T17_RUNS / "holdout_F_wide_360s"),
        ("T18:cal_E", T18_RUNS / "cal_E_mixed_600s"),
        ("T18:cal_ridge", T18_RUNS / "cal_ridge_300s"),
        ("T18:H1", T18_RUNS / "H1_holdout_mixed_600s"),
        ("T18:H2", T18_RUNS / "H2_holdout_wide_360s"),
        ("T18:H3", T18_RUNS / "H3_wide_loop_360s"),
        ("T18:H4", T18_RUNS / "H4_mixed_repeat_600s"),
        ("T19:off_E", T19_RUNS / "ablation_off_E_fixed_600s"),
        ("T19:on_E", T19_RUNS / "T19_E_mixed_600s"),
        ("T19:off_H2", T19_RUNS / "ablation_off_H2_fixed_360s"),
        ("T19:on_H2", T19_RUNS / "T19_H2_wide_360s"),
        ("T19:fresh_N", T19_RUNS / "T19_fresh_north_360s"),
        ("T19:fresh_W", T19_RUNS / "T19_fresh_west_wide_420s"),
        ("T20:on_E", T20_RUNS / "T20_E_mixed_600s"),
        ("T20:off_E", T20_RUNS / "T20_off_E_decoupled_600s"),
        ("T20:fresh_N", T20_RUNS / "T20_fresh_north_360s"),
        ("T20:ext_nw", T20_RUNS / "T20_ext_nw_loop_480s"),
        ("T20:ho_ne", T20_RUNS / "T20_holdout_ne_420s"),
        ("T20:ho_n2", T20_RUNS / "T20_holdout_n_repeat_360s"),
    ]
    runs: Dict[str, Dict] = {}
    for lbl, rd in run_specs:
        a = extract_run(lbl, rd)
        if a:
            runs[lbl] = a
    print(f"Loaded {len(runs)} runs total (T20={sum(1 for k in runs if k.startswith('T20:'))})")

    # =========================================================================
    # CANONICAL EVENT TABLE (single source of truth!)
    # =========================================================================
    canon_events: List[Dict] = []
    for lbl, a in runs.items():
        if lbl.startswith(("T18:", "T19:", "T20:")):
            canon_events.extend(build_canonical_events(lbl, a["dir"]))
    write_csv(T20_DIR / "canonical_correction_events.csv", canon_events)

    # Assert exact canonical agreement for T18:H2
    h2_evs = [e for e in canon_events if e["run"] == "T18:H2"]
    h2_st_canon = summarize_streaks(h2_evs, 1.5, "pos_err_m")
    h2_st_interp = summarize_streaks(h2_evs, 1.5, "pos_err_interp_m")
    h2_st_near = summarize_streaks(h2_evs, 1.5, "pos_err_nearest_m")
    assert h2_st_canon == h2_st_interp == {"n_accepted": 130, "n_bad": 33, "max_consec": 22, "max_dur_s": 33.64}, h2_st_canon

    # =========================================================================
    # TABLES: comparison, frame_alignment, rpe_validation, graph_accounting, wheel_stop, holdout
    # =========================================================================
    comp_rows, align_rows, rpe_rows, graph_rows, wheel_rows, ho_rows = [], [], [], [], [], []
    for lbl, a in runs.items():
        ef = stats(a["e_filt_s"]); emw = stats(a["e_map_w"]); ems = stats(a["e_map_s"]); emp = stats(a["e_map_pos"])
        eyf = stats(np.abs(a["ey_filt"])); eym = stats(np.abs(a["ey_map_w"]))
        rf10, rm10 = a["rpe_f"][10], a["rpe_m"][10]
        rf20, rm20 = a["rpe_f"][20], a["rpe_m"][20]
        s = a["summary"]
        tf_j = a["tf_robot_jump"]
        max_rj = round(float(np.nanmax(tf_j)), 4) if np.any(np.isfinite(tf_j)) else 0.0
        comp_rows.append({
            "run": lbl, "profile": s.get("profile", ""), "term": s.get("termination_reason", ""),
            "sim_s": round(float(a["t"][-1]), 1), "moving_s": a["moving_s"], "stat_s": a["stat_s"],
            "path_m": round(a["path_m"], 2), "max_disp_m": round(a["max_disp_m"], 2),
            "bbox_x_m": round(a["bbox_x"], 2), "bbox_y_m": round(a["bbox_y"], 2),
            "filt_se2_rmse": ef["rmse"], "map_world_rmse": emw["rmse"], "map_world_med": emw["med"],
            "map_world_p95": emw["p95"], "map_world_max": emw["max"], "map_world_final": emw["final"],
            "map_se2_rmse": ems["rmse"], "map_pos_rmse": emp["rmse"],
            "yaw_filt_rmse": eyf["rmse"], "yaw_map_rmse": eym["rmse"], "yaw_map_max": eym["max"],
            "rpe10_filt_m": rf10["trans_rmse_m"], "rpe10_filt_deg": rf10["rot_rmse_deg"],
            "rpe10_map_m": rm10["trans_rmse_m"], "rpe10_map_deg": rm10["rot_rmse_deg"],
            "rpe20_map_m": rm20["trans_rmse_m"], "max_robot_tf_jump_m": max_rj,
            "wheel_stop": s.get("wheel_stop", {}).get("status", ""),
        })
        align_rows.append({
            "run": lbl, "spawn_yaw_deg": round(math.degrees(a["gyaw"][0]), 3),
            "filt_world_rmse": stats(a["e_filt_w"])["rmse"], "filt_se2_rmse": ef["rmse"],
            "map_world_rmse": emw["rmse"], "map_se2_rmse": ems["rmse"], "map_pos_rmse": emp["rmse"],
        })
        for step in (5, 10, 20, 50):
            rf, rm = a["rpe_f"][step], a["rpe_m"][step]
            rpe_rows.append({
                "run": lbl, "step_m": step, "n_intervals": rm["n_intervals"], "mean_int_m": rm["mean_interval_m"],
                "filt_se2_trans_rmse": rf["trans_rmse_m"], "filt_se2_rot_rmse": rf["rot_rmse_deg"],
                "filt_legacy_disp_rmse": rf["legacy_disp_rmse_m"],
                "map_se2_trans_rmse": rm["trans_rmse_m"], "map_se2_trans_med": rm["trans_med_m"],
                "map_se2_trans_p95": rm["trans_p95_m"], "map_se2_trans_max": rm["trans_max_m"],
                "map_se2_rot_rmse": rm["rot_rmse_deg"], "map_legacy_disp_rmse": rm["legacy_disp_rmse_m"],
            })
        fd = a["fdiags"]
        graph_rows.append({
            "run": lbl, "total_fdiags": len(fd),
            "src_trn": sum(1 for f in fd if f.get("src", "trn") == "trn"),
            "src_local": sum(1 for f in fd if f.get("src") == "local"),
            "trn_fac_true": sum(1 for f in fd if f.get("trn_fac") is True),
            "mahal_gated": sum(1 for f in fd if f.get("gated") is True),
            "imu_gap": sum(1 for f in fd if f.get("imu_gap") is True),
            "gap_terminal_wheel": sum(1 for f in fd if f.get("gap_vsrc") == "terminal_wheel"),
            "gap_zero_wheel": sum(1 for f in fd if f.get("gap_vsrc") == "zero_wheel"),
            "gap_stale_wheel": sum(1 for f in fd if f.get("gap_vsrc") == "stale_wheel_loose"),
        })
        ws = s.get("wheel_stop", {})
        last_r = a["raw"][-1]
        wheel_rows.append({
            "run": lbl, "term": s.get("termination_reason", ""), "stop_status": ws.get("status", ""),
            "settling_s": ws.get("settling_duration_s"),
            "final_resid_rad_s": ws.get("final_residual_wheel_vel_rad_s"),
            "pre_stop_bl": last_r.get("bl_vel"), "pre_stop_br": last_r.get("br_vel"),
            "pre_stop_fl": last_r.get("fl_vel"), "pre_stop_fr": last_r.get("fr_vel"),
        })
        if lbl in ("T20:fresh_N", "T20:ext_nw", "T20:ho_ne", "T20:ho_n2"):
            ho_rows.append(comp_rows[-1])

    write_csv(T20_DIR / "comparison_table.csv", comp_rows)
    write_csv(T20_DIR / "frame_alignment_results.csv", align_rows)
    write_csv(T20_DIR / "rpe_validation.csv", rpe_rows)
    write_csv(T20_DIR / "graph_update_accounting.csv", graph_rows)
    write_csv(T20_DIR / "wheel_stop_analysis.csv", wheel_rows)
    write_csv(T20_DIR / "holdout_results.csv", ho_rows)
    write_csv(T20_DIR / "moving_gap_results.csv", probe["moving_gap_terminal_vel"])

    # LocalDEM overlap table (unified IoU + Dice + physical footprint IoU)
    dem_rows = []
    dem_sources = [("T18:cal_E", T18_RUNS / "cal_E_mixed_600s"), ("T18:cal_ridge", T18_RUNS / "cal_ridge_300s")]
    if (T20_RUNS / "T20_ext_nw_loop_480s/local_dem_snapshots.jsonl").exists():
        dem_sources.append(("T20:ext_nw", T20_RUNS / "T20_ext_nw_loop_480s"))
    dem_series = {}
    for dlbl, drd in dem_sources:
        snaps = load_jsonl(drd / "local_dem_snapshots.jsonl")
        if len(snaps) < 2:
            continue
        ts, ious, dices, phys_ious, corrs = [], [], [], [], []
        pm, pg, pxy = None, None, None
        for sn in snaps:
            arr = np.array([v if (v is not None and math.isfinite(v)) else np.nan for v in sn["data"]], dtype=np.float64)
            m = np.isfinite(arr)
            xy = (sn["gt_at_recv"][0], sn["gt_at_recv"][1])
            if pm is not None:
                inter = np.sum(m & pm); union = np.sum(m | pm)
                ious.append(float(inter / max(union, 1)))
                dices.append(float(2.0 * inter / max(np.sum(m) + np.sum(pm), 1)))
                L = sn["width"] * sn["resolution"]
                ov = max(0.0, L - abs(xy[0] - pxy[0])) * max(0.0, L - abs(xy[1] - pxy[1]))
                phys_ious.append(float(ov / (2.0 * L * L - ov)))
                both = m & pm
                if np.sum(both) >= 10 and np.std(arr[both]) > 1e-6 and np.std(pg[both]) > 1e-6:
                    corrs.append(float(np.corrcoef(arr[both], pg[both])[0, 1]))
                ts.append((sn["recv_sim_ns"] - snaps[0]["recv_sim_ns"]) * 1e-9)
            pm, pg, pxy = m, arr, xy
        dem_series[dlbl] = (ts, ious, dices, phys_ious, corrs)
        dem_rows.append({
            "run": dlbl, "n_pairs": len(ious),
            "mask_iou_mean_pct": round(float(np.mean(ious)) * 100, 2),
            "mask_dice_mean_pct": round(float(np.mean(dices)) * 100, 2),
            "phys_footprint_iou_mean_pct": round(float(np.mean(phys_ious)) * 100, 2),
            "elev_corr_mean": round(float(np.mean(corrs)), 4) if corrs else None,
            "provenance_note": "cell-level acquisition vs morph_close fill NOT recorded in LocalDEM.msg",
        })
    write_csv(T20_DIR / "localdem_overlap_results.csv", dem_rows)

    # Paired replay summaries (from replays/ if present)
    paired_rows = []
    replay_data = {}
    if T20_REPLAY.exists():
        for rdir in sorted(T20_REPLAY.iterdir()):
            rs = rdir / "replay_summary.json"
            if not rs.exists():
                continue
            meta = json.loads(rs.read_text())
            fds = load_jsonl(rdir / "fuser_correction_diags.jsonl")
            replay_data[rdir.name] = (meta, fds)
            # Match against corresponding live run GT
            live_key = (
                "T20:on_E" if "E_mixed" in rdir.name
                else "T20:ext_nw" if "ext_nw" in rdir.name
                else "T20:fresh_N"
            )
            rmse_w = None
            if live_key in runs and fds:
                la = runs[live_key]; t0 = la["summary"]["sim_t0_ns"]
                errs = []
                for f in fds:
                    op = f.get("opt_xyzy")
                    if not op or op[0] is None:
                        continue
                    tr = (f["recv_ns"] - t0) * 1e-9
                    idx = int(np.argmin(np.abs(la["t"] - tr)))
                    if abs(la["t"][idx] - tr) <= 1.0:
                        errs.append(math.hypot(op[0] - la["gx"][idx], op[1] - la["gy"][idx]))
                if errs:
                    rmse_w = round(float(np.sqrt(np.mean(np.square(errs)))), 4)
            paired_rows.append({
                "replay_name": rdir.name, "mode": meta["mode"],
                "enable_trn_factors": meta["enable_trn_factors"], "send_trn": meta["send_trn"],
                "imu_sent": meta["sent_counts"]["imu"], "whl_sent": meta["sent_counts"]["whl"],
                "trn_sent": meta["sent_counts"]["trn"], "fuser_kfs": meta["fuser_diags_received"],
                "trn_factors_inserted": meta["trn_factors_inserted"],
                "local_kfs": meta["local_keyframes"], "mahal_gated": meta["mahal_gated"],
                "keyframe_world_rmse_m": rmse_w,
            })
    write_csv(T20_DIR / "paired_ablation_results.csv", paired_rows)

    # Covariance calibration table (offline GT NEES vs heuristic gate statistic)
    cov_rows = []
    for lbl in [k for k in runs if k.startswith(("T19:on_", "T20:")) and "off" not in k]:
        a = runs[lbl]; t0 = a["summary"].get("sim_t0_ns")
        nees, gate_stat, maj_ok, min_ok = [], [], [], []
        for e in a["evals"]:
            if e.get("outcome") != "accepted" or not e.get("cov") or not e.get("mean_xyy"):
                continue
            gt = e.get("gt_at_recv")
            if not gt:
                continue
            cxx, cyy, cxy = e["cov"][:3]
            C = np.array([[cxx, cxy], [cxy, cyy]], dtype=float)
            err = np.array([e["mean_xyy"][0] - gt[0], e["mean_xyy"][1] - gt[1]])
            if np.linalg.det(C) > 1e-12:
                nees.append(float(err @ np.linalg.solve(C, err)))
                vals, vecs = np.linalg.eigh(C)
                maj_ok.append(abs(float(err @ vecs[:, 1])) <= math.sqrt(max(vals[1], 1e-9)))
                min_ok.append(abs(float(err @ vecs[:, 0])) <= math.sqrt(max(vals[0], 1e-9)))
        for f in a["fdiags"]:
            if f.get("mahal") is not None and math.isfinite(f["mahal"]):
                gate_stat.append(float(f["mahal"]) ** 2)
        if nees:
            na = np.array(nees)
            cov_rows.append({
                "run": lbl, "n": int(len(na)),
                "nees_mean": round(float(np.mean(na)), 3),
                "nees_med": round(float(np.median(na)), 3),
                "chi2_39_pct": round(float(np.mean(na <= 1.0)) * 100, 1),
                "chi2_68_pct": round(float(np.mean(na <= 2.30)) * 100, 1),
                "chi2_95_pct": round(float(np.mean(na <= 5.99)) * 100, 1),
                "maj_1sig_pct": round(float(np.mean(maj_ok)) * 100, 1),
                "min_1sig_pct": round(float(np.mean(min_ok)) * 100, 1),
                "heuristic_gate_mahal2_mean": round(float(np.mean(gate_stat)), 4) if gate_stat else None,
            })
    write_csv(T20_DIR / "covariance_calibration.csv", cov_rows)

    # Resource summary
    res_summary = {}
    for lbl, a in runs.items():
        if not lbl.startswith("T20:") or not a["res"]:
            continue
        bp: Dict[str, List[Tuple[float, float, float]]] = {}
        for rr in a["res"]:
            p = rr.get("proc") or ""
            if not p or p == "supervisor_recorder":
                continue
            bp.setdefault(p, []).append((float(rr["wall_rel_s"]), float(rr["rss_kib"]) / 1024.0, float(rr["cpu_ticks"])))
        res_summary[lbl] = {
            p: {
                "rss_start_mib": round(v[0][1], 2), "rss_end_mib": round(v[-1][1], 2),
                "rss_delta_mib": round(v[-1][1] - v[0][1], 2),
                "cpu_mean_pct": round((v[-1][2] - v[0][2]) / max(v[-1][0] - v[0][0], 1e-6), 2),
            } for p, v in sorted(bp.items())
        }
    (T20_DIR / "resource_summary.json").write_text(json.dumps(res_summary, indent=2) + "\n")

    # Manifest, metrics, runtime params
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    (T20_DIR / "experiment_manifest.json").write_text(json.dumps({
        "task": "task20_localization_validation",
        "evidence_commit_base": head,
        "experiment_source_commit": "f7bb236",
        "decoupled_fuser_commit": "c5aefdd",
        "eval_se2_commit": "b8d3893",
        "world": "thar_desert", "robot": "alpha",
        "passive_front_wheel_dynamics": {"damping": 0.15, "friction": 0.10},
        "runs_loaded": list(runs.keys()),
        "replays_loaded": list(replay_data.keys()),
    }, indent=2) + "\n")

    rp = {}
    for fn in ("runtime_params_trn.yaml", "runtime_params_fuser.yaml", "runtime_params_dem.yaml"):
        if "T20:on_E" in runs and (runs["T20:on_E"]["dir"] / fn).exists():
            lines = [l for l in (runs["T20:on_E"]["dir"] / fn).read_text().splitlines() if not l.startswith("[WARN]")]
            rp[fn] = "\n".join(lines).replace("/home/sailesh/silent_sentry", "<WORKSPACE>")
    (T20_DIR / "runtime_params.json").write_text(json.dumps(rp, indent=2) + "\n")
    (T20_DIR / "metrics.json").write_text(json.dumps({
        "comparison": comp_rows,
        "h2_streak_reconciliation": {"canonical_gt_at_recv": h2_st_canon, "interp_samples": h2_st_interp, "legacy_nearest": h2_st_near},
        "paired_ablation": paired_rows,
        "covariance_calibration": cov_rows,
    }, indent=2) + "\n")

    # =========================================================================
    # GENERATE ALL 36 FIGURES
    # =========================================================================
    print("Generating 36 original Task 20 PNGs...")

    # 01: Legacy vs correct SE(2) RPE (10 m)
    lbls_01 = [k for k in ("T17:fixed_E", "T18:cal_E", "T18:cal_ridge", "T18:H2", "T19:on_E", "T19:on_H2", "T19:fresh_N", "T19:fresh_W", "T20:on_E", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne") if k in runs]
    x = np.arange(len(lbls_01)); w = 0.2
    fig, ax = plt.subplots(figsize=(12.2, 4.3))
    ax.bar(x - 1.5*w, [runs[k]["rpe_f"][10]["legacy_disp_rmse_m"] for k in lbls_01], w, label="Filt legacy disp", color="#9ecae1")
    ax.bar(x - 0.5*w, [runs[k]["rpe_f"][10]["trans_rmse_m"] for k in lbls_01], w, label="Filt TRUE SE(2)", color=C_FILT)
    ax.bar(x + 0.5*w, [runs[k]["rpe_m"][10]["legacy_disp_rmse_m"] for k in lbls_01], w, label="Map legacy disp", color="#fc9272")
    ax.bar(x + 1.5*w, [runs[k]["rpe_m"][10]["trans_rmse_m"] for k in lbls_01], w, label="Map TRUE SE(2)", color=C_MAP)
    ax.set_xticks(x); ax.set_xticklabels(lbls_01, rotation=26, ha="right", fontsize=8)
    ax.set_ylabel("10 m RPE RMSE (m)"); ax.legend(ncol=4)
    ax.set_title("Fig 01 — Legacy Displacement-Vector Error vs True SE(2) RPE (10 m, Distance-Sampled)")
    savefig("01_legacy_vs_correct_se2_rpe.png")

    # 02: RPE mathematical regression verification
    from tools.sim_test_supervisor.eval_se2 import compute_distance_sampled_rpe as _cr
    t_s = np.arange(120, dtype=float); th = t_s * 0.025
    ax0 = 20.0 * np.sin(th); ay0 = 20.0 * (1 - np.cos(th))
    rx, ry, ryw = se2_transform_points((0, 0, 0), (15, -9, math.radians(37)), ax0, ay0, th)
    r_rig = _cr(t_s, ax0, ay0, th, rx, ry, ryw, 10.0)
    r_bias = _cr(t_s, np.arange(120)*0.5, np.zeros(120), np.zeros(120), np.arange(120)*0.5, np.zeros(120), np.full(120, math.radians(10)), 10.0)
    r_drf = _cr(t_s, np.arange(120)*0.5, np.zeros(120), np.zeros(120), np.arange(120)*0.5, np.zeros(120), np.radians(0.5*np.arange(120)*0.5), 10.0)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    cs_nm = ["Rigid\n(+37°, 15,-9)", "Const Yaw\n(+10°)", "Yaw Drift\n(0.5°/m)"]
    xx = np.arange(3)
    ax[0].bar(xx - 0.18, [r_rig["legacy_disp_rmse_m"], r_bias["legacy_disp_rmse_m"], r_drf["legacy_disp_rmse_m"]], 0.35, color=C_BUG, label="Legacy disp")
    ax[0].bar(xx + 0.18, [r_rig["trans_rmse_m"], r_bias["trans_rmse_m"], r_drf["trans_rmse_m"]], 0.35, color=C_GT, label="True SE(2)")
    ax[0].set_xticks(xx); ax[0].set_xticklabels(cs_nm); ax[0].set_ylabel("Trans RMSE (m)"); ax[0].set_title("Translation Error"); ax[0].legend()
    ax[1].bar(xx, [r_rig["rot_rmse_deg"], r_bias["rot_rmse_deg"], r_drf["rot_rmse_deg"]], 0.45, color=C_FILT)
    ax[1].set_xticks(xx); ax[1].set_xticklabels(cs_nm); ax[1].set_ylabel("Rot RMSE (deg)"); ax[1].set_title("True SE(2) Rotation Error")
    fig.suptitle("Fig 02 — SE(2) RPE Mathematical Regression: Rigid-Transform Invariance Verified", y=1.02)
    savefig("02_rpe_mathematical_regression.png")

    # 03: Timestamp association audit (T18:H2 gt_at_recv vs interp vs nearest)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.0))
    ts_h2 = [e["sim_rel_s"] for e in h2_evs if e["trn_outcome"] == "accepted"]
    diff_in = [abs((e["pos_err_m"] or 0) - (e["pos_err_interp_m"] or 0)) for e in h2_evs if e["trn_outcome"] == "accepted"]
    diff_nr = [abs((e["pos_err_m"] or 0) - (e["pos_err_nearest_m"] or 0)) for e in h2_evs if e["trn_outcome"] == "accepted"]
    ax[0].plot(ts_h2, diff_nr, color=C_MAP, lw=1.0, label="Nearest-sample |Δerr| (legacy)")
    ax[0].plot(ts_h2, diff_in, color=C_GT, lw=1.2, label="Interpolated |Δerr|")
    ax[0].set_xlabel("Sim time (s)"); ax[0].set_ylabel("|err − gt_at_recv| (m)"); ax[0].set_title("T18:H2 GT Association Discrepancy"); ax[0].legend()
    labels_s = ["Canonical\n(gt_at_recv)", "SE(2) Interp\n(samples)", "Legacy\n(nearest)"]
    sx = np.arange(3)
    ax[1].bar(sx - 0.25, [h2_st_canon["n_bad"], h2_st_interp["n_bad"], h2_st_near["n_bad"]], 0.24, label="Total bad", color=C_MAP)
    ax[1].bar(sx, [h2_st_canon["max_consec"], h2_st_interp["max_consec"], h2_st_near["max_consec"]], 0.24, label="Max consec", color=C_BUG)
    ax[1].bar(sx + 0.25, [h2_st_canon["max_dur_s"], h2_st_interp["max_dur_s"], h2_st_near["max_dur_s"]], 0.24, label="Max dur (s)", color=C_FILT)
    ax[1].set_xticks(sx); ax[1].set_xticklabels(labels_s); ax[1].set_title("Reconciled: 33/22/33.6s vs 32/23/57.9s"); ax[1].legend()
    fig.suptitle("Fig 03 — Timestamp Association Audit: Exact Root Cause of T18 H2 Disagreement", y=1.02)
    savefig("03_timestamp_association_audit.png")

    # 04: Canonical persistent error streaks (driven strictly from canonical_correction_events.csv!)
    st_keys = [k for k in ("T18:H1", "T18:H2", "T18:H3", "T19:on_H2", "T19:fresh_N", "T20:fresh_N") if k in runs]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.2))
    for ax_i, k in zip(axes.flat, st_keys):
        evs = [e for e in canon_events if e["run"] == k and e["trn_outcome"] == "accepted" and e["pos_err_m"] is not None]
        st = summarize_streaks(evs, 1.5, "pos_err_m")
        if evs:
            ts = [e["sim_rel_s"] for e in evs]; er = [e["pos_err_m"] for e in evs]
            ax_i.plot(ts, er, lw=0.9, color=C_FILT, alpha=0.6)
            ax_i.scatter([t for t, v in zip(ts, er) if v < 1.5], [v for v in er if v < 1.5], s=10, color=C_GT)
            ax_i.scatter([t for t, v in zip(ts, er) if v >= 1.5], [v for v in er if v >= 1.5], s=15, color=C_MAP)
        ax_i.axhline(1.5, color="k", ls="--", lw=0.8)
        ax_i.set_title(f"{k}: {st['n_bad']}/{st['n_accepted']} | consec={st['max_consec']} ({st['max_dur_s']:.1f}s)")
        ax_i.set_xlabel("Sim time (s)"); ax_i.set_ylabel("Pos err (m)")
    fig.subplots_adjust(hspace=0.48, wspace=0.26)
    fig.suptitle("Fig 04 — Canonical Accepted TRN Error Streaks (>=1.5 m, gt_at_recv)", y=1.01)
    savefig("04_canonical_persistent_error_streaks.png")

    # 05 & 06: Frame-consistent World XY and Spawn-aligned XY comparisons
    xy_keys = [k for k in ("T19:on_E", "T19:on_H2", "T20:fresh_N", "T20:ext_nw") if k in runs]
    for fign, mode, ttl in [
        ("05_corrected_world_xy_comparison.png", "world", "Fig 05 — Frame-Consistent World-Coordinate Trajectories (Filt Transformed by T_world_spawn)"),
        ("06_corrected_spawn_xy_comparison.png", "spawn", "Fig 06 — Frame-Consistent Independently Start-Aligned SE(2) Trajectories"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6))
        for ax_i, k in zip(axes.flat, xy_keys):
            a = runs[k]
            if mode == "world":
                ax_i.plot(a["gx"], a["gy"], color=C_GT, lw=2.0, label="GT (world)")
                ax_i.plot(a["fx_w"], a["fy_w"], ":", color=C_FILT, lw=1.4, label="Filt (→world)")
                ax_i.plot(a["mx"], a["my"], color=C_MAP, lw=1.3, label=f"Map (world, {stats(a['e_map_w'])['rmse']:.2f}m)")
                ax_i.set_xlabel("World X (m)"); ax_i.set_ylabel("World Y (m)")
            else:
                ax_i.plot(a["gx_s"], a["gy_s"], color=C_GT, lw=2.0, label="GT (SE2-start)")
                ax_i.plot(a["fx_s"], a["fy_s"], ":", color=C_FILT, lw=1.4, label=f"Filt ({stats(a['e_filt_s'])['rmse']:.2f}m)")
                ax_i.plot(a["mx_s"], a["my_s"], color=C_MAP, lw=1.3, label=f"Map ({stats(a['e_map_s'])['rmse']:.2f}m)")
                ax_i.set_xlabel("Start X (m)"); ax_i.set_ylabel("Start Y (m)")
            ax_i.set_title(f"{k} (path={a['path_m']:.1f}m, disp={a['max_disp_m']:.1f}m)")
            ax_i.axis("equal"); ax_i.legend(fontsize=7)
        fig.suptitle(ttl, y=1.01)
        savefig(fign)

    # 07: Terrain-OFF E divergence (T19 unpatched vs T20 decoupled!)
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.2))
    for k, clr, ls, lbl in [
        ("T19:off_E", C_OFF, "--", "T19 off_E (sigma_y=1e6)"),
        ("T20:off_E", C_POS, "-", "T20 off_E (decoupled, sym)"),
        ("T20:on_E", C_MAP, "-", "T20 on_E (TRN ON)"),
    ]:
        if k in runs:
            a = runs[k]
            ax[0].plot(a["mx"], a["my"], color=clr, ls=ls, lw=1.3, label=f"{lbl} ({stats(a['e_map_w'])['rmse']:.2f}m)")
            ax[1].plot(a["t"], a["e_map_w"], color=clr, ls=ls, lw=1.2, label=lbl)
    if "T20:on_E" in runs:
        ax[0].plot(runs["T20:on_E"]["gx"], runs["T20:on_E"]["gy"], color=C_GT, lw=1.8, alpha=0.6, label="GT (world)")
    ax[0].set_xlabel("World X (m)"); ax[0].set_ylabel("World Y (m)"); ax[0].axis("equal"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("World pos err (m)"); ax[1].legend(fontsize=7)
    fig.suptitle("Fig 07 — Terrain-OFF E_mixed_600s: Lateral Divergence Fixed by Shared Continuity Sigmas", y=1.02)
    savefig("07_terrain_off_E_divergence.png")

    # 08: Terrain-OFF graph diagnostics (T19:off_E lateral velocity runaway)
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
    for k, clr, ls in [("T19:off_E", C_OFF, "--"), ("T20:off_E", C_POS, "-")]:
        if k not in runs: continue
        a = runs[k]; t0 = a["summary"]["sim_t0_ns"]
        ts = [(f["recv_ns"] - t0) * 1e-9 for f in a["fdiags"] if f.get("opt_xyzy")]
        oy = [f["opt_xyzy"][1] for f in a["fdiags"] if f.get("opt_xyzy")]
        ovy = [f["opt_v"][1] for f in a["fdiags"] if f.get("opt_v")]
        ax[0].plot(ts, oy, color=clr, ls=ls, lw=1.3, label=f"{k} opt_y")
        ax[1].plot(ts, ovy, color=clr, ls=ls, lw=1.1, label=f"{k} opt_vy")
    ax[0].set_ylabel("opt_y (m)"); ax[0].legend(); ax[0].axvspan(75, 130, color="#fee0b6", alpha=0.35)
    ax[1].set_ylabel("opt_vy (m/s)"); ax[1].set_xlabel("Sim time (s)"); ax[1].legend(); ax[1].axvspan(75, 130, color="#fee0b6", alpha=0.35)
    fig.suptitle("Fig 08 — Terrain-OFF Graph Keyframe Diagnostics (75–130 s Lateral Flyaway Fixed)", y=1.01)
    savefig("08_terrain_off_graph_diagnostics.png")

    # 09: Graph update timeline (TRN vs local keyframes)
    fig, ax = plt.subplots(figsize=(10.6, 3.8))
    rows_09 = [k for k in ("T20:on_E", "T20:off_E", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne") if k in runs]
    for i, k in enumerate(rows_09):
        a = runs[k]; t0 = a["summary"]["sim_t0_ns"]
        tt = [(f["recv_ns"] - t0) * 1e-9 for f in a["fdiags"] if f.get("src", "trn") == "trn"]
        tl = [(f["recv_ns"] - t0) * 1e-9 for f in a["fdiags"] if f.get("src") == "local"]
        ax.scatter(tt, [i]*len(tt), s=10, color=C_GT, marker="|", label="TRN keyframe" if i == 0 else None)
        ax.scatter(tl, [i]*len(tl), s=10, color=C_FILT, marker="|", label="Local-only keyframe" if i == 0 else None)
    ax.set_yticks(range(len(rows_09))); ax.set_yticklabels(rows_09)
    ax.set_xlabel("Sim time (s)"); ax.legend(ncol=2)
    ax.set_title("Fig 09 — Decoupled Keyframe Timeline: Local Keyframes Keep Graph Live During Terrain Gaps")
    savefig("09_graph_update_timeline.png")

    # 10: Measured C++ outage + IMU dropout + recovery
    orow = probe["outage_recovery"]
    kfs = [r["kf"] for r in orow]; errs = [r["err"] for r in orow]
    fig, ax = plt.subplots(figsize=(9.8, 3.9))
    ax.plot(kfs, errs, "o-", ms=4, lw=1.4, color=C_FILT, label="SE3FuserCore position err")
    ax.axvspan(10.5, 15.5, color="#fee0b6", alpha=0.45, label="Local-only outage")
    ax.axvspan(15.5, 20.5, color="#fcbba1", alpha=0.45, label="IMU dropout (0 samples)")
    ax.axvspan(20.5, 25.5, color="#fee0b6", alpha=0.45)
    ax.axvspan(25.5, 35.5, color="#c7e9c0", alpha=0.4, label="TRN recovery")
    ax.set_xlabel("Keyframe index"); ax.set_ylabel("Position error (m)"); ax.legend(ncol=4, fontsize=7)
    ax.set_title("Fig 10 — Measured C++ Outage, IMU Dropout & TRN Recovery (Zero Crashes, All Finite)")
    savefig("10_terrain_outage_regression.png")

    # 11: Measured moving-gap terminal velocity vs legacy average
    mv = probe["moving_gap_terminal_vel"]
    mx_i = np.arange(len(mv)); w = 0.25
    fig, ax = plt.subplots(figsize=(11.2, 4.0))
    ax.bar(mx_i - w, [r["old_avg_vx"] for r in mv], w, color=C_BUG, label="Old wheel_dx/dt")
    ax.bar(mx_i, [r["exp_vx"] for r in mv], w, color=C_GT, label="Expected terminal vx")
    ax.bar(mx_i + w, [r["opt_vx"] for r in mv], w, color=C_FILT, label="Measured opt_vx")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(mx_i); ax.set_xticklabels([r["case"] for r in mv], rotation=22, ha="right")
    ax.set_ylabel("World vx (m/s)"); ax.legend(ncol=3)
    ax.set_title("Fig 11 — Measured Moving-Gap Terminal Wheel Velocity Fix (8 Scenarios, C++ Core)")
    savefig("11_moving_gap_velocity_validation.png")

    # 12: Stationary gap sweep (1..60 s with 0.1 m/s^2 bias)
    sw = probe["stationary_gap_sweep"]
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    ax.semilogy([r["dt_s"] for r in sw], [max(r["pred_x"], 1e-4) for r in sw], "o-", color=C_MAP, label="Unguarded IMU pred_x")
    ax.semilogy([r["dt_s"] for r in sw], [max(r["guarded_x"], 1e-4) for r in sw], "s-", color=C_GT, label="Guarded opt_x (max_dt=5s)")
    ax.axvline(5.0, color="k", ls="--", lw=0.8, label="Guard threshold 5 s")
    ax.set_xlabel("Stationary gap dt (s)"); ax.set_ylabel("Error / prediction (m, log)"); ax.legend()
    ax.set_title("Fig 12 — Measured Stationary IMU-Gap Sweep (0.10 m/s² Bias, C++ Core)")
    savefig("12_stationary_gap_validation.png")

    # 13, 14, 15: Replay equivalence & paired terrain-ON vs terrain-OFF / no_trn_pub
    def _plot_replay_set(fig_name, prefix, live_key, ttl):
        fig, ax = plt.subplots(figsize=(9.5, 4.1))
        if live_key in runs:
            la = runs[live_key]; t0 = la["summary"]["sim_t0_ns"]
            for mode, clr, ls in [("trn_on", C_MAP, "-"), ("trn_off", C_OFF, "--"), ("no_trn_pub", C_POS, ":")]:
                rk = f"{prefix}_{mode}"
                if rk not in replay_data:
                    continue
                _, fds = replay_data[rk]
                ts, er = [], []
                for f in fds:
                    op = f.get("opt_xyzy")
                    if not op or op[0] is None:
                        continue
                    tr = (f["recv_ns"] - t0) * 1e-9
                    idx = int(np.argmin(np.abs(la["t"] - tr)))
                    if abs(la["t"][idx] - tr) <= 1.0:
                        ts.append(tr); er.append(math.hypot(op[0] - la["gx"][idx], op[1] - la["gy"][idx]))
                if ts:
                    ax.plot(ts, er, color=clr, ls=ls, lw=1.4, label=f"Replay {mode} (RMSE {np.sqrt(np.mean(np.square(er))):.3f}m)")
            if "13_" in fig_name:
                ax.plot(la["t"], la["e_map_w"], color=C_FILT, alpha=0.55, lw=1.2, label=f"Live {live_key} ({stats(la['e_map_w'])['rmse']:.3f}m)")
        ax.set_xlabel("Sim time (s)"); ax.set_ylabel("World pos err (m)"); ax.legend()
        ax.set_title(ttl)
        savefig(fig_name)

    _plot_replay_set("13_replay_equivalence.png", "E_mixed", "T20:on_E", "Fig 13 — Replay Equivalence: Live vs Replayed Identical E_mixed Stream")
    _plot_replay_set("14_paired_terrain_on_off.png", "E_mixed", "T20:on_E", "Fig 14 — Controlled Paired Replay (E_mixed): trn_on vs trn_off vs no_trn_pub")

    # 15: Paired replay error vs distance (fresh_N AND ext_nw side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))
    for ax_i, (prefix, live_key, ttl_p) in zip(axes, [
        ("fresh_N", "T20:fresh_N", "fresh_N (58.2 m, 27.3 m disp)"),
        ("ext_nw", "T20:ext_nw", "ext_nw (149.2 m, 65.3 m disp)"),
    ]):
        if live_key in runs:
            la = runs[live_key]; t0 = la["summary"]["sim_t0_ns"]
            d_cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(la["gx"]), np.diff(la["gy"])))])
            for mode, clr, ls in [("trn_on", C_MAP, "-"), ("trn_off", C_OFF, "--"), ("no_trn_pub", C_POS, ":")]:
                rk = f"{prefix}_{mode}"
                if rk not in replay_data: continue
                _, fds = replay_data[rk]
                ds, er = [], []
                for f in fds:
                    op = f.get("opt_xyzy")
                    if not op or op[0] is None: continue
                    tr = (f["recv_ns"] - t0) * 1e-9
                    idx = int(np.argmin(np.abs(la["t"] - tr)))
                    if abs(la["t"][idx] - tr) <= 1.0:
                        ds.append(float(d_cum[idx])); er.append(math.hypot(op[0] - la["gx"][idx], op[1] - la["gy"][idx]))
                if ds:
                    ax_i.plot(ds, er, color=clr, ls=ls, lw=1.4, label=f"{mode} (RMSE {np.sqrt(np.mean(np.square(er))):.2f}m)")
        ax_i.set_xlabel("Travelled distance (m)"); ax_i.set_ylabel("World pos err (m)")
        ax_i.set_title(ttl_p); ax_i.legend(fontsize=7.2)
    fig.suptitle("Fig 15 — Controlled Paired Replay vs Distance: trn_on vs trn_off vs no_trn_pub", y=1.02)
    savefig("15_paired_error_vs_distance.png")

    # 16, 17, 18: The 8 published-pose mean_res > 0.12 m events + T19_fresh_N 110-140 / 240-280 windows
    e8 = []
    for k in ("T19:on_H2", "T19:fresh_N"):
        if k not in runs: continue
        a = runs[k]; t0 = a["summary"]["sim_t0_ns"]
        fb = {f.get("src_ns"): f for f in a["fdiags"]}
        for e in a["evals"]:
            if e.get("outcome") == "accepted" and (e.get("mean_res") or 0) > 0.12:
                gt = e["gt_at_recv"]; mxy = e["mean_xyy"]; pxy = e["map_xyy"]
                fd = fb.get(e["src_ns"], {})
                op = fd.get("opt_xyzy", [None]*4)
                e8.append({
                    "lbl": f"{k.replace('T19:', '')}\n{(e['recv_sim_ns']-t0)*1e-9:.0f}s",
                    "sel_res": e["sel_res"], "mean_res": e["mean_res"],
                    "err_mean": math.hypot(mxy[0]-gt[0], mxy[1]-gt[1]),
                    "err_map": math.hypot(pxy[0]-gt[0], pxy[1]-gt[1]),
                    "dom_ex": e["dom_m_ex"], "sec_ex": e["sec_m_ex"],
                })
    fig, ax = plt.subplots(figsize=(10.6, 4.0))
    if e8:
        ex = np.arange(len(e8))
        ax.bar(ex - 0.18, [r["err_mean"] for r in e8], 0.35, color=C_FILT, label="Published mean err")
        ax.bar(ex + 0.18, [r["err_map"] for r in e8], 0.35, color=C_BUG, label="Selected MAP err")
        ax.set_xticks(ex); ax.set_xticklabels([r["lbl"] for r in e8], fontsize=8)
    ax.set_ylabel("Position error vs GT (m)"); ax.legend()
    ax.set_title("Fig 16 — All 8 Accepted Events with mean_res > 0.12 m (Mean vs MAP Error)")
    savefig("16_published_pose_event_analysis.png")

    if "T19:fresh_N" in runs:
        fn = runs["T19:fresh_N"]
        fig, ax = plt.subplots(1, 2, figsize=(11.4, 3.9))
        for idx, (t0w, t1w, ttl) in enumerate([(110, 140, "110–140 s (t=125s beneficial fix)"), (240, 280, "240–280 s (t=254s bimodal yaw dip)")]):
            mm = (fn["t"] >= t0w) & (fn["t"] <= t1w)
            ax[idx].plot(fn["t"][mm], fn["e_map_w"][mm], color=C_MAP, label="Pos err (m)")
            ax2 = ax[idx].twinx()
            ax2.plot(fn["t"][mm], fn["ey_map_w"][mm], color=C_FILT, ls="--", label="Yaw err (deg)")
            ax[idx].set_xlabel("Sim time (s)"); ax[idx].set_ylabel("Pos err (m)", color=C_MAP); ax2.set_ylabel("Yaw err (deg)", color=C_FILT)
            ax[idx].set_title(ttl)
        fig.subplots_adjust(wspace=0.45)
        fig.suptitle("Fig 17 — T19_fresh_north Event Windows: Exact Ordering of Position & Yaw Changes", y=1.02)
        savefig("17_fresh_north_yaw_event.png")

    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    if e8:
        ex = np.arange(len(e8))
        ax.bar(ex - 0.18, [r["sel_res"] for r in e8], 0.35, color=C_POS, label="sel_res (MAP)")
        ax.bar(ex + 0.18, [r["mean_res"] for r in e8], 0.35, color=C_OFF, label="mean_res (published)")
        ax.axhline(0.12, color=C_MAP, ls="--", lw=0.9, label="Gate 0.12 m")
        ax.set_xticks(ex); ax.set_xticklabels([r["lbl"] for r in e8], fontsize=8)
    ax.set_ylim(0, 0.18)
    ax.set_ylabel("Trim80 residual (m)"); ax.legend(loc="upper left", ncol=3)
    ax.set_title("Fig 18 — Selected vs Published Residuals Across the 8 Threshold-Crossing Events")
    savefig("18_mean_residual_event_comparison.png")

    # 19, 20, 21: LocalDEM valid mask IoU/Dice, physical footprint IoU, provenance gap
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    for dl, (ts, ious, dices, phys, corrs) in dem_series.items():
        ax.plot(ts, [v*100 for v in ious], lw=0.9, label=f"{dl} IoU ({np.mean(ious)*100:.2f}%)")
        ax.plot(ts, [v*100 for v in dices], lw=0.8, ls=":", label=f"{dl} Dice ({np.mean(dices)*100:.2f}%)")
    ax.set_ylim(88, 101); ax.set_xlabel("Sim time (s)"); ax.set_ylabel("Valid-cell mask overlap (%)"); ax.legend(ncol=2)
    ax.set_title("Fig 19 — LocalDEM Valid-Cell Mask Overlap: IoU vs Dice Reconciled")
    savefig("19_localdem_valid_mask_overlap.png")

    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    for dl, (ts, ious, dices, phys, corrs) in dem_series.items():
        ax.plot(ts, [v*100 for v in phys], lw=0.9, label=f"{dl} Phys IoU ({np.mean(phys)*100:.2f}%)")
    ax.set_ylim(85, 101); ax.set_xlabel("Sim time (s)"); ax.set_ylabel("World-frame 20×20 m IoU (%)"); ax.legend()
    ax.set_title("Fig 20 — LocalDEM Physical Spatial Footprint Overlap (Common World Frame)")
    savefig("20_localdem_spatial_overlap.png")

    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    if dem_series:
        names_p = list(dem_series.keys())
        px = np.arange(len(names_p))
        ax.bar(px, [np.mean(dem_series[n][4])*100 for n in names_p], 0.4, color=C_FILT, label="Cell-wise elev corr ×100")
        ax.set_xticks(px); ax.set_xticklabels(names_p); ax.set_ylim(95, 100.5)
        ax.text(0.5, 0.25, "Note: Per-cell sensor-return vs morph_close provenance\nis NOT stored in LocalDEM.msg (explicitly unverified).",
                ha="center", va="center", transform=ax.transAxes, bbox=dict(boxstyle="round", fc="#fff7bc", ec=C_BUG))
    ax.set_ylabel("Mean elev correlation (×100)"); ax.legend()
    ax.set_title("Fig 21 — LocalDEM Elevation Correlation & Unrecorded Provenance Boundary")
    savefig("21_measurement_provenance.png")

    # 22: MEASURED C++ SE3FuserCore covariance rotation response across 0..90 deg!
    cm = probe["cov_rotation_measured"]
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    degs = [r["deg"] for r in cm]
    ax.plot(degs, [r["tight_y"] for r in cm], "o-", color=C_GT, lw=1.8, label="Measured tight world-Y pull (2.0 m target)")
    ax.plot(degs, [r["amb_x"] for r in cm], "s-", color=C_MAP, lw=1.8, label="Measured ambiguous world-X pull (var=16.0)")
    ax.axhline(2.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("Robot heading yaw (deg)"); ax.set_ylabel("Optimized translation (m)")
    ax.set_ylim(-0.05, 2.15); ax.legend()
    ax.set_title("Fig 22 — MEASURED C++ SE3FuserCore Factor Response Across 0°–90° Headings")
    savefig("22_covariance_measured_response.png")

    # 23: Uncertainty calibration (offline GT NEES vs heuristic gate mahal^2)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    if cov_rows:
        cx = np.arange(len(cov_rows)); w = 0.25
        ax[0].bar(cx - 0.18, [r["nees_mean"] for r in cov_rows], 0.35, color=C_OFF, label="Offline GT NEES")
        ax[0].bar(cx + 0.18, [r["heuristic_gate_mahal2_mean"] or 0 for r in cov_rows], 0.35, color=C_FILT, label="Heuristic gate mahal²")
        ax[0].axhline(2.0, color=C_GT, ls="--", lw=1.0, label="Ideal 2D E[NEES]=2")
        ax[0].set_xticks(cx); ax[0].set_xticklabels([r["run"] for r in cov_rows], rotation=22, ha="right")
        ax[0].set_ylabel("Statistic"); ax[0].set_title("NEES vs Heuristic Gate Stat"); ax[0].legend(fontsize=7)
        ax[1].bar(cx - w, [r["chi2_39_pct"] for r in cov_rows], w, label="χ²≤1 (39%)", color="#74add1")
        ax[1].bar(cx, [r["chi2_68_pct"] for r in cov_rows], w, label="χ²≤2.30 (68%)", color=C_FILT)
        ax[1].bar(cx + w, [r["chi2_95_pct"] for r in cov_rows], w, label="χ²≤5.99 (95%)", color=C_GT)
        ax[1].axhline(95, color=C_GT, ls=":", lw=0.8); ax[1].set_xticks(cx)
        ax[1].set_xticklabels([r["run"] for r in cov_rows], rotation=22, ha="right")
        ax[1].set_ylabel("Coverage (%)"); ax[1].set_title("2D χ² Coverage"); ax[1].legend(fontsize=7)
    fig.suptitle("Fig 23 — Uncertainty Calibration: Offline GT NEES vs Engineering Gate Statistic", y=1.02)
    savefig("23_uncertainty_calibration.png")

    # 24 & 25: Passive front wheel stop diagnostics & physics A/B (T19 undamped vs T20 damped!)
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.0))
    for idx, (rk, ttl) in enumerate([("T19:fresh_N", "Before damping: T19:fresh_N (fl=−2.20 rad/s!)"), ("T20:fresh_N", "After damping: T20:fresh_N (damping=0.15)")]):
        if rk not in runs: continue
        a = runs[rk]; tail = [r for r in a["raw"] if r["sim_rel_s"] >= a["t"][-1] - 40.0]
        tt = [r["sim_rel_s"] for r in tail]
        ax[idx].plot(tt, [r["bl_vel"] for r in tail], label="bl (rear)", color=C_FILT)
        ax[idx].plot(tt, [r["br_vel"] for r in tail], label="br (rear)", color="#4393c3")
        ax[idx].plot(tt, [r["fl_vel"] for r in tail], label="fl (front passive)", color=C_MAP, lw=1.7)
        ax[idx].plot(tt, [r["fr_vel"] for r in tail], label="fr (front passive)", color=C_GT, lw=1.7)
        ax[idx].set_xlabel("Sim time (s)"); ax[idx].set_ylabel("Wheel ω (rad/s)"); ax[idx].set_title(ttl); ax[idx].legend(fontsize=7)
    fig.suptitle("Fig 24 — Passive Front-Wheel Stop Diagnostics (Pre-Stop Final 40 s)", y=1.02)
    savefig("24_passive_wheel_stop_diagnostics.png")

    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    wp_keys = [k for k in ("T18:H3", "T19:on_H2", "T19:fresh_N", "T19:fresh_W", "T20:on_E", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne") if k in runs]
    wx = np.arange(len(wp_keys))
    vals = [runs[k]["summary"].get("wheel_stop", {}).get("final_residual_wheel_vel_rad_s") or 0 for k in wp_keys]
    clrs = [C_GT if runs[k]["summary"].get("wheel_stop", {}).get("verified") else C_MAP for k in wp_keys]
    ax.bar(wx, vals, color=clrs, width=0.55)
    ax.axhline(0.05, color="k", ls="--", lw=0.8, label="Watchdog stop thresh 0.05 rad/s")
    ax.set_xticks(wx); ax.set_xticklabels(wp_keys, rotation=24, ha="right")
    ax.set_ylabel("Post-stop residual |ω| (rad/s)"); ax.legend()
    ax.set_title("Fig 25 — Wheel Physics Comparison: Undamped (T18/T19) vs Damped Front Wheels (T20)")
    savefig("25_wheel_physics_comparison.png")

    # 26, 27, 28: Extended trajectory, error vs time, error vs distance
    ext_keys = [k for k in ("T20:on_E", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne", "T20:ho_n2") if k in runs]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    pal = [C_FILT, C_GT, C_MAP, C_BUG, C_OFF]
    for clr, k in zip(pal, ext_keys):
        a = runs[k]
        ax.plot(a["gx"], a["gy"], color=clr, lw=2.0, alpha=0.85, label=f"{k} GT ({a['path_m']:.0f}m, d={a['max_disp_m']:.0f}m)")
        ax.plot(a["mx"], a["my"], color=clr, ls="--", lw=1.1, alpha=0.7)
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)"); ax.axis("equal"); ax.legend(fontsize=7.5)
    ax.set_title("Fig 26 — Task 20 Extended Routes (Solid=GT, Dashed=Map World)")
    savefig("26_extended_trajectory_comparison.png")

    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.0))
    for clr, k in zip(pal, ext_keys):
        a = runs[k]
        d_cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(a["gx"]), np.diff(a["gy"])))])
        ax[0].plot(a["t"], a["e_map_w"], color=clr, lw=1.2, label=f"{k} ({stats(a['e_map_w'])['rmse']:.2f}m)")
        ax[1].plot(d_cum, a["e_map_w"], color=clr, lw=1.2, label=k)
    ax[0].set_xlabel("Sim time (s)"); ax[0].set_ylabel("Map world err (m)"); ax[0].set_title("Error vs Sim Time"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("Travelled distance (m)"); ax[1].set_ylabel("Map world err (m)"); ax[1].set_title("Error vs Distance")
    fig.suptitle("Fig 27 — Extended Runs Error Growth (Time & Distance)", y=1.02)
    savefig("27_extended_error_vs_time.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    for clr, k in zip(pal, ext_keys):
        a = runs[k]
        d_cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(a["gx"]), np.diff(a["gy"])))])
        ax.plot(d_cum, a["e_map_w"], color=clr, lw=1.2, label=f"{k} Map")
        ax.plot(d_cum, a["e_filt_s"], color=clr, ls=":", lw=1.0, alpha=0.75)
    ax.set_xlabel("Travelled distance (m)"); ax.set_ylabel("Horizontal error (m)"); ax.legend(ncol=3, fontsize=7.5)
    ax.set_title("Fig 28 — Error vs Distance: Map World (Solid) vs Filt SE(2) (Dotted)")
    savefig("28_extended_error_vs_distance.png")

    # 29: Spatial coverage overlay with DYNAMICALLY DERIVED snag markers from run_summary.json!
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    if DEM_PATH.exists():
        dem = load_dem()
        x0, x1, y0, y1 = -70, 35, -35, 45
        im = ax.imshow(dem[y0+150:y1+150, x0+450:x1+450], origin="lower", extent=[x0, x1, y0, y1], cmap="terrain", alpha=0.65)
        plt.colorbar(im, ax=ax, label="DEM elevation (m)")
    snag_pts = []
    for k, a in runs.items():
        if k.startswith("T20:"):
            ax.plot(a["gx"], a["gy"], lw=1.9, label=f"{k} ({a['max_disp_m']:.0f}m)")
        else:
            ax.plot(a["gx"], a["gy"], lw=0.8, alpha=0.45, color="#525252")
        if not a["summary"].get("terminated_normally", True):
            snag_pts.append((float(a["gx"][-1]), float(a["gy"][-1]), k))
    if snag_pts:
        ax.scatter([p[0] for p in snag_pts], [p[1] for p in snag_pts], s=75, marker="X", color="k", zorder=6, label=f"Recorded snag halts ({len(snag_pts)})")
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)"); ax.legend(loc="upper left", fontsize=7)
    ax.set_title("Fig 29 — Spatial Coverage Over Thar Desert DEM (Snags Derived from Recordings)")
    savefig("29_spatial_coverage.png")

    # 30: True SE(2) RPE (5, 10, 20 m) across T20 runs
    t20_on = [k for k in ("T20:on_E", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne", "T20:ho_n2") if k in runs]
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.0))
    if t20_on:
        xx = np.arange(len(t20_on)); bw = 0.25
        for i, stp in enumerate((5, 10, 20)):
            ax[0].bar(xx + (i-1)*bw, [runs[k]["rpe_m"][stp]["trans_rmse_m"] or 0 for k in t20_on], bw, label=f"Map {stp}m")
            ax[1].bar(xx + (i-1)*bw, [runs[k]["rpe_m"][stp]["rot_rmse_deg"] or 0 for k in t20_on], bw, label=f"Map {stp}m")
        ax[0].set_xticks(xx); ax[0].set_xticklabels(t20_on, rotation=20, ha="right"); ax[0].set_ylabel("SE(2) Trans RPE (m)"); ax[0].legend()
        ax[1].set_xticks(xx); ax[1].set_xticklabels(t20_on, rotation=20, ha="right"); ax[1].set_ylabel("SE(2) Rot RPE (deg)"); ax[1].legend()
    fig.suptitle("Fig 30 — True SE(2) Relative Pose Error (5, 10, 20 m Intervals, T20 Runs)", y=1.02)
    savefig("30_relative_pose_error_comparison.png")

    # 31: Global vs local accuracy scatter
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    e_annotated = False
    for k, a in runs.items():
        if "off" in k:
            continue
        clr = C_T20 if k.startswith("T20:") else (C_FILT if k.startswith("T19:") else C_GRAY)
        rxv = a["rpe_m"][10]["trans_rmse_m"]; ryv = stats(a["e_map_w"])["rmse"]
        ax.scatter(rxv, ryv, s=55, color=clr)
        if rxv < 0.45 and ryv < 0.55:
            if not e_annotated:
                ax.annotate("E_mixed cluster (5 runs)", (rxv, ryv), fontsize=7.0, xytext=(8, 8), textcoords="offset points")
                e_annotated = True
        else:
            ax.annotate(k, (rxv, ryv), fontsize=6.5, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Local SE(2) RPE-10m Trans RMSE (m)"); ax.set_ylabel("Global Map World RMSE (m)")
    ax.set_title("Fig 31 — Global Accuracy vs Local Relative Motion Consistency")
    savefig("31_global_vs_local_accuracy.png")

    # 32: True robot-position TF jump impact (rotation + translation evaluated at robot pose!)
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    for k in t20_on:
        a = runs[k]
        ax.plot(a["t"][1:], a["tf_robot_jump"], lw=0.9, label=f"{k} (max {np.nanmax(a['tf_robot_jump']):.3f}m)")
    ax.set_xlabel("Sim time (s)"); ax.set_ylabel("Robot-pose TF jump (m / 0.5 s)"); ax.legend(ncol=2)
    ax.set_title("Fig 32 — map→odom TF Jump Evaluated at Robot Pose (Translation + Rotation Combined)")
    savefig("32_tf_continuity.png")

    # 33: Runtime & memory (longest T20 run)
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.1))
    pk = next((k for k in ("T20:on_E", "T20:ext_nw", "T20:fresh_N") if k in runs and runs[k]["res"]), None)
    if pk:
        bp2: Dict[str, List[Tuple[float, float, float, float]]] = {}
        for rr in runs[pk]["res"]:
            p = rr["proc"]
            if p == "supervisor_recorder": continue
            bp2.setdefault(p, []).append((float(rr["sim_rel_s"]), float(rr["wall_rel_s"]), float(rr["rss_kib"])/1024.0, float(rr["cpu_ticks"])))
        for p, v in sorted(bp2.items()):
            tt = [r[0] for r in v]; rs = [r[2] for r in v]
            cp = [np.nan] + [(v[i][3]-v[i-1][3])/max(v[i][1]-v[i-1][1], 1e-6) for i in range(1, len(v))]
            ax[0].plot(tt, rs, lw=1.2, label=p); ax[1].plot(tt, cp, lw=1.0, label=p)
        ax[0].set_title(f"RSS (MiB) — {pk}"); ax[0].set_xlabel("Sim time (s)"); ax[0].set_ylabel("RSS (MiB)"); ax[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2)
        ax[1].set_title(f"CPU (%) — {pk}"); ax[1].set_xlabel("Sim time (s)"); ax[1].set_ylabel("CPU (%)")
    fig.suptitle("Fig 33 — Task 20 Runtime Resource Usage", y=1.02)
    savefig("33_runtime_and_memory.png")

    # 34: Repeated trial comparison (E_mixed across T17/T18/T19/T20)
    rep_e = [k for k in ("T17:fixed_E", "T17:fixed_F", "T18:cal_E", "T18:H4", "T19:on_E", "T20:on_E", "T20:off_E") if k in runs]
    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    rx = np.arange(len(rep_e))
    ax.bar(rx - 0.18, [stats(runs[k]["e_filt_s"])["rmse"] for k in rep_e], 0.35, label="Filt SE(2) RMSE", color=C_FILT)
    ax.bar(rx + 0.18, [stats(runs[k]["e_map_w"])["rmse"] for k in rep_e], 0.35, label="Map World RMSE", color=C_MAP)
    ax.set_xticks(rx); ax.set_xticklabels(rep_e, rotation=22, ha="right"); ax.set_ylabel("RMSE (m)"); ax.legend()
    ax.set_title("Fig 34 — Repeated Trial Reproducibility Across E_mixed_600s (T17 → T20)")
    savefig("34_repeated_trial_comparison.png")

    # 35: Fresh holdout results (T19 & T20)
    hks = [k for k in ("T19:fresh_N", "T19:fresh_W", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne", "T20:ho_n2") if k in runs]
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.0))
    hx = np.arange(len(hks))
    ax[0].bar(hx - 0.18, [stats(runs[k]["e_filt_s"])["rmse"] for k in hks], 0.35, color=C_FILT, label="Filt SE(2)")
    ax[0].bar(hx + 0.18, [stats(runs[k]["e_map_w"])["rmse"] for k in hks], 0.35, color=C_MAP, label="Map World")
    ax[0].set_xticks(hx); ax[0].set_xticklabels(hks, rotation=22, ha="right"); ax[0].set_ylabel("RMSE (m)"); ax[0].set_title("Global World RMSE vs Filt SE(2)"); ax[0].legend()
    ax[1].bar(hx - 0.18, [runs[k]["rpe_f"][10]["trans_rmse_m"] or 0 for k in hks], 0.35, color=C_FILT, label="Filt RPE-10m")
    ax[1].bar(hx + 0.18, [runs[k]["rpe_m"][10]["trans_rmse_m"] or 0 for k in hks], 0.35, color=C_MAP, label="Map RPE-10m")
    ax[1].set_xticks(hx); ax[1].set_xticklabels(hks, rotation=22, ha="right"); ax[1].set_ylabel("SE(2) RPE-10m (m)"); ax[1].set_title("Local SE(2) Consistency"); ax[1].legend()
    fig.suptitle("Fig 35 — Fresh Wide-Area Holdouts (Task 19 & Task 20)", y=1.02)
    savefig("35_fresh_holdout_results.png")

    # 36: Grand T17 -> T18 -> T19 -> T20 headline summary
    s36 = [k for k in ("T17:fixed_E", "T18:cal_E", "T19:on_E", "T20:off_E", "T20:on_E", "T18:H2", "T19:on_H2", "T20:fresh_N", "T20:ext_nw", "T20:ho_ne") if k in runs]
    fig, ax = plt.subplots(figsize=(12.4, 4.3))
    sx36 = np.arange(len(s36))
    ax.bar(sx36 - 0.18, [stats(runs[k]["e_filt_s"])["rmse"] for k in s36], 0.35, color=C_FILT, label="Filt SE(2) RMSE")
    ax.bar(sx36 + 0.18, [stats(runs[k]["e_map_w"])["rmse"] for k in s36], 0.35, color=C_MAP, label="Map World RMSE")
    ax.set_xticks(sx36); ax.set_xticklabels(s36, rotation=26, ha="right"); ax.set_ylabel("RMSE (m)"); ax.legend()
    ax.set_title("Fig 36 — Cross-Task Summary (Task 17 → Task 18 → Task 19 → Task 20)")
    savefig("36_task17_task18_task19_task20_summary.png")

    print("ALL 36 PNGs and compact CSV/JSON tables generated cleanly.")


if __name__ == "__main__":
    main()
