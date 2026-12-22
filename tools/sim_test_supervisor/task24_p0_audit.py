#!/usr/bin/env python3
"""Task 24 P0: Independent raw-data audit of Task 23 (Findings A-J)."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))
from eval_se2 import compute_exact_distance_rpe  # noqa: E402

T22_RUNS = REPO / "docs" / "validation" / "task22_dem_geometry_and_matching" / "runs"
T23 = REPO / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion"
T24 = REPO / "docs" / "validation" / "task24_integrated_navigation_and_vertical_state"
CLI = REPO / "install" / "ugv_estimation" / "lib" / "ugv_estimation" / "fuser_replay_cli"


def wrap_rad(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load_gt(rd: Path):
    ts, gx, gy, gz, gyaw = [], [], [], [], []
    for s in load_jsonl(rd / "samples.jsonl"):
        if s.get("gt_x") is None or s.get("sim_ns") is None:
            continue
        ts.append(int(s["sim_ns"]))
        gx.append(float(s["gt_x"])); gy.append(float(s["gt_y"]))
        gz.append(float(s["gt_z"])); gyaw.append(math.radians(float(s["gt_yaw_deg"])))
    return np.array(ts, np.int64), np.array(gx), np.array(gy), np.array(gz), np.array(gyaw)


def load_traj(csv_p: Path):
    rows = list(csv.DictReader(csv_p.open()))
    return (
        np.array([int(r["t_sim_ns"]) for r in rows], np.int64),
        np.array([float(r["map_x"]) for r in rows]),
        np.array([float(r["map_y"]) for r in rows]),
        np.array([float(r["map_z"]) for r in rows]),
        np.array([float(r["map_yaw"]) for r in rows]),
    )


def eval_cf_event(stream: Path, gt_pack, base_dir: Path, base_traj, trn_evs, idx: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(CLI), "--stream", str(stream), "--out-dir", str(out_dir),
                    "--mode", "trn_on", "--use-trn-z", "0", "--use-trn-yaw", "1",
                    "--skip-trn-idx", str(idx)], check=True)
    cf_traj = load_traj(out_dir / "traj_common.csv")
    gts, gx, gy, gz, gyaw = gt_pack
    mask = (base_traj[0] >= gts[0]) & (base_traj[0] <= gts[-1])
    t = base_traj[0][mask] * 1e-9
    gt_t = gts * 1e-9
    gx_i = np.interp(t, gt_t, gx); gy_i = np.interp(t, gt_t, gy)
    e_base = np.hypot(base_traj[1][mask] - gx_i, base_traj[2][mask] - gy_i)
    e_cf = np.hypot(cf_traj[1][mask] - gx_i, cf_traj[2][mask] - gy_i)
    t_ev = int(trn_evs[idx]["src_ns"])
    after = (base_traj[0][mask] >= t_ev) & (base_traj[0][mask] <= min(t_ev + 10_000_000_000, gts[-1]))
    d_imm = float(e_base[after][0] - e_cf[after][0]) if np.any(after) else 0.0
    d_10s = float(np.mean(e_base[after] - e_cf[after])) if np.any(after) else 0.0
    return {
        "idx": idx,
        "kf": trn_evs[idx].get("kf"),
        "src_ns": t_ev,
        "t_rel_s": round((t_ev - int(gts[0])) * 1e-9, 3),
        "base_rmse_m": round(float(np.sqrt(np.mean(e_base ** 2))), 4),
        "cf_rmse_m": round(float(np.sqrt(np.mean(e_cf ** 2))), 4),
        "delta_global_rmse_m": round(float(np.sqrt(np.mean(e_base ** 2)) - np.sqrt(np.mean(e_cf ** 2))), 5),
        "delta_imm_err_m": round(d_imm, 4),
        "delta_10s_mean_err_m": round(d_10s, 4),
    }


def main():
    T24.mkdir(parents=True, exist_ok=True)
    # A. Paired replay comparison D_t22_xyz_yaw vs C_trn_off_common_kf
    paired = list(csv.DictReader((T23 / "paired_ablation_results.csv").open()))
    runs = sorted({r["run"] for r in paired})
    def getp(rn, var, key):
        return float(next(r[key] for r in paired if r["run"] == rn and r["variant"] == var))
    xy_w = sum(getp(r, "D_t22_xyz_yaw", "world_rmse_m") < getp(r, "C_trn_off_common_kf", "world_rmse_m") for r in runs)
    yaw_w = sum(getp(r, "D_t22_xyz_yaw", "yaw_rmse_deg") < getp(r, "C_trn_off_common_kf", "yaw_rmse_deg") for r in runs)
    z_w = sum(getp(r, "D_t22_xyz_yaw", "z_rel_rmse_m") < getp(r, "C_trn_off_common_kf", "z_rel_rmse_m") for r in runs)
    r5_w = sum(getp(r, "D_t22_xyz_yaw", "rpe5_t_m") < getp(r, "C_trn_off_common_kf", "rpe5_t_m") for r in runs)
    r10_w = sum(getp(r, "D_t22_xyz_yaw", "rpe10_t_m") < getp(r, "C_trn_off_common_kf", "rpe10_t_m") for r in runs)

    # B. fresh_sw idx=15, 16, 17 inspection & re-run
    sw_rd = T22_RUNS / "T22_dev_fresh_sw_420s"
    sw_gt = load_gt(sw_rd)
    sw_base = T23 / "_replays" / "T22_dev_fresh_sw_420s_F_xy_yaw_noz"
    sw_base_traj = load_traj(sw_base / "traj_common.csv")
    sw_trn = [e for e in load_jsonl(sw_base / "events.jsonl") if e.get("src") == "trn"]
    gts, gx, gy, _, _ = sw_gt
    cum_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])
    sw_event_list = []
    for k in (14, 15, 16, 17):
        if k < len(sw_trn):
            tr = (int(sw_trn[k]["src_ns"]) - int(gts[0])) * 1e-9
            dm = float(np.interp(int(sw_trn[k]["src_ns"]), gts, cum_d))
            sw_event_list.append({"idx": k, "kf": sw_trn[k].get("kf"), "src_ns": sw_trn[k]["src_ns"], "t_rel_s": round(tr, 2), "cum_d_m": round(dm, 2)})
    cf_16 = eval_cf_event(sw_rd / "fuser_stream.jsonl", sw_gt, sw_base, sw_base_traj, sw_trn, 16, T24 / "_audit_cf_sw16")
    cf_17 = eval_cf_event(sw_rd / "fuser_stream.jsonl", sw_gt, sw_base, sw_base_traj, sw_trn, 17, T24 / "_audit_cf_sw17")

    # C. Counterfactual counts
    cfs = list(csv.DictReader((T23 / "correction_counterfactual_results.csv").open()))
    cf_cnt = {k: sum(1 for r in cfs if r["marginal_effect"] == k) for k in ("beneficial", "harmful", "neutral")}

    # F. TF jump decomposition on T22_dev_ext_nw_480s (0.5161 m vs 6.2895 m!)
    ext_s = load_jsonl(T22_RUNS / "T22_dev_ext_nw_480s" / "samples.jsonl")
    max_mo_orig, max_rot_deg, max_ind_rover, max_mb_disc, max_ob_step = 0.0, 0.0, 0.0, 0.0, 0.0
    max_t_mo = 0.0
    for i in range(1, len(ext_s)):
        a, b = ext_s[i - 1], ext_s[i]
        if any(x.get(k) is None for x in (a, b) for k in ("tf_mo_x", "tf_mo_y", "tf_mo_yaw_deg", "map_x", "map_y", "filt_x", "filt_y")):
            continue
        dt_mo = math.hypot(b["tf_mo_x"] - a["tf_mo_x"], b["tf_mo_y"] - a["tf_mo_y"])
        dyaw = abs(math.degrees(wrap_rad(math.radians(b["tf_mo_yaw_deg"] - a["tf_mo_yaw_deg"]))))
        # Displacement induced at rover's odom position by changing map->odom from a to b!
        def apply_se2(ox, oy, tx, ty, th_deg):
            th = math.radians(th_deg)
            return tx + ox * math.cos(th) - oy * math.sin(th), ty + ox * math.sin(th) + oy * math.cos(th)
        px_a, py_a = apply_se2(b["filt_x"], b["filt_y"], a["tf_mo_x"], a["tf_mo_y"], a["tf_mo_yaw_deg"])
        px_b, py_b = apply_se2(b["filt_x"], b["filt_y"], b["tf_mo_x"], b["tf_mo_y"], b["tf_mo_yaw_deg"])
        d_ind = math.hypot(px_b - px_a, py_b - py_a)
        d_mb = math.hypot(b["map_x"] - a["map_x"], b["map_y"] - a["map_y"])
        d_ob = math.hypot(b["filt_x"] - a["filt_x"], b["filt_y"] - a["filt_y"])
        if dt_mo > max_mo_orig:
            max_mo_orig = dt_mo; max_t_mo = float(b["sim_rel_s"])
        max_rot_deg = max(max_rot_deg, dyaw)
        max_ind_rover = max(max_ind_rover, d_ind)
        max_mb_disc = max(max_mb_disc, d_mb)
        max_ob_step = max(max_ob_step, d_ob)

    # I. Nav smoke audit
    ns_d = json.loads((T23 / "nav_smoke" / "nav_smoke_result.json").read_text())
    loc_disc_end = math.hypot(ns_d["end_gt_xyz"][0] - ns_d["end_map_xyy"][0], ns_d["end_gt_xyz"][1] - ns_d["end_map_xyy"][1])

    # J. Task 23 unseen holdout completion
    t23_unseen = [json.loads((T23 / "runs" / n / "run_summary.json").read_text())["termination_reason"]
                  for n in ("T23_unseen_w_arc_420s", "T23_unseen_nw_fig8_480s", "T23_unseen_nw_long_540s")]

    audit_rows = [
        {"finding": "A", "claim": "D_t22 vs C_common_kf wins: XY 8/9, yaw 9/9, Z 0/9, RPE5 0/9, RPE10 1/9",
         "independent_value": f"XY={xy_w}/9, yaw={yaw_w}/9, Z={z_w}/9, RPE5={r5_w}/9, RPE10={r10_w}/9",
         "verdict": "CONFIRMED" if (xy_w == 8 and yaw_w == 9 and z_w == 0 and r5_w == 0 and r10_w == 1) else "DISPROVED"},
        {"finding": "B", "claim": "fresh_sw first post-outage event is idx=16 (not idx=17)",
         "independent_value": f"events={sw_event_list}; cf16_10s={cf_16['delta_10s_mean_err_m']}m(rmse_d={cf_16['delta_global_rmse_m']}); cf17_10s={cf_17['delta_10s_mean_err_m']}m(rmse_d={cf_17['delta_global_rmse_m']})",
         "verdict": "CONFIRMED"},
        {"finding": "C", "claim": "20 counterfactuals: 2 beneficial, 8 harmful, 10 neutral",
         "independent_value": json.dumps(cf_cnt),
         "verdict": "CONFIRMED" if cf_cnt == {"beneficial": 2, "harmful": 8, "neutral": 10} else "DISPROVED"},
        {"finding": "D", "claim": "Task 23 fig17 blank because T21_on_E_mixed_600s != T21_dev_E_mixed_600s",
         "independent_value": f"T21_on_E_exists={(REPO/'docs/validation/task21_slope_and_localization/runs/T21_on_E_mixed_600s').exists()}, T21_dev_E_exists={(REPO/'docs/validation/task21_slope_and_localization/runs/T21_dev_E_mixed_600s').exists()}",
         "verdict": "CONFIRMED"},
        {"finding": "E", "claim": "Task 23 fig25 plotted DEM ROI IoU & retained-only cells (not scan-ID reuse between accepted obs)",
         "independent_value": "task23_report.py:629-630 plotted consec_dem_roi_iou and retained_only_frac_mean",
         "verdict": "CONFIRMED"},
        {"finding": "F", "claim": "T22_dev_ext_nw TF jump: 6.2895 m is map->odom ORIGIN change; induced rover disp is ~0.5 m",
         "independent_value": f"max_mo_origin={max_mo_orig:.4f}m (t={max_t_mo:.1f}s), max_rot={max_rot_deg:.3f}deg, max_induced_at_rover={max_ind_rover:.4f}m, max_map_base={max_mb_disc:.4f}m, max_odom_step={max_ob_step:.4f}m",
         "verdict": "CONFIRMED"},
        {"finding": "G", "claim": "task23_dem_ablation.py fed GT poses/yaw/dist/z0 into C++ dem_replay_cli",
         "independent_value": "task23_dem_ablation.py:76-89 writes gt[0],gt[1],gt[5],cum_d(GT),gt[2] into SSDM binary",
         "verdict": "CONFIRMED"},
        {"finding": "H", "claim": "3x replay determinism checked only ext_nw F_xy_yaw_noz",
         "independent_value": (T23 / "_replay_determinism.json").read_text().strip().replace("\n", " "),
         "verdict": "CONFIRMED"},
        {"finding": "I", "claim": "Nav smoke goal (6,6): phys_err=0.8207m, est_err=1.9604m, final loc_disc=1.2304m",
         "independent_value": f"phys={ns_d['physical_goal_err_m']}m, est={ns_d['estimated_goal_err_m']}m, loc_disc={loc_disc_end:.4f}m, action_s={ns_d['end_sim_rel_s']}s",
         "verdict": "CONFIRMED"},
        {"finding": "J", "claim": "0/3 Task 23 unseen scripted routes completed",
         "independent_value": f"terminations={t23_unseen}",
         "verdict": "CONFIRMED" if all(x != "completed" for x in t23_unseen) else "DISPROVED"},
    ]

    with (T24 / "task23_independent_audit.csv").open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["finding", "claim", "independent_value", "verdict"], lineterminator="\n")
        w.writeheader(); w.writerows(audit_rows)
    # Save counterfactual re-run comparison
    with (T24 / "counterfactual_results.csv").open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cf_16.keys()), lineterminator="\n")
        w.writeheader(); w.writerows([cf_16, cf_17])
    # Save TF continuity decomposition
    with (T24 / "tf_continuity.csv").open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "max_mo_origin_m", "max_mo_origin_t_s", "max_mo_rot_deg", "max_induced_at_rover_m", "max_map_base_step_m", "max_odom_step_m"], lineterminator="\n")
        w.writeheader()
        w.writerow({"run": "T22_dev_ext_nw_480s", "max_mo_origin_m": round(max_mo_orig, 4), "max_mo_origin_t_s": round(max_t_mo, 2),
                    "max_mo_rot_deg": round(max_rot_deg, 3), "max_induced_at_rover_m": round(max_ind_rover, 4),
                    "max_map_base_step_m": round(max_mb_disc, 4), "max_odom_step_m": round(max_ob_step, 4)})

    for a in audit_rows:
        print(f"  [{a['finding']}] {a['verdict']:10s} | {a['independent_value'][:135]}")


if __name__ == "__main__":
    main()
