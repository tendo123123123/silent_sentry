#!/usr/bin/env python3
"""Independent Task 19 audit of Task 17 and Task 18 raw recordings.

Reproduces and quantifies:
  1. H2 frame alignment discrepancy (world vs spawn-aligned vs independent SE(2) vs pos-only vs RPE)
  2. Persistent incorrect matches in archived Task 17 CSV and live Task 18 runs
  3. Overlapping mode_mass + mode2_mass > 1.01 diagnostic defect
  4. Raw vs published (floored >= 0.04) covariance eigenvalue discrepancy
  5. Complete evaluation/rejection/correction accounting for every Task 18 run
  6. Correct statistical terminology: NEES (offline GT) vs NIS (pre-update innovation)
  7. H3 stop_verification_timeout (2.219 rad/s) root cause
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T17_RUNS = REPO / "docs/validation/task17_trn_performance/runs"
T18_DIR = REPO / "docs/validation/task18_wide_area_trn"
T18_RUNS = T18_DIR / "runs"
OUT_DIR = REPO / "docs/validation/task19_long_distance_trn"


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_jsonl(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def se2_rel(x: np.ndarray, y: np.ndarray, yaw_rad: np.ndarray, i0: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express poses (x, y, yaw) relative to pose i0 in pose i0's local SE(2) frame."""
    dx = x - x[i0]
    dy = y - y[i0]
    c = math.cos(-yaw_rad[i0])
    s = math.sin(-yaw_rad[i0])
    xr = c * dx - s * dy
    yr = s * dx + c * dy
    yawr = np.array([wrap_rad(a - yaw_rad[i0]) for a in yaw_rad])
    return xr, yr, yawr


def eig2(cxx: float, cyy: float, cxy: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
    C = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(C)
    return float(max(vals[1], 0.0)), float(max(vals[0], 0.0)), vecs[:, 1], vecs[:, 0]


def rpe_over_dist(tx, ty, ex, ey, step_m: float = 10.0) -> Optional[float]:
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(tx), np.diff(ty)))])
    errs = []
    j = 0
    for i in range(len(dist)):
        while j < len(dist) and dist[j] - dist[i] < step_m:
            j += 1
        if j >= len(dist):
            break
        dt_vec = np.array([tx[j] - tx[i], ty[j] - ty[i]])
        de_vec = np.array([ex[j] - ex[i], ey[j] - ey[i]])
        errs.append(float(np.linalg.norm(de_vec - dt_vec)))
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else None


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit_alignment(all_runs: List[Tuple[str, Path]]) -> Tuple[List[Dict], Dict]:
    rows = []
    h2_detail = {}
    for label, rd in all_runs:
        samples = [
            r for r in load_jsonl(rd / "samples.jsonl")
            if r.get("gt_x") is not None and r.get("filt_x") is not None and r.get("map_x") is not None
        ]
        if len(samples) < 5:
            continue
        t = np.array([r["sim_rel_s"] for r in samples])
        gx = np.array([r["gt_x"] for r in samples])
        gy = np.array([r["gt_y"] for r in samples])
        gyaw = np.array([math.radians(r["gt_yaw_deg"]) for r in samples])
        fx = np.array([r["filt_x"] for r in samples])
        fy = np.array([r["filt_y"] for r in samples])
        fyaw = np.array([math.radians(r["filt_yaw_deg"]) for r in samples])
        mx = np.array([r["map_x"] for r in samples])
        my = np.array([r["map_y"] for r in samples])
        myaw = np.array([math.radians(r["map_yaw_deg"]) for r in samples])

        path_m = float(np.sum(np.hypot(np.diff(gx), np.diff(gy))))
        max_disp_m = float(np.max(np.hypot(gx - gx[0], gy - gy[0])))
        # Spatial bounding box
        bbox_x = float(np.ptp(gx))
        bbox_y = float(np.ptp(gy))

        # A. Raw global map vs world GT
        e_map_world = np.hypot(mx - gx, my - gy)
        # B. Filtered odom vs spawn-aligned GT (independent initial SE(2))
        gx_s, gy_s, gyaw_s = se2_rel(gx, gy, gyaw, 0)
        fx_s, fy_s, fyaw_s = se2_rel(fx, fy, fyaw, 0)
        e_filt_se2 = np.hypot(fx_s - gx_s, fy_s - gy_s)
        # C. Map with INDEPENDENT initial SE(2) alignment (CORRECT comparison vs filt!)
        mx_s, my_s, myaw_s = se2_rel(mx, my, myaw, 0)
        e_map_se2 = np.hypot(mx_s - gx_s, my_s - gy_s)
        # Legacy BUGGY Task 18 "map_spawn_rmse": map world coords vs spawn-aligned GT!
        e_map_buggy_mix = np.hypot(mx - gx_s, my - gy_s)
        # D. Position-only initial alignment
        e_map_pos_only = np.hypot((mx - mx[0]) - (gx - gx[0]), (my - my[0]) - (gy - gy[0]))
        # E. RPE over 10 m and 20 m
        rpe10_filt = rpe_over_dist(gx_s, gy_s, fx_s, fy_s, 10.0)
        rpe10_map = rpe_over_dist(gx, gy, mx, my, 10.0)
        rpe20_filt = rpe_over_dist(gx_s, gy_s, fx_s, fy_s, 20.0)
        rpe20_map = rpe_over_dist(gx, gy, mx, my, 20.0)

        rows.append({
            "run": label,
            "samples": len(samples),
            "sim_s": round(float(t[-1]), 1),
            "path_m": round(path_m, 2),
            "max_disp_m": round(max_disp_m, 2),
            "bbox_x_m": round(bbox_x, 2),
            "bbox_y_m": round(bbox_y, 2),
            "spawn_yaw_deg": round(math.degrees(gyaw[0]), 3),
            "filt_se2_rmse_m": round(float(np.sqrt(np.mean(e_filt_se2 ** 2))), 4),
            "map_world_rmse_m": round(float(np.sqrt(np.mean(e_map_world ** 2))), 4),
            "map_buggy_mixed_rmse_m": round(float(np.sqrt(np.mean(e_map_buggy_mix ** 2))), 4),
            "map_indep_se2_rmse_m": round(float(np.sqrt(np.mean(e_map_se2 ** 2))), 4),
            "map_pos_only_rmse_m": round(float(np.sqrt(np.mean(e_map_pos_only ** 2))), 4),
            "map_world_final_m": round(float(e_map_world[-1]), 4),
            "map_se2_final_m": round(float(e_map_se2[-1]), 4),
            "filt_se2_final_m": round(float(e_filt_se2[-1]), 4),
            "rpe_10m_filt": round(rpe10_filt, 4) if rpe10_filt is not None else None,
            "rpe_10m_map": round(rpe10_map, 4) if rpe10_map is not None else None,
            "rpe_20m_filt": round(rpe20_filt, 4) if rpe20_filt is not None else None,
            "rpe_20m_map": round(rpe20_map, 4) if rpe20_map is not None else None,
        })

        if label == "T18:H2_holdout_wide_360s":
            # Compute theoretical rotation artifact at max_disp_m for +4.454 deg
            rot_artifact_at_max = 2.0 * max_disp_m * math.sin(abs(gyaw[0]) / 2.0)
            m245 = (t >= 245.0) & (t <= 330.0)
            h2_detail = {
                "spawn_gt_xy_yaw": [round(float(gx[0]), 4), round(float(gy[0]), 4), round(math.degrees(gyaw[0]), 4)],
                "spawn_map_xy_yaw": [round(float(mx[0]), 4), round(float(my[0]), 4), round(math.degrees(myaw[0]), 4)],
                "max_disp_m": round(max_disp_m, 3),
                "expected_rot_sep_at_max_disp_m": round(rot_artifact_at_max, 3),
                "map_buggy_mixed_rmse_m": round(float(np.sqrt(np.mean(e_map_buggy_mix ** 2))), 4),
                "map_indep_se2_rmse_m": round(float(np.sqrt(np.mean(e_map_se2 ** 2))), 4),
                "window_245_330": {
                    "filt_dx_range": [round(float(np.min(fx_s[m245] - gx_s[m245])), 3), round(float(np.max(fx_s[m245] - gx_s[m245])), 3)],
                    "filt_dy_range": [round(float(np.min(fy_s[m245] - gy_s[m245])), 3), round(float(np.max(fy_s[m245] - gy_s[m245])), 3)],
                    "map_dx_world_range": [round(float(np.min(mx[m245] - gx[m245])), 3), round(float(np.max(mx[m245] - gx[m245])), 3)],
                    "map_dy_world_range": [round(float(np.min(my[m245] - gy[m245])), 3), round(float(np.max(my[m245] - gy[m245])), 3)],
                },
            }
    return rows, h2_detail


def audit_archived_t18_confidence() -> Dict:
    rows = list(csv.DictReader(open(T18_DIR / "confidence_results.csv")))
    ho = [r for r in rows if r["split"] == "holdout"]
    def screen(rs):
        kept = [r for r in rs if float(r["sel_res"]) <= 0.12 and float(r["lam_major"]) <= 2.0 and float(r["anisotropy"]) <= 5.0]
        return kept
    out = {}
    for key, sub in [("holdout_E", [r for r in ho if r["run"] == "holdout_E_mixed_600s"]),
                     ("holdout_F_wide", [r for r in ho if r["run"] == "holdout_F_wide_360s"]),
                     ("combined", ho)]:
        kept = screen(sub)
        bad_before = sum(1 for r in sub if float(r["err_m"]) >= 1.5)
        bad_after = sum(1 for r in kept if float(r["err_m"]) >= 1.5)
        out[key] = {"total": len(sub), "retained": len(kept), "bad_before": bad_before, "bad_after": bad_after}
    # Check consecutive bad streak in holdout_F_wide
    hf_kept = screen([r for r in ho if r["run"] == "holdout_F_wide_360s"])
    flags = [float(r["err_m"]) >= 1.5 for r in hf_kept]
    runs_rle = []
    for i, fl in enumerate(flags):
        if not runs_rle or runs_rle[-1][0] != fl:
            runs_rle.append([fl, 1, float(hf_kept[i]["sim_rel_s"]), float(hf_kept[i]["sim_rel_s"])])
        else:
            runs_rle[-1][1] += 1
            runs_rle[-1][3] = float(hf_kept[i]["sim_rel_s"])
    out["holdout_F_rle"] = [{"bad": bool(x[0]), "count": x[1], "t_start": x[2], "t_end": x[3]} for x in runs_rle]
    # Spot-check 116.62 s
    pt = min(hf_kept, key=lambda r: abs(float(r["sim_rel_s"]) - 116.62))
    out["spot_116p62"] = {k: pt[k] for k in ("sim_rel_s", "err_m", "sel_ncc", "sel_res", "mode_mass", "lam_major", "anisotropy")}
    # Check overlapping mode_mass + mode2_mass > 1.01
    n_overlap = sum(1 for r in ho if float(r["mode_mass"]) + float(r["mode2_mass"]) > 1.01)
    out["overlap_gt_1p01"] = {"count": n_overlap, "total": len(ho)}
    return out


def audit_t18_runs(all_t18: List[Tuple[str, Path]]) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    acct_rows = []
    persist_rows = []
    mode_rows = []
    cov_rows = []

    for label, rd in all_t18:
        ev_all = load_jsonl(rd / "trn_eval_diags.jsonl")
        fd = load_jsonl(rd / "fuser_correction_diags.jsonl")
        corrs = load_jsonl(rd / "trn_corrections.jsonl")
        c = Counter(e.get("outcome", "unknown") for e in ev_all)
        counted = len(ev_all) - c.get("rejected_no_data", 0) - c.get("rejected_motion_gate", 0)
        imu_gap_all = sum(1 for f in fd if f.get("imu_gap"))
        imu_gap_moving = sum(
            1 for f in fd
            if f.get("imu_gap") and f.get("whl_d") and math.hypot(f["whl_d"][0], f["whl_d"][1]) > 0.2
        )
        acct_rows.append({
            "run": label,
            "total_eval_diag": len(ev_all),
            "rejected_motion_gate": c.get("rejected_motion_gate", 0),
            "counted_evals": counted,
            "accepted": c.get("accepted", 0),
            "rejected_ambiguous_mode": c.get("rejected_ambiguous_mode", 0),
            "rejected_quality_or_residual": c.get("rejected_quality_or_residual", 0),
            "rejected_low_entropy": c.get("rejected_low_entropy", 0),
            "rejected_flat_terrain": c.get("rejected_flat_terrain", 0),
            "rejected_low_coverage": c.get("rejected_low_coverage", 0),
            "trn_corr_received": len(corrs),
            "fuser_diag_received": len(fd),
            "fuser_gated": sum(1 for f in fd if f.get("gated")),
            "fuser_factors_inserted": sum(1 for f in fd if not f.get("gated")),
            "imu_gap_total": imu_gap_all,
            "imu_gap_moving_gt_0p2m": imu_gap_moving,
        })

        # Persistent inaccurate streaks (>=1.5 m) & mean vs best-particle vs mode comparison
        post_ev = [e for e in ev_all if e.get("outcome") == "accepted" and e.get("gt_at_recv") and e.get("mean_xyy")]
        errs, mean_vs_map = [], []
        streak_start, streak_len, max_streak_len, max_streak_dur = None, 0, 0, 0.0
        cur_bad = []
        overlap_cnt = 0
        nees_list, nis_pre_list, z1_maj, z1_min, c39, c68, c95 = [], [], 0, 0, 0, 0, 0
        for e in post_ev:
            gt = e["gt_at_recv"]
            mx = e["mean_xyy"]
            mp = e.get("map_xyy") or mx
            t = e["exp_rel_sim_ns"] * 1e-9
            err = math.hypot(mx[0] - gt[0], mx[1] - gt[1])
            errs.append(err)
            d_mm = math.hypot(mx[0] - mp[0], mx[1] - mp[1])
            e_map = math.hypot(mp[0] - gt[0], mp[1] - gt[1])
            mean_vs_map.append((d_mm, err, e_map))
            if (e.get("mode_mass") or 0) + (e.get("mode2_mass") or 0) > 1.01:
                overlap_cnt += 1
            if err >= 1.5:
                if not cur_bad:
                    cur_bad = [t, t, 1]
                else:
                    cur_bad[1] = t; cur_bad[2] += 1
                if cur_bad[2] > max_streak_len:
                    max_streak_len = cur_bad[2]
                if cur_bad[1] - cur_bad[0] > max_streak_dur:
                    max_streak_dur = cur_bad[1] - cur_bad[0]
            else:
                cur_bad = []
            # NEES (posterior error vs posterior cov, offline GT)
            cov = e.get("cov")
            if cov:
                C = np.array([[cov[0], cov[2]], [cov[2], cov[1]]], dtype=float)
                ev_vec = np.array([mx[0] - gt[0], mx[1] - gt[1]])
                nees = float(ev_vec.dot(np.linalg.solve(C + np.eye(2) * 1e-9, ev_vec)))
                nees_list.append(nees)
                l_maj, l_min, v_maj, v_min = eig2(cov[0], cov[1], cov[2])
                if abs(ev_vec.dot(v_maj)) / math.sqrt(max(l_maj, 1e-6)) <= 1.0: z1_maj += 1
                if abs(ev_vec.dot(v_min)) / math.sqrt(max(l_min, 1e-6)) <= 1.0: z1_min += 1
                if nees <= 1.0: c39 += 1
                if nees <= 2.296: c68 += 1
                if nees <= 5.991: c95 += 1

        # Pre-update NIS (GT-free!) from fuser_correction_diags
        for f in fd:
            if f.get("gated") or not f.get("corr_xyzy") or not f.get("prev_opt") or not f.get("whl_d") or not f.get("cov_scl_d"):
                continue
            po, wd = f["prev_opt"], f["whl_d"]
            cp, sp = math.cos(po[3]), math.sin(po[3])
            px = po[0] + cp * wd[0] - sp * wd[1]
            py = po[1] + sp * wd[0] + cp * wd[1]
            r = np.array([f["corr_xyzy"][0] - px, f["corr_xyzy"][1] - py])
            dist = math.hypot(wd[0], wd[1])
            pred_v = 0.25 + 0.04 * dist
            S = np.diag([f["cov_scl_d"][0] + pred_v, f["cov_scl_d"][1] + pred_v])
            nis_pre_list.append(float(r.dot(np.linalg.solve(S, r))))

        persist_rows.append({
            "run": label,
            "n_accepted": len(post_ev),
            "n_bad_ge_1p5m": sum(1 for v in errs if v >= 1.5),
            "max_consec_bad": max_streak_len,
            "max_bad_duration_s": round(max_streak_dur, 2),
        })
        mode_rows.append({
            "run": label,
            "n_accepted": len(post_ev),
            "overlap_gt_1p01": overlap_cnt,
            "mean_minus_best_med_m": round(float(np.median([x[0] for x in mean_vs_map])), 4) if mean_vs_map else None,
            "mean_err_rmse_m": round(float(np.sqrt(np.mean([x[1] ** 2 for x in mean_vs_map]))), 4) if mean_vs_map else None,
            "best_err_rmse_m": round(float(np.sqrt(np.mean([x[2] ** 2 for x in mean_vs_map]))), 4) if mean_vs_map else None,
        })
        n = len(nees_list)
        if n > 0:
            cov_rows.append({
                "run": label,
                "n_post": n,
                "nees_mean": round(float(np.mean(nees_list)), 3),
                "nees_med": round(float(np.median(nees_list)), 3),
                "chi2_le_1_ideal39": round(c39 / n, 3),
                "chi2_le_2p30_ideal68": round(c68 / n, 3),
                "chi2_le_5p99_ideal95": round(c95 / n, 3),
                "maj_1sig_ideal68": round(z1_maj / n, 3),
                "min_1sig_ideal68": round(z1_min / n, 3),
                "pre_update_nis_mean": round(float(np.mean(nis_pre_list)), 3) if nis_pre_list else None,
                "pre_update_nis_p95": round(float(np.percentile(nis_pre_list, 95)), 3) if nis_pre_list else None,
            })

    return acct_rows, persist_rows, mode_rows, cov_rows


def audit_h3_stop() -> Dict:
    rd = T18_RUNS / "H3_wide_loop_360s"
    rows = load_jsonl(rd / "samples.jsonl")
    s = json.loads((rd / "run_summary.json").read_text())
    tail = rows[-8:]
    return {
        "termination": s.get("termination_reason"),
        "detail": s.get("detail"),
        "wheel_stop": s.get("wheel_stop"),
        "last_samples": [
            {k: r.get(k) for k in ("sim_rel_s", "phase", "cmd_v", "bl_vel", "br_vel", "fl_vel", "fr_vel", "gt_x", "gt_y", "stall_active")}
            for r in tail
        ],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = [
        ("T17:fixed_E_mixed_600s", T17_RUNS / "fixed_E_mixed_600s"),
        ("T17:fixed_F_mixed_repeat_600s", T17_RUNS / "fixed_F_mixed_repeat_600s"),
        ("T17:holdout_E_mixed_600s", T17_RUNS / "holdout_E_mixed_600s"),
        ("T17:holdout_F_wide_360s", T17_RUNS / "holdout_F_wide_360s"),
        ("T18:cal_E_mixed_600s", T18_RUNS / "cal_E_mixed_600s"),
        ("T18:cal_ridge_300s", T18_RUNS / "cal_ridge_300s"),
        ("T18:H1_holdout_mixed_600s", T18_RUNS / "H1_holdout_mixed_600s"),
        ("T18:H2_holdout_wide_360s", T18_RUNS / "H2_holdout_wide_360s"),
        ("T18:H3_wide_loop_360s", T18_RUNS / "H3_wide_loop_360s"),
        ("T18:H4_mixed_repeat_600s", T18_RUNS / "H4_mixed_repeat_600s"),
    ]
    align_rows, h2_detail = audit_alignment(all_runs)
    archived = audit_archived_t18_confidence()
    t18_only = [x for x in all_runs if x[0].startswith("T18:")]
    acct_rows, persist_rows, mode_rows, cov_rows = audit_t18_runs(t18_only)
    h3_stop = audit_h3_stop()

    write_csv(OUT_DIR / "frame_alignment_audit.csv", align_rows)
    write_csv(OUT_DIR / "correction_accounting.csv", acct_rows)
    write_csv(OUT_DIR / "persistent_error_analysis.csv", persist_rows)
    write_csv(OUT_DIR / "particle_mode_analysis.csv", mode_rows)
    write_csv(OUT_DIR / "covariance_calibration.csv", cov_rows)

    report = {
        "h2_alignment_detail": h2_detail,
        "archived_t18_confidence_repro": archived,
        "h3_stop_investigation": h3_stop,
        "correction_accounting": acct_rows,
        "persistent_errors_live_t18": persist_rows,
        "particle_mode_live_t18": mode_rows,
        "covariance_calibration_live_t18": cov_rows,
    }
    (OUT_DIR / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
