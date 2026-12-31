#!/usr/bin/env python3
"""Task 23 P1: Temporal measurement dependence, covariance calibration,
posterior output policy (mean/MAP/mode), heading alignment, and terrain availability.

Reads directly from all 11 clean Task 22 raw run directories.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T22_RUNS = REPO / "docs" / "validation" / "task22_dem_geometry_and_matching" / "runs"
OUT = REPO / "docs" / "validation" / "task23_vertical_consistency_and_global_fusion"


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def wrap_rad(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def autocorr(x: np.ndarray, lag: int) -> float | None:
    if len(x) <= lag + 2:
        return None
    x0 = x[:-lag] - np.mean(x[:-lag])
    x1 = x[lag:] - np.mean(x[lag:])
    d = np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1))
    return float(np.sum(x0 * x1) / d) if d > 1e-12 else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted([d for d in T22_RUNS.iterdir() if d.is_dir() and not d.name.startswith("invalid_")])

    dep_rows = []
    ovl_rows = []
    cov_rows = []
    hdg_rows = []
    avl_rows = []
    canon_events = []

    for rd in run_dirs:
        rname = rd.name
        summary = json.loads((rd / "run_summary.json").read_text())
        t_max = float(summary.get("actual_sim_s", 0.0))
        samps = load_jsonl(rd / "samples.jsonl")
        evals = load_jsonl(rd / "trn_eval_diags.jsonl")
        fdiags = load_jsonl(rd / "fuser_correction_diags.jsonl")
        provs = load_jsonl(rd / "local_dem_provenance.jsonl")

        # GT timeline for interpolation
        g_ts = np.array([float(s["sim_rel_s"]) for s in samps if s.get("gt_x") is not None])
        gx = np.array([float(s["gt_x"]) for s in samps if s.get("gt_x") is not None])
        gy = np.array([float(s["gt_y"]) for s in samps if s.get("gt_x") is not None])
        gz = np.array([float(s["gt_z"]) for s in samps if s.get("gt_x") is not None])
        gyaw = np.unwrap(np.array([math.radians(float(s["gt_yaw_deg"])) for s in samps if s.get("gt_x") is not None]))
        mx = np.array([float(s["map_x"]) for s in samps if s.get("gt_x") is not None])
        my = np.array([float(s["map_y"]) for s in samps if s.get("gt_x") is not None])
        myaw = np.unwrap(np.array([math.radians(float(s["map_yaw_deg"])) for s in samps if s.get("gt_x") is not None]))
        fx = np.array([float(s["filt_x"]) for s in samps if s.get("gt_x") is not None])
        fy = np.array([float(s["filt_y"]) for s in samps if s.get("gt_x") is not None])
        fyaw = np.unwrap(np.array([math.radians(float(s["filt_yaw_deg"])) for s in samps if s.get("gt_x") is not None]))
        cum_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])

        # Section 7: Heading alignment & lateral error decomposition
        if len(gx) > 10:
            disp = np.hypot(gx - gx[0], gy - gy[0])
            init_yaw_err = float(wrap_rad(myaw[0] - gyaw[0]))
            proj_lat_err = disp * np.abs(math.sin(init_yaw_err))
            filt_yaw_drift = wrap_rad((fyaw - fyaw[0]) - (gyaw - gyaw[0]))
            map_yaw_err = wrap_rad(myaw - gyaw)
            hdg_rows.append({
                "run": rname, "path_m": round(float(cum_d[-1]), 2), "max_disp_m": round(float(disp.max()), 2),
                "init_yaw_err_deg": round(math.degrees(init_yaw_err), 3),
                "implied_lat_err_max_m": round(float(proj_lat_err.max()), 4),
                "map_abs_yaw_rmse_deg": round(float(np.degrees(np.sqrt(np.mean(map_yaw_err ** 2)))), 3),
                "filt_yaw_drift_rmse_deg": round(float(np.degrees(np.sqrt(np.mean(filt_yaw_drift ** 2)))), 3),
                "map_final_yaw_err_deg": round(float(np.degrees(map_yaw_err[-1])), 3),
                "filt_final_yaw_drift_deg": round(float(np.degrees(filt_yaw_drift[-1])), 3),
            })

        # Section 8: Scan support overlap across DEM publications
        if provs:
            whf = np.array([float(p.get("weighted_hist_frac", 0.0)) for p in provs])
            mxf = np.array([float(p.get("mixed_frac", 0.0)) for p in provs])
            retf = np.array([float(p.get("retained_only_frac", 0.0)) for p in provs])
            uqs = np.array([float(p.get("mean_uniq_scans", 0.0)) for p in provs])
            muqs = np.array([float(p.get("max_uniq_scans", 0.0)) for p in provs])
            ages = np.array([float(p.get("mean_age_s", 0.0)) for p in provs])
            m_ages = np.array([float(p.get("max_age_s", 0.0)) for p in provs])
            # Consecutive grid center displacement
            cxs = np.array([float(p.get("cx", 0.0)) for p in provs])
            cys = np.array([float(p.get("cy", 0.0)) for p in provs])
            step_m = np.hypot(np.diff(cxs), np.diff(cys)) if len(cxs) > 1 else np.array([0.0])
            # Exact square-box 20x20 ROI overlap fraction between consecutive published DEMs
            box_ovl = np.maximum(0.0, 20.0 - np.abs(np.diff(cxs))) * np.maximum(0.0, 20.0 - np.abs(np.diff(cys))) / 400.0 if len(cxs) > 1 else np.array([1.0])
            ovl_rows.append({
                "run": rname, "n_dem_pubs": len(provs),
                "weighted_hist_frac_mean": round(float(whf.mean()), 4),
                "mixed_frac_mean": round(float(mxf.mean()), 4),
                "retained_only_frac_mean": round(float(retf.mean()), 4),
                "mean_uniq_scans": round(float(uqs.mean()), 2),
                "max_uniq_scans_cell": round(float(muqs.max()), 1),
                "mean_age_s": round(float(ages.mean()), 2),
                "max_age_s": round(float(m_ages.max()), 2),
                "consec_dem_step_m": round(float(step_m.mean()), 3),
                "consec_dem_roi_iou": round(float(np.mean(box_ovl / np.maximum(1e-9, 2.0 - box_ovl))), 4),
            })

        # Canonical accepted events & terrain availability
        in_evals = [e for e in evals if (e.get("exp_rel_sim_ns") or 0) * 1e-9 <= t_max + 0.05]
        acc_evals = [e for e in in_evals if e.get("outcome") == "accepted"]
        # Terrain availability & longest outage
        if len(g_ts) > 1:
            acc_t = np.array([(e.get("exp_rel_sim_ns") or 0) * 1e-9 for e in acc_evals])
            if len(acc_t) > 0:
                acc_d = np.interp(acc_t, g_ts, cum_d)
                gaps_s = np.diff(np.concatenate([[0.0], acc_t, [t_max]]))
                gaps_d = np.diff(np.concatenate([[0.0], acc_d, [cum_d[-1]]]))
                max_gap_s = float(gaps_s.max())
                max_gap_d = float(gaps_d.max())
            else:
                max_gap_s = t_max
                max_gap_d = float(cum_d[-1])
            avl_rows.append({
                "run": rname, "sim_s": round(t_max, 2), "path_m": round(float(cum_d[-1]), 2),
                "accepted": len(acc_evals),
                "qres_rej": sum(1 for e in in_evals if e.get("outcome") == "rejected_quality_or_residual"),
                "amb_rej": sum(1 for e in in_evals if e.get("outcome") == "rejected_ambiguous_mode"),
                "acc_per_10m": round(len(acc_evals) / max(1e-6, cum_d[-1] / 10.0), 2),
                "max_outage_s": round(max_gap_s, 2),
                "max_outage_m": round(max_gap_d, 2),
            })

        if not acc_evals:
            continue

        # Signed observation errors & NEES / posterior policy audit
        ex_l, ey_l, eyaw_l, ez_l, m2_l, nees_x, nees_y, nees_yaw = [], [], [], [], [], [], [], []
        em_mean, em_map, em_mode = [], [], []
        c_t = []
        c_d = []
        for e in acc_evals:
            ts_e = float(e.get("exp_rel_sim_ns", 0)) * 1e-9
            gx_e = float(np.interp(ts_e, g_ts, gx))
            gy_e = float(np.interp(ts_e, g_ts, gy))
            gz_e = float(np.interp(ts_e, g_ts, gz))
            gyaw_e = float(wrap_rad(np.interp(ts_e, g_ts, gyaw)))
            d_e = float(np.interp(ts_e, g_ts, cum_d))
            mxyy = e.get("mean_xyy")
            pxyy = e.get("map_xyy")
            modxyy = e.get("mode_xyy")
            cov = e.get("cov")
            if not mxyy or not cov or mxyy[0] is None:
                continue
            dx = float(mxyy[0]) - gx_e
            dy = float(mxyy[1]) - gy_e
            dyaw = float(wrap_rad(float(mxyy[2]) - gyaw_e))
            dz = float(e.get("mean_zoff", 0.0) or 0.0)
            cxx, cyy, cxy, cyaw = float(cov[0]), float(cov[1]), float(cov[2]), float(cov[3])
            S2 = np.array([[cxx, cxy], [cxy, cyy]])
            det = float(np.linalg.det(S2))
            if det > 1e-12:
                m2 = float(np.array([dx, dy]) @ np.linalg.inv(S2) @ np.array([dx, dy]))
            else:
                m2 = float("nan")
            e_m = math.hypot(dx, dy)
            e_mp = math.hypot(float(pxyy[0]) - gx_e, float(pxyy[1]) - gy_e) if pxyy and pxyy[0] is not None else float("nan")
            e_md = math.hypot(float(modxyy[0]) - gx_e, float(modxyy[1]) - gy_e) if modxyy and modxyy[0] is not None else float("nan")
            c_t.append(ts_e); c_d.append(d_e)
            ex_l.append(dx); ey_l.append(dy); eyaw_l.append(dyaw); ez_l.append(dz)
            m2_l.append(m2)
            nees_x.append(dx / math.sqrt(max(cxx, 1e-9)))
            nees_y.append(dy / math.sqrt(max(cyy, 1e-9)))
            nees_yaw.append(dyaw / math.sqrt(max(cyaw, 1e-9)))
            em_mean.append(e_m); em_map.append(e_mp); em_mode.append(e_md)
            canon_events.append({
                "run": rname, "t_rel_s": round(ts_e, 3), "cum_d_m": round(d_e, 2),
                "err_x_m": round(dx, 4), "err_y_m": round(dy, 4), "err_yaw_deg": round(math.degrees(dyaw), 3),
                "mean_zoff_m": round(dz, 4), "err_mean_m": round(e_m, 4),
                "err_map_m": round(e_mp, 4), "err_mode_m": round(e_md, 4),
                "nees_2d": round(m2, 4), "sel_res_m": e.get("sel_res"), "mean_res_m": e.get("mean_res"),
                "lam_maj": e.get("lam_maj"), "aniso": e.get("aniso"),
            })

        ex_a, ey_a, eyaw_a, ez_a = map(np.array, (ex_l, ey_l, eyaw_l, ez_l))
        m2_a = np.array(m2_l)
        r1_x = autocorr(ex_a, 1)
        r1_y = autocorr(ey_a, 1)
        r1_yaw = autocorr(eyaw_a, 1)
        r1_z = autocorr(ez_a, 1)
        r1_nees = autocorr(m2_a[np.isfinite(m2_a)], 1)
        # Effective sample size via AR(1) approximation: N_eff = N * (1 - rho) / (1 + rho)
        rho_eff = max(0.0, min(0.99, np.nanmean([v for v in (r1_x, r1_y) if v is not None]) if (r1_x is not None) else 0.0))
        n_eff = len(ex_a) * (1.0 - rho_eff) / (1.0 + rho_eff)
        dep_rows.append({
            "run": rname, "n_acc": len(ex_a),
            "ac1_err_x": round(r1_x, 4) if r1_x is not None else None,
            "ac1_err_y": round(r1_y, 4) if r1_y is not None else None,
            "ac1_err_yaw": round(r1_yaw, 4) if r1_yaw is not None else None,
            "ac1_zoff": round(r1_z, 4) if r1_z is not None else None,
            "ac5_err_x": round(autocorr(ex_a, 5), 4) if autocorr(ex_a, 5) is not None else None,
            "ac5_err_y": round(autocorr(ey_a, 5), 4) if autocorr(ey_a, 5) is not None else None,
            "ac1_nees_2d": round(r1_nees, 4) if r1_nees is not None else None,
            "n_eff_ar1": round(n_eff, 2),
        })

        # Chi-square 2-DOF thresholds for 50, 68, 90, 95, 99%
        m2_f = m2_a[np.isfinite(m2_a)]
        chi2_2 = {50: 1.3863, 68: 2.2789, 90: 4.6052, 95: 5.9915, 99: 9.2103}
        cov_row = {
            "run": rname, "n_obs": len(m2_f), "n_eff_ar1": round(n_eff, 2),
            "mean_nees_2d": round(float(np.mean(m2_f)), 3) if len(m2_f) else None,
        }
        for pct, thr in chi2_2.items():
            cov_row[f"cov_xy_{pct}pct"] = round(float(np.mean(m2_f <= thr) * 100.0), 2) if len(m2_f) else None
        cov_rows.append(cov_row)

    # Aggregate posterior output policy (mean vs MAP vs mode) over all T22 TRN-enabled accepted events
    e_mean = np.array([e["err_mean_m"] for e in canon_events if e["run"] != "T22_dev_off_E_600s"])
    e_map = np.array([e["err_map_m"] for e in canon_events if e["run"] != "T22_dev_off_E_600s"])
    e_mode = np.array([e["err_mode_m"] for e in canon_events if e["run"] != "T22_dev_off_E_600s"])
    print(f"=== POSTERIOR POLICY (n={len(e_mean)} T22 TRN-on accepted events) ===")
    for lbl, a in [("Weighted Mean", e_mean), ("MAP Particle", e_map), ("Mode Centroid", e_mode)]:
        print(f"  {lbl:14s}: RMSE={np.sqrt(np.mean(a**2)):.4f}  P95={np.percentile(a,95):.4f}  max={a.max():.4f}  >=1.5m={int(np.sum(a>=1.5))}  >=2.0m={int(np.sum(a>=2.0))}")

    def wcsv(name: str, rows: list[dict]):
        if not rows:
            return
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    wcsv("measurement_dependency.csv", dep_rows)
    wcsv("scan_support_overlap.csv", ovl_rows)
    wcsv("covariance_calibration.csv", cov_rows)
    wcsv("heading_alignment_results.csv", hdg_rows)
    wcsv("terrain_availability.csv", avl_rows)
    wcsv("canonical_correction_events.csv", canon_events)
    print(f"Wrote {len(canon_events)} canonical events, {len(dep_rows)} dep rows, {len(cov_rows)} cov rows.")


if __name__ == "__main__":
    main()
