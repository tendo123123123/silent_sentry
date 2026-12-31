#!/usr/bin/env python3
"""Offline Task 18 diagnostic analysis on Task 17 saved recordings.

Computes (strictly offline; GT is evaluation-only):
  - Posterior covariance eigen-decomposition & directional error projections
  - Local terrain gradient structure tensor & alignment vs posterior major axis
  - 2D / directional covariance containment & NIS calibration
  - Startup yaw initialization end-to-end trace
  - Yaw vs translation coupling across [-6, +6] deg on real LocalDEM snapshots
  - Correction-spacing policy comparison & iSAM2 memory-vs-keyframe linear fit
  - Runtime-observable confidence model precision/recall

Writes compact CSV/JSON summaries to docs/validation/task18_wide_area_trn/.
"""

from __future__ import annotations

import csv
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEM_PATH = REPO / "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin"
T17_RUNS = REPO / "docs/validation/task17_trn_performance/runs"
OUT_DIR = REPO / "docs/validation/task18_wide_area_trn"


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_dem(path: Path = DEM_PATH, flip_y: bool = True) -> np.ndarray:
    raw = path.read_bytes()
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


def eig2(cxx: float, cyy: float, cxy: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
    C = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(C)
    # eigh returns ascending order: index 1 is major, 0 is minor
    l_min = float(max(vals[0], 0.0))
    l_maj = float(max(vals[1], 0.0))
    v_min = vecs[:, 0]
    v_maj = vecs[:, 1]
    return l_maj, l_min, v_maj, v_min


def structure_tensor_stats(dem: np.ndarray, cx: float, cy: float, half_m: int = 10, ox: float = -450.0, oy: float = -150.0) -> Optional[Dict]:
    c0 = int(round(cx - ox))
    r0 = int(round(cy - oy))
    if r0 - half_m - 1 < 0 or c0 - half_m - 1 < 0 or r0 + half_m + 1 >= dem.shape[0] or c0 + half_m + 1 >= dem.shape[1]:
        return None
    patch = dem[r0 - half_m:r0 + half_m, c0 - half_m:c0 + half_m]
    gx = 0.5 * (dem[r0 - half_m:r0 + half_m, c0 - half_m + 1:c0 + half_m + 1] - dem[r0 - half_m:r0 + half_m, c0 - half_m - 1:c0 + half_m - 1])
    gy = 0.5 * (dem[r0 - half_m + 1:r0 + half_m + 1, c0 - half_m:c0 + half_m] - dem[r0 - half_m - 1:r0 + half_m - 1, c0 - half_m:c0 + half_m])
    # Second derivatives for mean curvature proxy (Laplacian variance)
    lap = (
        dem[r0 - half_m + 1:r0 + half_m + 1, c0 - half_m:c0 + half_m]
        + dem[r0 - half_m - 1:r0 + half_m - 1, c0 - half_m:c0 + half_m]
        + dem[r0 - half_m:r0 + half_m, c0 - half_m + 1:c0 + half_m + 1]
        + dem[r0 - half_m:r0 + half_m, c0 - half_m - 1:c0 + half_m - 1]
        - 4.0 * patch
    )
    Jxx = float(np.mean(gx * gx))
    Jyy = float(np.mean(gy * gy))
    Jxy = float(np.mean(gx * gy))
    lam_strong, lam_weak, v_strong, v_weak = eig2(Jxx, Jyy, Jxy)
    return {
        "grad_lam_strong": lam_strong,
        "grad_lam_weak": lam_weak,
        "grad_aniso": lam_strong / max(lam_weak, 1e-8),
        "weak_axis_deg": math.degrees(math.atan2(v_weak[1], v_weak[0])),
        "strong_axis_deg": math.degrees(math.atan2(v_strong[1], v_strong[0])),
        "v_weak": v_weak,
        "elev_var": float(np.var(patch)),
        "laplacian_rms": float(np.sqrt(np.mean(lap * lap))),
        "overlap_frac": float(np.isfinite(patch).mean()),
    }


def axis_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """Undirected angle difference in [0, 90] deg between two principal axes."""
    d = abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)
    return float(d)


def trim_rms(l: np.ndarray, g: np.ndarray, frac: float = 0.80) -> Tuple[float, float]:
    raw = g - l
    med = float(np.median(raw))
    ar = np.abs(raw - med)
    k = max(10, int(frac * len(ar)))
    return float(math.sqrt(np.mean(np.partition(ar, k)[:k] ** 2))), med


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dem = load_dem()

    runs = [
        "fixed_E_mixed_600s",
        "fixed_F_mixed_repeat_600s",
        "fixed_B_start_stop_rev_300s",
        "holdout_E_mixed_600s",
        "holdout_F_wide_360s",
    ]

    aniso_rows: List[Dict] = []
    terrain_rows: List[Dict] = []
    calib_by_run: List[Dict] = []
    yaw_rows: List[Dict] = []
    conf_rows: List[Dict] = []
    spacing_rows: List[Dict] = []
    mem_points: List[Tuple[str, int, float, float]] = []

    for rname in runs:
        rd = T17_RUNS / rname
        if not rd.exists():
            continue
        evals = [e for e in load_jsonl(rd / "trn_eval_diags.jsonl") if e.get("outcome") not in ("rejected_no_data", "rejected_motion_gate")]
        fdiags = load_jsonl(rd / "fuser_correction_diags.jsonl")
        samples = load_jsonl(rd / "samples.jsonl")
        res_csv = rd / "resource_timeline.csv"

        nis_list, d_maj_z, d_min_z = [], [], []
        c1, c2, c3 = 0, 0, 0
        c1_maj, c1_min = 0, 0
        align_angles = []

        for e in evals:
            gt = e.get("gt_at_recv")
            mx = e.get("mean_xyy")
            mo = e.get("map_odom_at_recv")
            fo = e.get("filt_at_recv")
            cov = e.get("cov")
            if not gt or not mx or mx[0] is None or not cov:
                continue
            cxx, cyy, cxy, cyaw = float(cov[0]), float(cov[1]), float(cov[2]), float(cov[3])
            l_maj, l_min, v_maj, v_min = eig2(cxx, cyy, cxy)
            aniso = l_maj / max(l_min, 1e-6)
            maj_deg = math.degrees(math.atan2(v_maj[1], v_maj[0]))

            err_vec = np.array([mx[0] - gt[0], mx[1] - gt[1]], dtype=np.float64)
            err_mag = float(np.linalg.norm(err_vec))
            err_maj = float(abs(np.dot(err_vec, v_maj)))
            err_min = float(abs(np.dot(err_vec, v_min)))

            # Innovation against current map->odom * filt_odom prior
            innov_maj, innov_min = None, None
            if mo and fo:
                cm, sm = math.cos(mo[2]), math.sin(mo[2])
                px = mo[0] + cm * fo[0] - sm * fo[1]
                py = mo[1] + sm * fo[0] + cm * fo[1]
                ivec = np.array([mx[0] - px, mx[1] - py], dtype=np.float64)
                innov_maj = float(abs(np.dot(ivec, v_maj)))
                innov_min = float(abs(np.dot(ivec, v_min)))

            # Mahalanobis / NIS consistency
            C = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
            nis = float(err_vec.dot(np.linalg.solve(C + np.eye(2) * 1e-9, err_vec)))
            nis_list.append(nis)
            zmaj = err_maj / math.sqrt(max(l_maj, 1e-6))
            zmin = err_min / math.sqrt(max(l_min, 1e-6))
            d_maj_z.append(zmaj)
            d_min_z.append(zmin)
            # 2D chi-square thresholds: 1-sigma (39.3% -> 1.0^2? Use standard 2D Rayleigh: 1s=2.296? Report exact 2D 39/86/99% = 1, 4, 9!)
            if nis <= 1.0: c1 += 1
            if nis <= 4.0: c2 += 1
            if nis <= 9.0: c3 += 1
            if zmaj <= 1.0: c1_maj += 1
            if zmin <= 1.0: c1_min += 1

            st = structure_tensor_stats(dem, gt[0], gt[1], half_m=10)
            align = axis_angle_diff_deg(maj_deg, st["weak_axis_deg"]) if st else None
            if align is not None:
                align_angles.append(align)

            t_rel = e["exp_rel_sim_ns"] * 1e-9 if e.get("exp_rel_sim_ns") is not None else None
            aniso_rows.append({
                "run": rname,
                "sim_rel_s": round(t_rel, 3) if t_rel is not None else None,
                "gt_x": round(gt[0], 4), "gt_y": round(gt[1], 4),
                "err_m": round(err_mag, 4),
                "lam_major": round(l_maj, 4), "lam_minor": round(l_min, 4),
                "anisotropy": round(aniso, 3),
                "major_axis_deg": round(maj_deg, 2),
                "cov_yaw": round(cyaw, 5),
                "err_major_m": round(err_maj, 4), "err_minor_m": round(err_min, 4),
                "innov_major_m": round(innov_maj, 4) if innov_maj is not None else None,
                "innov_minor_m": round(innov_min, 4) if innov_min is not None else None,
                "nis_2d": round(nis, 4),
                "mode_mass": e.get("mode_mass"),
                "mode2_mass": e.get("mode2_mass"),
                "mode_sep_m": e.get("mode_sep_m"),
                "ess": e.get("ess"),
                "sel_res": e.get("sel_res"),
                "sel_ncc": e.get("sel_ncc"),
            })
            if st:
                terrain_rows.append({
                    "run": rname,
                    "sim_rel_s": round(t_rel, 3) if t_rel is not None else None,
                    "gt_x": round(gt[0], 4), "gt_y": round(gt[1], 4),
                    "grad_lam_strong": round(st["grad_lam_strong"], 6),
                    "grad_lam_weak": round(st["grad_lam_weak"], 6),
                    "grad_aniso": round(st["grad_aniso"], 3),
                    "weak_axis_deg": round(st["weak_axis_deg"], 2),
                    "post_major_deg": round(maj_deg, 2),
                    "axis_align_deg": round(align, 2),
                    "elev_var": round(st["elev_var"], 4),
                    "laplacian_rms": round(st["laplacian_rms"], 4),
                    "overlap_frac": round(st["overlap_frac"], 3),
                    "post_lam_major": round(l_maj, 4),
                    "post_aniso": round(aniso, 3),
                    "err_m": round(err_mag, 4),
                })
            conf_rows.append({
                "run": rname,
                "split": "holdout" if rname.startswith("holdout") else "cal",
                "sim_rel_s": round(t_rel, 3) if t_rel is not None else None,
                "err_m": round(err_mag, 4),
                "good_lt_1m": int(err_mag < 1.0),
                "good_lt_1p5m": int(err_mag < 1.5),
                "sel_res": e.get("sel_res"),
                "sel_ncc": e.get("sel_ncc"),
                "ess": e.get("ess"),
                "mode_mass": e.get("mode_mass"),
                "mode2_mass": e.get("mode2_mass"),
                "mode_sep_m": e.get("mode_sep_m"),
                "lam_major": round(l_maj, 4),
                "lam_minor": round(l_min, 4),
                "anisotropy": round(aniso, 3),
                "cov_det": round(l_maj * l_min, 5),
                "grad_aniso": round(st["grad_aniso"], 3) if st else None,
                "elev_var": round(st["elev_var"], 4) if st else None,
            })

        n = len(nis_list)
        if n > 0:
            nis_arr = np.array(nis_list)
            calib_by_run.append({
                "run": rname,
                "n": n,
                "chi2_le_1_frac": round(c1 / n, 3),   # ideal 0.393
                "chi2_le_4_frac": round(c2 / n, 3),   # ideal 0.865
                "chi2_le_9_frac": round(c3 / n, 3),   # ideal 0.989
                "mean_nis": round(float(nis_arr.mean()), 3),  # ideal 2.0
                "median_nis": round(float(np.median(nis_arr)), 3),
                "maj_1sig_frac": round(c1_maj / n, 3),  # ideal 0.683
                "min_1sig_frac": round(c1_min / n, 3),  # ideal 0.683
                "mean_z_maj": round(float(np.mean(d_maj_z)), 3),
                "mean_z_min": round(float(np.mean(d_min_z)), 3),
                "med_axis_align_deg": round(float(np.median(align_angles)), 2) if align_angles else None,
            })

        # Yaw initialization summary from first/mid/last samples
        if samples:
            r0, rm, rl = samples[0], samples[len(samples) // 2], samples[-1]
            for tag, rr in [("start", r0), ("mid", rm), ("end", rl)]:
                yaw_rows.append({
                    "run": rname,
                    "sample": tag,
                    "sim_rel_s": rr.get("sim_rel_s"),
                    "gt_yaw_deg": rr.get("gt_yaw_deg"),
                    "filt_yaw_deg": rr.get("filt_yaw_deg"),
                    "tf_mo_yaw_deg": rr.get("tf_mo_yaw_deg"),
                    "map_yaw_deg": rr.get("map_yaw_deg"),
                    "world_yaw_err_deg": round(math.degrees(wrap_rad(math.radians((rr.get("map_yaw_deg") or 0) - (rr.get("gt_yaw_deg") or 0)))), 3)
                    if rr.get("map_yaw_deg") is not None and rr.get("gt_yaw_deg") is not None else None,
                })

        # Offline correction-spacing study (simple replay of fuser_correction_diags errors!)
        for policy, pred in [
            ("all", lambda e, i: True),
            ("every_2nd", lambda e, i: i % 2 == 0),
            ("every_4th", lambda e, i: i % 4 == 0),
            ("lam_maj_le_2.0", lambda e, i: e["lam_major"] <= 2.0),
            ("lam_maj_le_1.2", lambda e, i: e["lam_major"] <= 1.2),
            ("aniso_le_3.0", lambda e, i: e["anisotropy"] <= 3.0),
            ("lam_maj_le_2.0_and_aniso_le_4", lambda e, i: e["lam_major"] <= 2.0 and e["anisotropy"] <= 4.0),
            ("res_le_0.10_and_lam_maj_le_2", lambda e, i: (e["sel_res"] or 9) <= 0.10 and e["lam_major"] <= 2.0),
        ]:
            sub_e = [row for row in aniso_rows if row["run"] == rname]
            kept = [row["err_m"] for i, row in enumerate(sub_e) if pred(row, i)]
            if sub_e:
                arr = np.array(kept) if kept else np.array([float("nan")])
                spacing_rows.append({
                    "run": rname,
                    "policy": policy,
                    "total_evals": len(sub_e),
                    "kept": len(kept),
                    "avail_pct": round(100.0 * len(kept) / len(sub_e), 1),
                    "rmse_m": round(float(np.sqrt(np.mean(arr ** 2))), 4) if kept else None,
                    "p95_m": round(float(np.percentile(arr, 95)), 4) if kept else None,
                    "max_m": round(float(np.max(arr)), 4) if kept else None,
                    "bad_gt_2m": int(sum(1 for v in kept if v > 2.0)),
                })

        # Memory vs keyframes
        if res_csv.exists():
            with open(res_csv) as f:
                for row in csv.DictReader(f):
                    if row["proc"] == "fuser_node":
                        kf = int(row.get("trn_corr_count", 0))
                        rss = int(row["rss_kib"]) / 1024.0
                        mem_points.append((rname, kf, rss, float(row["sim_rel_s"])))

    # Yaw vs translation coupling on real fixed_E_mixed_600s LocalDEM snapshots (8 evenly spaced)
    ldem_path = T17_RUNS / "fixed_E_mixed_600s/local_dem_snapshots.jsonl"
    coupling_rows = []
    if ldem_path.exists():
        snaps = load_jsonl(ldem_path)
        for idx in np.linspace(0, len(snaps) - 1, 6, dtype=int):
            sn = snaps[idx]
            gt, fo = sn.get("gt_at_recv"), sn.get("filt_at_recv")
            if not gt or not fo:
                continue
            grid = np.array([np.nan if v is None else v for v in sn["data"]], dtype=np.float32).reshape((sn["height"], sn["width"]))
            rr, cc = np.nonzero(np.isfinite(grid))
            if len(rr) < 50:
                continue
            u = sn["origin_x"] + (cc + 0.5) * sn["resolution"]
            v = sn["origin_y"] + (rr + 0.5) * sn["resolution"]
            l = grid[rr, cc].astype(np.float64)
            tyaw = wrap_rad(gt[5] - fo[2])
            for dy_deg in (-6, -4, -2, 0, 2, 4, 6):
                yy = tyaw + math.radians(dy_deg)
                c2, s2 = math.cos(yy), math.sin(yy)
                rx = (u - fo[0]) * c2 - (v - fo[1]) * s2
                ry = (u - fo[0]) * s2 + (v - fo[1]) * c2
                best = (1e9, 0.0, 0.0)
                for dy in np.linspace(-4.0, 4.0, 17):
                    for dx in np.linspace(-4.0, 4.0, 17):
                        g = bilinear_sample(dem, gt[0] + dx + rx, gt[1] + dy + ry)
                        ok = np.isfinite(g)
                        if ok.sum() < 50:
                            continue
                        r, _ = trim_rms(l[ok], g[ok], 0.80)
                        if r < best[0]:
                            best = (r, float(dx), float(dy))
                coupling_rows.append({
                    "sim_rel_s": round(sn["exp_rel_sim_ns"] * 1e-9, 1),
                    "dyaw_deg": dy_deg,
                    "best_dx_m": best[1],
                    "best_dy_m": best[2],
                    "best_err_m": round(math.hypot(best[1], best[2]), 3),
                    "best_trim80_res_m": round(best[0], 4),
                })

    # Write CSVs
    def write_csv(fname: str, rows: List[Dict]):
        if not rows:
            return
        with open(OUT_DIR / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    write_csv("posterior_anisotropy.csv", aniso_rows)
    write_csv("terrain_information.csv", terrain_rows)
    write_csv("covariance_calibration.csv", calib_by_run)
    write_csv("yaw_initialization_results.csv", yaw_rows)
    write_csv("correction_spacing_results.csv", spacing_rows)
    write_csv("confidence_results.csv", conf_rows)
    write_csv("yaw_translation_coupling.csv", coupling_rows)

    # Fit linear memory growth RSS_MiB = a + b * keyframes
    if mem_points:
        kfs = np.array([p[1] for p in mem_points], dtype=np.float64)
        rss = np.array([p[2] for p in mem_points], dtype=np.float64)
        slope, intercept = np.polyfit(kfs, rss, 1)
        r2 = 1.0 - float(np.sum((rss - (slope * kfs + intercept)) ** 2) / np.sum((rss - rss.mean()) ** 2))
        mem_fit = {
            "n_samples": len(mem_points),
            "intercept_mib": round(float(intercept), 3),
            "slope_mib_per_kf": round(float(slope), 4),
            "r2": round(r2, 4),
            "est_1hr_mib_at_0p3hz": round(float(intercept + slope * 1080.0), 1),
            "est_1hr_mib_at_0p1hz": round(float(intercept + slope * 360.0), 1),
            "note": "Extrapolation assuming linear keyframe growth without fixed-lag smoothing.",
        }
    else:
        mem_fit = {}

    summary = {
        "covariance_calibration": calib_by_run,
        "memory_fit": mem_fit,
        "n_anisotropy_rows": len(aniso_rows),
        "n_terrain_rows": len(terrain_rows),
        "n_coupling_rows": len(coupling_rows),
    }
    (OUT_DIR / "offline_analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
