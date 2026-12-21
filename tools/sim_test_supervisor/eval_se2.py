#!/usr/bin/env python3
"""Mathematically correct SE(2) Relative Pose Error (RPE) and canonical event builder.

For every distance-sampled interval (i, j) along ground truth:
    GT_rel  = inverse(GT_i)  * GT_j
    EST_rel = inverse(EST_i) * EST_j
    E_rel   = inverse(GT_rel) * EST_rel
    trans_err = hypot(E_rel.x, E_rel.y)
    rot_err   = |wrap_rad(E_rel.yaw)|

Preserves the legacy displacement-vector difference metric under an explicit legacy name.
Ground truth is strictly offline evaluation only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def wrap_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wrap_rad_vec(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def se2_from_xyy(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], dtype=np.float64)


def se2_inv(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    t = T[:2, 2]
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ t
    return out


def se2_relative(p_i: Tuple[float, float, float], p_j: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Compute inverse(p_i) * p_j in SE(2)."""
    T = se2_inv(se2_from_xyy(*p_i)) @ se2_from_xyy(*p_j)
    return float(T[0, 2]), float(T[1, 2]), math.atan2(float(T[1, 0]), float(T[0, 0]))


def se2_error(gt_i, gt_j, est_i, est_j) -> Tuple[float, float]:
    """Return (trans_err_m, abs_rot_err_rad) for E = inv(inv(GT_i)*GT_j) * (inv(EST_i)*EST_j)."""
    gt_rel = se2_inv(se2_from_xyy(*gt_i)) @ se2_from_xyy(*gt_j)
    est_rel = se2_inv(se2_from_xyy(*est_i)) @ se2_from_xyy(*est_j)
    err = se2_inv(gt_rel) @ est_rel
    trans = math.hypot(float(err[0, 2]), float(err[1, 2]))
    rot = abs(math.atan2(float(err[1, 0]), float(err[0, 0])))
    return trans, rot


def se2_transform_points(
    src_origin: Tuple[float, float, float],
    dst_origin: Tuple[float, float, float],
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform trajectory from src_origin frame to dst_origin frame: dst_origin * inv(src_origin) * p."""
    T = se2_from_xyy(*dst_origin) @ se2_inv(se2_from_xyy(*src_origin))
    pts = np.vstack([x, y, np.ones_like(x)])
    out = T @ pts
    dyaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    return out[0], out[1], wrap_rad_vec(yaw + dyaw)


def se2_rel_traj(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, i0: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express trajectory in its own initial pose frame: inv(p[i0]) * p[k]."""
    return se2_transform_points((float(x[i0]), float(y[i0]), float(yaw[i0])), (0.0, 0.0, 0.0), x, y, yaw)


def compute_distance_sampled_rpe(
    t_s: np.ndarray,
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    gt_yaw: np.ndarray,
    est_x: np.ndarray,
    est_y: np.ndarray,
    est_yaw: np.ndarray,
    step_m: float,
    anchor_step_m: float = 1.0,
    max_step_overshoot_m: float = 2.0,
) -> Dict:
    """Compute distance-sampled SE(2) RPE plus legacy displacement-vector metric.

    Anchors are placed every `anchor_step_m` of cumulative valid GT travel so
    stationary dwell intervals do not overweight the summary statistics.
    """
    valid = (
        np.isfinite(t_s) & np.isfinite(gt_x) & np.isfinite(gt_y) & np.isfinite(gt_yaw)
        & np.isfinite(est_x) & np.isfinite(est_y) & np.isfinite(est_yaw)
    )
    if np.sum(valid) < 2:
        return {"step_m": step_m, "n_intervals": 0, "trans_rmse_m": None, "trans_med_m": None,
                "trans_p95_m": None, "trans_max_m": None, "rot_rmse_deg": None, "rot_med_deg": None,
                "rot_p95_deg": None, "rot_max_deg": None, "mean_interval_m": None,
                "legacy_disp_rmse_m": None}

    t = t_s[valid]
    gx, gy, gyaw = gt_x[valid], gt_y[valid], gt_yaw[valid]
    ex, ey, eyaw = est_x[valid], est_y[valid], est_yaw[valid]

    order = np.argsort(t, kind="mergesort")
    t, gx, gy, gyaw, ex, ey, eyaw = t[order], gx[order], gy[order], gyaw[order], ex[order], ey[order], eyaw[order]

    cum_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])
    if cum_d[-1] < step_m:
        return {"step_m": step_m, "n_intervals": 0, "trans_rmse_m": None, "trans_med_m": None,
                "trans_p95_m": None, "trans_max_m": None, "rot_rmse_deg": None, "rot_med_deg": None,
                "rot_p95_deg": None, "rot_max_deg": None, "mean_interval_m": None,
                "legacy_disp_rmse_m": None}

    # Build evenly spaced anchor indices along cumulative GT distance
    anchors: List[int] = []
    next_anchor_d = 0.0
    for i, d in enumerate(cum_d):
        if d >= next_anchor_d:
            anchors.append(i)
            next_anchor_d = d + anchor_step_m

    t_errs: List[float] = []
    r_errs_deg: List[float] = []
    l_errs: List[float] = []
    int_dists: List[float] = []

    j = 0
    for i in anchors:
        while j < len(cum_d) and cum_d[j] - cum_d[i] < step_m:
            j += 1
        if j >= len(cum_d):
            break
        actual_d = float(cum_d[j] - cum_d[i])
        if actual_d > step_m + max_step_overshoot_m:
            continue
        te, re = se2_error(
            (float(gx[i]), float(gy[i]), float(gyaw[i])),
            (float(gx[j]), float(gy[j]), float(gyaw[j])),
            (float(ex[i]), float(ey[i]), float(eyaw[i])),
            (float(ex[j]), float(ey[j]), float(eyaw[j])),
        )
        t_errs.append(te)
        r_errs_deg.append(math.degrees(re))
        l_errs.append(math.hypot((ex[j] - ex[i]) - (gx[j] - gx[i]), (ey[j] - ey[i]) - (gy[j] - gy[i])))
        int_dists.append(actual_d)

    if not t_errs:
        return {"step_m": step_m, "n_intervals": 0, "trans_rmse_m": None, "trans_med_m": None,
                "trans_p95_m": None, "trans_max_m": None, "rot_rmse_deg": None, "rot_med_deg": None,
                "rot_p95_deg": None, "rot_max_deg": None, "mean_interval_m": None,
                "legacy_disp_rmse_m": None}

    ta = np.array(t_errs, dtype=np.float64)
    ra = np.array(r_errs_deg, dtype=np.float64)
    la = np.array(l_errs, dtype=np.float64)
    da = np.array(int_dists, dtype=np.float64)
    return {
        "step_m": step_m,
        "n_intervals": int(len(ta)),
        "mean_interval_m": round(float(np.mean(da)), 3),
        "trans_rmse_m": round(float(np.sqrt(np.mean(ta ** 2))), 4),
        "trans_med_m": round(float(np.median(ta)), 4),
        "trans_p95_m": round(float(np.percentile(ta, 95)), 4),
        "trans_max_m": round(float(np.max(ta)), 4),
        "rot_rmse_deg": round(float(np.sqrt(np.mean(ra ** 2))), 4),
        "rot_med_deg": round(float(np.median(ra)), 4),
        "rot_p95_deg": round(float(np.percentile(ra, 95)), 4),
        "rot_max_deg": round(float(np.max(ra)), 4),
        "legacy_disp_rmse_m": round(float(np.sqrt(np.mean(la ** 2))), 4),
    }


def _interp_by_distance(
    cum_d: np.ndarray,
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    d_q: float,
    max_segment_m: float = 2.0,
) -> Optional[Tuple[float, float, float, float]]:
    """Interpolate (t, x, y, yaw) at exact cumulative GT distance `d_q`.

    Uses linear interpolation for (t, x, y) and shortest-arc interpolation for yaw.
    Returns None if `d_q` falls outside range or across a segment larger than `max_segment_m`.
    """
    if len(cum_d) == 0 or d_q < 0.0 or d_q > float(cum_d[-1]) + 1e-12:
        return None
    idx = int(np.searchsorted(cum_d, d_q, side="left"))
    if idx == 0:
        return float(t[0]), float(x[0]), float(y[0]), float(yaw[0])
    if idx >= len(cum_d):
        return float(t[-1]), float(x[-1]), float(y[-1]), float(yaw[-1])
    d0, d1 = float(cum_d[idx - 1]), float(cum_d[idx])
    if abs(d1 - d_q) <= 1e-12:
        return float(t[idx]), float(x[idx]), float(y[idx]), float(yaw[idx])
    seg = d1 - d0
    if seg <= 1e-12 or seg > max_segment_m:
        return None
    alpha = (d_q - d0) / seg
    ti = float(t[idx - 1] + alpha * (t[idx] - t[idx - 1]))
    xi = float(x[idx - 1] + alpha * (x[idx] - x[idx - 1]))
    yi = float(y[idx - 1] + alpha * (y[idx] - y[idx - 1]))
    dyaw = wrap_rad(float(yaw[idx] - yaw[idx - 1]))
    yawi = wrap_rad(float(yaw[idx - 1] + alpha * dyaw))
    return ti, xi, yi, yawi


def compute_exact_distance_rpe(
    t_s: np.ndarray,
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    gt_yaw: np.ndarray,
    est_x: np.ndarray,
    est_y: np.ndarray,
    est_yaw: np.ndarray,
    step_m: float,
    anchor_step_m: float = 1.0,
    max_segment_m: float = 2.0,
) -> Dict:
    """Task 22 P5: Exact-distance endpoint-interpolated SE(2) RPE.

    Unlike `compute_distance_sampled_rpe` (which snaps to the first sample exceeding
    `step_m` and is retained for legacy comparison), this linearly interpolates both
    GT and EST endpoints at exact cumulative GT distance `d_i` and `d_i + step_m`
    using shortest-arc yaw interpolation. Rejects gaps exceeding `max_segment_m`.
    """
    empty = {
        "step_m": step_m, "n_intervals": 0, "mean_interval_m": None, "max_interval_err_m": None,
        "trans_rmse_m": None, "trans_med_m": None, "trans_p95_m": None, "trans_max_m": None,
        "rot_rmse_deg": None, "rot_med_deg": None, "rot_p95_deg": None, "rot_max_deg": None,
    }
    valid = (
        np.isfinite(t_s) & np.isfinite(gt_x) & np.isfinite(gt_y) & np.isfinite(gt_yaw)
        & np.isfinite(est_x) & np.isfinite(est_y) & np.isfinite(est_yaw)
    )
    if np.sum(valid) < 2 or step_m <= 0.0 or anchor_step_m <= 0.0:
        return empty
    t = t_s[valid]
    gx, gy, gyaw = gt_x[valid], gt_y[valid], gt_yaw[valid]
    ex, ey, eyaw = est_x[valid], est_y[valid], est_yaw[valid]
    order = np.argsort(t, kind="mergesort")
    t, gx, gy, gyaw, ex, ey, eyaw = t[order], gx[order], gy[order], gyaw[order], ex[order], ey[order], eyaw[order]

    cum_d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gx), np.diff(gy)))])
    total_d = float(cum_d[-1])
    if total_d < step_m:
        return empty

    t_errs: List[float] = []
    r_errs_deg: List[float] = []
    int_dists: List[float] = []
    d_start = 0.0
    while d_start + step_m <= total_d + 1e-9:
        d_end = min(total_d, d_start + step_m)
        if abs((d_end - d_start) - step_m) > 1e-6:
            break
        gi = _interp_by_distance(cum_d, t, gx, gy, gyaw, d_start, max_segment_m=max_segment_m)
        gj = _interp_by_distance(cum_d, t, gx, gy, gyaw, d_end, max_segment_m=max_segment_m)
        if gi is not None and gj is not None:
            # Interpolate EST at the exact timestamps of the interpolated GT endpoints
            ei, ei_err = _interp_se2(t, ex, ey, eyaw, gi[0], max_gap_s=max_segment_m * 5.0)
            ej, ej_err = _interp_se2(t, ex, ey, eyaw, gj[0], max_gap_s=max_segment_m * 5.0)
            if ei is not None and ej is not None and ei_err == 0.0 and ej_err == 0.0:
                te, re = se2_error((gi[1], gi[2], gi[3]), (gj[1], gj[2], gj[3]), ei, ej)
                t_errs.append(te)
                r_errs_deg.append(math.degrees(re))
                int_dists.append(d_end - d_start)
        d_start += anchor_step_m

    if not t_errs:
        return empty
    ta = np.array(t_errs, dtype=np.float64)
    ra = np.array(r_errs_deg, dtype=np.float64)
    da = np.array(int_dists, dtype=np.float64)
    return {
        "step_m": step_m,
        "n_intervals": int(len(ta)),
        "mean_interval_m": round(float(np.mean(da)), 4),
        "max_interval_err_m": round(float(np.max(np.abs(da - step_m))), 6),
        "trans_rmse_m": round(float(np.sqrt(np.mean(ta ** 2))), 4),
        "trans_med_m": round(float(np.median(ta)), 4),
        "trans_p95_m": round(float(np.percentile(ta, 95)), 4),
        "trans_max_m": round(float(np.max(ta)), 4),
        "rot_rmse_deg": round(float(np.sqrt(np.mean(ra ** 2))), 4),
        "rot_med_deg": round(float(np.median(ra)), 4),
        "rot_p95_deg": round(float(np.percentile(ra, 95)), 4),
        "rot_max_deg": round(float(np.max(ra)), 4),
    }


def _interp_se2(t_arr: np.ndarray, x: np.ndarray, y: np.ndarray, yaw: np.ndarray, t_q: float, max_gap_s: float = 1.0):
    """Linearly interpolate (x, y) and shortest-arc yaw at t_q; return (xyy_tuple, assoc_err_s) or (None, None)."""
    if len(t_arr) == 0:
        return None, None
    idx = int(np.searchsorted(t_arr, t_q))
    if idx == 0:
        err = abs(float(t_arr[0] - t_q))
        return ((float(x[0]), float(y[0]), float(yaw[0])), err) if err <= max_gap_s else (None, err)
    if idx >= len(t_arr):
        err = abs(float(t_q - t_arr[-1]))
        return ((float(x[-1]), float(y[-1]), float(yaw[-1])), err) if err <= max_gap_s else (None, err)
    t0, t1 = float(t_arr[idx - 1]), float(t_arr[idx])
    gap = t1 - t0
    if gap <= 0 or gap > max_gap_s * 2.0:
        d0, d1 = abs(t_q - t0), abs(t1 - t_q)
        if min(d0, d1) <= max_gap_s:
            k = idx - 1 if d0 <= d1 else idx
            return (float(x[k]), float(y[k]), float(yaw[k])), min(d0, d1)
        return None, min(d0, d1)
    alpha = (t_q - t0) / gap
    xi = float(x[idx - 1] + alpha * (x[idx] - x[idx - 1]))
    yi = float(y[idx - 1] + alpha * (y[idx] - y[idx - 1]))
    dyaw = wrap_rad(float(yaw[idx] - yaw[idx - 1]))
    yawi = wrap_rad(float(yaw[idx - 1] + alpha * dyaw))
    return (xi, yi, yawi), 0.0  # bracketed exact linear interpolation


def _is_fuser_trn_event(fd: Dict) -> bool:
    """Return True strictly for fuser events produced by a TRN callback (never local KFs)."""
    src = fd.get("src")
    if src is not None:
        return src in ("trn", "trn_gated")
    # Legacy schema fallback (no "src" field): gated TRN rejections have gated=True,
    # and accepted TRN priors have trn_fac=True. Unmarked/local rows are excluded.
    return (fd.get("gated") is True) or (fd.get("trn_fac") is True)


def build_canonical_events(
    run_label: str,
    run_dir: Path,
    *,
    strict_unique_match: bool = True,
) -> List[Dict]:
    """Build single canonical event-level table for all counted/accepted TRN evaluations.

    Association rules (Task 21 P0):
      - Matcher-rejected evaluations (`outcome != 'accepted'`) NEVER join fuser keyframes.
      - Matcher-accepted evaluations join ONLY TRN-origin fuser events (`src in ('trn','trn_gated')`,
        or legacy `gated=True` / `trn_fac=True`), NEVER local-only keyframes (`src == 'local'`).
      - When `corr_pub_ns` is present (Task 21+), matching uses the exact unique publication
        timestamp (`eval.corr_pub_ns == corr.src_ns == fdiag.src_ns`).
      - Duplicate matching keys are flagged `ambiguous_duplicate_stamp` instead of silently
        overwriting earlier entries.
    """
    summary_p = run_dir / "run_summary.json"
    evals_p = run_dir / "trn_eval_diags.jsonl"
    fdiags_p = run_dir / "fuser_correction_diags.jsonl"
    corrs_p = run_dir / "trn_corrections.jsonl"
    samples_p = run_dir / "samples.jsonl"
    if not evals_p.exists() or not summary_p.exists():
        return []

    summary = json.loads(summary_p.read_text())
    t0_ns = summary.get("sim_t0_ns")
    evals = [json.loads(l) for l in evals_p.read_text().splitlines() if l.strip()]
    fdiags = [json.loads(l) for l in fdiags_p.read_text().splitlines() if l.strip()] if fdiags_p.exists() else []
    corrs = [json.loads(l) for l in corrs_p.read_text().splitlines() if l.strip()] if corrs_p.exists() else []
    samples = [json.loads(l) for l in samples_p.read_text().splitlines() if l.strip()] if samples_p.exists() else []

    # Sample-based GT array for exact interpolation audit
    gt_rows = [r for r in samples if r.get("gt_x") is not None and r.get("gt_y") is not None and r.get("gt_yaw_deg") is not None]
    gt_t = np.array([r["sim_rel_s"] for r in gt_rows], dtype=np.float64)
    gt_x = np.array([r["gt_x"] for r in gt_rows], dtype=np.float64)
    gt_y = np.array([r["gt_y"] for r in gt_rows], dtype=np.float64)
    gt_yaw = np.radians([r["gt_yaw_deg"] for r in gt_rows])

    # Index corrections and TRN-origin fuser events as LISTS to detect duplicates explicitly
    corrs_by_pub: Dict[int, List[Dict]] = {}
    for c in corrs:
        k = c.get("src_ns")
        if k is not None:
            corrs_by_pub.setdefault(int(k), []).append(c)

    fdiags_trn_by_src: Dict[int, List[Dict]] = {}
    for f in fdiags:
        if not _is_fuser_trn_event(f):
            continue
        k = f.get("src_ns")
        if k is not None:
            fdiags_trn_by_src.setdefault(int(k), []).append(f)

    out: List[Dict] = []
    matched_fdiag_keys = set()
    for e in evals:
        outcome = e.get("outcome", "")
        if outcome in ("rejected_no_data", "rejected_motion_gate"):
            continue
        eval_src_ns = e.get("eval_ns") if e.get("eval_ns") is not None else e.get("src_ns")
        pub_key_ns = e.get("corr_pub_ns") if e.get("corr_pub_ns") is not None else eval_src_ns
        has_explicit_pub_key = e.get("corr_pub_ns") is not None
        grid_ns = e.get("grid_ns")
        grid_id = e.get("grid_id")
        corr_id = e.get("corr_id")
        recv_ns = e.get("recv_sim_ns")
        t_eval_s = ((recv_ns - t0_ns) * 1e-9) if (recv_ns is not None and t0_ns is not None) else e.get("exp_rel_sim_ns", 0) * 1e-9

        corr = None
        fd = None
        assoc_status = "rejected_no_fuser_event"
        if outcome == "accepted":
            c_list = corrs_by_pub.get(int(pub_key_ns), []) if pub_key_ns is not None else []
            f_list = fdiags_trn_by_src.get(int(pub_key_ns), []) if pub_key_ns is not None else []
            if len(c_list) > 1 or len(f_list) > 1:
                assoc_status = "ambiguous_duplicate_stamp"
            else:
                corr = c_list[0] if c_list else None
                fd = f_list[0] if f_list else None
                if fd is not None:
                    matched_fdiag_keys.add(int(pub_key_ns))
                    if fd.get("trn_fac") is False and not fd.get("gated"):
                        assoc_status = "trn_factor_disabled"
                    else:
                        assoc_status = "exact_pub_stamp" if has_explicit_pub_key else "legacy_eval_stamp"
                else:
                    assoc_status = "accepted_no_fdiag"
        elif not strict_unique_match:
            assoc_status = "rejected_no_fuser_event"

        # Prefer exact callback-time gt_at_recv as canonical GT; also record interpolated sample GT & discrepancy
        gt_recv = e.get("gt_at_recv")
        gt_interp, interp_err_s = _interp_se2(gt_t, gt_x, gt_y, gt_yaw, t_eval_s, max_gap_s=1.0)
        if gt_recv and gt_recv[0] is not None:
            canon_gt = (float(gt_recv[0]), float(gt_recv[1]), float(gt_recv[5]))
            gt_source = "gt_at_recv"
            assoc_err_s = 0.0
        elif gt_interp is not None:
            canon_gt = gt_interp
            gt_source = "samples_interp"
            assoc_err_s = interp_err_s
        else:
            canon_gt = None
            gt_source = "missing"
            assoc_err_s = None

        mxy = e.get("mean_xyy") or [None, None, None]
        pxy = e.get("map_xyy") or [None, None, None]
        modxy = e.get("mode_xyy") or [None, None, None]
        pos_err = math.hypot(mxy[0] - canon_gt[0], mxy[1] - canon_gt[1]) if (canon_gt and mxy[0] is not None) else None
        yaw_err_deg = math.degrees(wrap_rad(mxy[2] - canon_gt[2])) if (canon_gt and mxy[2] is not None) else None
        pos_err_interp = math.hypot(mxy[0] - gt_interp[0], mxy[1] - gt_interp[1]) if (gt_interp and mxy[0] is not None) else None
        if len(gt_t) and mxy[0] is not None:
            ni = int(np.argmin(np.abs(gt_t - t_eval_s)))
            nearest_dt_s = float(abs(gt_t[ni] - t_eval_s))
            pos_err_nearest = math.hypot(mxy[0] - gt_x[ni], mxy[1] - gt_y[ni]) if nearest_dt_s <= 1.0 else None
        else:
            nearest_dt_s = None
            pos_err_nearest = None

        if outcome != "accepted":
            fuser_outcome = "not_published"
        elif assoc_status == "ambiguous_duplicate_stamp":
            fuser_outcome = "ambiguous_duplicate_stamp"
        elif fd is not None:
            if fd.get("gated"):
                fuser_outcome = "mahal_gated"
            elif fd.get("trn_fac") is False:
                fuser_outcome = "trn_factor_disabled"
            else:
                fuser_outcome = "optimized"
        else:
            fuser_outcome = "accepted_no_fdiag"

        out.append({
            "run": run_label,
            "eval_id": e.get("eval_id"),
            "grid_id": grid_id,
            "grid_src_ns": grid_ns,
            "eval_src_ns": eval_src_ns,
            "corr_id": corr_id,
            "corr_pub_ns": corr.get("src_ns") if corr else (e.get("corr_pub_ns") if has_explicit_pub_key else None),
            "fuser_event_id": fd.get("seq") if fd else None,
            "fuser_recv_ns": fd.get("recv_sim_ns") if fd else None,
            "fuser_src": fd.get("src") if fd else None,
            "assoc_status": assoc_status,
            "sim_rel_s": round(t_eval_s, 3),
            "gt_source": gt_source,
            "gt_assoc_err_s": round(assoc_err_s, 4) if assoc_err_s is not None else None,
            "nearest_dt_s": round(nearest_dt_s, 4) if nearest_dt_s is not None else None,
            "pub_x": mxy[0], "pub_y": mxy[1], "pub_yaw_rad": mxy[2],
            "map_x": pxy[0], "map_y": pxy[1], "map_yaw_rad": pxy[2],
            "mode_x": modxy[0], "mode_y": modxy[1],
            "gt_x": round(canon_gt[0], 5) if canon_gt else None,
            "gt_y": round(canon_gt[1], 5) if canon_gt else None,
            "gt_yaw_rad": round(canon_gt[2], 5) if canon_gt else None,
            "trn_outcome": outcome,
            "fuser_outcome": fuser_outcome,
            "fuser_kf": fd.get("kf") if fd else None,
            "trn_fac_enabled": fd.get("trn_fac") if fd else None,
            "fuser_gate_reason": fd.get("gate_reason") if fd else None,
            "imu_gap": fd.get("imu_gap") if fd else None,
            "gap_wvel": fd.get("gap_wvel") if fd else None,
            "n_cells": e.get("n_cells"),
            "elev_std": e.get("elev_std"),
            "entropy": e.get("entropy"),
            "n_valid": e.get("n_valid"),
            "max_ncc": e.get("max_ncc"),
            "min_res": e.get("min_res"),
            "ess": e.get("ess"),
            "mode_mass": e.get("mode_mass"),
            "recovery": e.get("recovery"),
            "sel_res": e.get("sel_res"),
            "mean_res": e.get("mean_res"),
            "sel_ncc": e.get("sel_ncc"),
            "mean_ncc": e.get("mean_ncc"),
            "dom_m_ex": e.get("dom_m_ex"),
            "sec_m_ex": e.get("sec_m_ex"),
            "un_m_ex": e.get("un_m_ex"),
            "lam_maj": e.get("lam_maj"),
            "lam_min": e.get("lam_min"),
            "aniso": e.get("aniso"),
            "pos_err_m": round(pos_err, 4) if pos_err is not None else None,
            "yaw_err_deg": round(yaw_err_deg, 3) if yaw_err_deg is not None else None,
            "pos_err_interp_m": round(pos_err_interp, 4) if pos_err_interp is not None else None,
            "pos_err_nearest_m": round(pos_err_nearest, 4) if pos_err_nearest is not None else None,
        })

    # Explicitly preserve any TRN-origin fuser events that had no matching eval_diag
    for src_ns, f_list in sorted(fdiags_trn_by_src.items()):
        if src_ns in matched_fdiag_keys:
            continue
        for fd in f_list:
            recv_ns = fd.get("recv_sim_ns") or fd.get("recv_ns")
            t_f_s = ((recv_ns - t0_ns) * 1e-9) if (recv_ns is not None and t0_ns is not None) else None
            out.append({
                "run": run_label,
                "eval_id": None,
                "grid_id": None,
                "grid_src_ns": None,
                "eval_src_ns": None,
                "corr_id": None,
                "corr_pub_ns": src_ns,
                "fuser_event_id": fd.get("seq"),
                "fuser_recv_ns": recv_ns,
                "fuser_src": fd.get("src"),
                "assoc_status": "unmatched_fuser_trn",
                "sim_rel_s": round(t_f_s, 3) if t_f_s is not None else None,
                "gt_source": "missing",
                "gt_assoc_err_s": None,
                "nearest_dt_s": None,
                "pub_x": None, "pub_y": None, "pub_yaw_rad": None,
                "map_x": None, "map_y": None, "map_yaw_rad": None,
                "mode_x": None, "mode_y": None,
                "gt_x": None, "gt_y": None, "gt_yaw_rad": None,
                "trn_outcome": "unmatched_fuser_trn",
                "fuser_outcome": "mahal_gated" if fd.get("gated") else ("trn_factor_disabled" if fd.get("trn_fac") is False else "optimized"),
                "fuser_kf": fd.get("kf"),
                "trn_fac_enabled": fd.get("trn_fac"),
                "fuser_gate_reason": fd.get("gate_reason"),
                "imu_gap": fd.get("imu_gap"),
                "gap_wvel": fd.get("gap_wvel"),
                "n_cells": None, "elev_std": None, "entropy": None, "n_valid": None,
                "max_ncc": None, "min_res": None, "ess": None, "mode_mass": None, "recovery": None,
                "sel_res": None, "mean_res": None, "sel_ncc": None, "mean_ncc": None,
                "dom_m_ex": None, "sec_m_ex": None, "un_m_ex": None,
                "lam_maj": None, "lam_min": None, "aniso": None,
                "pos_err_m": None, "yaw_err_deg": None, "pos_err_interp_m": None, "pos_err_nearest_m": None,
            })

    return out


def audit_event_associations(events: List[Dict]) -> Dict:
    """Summarize canonical event association integrity across a list of canonical rows."""
    acc = [r for r in events if r.get("trn_outcome") == "accepted"]
    rej = [r for r in events if r.get("trn_outcome") not in ("accepted", "unmatched_fuser_trn")]
    unm_f = [r for r in events if r.get("trn_outcome") == "unmatched_fuser_trn"]
    return {
        "total_rows": len(events),
        "matcher_accepted": len(acc),
        "exact_pub_stamp": sum(1 for r in acc if r.get("assoc_status") == "exact_pub_stamp"),
        "legacy_eval_stamp": sum(1 for r in acc if r.get("assoc_status") == "legacy_eval_stamp"),
        "accepted_no_fdiag": sum(1 for r in acc if r.get("fuser_outcome") == "accepted_no_fdiag"),
        "accepted_optimized": sum(1 for r in acc if r.get("fuser_outcome") == "optimized"),
        "accepted_mahal_gated": sum(1 for r in acc if r.get("fuser_outcome") == "mahal_gated"),
        "accepted_trn_fac_disabled": sum(1 for r in acc if r.get("fuser_outcome") == "trn_factor_disabled"),
        "ambiguous_duplicate_stamp": sum(1 for r in acc if r.get("assoc_status") == "ambiguous_duplicate_stamp"),
        "rejected_total": len(rej),
        "rejected_incorrectly_joined_optimized": sum(1 for r in rej if r.get("fuser_outcome") == "optimized"),
        "unmatched_fuser_trn": len(unm_f),
    }


def summarize_streaks(events: List[Dict], thresh_m: float = 1.5, err_key: str = "pos_err_m") -> Dict:
    """Compute inaccurate count, max consecutive streak, and max continuous streak duration."""
    acc = [e for e in events if e.get("trn_outcome") == "accepted" and e.get(err_key) is not None]
    n_bad = 0
    max_consec = 0
    max_dur = 0.0
    cur_consec = 0
    cur_t0 = 0.0
    for e in acc:
        t = float(e["sim_rel_s"])
        if float(e[err_key]) >= thresh_m:
            n_bad += 1
            if cur_consec == 0:
                cur_t0 = t
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
            max_dur = max(max_dur, t - cur_t0)
        else:
            cur_consec = 0
    return {
        "n_accepted": len(acc),
        "n_bad": n_bad,
        "max_consec": max_consec,
        "max_dur_s": round(max_dur, 2),
    }
