#!/usr/bin/env python3
"""Task 31 P1/P3/P4/P5/P8 reusable measurement & lifecycle accounting library.

Pure Python (ROS-free, deterministic, unit-testable). Ground truth inputs are
strictly evaluation-only and never fed into navigation, localization, or SBLP.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "2_ugv_fleet_brain" / "sblp_planner"))

from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FOOTPRINT_BOUNDS,
    footprint_in_polygon,
    footprint_signed_distance,
    point_in_polygon,
    polygon_signed_area,
    segment_in_polygon,
    signed_distance_to_polygon,
)

TERMINAL_EVENTS = frozenset({"SUCCEEDED", "ABORTED", "CANCELED", "REJECTED", "TIMEOUT_CANCELED"})


def _wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def interpolate_pose(
    samples: list[dict[str, Any]],
    t_query: float,
    t_key: str = "sim_rel_s",
    x_key: str = "gt_x",
    y_key: str = "gt_y",
    yaw_key: str = "gt_yaw",
    max_gap_s: float = 0.6,
) -> tuple[tuple[float, float, float] | None, float | None]:
    """Bounded linear/yaw-wrapped interpolation. Returns ((x, y, yaw), max_gap_s) or (None, gap)."""
    pts = [
        (float(s[t_key]), float(s[x_key]), float(s[y_key]), float(s[yaw_key]))
        for s in samples
        if s.get(t_key) is not None and s.get(x_key) is not None and s.get(y_key) is not None
        and math.isfinite(float(s[t_key])) and math.isfinite(float(s[x_key])) and math.isfinite(float(s[y_key]))
    ]
    if not pts:
        return None, None
    pts.sort(key=lambda r: r[0])
    # Exact match
    for t, x, y, yaw in pts:
        if abs(t - t_query) <= 1e-6:
            return (x, y, yaw), 0.0
    # Nearest neighbor outside bounds (only if within max_gap_s/2)
    if t_query < pts[0][0]:
        gap = pts[0][0] - t_query
        return ((pts[0][1], pts[0][2], pts[0][3]), round(gap, 4)) if gap <= max_gap_s else (None, round(gap, 4))
    if t_query > pts[-1][0]:
        gap = t_query - pts[-1][0]
        return ((pts[-1][1], pts[-1][2], pts[-1][3]), round(gap, 4)) if gap <= max_gap_s else (None, round(gap, 4))
    for i in range(len(pts) - 1):
        t0, x0, y0, yw0 = pts[i]
        t1, x1, y1, yw1 = pts[i + 1]
        if t0 <= t_query <= t1:
            gap = t1 - t0
            if gap > max_gap_s:
                return None, round(gap, 4)
            alpha = (t_query - t0) / gap if gap > 1e-9 else 0.0
            dy = _wrap_rad(yw1 - yw0)
            return (x0 + alpha * (x1 - x0), y0 + alpha * (y1 - y0), _wrap_rad(yw0 + alpha * dy)), round(gap, 4)
    return None, None


def decompose_goal_error(
    wp_xy: tuple[float, float],
    est_xy: tuple[float, float],
    gt_xy: tuple[float, float],
    start_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Exact vector identity: physical_goal_vec = estimated_goal_vec - loc_error_vec."""
    wx, wy = wp_xy
    mx, my = est_xy
    gx, gy = gt_xy
    est_vec = (mx - wx, my - wy)
    phys_vec = (gx - wx, gy - wy)
    loc_vec = (mx - gx, my - gy)
    identity_res = math.hypot(
        phys_vec[0] - (est_vec[0] - loc_vec[0]),
        phys_vec[1] - (est_vec[1] - loc_vec[1]),
    )
    est_d = math.hypot(*est_vec)
    phys_d = math.hypot(*phys_vec)
    loc_d = math.hypot(*loc_vec)

    if start_xy is not None:
        rx, ry = wx - start_xy[0], wy - start_xy[1]
    else:
        rx, ry = wx, wy
    r_len = math.hypot(rx, ry)
    if r_len > 1e-6:
        ux, uy = rx / r_len, ry / r_len
        along = phys_vec[0] * ux + phys_vec[1] * uy
        cross = -phys_vec[0] * uy + phys_vec[1] * ux
    else:
        along = cross = None

    if est_d > 1e-6 and loc_d > 1e-6:
        cos_a = max(-1.0, min(1.0, (est_vec[0] * loc_vec[0] + est_vec[1] * loc_vec[1]) / (est_d * loc_d)))
        angle_deg = math.degrees(math.acos(cos_a))
        partially_cancelled = (phys_d < est_d) and (cos_a > 0.0)
    else:
        angle_deg = None
        partially_cancelled = False

    return {
        "estimated_goal_dist_m": round(est_d, 4),
        "physical_goal_dist_m": round(phys_d, 4),
        "localization_error_m": round(loc_d, 4),
        "vector_identity_residual_m": round(identity_res, 9),
        "along_track_phys_err_m": round(along, 4) if along is not None else None,
        "cross_track_phys_err_m": round(cross, 4) if cross is not None else None,
        "loc_vs_est_angle_deg": round(angle_deg, 2) if angle_deg is not None else None,
        "partially_cancelled": bool(partially_cancelled),
    }


def reconstruct_waypoint_lifecycles(
    session_id: str,
    seed: int,
    sblp_events: list[dict[str, Any]],
    traj: list[dict[str, Any]],
    t0_abs_sim_s: float = 0.0,
    max_interp_gap_s: float = 0.6,
    goal_tol_m: float = 2.0,
    normal_stop: dict[str, Any] | None = None,
    fallback_stop: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Order-independent, duplicate-safe per-waypoint lifecycle reconstruction.

    Handles duplicate events, out-of-order timestamps, late acceptance, late
    cancellation, duplicate terminal results, pending-goal termination, and
    overlapping waypoint intervals. Intermediate waypoints NEVER receive a
    fabricated settled pose unless genuine settlement was verified.
    """
    # Group events by wp_id (skipping malformed records)
    by_wp: dict[str, list[dict[str, Any]]] = {}
    for ev in sblp_events:
        wp_id = ev.get("wp_id")
        if not wp_id:
            continue
        by_wp.setdefault(str(wp_id), []).append(ev)

    # Sort each waypoint's events chronologically by source sim_t_s (fallback recv_sim_rel_s)
    def _ev_t(ev: dict[str, Any]) -> float:
        if ev.get("sim_t_s") is not None:
            return float(ev["sim_t_s"]) - t0_abs_sim_s
        return float(ev.get("recv_sim_rel_s", 0.0))

    records: list[dict[str, Any]] = []
    wp_items = []
    for wp_id, evs in by_wp.items():
        evs_sorted = sorted(evs, key=_ev_t)
        seq = next((int(e["seq"]) for e in evs_sorted if e.get("seq") is not None), 0)
        disp_t = next((_ev_t(e) for e in evs_sorted if e.get("event") == "DISPATCHED"), _ev_t(evs_sorted[0]))
        wp_items.append((seq, disp_t, wp_id, evs_sorted))
    wp_items.sort(key=lambda r: (r[0], r[1]))

    for idx, (seq, disp_t, wp_id, evs_sorted) in enumerate(wp_items):
        # Deduplicate exact (event, rounded_t) tuples; keep first terminal event only (flag dupes!)
        seen_ev: set[tuple[str, float]] = set()
        dedup = []
        dup_event_count = 0
        dup_result_count = 0
        first_term = None
        for e in evs_sorted:
            en = str(e.get("event", "UNKNOWN"))
            et = round(_ev_t(e), 4)
            key = (en, et)
            if key in seen_ev:
                dup_event_count += 1
                continue
            seen_ev.add(key)
            if en in TERMINAL_EVENTS:
                if first_term is not None:
                    dup_result_count += 1
                    continue
                first_term = e
            dedup.append(e)

        t_gen = _ev_t(dedup[0])
        t_disp = next((_ev_t(e) for e in dedup if e.get("event") == "DISPATCHED"), None)
        t_acc = next((_ev_t(e) for e in dedup if e.get("event") == "ACCEPTED"), None)
        t_creq = next((_ev_t(e) for e in dedup if e.get("event") == "CANCEL_REQUESTED"), None)
        t_cack = next((_ev_t(e) for e in dedup if e.get("event") == "CANCELED" and e.get("cancel_reason")), None)
        t_res = _ev_t(first_term) if first_term is not None else None
        status = str(first_term.get("event")) if first_term is not None else "PENDING_OR_UNOBSERVED"
        uuid_hex = next((e.get("action_uuid") for e in dedup if e.get("action_uuid")), None)
        wx = next((float(e["x"]) for e in dedup if e.get("x") is not None), None)
        wy = next((float(e["y"]) for e in dedup if e.get("y") is not None), None)
        recoveries = max((int(e.get("recoveries", 0) or 0) for e in dedup), default=0)
        cancel_reason = next((e.get("cancel_reason") for e in dedup if e.get("cancel_reason")), None)
        late_accept = (t_acc is not None and t_creq is not None and t_acc > t_creq)
        next_disp = wp_items[idx + 1][1] if (idx + 1) < len(wp_items) else None

        # Active interval strictly bounded to [t_start, t_end] (never bleed into next waypoint!)
        t_start = t_disp if t_disp is not None else t_gen
        t_end = t_res if t_res is not None else (next_disp if next_disp is not None else (traj[-1]["sim_rel_s"] if traj else t_start))
        if next_disp is not None:
            t_end = min(t_end, next_disp)
        overlap_flag = (next_disp is not None and t_res is not None and t_res > next_disp + 1e-3)

        active = [
            s for s in traj
            if t_start - 1e-6 <= float(s["sim_rel_s"]) <= t_end + 1e-6
            and (s.get("wp_id") in (None, wp_id) or s.get("phase") == "nav")
        ]

        start_gt = (active[0]["gt_x"], active[0]["gt_y"]) if active else None
        path_m = sum(
            math.hypot(active[i]["gt_x"] - active[i - 1]["gt_x"], active[i]["gt_y"] - active[i - 1]["gt_y"])
            for i in range(1, len(active))
        )
        t_first_move = None
        if start_gt is not None:
            for s in active:
                if math.hypot(s["gt_x"] - start_gt[0], s["gt_y"] - start_gt[1]) > 0.05:
                    t_first_move = round(float(s["sim_rel_s"]), 4)
                    break

        closest_m = None
        closest_t = None
        first_entry_2m_t = None
        dist_after_closest = None
        if wx is not None and wy is not None and active:
            dists = [(float(s["sim_rel_s"]), math.hypot(s["gt_x"] - wx, s["gt_y"] - wy)) for s in active]
            min_i = min(range(len(dists)), key=lambda i: dists[i][1])
            closest_t = round(dists[min_i][0], 4)
            closest_m = round(dists[min_i][1], 4)
            first_entry_2m_t = next((round(t, 4) for t, d in dists if d <= goal_tol_m), None)
            dist_after_closest = round(sum(
                math.hypot(active[i]["gt_x"] - active[i - 1]["gt_x"], active[i]["gt_y"] - active[i - 1]["gt_y"])
                for i in range(min_i + 1, len(active))
            ), 4)

        gt_res_pose, gt_gap = interpolate_pose(traj, t_res, max_gap_s=max_interp_gap_s) if t_res is not None else (None, None)
        est_res_pose, est_gap = interpolate_pose(
            traj, t_res, x_key="map_x", y_key="map_y", yaw_key="map_yaw", max_gap_s=max_interp_gap_s
        ) if t_res is not None else (None, None)

        decomp = None
        if wx is not None and wy is not None and gt_res_pose is not None and est_res_pose is not None:
            decomp = decompose_goal_error(
                (wx, wy), (est_res_pose[0], est_res_pose[1]), (gt_res_pose[0], gt_res_pose[1]), start_xy=start_gt
            )

        # Genuine settlement ONLY for the final waypoint when stop verification succeeded!
        is_final = (idx == len(wp_items) - 1)
        settled_gt = settled_est = settled_phys_err = None
        settlement_status = "intermediate_no_settlement" if not is_final else "settlement_unobserved"
        normal_stop_pose = fallback_stop_pose = None
        if is_final:
            if normal_stop and normal_stop.get("verified_stop_t_s") is not None:
                ns_pose, _ = interpolate_pose(traj, float(normal_stop["verified_stop_t_s"]), max_gap_s=1.0)
                if ns_pose is not None:
                    normal_stop_pose = [round(ns_pose[0], 4), round(ns_pose[1], 4)]
                    settled_gt = normal_stop_pose
                    est_ns, _ = interpolate_pose(traj, float(normal_stop["verified_stop_t_s"]), x_key="map_x", y_key="map_y", yaw_key="map_yaw", max_gap_s=1.0)
                    settled_est = [round(est_ns[0], 4), round(est_ns[1], 4)] if est_ns else None
                    settlement_status = "settled_normal_stop"
            elif fallback_stop and fallback_stop.get("verified_stop_t_s") is not None:
                fs_pose, _ = interpolate_pose(traj, float(fallback_stop["verified_stop_t_s"]), max_gap_s=1.0)
                if fs_pose is not None:
                    fallback_stop_pose = [round(fs_pose[0], 4), round(fs_pose[1], 4)]
                    settled_gt = fallback_stop_pose
                    est_fs, _ = interpolate_pose(traj, float(fallback_stop["verified_stop_t_s"]), x_key="map_x", y_key="map_y", yaw_key="map_yaw", max_gap_s=1.0)
                    settled_est = [round(est_fs[0], 4), round(est_fs[1], 4)] if est_fs else None
                    settlement_status = "settled_fallback_stop"
            if settled_gt is not None and wx is not None and wy is not None:
                settled_phys_err = round(math.hypot(settled_gt[0] - wx, settled_gt[1] - wy), 4)

        records.append({
            "session_id": session_id,
            "seed": seed,
            "wp_id": wp_id,
            "seq": seq,
            "action_uuid": uuid_hex,
            "wp_x": round(wx, 4) if wx is not None else None,
            "wp_y": round(wy, 4) if wy is not None else None,
            "gen_t_s": round(t_gen, 4),
            "dispatch_t_s": round(t_disp, 4) if t_disp is not None else None,
            "accept_t_s": round(t_acc, 4) if t_acc is not None else None,
            "first_move_t_s": t_first_move,
            "cancel_req_t_s": round(t_creq, 4) if t_creq is not None else None,
            "cancel_ack_t_s": round(t_cack, 4) if t_cack is not None else None,
            "result_t_s": round(t_res, 4) if t_res is not None else None,
            "next_dispatch_t_s": round(next_disp, 4) if next_disp is not None else None,
            "status": status,
            "cancel_reason": cancel_reason,
            "recoveries": recoveries,
            "late_accept": late_accept,
            "overlap_flag": overlap_flag,
            "dup_event_count": dup_event_count,
            "dup_result_count": dup_result_count,
            "gt_res_x": round(gt_res_pose[0], 4) if gt_res_pose else None,
            "gt_res_y": round(gt_res_pose[1], 4) if gt_res_pose else None,
            "est_res_x": round(est_res_pose[0], 4) if est_res_pose else None,
            "est_res_y": round(est_res_pose[1], 4) if est_res_pose else None,
            "gt_interp_gap_s": gt_gap,
            "est_interp_gap_s": est_gap,
            "closest_phys_m": closest_m,
            "closest_t_s": closest_t,
            "first_entry_2m_t_s": first_entry_2m_t,
            "dist_after_closest_m": dist_after_closest,
            "phys_err_result_m": decomp["physical_goal_dist_m"] if decomp else None,
            "est_err_result_m": decomp["estimated_goal_dist_m"] if decomp else None,
            "loc_disc_result_m": decomp["localization_error_m"] if decomp else None,
            "along_track_err_m": decomp["along_track_phys_err_m"] if decomp else None,
            "cross_track_err_m": decomp["cross_track_phys_err_m"] if decomp else None,
            "loc_vs_est_angle_deg": decomp["loc_vs_est_angle_deg"] if decomp else None,
            "partially_cancelled": decomp["partially_cancelled"] if decomp else None,
            "path_dist_m": round(path_m, 4),
            "normal_stop_gt": normal_stop_pose,
            "fallback_stop_gt": fallback_stop_pose,
            "settled_gt": settled_gt,
            "settled_est": settled_est,
            "settled_phys_err_m": settled_phys_err,
            "settlement_status": settlement_status,
        })
    return records


def associate_trn_fuser(
    trn_eval_events: list[dict[str, Any]],
    fuser_diag_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Order-independent, one-to-one TRN->Fuser association on canonical integer ns."""
    trn_pub: dict[int, dict[str, Any]] = {}
    trn_dup_keys: list[int] = []
    outcomes: dict[str, int] = {}
    for ev in trn_eval_events:
        oc = str(ev.get("outcome", "UNKNOWN"))
        outcomes[oc] = outcomes.get(oc, 0) + 1
        if ev.get("published") and ev.get("corr_pub_ns") is not None:
            k = int(ev["corr_pub_ns"])
            if k in trn_pub:
                trn_dup_keys.append(k)
            else:
                trn_pub[k] = ev

    fus_trn: dict[int, dict[str, Any]] = {}
    fus_dup_keys: list[int] = []
    gated_keys: set[int] = set()
    local_kfs = 0
    for ev in fuser_diag_events:
        src = str(ev.get("src", "UNKNOWN"))
        if src == "local":
            local_kfs += 1
            continue
        if src in ("trn", "trn_gated") or ev.get("gated"):
            if ev.get("src_ns") is None:
                continue
            k = int(ev["src_ns"])
            if k in fus_trn:
                fus_dup_keys.append(k)
            else:
                fus_trn[k] = ev
            if src == "trn_gated" or ev.get("gated"):
                gated_keys.add(k)

    matched_keys = sorted(set(trn_pub.keys()) & set(fus_trn.keys()))
    unmatched_trn = sorted(set(trn_pub.keys()) - set(fus_trn.keys()))
    unmatched_fus = sorted(set(fus_trn.keys()) - set(trn_pub.keys()))
    delays_ms = []
    for k in matched_keys:
        rns = fus_trn[k].get("recv_ns")
        if rns is not None:
            delays_ms.append((int(rns) - k) * 1e-6)

    pub_ts = sorted(trn_pub.keys())
    max_gap_s = max(((pub_ts[i] - pub_ts[i - 1]) * 1e-9 for i in range(1, len(pub_ts))), default=0.0)
    return {
        "outcomes": outcomes,
        "trn_published_unique": len(trn_pub),
        "trn_dup_keys": len(trn_dup_keys),
        "fuser_trn_unique": len(fus_trn),
        "fuser_dup_keys": len(fus_dup_keys),
        "fuser_gated": len(gated_keys),
        "fuser_applied": len(fus_trn) - len(gated_keys),
        "fuser_local_kfs": local_kfs,
        "matched_one_to_one": len(matched_keys),
        "unmatched_trn_only": len(unmatched_trn),
        "unmatched_fuser_only": len(unmatched_fus),
        "mean_receipt_delay_ms": round(sum(delays_ms) / len(delays_ms), 3) if delays_ms else None,
        "max_receipt_delay_ms": round(max(delays_ms), 3) if delays_ms else None,
        "max_corr_gap_s": round(max_gap_s, 3),
    }


def evaluate_geofence_compliance(
    traj: list[dict[str, Any]],
    polygon: list[tuple[float, float]],
    waypoints: list[tuple[float, float]] | None = None,
    bounds: tuple[float, float, float, float] = ALPHA_FOOTPRINT_BOUNDS,
    max_tf_age_s: float = 0.5,
) -> dict[str, Any]:
    """Separate candidate, direct-segment, estimated center/footprint, and GT footprint checks."""
    cand_viol = seg_viol = est_c_viol = est_fp_viol = gt_fp_viol = stale_tf = 0
    min_est_fp_d = float("inf")
    min_gt_fp_d = float("inf")

    if waypoints:
        for i, (wx, wy) in enumerate(waypoints):
            if not point_in_polygon(wx, wy, polygon, include_boundary=True):
                cand_viol += 1
            if i > 0:
                px, py = waypoints[i - 1]
                if not segment_in_polygon(px, py, wx, wy, polygon, include_boundary=True):
                    seg_viol += 1

    for s in traj:
        age = s.get("tf_age_s")
        if age is not None and float(age) > max_tf_age_s:
            stale_tf += 1
        mx, my, myaw = float(s["map_x"]), float(s["map_y"]), float(s.get("map_yaw", 0.0))
        gx, gy, gyaw = float(s["gt_x"]), float(s["gt_y"]), float(s.get("gt_yaw", 0.0))
        if not point_in_polygon(mx, my, polygon, include_boundary=True):
            est_c_viol += 1
        if not footprint_in_polygon(mx, my, myaw, polygon, bounds=bounds):
            est_fp_viol += 1
        if not footprint_in_polygon(gx, gy, gyaw, polygon, bounds=bounds):
            gt_fp_viol += 1
        min_est_fp_d = min(min_est_fp_d, footprint_signed_distance(mx, my, myaw, polygon, bounds=bounds))
        min_gt_fp_d = min(min_gt_fp_d, footprint_signed_distance(gx, gy, gyaw, polygon, bounds=bounds))

    return {
        "samples": len(traj),
        "stale_tf_samples": stale_tf,
        "candidate_wp_violations": cand_viol,
        "direct_segment_violations": seg_viol,
        "est_center_violations": est_c_viol,
        "est_footprint_violations": est_fp_viol,
        "gt_footprint_violations": gt_fp_viol,
        "min_est_signed_fp_dist_m": round(min_est_fp_d, 4) if math.isfinite(min_est_fp_d) else None,
        "min_gt_signed_fp_dist_m": round(min_gt_fp_d, 4) if math.isfinite(min_gt_fp_d) else None,
    }


def compute_patrol_coverage(
    gt_xy: list[tuple[float, float]],
    polygon: list[tuple[float, float]],
    cell_size_m: float = 2.0,
) -> dict[str, Any]:
    """Descriptive fixed-grid spatial coverage & revisit metrics."""
    area_m2 = abs(polygon_signed_area(polygon))
    total_cells = max(1, int(round(area_m2 / (cell_size_m * cell_size_m))))
    visits: dict[tuple[int, int], int] = {}
    prev_cell = None
    for x, y in gt_xy:
        c = (math.floor(x / cell_size_m), math.floor(y / cell_size_m))
        if c != prev_cell:
            visits[c] = visits.get(c, 0) + 1
            prev_cell = c
    unique_cells = len(visits)
    revisited = sum(1 for v in visits.values() if v >= 2)
    total_entries = sum(visits.values())
    return {
        "cell_size_m": cell_size_m,
        "permitted_area_m2": round(area_m2, 2),
        "approx_permitted_cells": total_cells,
        "unique_cells_visited": unique_cells,
        "unique_area_m2": round(unique_cells * cell_size_m * cell_size_m, 2),
        "pct_permitted_area_visited": round(100.0 * unique_cells / total_cells, 4),
        "revisited_cells": revisited,
        "revisited_cell_fraction": round(revisited / unique_cells, 4) if unique_cells else 0.0,
        "path_overlap_ratio": round(1.0 - unique_cells / total_entries, 4) if total_entries else 0.0,
    }


def compute_stall_confusion(
    samples: list[tuple[float, bool, float, float]],
    gt_immob_speed_thresh: float = 0.05,
    wheel_moving_thresh: float = 0.1,
) -> dict[str, Any]:
    """Synchronized stall confusion matrix: (t_s, stall_flag, gt_speed_mps, wheel_speed_rad_s).

    Reports BOTH message-count AND elapsed-time-weighted TP/FP/FN/TN.
    """
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    dt_w = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
    for i, (t, flag, gt_v, w_v) in enumerate(samples):
        actual_stall = (gt_v < gt_immob_speed_thresh) and (w_v > wheel_moving_thresh)
        key = ("tp" if actual_stall else "fp") if flag else ("fn" if actual_stall else "tn")
        counts[key] += 1
        if i > 0:
            dt = max(0.0, min(1.0, t - samples[i - 1][0]))
            dt_w[key] += dt
    prec = counts["tp"] / (counts["tp"] + counts["fp"]) if (counts["tp"] + counts["fp"]) else None
    rec = counts["tp"] / (counts["tp"] + counts["fn"]) if (counts["tp"] + counts["fn"]) else None
    prec_t = dt_w["tp"] / (dt_w["tp"] + dt_w["fp"]) if (dt_w["tp"] + dt_w["fp"]) else None
    rec_t = dt_w["tp"] / (dt_w["tp"] + dt_w["fn"]) if (dt_w["tp"] + dt_w["fn"]) else None
    return {
        "n_samples": len(samples),
        "count_tp": counts["tp"], "count_fp": counts["fp"], "count_fn": counts["fn"], "count_tn": counts["tn"],
        "precision_count": round(prec, 4) if prec is not None else None,
        "recall_count": round(rec, 4) if rec is not None else None,
        "time_tp_s": round(dt_w["tp"], 3), "time_fp_s": round(dt_w["fp"], 3),
        "time_fn_s": round(dt_w["fn"], 3), "time_tn_s": round(dt_w["tn"], 3),
        "precision_time": round(prec_t, 4) if prec_t is not None else None,
        "recall_time": round(rec_t, 4) if rec_t is not None else None,
    }


def compute_exact_se2_rpe(
    traj: list[dict[str, Any]],
    delta_s: float = 5.0,
    max_interp_gap_s: float = 1.0,
) -> dict[str, Any]:
    """Exact-time SE(2) relative pose error over sim-time lag delta_s.

    Task 32 P6 fix: linearly interpolates BOTH gt and map poses (with wrapped
    yaw interpolation) to the exact query timestamp t_i + delta_s instead of
    picking the first sample >= t_i + delta_s.
    """
    trans_errs = []
    rot_errs_deg = []
    if len(traj) < 2:
        return {"delta_s": delta_s, "pairs": 0, "trans_rmse_m": None, "rot_rmse_deg": None, "interpolated": True}
    t_end = float(traj[-1]["sim_rel_s"])

    def _rel(xa, ya, tya, xb, yb, tyb):
        dx, dy = xb - xa, yb - ya
        c, s = math.cos(-tya), math.sin(-tya)
        return dx * c - dy * s, dx * s + dy * c, _wrap_rad(tyb - tya)

    for s_i in traj:
        ti = float(s_i["sim_rel_s"])
        tq = ti + delta_s
        if tq > t_end + 1e-9:
            break
        gt_q, _ = interpolate_pose(traj, tq, t_key="sim_rel_s", x_key="gt_x", y_key="gt_y", yaw_key="gt_yaw", max_gap_s=max_interp_gap_s)
        mp_q, _ = interpolate_pose(traj, tq, t_key="sim_rel_s", x_key="map_x", y_key="map_y", yaw_key="map_yaw", max_gap_s=max_interp_gap_s)
        if gt_q is None or mp_q is None:
            continue
        gr = _rel(float(s_i["gt_x"]), float(s_i["gt_y"]), float(s_i["gt_yaw"]), gt_q[0], gt_q[1], gt_q[2])
        mr = _rel(float(s_i["map_x"]), float(s_i["map_y"]), float(s_i["map_yaw"]), mp_q[0], mp_q[1], mp_q[2])
        trans_errs.append(math.hypot(mr[0] - gr[0], mr[1] - gr[1]))
        rot_errs_deg.append(abs(math.degrees(_wrap_rad(mr[2] - gr[2]))))
    if not trans_errs:
        return {"delta_s": delta_s, "pairs": 0, "trans_rmse_m": None, "rot_rmse_deg": None, "interpolated": True}
    return {
        "delta_s": delta_s,
        "pairs": len(trans_errs),
        "trans_rmse_m": round(math.sqrt(sum(v * v for v in trans_errs) / len(trans_errs)), 4),
        "rot_rmse_deg": round(math.sqrt(sum(v * v for v in rot_errs_deg) / len(rot_errs_deg)), 4),
        "interpolated": True,
    }
