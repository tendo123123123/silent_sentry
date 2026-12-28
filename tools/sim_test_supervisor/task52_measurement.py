#!/usr/bin/env python3
"""Task 52 P1 + P7: Timestamp-Correct Measurement, Activity Accounting,
Fleet Availability, Watchdog Chronology, Dual-Projection LiDAR & True Revisit Metrics.

Strictly offline / read-only evaluation infrastructure. Never touches production control.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sblp_planner.sblp_core import point_in_polygon


# ──────────────────────────────────────────────────────────────────────
# P1.1 — Integer-nanosecond bracketed interpolation (ZERO extrapolation!)
# ──────────────────────────────────────────────────────────────────────
def bracketed_pose_at_ns(
    poses: list[dict[str, Any]],
    req_ns: int,
    *,
    max_gap_ns: int = 250_000_000,
) -> dict[str, Any]:
    """Return linearly interpolated (x, y, yaw) at `req_ns` strictly between bracketing samples.

    Rejects extrapolation and gaps wider than `max_gap_ns`. Never silently substitutes
    nearest sample. Expects `poses` sorted ascending by integer `stamp_ns`.
    """
    if not poses:
        return {"valid": False, "reason": "no_reference_poses", "req_ns": int(req_ns),
                "prev_ns": None, "next_ns": None, "interval_s": None, "offset_s": None,
                "x": None, "y": None, "yaw": None}
    stamps = [int(p["stamp_ns"]) for p in poses]
    if req_ns < stamps[0]:
        return {"valid": False, "reason": "before_reference_start_extrapolation", "req_ns": int(req_ns),
                "prev_ns": None, "next_ns": stamps[0], "interval_s": None,
                "offset_s": round((req_ns - stamps[0]) * 1e-9, 6), "x": None, "y": None, "yaw": None}
    if req_ns > stamps[-1]:
        return {"valid": False, "reason": "after_reference_end_extrapolation", "req_ns": int(req_ns),
                "prev_ns": stamps[-1], "next_ns": None, "interval_s": None,
                "offset_s": round((req_ns - stamps[-1]) * 1e-9, 6), "x": None, "y": None, "yaw": None}

    idx = int(np.searchsorted(stamps, req_ns, side="left"))
    if stamps[idx] == req_ns:
        p = poses[idx]
        return {"valid": True, "reason": "exact", "req_ns": int(req_ns),
                "prev_ns": stamps[idx], "next_ns": stamps[idx], "interval_s": 0.0, "offset_s": 0.0,
                "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))}

    p0, p1 = poses[idx - 1], poses[idx]
    t0, t1 = int(p0["stamp_ns"]), int(p1["stamp_ns"])
    gap = t1 - t0
    if gap <= 0:
        return {"valid": False, "reason": "non_monotonic_reference_stamps", "req_ns": int(req_ns),
                "prev_ns": t0, "next_ns": t1, "interval_s": round(gap * 1e-9, 6), "offset_s": None,
                "x": None, "y": None, "yaw": None}
    if gap > max_gap_ns:
        return {"valid": False, "reason": f"gap_exceeds_max_{gap * 1e-9:.4f}s", "req_ns": int(req_ns),
                "prev_ns": t0, "next_ns": t1, "interval_s": round(gap * 1e-9, 6),
                "offset_s": round(min(req_ns - t0, t1 - req_ns) * 1e-9, 6),
                "x": None, "y": None, "yaw": None}

    alpha = (req_ns - t0) / gap
    x = float(p0["x"]) + alpha * (float(p1["x"]) - float(p0["x"]))
    y = float(p0["y"]) + alpha * (float(p1["y"]) - float(p0["y"]))
    y0, y1 = float(p0.get("yaw", 0.0)), float(p1.get("yaw", 0.0))
    dyaw = math.atan2(math.sin(y1 - y0), math.cos(y1 - y0))
    yaw = math.atan2(math.sin(y0 + alpha * dyaw), math.cos(y0 + alpha * dyaw))
    return {"valid": True, "reason": "interpolated", "req_ns": int(req_ns),
            "prev_ns": t0, "next_ns": t1, "interval_s": round(gap * 1e-9, 6),
            "offset_s": round(min(req_ns - t0, t1 - req_ns) * 1e-9, 6),
            "x": x, "y": y, "yaw": yaw}


def physical_error_at_ns(
    poses: list[dict[str, Any]],
    req_ns: int | None,
    goal_xy: tuple[float, float],
    *,
    max_gap_ns: int = 250_000_000,
) -> dict[str, Any]:
    if req_ns is None:
        return {"valid": False, "reason": "missing_event_timestamp", "err_m": None,
                "req_ns": None, "prev_ns": None, "next_ns": None, "interval_s": None, "offset_s": None}
    bp = bracketed_pose_at_ns(poses, int(req_ns), max_gap_ns=max_gap_ns)
    if not bp["valid"]:
        return {**bp, "err_m": None}
    return {**bp, "err_m": round(math.hypot(bp["x"] - float(goal_xy[0]), bp["y"] - float(goal_xy[1])), 4)}


# ──────────────────────────────────────────────────────────────────────
# P1.3 & P1.4 — Mutually exclusive operational state & activity accounting
# ──────────────────────────────────────────────────────────────────────
_STATE_MAP = {
    "STARTUP": "STARTUP",
    "READY": "READY",
    "ACTIVE": "PATROL_NAVIGATING",
    "PATROL_NAVIGATING": "PATROL_NAVIGATING",
    "PATROL_WAITING": "PATROL_WAITING",
    "FAILURE_DETECTED": "RECOVERY",
    "RECOVERY_PENDING": "RECOVERY",
    "RECOVERING": "RECOVERY",
    "RECOVERY_VERIFICATION": "RECOVERY",
    "RECOVERY": "RECOVERY",
    "SAFE_HOLD": "SAFE_HOLD",
    "WATCHDOG_STOP": "WATCHDOG_STOP",
    "TERMINATING": "TERMINATING",
    "TERMINATED": "TERMINATED",
}


def compute_operational_durations(
    state_timeline: list[tuple[float, str]],
    window_start_s: float,
    window_end_s: float,
    *,
    watchdog_stop_s: float | None = None,
) -> dict[str, Any]:
    """Partition `[window_start_s, window_end_s]` into mutually exclusive states.

    Fixes Task 51 P0.2: TERMINATED, TERMINATING, SAFE_HOLD, RECOVERY, WATCHDOG_STOP,
    and UNKNOWN are NEVER counted as ordinary patrol activity!
    """
    total = max(0.0, float(window_end_s) - float(window_start_s))
    buckets = {
        "STARTUP": 0.0, "READY": 0.0, "PATROL_NAVIGATING": 0.0, "PATROL_WAITING": 0.0,
        "RECOVERY": 0.0, "SAFE_HOLD": 0.0, "WATCHDOG_STOP": 0.0,
        "TERMINATING": 0.0, "TERMINATED": 0.0, "UNKNOWN": 0.0,
    }
    if total <= 0.0:
        return {"window_duration_s": 0.0, "patrol_duration_s": 0.0, "inactive_duration_s": 0.0,
                "durations_s": buckets, "balance_err_s": 0.0}

    evs = [(float(t), _STATE_MAP.get(str(s), "UNKNOWN")) for t, s in state_timeline]
    if watchdog_stop_s is not None:
        evs.append((float(watchdog_stop_s), "WATCHDOG_STOP"))
    evs.sort(key=lambda x: x[0])

    cur_t = float(window_start_s)
    cur_s = "UNKNOWN"
    for t, st in evs:
        if t <= window_start_s:
            cur_s = st
            continue
        if t >= window_end_s:
            break
        buckets[cur_s] += max(0.0, t - cur_t)
        cur_t = t
        cur_s = st
    buckets[cur_s] += max(0.0, float(window_end_s) - cur_t)

    # Round consistently while preserving exact sum check
    rounded = {k: round(v, 4) for k, v in buckets.items()}
    sum_d = sum(rounded.values())
    patrol_d = rounded["PATROL_NAVIGATING"]
    inactive_d = round(total - patrol_d, 4)
    return {
        "window_duration_s": round(total, 4),
        "patrol_duration_s": round(patrol_d, 4),
        "inactive_duration_s": inactive_d,
        "durations_s": rounded,
        "balance_err_s": round(abs(sum_d - total), 4),
    }


def compute_fleet_patrol_availability(
    timelines_by_bot: dict[str, list[tuple[float, str]]],
    window_start_s: float,
    window_end_s: float,
    *,
    dt_s: float = 0.5,
) -> dict[str, Any]:
    """Synchronized durations with N robots simultaneously performing ordinary patrol."""
    bots = sorted(timelines_by_bot.keys())
    n_bots = len(bots)
    if window_end_s <= window_start_s or n_bots == 0:
        return {"window_duration_s": 0.0, "durations_s": {k: 0.0 for k in range(n_bots + 1)},
                "fractions": {k: 0.0 for k in range(n_bots + 1)}}
    norm = {b: sorted((float(t), _STATE_MAP.get(str(s), "UNKNOWN")) for t, s in timelines_by_bot[b]) for b in bots}
    dur = {k: 0.0 for k in range(n_bots + 1)}
    t = float(window_start_s)
    while t < window_end_s:
        step = min(dt_s, float(window_end_s) - t)
        active = 0
        for b in bots:
            cur = "UNKNOWN"
            for st_t, st in norm[b]:
                if st_t <= t:
                    cur = st
                else:
                    break
            if cur == "PATROL_NAVIGATING":
                active += 1
        dur[active] += step
        t += step
    tot = float(window_end_s) - float(window_start_s)
    return {
        "window_duration_s": round(tot, 4),
        "durations_s": {k: round(v, 3) for k, v in dur.items()},
        "fractions": {k: round(v / tot, 4) for k, v in dur.items()},
    }


# ──────────────────────────────────────────────────────────────────────
# P7 — Honest projected LiDAR coverage, dual projection & TRUE revisit intervals
# ──────────────────────────────────────────────────────────────────────
def _bresenham(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    cells: list[tuple[int, int]] = []
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    err = dc - dr
    r, c = r0, c0
    while (r, c) != (r1, c1):
        cells.append((r, c))
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


def _project_scans_to_grid(
    scans: list[dict[str, Any]],
    ox: float, oy: float, h: int, w: int, res: float,
    max_range_m: float,
    *,
    absence_interval_s: float = 10.0,
) -> dict[str, Any]:
    surf = np.zeros((h, w), dtype=bool)
    free = np.zeros((h, w), dtype=bool)
    last_seen = np.full((h, w), -np.inf, dtype=np.float64)
    revisit_intervals: list[float] = []
    revisited_cells = np.zeros((h, w), dtype=bool)
    valid_scans = 0
    invalid_scans = 0
    for sc in scans:
        if not sc.get("valid", False) or sc.get("sensor_xy_yaw") is None:
            invalid_scans += 1
            continue
        tf_m = str(sc.get("tf_mode", "unavailable"))
        if tf_m not in ("exact", "interpolated"):
            invalid_scans += 1
            continue
        sx, sy = float(sc["sensor_xy_yaw"][0]), float(sc["sensor_xy_yaw"][1])
        t_s = float(sc.get("src_sim_s", 0.0))
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(t_s)):
            invalid_scans += 1
            continue
        valid_scans += 1
        r0 = int(math.floor((sy - oy) / res))
        c0 = int(math.floor((sx - ox) / res))
        cur = np.zeros((h, w), dtype=bool)
        pts = sc.get("returns_world_xy")
        if pts is not None and len(pts) > 0:
            for pt in pts:
                px, py = float(pt[0]), float(pt[1])
                if not (math.isfinite(px) and math.isfinite(py)):
                    continue
                d = math.hypot(px - sx, py - sy)
                if d > max_range_m or d < 0.05:
                    continue
                r1 = int(math.floor((py - oy) / res))
                c1 = int(math.floor((px - ox) / res))
                if 0 <= r1 < h and 0 <= c1 < w:
                    surf[r1, c1] = True
                    cur[r1, c1] = True
                if 0 <= r0 < h and 0 <= c0 < w and 0 <= r1 < h and 0 <= c1 < w:
                    for rr, cc in _bresenham(r0, c0, r1, c1):
                        if 0 <= rr < h and 0 <= cc < w:
                            free[rr, cc] = True
                            cur[rr, cc] = True
        # True revisit requires previously observed cell to be absent >= absence_interval_s!
        rs, cs = np.where(cur)
        for rr, cc in zip(rs.tolist(), cs.tolist()):
            prev = last_seen[rr, cc]
            if math.isfinite(prev) and (t_s - prev) >= absence_interval_s:
                revisit_intervals.append(t_s - prev)
                revisited_cells[rr, cc] = True
            last_seen[rr, cc] = t_s
    return {
        "available": valid_scans > 0,
        "valid_scans": valid_scans,
        "invalid_scans": invalid_scans,
        "surf": surf,
        "free": free,
        "obs": surf | free,
        "revisited_cells": int(np.sum(revisited_cells)),
        "revisit_intervals_s": revisit_intervals,
    }


def evaluate_projected_lidar_and_revisits(
    scans_by_bot: dict[str, list[dict[str, Any]]],
    regions_by_bot: dict[str, list[tuple[float, float]]],
    *,
    resolution_m: float = 1.0,
    max_range_m: float = 12.0,
    absence_interval_s: float = 10.0,
) -> dict[str, Any]:
    """Honest projected 2D LiDAR coverage with strict `available` flag & genuine revisits."""
    all_pts = [pt for poly in regions_by_bot.values() for pt in poly]
    if not all_pts:
        return {"available": False, "coverage_type": "projected_lidar_2d_raytrace", "per_robot": {}, "fleet_union": {}}
    pad = 2.0
    ox = math.floor(min(p[0] for p in all_pts) - pad)
    oy = math.floor(min(p[1] for p in all_pts) - pad)
    xmax = math.ceil(max(p[0] for p in all_pts) + pad)
    ymax = math.ceil(max(p[1] for p in all_pts) + pad)
    w = max(1, int(round((xmax - ox) / resolution_m)))
    h = max(1, int(round((ymax - oy) / resolution_m)))
    xs = ox + (np.arange(w) + 0.5) * resolution_m
    ys = oy + (np.arange(h) + 0.5) * resolution_m
    cell_area = resolution_m * resolution_m

    fleet_reg = np.zeros((h, w), dtype=bool)
    fleet_obs_in = np.zeros((h, w), dtype=bool)
    fleet_surf_in = np.zeros((h, w), dtype=bool)
    fleet_free_in = np.zeros((h, w), dtype=bool)
    per_bot: dict[str, Any] = {}
    for b, poly in sorted(regions_by_bot.items()):
        rm = np.zeros((h, w), dtype=bool)
        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                if point_in_polygon(float(x), float(y), poly, include_boundary=True):
                    rm[r, c] = True
        fleet_reg |= rm
        res = _project_scans_to_grid(scans_by_bot.get(b, []), ox, oy, h, w, resolution_m, max_range_m, absence_interval_s=absence_interval_s)
        obs_in = res["obs"] & rm
        surf_in = res["surf"] & rm
        free_in = res["free"] & rm
        fleet_obs_in |= obs_in
        fleet_surf_in |= surf_in
        fleet_free_in |= free_in
        ivs = res["revisit_intervals_s"]
        reg_area = float(np.sum(rm)) * cell_area
        obs_area = float(np.sum(obs_in)) * cell_area
        per_bot[b] = {
            "available": res["available"],
            "valid_scans": res["valid_scans"],
            "invalid_scans": res["invalid_scans"],
            "assigned_area_m2": round(reg_area, 2),
            "projected_surface_m2": round(float(np.sum(surf_in)) * cell_area, 2),
            "projected_free_m2": round(float(np.sum(free_in)) * cell_area, 2),
            "projected_union_in_region_m2": round(obs_area, 2),
            "projected_pct": round(100.0 * obs_area / max(1e-9, reg_area), 3),
            "unobserved_area_m2": round(max(0.0, reg_area - obs_area), 2),
            "revisited_cells": res["revisited_cells"],
            "revisit_count": len(ivs),
            "revisit_median_s": round(float(np.median(ivs)), 3) if ivs else None,
            "revisit_p90_s": round(float(np.percentile(ivs, 90)), 3) if ivs else None,
            "revisit_p95_s": round(float(np.percentile(ivs, 95)), 3) if ivs else None,
        }

    tot_reg = float(np.sum(fleet_reg)) * cell_area
    u_in = float(np.sum(fleet_obs_in)) * cell_area
    return {
        "available": any(v["available"] for v in per_bot.values()),
        "coverage_type": "projected_lidar_2d_raytrace",
        "absence_interval_s": absence_interval_s,
        "resolution_m": resolution_m,
        "per_robot": per_bot,
        "fleet_union": {
            "assigned_area_m2": round(tot_reg, 2),
            "projected_surface_m2": round(float(np.sum(fleet_surf_in)) * cell_area, 2),
            "projected_free_m2": round(float(np.sum(fleet_free_in)) * cell_area, 2),
            "projected_union_in_region_m2": round(u_in, 2),
            "projected_pct": round(100.0 * u_in / max(1e-9, tot_reg), 3),
            "unobserved_area_m2": round(max(0.0, tot_reg - u_in), 2),
        },
    }


def compare_dual_lidar_projections(
    est_scans: list[dict[str, Any]],
    ref_scans: list[dict[str, Any]],
    polygon: list[tuple[float, float]],
    *,
    resolution_m: float = 1.0,
    max_range_m: float = 12.0,
) -> dict[str, Any]:
    """Compare estimated-pose vs offline GT-reference-pose projection of identical scans."""
    ox = math.floor(min(p[0] for p in polygon) - 2.0)
    oy = math.floor(min(p[1] for p in polygon) - 2.0)
    w = max(1, int(round((math.ceil(max(p[0] for p in polygon) + 2.0) - ox) / resolution_m)))
    h = max(1, int(round((math.ceil(max(p[1] for p in polygon) + 2.0) - oy) / resolution_m)))
    xs = ox + (np.arange(w) + 0.5) * resolution_m
    ys = oy + (np.arange(h) + 0.5) * resolution_m
    rm = np.zeros((h, w), dtype=bool)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            if point_in_polygon(float(x), float(y), polygon, include_boundary=True):
                rm[r, c] = True
    pe = _project_scans_to_grid(est_scans, ox, oy, h, w, resolution_m, max_range_m)
    pr = _project_scans_to_grid(ref_scans, ox, oy, h, w, resolution_m, max_range_m)
    em = pe["obs"] & rm
    rm_obs = pr["obs"] & rm
    inter = int(np.sum(em & rm_obs))
    union = int(np.sum(em | rm_obs))
    ca = resolution_m * resolution_m
    return {
        "est_in_region_m2": round(float(np.sum(em)) * ca, 2),
        "ref_in_region_m2": round(float(np.sum(rm_obs)) * ca, 2),
        "intersection_m2": round(inter * ca, 2),
        "union_m2": round(union * ca, 2),
        "iou": round(inter / union, 4) if union > 0 else 1.0,
        "false_placement_est_only_m2": round(float(np.sum(em & ~rm_obs)) * ca, 2),
        "missed_ref_only_m2": round(float(np.sum(rm_obs & ~em)) * ca, 2),
        "area_diff_m2": round((float(np.sum(em)) - float(np.sum(rm_obs))) * ca, 2),
    }
