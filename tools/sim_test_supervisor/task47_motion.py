"""Task 47 P1: Integer-nanosecond physical motion overlap & synchronized polygon clearance.

- Splits at entity ID changes, timestamp reversals, missing intervals (> max_gap_ns), and respawns.
- Shortest-angle yaw interpolation strictly within valid bracketing samples (never extrapolates).
- Computes translational speed over documented interval with threshold 0.05 m/s (plus 0.03 & 0.10 checks).
- Computes full-footprint convex polygon clearance using URDF collision bounds.
"""

from __future__ import annotations

import math
from typing import Any

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS


def rot_corners(x: float, y: float, yaw: float, bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS) -> list[tuple[float, float]]:
    min_x, max_x, min_y, max_y = bounds
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * lx - s * ly, y + s * lx + c * ly)
        for lx, ly in ((min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y))
    ]


def _seg_pt_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _point_in_conv_quad(px: float, py: float, quad: list[tuple[float, float]]) -> bool:
    signs = []
    for i in range(4):
        ax, ay = quad[i]
        bx, by = quad[(i + 1) % 4]
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        if abs(cross) > 1e-12:
            signs.append(cross > 0)
    return len(set(signs)) <= 1


def polygon_clearance_m(p1: list[tuple[float, float]], p2: list[tuple[float, float]]) -> float:
    """Minimum distance between two rotated rectangles (0.0 if intersecting/overlapping)."""
    if any(_point_in_conv_quad(q[0], q[1], p2) for q in p1) or any(_point_in_conv_quad(q[0], q[1], p1) for q in p2):
        return 0.0
    dmin = float("inf")
    for a in p1:
        for i in range(4):
            dmin = min(dmin, _seg_pt_dist(a[0], a[1], p2[i][0], p2[i][1], p2[(i + 1) % 4][0], p2[(i + 1) % 4][1]))
    for a in p2:
        for i in range(4):
            dmin = min(dmin, _seg_pt_dist(a[0], a[1], p1[i][0], p1[i][1], p1[(i + 1) % 4][0], p1[(i + 1) % 4][1]))
    return dmin


def sanitize_pose_stream(raw_poses: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Ensure monotonic stamp_ns per segment; drop reversals/duplicates cleanly and count them."""
    clean: list[dict[str, Any]] = []
    dropped = 0
    for p in raw_poses:
        sn = p.get("stamp_ns")
        if sn is None:
            dropped += 1
            continue
        sn_i = int(sn)
        if clean and p.get("entity_id") == clean[-1].get("entity_id") and sn_i <= int(clean[-1]["stamp_ns"]):
            dropped += 1
            continue
        clean.append(p)
    return clean, dropped


def interpolate_pose_ns(
    poses: list[dict[str, Any]],
    t_ns: int,
    *,
    max_gap_ns: int = 200_000_000,
    expected_entity_id: int | None = None,
) -> tuple[float, float, float, int] | None:
    """Bracket-interpolate `(x, y, yaw, entity_id)` at integer `t_ns` with shortest-angle yaw."""
    if not poses:
        return None
    # Restrict search to matching entity segment if specified
    if expected_entity_id is not None:
        seg = [p for p in poses if p.get("entity_id") == expected_entity_id]
    else:
        seg = poses
    if not seg or t_ns < int(seg[0]["stamp_ns"]) or t_ns > int(seg[-1]["stamp_ns"]):
        return None
    lo, hi = 0, len(seg) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        ms = int(seg[mid]["stamp_ns"])
        if ms == t_ns:
            p = seg[mid]
            return (float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)), int(p["entity_id"]))
        if ms < t_ns:
            lo = mid + 1
        else:
            hi = mid - 1
    p0, p1 = seg[hi], seg[lo]
    if p0.get("entity_id") != p1.get("entity_id"):
        return None
    dt = int(p1["stamp_ns"]) - int(p0["stamp_ns"])
    if dt <= 0 or dt > max_gap_ns:
        return None
    u = (t_ns - int(p0["stamp_ns"])) / dt
    y0, y1 = float(p0.get("yaw", 0.0)), float(p1.get("yaw", 0.0))
    dy = math.atan2(math.sin(y1 - y0), math.cos(y1 - y0))
    return (
        float(p0["x"]) + u * (float(p1["x"]) - float(p0["x"])),
        float(p0["y"]) + u * (float(p1["y"]) - float(p0["y"])),
        y0 + u * dy,
        int(p0["entity_id"]),
    )


def compute_physical_overlap_and_clearances(
    poses_by_bot: dict[str, list[dict[str, Any]]],
    window_start_ns: int,
    window_end_ns: int,
    *,
    entity_ids_by_bot: dict[str, int] | None = None,
    step_ns: int = 100_000_000,
    speed_window_ns: int = 200_000_000,
    max_gap_ns: int = 200_000_000,
    primary_thr_mps: float = 0.05,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
) -> dict[str, Any]:
    """Compute synchronized physical motion overlap, sensitivity thresholds, and polygon clearances."""
    bots = sorted(poses_by_bot.keys())
    clean_poses = {b: sanitize_pose_stream(poses_by_bot[b])[0] for b in bots}
    thresholds = (0.03, primary_thr_mps, 0.10)
    ov_s = {thr: 0.0 for thr in thresholds}
    longest_s = {thr: 0.0 for thr in thresholds}
    cur_s = {thr: 0.0 for thr in thresholds}
    excluded_s = 0.0
    evaluated_samples = 0
    min_center: dict[str, dict[str, Any]] = {}
    min_clearance: dict[str, dict[str, Any]] = {}

    if window_end_ns <= window_start_ns:
        return {
            "window_duration_s": 0.0,
            "evaluated_samples": 0,
            "excluded_s": 0.0,
            "physical_overlap_s": 0.0,
            "longest_uninterrupted_s": 0.0,
            "sensitivity_s": {f"{t:.2f}": 0.0 for t in thresholds},
            "min_center_m": {},
            "min_clearance_m": {},
        }

    t_ns = int(window_start_ns)
    step_s = step_ns * 1e-9
    spd_dt_s = speed_window_ns * 1e-9
    while t_ns + step_ns <= window_end_ns:
        cur = {
            b: interpolate_pose_ns(clean_poses[b], t_ns, max_gap_ns=max_gap_ns, expected_entity_id=(entity_ids_by_bot or {}).get(b))
            for b in bots
        }
        prv = {
            b: interpolate_pose_ns(clean_poses[b], t_ns - speed_window_ns, max_gap_ns=max_gap_ns, expected_entity_id=(entity_ids_by_bot or {}).get(b))
            for b in bots
        }
        if any(v is None for v in cur.values()) or any(v is None for v in prv.values()):
            excluded_s += step_s
            for thr in thresholds:
                cur_s[thr] = 0.0
        else:
            evaluated_samples += 1
            polys = {b: rot_corners(cur[b][0], cur[b][1], cur[b][2], bounds=bounds) for b in bots}
            for i in range(len(bots)):
                for j in range(i + 1, len(bots)):
                    bi, bj = bots[i], bots[j]
                    k = f"{bi}_{bj}"
                    cd = math.hypot(cur[bi][0] - cur[bj][0], cur[bi][1] - cur[bj][1])
                    pd = polygon_clearance_m(polys[bi], polys[bj])
                    if k not in min_center or cd < min_center[k]["m"]:
                        min_center[k] = {"m": round(cd, 4), "stamp_ns": t_ns, "sim_s": round(t_ns * 1e-9, 4)}
                    if k not in min_clearance or pd < min_clearance[k]["m"]:
                        min_clearance[k] = {"m": round(pd, 4), "stamp_ns": t_ns, "sim_s": round(t_ns * 1e-9, 4)}
            spds = {b: math.hypot(cur[b][0] - prv[b][0], cur[b][1] - prv[b][1]) / spd_dt_s for b in bots}
            for thr in thresholds:
                if all(s >= thr for s in spds.values()):
                    ov_s[thr] += step_s
                    cur_s[thr] += step_s
                    longest_s[thr] = max(longest_s[thr], cur_s[thr])
                else:
                    cur_s[thr] = 0.0
        t_ns += step_ns

    return {
        "window_duration_s": round((window_end_ns - window_start_ns) * 1e-9, 4),
        "evaluated_samples": evaluated_samples,
        "excluded_s": round(excluded_s, 4),
        "physical_overlap_s": round(ov_s[primary_thr_mps], 4),
        "longest_uninterrupted_s": round(longest_s[primary_thr_mps], 4),
        "sensitivity_s": {f"{t:.2f}": round(ov_s[t], 4) for t in thresholds},
        "min_center_m": min_center,
        "min_clearance_m": min_clearance,
    }
