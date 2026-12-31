"""Task 48 P2: Exact SAT convex-polygon clearance & leak-free integer-ns motion overlap.

Fixes Task 47 P0.4 and P0.5 defects while preserving `task47_motion.py` untouched:
- Exact Separating Axis Theorem (SAT) intersection + segment-to-segment distance for
  arbitrary convex polygons (handles edge-only crossing, corner crossing, containment,
  collinear edges, exact touching, near-zero separation, arbitrary orientations, and
  asymmetric footprints using `ALPHA_FULL_COLLISION_BOUNDS`).
- Strictly non-leaking velocity evaluation: both `t_ns` and `t_ns - speed_window_ns`
  must lie INSIDE `[window_start_ns, window_end_ns]` — zero pre-window motion leakage!
- Never interpolates across entity changes, respawns, timestamp reversals, missing
  telemetry intervals (> `max_gap_ns`), or non-finite/invalid poses.
- Reports separately: common active interval, full execution interval, commanded
  movement overlap, physical movement overlap, goal-directed progress overlap, and
  excluded observation duration at speed thresholds 0.03, 0.05, and 0.10 m/s.
"""

from __future__ import annotations

import math
from typing import Any

from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS

EPS = 1e-12


def rot_corners(
    x: float,
    y: float,
    yaw: float,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
) -> list[tuple[float, float]]:
    min_x, max_x, min_y, max_y = bounds
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * lx - s * ly, y + s * lx + c * ly)
        for lx, ly in ((min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y))
    ]


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _on_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> bool:
    return (
        min(ax, bx) - EPS <= px <= max(ax, bx) + EPS
        and min(ay, by) - EPS <= py <= max(ay, by) + EPS
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    d1 = _cross(dx - cx, dy - cy, ax - cx, ay - cy)
    d2 = _cross(dx - cx, dy - cy, bx - cx, by - cy)
    d3 = _cross(bx - ax, by - ay, cx - ax, cy - ay)
    d4 = _cross(bx - ax, by - ay, dx - ax, dy - ay)
    if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and (
        (d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)
    ):
        return True
    if abs(d1) <= EPS and _on_segment(ax, ay, cx, cy, dx, dy):
        return True
    if abs(d2) <= EPS and _on_segment(bx, by, cx, cy, dx, dy):
        return True
    if abs(d3) <= EPS and _on_segment(cx, cy, ax, ay, bx, by):
        return True
    if abs(d4) <= EPS and _on_segment(dx, dy, ax, ay, bx, by):
        return True
    return False


def _point_in_convex_poly(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    pos = False
    neg = False
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        cr = _cross(bx - ax, by - ay, px - ax, py - ay)
        if cr > EPS:
            pos = True
        elif cr < -EPS:
            neg = True
        elif _on_segment(px, py, ax, ay, bx, by):
            return True
        if pos and neg:
            return False
    return True


def _sat_intersects(
    p1: list[tuple[float, float]],
    p2: list[tuple[float, float]],
) -> bool:
    """Exact Separating Axis Theorem overlap test (closed polygons: touching => True)."""
    for poly in (p1, p2):
        n = len(poly)
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            ex, ey = bx - ax, by - ay
            norm = math.hypot(ex, ey)
            if norm <= EPS:
                continue
            nx, ny = -ey / norm, ex / norm
            min1 = min(nx * q[0] + ny * q[1] for q in p1)
            max1 = max(nx * q[0] + ny * q[1] for q in p1)
            min2 = min(nx * q[0] + ny * q[1] for q in p2)
            max2 = max(nx * q[0] + ny * q[1] for q in p2)
            if max1 < min2 - EPS or max2 < min1 - EPS:
                return False
    return True


def _seg_pt_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-24:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _seg_seg_dist(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _seg_pt_dist(a[0], a[1], c[0], c[1], d[0], d[1]),
        _seg_pt_dist(b[0], b[1], c[0], c[1], d[0], d[1]),
        _seg_pt_dist(c[0], c[1], a[0], a[1], b[0], b[1]),
        _seg_pt_dist(d[0], d[1], a[0], a[1], b[0], b[1]),
    )


def polygon_clearance_m(
    p1: list[tuple[float, float]],
    p2: list[tuple[float, float]],
) -> float:
    """Exact minimum Euclidean distance between two closed convex polygons (0.0 if overlapping or touching)."""
    if not p1 or not p2:
        raise ValueError("Empty polygon")
    if _sat_intersects(p1, p2):
        return 0.0
    if any(_point_in_convex_poly(q[0], q[1], p2) for q in p1) or any(
        _point_in_convex_poly(q[0], q[1], p1) for q in p2
    ):
        return 0.0
    dmin = float("inf")
    n1, n2 = len(p1), len(p2)
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        for j in range(n2):
            d = _seg_seg_dist(a, b, p2[j], p2[(j + 1) % n2])
            if d <= EPS:
                return 0.0
            if d < dmin:
                dmin = d
    return dmin


def _pose_is_valid(p: dict[str, Any]) -> bool:
    if p.get("stamp_ns") is None or p.get("entity_id") is None:
        return False
    try:
        x = float(p["x"])
        y = float(p["y"])
        yaw = float(p.get("yaw", 0.0))
        int(p["stamp_ns"])
        int(p["entity_id"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)


def split_monotonic_segments(raw_poses: list[dict[str, Any]]) -> tuple[list[list[dict[str, Any]]], int]:
    """Split poses into contiguous valid monotonic segments by entity_id & stamp_ns.

    Drops invalid/non-finite samples and splits whenever entity_id changes or stamp_ns
    does not strictly increase (never bridges reversals or respawns!).
    """
    segs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    dropped = 0
    for p in raw_poses:
        if not _pose_is_valid(p):
            if cur:
                segs.append(cur)
                cur = []
            dropped += 1
            continue
        eid = int(p["entity_id"])
        sn = int(p["stamp_ns"])
        if cur:
            prev_eid = int(cur[-1]["entity_id"])
            prev_sn = int(cur[-1]["stamp_ns"])
            if eid != prev_eid:
                segs.append(cur)
                cur = [p]
                continue
            if sn <= prev_sn:
                # Reversal or duplicate breaks continuity; start fresh segment on reversal.
                if sn < prev_sn:
                    segs.append(cur)
                    cur = [p]
                dropped += 1
                continue
        cur.append(p)
    if cur:
        segs.append(cur)
    return segs, dropped


def interpolate_pose_ns(
    raw_or_segs: list[dict[str, Any]] | list[list[dict[str, Any]]],
    t_ns: int,
    *,
    max_gap_ns: int = 200_000_000,
    expected_entity_id: int | None = None,
) -> tuple[float, float, float, int] | None:
    """Strictly bracket-interpolate `(x, y, yaw, entity_id)` within a single valid monotonic segment.

    Never interpolates across entity changes, respawns, reversals, gaps > `max_gap_ns`,
    or invalid samples. Returns None if multiple segments bracket `t_ns` ambiguously.
    """
    if not raw_or_segs:
        return None
    if isinstance(raw_or_segs[0], list):
        segs = raw_or_segs  # type: ignore[assignment]
    else:
        segs, _ = split_monotonic_segments(raw_or_segs)  # type: ignore[arg-type]

    matches: list[tuple[float, float, float, int]] = []
    for seg in segs:
        if not seg:
            continue
        eid = int(seg[0]["entity_id"])
        if expected_entity_id is not None and eid != expected_entity_id:
            continue
        if t_ns < int(seg[0]["stamp_ns"]) or t_ns > int(seg[-1]["stamp_ns"]):
            continue
        lo, hi = 0, len(seg) - 1
        found = False
        while lo <= hi:
            mid = (lo + hi) // 2
            ms = int(seg[mid]["stamp_ns"])
            if ms == t_ns:
                p = seg[mid]
                matches.append((float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)), eid))
                found = True
                break
            if ms < t_ns:
                lo = mid + 1
            else:
                hi = mid - 1
        if found:
            continue
        p0, p1 = seg[hi], seg[lo]
        dt = int(p1["stamp_ns"]) - int(p0["stamp_ns"])
        if dt <= 0 or dt > max_gap_ns:
            continue
        u = (t_ns - int(p0["stamp_ns"])) / dt
        y0, y1 = float(p0.get("yaw", 0.0)), float(p1.get("yaw", 0.0))
        dy = math.atan2(math.sin(y1 - y0), math.cos(y1 - y0))
        matches.append((
            float(p0["x"]) + u * (float(p1["x"]) - float(p0["x"])),
            float(p0["y"]) + u * (float(p1["y"]) - float(p0["y"])),
            y0 + u * dy,
            eid,
        ))
    if len(matches) != 1:
        return None
    return matches[0]


def _command_speed_at_ns(cmds: list[list[float]] | list[dict[str, Any]], t_ns: int, max_age_ns: int = 500_000_000) -> float | None:
    """Return latest commanded `|v|` at or before `t_ns` within `max_age_ns`, else None."""
    if not cmds:
        return None
    best_t = -1
    best_v: float | None = None
    for c in cmds:
        if isinstance(c, dict):
            cn = int(c["stamp_ns"]) if c.get("stamp_ns") is not None else int(round(float(c["sim_s"]) * 1e9))
            cv = float(c.get("v", 0.0))
        else:
            cn = int(round(float(c[0]) * 1e9))
            cv = float(c[1])
        if cn <= t_ns and cn >= best_t:
            best_t = cn
            best_v = abs(cv)
    if best_v is None or (t_ns - best_t) > max_age_ns:
        return None
    return best_v


def compute_physical_overlap_and_clearances_v2(
    poses_by_bot: dict[str, list[dict[str, Any]]],
    window_start_ns: int,
    window_end_ns: int,
    *,
    goals_by_bot: dict[str, tuple[float, float]] | None = None,
    cmds_by_bot: dict[str, list[Any]] | None = None,
    entity_ids_by_bot: dict[str, int] | None = None,
    step_ns: int = 100_000_000,
    speed_window_ns: int = 200_000_000,
    max_gap_ns: int = 200_000_000,
    primary_thr_mps: float = 0.05,
    thresholds: tuple[float, ...] = (0.03, 0.05, 0.10),
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
) -> dict[str, Any]:
    """Compute leak-free physical motion overlap, goal-directed overlap, cmd overlap, and SAT clearances.

    CRITICAL P0.5 FIX: Velocity sample interval `[t_prv, t_cur]` ALWAYS lies strictly
    within `[window_start_ns, window_end_ns]`, i.e. `t_prv = max(window_start_ns, t_ns - speed_window_ns)`.
    No motion occurring before `window_start_ns` can ever be attributed to the window!
    """
    bots = sorted(poses_by_bot.keys())
    segs_by_bot = {b: split_monotonic_segments(poses_by_bot[b])[0] for b in bots}
    ov_phys = {thr: 0.0 for thr in thresholds}
    longest_phys = {thr: 0.0 for thr in thresholds}
    cur_phys = {thr: 0.0 for thr in thresholds}
    ov_goal = {thr: 0.0 for thr in thresholds}
    ov_cmd = {thr: 0.0 for thr in thresholds}
    excluded_s = 0.0
    evaluated_samples = 0
    min_center: dict[str, dict[str, Any]] = {}
    min_clearance: dict[str, dict[str, Any]] = {}

    if window_end_ns <= window_start_ns:
        return {
            "window_start_ns": int(window_start_ns),
            "window_end_ns": int(window_end_ns),
            "window_duration_s": 0.0,
            "evaluated_samples": 0,
            "excluded_s": 0.0,
            "physical_overlap_s": 0.0,
            "goal_directed_overlap_s": 0.0,
            "commanded_overlap_s": 0.0,
            "longest_uninterrupted_s": 0.0,
            "sensitivity_s": {f"{t:.2f}": 0.0 for t in thresholds},
            "goal_directed_sensitivity_s": {f"{t:.2f}": 0.0 for t in thresholds},
            "commanded_sensitivity_s": {f"{t:.2f}": 0.0 for t in thresholds},
            "min_center_m": {},
            "min_clearance_m": {},
        }

    step_s = step_ns * 1e-9
    # Integrate across sub-intervals [t_ns, t_ns + step_ns] strictly INSIDE [window_start_ns, window_end_ns]!
    t_ns = int(window_start_ns)
    while t_ns + step_ns <= window_end_ns:
        t_cur = t_ns + step_ns
        t_prv = t_ns  # strictly >= window_start_ns -> ZERO pre-window leakage!
        # Optional wider smoothing ONLY when still strictly inside window
        if speed_window_ns > step_ns and (t_cur - speed_window_ns) >= window_start_ns:
            t_prv = t_cur - speed_window_ns
        dt_s = (t_cur - t_prv) * 1e-9
        cur = {
            b: interpolate_pose_ns(segs_by_bot[b], t_cur, max_gap_ns=max_gap_ns, expected_entity_id=(entity_ids_by_bot or {}).get(b))
            for b in bots
        }
        prv = {
            b: interpolate_pose_ns(segs_by_bot[b], t_prv, max_gap_ns=max_gap_ns, expected_entity_id=(entity_ids_by_bot or {}).get(b))
            for b in bots
        }
        if any(v is None for v in cur.values()) or any(v is None for v in prv.values()):
            excluded_s += step_s
            for thr in thresholds:
                cur_phys[thr] = 0.0
            t_ns += step_ns
            continue

        # Also reject if entity_id changed between t_prv and t_cur
        if any(cur[b][3] != prv[b][3] for b in bots):  # type: ignore[index]
            excluded_s += step_s
            for thr in thresholds:
                cur_phys[thr] = 0.0
            t_ns += step_ns
            continue

        evaluated_samples += 1
        polys = {b: rot_corners(cur[b][0], cur[b][1], cur[b][2], bounds=bounds) for b in bots}  # type: ignore[index]
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                bi, bj = bots[i], bots[j]
                k = f"{bi}_{bj}"
                cd = math.hypot(cur[bi][0] - cur[bj][0], cur[bi][1] - cur[bj][1])  # type: ignore[index]
                pd = polygon_clearance_m(polys[bi], polys[bj])
                if k not in min_center or cd < min_center[k]["m"]:
                    min_center[k] = {"m": round(cd, 4), "stamp_ns": t_cur, "sim_s": round(t_cur * 1e-9, 4)}
                if k not in min_clearance or pd < min_clearance[k]["m"]:
                    min_clearance[k] = {"m": round(pd, 4), "stamp_ns": t_cur, "sim_s": round(t_cur * 1e-9, 4)}

        spds = {
            b: math.hypot(cur[b][0] - prv[b][0], cur[b][1] - prv[b][1]) / dt_s  # type: ignore[index]
            for b in bots
        }
        goal_rates: dict[str, float] = {}
        if goals_by_bot and all(b in goals_by_bot for b in bots):
            for b in bots:
                gx, gy = goals_by_bot[b]
                d_prv = math.hypot(gx - prv[b][0], gy - prv[b][1])  # type: ignore[index]
                d_cur = math.hypot(gx - cur[b][0], gy - cur[b][1])  # type: ignore[index]
                goal_rates[b] = (d_prv - d_cur) / dt_s

        cmd_spds: dict[str, float | None] = {}
        if cmds_by_bot:
            for b in bots:
                cmd_spds[b] = _command_speed_at_ns(cmds_by_bot.get(b, []), t_cur)

        for thr in thresholds:
            if all(s >= thr for s in spds.values()):
                ov_phys[thr] += step_s
                cur_phys[thr] += step_s
                longest_phys[thr] = max(longest_phys[thr], cur_phys[thr])
            else:
                cur_phys[thr] = 0.0
            if goal_rates and all(r >= thr for r in goal_rates.values()):
                ov_goal[thr] += step_s
            if cmd_spds and all(v is not None and v >= thr for v in cmd_spds.values()):
                ov_cmd[thr] += step_s
        t_ns += step_ns

    return {
        "window_start_ns": int(window_start_ns),
        "window_end_ns": int(window_end_ns),
        "window_duration_s": round((window_end_ns - window_start_ns) * 1e-9, 4),
        "evaluated_samples": evaluated_samples,
        "excluded_s": round(excluded_s, 4),
        "physical_overlap_s": round(ov_phys[primary_thr_mps], 4),
        "goal_directed_overlap_s": round(ov_goal[primary_thr_mps], 4),
        "commanded_overlap_s": round(ov_cmd[primary_thr_mps], 4),
        "longest_uninterrupted_s": round(longest_phys[primary_thr_mps], 4),
        "sensitivity_s": {f"{t:.2f}": round(ov_phys[t], 4) for t in thresholds},
        "goal_directed_sensitivity_s": {f"{t:.2f}": round(ov_goal[t], 4) for t in thresholds},
        "commanded_sensitivity_s": {f"{t:.2f}": round(ov_cmd[t], 4) for t in thresholds},
        "min_center_m": min_center,
        "min_clearance_m": min_clearance,
    }
