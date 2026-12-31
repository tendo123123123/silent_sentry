#!/usr/bin/env python3
"""Task 56 P1/P14: Canonical Mission-Window Measurement & Real Numerical Cross-File Checks."""
from __future__ import annotations

import math
from typing import Any


def compute_simultaneous_movement(moving_intervals_by_bot: dict[str, list[tuple[float, float]]], win_start_s: float, win_end_s: float) -> dict[str, Any]:
    """Exact sweep-line intersection over measured physical moving intervals (NO planner-state inflation!)."""
    pts: set[float] = {win_start_s, win_end_s}
    clipped: dict[str, list[tuple[float, float]]] = {}
    for b, ivs in moving_intervals_by_bot.items():
        c = []
        for t0, t1 in ivs:
            a, e = max(float(t0), win_start_s), min(float(t1), win_end_s)
            if e > a + 1e-9:
                c.append((a, e))
                pts.add(a)
                pts.add(e)
        clipped[b] = c
    xs = sorted(pts)
    durs = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    for i in range(len(xs) - 1):
        mid = 0.5 * (xs[i] + xs[i + 1])
        dt = xs[i + 1] - xs[i]
        cnt = sum(1 for ivs in clipped.values() if any(a <= mid < e for a, e in ivs))
        cnt = min(3, max(0, cnt))
        durs[cnt] += dt
    mw = max(0.0, win_end_s - win_start_s)
    return {
        "window_s": round(mw, 4),
        "durations_s": {str(k): round(v, 4) for k, v in durs.items()},
        "sum_err_s": round(abs(sum(durs.values()) - mw), 6),
        "invariants_ok": abs(sum(durs.values()) - mw) < 1e-3,
    }


def extract_moving_intervals(poses: list[dict[str, Any]], *, speed_thresh_mps: float = 0.05, max_dt_s: float = 1.0) -> list[tuple[float, float]]:
    """Extract contiguous physical motion intervals from source-stamped poses."""
    ivs: list[tuple[float, float]] = []
    cur_start: float | None = None
    cur_end: float | None = None
    for i in range(1, len(poses)):
        p0, p1 = poses[i - 1], poses[i]
        t0, t1 = int(p0["stamp_ns"]) * 1e-9, int(p1["stamp_ns"]) * 1e-9
        dt = t1 - t0
        if not (0.0 < dt <= max_dt_s):
            if cur_start is not None and cur_end is not None:
                ivs.append((cur_start, cur_end))
                cur_start = cur_end = None
            continue
        dd = math.hypot(float(p1["x"]) - float(p0["x"]), float(p1["y"]) - float(p0["y"]))
        if dd < 5.0 and (dd / dt) >= speed_thresh_mps:
            if cur_start is None:
                cur_start = t0
            cur_end = t1
        else:
            if cur_start is not None and cur_end is not None:
                ivs.append((cur_start, cur_end))
                cur_start = cur_end = None
    if cur_start is not None and cur_end is not None:
        ivs.append((cur_start, cur_end))
    return ivs


def check_numerical_consistency(summary: dict[str, Any], actions: list[dict[str, Any]], fa: dict[str, Any]) -> dict[str, Any]:
    """Real numerical cross-checks (beyond wp_id set equality, fixes Task 55 P0.21!)."""
    errs = []
    mw = float(fa.get("window_duration_s") or 0.0)
    fd = fa.get("durations_s") or {}
    if mw > 0.0 and fd:
        s = sum(float(fd.get(str(k), fd.get(k, 0.0))) for k in (0, 1, 2, 3))
        if abs(s - mw) > 0.25:
            errs.append(f"fleet_dur_sum:{s:.3f}!={mw:.3f}")
    # Check per-robot action counts sum
    for b, pb in (summary.get("per_robot") or {}).items():
        if pb["stoch_succeeded"] + pb["stoch_aborted"] + pb["stoch_canceled"] > pb["stoch_total"]:
            errs.append(f"{b}:stoch_sum_gt_total")
        if pb["stoch_suc_le2m"] > pb["stoch_succeeded"]:
            errs.append(f"{b}:le2m_gt_succeeded")
        if pb["stoch_suc_le1m"] > pb["stoch_suc_le2m"]:
            errs.append(f"{b}:le1m_gt_le2m")
        if pb["patrol_s"] > mw + 0.5 and mw > 0.0:
            errs.append(f"{b}:patrol_gt_mw:{pb['patrol_s']}>{mw}")
    return {"ok": len(errs) == 0, "errors": errs}
