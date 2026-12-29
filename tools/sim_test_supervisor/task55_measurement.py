#!/usr/bin/env python3
"""Task 55 P8: Canonical Whole-Map Measurement Helpers (numeric coordinate diversity,
strict mission-window clipping, UUID-keyed recovery association, dual coverage denoms).
"""
from __future__ import annotations

import math
import re
from typing import Any


def parse_target_xy(detail: str) -> tuple[float, float] | None:
    m = re.search(r"target=\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", str(detail or ""))
    return (float(m.group(1)), float(m.group(2))) if m else None


def numeric_recovery_diversity(events: list[dict[str, Any]], *, near_dup_m: float = 1.0, cluster_m: float = 2.5) -> dict[str, Any]:
    """Numeric coordinate-based uniqueness check (fixes Task 54 P0.5 string-key bug)."""
    starts = [e for e in events if e.get("event") == "RECOVERY_STARTED"]
    pts: list[tuple[float, float]] = []
    exact_dup = near_dup = within_cluster = distinct = missing_xy = 0
    for e in starts:
        xy = e.get("candidate_xy") or parse_target_xy(str(e.get("detail", "")))
        if not xy or len(xy) != 2:
            missing_xy += 1
            continue
        x, y = float(xy[0]), float(xy[1])
        if any(math.hypot(x - px, y - py) < 1e-6 for px, py in pts):
            exact_dup += 1
        elif any(math.hypot(x - px, y - py) < near_dup_m for px, py in pts):
            near_dup += 1
        elif any(math.hypot(x - px, y - py) < cluster_m for px, py in pts):
            within_cluster += 1
        else:
            distinct += 1
        pts.append((x, y))
    return {
        "total_starts": len(starts),
        "exact_dup": exact_dup,
        "near_dup": near_dup,
        "within_cluster": within_cluster,
        "distinct": distinct,
        "missing_xy": missing_xy,
    }


def associate_recovery_lifecycle(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Associate recovery actions strictly by action_uuid / wp_id (fixes Task 54 P0.6!)."""
    disp = {e["wp_id"]: e for e in events if e.get("event") == "DISPATCHED" and str(e.get("goal_kind", "")).startswith("recovery") and e.get("wp_id")}
    acc = {e["wp_id"]: e for e in events if e.get("event") == "ACCEPTED" and e.get("wp_id") in disp}
    term = {e["wp_id"]: e for e in events if e.get("event") in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED") and e.get("wp_id") in disp}
    out = []
    for wid, de in sorted(disp.items(), key=lambda kv: float(kv[1].get("sim_t_s") or 0.0)):
        ae = acc.get(wid)
        te = term.get(wid)
        uid = (te or ae or {}).get("action_uuid")
        status = te["event"] if te else "OPEN"
        # NEVER classify CANCELED or ABORTED as recovery success!
        out.append({
            "wp_id": wid,
            "action_uuid": uid,
            "status": status,
            "dispatch_sim_s": de.get("sim_t_s"),
            "term_sim_s": te.get("sim_t_s") if te else None,
            "target_xy": de.get("candidate_xy"),
            "is_action_succeeded": status == "SUCCEEDED",
            "is_canceled": status == "CANCELED",
        })
    return out


def clip_duration_to_window(t0_s: float, t1_s: float, win_start_s: float, win_end_s: float) -> float:
    return max(0.0, min(t1_s, win_end_s) - max(t0_s, win_start_s))
