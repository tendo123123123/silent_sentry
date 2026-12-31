#!/usr/bin/env python3
"""Task 53 P1: Canonical Measurement Contract (Mission Windows, Exact Event-Based
Activity Accounting, Integer-ns Physical Endpoints, Separated RMSE Families &
Extrinsic-Aware Quaternion/Yaw-Unwrapped Dual LiDAR Projection).

Strictly offline / read-only evaluation infrastructure. Never modifies production code
or touches historical Task 17-52 datasets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sblp_planner.sblp_core import point_in_polygon

# Exact URDF static extrinsic chain from bot.urdf.xacro:
#   base_footprint -> base_link:   (0.00, 0.0, 0.1750)
#   base_link      -> lidar_mast:  (0.60, 0.0, 0.2075)
#   lidar_mast     -> lidar_base:  (0.00, 0.0, 0.4310)
#   lidar_base     -> laser_link:  (0.00, 0.0, 0.0270)
BASE_TO_LASER_XYZ = (0.60, 0.0, 0.8405)
MODEL_TO_BASE_XYZ = (0.0, 0.0, 0.0)


# ──────────────────────────────────────────────────────────────────────
# P1.1 — Mission window validation
# ──────────────────────────────────────────────────────────────────────
MISSION_WINDOW_FIELDS = (
    "recording_start_ns",
    "robot_ready_ns",
    "fleet_ready_ns",
    "mission_start_ns",
    "mission_budget_end_ns",
    "mission_end_ns",
    "termination_request_ns",
    "terminal_result_ns",
    "stop_request_ns",
    "verified_stop_ns",
    "recording_end_ns",
)


def summarize_mission_window(win: dict[str, int | None]) -> dict[str, Any]:
    """Compute startup, mission, shutdown and teardown durations from ns timestamps."""
    def _diff(a: str, b: str) -> float | None:
        va, vb = win.get(a), win.get(b)
        if va is None or vb is None:
            return None
        return round((int(vb) - int(va)) * 1e-9, 6)

    planned = _diff("mission_start_ns", "mission_budget_end_ns")
    observed = _diff("mission_start_ns", "mission_end_ns")
    startup = _diff("recording_start_ns", "mission_start_ns")
    teardown = _diff("mission_end_ns", "recording_end_ns")
    stop_lat = _diff("stop_request_ns", "verified_stop_ns")
    unavail_exp = (
        round(max(0.0, planned - observed), 6)
        if (planned is not None and observed is not None)
        else None
    )
    premature = bool(planned is not None and observed is not None and observed < planned - 0.5)
    return {
        "planned_mission_s": planned,
        "observed_mission_s": observed,
        "startup_s": startup,
        "teardown_s": teardown,
        "stop_verify_latency_s": stop_lat,
        "unavailable_exposure_s": unavail_exp,
        "premature_termination": premature,
    }


# ──────────────────────────────────────────────────────────────────────
# P1.2 — Exact event-based operational state & fleet interval intersection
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
    "BOUNDARY_APPROACH": "BOUNDARY_APPROACH",
    "BOUNDARY_LIMITED": "BOUNDARY_LIMITED",
    "BOUNDARY_HOLD": "BOUNDARY_HOLD",
    "LOCALIZATION_UNCERTAIN": "LOCALIZATION_UNCERTAIN",
    "INWARD_RECOVERY": "INWARD_RECOVERY",
    "SAFE_HOLD": "SAFE_HOLD",
    "WATCHDOG_STOP": "WATCHDOG_STOP",
    "TERMINATING": "TERMINATING",
    "TERMINATED": "TERMINATED",
}

ALL_STATES = (
    "STARTUP", "READY", "PATROL_NAVIGATING", "PATROL_WAITING",
    "BOUNDARY_APPROACH", "BOUNDARY_LIMITED", "BOUNDARY_HOLD",
    "LOCALIZATION_UNCERTAIN", "INWARD_RECOVERY",
    "RECOVERY", "SAFE_HOLD", "WATCHDOG_STOP",
    "TERMINATING", "TERMINATED", "UNKNOWN",
)

# States credited as active ordinary patrol (conservative: never after SAFE_HOLD/TERMINATED/RECOVERY)
PATROL_STATES = frozenset({"PATROL_NAVIGATING", "BOUNDARY_APPROACH", "BOUNDARY_LIMITED"})
TERMINAL_INACTIVE_STATES = frozenset({"SAFE_HOLD", "WATCHDOG_STOP", "TERMINATING", "TERMINATED"})


def _normalize_intervals(
    state_timeline: list[tuple[float, str]],
    window_start_s: float,
    window_end_s: float,
    *,
    watchdog_stop_s: float | None = None,
    termination_s: float | None = None,
) -> list[tuple[float, float, str]]:
    """Build exact non-overlapping, covering intervals partitioning [window_start_s, window_end_s]."""
    ws, we = float(window_start_s), float(window_end_s)
    if we <= ws:
        return []
    evs = [(float(t), _STATE_MAP.get(str(s), "UNKNOWN")) for t, s in state_timeline]
    if watchdog_stop_s is not None:
        evs.append((float(watchdog_stop_s), "WATCHDOG_STOP"))
    if termination_s is not None:
        evs.append((float(termination_s), "TERMINATED"))
    # Deterministic tie-breaking: terminal states win ties at identical timestamp
    def _rank(st: str) -> int:
        if st in ("TERMINATED", "WATCHDOG_STOP"):
            return 3
        if st in ("TERMINATING", "SAFE_HOLD"):
            return 2
        if st in ("RECOVERY", "INWARD_RECOVERY", "BOUNDARY_HOLD", "LOCALIZATION_UNCERTAIN"):
            return 1
        return 0
    evs.sort(key=lambda x: (x[0], _rank(x[1])))

    # Once SAFE_HOLD / WATCHDOG_STOP / TERMINATED is entered, ordinary patrol cannot resume without explicit non-terminal transition;
    # here we preserve exact timeline transitions but enforce that watchdog/termination clip any subsequent patrol credit.
    forced_term_t = min(
        [t for t in (watchdog_stop_s, termination_s) if t is not None],
        default=float("inf"),
    )
    intervals: list[tuple[float, float, str]] = []
    cur_t = ws
    cur_s = "UNKNOWN"
    for t, st in evs:
        if t <= ws:
            cur_s = st
            continue
        if t >= we:
            break
        if t > cur_t:
            eff_s = cur_s if cur_t < forced_term_t else (cur_s if cur_s in TERMINAL_INACTIVE_STATES else "TERMINATED")
            intervals.append((cur_t, t, eff_s))
            cur_t = t
        cur_s = st
    if we > cur_t:
        eff_s = cur_s if cur_t < forced_term_t else (cur_s if cur_s in TERMINAL_INACTIVE_STATES else "TERMINATED")
        intervals.append((cur_t, we, eff_s))
    return intervals


def compute_exact_operational_durations(
    state_timeline: list[tuple[float, str]],
    window_start_s: float,
    window_end_s: float,
    *,
    watchdog_stop_s: float | None = None,
    termination_s: float | None = None,
    patrol_states: frozenset[str] = PATROL_STATES,
) -> dict[str, Any]:
    """Exact event-based state partition over [window_start_s, window_end_s]."""
    ws, we = float(window_start_s), float(window_end_s)
    total = max(0.0, we - ws)
    buckets = {k: 0.0 for k in ALL_STATES}
    ivs = _normalize_intervals(
        state_timeline, ws, we,
        watchdog_stop_s=watchdog_stop_s,
        termination_s=termination_s,
    )
    for t0, t1, st in ivs:
        buckets[st] += max(0.0, t1 - t0)
    sum_d = sum(buckets.values())
    patrol_d = sum(buckets[s] for s in patrol_states if s in buckets)
    inactive_d = max(0.0, total - patrol_d)
    # Invariant: no negative durations, exact balance
    assert all(v >= -1e-12 for v in buckets.values())
    return {
        "window_start_s": ws,
        "window_end_s": we,
        "window_duration_s": round(total, 6),
        "patrol_duration_s": round(patrol_d, 6),
        "inactive_duration_s": round(inactive_d, 6),
        "durations_s": {k: round(v, 6) for k, v in buckets.items()},
        "balance_err_s": round(abs(sum_d - total), 9),
        "intervals": ivs,
    }


def compute_exact_fleet_patrol_availability(
    timelines_by_bot: dict[str, list[tuple[float, str]]],
    window_start_s: float,
    window_end_s: float,
    *,
    watchdog_stop_by_bot: dict[str, float | None] | None = None,
    termination_by_bot: dict[str, float | None] | None = None,
    patrol_states: frozenset[str] = PATROL_STATES,
) -> dict[str, Any]:
    """Exact event-boundary interval intersection for 0..N simultaneously patrolling robots.

    Replaces Task 52's fixed 0.5 s sampling and mismatched per-robot window unions.
    Enforces every mathematical invariant exactly.
    """
    bots = sorted(timelines_by_bot.keys())
    n_bots = len(bots)
    ws, we = float(window_start_s), float(window_end_s)
    total = max(0.0, we - ws)
    if total <= 0.0 or n_bots == 0:
        return {
            "method": "exact_event_interval_intersection",
            "window_start_s": ws,
            "window_end_s": we,
            "window_duration_s": 0.0,
            "durations_s": {k: 0.0 for k in range(n_bots + 1)},
            "fractions": {k: 0.0 for k in range(n_bots + 1)},
            "per_robot_patrol_s": {b: 0.0 for b in bots},
            "total_active_robot_s": 0.0,
            "weighted_sum_robot_s": 0.0,
            "invariants_ok": True,
            "invariant_errors": [],
        }

    wd_map = watchdog_stop_by_bot or {}
    tm_map = termination_by_bot or {}
    ivs_by_bot: dict[str, list[tuple[float, float, str]]] = {}
    breakpoints = {ws, we}
    per_bot_patrol: dict[str, float] = {}
    for b in bots:
        od = compute_exact_operational_durations(
            timelines_by_bot[b], ws, we,
            watchdog_stop_s=wd_map.get(b),
            termination_s=tm_map.get(b),
            patrol_states=patrol_states,
        )
        ivs_by_bot[b] = od["intervals"]
        per_bot_patrol[b] = sum(t1 - t0 for t0, t1, st in od["intervals"] if st in patrol_states)
        for t0, t1, _ in od["intervals"]:
            breakpoints.add(t0)
            breakpoints.add(t1)

    pts = sorted(t for t in breakpoints if ws - 1e-12 <= t <= we + 1e-12)
    dur = {k: 0.0 for k in range(n_bots + 1)}
    idx_by_bot = {b: 0 for b in bots}
    for i in range(len(pts) - 1):
        a, c = pts[i], pts[i + 1]
        dt = c - a
        if dt <= 0.0:
            continue
        mid = 0.5 * (a + c)
        active = 0
        for b in bots:
            bl = ivs_by_bot[b]
            bi = idx_by_bot[b]
            while bi < len(bl) and bl[bi][1] <= a + 1e-12:
                bi += 1
            idx_by_bot[b] = bi
            if bi < len(bl) and bl[bi][0] - 1e-12 <= mid <= bl[bi][1] + 1e-12:
                if bl[bi][2] in patrol_states:
                    active += 1
        dur[active] += dt

    sum_fleet = sum(dur.values())
    tot_active_rs = sum(per_bot_patrol.values())
    weighted_rs = sum(k * v for k, v in dur.items())
    inv_errs: list[str] = []
    if abs(sum_fleet - total) > 1e-6:
        inv_errs.append(f"fleet_sum_mismatch:{sum_fleet}!={total}")
    if any(v < -1e-9 for v in dur.values()):
        inv_errs.append("negative_fleet_duration")
    if abs(tot_active_rs - weighted_rs) > 1e-6:
        inv_errs.append(f"robot_seconds_mismatch:{tot_active_rs}!={weighted_rs}")
    if n_bots > 0:
        min_ind = min(per_bot_patrol.values())
        if dur[n_bots] > min_ind + 1e-6:
            inv_errs.append(f"all_active_exceeds_min_individual:{dur[n_bots]}>{min_ind}")
    return {
        "method": "exact_event_interval_intersection",
        "window_start_s": ws,
        "window_end_s": we,
        "window_duration_s": round(total, 6),
        "durations_s": {k: round(v, 6) for k, v in dur.items()},
        "fractions": {k: round(v / total, 6) for k, v in dur.items()},
        "per_robot_patrol_s": {b: round(v, 6) for b, v in per_bot_patrol.items()},
        "total_active_robot_s": round(tot_active_rs, 6),
        "weighted_sum_robot_s": round(weighted_rs, 6),
        "invariants_ok": len(inv_errs) == 0,
        "invariant_errors": inv_errs,
    }


# ──────────────────────────────────────────────────────────────────────
# P1.3 — Integer-ns bracketed interpolation & signed track decomposition
# ──────────────────────────────────────────────────────────────────────
def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def unwrap_interp_angle(y0: float, y1: float, alpha: float) -> float:
    dy = wrap_angle(y1 - y0)
    return wrap_angle(y0 + alpha * dy)


def _quat_slerp_to_yaw(q0: tuple[float, float, float, float], q1: tuple[float, float, float, float], alpha: float) -> float:
    """Normalized quaternion SLERP (qx, qy, qz, qw) returning yaw."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    n0 = math.sqrt(x0*x0 + y0*y0 + z0*z0 + w0*w0)
    n1 = math.sqrt(x1*x1 + y1*y1 + z1*z1 + w1*w1)
    if n0 < 1e-12 or n1 < 1e-12:
        return 0.0
    x0, y0, z0, w0 = x0/n0, y0/n0, z0/n0, w0/n0
    x1, y1, z1, w1 = x1/n1, y1/n1, z1/n1, w1/n1
    dot = x0*x1 + y0*y1 + z0*z1 + w0*w1
    if dot < 0.0:
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        x = x0 + alpha * (x1 - x0)
        y = y0 + alpha * (y1 - y0)
        z = z0 + alpha * (z1 - z0)
        w = w0 + alpha * (w1 - w0)
    else:
        theta = math.acos(dot)
        st = math.sin(theta)
        a = math.sin((1.0 - alpha) * theta) / st
        b = math.sin(alpha * theta) / st
        x = a*x0 + b*x1
        y = a*y0 + b*y1
        z = a*z0 + b*z1
        w = a*w0 + b*w1
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        return 0.0
    x, y, z, w = x/n, y/n, z/n, w/n
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def bracketed_pose_at_ns(
    poses: list[dict[str, Any]],
    req_ns: int,
    *,
    max_gap_ns: int = 250_000_000,
    _stamps: list[int] | None = None,
    _monotonic_ok: bool | None = None,
) -> dict[str, Any]:
    """Return strictly bracketed (x, y, z, yaw, roll, pitch) at integer `req_ns`.

    Rejects extrapolation, non-monotonic stamps, duplicate ambiguous brackets,
    and gaps > max_gap_ns. Uses quaternion SLERP when present, else wrapped yaw.
    """
    if not poses:
        return {"valid": False, "reason": "no_reference_poses", "req_ns": int(req_ns),
                "prev_ns": None, "next_ns": None, "interval_s": None, "offset_s": None,
                "x": None, "y": None, "z": None, "yaw": None, "roll": None, "pitch": None}
    stamps = _stamps if _stamps is not None else [int(p["stamp_ns"]) for p in poses]
    # Check duplicate/non-monotonic ordering
    mono_ok = _monotonic_ok if _monotonic_ok is not None else (not any(stamps[i] <= stamps[i - 1] for i in range(1, len(stamps))))
    if not mono_ok:
        # Allow strict lookup failure instead of silently accepting duplicate stamps
        return {"valid": False, "reason": "duplicate_or_non_monotonic_reference_stamps",
                "req_ns": int(req_ns), "prev_ns": None, "next_ns": None,
                "interval_s": None, "offset_s": None,
                "x": None, "y": None, "z": None, "yaw": None, "roll": None, "pitch": None}
    if req_ns < stamps[0]:
        return {"valid": False, "reason": "before_reference_start_extrapolation", "req_ns": int(req_ns),
                "prev_ns": None, "next_ns": stamps[0], "interval_s": None,
                "offset_s": round((req_ns - stamps[0]) * 1e-9, 6),
                "x": None, "y": None, "z": None, "yaw": None, "roll": None, "pitch": None}
    if req_ns > stamps[-1]:
        return {"valid": False, "reason": "after_reference_end_extrapolation", "req_ns": int(req_ns),
                "prev_ns": stamps[-1], "next_ns": None, "interval_s": None,
                "offset_s": round((req_ns - stamps[-1]) * 1e-9, 6),
                "x": None, "y": None, "z": None, "yaw": None, "roll": None, "pitch": None}

    import bisect
    idx = bisect.bisect_left(stamps, req_ns)
    if stamps[idx] == req_ns:
        p = poses[idx]
        return {"valid": True, "reason": "exact", "req_ns": int(req_ns),
                "prev_ns": stamps[idx], "next_ns": stamps[idx], "interval_s": 0.0, "offset_s": 0.0,
                "x": float(p["x"]), "y": float(p["y"]), "z": float(p.get("z", 0.0)),
                "yaw": wrap_angle(float(p.get("yaw", 0.0))),
                "roll": wrap_angle(float(p.get("roll", 0.0))),
                "pitch": wrap_angle(float(p.get("pitch", 0.0)))}

    p0, p1 = poses[idx - 1], poses[idx]
    t0, t1 = int(p0["stamp_ns"]), int(p1["stamp_ns"])
    gap = t1 - t0
    if gap > max_gap_ns:
        return {"valid": False, "reason": f"gap_exceeds_max_{gap * 1e-9:.4f}s", "req_ns": int(req_ns),
                "prev_ns": t0, "next_ns": t1, "interval_s": round(gap * 1e-9, 6),
                "offset_s": round(min(req_ns - t0, t1 - req_ns) * 1e-9, 6),
                "x": None, "y": None, "z": None, "yaw": None, "roll": None, "pitch": None}

    alpha = (req_ns - t0) / gap
    x = float(p0["x"]) + alpha * (float(p1["x"]) - float(p0["x"]))
    y = float(p0["y"]) + alpha * (float(p1["y"]) - float(p0["y"]))
    z = float(p0.get("z", 0.0)) + alpha * (float(p1.get("z", 0.0)) - float(p0.get("z", 0.0)))
    if all(k in p0 and k in p1 for k in ("qx", "qy", "qz", "qw")):
        yaw = _quat_slerp_to_yaw(
            (float(p0["qx"]), float(p0["qy"]), float(p0["qz"]), float(p0["qw"])),
            (float(p1["qx"]), float(p1["qy"]), float(p1["qz"]), float(p1["qw"])),
            alpha,
        )
    else:
        yaw = unwrap_interp_angle(float(p0.get("yaw", 0.0)), float(p1.get("yaw", 0.0)), alpha)
    roll = unwrap_interp_angle(float(p0.get("roll", 0.0)), float(p1.get("roll", 0.0)), alpha)
    pitch = unwrap_interp_angle(float(p0.get("pitch", 0.0)), float(p1.get("pitch", 0.0)), alpha)
    return {"valid": True, "reason": "interpolated", "req_ns": int(req_ns),
            "prev_ns": t0, "next_ns": t1, "interval_s": round(gap * 1e-9, 6),
            "offset_s": round(min(req_ns - t0, t1 - req_ns) * 1e-9, 6),
            "x": x, "y": y, "z": z, "yaw": yaw, "roll": roll, "pitch": pitch}


def physical_error_at_ns(
    poses: list[dict[str, Any]],
    req_ns: int | None,
    goal_xy: tuple[float, float],
    *,
    max_gap_ns: int = 250_000_000,
    _stamps: list[int] | None = None,
    _monotonic_ok: bool | None = None,
) -> dict[str, Any]:
    if req_ns is None:
        return {"valid": False, "reason": "missing_event_timestamp", "err_m": None,
                "req_ns": None, "prev_ns": None, "next_ns": None, "interval_s": None, "offset_s": None}
    bp = bracketed_pose_at_ns(poses, int(req_ns), max_gap_ns=max_gap_ns, _stamps=_stamps, _monotonic_ok=_monotonic_ok)
    if not bp["valid"]:
        return {**bp, "err_m": None}
    dx = bp["x"] - float(goal_xy[0])
    dy = bp["y"] - float(goal_xy[1])
    yaw = bp["yaw"]
    along = dx * math.cos(yaw) + dy * math.sin(yaw)
    cross = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return {
        **bp,
        "err_m": round(math.hypot(dx, dy), 4),
        "along_track_m": round(along, 4),
        "cross_track_m": round(cross, 4),
    }


def classify_tf_provenance(req_ns: int, ret_ns: int | None, available: bool, mode_raw: str | None = None) -> str:
    """Strict P1.4 TF provenance: NEVER labels a 50 ms tolerance as 'exact'."""
    if not available or ret_ns is None:
        return "unavailable"
    if mode_raw == "fallback":
        return "fallback"
    dt_ns = abs(int(req_ns) - int(ret_ns))
    if dt_ns == 0:
        return "exact_ns"
    if dt_ns <= 1_000_000:
        return "near_exact_le_1ms"
    if dt_ns <= 50_000_000:
        return "interpolated_le_50ms"
    return "interpolated_gt_50ms"


# ──────────────────────────────────────────────────────────────────────
# P1.4 — Separated localization RMSE families (never mixes exact/fallback!)
# ──────────────────────────────────────────────────────────────────────
def compute_localization_rmse_families(
    tf_prov: list[dict[str, Any]],
    poses: list[dict[str, Any]],
    state_timeline: list[tuple[float, str]],
    *,
    mission_start_s: float | None = None,
    mission_end_s: float | None = None,
    termination_s: float | None = None,
    speed_thresh_mps: float = 0.05,
    max_gap_ns: int = 250_000_000,
) -> dict[str, Any]:
    """Compute RMSE separately by provenance (exact/interpolated/fallback) and operational phase."""
    buckets: dict[str, list[float]] = {
        "exact_source_time": [],
        "valid_interpolated": [],
        "latest_fallback": [],
        "full_mission": [],
        "active_motion": [],
        "stationary": [],
        "recovery": [],
        "safe_hold": [],
        "after_termination": [],
        "all_available_combined": [],
    }
    rejection_counts: dict[str, int] = {}
    max_gap_s = 0.0
    prev_ok_s: float | None = None
    dedup_poses: list[dict[str, Any]] = []
    for p in sorted((q for q in poses if q.get("stamp_ns") is not None), key=lambda q: int(q["stamp_ns"])):
        if not dedup_poses or int(p["stamp_ns"]) > int(dedup_poses[-1]["stamp_ns"]):
            dedup_poses.append(p)
    tl_sorted = sorted((float(t), _STATE_MAP.get(str(s), "UNKNOWN")) for t, s in state_timeline)

    def _state_at(ts: float) -> str:
        cur = "UNKNOWN"
        for t, s in tl_sorted:
            if t <= ts:
                cur = s
            else:
                break
        return cur

    for r in tf_prov:
        req_s = r.get("requested_sim_s")
        if not r.get("available") or req_s is None or r.get("x") is None or r.get("y") is None:
            rejection_counts["unavailable_tf"] = rejection_counts.get("unavailable_tf", 0) + 1
            continue
        req_ns = int(round(float(req_s) * 1e9))
        ret_s = r.get("returned_sim_s")
        ret_ns = int(round(float(ret_s) * 1e9)) if ret_s is not None else None
        prov = classify_tf_provenance(req_ns, ret_ns, True, r.get("mode"))
        bp = bracketed_pose_at_ns(dedup_poses, req_ns, max_gap_ns=max_gap_ns)
        if not bp["valid"]:
            k = f"gt_{bp['reason']}"
            rejection_counts[k] = rejection_counts.get(k, 0) + 1
            continue
        err = math.hypot(float(r["x"]) - bp["x"], float(r["y"]) - bp["y"])
        if prev_ok_s is not None:
            max_gap_s = max(max_gap_s, float(req_s) - prev_ok_s)
        prev_ok_s = float(req_s)

        buckets["all_available_combined"].append(err)
        if prov in ("exact_ns", "near_exact_le_1ms"):
            buckets["exact_source_time"].append(err)
        elif prov.startswith("interpolated"):
            buckets["valid_interpolated"].append(err)
        else:
            buckets["latest_fallback"].append(err)

        in_mission = (
            (mission_start_s is None or float(req_s) >= float(mission_start_s))
            and (mission_end_s is None or float(req_s) <= float(mission_end_s))
        )
        if in_mission:
            buckets["full_mission"].append(err)
        if termination_s is not None and float(req_s) >= float(termination_s):
            buckets["after_termination"].append(err)

        st = _state_at(float(req_s))
        if st in ("RECOVERY", "INWARD_RECOVERY"):
            buckets["recovery"].append(err)
        elif st == "SAFE_HOLD":
            buckets["safe_hold"].append(err)

        # Estimate instantaneous speed from ±0.25 s bracket
        bp_p = bracketed_pose_at_ns(dedup_poses, req_ns - 250_000_000, max_gap_ns=max_gap_ns)
        bp_n = bracketed_pose_at_ns(dedup_poses, req_ns + 250_000_000, max_gap_ns=max_gap_ns)
        if bp_p["valid"] and bp_n["valid"]:
            spd = math.hypot(bp_n["x"] - bp_p["x"], bp_n["y"] - bp_p["y"]) / 0.5
            if spd >= speed_thresh_mps:
                buckets["active_motion"].append(err)
            else:
                buckets["stationary"].append(err)

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "rmse_m": None, "max_m": None, "p95_m": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(a.size),
            "rmse_m": round(float(np.sqrt(np.mean(a * a))), 4),
            "max_m": round(float(np.max(a)), 4),
            "p95_m": round(float(np.percentile(a, 95)), 4),
        }

    return {
        "families": {k: _stats(v) for k, v in buckets.items()},
        "rejection_counts": rejection_counts,
        "max_observation_gap_s": round(max_gap_s, 4),
    }


# ──────────────────────────────────────────────────────────────────────
# P1.5 — Extrinsic-aware, angle-unwrapped dual LiDAR projection
# ──────────────────────────────────────────────────────────────────────
def _rot2d(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def transform_sensor_pose_from_model(
    model_x: float,
    model_y: float,
    model_yaw: float,
    *,
    model_to_base_xyz: tuple[float, float, float] = MODEL_TO_BASE_XYZ,
    base_to_laser_xyz: tuple[float, float, float] = BASE_TO_LASER_XYZ,
    model_roll: float = 0.0,
    model_pitch: float = 0.0,
) -> tuple[float, float, float]:
    """Compute world (x, y, yaw) of `laser_link` from model pose using full 3D R(yaw,pitch,roll)."""
    cy, sy = math.cos(model_yaw), math.sin(model_yaw)
    cp, sp = math.cos(model_pitch), math.sin(model_pitch)
    cr, sr = math.cos(model_roll), math.sin(model_roll)
    R = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)
    off = np.array([
        model_to_base_xyz[0] + base_to_laser_xyz[0],
        model_to_base_xyz[1] + base_to_laser_xyz[1],
        model_to_base_xyz[2] + base_to_laser_xyz[2],
    ], dtype=np.float64)
    w_off = R @ off
    return (float(model_x + w_off[0]), float(model_y + w_off[1]), wrap_angle(model_yaw))


def reproject_scans_to_gt_extrinsic(
    est_scans: list[dict[str, Any]],
    gt_poses: list[dict[str, Any]],
    *,
    base_to_laser_xyz: tuple[float, float, float] = BASE_TO_LASER_XYZ,
    model_to_base_xyz: tuple[float, float, float] = MODEL_TO_BASE_XYZ,
    max_gap_ns: int = 250_000_000,
) -> list[dict[str, Any]]:
    """Reproject identical retained LiDAR measurements onto GT `laser_link` frame.

    Recovers local laser-frame XY from `(est_sensor_xy_yaw, returns_world_xy)` (or uses
    `returns_sensor_xy` directly when stored), then transforms via:
      T_world_laser_gt = T_world_model_gt * T_model_base * T_base_laser
    using angle-unwrapped / SLERP bracketed interpolation (never raw linear yaw!).
    """
    dedup: list[dict[str, Any]] = []
    for p in sorted((q for q in gt_poses if q.get("stamp_ns") is not None), key=lambda q: int(q["stamp_ns"])):
        if not dedup or int(p["stamp_ns"]) > int(dedup[-1]["stamp_ns"]):
            dedup.append(p)
    out: list[dict[str, Any]] = []
    for sc in est_scans:
        if not sc.get("valid") or sc.get("sensor_xy_yaw") is None:
            out.append({**sc, "valid": False, "tf_mode": "unavailable"})
            continue
        req_ns = int(round(float(sc["src_sim_s"]) * 1e9))
        bp = bracketed_pose_at_ns(dedup, req_ns, max_gap_ns=max_gap_ns)
        if not bp["valid"]:
            out.append({**sc, "valid": False, "tf_mode": "unavailable"})
            continue
        lx, ly, lyaw = transform_sensor_pose_from_model(
            bp["x"], bp["y"], bp["yaw"],
            model_to_base_xyz=model_to_base_xyz,
            base_to_laser_xyz=base_to_laser_xyz,
            model_roll=bp.get("roll") or 0.0,
            model_pitch=bp.get("pitch") or 0.0,
        )
        ex, ey, eyaw = [float(v) for v in sc["sensor_xy_yaw"]]
        pts_local = sc.get("returns_sensor_xy")
        if pts_local is None:
            pts_w = sc.get("returns_world_xy")
            if pts_w is not None and len(pts_w) > 0:
                dxy = pts_w.astype(np.float64) - np.array([ex, ey], dtype=np.float64)
                pts_local = dxy @ _rot2d(eyaw)  # inverse rotation: dxy @ R(-eyaw)^T = dxy @ R(eyaw)
            else:
                pts_local = np.zeros((0, 2), dtype=np.float32)
        if len(pts_local) > 0:
            rpts = (pts_local.astype(np.float64) @ _rot2d(lyaw).T) + np.array([lx, ly], dtype=np.float64)
            rpts = rpts.astype(np.float32)
        else:
            rpts = np.zeros((0, 2), dtype=np.float32)
        out.append({
            **sc,
            "sensor_xy_yaw": [lx, ly, lyaw],
            "returns_world_xy": rpts,
            "tf_mode": "exact" if bp["reason"] == "exact" else "interpolated",
            "valid": True,
        })
    return out


# Re-export grid projection helpers cleanly from task52_measurement so definitions stay consistent
from task52_measurement import compare_dual_lidar_projections, evaluate_projected_lidar_and_revisits  # noqa: E402,F401
