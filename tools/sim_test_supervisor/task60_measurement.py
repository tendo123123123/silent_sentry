#!/usr/bin/env python3
"""Task 60 P1: Measurement v5 — strict integer-ns, interpolated-endpoint,
window-clipped, explicit-missing-telemetry measurement contract.

Preserves all historical Task 57-59 measurement modules untouched.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def is_strict_bool(v: Any) -> bool:
    return type(v) is bool


def is_finite_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def classify_counter_value(raw: Any, *, diag_available: bool) -> dict[str, Any]:
    """Never silently coerce missing diagnostic counters to 0."""
    if not diag_available:
        return {"value": None, "status": "MISSING_TELEMETRY"}
    if raw is None:
        return {"value": None, "status": "INCOMPLETE_DIAG"}
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        return {"value": None, "status": "UNKNOWN_COUNTER"}
    iv = int(raw)
    return {"value": iv, "status": "VERIFIED_ZERO" if iv == 0 else "VERIFIED_NONZERO"}


def dedup_pose_records_ns(poses: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int]]:
    valid = []
    for p in poses:
        sn = p.get("stamp_ns")
        x, y = p.get("x"), p.get("y")
        if isinstance(sn, bool) or sn is None or not (is_finite_num(x) and is_finite_num(y)):
            continue
        valid.append((int(sn), p))
    valid.sort(key=lambda t: t[0])
    dp: list[dict[str, Any]] = []
    ds: list[int] = []
    for sn, p in valid:
        if not ds or sn > ds[-1]:
            dp.append(p)
            ds.append(sn)
    return dp, ds


def bracketed_pose_ns(
    dp: list[dict[str, Any]], ds: list[int], target_ns: int, *, max_gap_ns: int = 500_000_000
) -> dict[str, Any]:
    """Exact integer-nanosecond linear interpolation within max_gap_ns (0.5 s)."""
    import bisect

    if not dp or not ds:
        return {"valid": False, "reason": "empty_pose"}
    idx = bisect.bisect_left(ds, target_ns)
    if idx < len(ds) and ds[idx] == target_ns:
        p = dp[idx]
        return {"valid": True, "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0)), "mode": "exact", "gap_ns": 0}
    if idx == 0 or idx >= len(ds):
        return {"valid": False, "reason": "out_of_range"}
    t0, t1 = ds[idx - 1], ds[idx]
    gap = t1 - t0
    if gap <= 0 or gap > max_gap_ns:
        return {"valid": False, "reason": "gap_too_large", "gap_ns": gap}
    alpha = (target_ns - t0) / gap
    p0, p1 = dp[idx - 1], dp[idx]
    y0, y1 = float(p0.get("yaw", 0.0)), float(p1.get("yaw", 0.0))
    dyaw = math.atan2(math.sin(y1 - y0), math.cos(y1 - y0))
    return {
        "valid": True,
        "x": float(p0["x"]) + alpha * (float(p1["x"]) - float(p0["x"])),
        "y": float(p0["y"]) + alpha * (float(p1["y"]) - float(p0["y"])),
        "yaw": y0 + alpha * dyaw,
        "mode": "interpolated",
        "gap_ns": gap,
    }


def min_and_end_phys_err_ns(
    dp: list[dict[str, Any]], ds: list[int], t0_ns: int, t1_ns: int, gx: float, gy: float
) -> dict[str, Any]:
    """Recompute closest & terminal physical error INCLUDING both interpolated endpoints!

    Guarantees min_phys_err_m <= end_phys_err_m within floating-point precision
    (fixes Task 59 P0.6 where 79/152 published min_phys_err_m exceeded end_phys_err_m).
    """
    if not (is_finite_num(gx) and is_finite_num(gy)) or t1_ns < t0_ns:
        return {"valid": False, "min_phys_err_m": None, "end_phys_err_m": None, "n_samples": 0}
    bp0 = bracketed_pose_ns(dp, ds, t0_ns)
    bp1 = bracketed_pose_ns(dp, ds, t1_ns)
    if not bp1["valid"]:
        return {"valid": False, "min_phys_err_m": None, "end_phys_err_m": None, "n_samples": 0}
    dists: list[float] = []
    if bp0["valid"]:
        dists.append(math.hypot(gx - bp0["x"], gy - bp0["y"]))
    end_err = math.hypot(gx - bp1["x"], gy - bp1["y"])
    dists.append(end_err)
    import bisect
    lo = bisect.bisect_left(ds, t0_ns)
    hi = bisect.bisect_right(ds, t1_ns)
    for i in range(lo, hi):
        p = dp[i]
        dists.append(math.hypot(gx - float(p["x"]), gy - float(p["y"])))
    return {
        "valid": True,
        "min_phys_err_m": round(min(dists), 6),
        "end_phys_err_m": round(end_err, 6),
        "n_samples": len(dists),
        "endpoints_included": True,
    }


def clip_scans_to_window_ns(scans: list[dict[str, Any]], ws_ns: int, we_ns: int) -> list[dict[str, Any]]:
    """Clip LiDAR scans strictly to integer-ns operational window [ws_ns, we_ns]."""
    out = []
    for s in scans:
        st_ns = s.get("stamp_ns")
        if st_ns is None:
            st_s = s.get("src_sim_s")
            if st_s is None or not is_finite_num(st_s):
                continue
            st_ns = int(round(float(st_s) * 1e9))
        if ws_ns <= int(st_ns) <= we_ns:
            out.append(s)
    return out


def split_action_windows(
    actions: list[dict[str, Any]], ws_s: float, we_s: float
) -> dict[str, list[dict[str, Any]]]:
    """Explicitly separate dispatch-window vs terminal-result-window actions."""
    disp_in, res_in, both_in, outside = [], [], [], []
    for a in actions:
        td = a.get("dispatch_sim_s")
        tr = a.get("result_sim_s")
        d_ok = is_finite_num(td) and ws_s <= float(td) <= we_s
        r_ok = is_finite_num(tr) and ws_s <= float(tr) <= we_s
        if d_ok:
            disp_in.append(a)
        if r_ok:
            res_in.append(a)
        if d_ok and r_ok:
            both_in.append(a)
        if not d_ok and not r_ok:
            outside.append(a)
    return {
        "dispatch_in_window": disp_in,
        "result_in_window": res_in,
        "both_in_window": both_in,
        "outside_window": outside,
    }


def compute_safe_hold_breakdown(
    timeline: list[tuple[float, str]] | list[list[Any]], ws_s: float, we_s: float
) -> dict[str, Any]:
    """Distinguish entries, zero-duration transitions, clipped duration, and terminal hold."""
    pts = sorted([(float(t), str(s)) for t, s in timeline], key=lambda x: x[0])
    entries_total = sum(1 for _, s in pts if s == "SAFE_HOLD")
    entries_in_win = sum(1 for t, s in pts if s == "SAFE_HOLD" and ws_s <= t <= we_s)
    entries_after_we = sum(1 for t, s in pts if s == "SAFE_HOLD" and t > we_s)
    dur_in_win = 0.0
    zero_dur_transitions = 0
    for i, (t, s) in enumerate(pts):
        if s != "SAFE_HOLD":
            continue
        t_next = pts[i + 1][0] if i + 1 < len(pts) else we_s
        if t_next <= t:
            zero_dur_transitions += 1
            continue
        a = max(t, ws_s)
        b = min(t_next, we_s)
        if b > a:
            dur_in_win += (b - a)
    state_at_we = None
    for t, s in pts:
        if t <= we_s:
            state_at_we = s
        else:
            break
    return {
        "entries_total": entries_total,
        "entries_in_window": entries_in_win,
        "entries_after_window_end": entries_after_we,
        "zero_duration_transitions": zero_dur_transitions,
        "duration_in_window_s": round(dur_in_win, 4),
        "terminal_hold_at_window_end": (state_at_we == "SAFE_HOLD"),
        "state_at_window_end": state_at_we,
    }


def validate_npz_sensor_archive(npz_path) -> dict[str, Any]:
    """Strict integrity verification for LiDAR NPZ archives (fixes Task 59 P0.16)."""
    errs: list[str] = []
    if not npz_path.exists():
        return {"ok": False, "errors": ["missing_npz"], "n_scans": 0}
    if npz_path.stat().st_size == 0:
        return {"ok": False, "errors": ["zero_byte_npz"], "n_scans": 0}
    try:
        z = np.load(npz_path, allow_pickle=False)
    except Exception as exc:
        return {"ok": False, "errors": [f"corrupt_npz:{exc}"], "n_scans": 0}
    req = ("returns_xy", "offsets", "stamps", "sensor_xy_yaw", "tf_modes", "valid")
    for k in req:
        if k not in z.files:
            errs.append(f"missing_key:{k}")
    if errs:
        return {"ok": False, "errors": errs, "n_scans": 0}
    rxy, offs, stamps, poses, modes, valids = z["returns_xy"], z["offsets"], z["stamps"], z["sensor_xy_yaw"], z["tf_modes"], z["valid"]
    n = int(len(stamps))
    if n == 0:
        errs.append("empty_stamps")
    if rxy.ndim != 2 or rxy.shape[1] != 2:
        errs.append(f"bad_returns_xy_shape:{rxy.shape}")
    if offs.ndim != 1 or len(offs) != n + 1:
        errs.append(f"bad_offsets_len:{len(offs)}!=n+1({n+1})")
    elif n > 0:
        if int(offs[0]) != 0 or int(offs[-1]) != int(len(rxy)):
            errs.append("offsets_bounds_mismatch")
        if np.any(np.diff(offs) < 0):
            errs.append("offsets_non_monotonic")
    if poses.ndim != 2 or poses.shape != (n, 3):
        errs.append(f"bad_poses_shape:{poses.shape}")
    if len(modes) != n:
        errs.append(f"bad_modes_len:{len(modes)}!={n}")
    if len(valids) != n:
        errs.append(f"bad_valid_len:{len(valids)}!={n}")
    if n > 0 and not np.all(np.isfinite(stamps)):
        errs.append("nonfinite_stamps")
    if n > 0 and np.any(np.diff(stamps) < 0):
        errs.append("stamps_non_monotonic")
    if n > 0 and np.sum(valids.astype(bool)) == 0:
        errs.append("zero_valid_scans")
    return {"ok": len(errs) == 0, "errors": errs, "n_scans": n, "n_returns": int(len(rxy))}


def verify_physical_stop_from_raw(
    dp: list[dict[str, Any]], ds: list[int], stop_req_ns: int, wheel_hist: list[Any],
    *, settle_ns: int = 10_000_000_000, max_pos_drift_m: float = 0.05, max_wheel_rad_s: float = 0.05
) -> dict[str, Any]:
    """Independently recompute physical chassis + wheel rest after stop request."""
    if not dp or not ds:
        return {"verified": False, "reason": "missing_pose_evidence"}
    if not wheel_hist:
        return {"verified": False, "reason": "missing_wheel_evidence"}
    end_ns = ds[-1]
    if end_ns < stop_req_ns:
        return {"verified": False, "reason": "pose_ends_before_stop_request"}
    # Use the overlapping post-stop interval where BOTH pose and wheel telemetry exist.
    w_times = [float(x[0]) for x in wheel_hist if len(x) >= 2 and is_finite_num(x[0]) and is_finite_num(x[1])]
    if not w_times:
        return {"verified": False, "reason": "missing_wheel_evidence"}
    w_end_ns = int(round(max(w_times) * 1e9))
    t_hi = min(end_ns, w_end_ns, stop_req_ns + settle_ns)
    if t_hi - stop_req_ns < 500_000_000:
        return {"verified": False, "reason": "missing_post_stop_wheel_samples"}
    t_lo = max(stop_req_ns, t_hi - 2_000_000_000)
    tail_p = [p for p, s in zip(dp, ds) if t_lo <= s <= t_hi]
    if len(tail_p) < 2:
        return {"verified": False, "reason": "insufficient_post_stop_poses"}
    disp = max(math.hypot(float(p["x"]) - float(tail_p[0]["x"]), float(p["y"]) - float(tail_p[0]["y"])) for p in tail_p)
    t_lo_s, t_hi_s = t_lo * 1e-9, t_hi * 1e-9
    tail_w = [abs(float(x[1])) for x in wheel_hist if len(x) >= 2 and is_finite_num(x[0]) and is_finite_num(x[1]) and t_lo_s <= float(x[0]) <= t_hi_s]
    if not tail_w:
        return {"verified": False, "reason": "missing_post_stop_wheel_samples"}
    mx_w = max(tail_w)
    ok = (disp <= max_pos_drift_m) and (mx_w <= max_wheel_rad_s)
    return {
        "verified": ok,
        "reason": "ok" if ok else "residual_motion_after_stop",
        "chassis_drift_m": round(disp, 5),
        "max_wheel_rad_s": round(mx_w, 5),
    }


def compute_inter_robot_min_clearance(
    poses_by_bot: dict[str, tuple[list[dict[str, Any]], list[int]]],
    ws_ns: int, we_ns: int, *, step_ns: int = 500_000_000, robot_radius_m: float = 0.78
) -> dict[str, Any]:
    bots = sorted(poses_by_bot.keys())
    if len(bots) < 2:
        return {"available": False, "min_center_dist_m": None, "min_footprint_clearance_m": None, "n_epochs": 0}
    min_c = math.inf
    n_ep = 0
    for t_ns in range(ws_ns, we_ns + 1, step_ns):
        coords = {}
        ok = True
        for b in bots:
            dp, ds = poses_by_bot[b]
            bp = bracketed_pose_ns(dp, ds, t_ns)
            if not bp["valid"]:
                ok = False
                break
            coords[b] = (bp["x"], bp["y"])
        if not ok:
            continue
        n_ep += 1
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                ax, ay = coords[bots[i]]
                bx, by = coords[bots[j]]
                min_c = min(min_c, math.hypot(ax - bx, ay - by))
    if not math.isfinite(min_c):
        return {"available": False, "min_center_dist_m": None, "min_footprint_clearance_m": None, "n_epochs": 0}
    return {
        "available": True,
        "min_center_dist_m": round(min_c, 4),
        "min_footprint_clearance_m": round(min_c - 2.0 * robot_radius_m, 4),
        "n_epochs": n_ep,
    }
