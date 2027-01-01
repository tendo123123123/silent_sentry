#!/usr/bin/env python3
"""Task 62 P1: Corrected measurement helpers (integer-ns, strict missing!=zero,
max-excursion + yaw rest check, strict gz stats parser, deterministic roles).

NEVER overwrites historical Task 17-61 artifacts!
"""
from __future__ import annotations

import bisect
import math
import re
from typing import Any

# Explicit deterministic roles (fixes Task 61 P0.8 set-slice bug!)
HIGH_ERROR_TARGETS: tuple[tuple[str, str], ...] = (
    ("J1_baseline", "gamma"),
    ("J2_baseline", "alpha"),
    ("J2_t60_a3", "alpha"),
    ("J3_baseline", "alpha"),
    ("J3_t60_a3", "alpha"),
    ("J3_t60_a3", "gamma"),
)
LOW_ERROR_CONTROLS: tuple[tuple[str, str], ...] = (
    ("J1_t60_a3", "beta"),
    ("J2_baseline", "beta"),
    ("J3_baseline", "gamma"),
    ("J3_t60_a3", "beta"),
)


def classify_target_role(session: str, robot: str) -> str:
    key = (session, robot)
    if key in HIGH_ERROR_TARGETS:
        return "high_error"
    if key in LOW_ERROR_CONTROLS:
        return "control"
    return "other"


def is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def is_strict_bool(v: Any) -> bool:
    return isinstance(v, bool)


def wrap_angle_rad(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def parse_gz_world_stats(text: str) -> dict[str, Any]:
    """Strict regex parser for `gz topic -e -t /world/<w>/stats -n 1` (fixes Task 61 P0.4!).

    Matches exact `\\bsec:\\s*(\\d+)` and `\\bnsec:\\s*(\\d+)` inside `sim_time { ... }`
    so `nsec:` can NEVER overwrite `sec:`!
    """
    m_sim = re.search(r"\bsim_time\s*\{([^}]*)\}", text)
    if not m_sim:
        return {"ok": False, "error": "missing_sim_time_block", "sim_ns": None, "iterations": None}
    blk = m_sim.group(1)
    m_sec = re.search(r"(?<![a-zA-Z_])sec:\s*(\d+)", blk)
    m_nsec = re.search(r"(?<![a-zA-Z_])nsec:\s*(\d+)", blk)
    m_iter = re.search(r"(?<![a-zA-Z_])iterations:\s*(\d+)", text)
    m_step = re.search(r"\bstep_size\s*\{([^}]*)\}", text)
    step_ns = None
    if m_step:
        ms = re.search(r"(?<![a-zA-Z_])nsec:\s*(\d+)", m_step.group(1))
        if ms:
            step_ns = int(ms.group(1))
    sec = int(m_sec.group(1)) if m_sec else 0
    nsec = int(m_nsec.group(1)) if m_nsec else 0
    if nsec >= 1_000_000_000:
        return {"ok": False, "error": f"invalid_nsec:{nsec}", "sim_ns": None, "iterations": None}
    iters = int(m_iter.group(1)) if m_iter else None
    return {
        "ok": m_iter is not None,
        "sim_sec": sec,
        "sim_nsec": nsec,
        "sim_ns": sec * 1_000_000_000 + nsec,
        "iterations": iters,
        "step_size_ns": step_ns,
    }


def classify_motion_strict(
    dp: list[dict[str, Any]],
    ds: list[int],
    t_ns: int,
    *,
    half_win_ns: int = 500_000_000,
    max_bracket_gap_ns: int = 1_500_000_000,
    move_thresh_m: float = 0.05,
) -> dict[str, Any]:
    """Classify reference observation strictly as MOVING / STATIONARY / UNKNOWN (fixes P0.6!).

    Missing or gapped neighbor brackets ALWAYS return UNKNOWN, never STATIONARY!
    """
    if not dp or not ds:
        return {"state": "UNKNOWN", "disp_m": None, "reason": "no_pose_data"}
    t0 = t_ns - half_win_ns
    t1 = t_ns + half_win_ns

    def _interp(tn: int) -> tuple[float, float] | None:
        idx = bisect.bisect_left(ds, tn)
        if idx < len(ds) and ds[idx] == tn:
            return float(dp[idx]["x"]), float(dp[idx]["y"])
        if idx == 0 or idx >= len(ds):
            return None
        tl, th = ds[idx - 1], ds[idx]
        if (th - tl) > max_bracket_gap_ns:
            return None
        a = (tn - tl) / float(th - tl)
        x = float(dp[idx - 1]["x"]) * (1.0 - a) + float(dp[idx]["x"]) * a
        y = float(dp[idx - 1]["y"]) * (1.0 - a) + float(dp[idx]["y"]) * a
        return x, y

    p0 = _interp(t0)
    p1 = _interp(t1)
    if p0 is None or p1 is None:
        return {"state": "UNKNOWN", "disp_m": None, "reason": "missing_or_gapped_bracket"}
    disp = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    return {"state": "MOVING" if disp > move_thresh_m else "STATIONARY", "disp_m": disp, "reason": "ok"}


def evaluate_physical_rest_strict(
    dp: list[dict[str, Any]],
    ds: list[int],
    stop_req_ns: int,
    wheel_hist: list[Any],
    *,
    max_pos_excursion_m: float = 0.05,
    max_yaw_excursion_rad: float = 0.05,
    max_wheel_rad_s: float = 0.05,
    min_sustained_ns: int = 500_000_000,
    min_wheel_samples: int = 3,
    max_sample_gap_ns: int = 1_500_000_000,
    braking_grace_ns: int = 3_000_000_000,
) -> dict[str, Any]:
    """Task 62 P2: Full-trajectory rest check (fixes P0.2 excursion-and-return & CE6/CE7!).

    Checks:
      - Chassis MAX EXCURSION (not endpoint-only drift!) across the entire post-rest interval.
      - Chassis MAX YAW EXCURSION (wrapped angle!) across the entire post-rest interval.
      - Minimum sample count & sustained duration (>= min_sustained_ns, >= min_wheel_samples).
      - Timestamp continuity (gaps > max_sample_gap_ns -> INSUFFICIENT_EVIDENCE / RECORDING_TRUNCATED).
      - Distinguishes VERIFIED_REST, OBSERVED_BRAKING_THEN_REST, PERSISTENT_MOTION_OBSERVED,
        INSUFFICIENT_EVIDENCE, TIMESTAMP_INCONSISTENCY, RECORDING_TRUNCATED.
    """
    if not dp or not ds:
        return {"verified": False, "classification": "INSUFFICIENT_EVIDENCE", "reason": "no_pose_data"}
    # Parse wheel_hist strictly in integer-ns
    w_rows: list[tuple[int, float]] = []
    prev_wt = -1
    w_rev = False
    for row in wheel_hist or []:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        if not (is_finite_num(row[0]) and is_finite_num(row[1])):
            continue
        wt = int(round(float(row[0]) * 1e9))
        if prev_wt >= 0 and wt < prev_wt:
            w_rev = True
        prev_wt = wt
        w_rows.append((wt, abs(float(row[1]))))
    if w_rev:
        return {"verified": False, "classification": "TIMESTAMP_INCONSISTENCY", "reason": "reversed_wheel_timestamps"}
    if not w_rows:
        return {"verified": False, "classification": "INSUFFICIENT_EVIDENCE", "reason": "missing_wheel_telemetry"}

    w_post = [(t, v) for t, v in w_rows if t >= stop_req_ns]
    p_post = [(s, p) for s, p in zip(ds, dp) if s >= stop_req_ns]
    if len(w_post) < min_wheel_samples:
        return {
            "verified": False, "classification": "INSUFFICIENT_EVIDENCE",
            "reason": f"insufficient_post_stop_wheel_samples:{len(w_post)}",
            "post_wheel_samples": len(w_post),
        }
    if len(p_post) < 2:
        return {"verified": False, "classification": "INSUFFICIENT_EVIDENCE", "reason": "insufficient_post_stop_poses"}

    # Require explicit valid yaw evidence on post-stop poses when evaluating angular stationarity!
    if any(not is_finite_num(p.get("yaw")) for _, p in p_post):
        return {
            "verified": False, "classification": "INSUFFICIENT_EVIDENCE",
            "reason": "missing_yaw_evidence", "rest_phase": "INSUFFICIENT_OVERLAPPING_EVIDENCE",
            "post_wheel_samples": len(w_post),
        }

    # Require nonempty temporal overlap between post-stop chassis poses and wheel samples!
    ov_lo = max(w_post[0][0], p_post[0][0])
    ov_hi = min(w_post[-1][0], p_post[-1][0])
    if ov_hi < ov_lo or (ov_hi - ov_lo) < min_sustained_ns:
        return {
            "verified": False, "classification": "INSUFFICIENT_EVIDENCE",
            "reason": f"no_overlapping_chassis_wheel_evidence:ov_s={max(0, ov_hi-ov_lo)*1e-9:.3f}",
            "rest_phase": "INSUFFICIENT_OVERLAPPING_EVIDENCE",
            "post_wheel_samples": len(w_post),
        }

    # Check immediate rest vs braking-then-rest on continuous initial post-stop segment
    def _check_window(t0: int, t1: int) -> dict[str, Any]:
        ws = [(t, v) for t, v in w_post if t0 <= t <= t1]
        ps = [(s, p) for s, p in p_post if t0 <= s <= t1]
        if len(ws) < min_wheel_samples or len(ps) < 2:
            return {"ok": False, "why": "insufficient_samples", "max_exc_m": None, "net_disp_m": None, "max_yaw_rad": None, "max_w": None, "max_gap_s": None}
        # Task 65 P2: validate contiguous duration INDEPENDENTLY for BOTH pose AND wheel streams,
        # and require jointly overlapping supported span >= min_sustained_ns!
        if (ws[-1][0] - ws[0][0]) < min_sustained_ns:
            return {"ok": False, "why": "wheel_duration_too_short", "max_exc_m": None, "net_disp_m": None, "max_yaw_rad": None, "max_w": None, "max_gap_s": None}
        if (ps[-1][0] - ps[0][0]) < min_sustained_ns:
            return {"ok": False, "why": "pose_duration_too_short", "max_exc_m": None, "net_disp_m": None, "max_yaw_rad": None, "max_w": None, "max_gap_s": None}
        ov_s = min(ws[-1][0], ps[-1][0]) - max(ws[0][0], ps[0][0])
        if ov_s < min_sustained_ns:
            return {"ok": False, "why": "joint_overlap_too_short", "max_exc_m": None, "net_disp_m": None, "max_yaw_rad": None, "max_w": None, "max_gap_s": None}
        w_gap = max((ws[i][0] - ws[i - 1][0] for i in range(1, len(ws))), default=0)
        p_gap = max((ps[i][0] - ps[i - 1][0] for i in range(1, len(ps))), default=0)
        max_gap_ns = max(w_gap, p_gap)
        x0, y0 = float(ps[0][1]["x"]), float(ps[0][1]["y"])
        yaw0 = float(ps[0][1]["yaw"])
        max_exc = max(math.hypot(float(p["x"]) - x0, float(p["y"]) - y0) for _, p in ps)
        net_d = math.hypot(float(ps[-1][1]["x"]) - x0, float(ps[-1][1]["y"]) - y0)
        max_yaw = max(abs(wrap_angle_rad(float(p["yaw"]) - yaw0)) for _, p in ps)
        max_w = max(v for _, v in ws)
        if max_gap_ns > max_sample_gap_ns:
            return {"ok": False, "why": "recording_gap", "max_exc_m": round(max_exc, 6), "net_disp_m": round(net_d, 6), "max_yaw_rad": round(max_yaw, 6), "max_w": round(max_w, 6), "max_gap_s": round(max_gap_ns * 1e-9, 4)}
        ok = (max_exc <= max_pos_excursion_m) and (max_yaw <= max_yaw_excursion_rad) and (max_w <= max_wheel_rad_s)
        why = "ok" if ok else ("yaw_motion" if max_yaw > max_yaw_excursion_rad else ("pos_excursion" if max_exc > max_pos_excursion_m else "wheel_motion"))
        return {"ok": ok, "why": why, "max_exc_m": round(max_exc, 6), "net_disp_m": round(net_d, 6), "max_yaw_rad": round(max_yaw, 6), "max_w": round(max_w, 6), "max_gap_s": round(max_gap_ns * 1e-9, 4)}

    # Helper to find contiguous pose segment end starting at or after t_lo
    def _contig_end_pose(t_lo: int) -> tuple[int, int] | None:
        ps = [s for s, _ in p_post if s >= t_lo]
        if not ps:
            return None
        p_end = ps[0]
        for i in range(1, len(ps)):
            if (ps[i] - ps[i - 1]) > max_sample_gap_ns:
                break
            p_end = ps[i]
        return ps[0], p_end

    # Helper to verify continued stationarity across the ENTIRE remaining jointly supported post-rest record!
    def _check_continued(rest_t0: int) -> tuple[str, str]:
        p_rem = [(s, p) for s, p in p_post if s >= rest_t0]
        w_rem = [(t, v) for t, v in w_post if t >= rest_t0]
        if len(p_rem) < 2 or len(w_rem) < min_wheel_samples:
            return "LATER_TELEMETRY_UNAVAILABLE", "insufficient_later_samples"
        # First preserve any actually observed later movement!
        x0, y0, yaw0 = float(p_rem[0][1]["x"]), float(p_rem[0][1]["y"]), float(p_rem[0][1]["yaw"])
        max_exc = max(math.hypot(float(p["x"]) - x0, float(p["y"]) - y0) for _, p in p_rem)
        max_yaw = max(abs(wrap_angle_rad(float(p["yaw"]) - yaw0)) for _, p in p_rem)
        if max_yaw > max_yaw_excursion_rad:
            return "LATER_MOVEMENT_OBSERVED", f"late_yaw_excursion:{max_yaw:.4f}rad"
        if max_exc > max_pos_excursion_m:
            return "LATER_MOVEMENT_OBSERVED", f"late_pos_excursion:{max_exc:.4f}m"
        if any(v > max_wheel_rad_s for _, v in w_rem):
            return "LATER_MOVEMENT_OBSERVED", "late_wheel_motion"
        # Next check contiguous coverage in BOTH streams through the full post-stop observation horizon!
        max_p_gap = max((p_rem[i][0] - p_rem[i - 1][0] for i in range(1, len(p_rem))), default=0)
        max_w_gap = max((w_rem[i][0] - w_rem[i - 1][0] for i in range(1, len(w_rem))), default=0)
        if max_p_gap > max_sample_gap_ns:
            return "LATER_TELEMETRY_UNAVAILABLE", f"pose_gap:{max_p_gap*1e-9:.3f}s"
        if max_w_gap > max_sample_gap_ns:
            return "LATER_TELEMETRY_UNAVAILABLE", f"wheel_gap:{max_w_gap*1e-9:.3f}s"
        horizon_end = max(p_post[-1][0], w_post[-1][0])
        if (horizon_end - p_rem[-1][0]) > max_sample_gap_ns:
            return "LATER_TELEMETRY_UNAVAILABLE", f"pose_ends_early:{(horizon_end - p_rem[-1][0])*1e-9:.3f}s"
        if (horizon_end - w_rem[-1][0]) > max_sample_gap_ns:
            return "LATER_TELEMETRY_UNAVAILABLE", f"wheel_ends_early:{(horizon_end - w_rem[-1][0])*1e-9:.3f}s"
        if (p_rem[0][0] - rest_t0) > max_sample_gap_ns or (w_rem[0][0] - rest_t0) > max_sample_gap_ns:
            return "LATER_TELEMETRY_UNAVAILABLE", "initial_gap_after_rest_t0"
        return "CONTINUED_STATIONARITY_VERIFIED", "ok"

    # Find continuous contiguous post-stop wheel segment starting at w_post[0]
    seg_end = w_post[0][0]
    had_truncation = False
    for i in range(1, len(w_post)):
        if (w_post[i][0] - w_post[i - 1][0]) > max_sample_gap_ns:
            had_truncation = True
            break
        seg_end = w_post[i][0]

    # Jointly supported start time (NEVER backdate before supporting observations exist!)
    joint_start_ns = max(stop_req_ns, w_post[0][0], p_post[0][0])
    start_unobserved_gap = (joint_start_ns - stop_req_ns) > max_sample_gap_ns
    p_seg0 = _contig_end_pose(joint_start_ns)
    joint_seg_end = min(seg_end, p_seg0[1]) if p_seg0 else seg_end

    # 1. Check immediate sustained rest from joint_start_ns over the jointly contiguous segment
    w_imm = _check_window(joint_start_ns, min(joint_seg_end, joint_start_ns + 5_000_000_000))
    if w_imm["ok"]:
        cont_state, cont_why = _check_continued(joint_start_ns)
        if cont_state == "LATER_MOVEMENT_OBSERVED":
            return {
                "verified": False, "classification": "PERSISTENT_MOTION_OBSERVED", "reason": cont_why,
                "rest_phase": cont_state, "earliest_rest_sim_s": round(joint_start_ns * 1e-9, 4),
                "post_wheel_samples": len(w_post), "contiguous_end_s": round(joint_seg_end * 1e-9, 4),
                "had_later_wheel_gap": had_truncation, "start_gap_s": round((joint_start_ns - stop_req_ns) * 1e-9, 4), **w_imm,
            }
        # Never claim CONTINUED_STATIONARITY_VERIFIED when initial evidence started late after an unobserved gap
        final_phase = "LATER_TELEMETRY_UNAVAILABLE" if (had_truncation or start_unobserved_gap or cont_state != "CONTINUED_STATIONARITY_VERIFIED") else cont_state
        # Task 65 P2: Do NOT label missing initial telemetry as OBSERVED_BRAKING_THEN_REST!
        cls = "VERIFIED_REST" if not start_unobserved_gap else "REST_AFTER_MISSING_INITIAL_TELEMETRY"
        return {
            "verified": True, "classification": cls,
            "reason": "ok" if not start_unobserved_gap else f"rest_observed_after_unobserved_gap:{(joint_start_ns - stop_req_ns)*1e-9:.3f}s",
            "rest_phase": final_phase,
            "earliest_rest_sim_s": round(joint_start_ns * 1e-9, 4),
            "post_wheel_samples": len(w_post), "contiguous_end_s": round(joint_seg_end * 1e-9, 4),
            "had_later_wheel_gap": had_truncation, "start_gap_s": round((joint_start_ns - stop_req_ns) * 1e-9, 4),
            "continued_reason": cont_why, **w_imm,
        }

    # 2. Check for braking transient -> sustained rest within braking_grace_ns on the contiguous segment
    saw_braking_motion = any(v > max_wheel_rad_s for t, v in w_post if t <= seg_end and t <= stop_req_ns + braking_grace_ns)
    rest_start = None
    for t, v in w_post:
        if t > seg_end or t > stop_req_ns + braking_grace_ns:
            break
        if v <= max_wheel_rad_s:
            if rest_start is None:
                rest_start = t
        else:
            rest_start = None
    if rest_start is not None:
        rest_start = max(rest_start, p_post[0][0])
    if rest_start is not None and (seg_end - rest_start) >= min_sustained_ns:
        p_seg_br = _contig_end_pose(rest_start)
        br_end = min(seg_end, p_seg_br[1]) if p_seg_br else seg_end
        if (br_end - rest_start) >= min_sustained_ns:
            w_br = _check_window(rest_start, min(br_end, rest_start + 5_000_000_000))
            if w_br["ok"]:
                cont_state, cont_why = _check_continued(rest_start)
                if cont_state == "LATER_MOVEMENT_OBSERVED":
                    return {
                        "verified": False, "classification": "PERSISTENT_MOTION_OBSERVED", "reason": cont_why,
                        "rest_phase": cont_state, "earliest_rest_sim_s": round(rest_start * 1e-9, 4),
                        "post_wheel_samples": len(w_post), "contiguous_end_s": round(br_end * 1e-9, 4),
                        "had_later_wheel_gap": had_truncation, **w_br,
                    }
                cls_br = "OBSERVED_BRAKING_THEN_REST" if saw_braking_motion else "REST_AFTER_MISSING_INITIAL_TELEMETRY"
                return {
                    "verified": True, "classification": cls_br,
                    "reason": "ok_after_braking" if saw_braking_motion else "rest_observed_without_braking_evidence",
                    "rest_phase": "LATER_TELEMETRY_UNAVAILABLE" if had_truncation else cont_state,
                    "earliest_rest_sim_s": round(rest_start * 1e-9, 4),
                    "post_wheel_samples": len(w_post), "contiguous_end_s": round(br_end * 1e-9, 4),
                    "had_later_wheel_gap": had_truncation, "continued_reason": cont_why, **w_br,
                }
            # If failed strictly on yaw/pos/wheel excursion inside contiguous window:
            if w_br["why"] in ("yaw_motion", "pos_excursion", "wheel_motion"):
                return {
                    "verified": False, "classification": "PERSISTENT_MOTION_OBSERVED", "reason": w_br["why"],
                    "earliest_rest_sim_s": None, "post_wheel_samples": len(w_post),
                    "contiguous_end_s": round(br_end * 1e-9, 4), "had_later_wheel_gap": had_truncation, **w_br,
                }

    if w_imm["why"] in ("yaw_motion", "pos_excursion", "wheel_motion"):
        return {
            "verified": False, "classification": "PERSISTENT_MOTION_OBSERVED", "reason": w_imm["why"],
            "earliest_rest_sim_s": None, "post_wheel_samples": len(w_post),
            "contiguous_end_s": round(seg_end * 1e-9, 4), "had_later_wheel_gap": had_truncation, **w_imm,
        }
    return {
        "verified": False,
        "classification": "RECORDING_TRUNCATED" if had_truncation or (seg_end - stop_req_ns) < min_sustained_ns else "INSUFFICIENT_EVIDENCE",
        "reason": w_imm["why"], "rest_phase": "INSUFFICIENT_OVERLAPPING_EVIDENCE",
        "earliest_rest_sim_s": None,
        "post_wheel_samples": len(w_post), "contiguous_end_s": round(seg_end * 1e-9, 4),
        "had_later_wheel_gap": had_truncation, **w_imm,
    }
