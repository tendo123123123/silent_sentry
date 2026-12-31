"""Task 45 P1: Causal event accounting, earliest causal stop verification,
and TF acquisition-time provenance tracking.

Strictly avoids substituting request timestamps for completion timestamps,
fabricating absent observations, or mislabeling estimated threshold crossings
as internal Nav2 goal-checker decisions.
"""

from __future__ import annotations

import math
from typing import Any

from nav_supervisor import verify_sustained_stop


def find_earliest_causal_verified_stop(
    wheel_mag_hist: list[tuple[float, float]],
    gt_ch: list[tuple[float, float, float, float]],
    t_stop_req: float,
    *,
    wheel_complete_hist: list[tuple[float, dict[str, float]]] | None = None,
    chassis_stamp_source: str = "gz_source_stamp",
    min_eval_delay_s: float = 0.0,
) -> dict[str, Any]:
    """Return the earliest causal `t_eval > t_stop_req` where `verify_sustained_stop` passes.

    Never returns `t_stop_req` as the verification timestamp. Returns `verified_stop_sim_s=None`
    if sustained stop is never verified within the recorded window.
    """
    candidates = sorted({
        float(s[0]) for s in gt_ch if float(s[0]) >= float(t_stop_req) + max(0.05, min_eval_delay_s)
    })
    last_res: dict[str, Any] = {
        "verified_stopped": False,
        "reason": "insufficient_post_stop_samples",
        "wheel_verified": False,
        "chassis_verified": False,
    }
    for t_ev in candidates:
        wm_c = [x for x in wheel_mag_hist if float(x[0]) <= t_ev]
        wc_c = [x for x in wheel_complete_hist if float(x[0]) <= t_ev] if wheel_complete_hist is not None else None
        gt_c = [x for x in gt_ch if float(x[0]) <= t_ev]
        res = verify_sustained_stop(
            wm_c,
            gt_c,
            t_stop_req,
            eval_t=t_ev,
            wheel_complete_hist=wc_c,
            chassis_stamp_source=chassis_stamp_source,
        )
        last_res = res
        if res.get("verified_stopped"):
            out = dict(res)
            out["stop_request_sim_s"] = round(float(t_stop_req), 4)
            out["verified_stop_sim_s"] = round(float(t_ev), 4)
            out["stop_verify_latency_s"] = round(float(t_ev - float(t_stop_req)), 4)
            return out
    out = dict(last_res)
    out["stop_request_sim_s"] = round(float(t_stop_req), 4)
    out["verified_stop_sim_s"] = None
    out["stop_verify_latency_s"] = None
    return out


def _find_first_crossing(seq: list[tuple[float, float]], thr: float) -> float | None:
    for t, d in seq:
        if d <= thr:
            return round(float(t), 4)
    return None


def _find_exit_after_entry(seq: list[tuple[float, float]], entry_t: float | None, thr: float) -> float | None:
    if entry_t is None:
        return None
    for t, d in seq:
        if t > entry_t and d > thr:
            return round(float(t), 4)
    return None


def _find_sustained_rest_start(
    p_all: list[dict[str, Any]],
    t_after: float,
    *,
    speed_thr_mps: float = 0.02,
    min_hold_s: float = 0.5,
) -> float | None:
    """Return earliest timestamp `>= t_after` starting a contiguous low-speed rest span."""
    pts = [p for p in p_all if p.get("src_sim_s") is not None and float(p["src_sim_s"]) >= t_after]
    if len(pts) < 3:
        return None
    speeds: list[tuple[float, float]] = []
    for i in range(1, len(pts)):
        t0, t1 = float(pts[i - 1]["src_sim_s"]), float(pts[i]["src_sim_s"])
        dt = t1 - t0
        if dt <= 1e-4:
            continue
        spd = math.hypot(float(pts[i]["x"]) - float(pts[i - 1]["x"]), float(pts[i]["y"]) - float(pts[i - 1]["y"])) / dt
        speeds.append((t1, spd))
    hold_start: float | None = None
    for t, spd in speeds:
        if spd <= speed_thr_mps:
            if hold_start is None:
                hold_start = t
            if (t - hold_start) >= min_hold_s:
                return round(hold_start, 4)
        else:
            hold_start = None
    return None


def compute_causal_goal_timeline(
    *,
    goal_xy: tuple[float, float],
    t_generated: float | None,
    t_dispatched: float | None,
    t_accepted: float | None,
    t_terminal: float | None,
    t_stop_req: float | None,
    p_all: list[dict[str, Any]],
    est_hist: list[list[float]],
    cmd_hist: list[list[float]],
    verified_stop_sim_s: float | None,
) -> dict[str, Any]:
    """Compute strictly causal 14-event goal-passage and stop timeline.

    - Action-window closest approach is bounded to `[t_dispatched, t_terminal]`.
    - Full-lifecycle closest approach is reported separately.
    - Threshold exits are only reported if they occur strictly after entry.
    - First zero command and sustained physical rest are evaluated `>= t_stop_req`.
    - `verified_stop_sim_s` must never be fabricated or backdated to `t_stop_req`.
    """
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    valid_poses = [p for p in p_all if p.get("src_sim_s") is not None]
    final_obs_t = round(max((float(p["src_sim_s"]) for p in valid_poses), default=0.0), 4) if valid_poses else None

    full_dists = [
        (float(p["src_sim_s"]), math.hypot(float(p["x"]) - gx, float(p["y"]) - gy))
        for p in valid_poses
    ]
    act_dists = [
        (t, d) for t, d in full_dists
        if (t_dispatched is None or t >= float(t_dispatched)) and (t_terminal is None or t <= float(t_terminal))
    ]
    est_dists = [
        (float(e[0]), math.hypot(float(e[1]) - gx, float(e[2]) - gy))
        for e in est_hist
        if (t_dispatched is None or float(e[0]) >= float(t_dispatched))
        and (t_terminal is None or float(e[0]) <= float(t_terminal))
    ]

    p2_in = _find_first_crossing(act_dists, 2.0)
    p1_in = _find_first_crossing(act_dists, 1.0)
    p2_out = _find_exit_after_entry(full_dists, p2_in, 2.0)
    p1_out = _find_exit_after_entry(full_dists, p1_in, 1.0)

    act_closest = min(act_dists, key=lambda x: x[1], default=None)
    lc_closest = min(full_dists, key=lambda x: x[1], default=None)
    est_2m_cross = _find_first_crossing(est_dists, 2.0)

    t_ref_stop = float(t_stop_req) if t_stop_req is not None else (float(t_terminal) if t_terminal is not None else None)
    first_zero_cmd = None
    sustained_rest_start = None
    if t_ref_stop is not None:
        zc = next(
            (c for c in cmd_hist if float(c[0]) >= t_ref_stop and abs(float(c[1])) < 1e-3 and abs(float(c[2])) < 1e-3),
            None,
        )
        first_zero_cmd = round(float(zc[0]), 4) if zc is not None else None
        sustained_rest_start = _find_sustained_rest_start(valid_poses, t_ref_stop)

    # Guard against backdated verification timestamps
    causal_ver_stop = None
    if verified_stop_sim_s is not None and t_stop_req is not None:
        vs = float(verified_stop_sim_s)
        if vs > float(t_stop_req):
            causal_ver_stop = round(vs, 4)

    return {
        "goal_generated_sim_s": round(float(t_generated), 4) if t_generated is not None else None,
        "goal_dispatched_sim_s": round(float(t_dispatched), 4) if t_dispatched is not None else None,
        "goal_accepted_sim_s": round(float(t_accepted), 4) if t_accepted is not None else None,
        "phys_2m_entry_sim_s": p2_in,
        "phys_1m_entry_sim_s": p1_in,
        "phys_closest_action_sim_s": round(act_closest[0], 4) if act_closest else None,
        "phys_closest_action_m": round(act_closest[1], 4) if act_closest else None,
        "phys_closest_lifecycle_sim_s": round(lc_closest[0], 4) if lc_closest else None,
        "phys_closest_lifecycle_m": round(lc_closest[1], 4) if lc_closest else None,
        "phys_1m_exit_sim_s": p1_out,
        "phys_2m_exit_sim_s": p2_out,
        "est_2m_crossing_sim_s": est_2m_cross,  # NOT labeled as internal Nav2 goal-checker decision
        "terminal_result_sim_s": round(float(t_terminal), 4) if t_terminal is not None else None,
        "stop_request_sim_s": round(float(t_stop_req), 4) if t_stop_req is not None else None,
        "first_zero_cmd_after_stop_sim_s": first_zero_cmd,
        "sustained_rest_start_sim_s": sustained_rest_start,
        "verified_stop_sim_s": causal_ver_stop,
        "final_observation_sim_s": final_obs_t,
    }


def compute_split_tf_rmse(
    tf_records: list[dict[str, Any]],
    gt_poses: list[tuple[float, float, float]],
    *,
    max_assoc_dt_s: float = 0.25,
) -> dict[str, Any]:
    """Compute exact-only RMSE separately from fallback-inclusive diagnostic RMSE."""
    exact_errs: list[float] = []
    all_errs: list[float] = []
    exact_cnt = 0
    fallback_cnt = 0
    unavail_cnt = 0
    ages_exact: list[float] = []
    ages_fb: list[float] = []

    for rec in tf_records:
        mode = rec.get("mode", "unavailable")
        if not rec.get("available", False) or mode == "unavailable":
            unavail_cnt += 1
            continue
        req_t = float(rec["requested_sim_s"])
        age = rec.get("age_s")
        if mode == "exact":
            exact_cnt += 1
            if age is not None:
                ages_exact.append(float(age))
        else:
            fallback_cnt += 1
            if age is not None:
                ages_fb.append(float(age))
        if not gt_poses:
            continue
        ng = min(gt_poses, key=lambda g: abs(g[0] - req_t))
        if abs(ng[0] - req_t) <= max_assoc_dt_s:
            err = math.hypot(float(rec["x"]) - ng[1], float(rec["y"]) - ng[2])
            all_errs.append(err)
            if mode == "exact":
                exact_errs.append(err)

    def _rmse(xs: list[float]) -> float | None:
        return round(math.sqrt(sum(v * v for v in xs) / len(xs)), 4) if xs else None

    tot = exact_cnt + fallback_cnt + unavail_cnt
    return {
        "exact_cnt": exact_cnt,
        "fallback_cnt": fallback_cnt,
        "unavailable_cnt": unavail_cnt,
        "total_lookups": tot,
        "exact_pct": round(100.0 * exact_cnt / tot, 2) if tot else None,
        "rmse_exact_only_m": _rmse(exact_errs),
        "rmse_fallback_inclusive_diag_m": _rmse(all_errs),
        "exact_max_age_s": round(max(ages_exact), 4) if ages_exact else None,
        "fallback_max_age_s": round(max(ages_fb), 4) if ages_fb else None,
    }
