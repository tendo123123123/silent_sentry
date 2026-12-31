#!/usr/bin/env python3
"""Task 35 P0: Causal, duration-independent stop metrics, separated displacements,
exact integer-nanosecond dispatch boundaries, and cancel-response vs terminal-result
event separation.

Zero changes to production navigation, localization, or perception behavior.
"""

from __future__ import annotations

import math
from typing import Any

from nav_supervisor import verify_sustained_stop, wrap_rad

_NS_PER_SEC = 1_000_000_000


def seconds_to_ns(t_s: float) -> int:
    """Convert float seconds (e.g. from JSON/ROS time) to nearest exact integer nanoseconds."""
    if not math.isfinite(t_s):
        raise ValueError(f"Non-finite timestamp: {t_s}")
    return int(round(float(t_s) * _NS_PER_SEC))


def bucket_post_term_dispatches_ns(
    events: list[dict[str, Any]],
    term_req_t: float | None = None,
    term_req_ns: int | None = None,
    boundary_ns: int = 10_000_000,
) -> dict[str, int | None]:
    """Classify DISPATCHED events relative to termination request using EXACT integer nanoseconds.

    Fixes the Task 34 floating-point bug where `1.01 - 1.00 = 0.010000000000000009 > 0.010`
    incorrectly placed an exact 10 ms dispatch into `after_10ms`.

    Buckets:
      - `at_term_eq`: dt_ns == 0
      - `within_10ms`: 0 < dt_ns <= boundary_ns (default 10 ms = 10_000_000 ns)
      - `after_10ms`: dt_ns > boundary_ns
      - `ambiguous`: equal to `at_term_eq`
    """
    if term_req_ns is None:
        if term_req_t is None:
            return {"at_term_eq": None, "within_10ms": None, "after_10ms": None, "ambiguous": None}
        term_req_ns = seconds_to_ns(term_req_t)

    at_eq = within_10 = after_10 = 0
    for e in events:
        if e.get("event") != "DISPATCHED":
            continue
        if e.get("recv_sim_rel_ns") is not None:
            ev_ns = int(e["recv_sim_rel_ns"])
        elif e.get("recv_sim_rel_s") is not None:
            ev_ns = seconds_to_ns(float(e["recv_sim_rel_s"]))
        else:
            continue
        dt_ns = ev_ns - term_req_ns
        if dt_ns == 0:
            at_eq += 1
        elif 0 < dt_ns <= boundary_ns:
            within_10 += 1
        elif dt_ns > boundary_ns:
            after_10 += 1
    return {
        "at_term_eq": at_eq,
        "within_10ms": within_10,
        "after_10ms": after_10,
        "ambiguous": at_eq,
    }


def _nearest_chassis_at_or_after(
    c_post: list[tuple[float, float, float, float]],
    target_t: float | None,
) -> tuple[float, float, float, float] | None:
    if target_t is None or not c_post:
        return None
    for row in c_post:
        if row[0] >= target_t - 1e-9:
            return row
    return None


def _disp_between(
    a: tuple[float, float, float, float] | None,
    b: tuple[float, float, float, float] | None,
) -> tuple[float | None, float | None]:
    if a is None or b is None:
        return None, None
    return (
        round(math.hypot(b[1] - a[1], b[2] - a[2]), 4),
        round(abs(math.degrees(wrap_rad(b[3] - a[3]))), 3),
    )


def compute_separated_displacements(
    chassis_hist: list[tuple[float, float, float, float]],
    stop_request_t: float,
    first_zero_cmd_t: float | None,
    rest_t: float | None,
    verified_stop_t: float | None = None,
) -> dict[str, Any]:
    """Independently compute the three physical stopping displacements with explicit timestamps.

    NEVER mixes pre-zero motion into post-zero displacement, and NEVER substitutes 0.0 for missing data.
    """
    c_post = [r for r in chassis_hist if r[0] >= stop_request_t - 1e-9]
    s_req = _nearest_chassis_at_or_after(c_post, stop_request_t)
    s_zcmd = _nearest_chassis_at_or_after(c_post, first_zero_cmd_t)
    s_rest = _nearest_chassis_at_or_after(c_post, rest_t)
    s_ver = _nearest_chassis_at_or_after(c_post, verified_stop_t)
    s_end = c_post[-1] if c_post else None

    sr_d, sr_y = _disp_between(s_req, s_rest)
    zr_d, zr_y = _disp_between(s_zcmd, s_rest)
    ps_d, ps_y = _disp_between(s_rest, s_end)
    pv_d, pv_y = _disp_between(s_ver, s_end)
    leg_d, leg_y = _disp_between(s_req, s_end)

    return {
        "stop_req_ref_t_s": round(s_req[0], 4) if s_req else None,
        "first_zero_cmd_ref_t_s": round(s_zcmd[0], 4) if s_zcmd else None,
        "rest_ref_t_s": round(s_rest[0], 4) if s_rest else None,
        "verified_stop_ref_t_s": round(s_ver[0], 4) if s_ver else None,
        "final_obs_t_s": round(s_end[0], 4) if s_end else None,
        "stop_req_to_rest_disp_m": sr_d,
        "stop_req_to_rest_yaw_deg": sr_y,
        "first_zero_cmd_to_rest_disp_m": zr_d,
        "first_zero_cmd_to_rest_yaw_deg": zr_y,
        "post_settlement_disp_m": ps_d,
        "post_settlement_yaw_deg": ps_y,
        "post_verified_stop_disp_m": pv_d,
        "post_verified_stop_yaw_deg": pv_y,
        "legacy_stop_req_to_final_disp_m": leg_d,
        "legacy_stop_req_to_final_yaw_deg": leg_y,
    }


def find_earliest_verified_stop(
    wheel_hist: list[tuple[float, float]],
    chassis_hist: list[tuple[float, float, float, float]],
    stop_request_t: float,
    eval_t: float,
    *,
    wheel_complete_hist: list[tuple[float, dict[str, float]]] | None = None,
    chassis_stamp_source: str = "gz_dynamic_pose_int_ns",
    wheel_thresh_rad_s: float = 0.05,
    chassis_disp_thresh_m: float = 0.03,
    chassis_yaw_thresh_deg: float = 1.0,
    min_sustained_s: float = 1.0,
    max_gap_s: float = 0.35,
    max_stale_s: float = 0.5,
) -> dict[str, Any]:
    """Causal, duration-independent sustained stop evaluation.

    At each candidate timestamp `t_k` in `[stop_request_t, eval_t]` drawn ONLY from
    the observed wheel/chassis timestamps, evaluates `verify_sustained_stop` using
    STRICTLY past-or-present samples (`t <= t_k`). ZERO future information is ever used.
    """
    final_res = verify_sustained_stop(
        wheel_hist,
        chassis_hist,
        stop_request_t=stop_request_t,
        eval_t=eval_t,
        wheel_complete_hist=wheel_complete_hist,
        chassis_stamp_source=chassis_stamp_source,
        wheel_thresh_rad_s=wheel_thresh_rad_s,
        chassis_disp_thresh_m=chassis_disp_thresh_m,
        chassis_yaw_thresh_deg=chassis_yaw_thresh_deg,
        min_sustained_s=min_sustained_s,
        max_gap_s=max_gap_s,
        max_stale_s=max_stale_s,
    )

    candidate_ts = sorted({
        t for t in (
            [r[0] for r in wheel_hist if stop_request_t <= r[0] <= eval_t]
            + [r[0] for r in chassis_hist if stop_request_t <= r[0] <= eval_t]
        )
    })

    earliest_causal_t: float | None = None
    earliest_causal_win_start_t: float | None = None
    causal_history: list[tuple[float, bool]] = []

    for tk in candidate_ts:
        w_sub = [r for r in wheel_hist if r[0] <= tk]
        c_sub = [r for r in chassis_hist if r[0] <= tk]
        wc_sub = (
            [r for r in wheel_complete_hist if r[0] <= tk]
            if wheel_complete_hist is not None
            else None
        )
        res_k = verify_sustained_stop(
            w_sub,
            c_sub,
            stop_request_t=stop_request_t,
            eval_t=tk,
            wheel_complete_hist=wc_sub,
            chassis_stamp_source=chassis_stamp_source,
            wheel_thresh_rad_s=wheel_thresh_rad_s,
            chassis_disp_thresh_m=chassis_disp_thresh_m,
            chassis_yaw_thresh_deg=chassis_yaw_thresh_deg,
            min_sustained_s=min_sustained_s,
            max_gap_s=max_gap_s,
            max_stale_s=max_stale_s,
        )
        ok_k = bool(res_k.get("verified_stopped"))
        causal_history.append((tk, ok_k))
        if ok_k and earliest_causal_t is None:
            earliest_causal_t = round(tk, 4)
            earliest_causal_win_start_t = res_k.get("common_window_start_t_s")

    # Find the earliest causal verification belonging to the FINAL continuous verified streak
    final_streak_earliest_t: float | None = None
    if causal_history and causal_history[-1][1]:
        for tk, ok_k in reversed(causal_history):
            if ok_k:
                final_streak_earliest_t = round(tk, 4)
            else:
                break

    first_w = final_res.get("first_stationary_wheel_t_s")
    first_c = final_res.get("first_stationary_chassis_t_s")
    first_any = None
    if first_w is not None and first_c is not None:
        first_any = min(first_w, first_c)
    else:
        first_any = first_w if first_w is not None else first_c

    return {
        "verified_stopped_at_final": bool(final_res.get("verified_stopped")),
        "reason": final_res.get("reason"),
        "stop_request_t_s": round(stop_request_t, 4),
        "first_stationary_wheel_t_s": first_w,
        "first_stationary_chassis_t_s": first_c,
        "first_stationary_any_t_s": first_any,
        "final_stationary_interval_start_t_s": final_res.get("common_window_start_t_s"),
        "earliest_causal_verified_t_s": earliest_causal_t,
        "earliest_causal_window_start_t_s": earliest_causal_win_start_t,
        "final_streak_earliest_causal_verified_t_s": final_streak_earliest_t,
        "final_obs_t_s": round(eval_t, 4),
        "causal_verification_latency_s": (
            round(earliest_causal_t - stop_request_t, 4)
            if earliest_causal_t is not None
            else None
        ),
        "final_streak_verification_latency_s": (
            round(final_streak_earliest_t - stop_request_t, 4)
            if final_streak_earliest_t is not None
            else None
        ),
        "final_obs_elapsed_s": round(eval_t - stop_request_t, 4),
        "final_stop_result": final_res,
    }


def extract_cancel_vs_terminal_times(
    sblp_events: list[dict[str, Any]],
    goal_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly distinguish cancel-request, cancel-response receipt, and terminal CANCELED result.

    NEVER copies cancel_resp_t_s into term_result_t_s unless both events were independently
    recorded at the same timestamp.
    """
    if goal_record is not None:
        c_req = goal_record.get("cancel_req_t_s")
        c_resp = goal_record.get("cancel_resp_t_s")
        t_res = goal_record.get("t_result_s") if goal_record.get("status") == "CANCELED" else goal_record.get("t_result_s")
        return {
            "cancel_req_t_s": c_req,
            "cancel_resp_t_s": c_resp,
            "term_result_t_s": t_res,
            "cancel_resp_source": "goal_cancel_service_response" if c_resp is not None else "unavailable",
            "term_result_source": "action_terminal_result" if t_res is not None else "unavailable",
            "independently_coincident": bool(
                c_resp is not None and t_res is not None and abs(float(c_resp) - float(t_res)) <= 1e-6
            ),
        }

    c_req = next((e.get("recv_sim_rel_s") for e in sblp_events if e.get("event") == "CANCEL_REQUESTED"), None)
    # Only an explicit cancel-response event supplies cancel_resp_t_s!
    c_resp = next((e.get("recv_sim_rel_s") for e in sblp_events if e.get("event") in ("CANCEL_RESPONSE", "CANCEL_ACK")), None)
    t_res = next((e.get("recv_sim_rel_s") for e in sblp_events if e.get("event") == "CANCELED"), None)
    return {
        "cancel_req_t_s": c_req,
        "cancel_resp_t_s": c_resp,
        "term_result_t_s": t_res,
        "cancel_resp_source": "sblp_cancel_response_event" if c_resp is not None else "not_separately_recorded",
        "term_result_source": "sblp_terminal_canceled_event" if t_res is not None else "unavailable",
        "independently_coincident": bool(
            c_resp is not None and t_res is not None and abs(float(c_resp) - float(t_res)) <= 1e-6
        ),
    }
