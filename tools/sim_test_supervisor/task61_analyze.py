#!/usr/bin/env python3
"""Task 61 P1/P2/P3: Complete read-only analysis of all 9 retained Task 60 sessions.

Never modifies any historical Task 17-60 file! Outputs compact CSVs under:
  docs/validation/task61_system_integrity_and_localization_audit/
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T60_RUNS = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability/runs"
OUT = REPO / "docs/validation/task61_system_integrity_and_localization_audit"
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_measurement import bracketed_pose_ns, dedup_pose_records_ns  # noqa: E402
from task61_immutable_recording import analyze_and_derive_pose_records, sha256_file  # noqa: E402


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _ang_diff_deg(a: float, b: float) -> float:
    return math.degrees(math.atan2(math.sin(a - b), math.cos(a - b)))


def _gt_xy_yaw_at_s(dp: list[dict[str, Any]], ds: list[int], t_s: float) -> tuple[float, float, float] | None:
    t_ns = int(round(t_s * 1e9))
    bp = bracketed_pose_ns(dp, ds, t_ns)
    if not bp["valid"]:
        return None
    # Nearest yaw from dp
    i = bisect.bisect_left(ds, t_ns)
    i = min(max(i, 0), len(dp) - 1)
    return float(bp["x"]), float(bp["y"]), float(dp[i].get("yaw", 0.0))


def _gt_xy_at_ns(dp: list[dict[str, Any]], ds: list[int], t_ns: int) -> tuple[float, float, float] | None:
    bp = bracketed_pose_ns(dp, ds, t_ns)
    if not bp["valid"]:
        return None
    i = bisect.bisect_left(ds, t_ns)
    i = min(max(i, 0), len(dp) - 1)
    return float(bp["x"]), float(bp["y"]), float(dp[i].get("yaw", 0.0))


def _percentile(arr: list[float], q: float) -> float | None:
    return round(float(np.percentile(arr, q)), 4) if arr else None


def _rmse(arr: list[float]) -> float | None:
    return round(math.sqrt(sum(v * v for v in arr) / len(arr)), 4) if arr else None


def _state_at_s(tl: list[Any], t_s: float) -> str:
    st = "UNKNOWN"
    for t, s in tl:
        if float(t) <= t_s:
            st = str(s)
        else:
            break
    return st


def _inspect_stop(bot: str, sname: str, tr: dict[str, Any], dp: list[dict[str, Any]], ds: list[int]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    sr = tr.get("final_stop_request_sim_s")
    vs = tr.get("final_verified_stop_sim_s")
    leg = bool(tr.get("final_stop_verified"))
    v5 = tr.get("task60_stop_check") or {}
    wh = tr.get("wheel_mag_hist") or []
    ch = tr.get("cmd_hist") or []
    sr_f = float(sr) if sr is not None else None

    # Last nonzero command before/after stop_req
    last_nz_cmd_s = None
    first_zero_cmd_after_sr_s = None
    for row in ch:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        t = float(row[0])
        mag = abs(float(row[1]))
        if len(row) >= 3:
            mag = max(mag, abs(float(row[2])))
        if mag > 1e-3:
            last_nz_cmd_s = t
        elif sr_f is not None and t >= sr_f and first_zero_cmd_after_sr_s is None:
            first_zero_cmd_after_sr_s = t

    wh_post = [(float(r[0]), float(r[1])) for r in wh if sr_f is not None and float(r[0]) >= sr_f]
    wh_post_max = max((v for _, v in wh_post), default=None)
    wh_last_t = float(wh[-1][0]) if wh else None
    wh_last_v = float(wh[-1][1]) if wh else None
    # Check max wheel gap around stop_req
    wh_after_m3 = [float(r[0]) for r in wh if sr_f is not None and (sr_f - 1.0) <= float(r[0]) <= (sr_f + 15.0)]
    wh_gap_max = max((wh_after_m3[i] - wh_after_m3[i - 1] for i in range(1, len(wh_after_m3))), default=None)

    # Find earliest sustained wheel rest (<= 0.05 rad/s for >= 0.5 s) at/after stop_req
    earliest_rest_s = None
    run_start = None
    for t, v in wh_post:
        if abs(v) <= 0.05:
            if run_start is None:
                run_start = t
            elif (t - run_start) >= 0.5:
                earliest_rest_s = run_start
                break
        else:
            run_start = None

    # Check post-settle drift strictly AFTER earliest_rest_s (or stop_req+2s)
    settle_t = earliest_rest_s if earliest_rest_s is not None else (sr_f + 2.0 if sr_f is not None else None)
    post_settle_drift_m = None
    post_settle_wheel_max = None
    if settle_t is not None and dp:
        s_ns = int(round(settle_t * 1e9))
        e_ns = min(ds[-1], s_ns + 10_000_000_000)
        p0 = _gt_xy_at_ns(dp, ds, s_ns)
        p1 = _gt_xy_at_ns(dp, ds, e_ns)
        if p0 and p1:
            post_settle_drift_m = round(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 6)
        w_after_settle = [v for t, v in wh_post if t >= settle_t]
        post_settle_wheel_max = round(max(w_after_settle), 6) if w_after_settle else None

    # Classify the 8 stop_v5 failures honestly!
    v5_ok = bool(v5.get("verified"))
    if v5_ok:
        cls = "VERIFIED_IMMEDIATE_STOP"
    elif v5.get("reason") == "missing_post_stop_wheel_samples":
        if wh_last_t is not None and sr_f is not None and wh_last_t >= sr_f + 1.0 and len(wh_post) == 0:
            cls = "WHEEL_TELEMETRY_GAP_AT_STOP_REQ"
        else:
            cls = "MISSING_OR_TRUNCATED_WHEEL_RECORD"
    elif v5.get("reason") == "residual_motion_after_stop":
        if post_settle_wheel_max is not None and post_settle_wheel_max <= 0.05 and (post_settle_drift_m is None or post_settle_drift_m <= 0.05):
            cls = "NORMAL_BRAKING_TRANSIENT_THEN_STOPPED"
        else:
            cls = "PERSISTENT_RESIDUAL_MOTION_CONCERN"
    else:
        cls = str(v5.get("reason") or "UNKNOWN")

    sr_row = {
        "session": sname, "robot": bot,
        "legacy_final_stop_verified": int(leg),
        "stop_v5_verified": int(v5_ok),
        "stop_v5_reason": v5.get("reason"),
        "stop_req_sim_s": round(sr_f, 3) if sr_f is not None else None,
        "legacy_verified_stop_sim_s": round(float(vs), 3) if vs is not None else None,
        "earliest_sustained_rest_sim_s": round(earliest_rest_s, 3) if earliest_rest_s is not None else None,
        "physical_rest_latency_s": round(earliest_rest_s - sr_f, 3) if (earliest_rest_s is not None and sr_f is not None) else None,
        "legacy_verify_latency_s": round(float(vs) - sr_f, 3) if (vs is not None and sr_f is not None) else None,
        "post_stop_wheel_samples": len(wh_post),
        "wh_last_sim_s": round(wh_last_t, 3) if wh_last_t is not None else None,
        "wh_last_rad_s": round(wh_last_v, 6) if wh_last_v is not None else None,
        "post_settle_drift_m": post_settle_drift_m,
        "post_settle_wheel_max_rad_s": post_settle_wheel_max,
        "classification": cls,
    }
    fail_row = None
    if not v5_ok:
        fail_row = {
            "session": sname, "robot": bot, "stop_v5_reason": v5.get("reason"),
            "last_nz_cmd_s": round(last_nz_cmd_s, 3) if last_nz_cmd_s is not None else None,
            "stop_req_s": round(sr_f, 3) if sr_f is not None else None,
            "first_zero_cmd_after_sr_s": round(first_zero_cmd_after_sr_s, 3) if first_zero_cmd_after_sr_s is not None else None,
            "earliest_rest_s": round(earliest_rest_s, 3) if earliest_rest_s is not None else None,
            "legacy_verified_stop_s": round(float(vs), 3) if vs is not None else None,
            "wh_post_count": len(wh_post),
            "wh_post_max_rad_s": round(wh_post_max, 5) if wh_post_max is not None else None,
            "wh_gap_max_around_sr_s": round(wh_gap_max, 3) if wh_gap_max is not None else None,
            "wh_last_s": round(wh_last_t, 3) if wh_last_t is not None else None,
            "wh_last_rad_s": round(wh_last_v, 6) if wh_last_v is not None else None,
            "pose_last_s": round(ds[-1] * 1e-9, 3) if ds else None,
            "v5_raw_drift_m": v5.get("chassis_drift_m"),
            "post_settle_drift_m": post_settle_drift_m,
            "post_settle_wheel_max_rad_s": post_settle_wheel_max,
            "classification": cls,
        }
    return sr_row, fail_row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = []
    for cdir in sorted(T60_RUNS.glob("T60_campaign_*")):
        for sd in sorted(p for p in cdir.iterdir() if p.is_dir() and (p / "summary.json").exists()):
            sessions.append(sd)

    rec_int_rows: list[dict[str, Any]] = []
    stop_rows: list[dict[str, Any]] = []
    stop_fail_rows: list[dict[str, Any]] = []
    mw_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []
    div_rows: list[dict[str, Any]] = []
    tf_rows: list[dict[str, Any]] = []
    arr_rows: list[dict[str, Any]] = []

    priority_targets = {
        ("J2_t60_a3", "alpha"),
        ("J2_baseline", "alpha"),
        ("J1_baseline", "gamma"),
        ("J3_baseline", "alpha"),
        ("J3_t60_a3", "alpha"),
        ("J3_t60_a3", "gamma"),
        # Low-error controls
        ("J1_t60_a3", "beta"),
        ("J3_t60_a3", "beta"),
        ("J2_baseline", "beta"),
        ("J3_baseline", "gamma"),
    }

    for sd in sessions:
        summ = json.loads((sd / "summary.json").read_text())
        sname = sd.name
        mw = summ.get("mission_window_ns") or {}
        ws_ns, we_ns = mw.get("mission_start_ns"), mw.get("mission_end_ns")
        ws_s = ws_ns * 1e-9 if ws_ns is not None else 0.0
        we_s = we_ns * 1e-9 if we_ns is not None else 0.0

        # P0.5 Mission-window accounting
        d_in = r_in = both = span = outside = 0
        for b in summ["expected_robots"]:
            tr = json.loads((sd / f"{b}_trace.json").read_text())
            for a in tr.get("actions") or []:
                if str(a.get("goal_kind", "")).startswith("recovery"):
                    continue
                t0 = int(round(float(a["dispatch_sim_s"]) * 1e9)) if a.get("dispatch_sim_s") is not None else None
                t1 = int(round(float(a["result_sim_s"]) * 1e9)) if a.get("result_sim_s") is not None else None
                i0 = (t0 is not None and ws_ns is not None and ws_ns <= t0 <= we_ns)
                i1 = (t1 is not None and ws_ns is not None and ws_ns <= t1 <= we_ns)
                if i0: d_in += 1
                if i1: r_in += 1
                if i0 and i1: both += 1
                elif (t0 is not None and t1 is not None and ws_ns is not None and t0 < we_ns and t1 > ws_ns): span += 1
                else: outside += 1
        mw_rows.append({
            "session": sname, "ws_s": round(ws_s, 3), "we_s": round(we_s, 3),
            "dur_s": round(we_s - ws_s, 3),
            "disp_in": d_in, "res_in": r_in, "both_in": both, "spanning": span, "outside": outside,
        })

        for b in summ["expected_robots"]:
            pp = sd / f"{b}_pose.jsonl"
            npzp = sd / f"{b}_lidar_scans.npz"
            tr = json.loads((sd / f"{b}_trace.json").read_text())

            # P1 Immutable recording integrity (read-only!)
            pint = analyze_and_derive_pose_records(pp, derived_dir=None)
            npz_sha = sha256_file(npzp) if npzp.exists() else None
            npz_n = None
            npz_rev = None
            if npzp.exists():
                z = np.load(npzp, allow_pickle=False)
                st = z["stamps"]
                npz_n = int(len(st))
                npz_rev = int(np.sum(np.diff(st) < 0)) if len(st) >= 2 else 0
            rec_int_rows.append({
                "session": sname, "robot": b,
                "pose_raw_sha256": (pint["raw_sha256"] or "")[:16],
                "pose_orig_n": pint.get("original_count"),
                "pose_dedup_n": pint.get("dedup_count"),
                "pose_dup_ts": pint.get("duplicate_timestamps"),
                "pose_rev_ts": pint.get("reversed_timestamps"),
                "pose_missing_ts": pint.get("missing_timestamps"),
                "pose_reordered": pint.get("reordered_samples"),
                "pose_rejected": pint.get("rejected_samples"),
                "pose_max_gap_s": pint.get("max_gap_s"),
                "pose_gaps_gt1s": pint.get("gaps_over_1s"),
                "npz_raw_sha256": (npz_sha or "")[:16],
                "npz_n": npz_n,
                "npz_rev_post_t60_sort": npz_rev,
                "npz_orig_order_recoverable": 0,  # Task 60 P0.4: overwritten in place!
            })

            dp, ds = dedup_pose_records_ns([json.loads(l) for l in pp.read_text().splitlines() if l.strip()])

            # P2 Physical stop reconstruction
            sr_row, fail_row = _inspect_stop(b, sname, tr, dp, ds)
            stop_rows.append(sr_row)
            if fail_row is not None:
                stop_fail_rows.append(fail_row)

            # P3 Transform provenance across ALL 21 robot-runs
            tfp = tr.get("tf_provenance") or []
            n_exact = sum(1 for x in tfp if x.get("mode") == "exact")
            n_fb = sum(1 for x in tfp if x.get("mode") == "fallback")
            n_other = len(tfp) - n_exact - n_fb
            tf_ages = [abs(float(x.get("age_s", 0.0))) for x in tfp if x.get("age_s") is not None]
            tf_rows.append({
                "session": sname, "robot": b, "n_tf": len(tfp),
                "n_exact": n_exact, "n_fallback": n_fb, "n_other": n_other,
                "fallback_pct": round(100.0 * n_fb / len(tfp), 3) if tfp else None,
                "max_abs_age_s": round(max(tf_ages), 4) if tf_ages else None,
            })

            # P3 Physical arrival reconciliation (all SUCCEEDED actions across fleet)
            if not sname.startswith("BETA"):
                for a in tr.get("actions") or []:
                    if a.get("status") == "SUCCEEDED":
                        gxy = a.get("goal_xy") or [None, None]
                        rs = a.get("result_sim_s")
                        gt_at_res = _gt_xy_yaw_at_s(dp, ds, float(rs)) if rs is not None else None
                        # Find nearest est_map / tf_provenance around result time
                        est_err_at_res = None
                        if rs is not None and gxy[0] is not None and tfp:
                            ntf = min(tfp, key=lambda x: abs(float(x.get("requested_sim_s", 0.0)) - float(rs)))
                            if abs(float(ntf.get("requested_sim_s", 0.0)) - float(rs)) <= 2.0:
                                est_err_at_res = round(math.hypot(float(gxy[0]) - float(ntf["x"]), float(gxy[1]) - float(ntf["y"])), 4)
                        phys_end = a.get("phys_err_m")
                        arr_rows.append({
                            "session": sname, "robot": b, "wp_id": a.get("wp_id"),
                            "goal_kind": a.get("goal_kind"), "step_len_m": a.get("step_len_m"),
                            "phys_min_m": a.get("min_phys_err_m"), "phys_end_m": phys_end,
                            "est_err_near_res_m": est_err_at_res,
                            "est_vs_phys_gap_m": round(float(phys_end) - est_err_at_res, 4) if (phys_end is not None and est_err_at_res is not None) else None,
                            "gt_valid": int(gt_at_res is not None),
                        })

            # P3 Deep localization reliability assessment on priority runs + controls
            if (sname, b) in priority_targets:
                tl = tr.get("state_timeline") or []
                errs_full: list[float] = []
                errs_exact: list[float] = []
                errs_fb: list[float] = []
                errs_mov: list[float] = []
                errs_stat: list[float] = []
                errs_rec: list[float] = []
                errs_sh: list[float] = []
                along_list: list[float] = []
                cross_list: list[float] = []
                cum_dist = 0.0
                prev_gt: tuple[float, float] | None = None
                first_gt2 = first_gt5 = first_gt10 = None
                max_err = -1.0
                max_err_t = None
                init_err = None
                # Also compare terra_hist & odom_hist drift relative to spawn
                terra_h = tr.get("terra_hist") or []
                odom_h = tr.get("odom_hist") or []
                spawn_gt = _gt_xy_yaw_at_s(dp, ds, ws_s) if dp else None
                terra_end_err = odom_end_err = None
                if spawn_gt and terra_h:
                    # terra_hist records [t, x, y, yaw] or [t, x, y] in local odom frame relative to spawn
                    t_last = terra_h[-1]
                    if len(t_last) >= 3:
                        g_last = _gt_xy_yaw_at_s(dp, ds, float(t_last[0]))
                        if g_last:
                            dx_g, dy_g = g_last[0] - spawn_gt[0], g_last[1] - spawn_gt[1]
                            terra_end_err = round(math.hypot(float(t_last[1]) - dx_g, float(t_last[2]) - dy_g), 3)
                if spawn_gt and odom_h:
                    o_last = odom_h[-1]
                    if len(o_last) >= 3:
                        g_last = _gt_xy_yaw_at_s(dp, ds, float(o_last[0]))
                        if g_last:
                            dx_g, dy_g = g_last[0] - spawn_gt[0], g_last[1] - spawn_gt[1]
                            odom_end_err = round(math.hypot(float(o_last[1]) - dx_g, float(o_last[2]) - dy_g), 3)

                for x in tfp:
                    t = float(x.get("requested_sim_s", 0.0))
                    if t < ws_s or t > we_s:
                        continue
                    g = _gt_xy_yaw_at_s(dp, ds, t)
                    if g is None or x.get("x") is None or x.get("y") is None:
                        continue
                    ex, ey = float(x["x"]), float(x["y"])
                    gx, gy, gyaw = g
                    dx, dy = ex - gx, ey - gy
                    err = math.hypot(dx, dy)
                    if init_err is None:
                        init_err = err
                    # Speed over +/-0.5s
                    g_p = _gt_xy_yaw_at_s(dp, ds, t - 0.5)
                    g_n = _gt_xy_yaw_at_s(dp, ds, t + 0.5)
                    moving = (g_p is not None and g_n is not None and math.hypot(g_n[0] - g_p[0], g_n[1] - g_p[1]) > 0.05)
                    if prev_gt is not None:
                        cum_dist += math.hypot(gx - prev_gt[0], gy - prev_gt[1])
                    prev_gt = (gx, gy)
                    # Along/cross-track in GT heading frame
                    along = math.cos(gyaw) * dx + math.sin(gyaw) * dy
                    cross = -math.sin(gyaw) * dx + math.cos(gyaw) * dy
                    along_list.append(along); cross_list.append(cross)
                    errs_full.append(err)
                    if x.get("mode") == "exact": errs_exact.append(err)
                    else: errs_fb.append(err)
                    if moving: errs_mov.append(err)
                    else: errs_stat.append(err)
                    st = _state_at_s(tl, t)
                    if "RECOVER" in st: errs_rec.append(err)
                    if st == "SAFE_HOLD": errs_sh.append(err)
                    if err > max_err:
                        max_err = err; max_err_t = t
                    if first_gt2 is None and err > 2.0: first_gt2 = (t, cum_dist, err, st)
                    if first_gt5 is None and err > 5.0: first_gt5 = (t, cum_dist, err, st)
                    if first_gt10 is None and err > 10.0: first_gt10 = (t, cum_dist, err, st)

                n_f = len(errs_full)
                # Classify dominant cause honestly
                if init_err is not None and init_err > 5.0:
                    cause = "initial_coordinate_offset"
                elif max_err > 5.0 and n_fb > 0 and max(errs_fb or [0.0]) > 5.0:
                    cause = "unexplained_divergence_with_fallback_tf"
                elif max_err > 5.0:
                    cause = "terrain_matching_or_odom_divergence"
                else:
                    cause = "nominal_bounded_error"

                loc_rows.append({
                    "session": sname, "robot": b,
                    "role": "high_error" if (sname, b) in list(priority_targets)[:6] or max_err > 5.0 else "control",
                    "n_samples": n_f, "init_err_m": round(init_err, 4) if init_err is not None else None,
                    "full_rmse_m": _rmse(errs_full), "exact_tf_rmse_m": _rmse(errs_exact),
                    "fallback_tf_rmse_m": _rmse(errs_fb),
                    "moving_rmse_m": _rmse(errs_mov), "stationary_rmse_m": _rmse(errs_stat),
                    "recovery_rmse_m": _rmse(errs_rec), "safe_hold_rmse_m": _rmse(errs_sh),
                    "median_err_m": _percentile(errs_full, 50), "p95_err_m": _percentile(errs_full, 95),
                    "max_err_m": round(max_err, 4) if max_err >= 0 else None,
                    "max_err_t_s": round(max_err_t, 2) if max_err_t is not None else None,
                    "mean_along_m": round(float(np.mean(along_list)), 3) if along_list else None,
                    "mean_cross_m": round(float(np.mean(cross_list)), 3) if cross_list else None,
                    "pct_gt_1m": round(100.0 * sum(1 for e in errs_full if e > 1.0) / n_f, 2) if n_f else None,
                    "pct_gt_2m": round(100.0 * sum(1 for e in errs_full if e > 2.0) / n_f, 2) if n_f else None,
                    "pct_gt_5m": round(100.0 * sum(1 for e in errs_full if e > 5.0) / n_f, 2) if n_f else None,
                    "pct_gt_10m": round(100.0 * sum(1 for e in errs_full if e > 10.0) / n_f, 2) if n_f else None,
                    "cum_dist_m": round(cum_dist, 2),
                    "err_growth_m_per_m": round((max_err - (init_err or 0.0)) / max(cum_dist, 1.0), 4) if max_err >= 0 else None,
                    "terra_end_err_m": terra_end_err, "odom_end_err_m": odom_end_err,
                    "classification": cause,
                })
                div_rows.append({
                    "session": sname, "robot": b,
                    "first_gt2_t_s": round(first_gt2[0] - ws_s, 2) if first_gt2 else None,
                    "first_gt2_dist_m": round(first_gt2[1], 2) if first_gt2 else None,
                    "first_gt5_t_s": round(first_gt5[0] - ws_s, 2) if first_gt5 else None,
                    "first_gt5_dist_m": round(first_gt5[1], 2) if first_gt5 else None,
                    "first_gt10_t_s": round(first_gt10[0] - ws_s, 2) if first_gt10 else None,
                    "first_gt10_dist_m": round(first_gt10[1], 2) if first_gt10 else None,
                    "max_err_t_from_ws_s": round(max_err_t - ws_s, 2) if max_err_t is not None else None,
                    "max_err_m": round(max_err, 4) if max_err >= 0 else None,
                    "classification": cause,
                })

    _write_csv(OUT / "recording_integrity.csv", rec_int_rows)
    _write_csv(OUT / "stop_verification_results.csv", stop_rows)
    _write_csv(OUT / "stop_failure_reconstruction.csv", stop_fail_rows)
    _write_csv(OUT / "mission_window_accounting.csv", mw_rows)
    _write_csv(OUT / "localization_error_breakdown.csv", loc_rows)
    _write_csv(OUT / "localization_divergence_events.csv", div_rows)
    _write_csv(OUT / "transform_provenance.csv", tf_rows)
    _write_csv(OUT / "physical_arrival_reconciliation.csv", arr_rows)

    print(f"Wrote 8 CSVs to {OUT}")
    print("\n=== STOP FAILURE RECONSTRUCTION (8 fleet failures) ===")
    for r in stop_fail_rows:
        print(f"  {r['session']:12s} {r['robot']:5s}: reason={r['stop_v5_reason']:32s} wh_post={r['wh_post_count']:4d} wh_gap={r['wh_gap_max_around_sr_s']} wh_last_v={r['wh_last_rad_s']} settle_drift={r['post_settle_drift_m']} settle_w={r['post_settle_wheel_max_rad_s']} -> {r['classification']}")
    print("\n=== LOCALIZATION ERROR BREAKDOWN ===")
    for r in loc_rows:
        print(f"  {r['session']:12s} {r['robot']:5s}: init={r['init_err_m']} full={r['full_rmse_m']} exact={r['exact_tf_rmse_m']} fb={r['fallback_tf_rmse_m']} mov={r['moving_rmse_m']} stat={r['stationary_rmse_m']} max={r['max_err_m']}m >2m={r['pct_gt_2m']}% terra_end={r['terra_end_err_m']} odom_end={r['odom_end_err_m']} -> {r['classification']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
