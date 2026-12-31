#!/usr/bin/env python3
"""Task 44 P1: Strict independent separate-process replay verifier v3.

Closes ALL 8 new Task 44 P0.11 corruption classes on top of Task 43 v2:
  1. Missing ALL DISPATCHED events
  2. Replaced dispatch waypoint ID
  3. Missing terminal action UUID
  4. Changed terminal timestamp independently of summary
  5. Substituted terminal event session identity
  6. Fabricated aggregate waypoint counts
  7. Substituted robot identity
  8. Missing required ACCEPTED event for accepted/terminal goals
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from nav_supervisor import verify_sustained_stop  # noqa: E402
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402

TERM_WINDOW_IDS = frozenset({"SESSION_TERM", "GF_TERM", "B5_TERM"})
TERM_EVENT_TYPES = frozenset({"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"})


def _bounded_nearest(samples: list[tuple[float, ...]], t_target: float, max_dt_s: float):
    if not samples:
        return None, None
    best = min(samples, key=lambda s: abs(s[0] - t_target))
    dt = abs(best[0] - t_target)
    return (best if dt <= max_dt_s else None), dt


def verify_session_strict_v3(
    summary: dict[str, Any],
    run_dir: Path,
    *,
    tol_m: float = 0.05,
    max_assoc_dt_s: float = 0.5,
    time_tol_s: float = 0.05,
    bounds: tuple[float, float, float, float] = ALPHA_FULL_COLLISION_BOUNDS,
    require_sblp_evidence: bool = True,
) -> dict[str, Any]:
    exp_id = str(summary.get("exp_id", "unknown"))
    if summary.get("aborted_preflight"):
        return {"exp_id": exp_id, "ok": True, "aborted_preflight": True, "errors": [], "stop_verifier_executions": 0}

    ft_path = run_dir / "full_trace.json"
    sp_path = run_dir / "source_pose_samples.jsonl"
    if not ft_path.exists() or not sp_path.exists():
        return {"exp_id": exp_id, "ok": False, "errors": ["missing_trace_files"], "stop_verifier_executions": 0}

    errors: list[str] = []
    ft = json.loads(ft_path.read_text())
    p_raw = [json.loads(ln) for ln in sp_path.read_text().splitlines() if ln.strip()]
    p_all = [
        p for p in p_raw
        if p.get("src_sim_s") is not None
        and all(math.isfinite(float(p[k])) for k in ("src_sim_s", "x", "y"))
    ]
    if not p_all:
        return {"exp_id": exp_id, "ok": False, "errors": ["empty_or_nonfinite_pose_trace"], "stop_verifier_executions": 0}

    expected_robot = str(summary.get("robot_name", "alpha"))
    # P0.11 #7: verify robot identity across summary & pose trace if recorded
    trace_robots = {str(p.get("name")) for p in p_all if p.get("name")}
    if trace_robots and expected_robot not in trace_robots:
        errors.append(f"robot_identity_mismatch:summary={expected_robot},trace={sorted(trace_robots)}")
    if len(trace_robots) > 1:
        errors.append(f"mixed_robot_identities_in_pose_trace:{sorted(trace_robots)}")

    expected_session_id = str(summary.get("session_id") or exp_id)

    # 1. Path length strictly from raw source-stamped poses
    path_len = sum(
        math.hypot(float(p_all[i]["x"]) - float(p_all[i - 1]["x"]), float(p_all[i]["y"]) - float(p_all[i - 1]["y"]))
        for i in range(1, len(p_all))
    )
    if summary.get("path_length_gt_m") is None or not math.isfinite(float(summary["path_length_gt_m"])):
        errors.append("missing_or_nonfinite_path_length_summary")
    elif abs(path_len - float(summary["path_length_gt_m"])) > max(0.01, tol_m):
        errors.append(f"path_length_mismatch:replay={path_len:.4f},summary={summary.get('path_length_gt_m')}")

    # 2. Termination stop window + wheel histories
    stop_windows = ft.get("wp_stop_windows")
    if not isinstance(stop_windows, list) or len(stop_windows) == 0:
        errors.append("missing_termination_stop_window")
        stop_windows = []
    term_wins = [sw for sw in stop_windows if str(sw.get("wp_id")) in TERM_WINDOW_IDS]
    if len(term_wins) != 1:
        errors.append(f"expected_exactly_one_term_window:found={len(term_wins)}")

    wheel_cmp_raw = ft.get("wheel_cmp_hist")
    wheel_mag_raw = ft.get("wheel_mag_hist")
    if not wheel_cmp_raw or not wheel_mag_raw:
        errors.append("missing_or_empty_wheel_histories")
        wheel_cmp_hist, wheel_mag_hist = [], []
    else:
        wheel_cmp_hist = [(float(ts), {k: float(v) for k, v in d.items()}) for ts, d in wheel_cmp_raw]
        wheel_mag_hist = [(float(ts), float(mx)) for ts, mx in wheel_mag_raw]

    stop_execs = 0
    stop_replay_verdict = None
    stop_replay_reason = None
    if len(term_wins) == 1 and wheel_cmp_hist and wheel_mag_hist:
        sw = term_wins[0]
        gt_ch = [(float(s["src_sim_s"]), float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0))) for s in p_all]
        ch_win = [c for c in gt_ch if c[0] <= float(sw["t_eval"]) + 1e-6]
        wm_win = [w for w in wheel_mag_hist if w[0] <= float(sw["t_eval"]) + 1e-6]
        wc_win = [w for w in wheel_cmp_hist if w[0] <= float(sw["t_eval"]) + 1e-6]
        rep = verify_sustained_stop(
            wm_win, ch_win, float(sw["t_stop_req"]),
            eval_t=float(sw["t_eval"]),
            wheel_complete_hist=wc_win,
            chassis_stamp_source="gz_source_stamp",
        )
        stop_execs += 1
        stop_replay_verdict = bool(rep["verified_stopped"])
        stop_replay_reason = str(rep["reason"])
        if summary.get("term_stop_verified") is not None and stop_replay_verdict != bool(summary["term_stop_verified"]):
            errors.append(f"term_stop_verified_mismatch:replay={stop_replay_verdict},summary={summary.get('term_stop_verified')}")
        if summary.get("term_stop_reason") is not None and stop_replay_reason != str(summary["term_stop_reason"]):
            errors.append(f"term_stop_reason_mismatch:replay={stop_replay_reason},summary={summary.get('term_stop_reason')}")

    # 3. Polygon timeline
    poly_tl = ft.get("polygon_timeline")
    containment_replay = None
    if require_sblp_evidence:
        if not isinstance(poly_tl, list) or len(poly_tl) == 0:
            errors.append("missing_polygon_timeline")
        else:
            norm_tl = [(float(item["sim_t_s"]), [(float(v[0]), float(v[1])) for v in item["polygon"]], int(item["version"])) for item in poly_tl]
            s_pose = [{"sim_t_s": float(p["src_sim_s"]), "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in p_all]
            containment_replay = evaluate_trajectory_containment(s_pose, norm_tl, bounds=bounds)
            if summary.get("containment") and summary["containment"].get("all_samples_contained") is not None:
                if bool(containment_replay["all_samples_contained"]) != bool(summary["containment"]["all_samples_contained"]):
                    errors.append("containment_verdict_mismatch")

    # 4. Strict event-graph verification (closes ALL 8 Task 44 P0.11 corruptions!)
    is_prod_sblp = bool(summary.get("production_sblp", False))
    wp_results = summary.get("wp_results")
    if not isinstance(wp_results, list):
        errors.append("missing_wp_results")
        wp_results = []
    sblp_events = ft.get("sblp_events") or []

    # Check session_id and robot identity on every SBLP event
    for ev in sblp_events:
        ev_sid = ev.get("session_id")
        if is_prod_sblp and ev_sid is not None and str(ev_sid) != expected_session_id:
            errors.append(f"event_session_mismatch:{ev.get('event')}:{ev_sid}!={expected_session_id}")
        ev_rob = ev.get("robot_name")
        if ev_rob is not None and str(ev_rob) != expected_robot:
            errors.append(f"event_robot_mismatch:{ev.get('event')}:{ev_rob}!={expected_robot}")

    disp_by_wp: dict[str, dict[str, Any]] = {}
    acc_by_wp: dict[str, dict[str, Any]] = {}
    term_by_wp: dict[str, dict[str, Any]] = {}
    for ev in sblp_events:
        en = ev.get("event")
        wid = str(ev.get("wp_id") or "")
        if not wid:
            continue
        if en == "DISPATCHED":
            if wid in disp_by_wp:
                errors.append(f"duplicate_dispatch_event:{wid}")
            disp_by_wp[wid] = ev
        elif en == "ACCEPTED":
            if wid in acc_by_wp:
                errors.append(f"duplicate_accept_event:{wid}")
            acc_by_wp[wid] = ev
        elif en in TERM_EVENT_TYPES:
            if wid in term_by_wp:
                errors.append(f"duplicate_terminal_event:{wid}")
            term_by_wp[wid] = ev

    if is_prod_sblp:
        if len(wp_results) == 0:
            errors.append("empty_wp_results_in_production_sblp")
        if len(disp_by_wp) == 0:
            errors.append("missing_all_dispatch_events")
        if len(wp_results) != len(disp_by_wp):
            errors.append(f"wp_count_mismatch:summary={len(wp_results)},dispatched_events={len(disp_by_wp)}")
        # P0.11 #2: exact set match between dispatched wp_ids and summary wp_ids
        sum_wids = {str(w.get("wp_id", "")) for w in wp_results}
        if sum_wids != set(disp_by_wp.keys()):
            errors.append(f"dispatch_wp_id_set_mismatch:summary={sorted(sum_wids)},dispatched={sorted(disp_by_wp.keys())}")

    est_hist_raw = ft.get("est_map_hist") or []
    est_hist = [(float(e[0]), float(e[1]), float(e[2])) for e in est_hist_raw]
    gt_tuples = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all]

    seen_wp_ids: set[str] = set()
    seen_uuids: set[str] = set()
    re_counts = {"generated": 0, "succeeded": 0, "canceled": 0, "aborted": 0, "rejected": 0, "phys_1m": 0, "phys_2m": 0}
    wp_checks = []

    for wr in wp_results:
        wid = str(wr.get("wp_id", ""))
        if not wid:
            errors.append("missing_wp_id")
            continue
        if wid in seen_wp_ids:
            errors.append(f"duplicate_wp_result:{wid}")
        seen_wp_ids.add(wid)
        re_counts["generated"] += 1

        wc: dict[str, Any] = {"wp_id": wid, "errors": []}
        uid = wr.get("action_uuid") or wr.get("uuid")
        if is_prod_sblp and not uid:
            wc["errors"].append("missing_action_uuid")
        elif uid:
            if uid in seen_uuids:
                wc["errors"].append(f"duplicate_action_uuid:{uid}")
            seen_uuids.add(uid)

        dev = disp_by_wp.get(wid)
        aev = acc_by_wp.get(wid)
        tev = term_by_wp.get(wid)

        if is_prod_sblp:
            if dev is None:
                wc["errors"].append("missing_dispatch_event")
            if tev is None:
                wc["errors"].append("missing_terminal_event")
            else:
                # P0.11 #8: require ACCEPTED event for any non-REJECTED terminal goal!
                if str(tev.get("status")) != "REJECTED" and aev is None:
                    wc["errors"].append("missing_required_accept_event")
                # P0.11 #3: require action_uuid directly on terminal event for non-REJECTED goals!
                if str(tev.get("status")) != "REJECTED" and not tev.get("action_uuid"):
                    wc["errors"].append("missing_terminal_action_uuid")
                if tev.get("action_uuid") and uid and str(tev["action_uuid"]) != str(uid):
                    wc["errors"].append(f"uuid_mismatch_terminal:{uid}!={tev['action_uuid']}")
                if aev is not None and aev.get("action_uuid") and uid and str(aev["action_uuid"]) != str(uid):
                    wc["errors"].append(f"uuid_mismatch_accept:{uid}!={aev['action_uuid']}")
                if str(wr.get("status")) != str(tev.get("status")):
                    wc["errors"].append(f"status_mismatch:{wr.get('status')}!={tev.get('status')}")
                # P0.11 #4: verify terminal timestamp consistency independently!
                if tev.get("sim_t_s") is not None and wr.get("result_src_sim_s") is not None:
                    if abs(float(tev["sim_t_s"]) - float(wr["result_src_sim_s"])) > time_tol_s:
                        wc["errors"].append(f"terminal_timestamp_mismatch:ev={tev['sim_t_s']},summary={wr['result_src_sim_s']}")

        st_str = str(wr.get("status", ""))
        if st_str == "SUCCEEDED": re_counts["succeeded"] += 1
        elif st_str == "CANCELED": re_counts["canceled"] += 1
        elif st_str == "ABORTED": re_counts["aborted"] += 1
        elif st_str == "REJECTED": re_counts["rejected"] += 1

        gx, gy = float(wr["req_goal_xy"][0]), float(wr["req_goal_xy"][1])
        t_dis = wr.get("dispatch_src_sim_s")
        t_res = wr.get("result_src_sim_s")
        if t_res is None:
            wc["errors"].append("missing_result_timestamp")
        else:
            t_r = float(t_res)
            near_gt, dt_gt = _bounded_nearest(gt_tuples, t_r, max_assoc_dt_s)
            if near_gt is None:
                wc["errors"].append(f"unmatched_gt_pose:dt={dt_gt}")
            else:
                re_phys = math.hypot(near_gt[1] - gx, near_gt[2] - gy)
                wc["recomputed_phys_err_m"] = round(re_phys, 4)
                if re_phys <= 1.0: re_counts["phys_1m"] += 1
                if re_phys <= 2.0: re_counts["phys_2m"] += 1
                if wr.get("phys_err_m") is None or abs(re_phys - float(wr["phys_err_m"])) > tol_m:
                    wc["errors"].append(f"phys_err_mismatch:replay={re_phys:.4f},summary={wr.get('phys_err_m')}")

            if est_hist:
                near_est, dt_est = _bounded_nearest(est_hist, t_r, max_assoc_dt_s)
                if near_est is None:
                    wc["errors"].append(f"unmatched_est_pose:dt={dt_est}")
                else:
                    re_est = math.hypot(near_est[1] - gx, near_est[2] - gy)
                    wc["recomputed_est_err_m"] = round(re_est, 4)
                    if wr.get("est_err_m") is None or abs(re_est - float(wr["est_err_m"])) > max(0.15, tol_m):
                        wc["errors"].append(f"est_err_mismatch:replay={re_est:.4f},summary={wr.get('est_err_m')}")
                    if near_gt is not None:
                        re_ld = math.hypot(near_gt[1] - near_est[1], near_gt[2] - near_est[2])
                        if wr.get("loc_disc_m") is None or abs(re_ld - float(wr["loc_disc_m"])) > max(0.15, tol_m):
                            wc["errors"].append(f"loc_disc_mismatch:replay={re_ld:.4f},summary={wr.get('loc_disc_m')}")
            elif is_prod_sblp:
                wc["errors"].append("missing_est_map_hist")

            if t_dis is not None:
                w_poses = [p for p in gt_tuples if float(t_dis) <= p[0] <= t_r]
                if w_poses:
                    re_act = min(math.hypot(p[1] - gx, p[2] - gy) for p in w_poses)
                    if wr.get("phys_closest_m") is not None and abs(re_act - float(wr["phys_closest_m"])) > max(0.05, tol_m):
                        wc["errors"].append(f"closest_action_mismatch:replay={re_act:.4f},summary={wr.get('phys_closest_m')}")
            re_lc = min(math.hypot(p[1] - gx, p[2] - gy) for p in gt_tuples)
            if wr.get("phys_closest_lifecycle_m") is not None and abs(re_lc - float(wr["phys_closest_lifecycle_m"])) > tol_m:
                wc["errors"].append(f"closest_lifecycle_mismatch:replay={re_lc:.4f},summary={wr.get('phys_closest_lifecycle_m')}")

        if wc["errors"]:
            errors.extend([f"{wid}:{e}" for e in wc["errors"]])
        wp_checks.append(wc)

    # P0.11 #6: Reject fabricated aggregate waypoint counts!
    if is_prod_sblp:
        for sum_k, re_k in [
            ("waypoints_generated", "generated"),
            ("waypoints_succeeded", "succeeded"),
            ("waypoints_canceled", "canceled"),
            ("waypoints_aborted", "aborted"),
            ("waypoints_phys_1m", "phys_1m"),
            ("waypoints_phys_2m", "phys_2m"),
        ]:
            if sum_k in summary and int(summary[sum_k]) != re_counts[re_k]:
                errors.append(f"aggregate_count_mismatch:{sum_k}:summary={summary[sum_k]},replay={re_counts[re_k]}")

    return {
        "exp_id": exp_id,
        "fixture": summary.get("fixture"),
        "ok": len(errors) == 0,
        "errors": errors,
        "stop_verifier_executions": stop_execs,
        "stop_replay_verified": stop_replay_verdict,
        "stop_replay_reason": stop_replay_reason,
        "recomputed_counts": re_counts,
        "path_replay_m": round(path_len, 4),
        "gt_samples": len(p_all),
        "wp_checks": wp_checks,
        "containment_replay": containment_replay,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task44_replay_verify.py <run_dir>", file=sys.stderr)
        raise SystemExit(2)
    rdir = Path(sys.argv[1])
    summ = json.loads((rdir / "summary.json").read_text())
    res = verify_session_strict_v3(summ, rdir)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res.get("ok") else 1)
