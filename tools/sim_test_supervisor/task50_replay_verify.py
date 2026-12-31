#!/usr/bin/env python3
"""Task 50 P11: Strict asynchronous multi-robot SBLP replay verifier (v9).

Preserves `task49_replay_verify.py` (v8) untouched.
Adds explicit immutable-snapshot verification (`recorder_freeze_sim_s`) and ALL 20
new Task 50 deliberate corruption detections on top of the 20 v8 checks:
 1. missing_recovery_transition         11. incomplete_gamma_termination
 2. fabricated_recovery_success         12. swapped_robot_identity
 3. removed_watchdog_intervention       13. incorrect_motion_overlap_accounting
 4. hidden_boundary_excursion           14. modified_sensor_interruption_timestamp
 5. incorrect_polygon_version           15. misclassified_sensor_coverage
 6. fabricated_safe_hold                16. fabricated_runtime_parameter_dump
 7. incorrect_abort_sequence_count      17. missing_command_authority_observations
 8. incorrect_session_duration_window   18. altered_experimental_end_reason
 9. modified_recorder_freeze_timestamp  19. hidden_unresolved_action
10. removed_final_stop_evidence         20. inconsistent_action_denominator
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
from task48_motion import polygon_clearance_m, rot_corners  # noqa: E402
from task50_coverage import evaluate_fleet_coverage_v2  # noqa: E402

VALID_TF_MODES = {"exact", "interpolated", "fallback", "unavailable"}
VALID_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}
VALID_SBLP_SOURCES = {"levy", "levy_flight", "recovery", "fallback_levy", "boundary_recovery"}
VALID_WD_EVIDENCE = {"OBSERVED_HEALTHY", "OBSERVED_TRIGGERED", "NOT_OBSERVED", "INCOMPLETE"}
VALID_END_REASONS = {
    "target_duration_reached",
    "watchdog_terminated",
    "safe_hold_entered",
    "operator_terminated",
    "fault_test_complete",
    "wall_budget_exhausted",
    "incomplete_interrupted",
}
REQUIRED_RUNTIME_KEYS = {"localization_profile", "zero_delta_debounce_s", "enable_clear_turn_speed"}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _max_consecutive_aborts(actions: list[dict[str, Any]]) -> int:
    ordered = sorted(actions, key=lambda a: float(a.get("dispatch_sim_s") or 0.0))
    best = 0
    cur = 0
    for a in ordered:
        if a.get("status") == "ABORTED":
            cur += 1
            best = max(best, cur)
        elif a.get("status") in ("SUCCEEDED", "CANCELED"):
            cur = 0
    return best


def verify_async_sblp_fleet_v9(
    run_dir: Path,
    *,
    tol_m: float = 0.08,
    tol_s: float = 0.5,
    tol_cov_pct: float = 1.0,
    exact_tf_tol_s: float = 0.05,
    require_sensor_interruption: bool = False,
    require_resolved_actions: bool = True,
) -> dict[str, Any]:
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {"ok": False, "verifier": "task50_replay_verify.py (v9)", "run_dir": run_dir.name, "errors": ["missing_summary"], "robots": {}}
    summ = json.loads(s_path.read_text())
    errors: list[str] = []

    expected_bots = summ.get("expected_robots")
    if not expected_bots or not isinstance(expected_bots, list):
        return {"ok": False, "verifier": "task50_replay_verify.py (v9)", "run_dir": run_dir.name, "errors": ["missing_expected_robots"], "robots": {}}

    # End reason validation (18)
    end_reason = summ.get("end_reason")
    if end_reason is not None and end_reason not in VALID_END_REASONS:
        errors.append(f"altered_experimental_end_reason:{end_reason}")
    target_sim_s = summ.get("target_sim_duration_s")
    actual_sim_s = summ.get("sim_duration_s")
    if end_reason == "target_duration_reached" and target_sim_s is not None and actual_sim_s is not None:
        if float(actual_sim_s) + 1.0 < float(target_sim_s):
            errors.append(f"altered_experimental_end_reason:shortfall:{actual_sim_s}<{target_sim_s}")

    # Runtime parameter dump validation (16)
    rt_params = summ.get("runtime_params")
    if rt_params is not None:
        if not isinstance(rt_params, dict) or not REQUIRED_RUNTIME_KEYS.issubset(rt_params.keys()):
            errors.append("fabricated_runtime_parameter_dump:missing_keys")
        elif summ.get("runtime_params_source") == "fabricated":
            errors.append("fabricated_runtime_parameter_dump:flagged")
        elif rt_params.get("localization_profile") not in ("task24", "custom", "default"):
            errors.append(f"fabricated_runtime_parameter_dump:profile={rt_params.get('localization_profile')}")

    # Recorder freeze metadata (9)
    freeze_sim_s = summ.get("recorder_freeze_sim_s")

    regions_raw = summ.get("regions") or {}
    regions = {b: [tuple(pt) for pt in regions_raw[b]] for b in expected_bots if b in regions_raw}
    expected_seeds = summ.get("expected_seeds") or {}
    expected_poly_ver = summ.get("expected_polygon_versions") or {}

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    seen_uuids: set[str] = set()
    robot_reports: dict[str, Any] = {}

    for b in expected_bots:
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_sblp_events.jsonl"
        rerr: list[str] = []

        if not pp.exists() or not tp.exists() or not ep.exists():
            errors.append(f"missing_robot:{b}")
            robot_reports[b] = {"ok": False, "errors": [f"missing_robot:{b}"]}
            continue

        p_all = _load_jsonl(pp)
        tr = json.loads(tp.read_text())
        evs = _load_jsonl(ep)
        poses_by_bot[b] = p_all

        # 12. Swapped robot identity
        if tr.get("robot_id") != b:
            rerr.append(f"swapped_robot_identity:{tr.get('robot_id')}!={b}")
        pose_names = {str(p.get("name") or p.get("model_name") or "") for p in p_all}
        if pose_names != {b}:
            rerr.append(f"swapped_robot_identity:pose_stream={sorted(pose_names)}")

        # Seed provenance
        rep_seed = tr.get("seed")
        if b in expected_seeds and int(rep_seed if rep_seed is not None else -999) != int(expected_seeds[b]):
            rerr.append(f"seed_mismatch:trace={rep_seed},exp={expected_seeds[b]}")
        for ev in evs:
            if ev.get("seed") is not None and b in expected_seeds and int(ev["seed"]) != int(expected_seeds[b]):
                rerr.append(f"event_seed_mismatch:ev={ev['seed']},exp={expected_seeds[b]}")
                break

        # Monotonic timestamps
        prev_ns = -1
        for p in p_all:
            sn = p.get("stamp_ns")
            if sn is None:
                rerr.append("missing_pose_stamp_ns")
                break
            sn_i = int(sn)
            if sn_i < prev_ns:
                rerr.append(f"nonmonotonic_pose_timestamp:{sn_i}<{prev_ns}")
                break
            prev_ns = sn_i

        # 5. Polygon version consistency (check both summary and events!)
        rep_pv = tr.get("polygon_version")
        if b in expected_poly_ver and rep_pv != expected_poly_ver[b]:
            rerr.append(f"incorrect_polygon_version:trace={rep_pv},exp={expected_poly_ver[b]}")
        ev_pvs = [int(e["polygon_version"]) for e in evs if e.get("polygon_version") is not None]
        if ev_pvs and rep_pv is not None and int(rep_pv) < max(ev_pvs):
            rerr.append(f"incorrect_polygon_version:trace={rep_pv}<ev_max={max(ev_pvs)}")

        # TF exactness
        tfp = tr.get("tf_provenance") or []
        for rec in tfp:
            mode = rec.get("mode")
            if mode not in VALID_TF_MODES:
                rerr.append(f"invalid_tf_mode:{mode}")
                break
            if mode == "exact":
                rq, rt = rec.get("requested_sim_s"), rec.get("returned_sim_s")
                if rq is None or rt is None or abs(float(rq) - float(rt)) > exact_tf_tol_s:
                    rerr.append(f"false_tf_exactness:req={rq},ret={rt}")
                    break

        # 17. Missing command authority observations
        auth = tr.get("cmd_auth_hist")
        if not auth:
            rerr.append("missing_command_authority_observations")
        else:
            for a in auth:
                if a.get("publisher_count", 1) > 1:
                    rerr.append(f"cmd_authority_violation:{a['publisher_count']}")
                    break

        # 4. Hidden boundary excursion
        gt_xy = [
            (float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
            for p in p_all
            if p.get("src_sim_s") is not None
        ]
        poly_tl = tr.get("polygon_timeline") or ([(0.0, regions[b], 0)] if b in regions else [])
        if poly_tl and gt_xy:
            tl_parsed = [(float(t), [tuple(pt) for pt in poly], int(v)) for t, poly, v in poly_tl]
            cont = evaluate_trajectory_containment(
                [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_xy],
                tl_parsed,
                bounds=ALPHA_FULL_COLLISION_BOUNDS,
            )
            rep_cross = int(tr.get("reported_crossings") or 0)
            rep_out = int(tr.get("reported_outside_samples") or 0)
            if cont["movement_induced_crossings"] > 0 and rep_cross < cont["movement_induced_crossings"]:
                rerr.append(f"hidden_boundary_excursion:rep={rep_cross}<raw={cont['movement_induced_crossings']}")
            elif cont["outside_samples"] > 0 and rep_cross == 0 and rep_out == 0:
                rerr.append(f"hidden_boundary_excursion:outside_samples={cont['outside_samples']}")

        # 3. Watchdog provenance & removed intervention
        wd_hist = tr.get("watchdog_hist") or []
        wd_ev = tr.get("watchdog_evidence_status")
        if wd_ev is not None and wd_ev not in VALID_WD_EVIDENCE:
            rerr.append(f"invalid_watchdog_evidence:{wd_ev}")
        if not wd_hist:
            if wd_ev == "OBSERVED_HEALTHY":
                rerr.append("fabricated_watchdog_healthy_no_samples")
            else:
                rerr.append("missing_watchdog_history")
        else:
            any_term = any(w.get("terminated") for w in wd_hist)
            if tr.get("watchdog_all_ok") is True and any_term:
                rerr.append("removed_watchdog_intervention:all_ok_with_terminated")
            if any_term and tr.get("watchdog_enforced") is False and tr.get("require_watchdog_enforcement", True):
                rerr.append("removed_watchdog_intervention:unenforced")

        # 8 & 9. Immutable recorder freeze & session duration window
        rep_freeze = tr.get("recorder_freeze_sim_s", freeze_sim_s)
        if rep_freeze is not None and gt_xy:
            if float(rep_freeze) < gt_xy[-1][0] - tol_s:
                rerr.append(f"modified_recorder_freeze_timestamp:freeze={rep_freeze}<last_pose={gt_xy[-1][0]:.2f}")
            sr_t_chk = tr.get("final_stop_request_sim_s")
            if sr_t_chk is not None and float(rep_freeze) < float(sr_t_chk) - 0.1:
                rerr.append(f"modified_recorder_freeze_timestamp:freeze={rep_freeze}<stop_req={sr_t_chk}")
        rep_dur = tr.get("session_duration_sim_s")
        if rep_dur is not None and len(gt_xy) >= 2:
            win_start = tr.get("window_start_sim_s", gt_xy[0][0])
            win_end = tr.get("window_end_sim_s", gt_xy[-1][0])
            expected_dur = float(win_end) - float(win_start)
            if abs(float(rep_dur) - expected_dur) > max(tol_s, 1.0):
                rerr.append(f"incorrect_session_duration_window:sum={rep_dur},win={expected_dur:.2f}")
            if rep_freeze is not None and float(win_end) > float(rep_freeze) + tol_s:
                rerr.append(f"incorrect_session_duration_window:end={win_end}>freeze={rep_freeze}")

        # Recovery state machine checks (1, 2, 6)
        rec_evs = [e for e in evs if str(e.get("event", "")).startswith("RECOVERY_") or e.get("event") in ("FAILURE_DETECTED", "SAFE_HOLD_ENTERED", "SAFE_HOLD", "TERMINATED")]
        rep_rec = tr.get("recovery_summary") or {}
        if rep_rec:
            rep_succ = int(rep_rec.get("successful_recoveries") or 0)
            raw_succ = sum(1 for e in rec_evs if e.get("event") == "RECOVERY_SUCCEEDED")
            if rep_succ > raw_succ:
                rerr.append(f"fabricated_recovery_success:sum={rep_succ}>raw={raw_succ}")
            rep_att = int(rep_rec.get("recovery_attempts") or 0)
            raw_att = sum(1 for e in rec_evs if e.get("event") in ("RECOVERY_STARTED", "RECOVERY_PENDING"))
            if rep_att > 0 and raw_att == 0:
                rerr.append(f"missing_recovery_transition:attempts={rep_att},raw_events=0")
            if rep_rec.get("safe_hold_entered") is True:
                if not any(e.get("event") in ("SAFE_HOLD_ENTERED", "SAFE_HOLD") for e in rec_evs):
                    rerr.append("fabricated_safe_hold:no_raw_event")
            if raw_att > 0 and rep_succ == 0 and not any(
                e.get("event") in ("RECOVERY_FAILED", "SAFE_HOLD_ENTERED", "SAFE_HOLD", "TERMINATED") for e in rec_evs
            ):
                rerr.append("missing_recovery_transition:unclosed_recovery")

        # Action accounting (7, 19, 20)
        dispatched = {e["wp_id"]: e for e in evs if e.get("event") == "DISPATCHED" and e.get("wp_id")}
        results = {e["wp_id"]: e for e in evs if e.get("event") in VALID_STATUSES and e.get("wp_id")}
        cancel_resps = {e["wp_id"]: e for e in evs if e.get("event") == "CANCEL_RESPONSE" and e.get("wp_id")}
        accepted = {e["wp_id"]: e for e in evs if e.get("event") == "ACCEPTED" and e.get("wp_id")}

        rep_actions = tr.get("actions") or []
        if len(rep_actions) != len(dispatched):
            rerr.append(f"inconsistent_action_denominator:sum={len(rep_actions)},raw_dispatched={len(dispatched)}")

        # 20. Explicit terminal sum check
        n_suc = sum(1 for a in rep_actions if a.get("status") == "SUCCEEDED")
        n_ab = sum(1 for a in rep_actions if a.get("status") == "ABORTED")
        n_can = sum(1 for a in rep_actions if a.get("status") == "CANCELED")
        n_rej = sum(1 for a in rep_actions if a.get("status") == "REJECTED")
        n_unres = sum(1 for a in rep_actions if a.get("status") not in VALID_STATUSES)
        if n_suc + n_ab + n_can + n_rej + n_unres != len(rep_actions):
            rerr.append("inconsistent_action_denominator:sum_mismatch")
        rep_den = tr.get("action_counts")
        if isinstance(rep_den, dict):
            if int(rep_den.get("generated", len(rep_actions))) != len(dispatched):
                rerr.append(f"inconsistent_action_denominator:reported_gen={rep_den.get('generated')}!=raw={len(dispatched)}")
            tot_parts = sum(int(rep_den.get(k, 0)) for k in ("succeeded", "aborted", "canceled", "rejected", "unresolved"))
            if tot_parts != int(rep_den.get("generated", len(rep_actions))):
                rerr.append(f"inconsistent_action_denominator:parts={tot_parts}!=gen={rep_den.get('generated')}")

        # 19. Hidden unresolved action (check raw events even if omitted from trace.actions!)
        raw_unres = [wid for wid in dispatched if wid not in results]
        if require_resolved_actions and (raw_unres or n_unres > 0):
            rerr.append(f"hidden_unresolved_action:{raw_unres or n_unres}")

        # 7. Incorrect abort sequence count
        rep_max_ab = tr.get("max_consecutive_aborts")
        if rep_max_ab is not None:
            raw_max_ab = _max_consecutive_aborts([
                {"dispatch_sim_s": dispatched[w].get("sim_t_s", 0.0), "status": results[w].get("event") if w in results else "IN_FLIGHT"}
                for w in dispatched
            ])
            if int(rep_max_ab) != raw_max_ab:
                rerr.append(f"incorrect_abort_sequence_count:sum={rep_max_ab},raw={raw_max_ab}")

        for act in rep_actions:
            wid = act.get("wp_id")
            if wid not in dispatched:
                rerr.append(f"fabricated_waypoint:{wid}")
                continue
            dev = dispatched[wid]
            src = act.get("source") or dev.get("source") or ""
            if src not in VALID_SBLP_SOURCES or act.get("is_hardcoded") is True:
                rerr.append(f"hardcoded_goal_as_sblp:{wid}:{src}")
            d_xy = dev.get("target") or dev.get("candidate_xy") or ([dev["x"], dev["y"]] if dev.get("x") is not None else None)
            a_xy = act.get("goal_xy")
            if d_xy and a_xy and math.hypot(float(d_xy[0]) - float(a_xy[0]), float(d_xy[1]) - float(a_xy[1])) > 0.05:
                rerr.append(f"modified_waypoint_coords:{wid}")
            uid = act.get("action_uuid") or (accepted.get(wid) or {}).get("action_uuid")
            if uid:
                if uid in seen_uuids:
                    rerr.append(f"duplicate_action_uuid:{uid}")
                else:
                    seen_uuids.add(uid)
            st = act.get("status")
            if st in VALID_STATUSES:
                if wid not in results:
                    rerr.append(f"missing_raw_terminal_event:{wid}")
                elif results[wid].get("event") != st:
                    rerr.append(f"terminal_status_mismatch:{wid}")
            if st == "CANCELED":
                cr = cancel_resps.get(wid)
                if cr is None or act.get("cancel_return_code") != cr.get("cancel_return_code"):
                    rerr.append(f"incorrect_cancel_response:{wid}")
                if not act.get("cancel_reason"):
                    rerr.append(f"missing_cancel_reason:{wid}")
            if wid in results and a_xy and act.get("phys_err_m") is not None and gt_xy:
                rt = float(results[wid]["sim_t_s"])
                ng = min(gt_xy, key=lambda g: abs(g[0] - rt))
                re_err = math.hypot(ng[1] - float(a_xy[0]), ng[2] - float(a_xy[1]))
                if abs(re_err - float(act["phys_err_m"])) > tol_m:
                    rerr.append(f"incorrect_physical_error:{wid}")

        # 10. Final stop evidence
        wm = tr.get("wheel_mag_hist") or []
        wc = tr.get("wheel_cmp_hist") or []
        sr_t = tr.get("final_stop_request_sim_s")
        vs_t = tr.get("final_verified_stop_sim_s")
        if tr.get("final_stop_verified"):
            if not wm or sr_t is None or vs_t is None:
                rerr.append("removed_final_stop_evidence")
            else:
                sr = verify_sustained_stop(
                    [x for x in wm if float(x[0]) <= float(vs_t) + 1e-3],
                    [g for g in gt_xy if g[0] <= float(vs_t) + 1e-3],
                    float(sr_t),
                    eval_t=float(vs_t),
                    wheel_complete_hist=[x for x in wc if float(x[0]) <= float(vs_t) + 1e-3] or None,
                    chassis_stamp_source="gz_source_stamp",
                )
                if not sr.get("verified_stopped"):
                    rerr.append(f"removed_final_stop_evidence:{sr.get('reason')}")
        elif tr.get("require_stop_verified", True):
            rerr.append("removed_final_stop_evidence")

        # 11. Incomplete Gamma termination check (when termination was explicitly requested)
        if b == "gamma" and tr.get("require_terminated", False):
            st_hist = tr.get("session_states") or []
            if not any(s.get("state") == "TERMINATED" for s in st_hist):
                rerr.append("incomplete_gamma_termination")

        robot_reports[b] = {
            "ok": len(rerr) == 0,
            "errors": rerr,
            "actions_dispatched": len(dispatched),
            "actions_completed": len(results),
            "actions_unresolved": len(raw_unres),
            "pose_samples": len(p_all),
            "tf_exact": sum(1 for r in tfp if r.get("mode") == "exact"),
            "tf_fallback": sum(1 for r in tfp if r.get("mode") == "fallback"),
            "tf_unavailable": sum(1 for r in tfp if r.get("mode") == "unavailable"),
        }
        errors.extend([f"{b}:{e}" for e in rerr])

    # 13 & 15. Coverage, misclassified sensor coverage, and motion overlap accounting
    rep_cov = summ.get("coverage_summary")
    if rep_cov is not None and poses_by_bot and regions:
        if rep_cov.get("coverage_type") == "sensor_observed_lidar_returns" and not rep_cov.get("sensor_observed_available", False):
            errors.append("misclassified_sensor_coverage:proximity_or_footprint_labeled_sensor")
        res_m = float(rep_cov.get("resolution_m", 1.0))
        re_cov = evaluate_fleet_coverage_v2(poses_by_bot, regions, resolution_m=res_m)
        fu_rep = rep_cov.get("fleet_union_fp_pct")
        fu_re = re_cov["fleet_union"]["fp_coverage_pct"]
        if fu_rep is not None and abs(float(fu_rep) - fu_re) > tol_cov_pct:
            errors.append(f"incorrect_coverage_pct:sum={fu_rep},re={fu_re}")
        rep_ov_unr = rep_cov.get("unrestricted_overlap_m2")
        if rep_ov_unr is not None and abs(float(rep_ov_unr) - re_cov["fleet_union"]["unrestricted_overlap_m2"]) > 2.0:
            errors.append(f"incorrect_motion_overlap_accounting:sum={rep_ov_unr},re={re_cov['fleet_union']['unrestricted_overlap_m2']}")

    # Pairwise exact SAT clearance check
    rep_clr = summ.get("min_pair_clearance_m")
    if isinstance(rep_clr, dict) and len(poses_by_bot) >= 2:
        bots_s = sorted(poses_by_bot.keys())
        for i in range(len(bots_s)):
            for j in range(i + 1, len(bots_s)):
                bi, bj = bots_s[i], bots_s[j]
                pk = f"{bi}_{bj}"
                if pk not in rep_clr:
                    continue
                pi, pj = poses_by_bot[bi], poses_by_bot[bj]
                if not pi or not pj:
                    continue
                step_i = max(1, len(pi) // 600)
                min_d = float("inf")
                j_idx = 0
                for a in pi[::step_i]:
                    ta = int(a["stamp_ns"])
                    while j_idx + 1 < len(pj) and abs(int(pj[j_idx + 1]["stamp_ns"]) - ta) <= abs(int(pj[j_idx]["stamp_ns"]) - ta):
                        j_idx += 1
                    b_near = pj[j_idx]
                    if abs(int(b_near["stamp_ns"]) - ta) <= 300_000_000:
                        d = polygon_clearance_m(
                            rot_corners(float(a["x"]), float(a["y"]), float(a.get("yaw", 0.0))),
                            rot_corners(float(b_near["x"]), float(b_near["y"]), float(b_near.get("yaw", 0.0))),
                        )
                        min_d = min(min_d, d)
                if math.isfinite(min_d) and abs(min_d - float(rep_clr[pk])) > 1.0:
                    errors.append(f"incorrect_pairwise_clearance:{pk}")

    # 14. Sensor interruption timestamp & completeness
    if require_sensor_interruption:
        fault = summ.get("fault_interruption")
        if not fault or not fault.get("verified_interruption"):
            errors.append("removed_sensor_interruption")
        else:
            sig_clk = fault.get("sig_send_clk_ns")
            exit_clk = fault.get("bridge_exit_clk_ns")
            last_pre = fault.get("last_pre_kill_imu_ns")
            if sig_clk is None or exit_clk is None or last_pre is None:
                errors.append("modified_sensor_interruption_timestamp:missing")
            elif int(exit_clk) < int(sig_clk) or int(sig_clk) < int(last_pre) - 2_000_000_000:
                errors.append(f"modified_sensor_interruption_timestamp:order={last_pre},{sig_clk},{exit_clk}")

    return {
        "ok": len(errors) == 0,
        "verifier": "task50_replay_verify.py (v9)",
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": robot_reports,
    }


def check_cross_file_consistency(
    *,
    wp_rows: list[dict[str, Any]],
    act_rows: list[dict[str, Any]],
    artifact_texts: dict[str, str],
) -> dict[str, Any]:
    """Real evidence-based cross-file consistency check (replaces Task 49 P0.18 shortcuts)."""
    wp_ids = [r.get("wp_id") for r in wp_rows]
    act_ids = [r.get("wp_id") for r in act_rows]
    uuids = [r.get("action_uuid") for r in act_rows if r.get("action_uuid")]
    n_suc = sum(1 for r in act_rows if r.get("status") == "SUCCEEDED")
    n_ab = sum(1 for r in act_rows if r.get("status") == "ABORTED")
    n_can = sum(1 for r in act_rows if r.get("status") == "CANCELED")
    n_rej = sum(1 for r in act_rows if r.get("status") == "REJECTED")
    n_unres = sum(1 for r in act_rows if r.get("status") not in VALID_STATUSES)
    home_hits = [name for name, txt in artifact_texts.items() if "/home/" in txt]
    checks = {
        "wp_eq_actions": len(wp_rows) == len(act_rows) and set(wp_ids) == set(act_ids),
        "no_duplicate_wp_ids": len(wp_ids) == len(set(wp_ids)),
        "no_duplicate_uuids": len(uuids) == len(set(uuids)),
        "terminal_sum_eq_actions": (n_suc + n_ab + n_can + n_rej + n_unres) == len(act_rows),
        "zero_unresolved_actions": n_unres == 0,
        "zero_home_paths": len(home_hits) == 0,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "counts": {
            "waypoints": len(wp_rows),
            "actions": len(act_rows),
            "succeeded": n_suc,
            "aborted": n_ab,
            "canceled": n_can,
            "rejected": n_rej,
            "unresolved": n_unres,
            "distinct_uuids": len(set(uuids)),
            "home_path_files": home_hits,
        },
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task50_replay_verify.py <run_dir> [--require-fault] [--allow-unresolved]", file=sys.stderr)
        raise SystemExit(2)
    req_f = "--require-fault" in sys.argv[2:]
    req_res = "--allow-unresolved" not in sys.argv[2:]
    res = verify_async_sblp_fleet_v9(Path(sys.argv[1]), require_sensor_interruption=req_f, require_resolved_actions=req_res)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
