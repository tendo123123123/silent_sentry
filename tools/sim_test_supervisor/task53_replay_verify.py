#!/usr/bin/env python3
"""Task 53 P1.6: Strict Independent Replay Verifier (v12).

Preserves v8, v9, v10, and v11 completely untouched.
Reconstructs everything directly from raw evidence and NEVER trusts existing pass flags
or derived summaries. Explicitly rejects ALL 15 Task 53 P0.5 corruption cases plus
additional edge cases:
  1. Endpoint value mismatch vs recomputed bracketed GT physical error.
  2. Action status mismatch between event log and trace.
  3. Missing or duplicate action UUID on accepted/terminal actions.
  4. Missing mandatory SBLP event file.
  5. final_stop_verified=True without post-stop wheel samples (all 4 wheels).
  6. Missing post-stop chassis pose samples.
  7. Missing result timestamp on terminal actions.
  8. Missing goal coordinates on dispatched/terminal actions.
  9. Fabricated positive recovery progress (missing anchor or non-positive disp).
 10. Missing physical_error field on terminal action with valid GT & goal.
 11. Duplicate or reversed pose timestamps.
 12. Incorrect numerical fleet availability (exact event-interval recomputation).
 13. Fabricated geofence clearance / crossing count mismatch.
 14. Incorrect coverage union (> sum of parts or > assigned area or unavailable area > 0).
 15. Missing expected robot from summary / trace / fleet availability.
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
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402
from task51_replay_verify import full_res_min_pairwise_clearance  # noqa: E402
from task53_measurement import (  # noqa: E402
    compute_exact_fleet_patrol_availability,
    compute_exact_operational_durations,
    physical_error_at_ns,
)

REQUIRED_WHEELS = (
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def verify_async_sblp_fleet_v12(
    run_dir: Path,
    *,
    require_sensor_archive: bool = False,
    max_gap_ns: int = 250_000_000,
    endpoint_tol_m: float = 0.05,
    wheel_stop_thresh_rads: float = 0.05,
    chassis_stop_disp_m: float = 0.05,
    fleet_avail_tol_s: float = 0.25,
) -> dict[str, Any]:
    errors: list[str] = []
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {
            "ok": False,
            "verifier": "task53_replay_verify.py (v12)",
            "run_dir": run_dir.name,
            "errors": ["missing_summary_json"],
            "robots": {},
        }
    summ = json.loads(s_path.read_text())
    bots = summ.get("expected_robots") or []
    if not bots:
        return {
            "ok": False,
            "verifier": "task53_replay_verify.py (v12)",
            "run_dir": run_dir.name,
            "errors": ["missing_expected_robots"],
            "robots": {},
        }
    if summ.get("sim_duration_s") is not None and float(summ["sim_duration_s"]) < 0:
        errors.append("negative_experiment_duration")

    # P0.5 #15: expected robot presence in regions & summaries
    regions = summ.get("regions") or {}
    for b in bots:
        if b not in regions:
            errors.append(f"missing_expected_robot_region:{b}")

    # P0.5 #14: Coverage union consistency
    sc = summ.get("sensor_coverage_summary") or {}
    if isinstance(sc, dict) and sc:
        avail = bool(sc.get("available"))
        obs_m2 = sc.get("observed_union_in_region_m2")
        assigned = sc.get("assigned_area_m2")
        if not avail and obs_m2 not in (None, 0, 0.0):
            errors.append(f"fabricated_observed_area_unavailable:{obs_m2}")
        if assigned is not None and obs_m2 is not None and float(obs_m2) > float(assigned) + 1e-3:
            errors.append(f"coverage_exceeds_assigned:{obs_m2}>{assigned}")
        pr_sc = sc.get("per_robot") or {}
        if avail and pr_sc and obs_m2 is not None:
            ind_vals = [
                float(
                    next(
                        (
                            v.get(k)
                            for k in (
                                "projected_union_in_region_m2",
                                "observed_total_in_region_m2",
                                "observed_union_in_region_m2",
                                "observed_in_region_m2",
                            )
                            if v.get(k) is not None
                        ),
                        0.0,
                    )
                )
                for v in pr_sc.values()
            ]
            if ind_vals:
                if float(obs_m2) > sum(ind_vals) + 1e-2:
                    errors.append(f"coverage_union_exceeds_sum:{obs_m2}>{sum(ind_vals):.2f}")
                if float(obs_m2) + 1e-2 < max(ind_vals):
                    errors.append(f"coverage_union_less_than_max_robot:{obs_m2}<{max(ind_vals):.2f}")
        if require_sensor_archive:
            for b in bots:
                if not (run_dir / f"{b}_lidar_scans.npz").exists():
                    errors.append(f"{b}:missing_sensor_archive")

    cov_s = summ.get("coverage_summary") or {}
    if isinstance(cov_s, dict) and cov_s.get("fleet_union_m2") is not None:
        fu_m2 = float(cov_s["fleet_union_m2"])
        pr_cov = cov_s.get("per_robot") or {}
        ind_fp = [float(v.get("unique_fp_area_m2", 0.0) or 0.0) for v in pr_cov.values()]
        if ind_fp:
            if fu_m2 > sum(ind_fp) + 1e-2:
                errors.append(f"fp_coverage_union_exceeds_sum:{fu_m2}>{sum(ind_fp):.2f}")
            if fu_m2 + 1e-2 < max(ind_fp):
                errors.append(f"fp_coverage_union_less_than_max_robot:{fu_m2}<{max(ind_fp):.2f}")

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    timelines_by_bot: dict[str, list[tuple[float, str]]] = {}
    wd_stop_by_bot: dict[str, float | None] = {}
    term_by_bot: dict[str, float | None] = {}
    robot_reports: dict[str, Any] = {}
    ws_list: list[float] = []
    we_list: list[float] = []

    for b in bots:
        r_errs: list[str] = []
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not pp.exists():
            r_errs.append("missing_pose_file")
        if not tp.exists():
            r_errs.append("missing_trace_file")
        # P0.5 #4: Mandatory SBLP event file
        if not ep.exists():
            r_errs.append("missing_sblp_events_file")
        if r_errs:
            errors.extend(f"{b}:{e}" for e in r_errs)
            robot_reports[b] = {"ok": False, "errors": r_errs}
            continue

        poses = [p for p in _load_jsonl(pp) if p.get("stamp_ns") is not None]
        poses_by_bot[b] = poses
        tr = json.loads(tp.read_text())
        evs = _load_jsonl(ep)

        if tr.get("robot_id") != b:
            r_errs.append(f"robot_id_mismatch:{tr.get('robot_id')}!={b}")

        # P0.5 #11: Duplicate OR reversed pose timestamps
        pose_stamps = [int(p["stamp_ns"]) for p in poses]
        dups = 0
        revs = 0
        for i in range(1, len(pose_stamps)):
            t_prev, t_cur = pose_stamps[i - 1], pose_stamps[i]
            if t_cur == t_prev:
                dups += 1
            elif t_cur < t_prev:
                revs += 1
        if dups > 0:
            r_errs.append(f"duplicate_pose_timestamps:{dups}")
        if revs > 0:
            r_errs.append(f"pose_timestamp_reversal:{revs}")
        mono_ok = (dups == 0 and revs == 0)

        # Build event maps for strict cross-file equality
        ev_disp: dict[str, dict[str, Any]] = {}
        ev_acc: dict[str, dict[str, Any]] = {}
        ev_term: dict[str, dict[str, Any]] = {}
        for e in evs:
            ev_name = e.get("event")
            wid = e.get("wp_id")
            if not wid:
                continue
            if ev_name == "DISPATCHED":
                ev_disp[wid] = e
            elif ev_name == "ACCEPTED":
                ev_acc[wid] = e
            elif ev_name in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"):
                ev_term[wid] = e

        acts = tr.get("actions") or []
        tr_by_wid = {a.get("wp_id"): a for a in acts if a.get("wp_id")}

        if set(ev_disp.keys()) != set(tr_by_wid.keys()):
            r_errs.append(f"wp_id_mismatch:ev={len(ev_disp)},tr={len(tr_by_wid)}")

        seen_uuids: set[str] = set()
        for a in acts:
            wid = a.get("wp_id")
            st = a.get("status")
            if st not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"):
                r_errs.append(f"unresolved_action:{wid}:{st}")
            # P0.5 #2: Event-vs-trace status equality
            if wid in ev_term and ev_term[wid].get("event") != st:
                r_errs.append(f"status_mismatch:{wid}:ev={ev_term[wid].get('event')}!=tr={st}")
            # P0.5 #3: Mandatory UUID on accepted/terminal non-rejected actions
            uid = a.get("action_uuid")
            if st != "REJECTED" and (not uid or not str(uid).strip()):
                r_errs.append(f"missing_action_uuid:{wid}")
            elif uid:
                if uid in seen_uuids:
                    r_errs.append(f"duplicate_action_uuid:{uid}")
                seen_uuids.add(uid)
            # P0.5 #7: Mandatory result timestamp
            ds, rs = a.get("dispatch_sim_s"), a.get("result_sim_s")
            if rs is None:
                r_errs.append(f"missing_result_timestamp:{wid}")
            elif ds is not None and float(rs) < float(ds):
                r_errs.append(f"invalid_result_time:{wid}:{rs}<{ds}")
            # P0.5 #8: Mandatory goal coordinates
            gxy = a.get("goal_xy")
            if not isinstance(gxy, list) or len(gxy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in gxy):
                r_errs.append(f"missing_goal_coordinates:{wid}")
                continue
            # P0.5 #10: Mandatory physical_error field
            pe_rep = a.get("phys_err_m")
            if pe_rep is None:
                r_errs.append(f"missing_physical_error:{wid}")
                continue
            # P0.5 #1: Numerical endpoint equality against bracketed GT!
            if rs is not None and mono_ok:
                req_ns = int(round(float(rs) * 1e9))
                pe_chk = physical_error_at_ns(poses, req_ns, (float(gxy[0]), float(gxy[1])), max_gap_ns=max_gap_ns, _stamps=pose_stamps, _monotonic_ok=mono_ok)
                if not pe_chk["valid"]:
                    r_errs.append(f"invalid_endpoint_reference:{wid}:{pe_chk['reason']}")
                elif abs(float(pe_rep) - float(pe_chk["err_m"])) > endpoint_tol_m:
                    r_errs.append(f"endpoint_error_mismatch:{wid}:rep={pe_rep},calc={pe_chk['err_m']}")

        # P0.5 #5 & #6: Independent causal stop verification (ALL 4 wheels + chassis!)
        sr_s = tr.get("final_stop_request_sim_s")
        vs_s = tr.get("final_verified_stop_sim_s")
        if sr_s is None:
            r_errs.append("missing_stop_request_sim_s")
        if tr.get("final_stop_verified"):
            if vs_s is not None and sr_s is not None and float(vs_s) < float(sr_s) - 1e-6:
                r_errs.append(f"non_causal_verified_stop:{vs_s}<{sr_s}")
            wc = tr.get("wheel_cmp_hist") or []
            if sr_s is None:
                r_errs.append("stop_verified_without_stop_req")
            else:
                post_w = [
                    (float(t), wmap) for t, wmap in wc
                    if float(t) >= float(sr_s) and isinstance(wmap, dict)
                    and all(wn in wmap and wmap[wn] is not None and math.isfinite(float(wmap[wn])) for wn in REQUIRED_WHEELS)
                ]
                if not post_w:
                    r_errs.append("stop_verified_missing_post_stop_wheel_samples")
                else:
                    # Check at least one settled stationary sample <= vs_s (or tail)
                    check_w = [w for w in post_w if vs_s is None or w[0] <= float(vs_s) + 0.5]
                    target_w = check_w[-1] if check_w else post_w[-1]
                    max_w_mag = max(abs(float(target_w[1][wn])) for wn in REQUIRED_WHEELS)
                    if max_w_mag > wheel_stop_thresh_rads:
                        r_errs.append(f"stop_verified_wheels_moving:{max_w_mag:.4f}")
                post_p = [p for p in poses if int(p["stamp_ns"]) * 1e-9 >= float(sr_s)]
                if len(post_p) < 2:
                    r_errs.append("stop_verified_missing_post_stop_chassis_samples")
                else:
                    tail = post_p[-min(5, len(post_p)):]
                    disp = max(math.hypot(float(p["x"]) - float(tail[0]["x"]), float(p["y"]) - float(tail[0]["y"])) for p in tail)
                    if disp > chassis_stop_disp_m and vs_s is not None:
                        near = [p for p in post_p if float(vs_s) - 0.5 <= int(p["stamp_ns"]) * 1e-9 <= float(vs_s) + 0.5]
                        if len(near) >= 2:
                            disp2 = max(math.hypot(float(p["x"]) - float(near[0]["x"]), float(p["y"]) - float(near[0]["y"])) for p in near)
                            if disp2 > chassis_stop_disp_m:
                                r_errs.append(f"stop_verified_chassis_moving:{disp2:.4f}")
        else:
            r_errs.append("final_stop_not_verified")

        # P0.5 #9: Recovery progress & anchor verification
        rec_anchor_xy: tuple[float, float] | None = None
        for e in evs:
            ev_t = e.get("event")
            if ev_t == "RECOVERY_STARTED" and e.get("x") is not None and e.get("y") is not None:
                rec_anchor_xy = (float(e["x"]), float(e["y"]))
            elif ev_t == "RECOVERY_SUCCEEDED":
                det = str(e.get("detail", ""))
                if not det or "None" in det or "nan" in det.lower() or "missing" in det.lower():
                    r_errs.append(f"invalid_recovery_progress:{det}")
                prog = e.get("physical_displacement_m")
                if prog is not None:
                    if not math.isfinite(float(prog)) or float(prog) <= 0.0:
                        r_errs.append(f"non_positive_recovery_progress:{prog}")
                    if rec_anchor_xy is not None and e.get("sim_t_s") is not None and mono_ok:
                        bp = physical_error_at_ns(poses, int(round(float(e["sim_t_s"]) * 1e9)), rec_anchor_xy, max_gap_ns=max_gap_ns, _stamps=pose_stamps, _monotonic_ok=mono_ok)
                        if bp["valid"] and abs(float(prog) - float(bp["err_m"])) > 0.5:
                            r_errs.append(f"fabricated_recovery_progress:rep={prog},gt={bp['err_m']}")
                elif rec_anchor_xy is None:
                    r_errs.append("recovery_succeeded_missing_anchor")

        # P0.5 #13: Geofence crossing & clearance consistency against full URDF footprint
        ptl_raw = tr.get("polygon_timeline") or []
        if ptl_raw and poses and dups == 0 and revs == 0:
            ptl = [(float(t), [(float(pt[0]), float(pt[1])) for pt in poly], int(v)) for t, poly, v in ptl_raw]
            cont_chk = evaluate_trajectory_containment(
                [{"sim_t_s": int(p["stamp_ns"]) * 1e-9, "x": float(p["x"]), "y": float(p["y"]), "yaw": float(p.get("yaw", 0.0))} for p in poses],
                ptl,
                bounds=ALPHA_FULL_COLLISION_BOUNDS,
            )
            rep_cross = tr.get("reported_crossings")
            if rep_cross is not None and int(rep_cross) != int(cont_chk["movement_induced_crossings"]):
                r_errs.append(f"geofence_crossing_mismatch:rep={rep_cross},calc={cont_chk['movement_induced_crossings']}")
            rep_clr = (tr.get("containment") or {}).get("min_signed_clearance_m")
            if rep_clr is None:
                rep_clr = (tr.get("containment") or {}).get("min_clearance_m")
            calc_clr = cont_chk.get("min_signed_clearance_m")
            if rep_clr is not None and calc_clr is not None and abs(float(rep_clr) - float(calc_clr)) > 0.05:
                r_errs.append(f"fabricated_geofence_clearance:rep={rep_clr},calc={calc_clr}")

        # Watchdog ack chain check
        if tr.get("watchdog_enforced") is True:
            ack_evs = tr.get("watchdog_ack_events") or []
            if not ack_evs:
                r_errs.append("watchdog_enforced_missing_ack_events")
            for we in ack_evs:
                if we.get("state") == "ACTION_TERMINATED" and "TERMINATING" in str(we.get("detail", "")):
                    r_errs.append("terminating_mislabeled_as_terminated")

        # Operational duration accounting
        tl = [(float(t), str(s)) for t, s in (tr.get("state_timeline") or [])]
        timelines_by_bot[b] = tl
        wd_evs = tr.get("watchdog_ack_events") or []
        wd_t = next((float(e["sim_s"]) for e in wd_evs if e.get("state") == "WATCHDOG_TRIGGERED" and e.get("sim_s") is not None), None)
        wd_stop_by_bot[b] = wd_t
        term_by_bot[b] = float(sr_s) if sr_s is not None else None
        ws, we = tr.get("window_start_sim_s"), tr.get("window_end_sim_s")
        if ws is not None and we is not None:
            ws_list.append(float(ws))
            we_list.append(float(we))
            if float(we) < float(ws):
                r_errs.append("negative_window_duration")
            else:
                od = compute_exact_operational_durations(tl, float(ws), float(we), watchdog_stop_s=wd_t)
                if tr.get("patrol_duration_s") is not None and abs(float(tr["patrol_duration_s"]) - od["patrol_duration_s"]) > 0.5:
                    r_errs.append(f"operational_duration_mismatch:rep={tr['patrol_duration_s']},calc={od['patrol_duration_s']}")

        errors.extend(f"{b}:{e}" for e in r_errs)
        robot_reports[b] = {"ok": len(r_errs) == 0, "errors": r_errs, "actions": len(acts), "poses": len(poses)}

    # P0.5 #12: Verify reported fleet availability numerically using exact event-interval intersection!
    fa_rep = summ.get("fleet_patrol_availability")
    if isinstance(fa_rep, dict) and fa_rep.get("durations_s") is not None:
        m_ws = fa_rep.get("window_start_s") if fa_rep.get("window_start_s") is not None else (max(ws_list) if ws_list else 0.0)
        m_we = fa_rep.get("window_end_s") if fa_rep.get("window_end_s") is not None else (min(we_list) if we_list else 0.0)
        if set(timelines_by_bot.keys()) == set(bots) and m_we > m_ws:
            fa_chk = compute_exact_fleet_patrol_availability(
                timelines_by_bot, float(m_ws), float(m_we),
                watchdog_stop_by_bot=wd_stop_by_bot,
                termination_by_bot=term_by_bot,
            )
            if not fa_chk["invariants_ok"]:
                errors.extend(f"fleet_avail_inv:{e}" for e in fa_chk["invariant_errors"])
            for k in range(len(bots) + 1):
                rv = (fa_rep["durations_s"].get(str(k)) if str(k) in fa_rep["durations_s"] else fa_rep["durations_s"].get(k))
                if rv is not None and abs(float(rv) - float(fa_chk["durations_s"][k])) > fleet_avail_tol_s:
                    errors.append(f"fleet_availability_mismatch:k={k},rep={rv},calc={fa_chk['durations_s'][k]}")

    # Full-resolution pairwise clearance check
    pair_gaps: dict[str, float] = {}
    if len(bots) >= 2:
        bs = sorted(bots)
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                pk = f"{bs[i]}_{bs[j]}"
                pi, pj = poses_by_bot.get(bs[i]) or [], poses_by_bot.get(bs[j]) or []
                if not pi or not pj:
                    errors.append(f"missing_pair_sync_evidence:{pk}")
                    continue
                md, mg = full_res_min_pairwise_clearance(pi, pj)
                pair_gaps[pk] = mg
                if md is None:
                    errors.append(f"no_synchronized_pair_samples:{pk}")

    return {
        "ok": len(errors) == 0,
        "verifier": "task53_replay_verify.py (v12)",
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": robot_reports,
        "max_pair_sync_gap_s": pair_gaps,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task53_replay_verify.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v12(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
