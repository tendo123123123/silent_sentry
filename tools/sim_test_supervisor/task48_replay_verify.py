#!/usr/bin/env python3
"""Task 48 P3: Independent fleet replay verifier (v7).

Preserves `task47_replay_verify.py` (v6) untouched and closes ALL 8 external P0.6
mutations, ALL 12 Task 47 mutations, and additional evidence-corruption cases:
- Mandatory `expected_robots`, `nav_stages`, stage `robots` dict, `{bot}_action_events.jsonl`.
- Independent recomputation from raw poses/events/traces of:
  * Roster & stage membership
  * Entity identity (no summary mismatch, no respawn inside an active action)
  * Action UUIDs (present, unique, matching across events & cancel responses)
  * Event timestamps (raw RESULT/TERMINAL matches `terminal_result_sim_s`)
  * Command authority (`publisher_count == 1` & non-empty `gids`)
  * TF provenance & exactness (`|req - ret| <= exact_tf_tol_s`)
  * Physical arrival error & settled physical error
  * Causal sustained-stop evidence (4-wheel + chassis) & `first_zero_cmd_sim_s`
  * Exact SAT pairwise polygon clearance, pairwise center separation, and timestamps
  * Leak-free physical motion overlap & goal-directed overlap
  * Geofence footprint containment violations
  * Active `SimulationWatchdogV3` evaluation records
- Strictly separates `replay_ok` (evidence integrity) from `stage_pass` (operational verdict).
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
from task48_motion import compute_physical_overlap_and_clearances_v2  # noqa: E402

FLEET_BOXES = {
    "alpha": [(-12.0, -12.0), (18.0, -12.0), (18.0, 12.0), (-12.0, 12.0)],
    "beta": [(20.0, -24.0), (50.0, -24.0), (50.0, 2.0), (20.0, 2.0)],
    "gamma": [(52.0, -34.0), (82.0, -34.0), (82.0, -8.0), (52.0, -8.0)],
}
VALID_TF_MODES = {"exact", "fallback", "unavailable"}
VALID_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}


def verify_live_fleet_run_v7(
    run_dir: Path,
    *,
    tol_m: float = 0.05,
    tol_s: float = 0.25,
    tol_ov_s: float = 0.25,
    exact_tf_tol_s: float = 0.05,
    require_nav_stages: bool = True,
    require_watchdog: bool = True,
) -> dict[str, Any]:
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {"ok": False, "run_dir": run_dir.name, "errors": ["missing_summary"], "robots": {}, "stages": {}}
    summ = json.loads(s_path.read_text())
    errors: list[str] = []

    expected_bots = summ.get("expected_robots")
    if not expected_bots or not isinstance(expected_bots, list) or len(set(expected_bots)) != len(expected_bots):
        errors.append("invalid_or_missing_expected_robots_roster")
        return {"ok": False, "run_dir": run_dir.name, "errors": errors, "robots": {}, "stages": {}}

    nav_stages = summ.get("nav_stages")
    if require_nav_stages and (not isinstance(nav_stages, list) or not nav_stages):
        errors.append("no_navigation_stages")
        nav_stages = []
    elif nav_stages is None:
        nav_stages = []

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    traces_by_bot: dict[str, dict[str, Any]] = {}
    events_by_bot: dict[str, list[dict[str, Any]]] = {}
    robot_checks: dict[str, Any] = {}

    for b in expected_bots:
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_action_events.jsonl"
        rerr: list[str] = []
        if not pp.exists() or not tp.exists():
            errors.append(f"missing_robot_trace:{b}")
            robot_checks[b] = {"ok": False, "errors": [f"missing_robot_trace:{b}"]}
            continue
        if not ep.exists():
            rerr.append(f"missing_action_events:{b}")
            events_by_bot[b] = []
        else:
            ev_lines = [ln for ln in ep.read_text().splitlines() if ln.strip()]
            events_by_bot[b] = [json.loads(ln) for ln in ev_lines]

        p_all = [json.loads(ln) for ln in pp.read_text().splitlines() if ln.strip()]
        tr = json.loads(tp.read_text())
        poses_by_bot[b] = p_all
        traces_by_bot[b] = tr

        if tr.get("robot_id") != b:
            rerr.append(f"swapped_trace_robot_id:{tr.get('robot_id')}!={b}")
        pose_bots = {str(p.get("name") or p.get("model_name") or "") for p in p_all}
        if pose_bots != {b}:
            rerr.append(f"swapped_or_mixed_pose_bots:{sorted(pose_bots)}")
        if not p_all:
            rerr.append("empty_pose_stream")

        # Validate event stream robot ownership if tagged
        for ev in events_by_bot[b]:
            if ev.get("robot_id") is not None and ev.get("robot_id") != b:
                rerr.append(f"swapped_action_event_robot_id:{ev.get('robot_id')}!={b}")
                break

        # Validate command authority (single active publisher with non-empty GIDs)
        auth = tr.get("cmd_auth_hist") or []
        if not auth:
            rerr.append("missing_cmd_auth_hist")
        else:
            for a in auth:
                gids = a.get("gids")
                if not gids:
                    rerr.append("missing_cmd_auth_gids")
                    break
                pc = a.get("publisher_count")
                if pc is not None and (int(pc) != 1 or len(set(gids)) != int(pc)):
                    rerr.append(f"cmd_authority_violation:count={pc},gids={len(set(gids))}")
                    break

        # Validate TF provenance & exactness
        tfp = tr.get("tf_provenance") or []
        if not tfp:
            rerr.append("empty_tf_provenance")
        for rec in tfp:
            mode = rec.get("mode")
            if mode not in VALID_TF_MODES:
                rerr.append(f"invalid_tf_mode:{mode}")
                break
            age = rec.get("age_s")
            if age is not None and (not math.isfinite(float(age)) or float(age) < -1e-6):
                rerr.append(f"invalid_tf_age:{age}")
                break
            rq = rec.get("requested_sim_s")
            rt = rec.get("returned_sim_s")
            if mode == "exact":
                if rq is None or rt is None or abs(float(rq) - float(rt)) > exact_tf_tol_s:
                    rerr.append(f"false_exact_transform:req={rq},ret={rt}")
                    break
            elif mode == "fallback":
                if rq is None or rt is None or not rec.get("available", False):
                    rerr.append(f"invalid_fallback_transform:req={rq},ret={rt}")
                    break
                if age is not None and abs(abs(float(rq) - float(rt)) - float(age)) > 0.05:
                    rerr.append(f"tf_age_mismatch:req={rq},ret={rt},age={age}")
                    break

        # Check watchdog stream if required
        if require_watchdog:
            wd_hist = tr.get("watchdog_hist") or []
            if not wd_hist:
                rerr.append("missing_watchdog_history")

        # Containment check across robot's full pose stream
        gt_xy = [
            (float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
            for p in p_all
            if p.get("src_sim_s") is not None
        ]
        if b in FLEET_BOXES and gt_xy:
            cont = evaluate_trajectory_containment(
                [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_xy],
                [(0.0, FLEET_BOXES[b], 0)],
                bounds=ALPHA_FULL_COLLISION_BOUNDS,
            )
            if cont["movement_induced_crossings"] > 0:
                rerr.append(f"geofence_crossing:{cont['movement_induced_crossings']}")

        robot_checks[b] = {
            "ok": len(rerr) == 0,
            "errors": rerr,
            "pose_samples": len(p_all),
            "tf_exact": sum(1 for r in tfp if r.get("mode") == "exact"),
            "tf_fallback": sum(1 for r in tfp if r.get("mode") == "fallback"),
            "tf_unavailable": sum(1 for r in tfp if r.get("mode") == "unavailable"),
            "watchdog_samples": len(tr.get("watchdog_hist") or []),
        }
        errors.extend([f"{b}:{e}" for e in rerr])

    seen_action_uuids: set[str] = set()
    stage_outcomes: dict[str, Any] = {}

    for st in nav_stages:
        sid = st.get("stage", "unknown")
        s_errs: list[str] = []
        robots = st.get("robots")
        if not isinstance(robots, dict) or not robots:
            s_errs.append("missing_stage_robots_dict")
            stage_outcomes[sid] = {"replay_ok": False, "stage_pass": bool(st.get("pass")), "errors": s_errs}
            errors.extend([f"{sid}:{e}" for e in s_errs])
            continue

        # Roster completeness & consistency
        exp_st_bots = st.get("expected_robots")
        if exp_st_bots is None and ("all_three" in sid or "simultaneous" in sid):
            exp_st_bots = expected_bots
        if exp_st_bots is not None:
            for eb in exp_st_bots:
                if eb not in robots:
                    s_errs.append(f"missing_robot_record:{eb}")
            for rb in robots:
                if rb not in exp_st_bots:
                    s_errs.append(f"unexpected_stage_robot:{rb}")

        # Per-robot raw checks
        stage_goals: dict[str, tuple[float, float]] = {}
        stage_eids: dict[str, int] = {}
        for b, rr in robots.items():
            if b not in poses_by_bot or b not in traces_by_bot:
                s_errs.append(f"missing_trace_for_stage_robot:{b}")
                continue
            tr = traces_by_bot[b]
            p_all = poses_by_bot[b]
            evs = events_by_bot.get(b, [])
            gt_xy = [
                (float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
                for p in p_all
                if p.get("src_sim_s") is not None
            ]

            uid = rr.get("action_uuid")
            if not uid or not isinstance(uid, str):
                s_errs.append(f"{b}:missing_action_uuid")
            elif uid in seen_action_uuids:
                s_errs.append(f"{b}:duplicate_action_uuid:{uid}")
            else:
                seen_action_uuids.add(uid)

            status = rr.get("status")
            if status not in VALID_STATUSES:
                s_errs.append(f"{b}:bad_status:{status}")
            if status == "CANCELED":
                c_uid = rr.get("cancel_uuid")
                if not c_uid or c_uid != uid:
                    s_errs.append(f"{b}:cancel_without_response_uuid")
                creq_evs = [e for e in evs if e.get("action_uuid") == uid and e.get("event") == "CANCEL_REQUEST"]
                if not creq_evs:
                    s_errs.append(f"{b}:missing_cancel_request_event")

            tl = rr.get("timeline") or {}
            td_s = tl.get("goal_dispatched_sim_s")
            ta_s = tl.get("goal_accepted_sim_s")
            tr_s = tl.get("terminal_result_sim_s")
            sr_s = tl.get("stop_request_sim_s")
            fz_s = tl.get("first_zero_cmd_sim_s")
            vs_s = tl.get("verified_stop_sim_s")

            if tr_s is None:
                s_errs.append(f"{b}:missing_terminal_result_sim_s")
            if td_s is None:
                s_errs.append(f"{b}:missing_dispatch_sim_s")
            if td_s is not None and ta_s is not None and float(ta_s) + 1e-6 < float(td_s):
                s_errs.append(f"{b}:accept_before_dispatch")
            if ta_s is not None and tr_s is not None and float(tr_s) + 1e-6 < float(ta_s):
                s_errs.append(f"{b}:result_before_accept")
            if tr_s is not None and sr_s is not None and float(sr_s) + 1e-6 < float(tr_s):
                s_errs.append(f"{b}:stop_request_before_result")

            # Mandatory raw action event verification (status + timestamp!)
            term_evs = [e for e in evs if e.get("action_uuid") == uid and e.get("event") in ("RESULT", "TERMINAL")]
            if not term_evs:
                s_errs.append(f"{b}:missing_raw_result_event")
            else:
                te = term_evs[-1]
                if te.get("status") != status:
                    s_errs.append(f"{b}:valid_status_swap:sum={status},raw={te.get('status')}")
                if tr_s is not None and te.get("sim_s") is not None:
                    if abs(float(te["sim_s"]) - float(tr_s)) > tol_s:
                        s_errs.append(f"{b}:result_timestamp_mismatch:sum={tr_s},raw={te['sim_s']}")

            # Entity identity consistency & no respawn inside active action
            rep_eid = rr.get("entity_id")
            if td_s is not None and tr_s is not None:
                act_poses = [p for p in p_all if p.get("src_sim_s") is not None and float(td_s) - 0.1 <= float(p["src_sim_s"]) <= float(tr_s) + 0.1]
                act_eids = {int(p["entity_id"]) for p in act_poses if p.get("entity_id") is not None}
                if len(act_eids) > 1:
                    s_errs.append(f"{b}:respawn_during_action:{sorted(act_eids)}")
                elif len(act_eids) == 1:
                    raw_eid = next(iter(act_eids))
                    stage_eids[b] = raw_eid
                    if rep_eid is not None and int(rep_eid) != raw_eid:
                        s_errs.append(f"{b}:entity_id_mismatch:sum={rep_eid},raw={raw_eid}")
                elif act_poses == []:
                    s_errs.append(f"{b}:missing_action_poses")
            elif rep_eid is not None:
                raw_eids = {int(p["entity_id"]) for p in p_all if p.get("entity_id") is not None}
                if raw_eids and int(rep_eid) not in raw_eids:
                    s_errs.append(f"{b}:entity_id_mismatch:sum={rep_eid},raw={sorted(raw_eids)}")
                else:
                    stage_eids[b] = int(rep_eid)

            # Check fabricated first_zero_cmd_sim_s against cmd_hist
            cmd_hist = tr.get("cmd_hist") or []
            if fz_s is not None and sr_s is not None and cmd_hist:
                zeros_after_sr = [float(c[0]) for c in cmd_hist if float(c[0]) >= float(sr_s) - 1e-3 and abs(float(c[1])) <= 1e-3 and abs(float(c[2])) <= 1e-3]
                if not zeros_after_sr:
                    s_errs.append(f"{b}:fabricated_first_zero_cmd:none_in_raw")
                elif abs(zeros_after_sr[0] - float(fz_s)) > tol_s:
                    s_errs.append(f"{b}:first_zero_cmd_mismatch:sum={fz_s},raw={zeros_after_sr[0]}")

            # Stop verification replay (4-wheel + chassis)
            wm_all = tr.get("wheel_mag_hist") or []
            wc_all = tr.get("wheel_cmp_hist") or []
            if not wm_all or vs_s is None:
                s_errs.append(f"{b}:removed_stop_evidence")
            else:
                if sr_s is not None and float(vs_s) <= float(sr_s):
                    s_errs.append(f"{b}:backdated_verified_stop")
                elif rr.get("term_stop_verified") and sr_s is not None:
                    wm = [x for x in wm_all if float(x[0]) <= float(vs_s) + 1e-3]
                    wc = [x for x in wc_all if float(x[0]) <= float(vs_s) + 1e-3]
                    gc = [g for g in gt_xy if g[0] <= float(vs_s) + 1e-3]
                    ev_t = max((g[0] for g in gc), default=float(vs_s))
                    sr = verify_sustained_stop(
                        wm, gc, float(sr_s), eval_t=ev_t,
                        wheel_complete_hist=wc or None,
                        chassis_stamp_source="gz_source_stamp",
                    )
                    if not sr.get("verified_stopped"):
                        s_errs.append(f"{b}:stop_replay_failed:{sr.get('reason')}")
                # Check verified_stop_sim_s not after end of available pose stream
                if gt_xy and float(vs_s) > gt_xy[-1][0] + tol_s:
                    s_errs.append(f"{b}:verified_stop_beyond_pose_stream")

            # Physical arrival & settled errors
            gx, gy = rr["goal_xy"]
            stage_goals[b] = (float(gx), float(gy))
            if tr_s is not None and rr.get("phys_err_m") is not None and gt_xy:
                ng = min(gt_xy, key=lambda g: abs(g[0] - float(tr_s)))
                re_err = math.hypot(ng[1] - gx, ng[2] - gy)
                if abs(re_err - float(rr["phys_err_m"])) > tol_m:
                    s_errs.append(f"{b}:phys_err_mismatch:sum={rr['phys_err_m']},re={re_err:.4f}")
            if rr.get("phys_err_settled_m") is not None and gt_xy:
                last_gt = gt_xy[-1]
                if vs_s is not None:
                    cand_s = [g for g in gt_xy if g[0] <= float(vs_s) + 1e-3]
                    if cand_s:
                        last_gt = cand_s[-1]
                re_set = math.hypot(last_gt[1] - gx, last_gt[2] - gy)
                if abs(re_set - float(rr["phys_err_settled_m"])) > tol_m:
                    s_errs.append(f"{b}:wrong_settled_error:sum={rr['phys_err_settled_m']},re={re_set:.4f}")

            # Check watchdog coverage inside this stage if required
            if require_watchdog:
                wd_hist = tr.get("watchdog_hist") or []
                if td_s is not None and tr_s is not None:
                    in_st = [w for w in wd_hist if float(td_s) - 0.5 <= float(w.get("sim_s", -1.0)) <= float(tr_s) + 0.5]
                    if not in_st:
                        s_errs.append(f"{b}:missing_stage_watchdog_evals")

        # Independent cross-robot overlap & exact SAT clearance recomputation
        if len(robots) >= 2 and all(b in poses_by_bot for b in robots):
            tls = [r.get("timeline") or {} for r in robots.values()]
            t_disps = [t.get("goal_dispatched_sim_s") for t in tls if t.get("goal_dispatched_sim_s") is not None]
            t_accs = [t.get("goal_accepted_sim_s") for t in tls if t.get("goal_accepted_sim_s") is not None]
            t_terms = [t.get("terminal_result_sim_s") for t in tls if t.get("terminal_result_sim_s") is not None]
            if len(t_accs) == len(robots) and len(t_terms) == len(robots) and len(t_disps) == len(robots):
                win_c0 = int(round(max(float(x) for x in t_accs) * 1e9))
                win_c1 = int(round(min(float(x) for x in t_terms) * 1e9))
                win_f0 = int(round(min(float(x) for x in t_disps) * 1e9))
                win_f1 = int(round(max(float(x) for x in t_terms) * 1e9))
                sub_poses = {b: poses_by_bot[b] for b in robots}
                ov_c = compute_physical_overlap_and_clearances_v2(
                    sub_poses, win_c0, win_c1, goals_by_bot=stage_goals, entity_ids_by_bot=stage_eids or None,
                )
                ov_f = compute_physical_overlap_and_clearances_v2(
                    sub_poses, win_f0, win_f1, goals_by_bot=stage_goals, entity_ids_by_bot=stage_eids or None,
                )
                # Verify moving_together_s matches recomputed common-window physical overlap
                ov_rep = st.get("moving_together_s")
                if ov_rep is not None:
                    if float(ov_rep) < 0.0:
                        s_errs.append(f"negative_overlap:{ov_rep}")
                    elif abs(float(ov_rep) - ov_c["physical_overlap_s"]) > tol_ov_s:
                        s_errs.append(f"overlap_mismatch:sum={ov_rep},re={ov_c['physical_overlap_s']}")
                # Verify pairwise center separations
                mps = st.get("min_pair_sep_m") or {}
                for pk, pv in mps.items():
                    if pv is None:
                        continue
                    if float(pv) < 0.0:
                        s_errs.append(f"negative_pair_distance:{pk}={pv}")
                    elif pk in ov_f["min_center_m"] and abs(float(pv) - ov_f["min_center_m"][pk]["m"]) > tol_m:
                        s_errs.append(f"pair_sep_mismatch:{pk}:sum={pv},re={ov_f['min_center_m'][pk]['m']}")
                # Verify pairwise exact SAT polygon clearances (and timestamps if present)
                mpc = st.get("min_pair_clearance_m") or {}
                for pk, pv in mpc.items():
                    if pv is None:
                        continue
                    if float(pv) < 0.0:
                        s_errs.append(f"negative_pair_clearance:{pk}={pv}")
                    elif pk in ov_f["min_clearance_m"] and abs(float(pv) - ov_f["min_clearance_m"][pk]["m"]) > tol_m:
                        s_errs.append(f"pair_clearance_mismatch:{pk}:sum={pv},re={ov_f['min_clearance_m'][pk]['m']}")
                # Check clearance timestamps if full dict present
                ov_f_rep = st.get("physical_overlap_full") or {}
                rep_clr_d = ov_f_rep.get("min_clearance_m") or {}
                for pk, rec in rep_clr_d.items():
                    if isinstance(rec, dict) and rec.get("sim_s") is not None:
                        ts_v = float(rec["sim_s"])
                        if ts_v < min(float(x) for x in t_disps) - tol_s or ts_v > max(float(x) for x in t_terms) + tol_s:
                            s_errs.append(f"corrupted_clearance_timestamp:{pk}:{ts_v}")

        stage_outcomes[sid] = {
            "replay_ok": len(s_errs) == 0,
            "stage_pass": bool(st.get("pass")),
            "errors": s_errs,
        }
        errors.extend([f"{sid}:{e}" for e in s_errs])

    return {
        "ok": len(errors) == 0,
        "verifier": "task48_replay_verify.py (v7)",
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": robot_checks,
        "stages": stage_outcomes,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task48_replay_verify.py <run_dir>", file=sys.stderr)
        raise SystemExit(2)
    res = verify_live_fleet_run_v7(Path(sys.argv[1]))
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
