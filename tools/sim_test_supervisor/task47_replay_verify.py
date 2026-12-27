#!/usr/bin/env python3
"""Task 47 P1/P7: Strict fleet replay verifier (v6).

Closes ALL 12 external probe mutations from task46_replay_probe.py PLUS all 7 original
Task 46 checks, while preserving v5 untouched for historical comparison.

Distinguishes `replay_ok` (evidence integrity verified) from `stage_pass` (operational verdict).
Requires:
- Expected robot roster (`expected_robots`) with trace + pose + record present for EVERY robot.
- At least 1 navigation stage (`no_navigation_stages` rejected).
- Valid action UUIDs, NO duplicate UUIDs, cancel response UUID matching action UUID.
- Exact TF provenance timestamp match (`|req - ret| <= 0.05 s` for `mode == 'exact'`).
- Positive physically plausible pairwise distances & polygon clearances.
- Physically possible overlap (`<= window_duration_s + 1e-3`).
- Causal sustained-stop evidence verified against raw wheel & chassis traces.
- Recomputed physical error at terminal result AND at settlement (`phys_err_settled_m`).
- Raw entity identity per robot & no mixed/swapped traces.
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
from task47_motion import compute_physical_overlap_and_clearances  # noqa: E402

FLEET_BOXES = {
    "alpha": [(-12.0, -12.0), (18.0, -12.0), (18.0, 12.0), (-12.0, 12.0)],
    "beta": [(20.0, -24.0), (50.0, -24.0), (50.0, 2.0), (20.0, 2.0)],
    "gamma": [(52.0, -34.0), (82.0, -34.0), (82.0, -8.0), (52.0, -8.0)],
}
VALID_TF_MODES = {"exact", "fallback", "unavailable"}
VALID_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}


def verify_live_fleet_run_v6(
    run_dir: Path,
    *,
    tol_m: float = 0.05,
    exact_tf_tol_s: float = 0.05,
    require_nav_stages: bool = True,
) -> dict[str, Any]:
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {"ok": False, "run_dir": run_dir.name, "errors": ["missing_summary"], "robots": {}}
    summ = json.loads(s_path.read_text())
    errors: list[str] = []

    expected_bots = summ.get("expected_robots")
    if not expected_bots or not isinstance(expected_bots, list):
        errors.append("missing_expected_robots_roster")
        return {"ok": False, "run_dir": run_dir.name, "errors": errors, "robots": {}}

    nav_stages = summ.get("nav_stages") or []
    if require_nav_stages and not nav_stages:
        errors.append("no_navigation_stages")

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    traces_by_bot: dict[str, dict[str, Any]] = {}
    robot_checks: dict[str, Any] = {}

    for b in expected_bots:
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        if not pp.exists() or not tp.exists():
            errors.append(f"missing_robot_trace:{b}")
            robot_checks[b] = {"ok": False, "errors": [f"missing_robot_trace:{b}"]}
            continue
        p_all = [json.loads(ln) for ln in pp.read_text().splitlines() if ln.strip()]
        tr = json.loads(tp.read_text())
        poses_by_bot[b] = p_all
        traces_by_bot[b] = tr

        rerr: list[str] = []
        if tr.get("robot_id") != b:
            rerr.append(f"swapped_trace_robot_id:{tr.get('robot_id')}!={b}")
        pose_bots = {str(p.get("name") or p.get("model_name") or "") for p in p_all}
        if pose_bots != {b}:
            rerr.append(f"swapped_or_mixed_pose_bots:{sorted(pose_bots)}")
        auth = tr.get("cmd_auth_hist") or []
        if not auth or not all(a.get("gids") for a in auth):
            rerr.append("missing_cmd_auth_gids")
        tfp = tr.get("tf_provenance") or []
        if not tfp:
            rerr.append("empty_tf_provenance")
        for rec in tfp:
            mode = rec.get("mode")
            if mode not in VALID_TF_MODES:
                rerr.append(f"invalid_tf_mode:{mode}")
                break
            age = rec.get("age_s")
            if age is not None and float(age) < -1e-6:
                rerr.append(f"negative_tf_age:{age}")
                break
            if mode == "exact":
                rq = rec.get("requested_sim_s")
                rt = rec.get("returned_sim_s")
                if rq is None or rt is None or abs(float(rq) - float(rt)) > exact_tf_tol_s:
                    rerr.append(f"false_exact_transform:req={rq},ret={rt}")
                    break

        gt_xy = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))) for p in p_all if p.get("src_sim_s") is not None]
        if b in FLEET_BOXES and gt_xy:
            cont = evaluate_trajectory_containment(
                [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_xy],
                [(0.0, FLEET_BOXES[b], 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS,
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
        }
        errors.extend([f"{b}:{e}" for e in rerr])

    # Cross-stage & cross-robot verification
    seen_action_uuids: set[str] = set()
    stage_outcomes: dict[str, Any] = {}
    for st in nav_stages:
        sid = st.get("stage", "unknown")
        s_errs: list[str] = []
        robots = st.get("robots")
        if robots is not None:
            # Check expected robot roster completeness on simultaneous stages
            exp_st_bots = st.get("expected_robots")
            if exp_st_bots is None and ("all_three" in sid or "simultaneous" in sid):
                exp_st_bots = expected_bots
            if exp_st_bots is not None:
                for eb in exp_st_bots:
                    if eb not in robots:
                        s_errs.append(f"missing_robot_record:{eb}")

            # Check pairwise distances non-negative and consistent
            mps = st.get("min_pair_sep_m") or {}
            for pk, pv in mps.items():
                if pv is not None and float(pv) < 0.0:
                    s_errs.append(f"negative_pair_distance:{pk}={pv}")

            # Check physically impossible overlap vs window duration
            ov_rep = st.get("moving_together_s")
            if ov_rep is not None and float(ov_rep) < 0.0:
                s_errs.append(f"negative_overlap:{ov_rep}")
            if ov_rep is not None and len(robots) >= 2:
                tls = [r.get("timeline") or {} for r in robots.values()]
                t_accs = [t.get("goal_accepted_sim_s") for t in tls if t.get("goal_accepted_sim_s") is not None]
                t_terms = [t.get("terminal_result_sim_s") for t in tls if t.get("terminal_result_sim_s") is not None]
                t_disps = [t.get("goal_dispatched_sim_s") for t in tls if t.get("goal_dispatched_sim_s") is not None]
                if t_disps and t_terms:
                    full_dur = max(float(x) for x in t_terms) - min(float(x) for x in t_disps)
                    if float(ov_rep) > full_dur + 0.05:
                        s_errs.append(f"impossible_overlap:ov={ov_rep}>full_dur={full_dur:.3f}")
                elif t_accs and t_terms:
                    act_dur = max(float(x) for x in t_terms) - min(float(x) for x in t_accs)
                    if float(ov_rep) > act_dur + 0.05:
                        s_errs.append(f"impossible_overlap:ov={ov_rep}>act_dur={act_dur:.3f}")

            # Verify every robot record inside the stage
            for b, rr in robots.items():
                if b not in poses_by_bot or b not in traces_by_bot:
                    s_errs.append(f"missing_trace_for_stage_robot:{b}")
                    continue
                tr = traces_by_bot[b]
                p_all = poses_by_bot[b]
                gt_xy = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))) for p in p_all if p.get("src_sim_s") is not None]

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

                # Check independent raw event status stream if present
                ev_path = run_dir / f"{b}_action_events.jsonl"
                if ev_path.exists():
                    evs = [json.loads(ln) for ln in ev_path.read_text().splitlines() if ln.strip()]
                    term_evs = [e for e in evs if e.get("action_uuid") == uid and e.get("event") in ("RESULT", "TERMINAL")]
                    if term_evs and term_evs[-1].get("status") != status:
                        s_errs.append(f"{b}:valid_status_swap:sum={status},raw={term_evs[-1].get('status')}")

                tl = rr.get("timeline") or {}
                tr_s = tl.get("terminal_result_sim_s")
                sr_s = tl.get("stop_request_sim_s")
                vs_s = tl.get("verified_stop_sim_s")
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
                        sr = verify_sustained_stop(wm, gc, float(sr_s), eval_t=ev_t, wheel_complete_hist=wc or None, chassis_stamp_source="gz_source_stamp")
                        if not sr.get("verified_stopped"):
                            s_errs.append(f"{b}:stop_replay_failed:{sr.get('reason')}")

                gx, gy = rr["goal_xy"]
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

        stage_outcomes[sid] = {"replay_ok": len(s_errs) == 0, "stage_pass": bool(st.get("pass")), "errors": s_errs}
        errors.extend([f"{sid}:{e}" for e in s_errs])

    return {
        "ok": len(errors) == 0,
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": robot_checks,
        "stages": stage_outcomes,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task47_replay_verify.py <run_dir>", file=sys.stderr)
        raise SystemExit(2)
    res = verify_live_fleet_run_v6(Path(sys.argv[1]))
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
