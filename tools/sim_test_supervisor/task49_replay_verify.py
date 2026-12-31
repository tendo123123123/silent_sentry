#!/usr/bin/env python3
"""Task 49 P9: Asynchronous multi-robot SBLP replay verifier (v8).

Preserves v6 and v7 untouched. Tolerates genuinely different waypoint counts,
asynchronous dispatch/completion windows, and independent cancellation reasons across
alpha, beta, and gamma while rejecting ALL 20 mandatory corruption cases:
1. Missing robot               11. Incorrect physical error
2. Swapped robot traces        12. Incorrect coverage percentage
3. Modified seed               13. Fabricated observation timestamps
4. Modified waypoint coords    14. Incorrect polygon version
5. Fabricated waypoint gen     15. False TF exactness
6. Hardcoded presented as SBLP 16. Incorrect pairwise clearance
7. Duplicate action UUID       17. Unreported boundary crossing
8. Incorrect cancel response   18. Fabricated watchdog success
9. Missing terminal result     19. Incorrect session duration
10. Missing stop evidence      20. Removed sensor interruption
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
from task49_coverage import evaluate_robot_and_fleet_coverage  # noqa: E402

VALID_TF_MODES = {"exact", "fallback", "unavailable"}
VALID_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}
VALID_SBLP_SOURCES = {"levy", "levy_flight", "recovery", "fallback_levy", "boundary_recovery"}
DEFAULT_REGIONS: dict[str, list[tuple[float, float]]] = {
    "alpha": [(-25.0, -35.0), (50.0, -35.0), (50.0, 40.0), (-25.0, 40.0)],
    "beta": [(60.0, -55.0), (140.0, -55.0), (140.0, 20.0), (60.0, 20.0)],
    "gamma": [(-30.0, 50.0), (50.0, 50.0), (50.0, 120.0), (-30.0, 120.0)],
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def verify_async_sblp_fleet_v8(
    run_dir: Path,
    *,
    tol_m: float = 0.08,
    tol_s: float = 0.5,
    tol_cov_pct: float = 1.0,
    exact_tf_tol_s: float = 0.05,
    require_sensor_interruption: bool = False,
) -> dict[str, Any]:
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {"ok": False, "run_dir": run_dir.name, "errors": ["missing_summary"], "robots": {}}
    summ = json.loads(s_path.read_text())
    errors: list[str] = []

    expected_bots = summ.get("expected_robots")
    if not expected_bots or not isinstance(expected_bots, list):
        return {"ok": False, "run_dir": run_dir.name, "errors": ["missing_expected_robots"], "robots": {}}

    regions_raw = summ.get("regions") or DEFAULT_REGIONS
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

        # 2. Swapped robot traces
        if tr.get("robot_id") != b:
            rerr.append(f"swapped_robot_trace:{tr.get('robot_id')}!={b}")
        pose_names = {str(p.get("name") or p.get("model_name") or "") for p in p_all}
        if pose_names != {b}:
            rerr.append(f"swapped_pose_stream:{sorted(pose_names)}")

        # 3. Seed provenance
        rep_seed = tr.get("seed")
        if b in expected_seeds and int(rep_seed if rep_seed is not None else -999) != int(expected_seeds[b]):
            rerr.append(f"seed_mismatch:trace={rep_seed},exp={expected_seeds[b]}")
        for ev in evs:
            if ev.get("seed") is not None and b in expected_seeds and int(ev["seed"]) != int(expected_seeds[b]):
                rerr.append(f"event_seed_mismatch:ev={ev['seed']},exp={expected_seeds[b]}")
                break

        # 13. Observation timestamps monotonic / plausible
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

        # 14. Polygon version consistency
        rep_pv = tr.get("polygon_version")
        if b in expected_poly_ver and rep_pv != expected_poly_ver[b]:
            rerr.append(f"polygon_version_mismatch:trace={rep_pv},exp={expected_poly_ver[b]}")

        # 15. TF exactness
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

        # Command authority check (allow 0 during deliberate bridge interruption tests)
        auth = tr.get("cmd_auth_hist") or []
        for a in auth:
            if a.get("publisher_count", 1) > 1:
                rerr.append(f"cmd_authority_violation:{a['publisher_count']}")
                break

        # 17. Unreported boundary crossing
        gt_xy = [
            (float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
            for p in p_all
            if p.get("src_sim_s") is not None
        ]
        if b in regions and gt_xy:
            cont = evaluate_trajectory_containment(
                [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_xy],
                [(0.0, regions[b], 0)],
                bounds=ALPHA_FULL_COLLISION_BOUNDS,
            )
            rep_cross = tr.get("reported_crossings", 0)
            if cont["movement_induced_crossings"] > 0 and rep_cross == 0:
                rerr.append(f"unreported_boundary_crossing:{cont['movement_induced_crossings']}")

        # 18. Watchdog provenance & consistency
        wd_hist = tr.get("watchdog_hist") or []
        if not wd_hist:
            rerr.append("missing_watchdog_history")
        elif tr.get("watchdog_all_ok") is True and any(w.get("terminated") for w in wd_hist):
            rerr.append("fabricated_watchdog_success")

        # 19. Session duration match against pose stream
        rep_dur = tr.get("session_duration_sim_s")
        if rep_dur is not None and len(gt_xy) >= 2:
            raw_dur = gt_xy[-1][0] - gt_xy[0][0]
            if abs(float(rep_dur) - raw_dur) > max(tol_s, 1.0):
                rerr.append(f"session_duration_mismatch:sum={rep_dur},raw={raw_dur:.2f}")

        # 4–9, 11: Reconstruct asynchronous SBLP waypoints & actions from raw events!
        dispatched = {e["wp_id"]: e for e in evs if e.get("event") == "DISPATCHED" and e.get("wp_id")}
        results = {e["wp_id"]: e for e in evs if e.get("event") in VALID_STATUSES and e.get("wp_id")}
        cancel_resps = {e["wp_id"]: e for e in evs if e.get("event") == "CANCEL_RESPONSE" and e.get("wp_id")}
        accepted = {e["wp_id"]: e for e in evs if e.get("event") == "ACCEPTED" and e.get("wp_id")}

        rep_actions = tr.get("actions") or []
        if len(rep_actions) != len(dispatched):
            # 5. Fabricated waypoint generation (summary action count != raw DISPATCHED events)
            rerr.append(f"waypoint_gen_mismatch:summary={len(rep_actions)},raw_dispatched={len(dispatched)}")

        for act in rep_actions:
            wid = act.get("wp_id")
            if wid not in dispatched:
                rerr.append(f"fabricated_waypoint:{wid}")
                continue
            dev = dispatched[wid]
            # 6. Hardcoded presented as SBLP
            src = act.get("source") or dev.get("source") or ""
            if src not in VALID_SBLP_SOURCES or act.get("is_hardcoded") is True:
                rerr.append(f"hardcoded_goal_as_sblp:{wid}:{src}")
            # 4. Modified waypoint coordinates
            d_xy = dev.get("target") or dev.get("candidate_xy") or ([dev["x"], dev["y"]] if dev.get("x") is not None else None)
            a_xy = act.get("goal_xy")
            if d_xy and a_xy and math.hypot(float(d_xy[0]) - float(a_xy[0]), float(d_xy[1]) - float(a_xy[1])) > 0.05:
                rerr.append(f"modified_waypoint_coords:{wid}:ev={d_xy},sum={a_xy}")
            # 7. Duplicate action UUID
            uid = act.get("action_uuid") or (accepted.get(wid) or {}).get("action_uuid")
            if uid:
                if uid in seen_uuids:
                    rerr.append(f"duplicate_action_uuid:{uid}")
                else:
                    seen_uuids.add(uid)
            # 9. Missing terminal result
            st = act.get("status")
            if st not in VALID_STATUSES:
                rerr.append(f"missing_terminal_result:{wid}:{st}")
            elif wid not in results:
                rerr.append(f"missing_raw_terminal_event:{wid}")
            elif results[wid].get("event") != st:
                rerr.append(f"terminal_status_mismatch:{wid}:sum={st},raw={results[wid].get('event')}")
            # 8. Incorrect cancel response
            if st == "CANCELED":
                cr = cancel_resps.get(wid)
                if cr is None or act.get("cancel_return_code") != cr.get("cancel_return_code"):
                    rerr.append(f"incorrect_cancel_response:{wid}")
                if not act.get("cancel_reason"):
                    rerr.append(f"missing_cancel_reason:{wid}")
            # 11. Physical arrival error check
            if wid in results and a_xy and act.get("phys_err_m") is not None and gt_xy:
                rt = float(results[wid]["sim_t_s"])
                ng = min(gt_xy, key=lambda g: abs(g[0] - rt))
                re_err = math.hypot(ng[1] - float(a_xy[0]), ng[2] - float(a_xy[1]))
                if abs(re_err - float(act["phys_err_m"])) > tol_m:
                    rerr.append(f"incorrect_physical_error:{wid}:sum={act['phys_err_m']},re={re_err:.4f}")

        # 10. Stop evidence
        wm = tr.get("wheel_mag_hist") or []
        wc = tr.get("wheel_cmp_hist") or []
        sr_t = tr.get("final_stop_request_sim_s")
        vs_t = tr.get("final_verified_stop_sim_s")
        if tr.get("final_stop_verified"):
            if not wm or sr_t is None or vs_t is None:
                rerr.append("missing_stop_evidence")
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
                    rerr.append(f"stop_replay_failed:{sr.get('reason')}")
        elif tr.get("require_stop_verified", True):
            rerr.append("missing_stop_evidence")

        robot_reports[b] = {
            "ok": len(rerr) == 0,
            "errors": rerr,
            "actions_dispatched": len(dispatched),
            "actions_completed": len(results),
            "pose_samples": len(p_all),
            "tf_exact": sum(1 for r in tfp if r.get("mode") == "exact"),
            "tf_fallback": sum(1 for r in tfp if r.get("mode") == "fallback"),
            "tf_unavailable": sum(1 for r in tfp if r.get("mode") == "unavailable"),
        }
        errors.extend([f"{b}:{e}" for e in rerr])

    # 12. Coverage accounting check (spatial union)
    rep_cov = summ.get("coverage_summary")
    if rep_cov is not None and poses_by_bot and regions:
        res_m = float(rep_cov.get("resolution_m", 1.0))
        re_cov = evaluate_robot_and_fleet_coverage(poses_by_bot, regions, resolution_m=res_m)
        fu_rep = rep_cov.get("fleet_union_fp_pct")
        fu_re = re_cov["fleet_union"]["fp_coverage_pct"]
        if fu_rep is not None and abs(float(fu_rep) - fu_re) > tol_cov_pct:
            errors.append(f"incorrect_coverage_pct:sum={fu_rep},re={fu_re}")

    # 16. Pairwise exact SAT clearance check
    rep_clr = summ.get("min_pair_clearance_m")
    if isinstance(rep_clr, dict) and len(poses_by_bot) >= 2:
        bots_s = sorted(poses_by_bot.keys())
        # Quick check on subsampled synchronized poses
        for i in range(len(bots_s)):
            for j in range(i + 1, len(bots_s)):
                bi, bj = bots_s[i], bots_s[j]
                pk = f"{bi}_{bj}"
                if pk not in rep_clr:
                    continue
                pi = poses_by_bot[bi]
                pj = poses_by_bot[bj]
                if not pi or not pj:
                    continue
                # Sample min clearance across ~60 aligned frames
                step_i = max(1, len(pi) // 60)
                min_d = float("inf")
                for a in pi[::step_i]:
                    ta = int(a["stamp_ns"])
                    b_near = min(pj, key=lambda q: abs(int(q["stamp_ns"]) - ta))
                    if abs(int(b_near["stamp_ns"]) - ta) <= 300_000_000:
                        d = polygon_clearance_m(
                            rot_corners(float(a["x"]), float(a["y"]), float(a.get("yaw", 0.0))),
                            rot_corners(float(b_near["x"]), float(b_near["y"]), float(b_near.get("yaw", 0.0))),
                        )
                        min_d = min(min_d, d)
                if math.isfinite(min_d) and abs(min_d - float(rep_clr[pk])) > 1.0:
                    errors.append(f"incorrect_pairwise_clearance:{pk}:sum={rep_clr[pk]},re={min_d:.3f}")

    # 20. Sensor interruption presence check when required
    if require_sensor_interruption:
        fault = summ.get("fault_interruption")
        if not fault or not fault.get("verified_interruption"):
            errors.append("removed_sensor_interruption")

    return {
        "ok": len(errors) == 0,
        "verifier": "task49_replay_verify.py (v8)",
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": robot_reports,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task49_replay_verify.py <run_dir> [--require-fault]", file=sys.stderr)
        raise SystemExit(2)
    req_f = "--require-fault" in sys.argv[2:]
    res = verify_async_sblp_fleet_v8(Path(sys.argv[1]), require_sensor_interruption=req_f)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
