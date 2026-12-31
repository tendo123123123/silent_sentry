#!/usr/bin/env python3
"""Task 43 P3: Strict independent separate-process replay verification.

Hardened over Task 42 to close EVERY external-review gap:
  1. Requires EXACTLY ONE session termination stop window (`SESSION_TERM`,
     `GF_TERM`, or `B5_TERM`) and actually invokes `verify_sustained_stop()`.
  2. Counts and reports `stop_verifier_executions` explicitly.
  3. Rejects missing/empty wheel histories (`wheel_cmp_hist`, `wheel_mag_hist`).
  4. Rejects missing `polygon_timeline`.
  5. Rejects empty `wp_results` on sessions that dispatched waypoints.
  6. Rejects missing terminal events, missing `action_uuid`, duplicate/extra
     events, and conflicting UUIDs.
  7. Recomputes `gt_end_xy`, `phys_err_m`, `est_err_m`, `loc_disc_m`,
     `phys_closest_m`, `phys_closest_lifecycle_m`, `path_length_gt_m`, and
     `containment` strictly from raw traces (`source_pose_samples.jsonl` +
     `est_map_hist` + `sblp_events` + `polygon_timeline`), NEVER trusting
     summary endpoint coordinates as ground truth.
  8. Enforces bounded timestamp association (default <= 0.5 s) and rejects
     displaced `est_map_hist` (e.g., 50 m corruption).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "docs/validation/task43_localization_profile_and_sblp_closure"

sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from nav_supervisor import verify_sustained_stop  # noqa: E402
from sblp_planner.sblp_core import ALPHA_FULL_COLLISION_BOUNDS, evaluate_trajectory_containment  # noqa: E402

TERM_WINDOW_IDS = frozenset({"SESSION_TERM", "GF_TERM", "B5_TERM"})
TERM_EVENT_TYPES = frozenset({"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"})


def _bounded_nearest(samples: list[tuple[float, ...]], t_target: float, max_dt_s: float) -> tuple[tuple[float, ...] | None, float | None]:
    if not samples:
        return None, None
    best = min(samples, key=lambda s: abs(s[0] - t_target))
    dt = abs(best[0] - t_target)
    return (best if dt <= max_dt_s else None), dt


def verify_session_strict_v2(
    summary: dict[str, Any],
    run_dir: Path,
    *,
    tol_m: float = 0.05,
    max_assoc_dt_s: float = 0.5,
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

    # 1. Path length strictly from raw source-stamped poses
    path_len = sum(
        math.hypot(float(p_all[i]["x"]) - float(p_all[i - 1]["x"]), float(p_all[i]["y"]) - float(p_all[i - 1]["y"]))
        for i in range(1, len(p_all))
    )
    if summary.get("path_length_gt_m") is None or not math.isfinite(float(summary["path_length_gt_m"])):
        errors.append("missing_or_nonfinite_path_length_summary")
    elif abs(path_len - float(summary["path_length_gt_m"])) > max(0.01, tol_m):
        errors.append(f"path_length_mismatch:replay={path_len:.4f},summary={summary.get('path_length_gt_m')}")

    # 2. Require EXACTLY ONE valid termination stop window + non-empty wheel histories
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

    # 3. Validate polygon timeline + independent containment evaluation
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

    # 4. Validate production SBLP waypoint lifecycle, UUIDs, GT/est/loc recomputation
    is_prod_sblp = bool(summary.get("production_sblp", False))
    wp_results = summary.get("wp_results")
    if not isinstance(wp_results, list):
        errors.append("missing_wp_results")
        wp_results = []
    sblp_events = ft.get("sblp_events") or []
    dispatched_evs = [e for e in sblp_events if e.get("event") == "DISPATCHED" and e.get("wp_id")]
    term_evs = [e for e in sblp_events if e.get("event") in TERM_EVENT_TYPES and e.get("wp_id")]
    if is_prod_sblp and len(wp_results) == 0:
        errors.append("empty_wp_results_in_production_sblp")
    if is_prod_sblp and len(dispatched_evs) > 0 and len(wp_results) != len(dispatched_evs):
        errors.append(f"wp_count_mismatch:summary={len(wp_results)},dispatched_events={len(dispatched_evs)}")

    est_hist_raw = ft.get("est_map_hist") or []
    est_hist = [(float(e[0]), float(e[1]), float(e[2])) for e in est_hist_raw]
    gt_tuples = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"])) for p in p_all]
    term_by_wp: dict[str, dict[str, Any]] = {}
    for ev in term_evs:
        wid = str(ev["wp_id"])
        if wid in term_by_wp:
            errors.append(f"duplicate_terminal_event:{wid}")
        term_by_wp[wid] = ev

    seen_wp_ids: set[str] = set()
    seen_uuids: set[str] = set()
    wp_checks = []
    unmatched_gt = 0
    unmatched_est = 0

    for wr in wp_results:
        wid = str(wr.get("wp_id", ""))
        if not wid:
            errors.append("missing_wp_id")
            continue
        if wid in seen_wp_ids:
            errors.append(f"duplicate_wp_result:{wid}")
        seen_wp_ids.add(wid)

        wc: dict[str, Any] = {"wp_id": wid, "errors": []}
        uid = wr.get("action_uuid") or wr.get("uuid")
        if is_prod_sblp and not uid:
            wc["errors"].append("missing_action_uuid")
        elif uid:
            if uid in seen_uuids:
                wc["errors"].append(f"duplicate_action_uuid:{uid}")
            seen_uuids.add(uid)

        tev = term_by_wp.get(wid)
        if is_prod_sblp and tev is None:
            wc["errors"].append("missing_terminal_event")
        elif tev is not None:
            if str(wr.get("status")) != str(tev.get("status")):
                wc["errors"].append(f"status_mismatch:{wr.get('status')}!={tev.get('status')}")
            if tev.get("action_uuid") and uid and str(tev["action_uuid"]) != str(uid):
                wc["errors"].append(f"uuid_mismatch:{uid}!={tev['action_uuid']}")

        gx, gy = float(wr["req_goal_xy"][0]), float(wr["req_goal_xy"][1])
        t_dis = wr.get("dispatch_src_sim_s")
        t_res = wr.get("result_src_sim_s")
        if t_res is None:
            wc["errors"].append("missing_result_timestamp")
        else:
            t_r = float(t_res)
            # INDEPENDENT GT lookup from raw source_pose_samples.jsonl (NOT summary gt_end_xy!)
            near_gt, dt_gt = _bounded_nearest(gt_tuples, t_r, max_assoc_dt_s)
            if near_gt is None:
                unmatched_gt += 1
                wc["errors"].append(f"unmatched_gt_pose:dt={dt_gt}")
            else:
                re_phys = math.hypot(near_gt[1] - gx, near_gt[2] - gy)
                wc["recomputed_phys_err_m"] = round(re_phys, 4)
                if wr.get("phys_err_m") is None or abs(re_phys - float(wr["phys_err_m"])) > tol_m:
                    wc["errors"].append(f"phys_err_mismatch:replay={re_phys:.4f},summary={wr.get('phys_err_m')}")

            # INDEPENDENT estimated map lookup from est_map_hist (detects 50m displaced est_map_hist!)
            if est_hist:
                near_est, dt_est = _bounded_nearest(est_hist, t_r, max_assoc_dt_s)
                if near_est is None:
                    unmatched_est += 1
                    wc["errors"].append(f"unmatched_est_pose:dt={dt_est}")
                else:
                    re_est = math.hypot(near_est[1] - gx, near_est[2] - gy)
                    wc["recomputed_est_err_m"] = round(re_est, 4)
                    if wr.get("est_err_m") is None or abs(re_est - float(wr["est_err_m"])) > max(0.15, tol_m):
                        wc["errors"].append(f"est_err_mismatch:replay={re_est:.4f},summary={wr.get('est_err_m')}")
                    if near_gt is not None:
                        re_ld = math.hypot(near_gt[1] - near_est[1], near_gt[2] - near_est[2])
                        wc["recomputed_loc_disc_m"] = round(re_ld, 4)
                        if wr.get("loc_disc_m") is None or abs(re_ld - float(wr["loc_disc_m"])) > max(0.15, tol_m):
                            wc["errors"].append(f"loc_disc_mismatch:replay={re_ld:.4f},summary={wr.get('loc_disc_m')}")
            elif is_prod_sblp:
                wc["errors"].append("missing_est_map_hist")

            # Action-window closest approach & whole-session closest approach
            if t_dis is not None:
                w_poses = [p for p in gt_tuples if float(t_dis) <= p[0] <= t_r]
                if w_poses:
                    re_act = min(math.hypot(p[1] - gx, p[2] - gy) for p in w_poses)
                    wc["recomputed_closest_action_m"] = round(re_act, 4)
                    if wr.get("phys_closest_m") is not None and abs(re_act - float(wr["phys_closest_m"])) > max(0.05, tol_m):
                        wc["errors"].append(f"closest_action_mismatch:replay={re_act:.4f},summary={wr.get('phys_closest_m')}")
            re_lc = min(math.hypot(p[1] - gx, p[2] - gy) for p in gt_tuples)
            wc["recomputed_closest_lifecycle_m"] = round(re_lc, 4)
            if wr.get("phys_closest_lifecycle_m") is not None and abs(re_lc - float(wr["phys_closest_lifecycle_m"])) > tol_m:
                wc["errors"].append(f"closest_lifecycle_mismatch:replay={re_lc:.4f},summary={wr.get('phys_closest_lifecycle_m')}")

        if wc["errors"]:
            errors.extend([f"{wid}:{e}" for e in wc["errors"]])
        wp_checks.append(wc)

    # Check no unmatched unexpected terminal events exist
    if is_prod_sblp:
        extra_term = sorted(set(term_by_wp.keys()) - seen_wp_ids)
        if extra_term:
            errors.append(f"unmatched_terminal_events:{extra_term}")

    return {
        "exp_id": exp_id,
        "fixture": summary.get("fixture"),
        "ok": len(errors) == 0,
        "errors": errors,
        "stop_verifier_executions": stop_execs,
        "stop_replay_verified": stop_replay_verdict,
        "stop_replay_reason": stop_replay_reason,
        "path_replay_m": round(path_len, 4),
        "gt_samples": len(p_all),
        "unmatched_gt": unmatched_gt,
        "unmatched_est": unmatched_est,
        "wp_checks": wp_checks,
        "containment_replay": containment_replay,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = args.out_dir
    runs = out / "runs"
    idx_specs = [
        ("profile_comparison_index.json", True),
        ("sblp_prod_index.json", True),
        ("geofence_fixtures_index.json", True),
        ("b5_diag_index.json", False),
    ]
    details: dict[str, list[dict[str, Any]]] = {}
    tot_ok = tot_n = tot_sw = 0
    for nm, req_sblp in idx_specs:
        p = out / nm
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        res = [verify_session_strict_v2(r, runs / r["exp_id"], require_sblp_evidence=req_sblp) for r in rows]
        details[nm] = res
        tot_ok += sum(1 for d in res if d["ok"])
        tot_n += len(res)
        tot_sw += sum(d.get("stop_verifier_executions", 0) for d in res)
    rep = {
        "total_sessions": tot_n,
        "passed_sessions": tot_ok,
        "stop_verifier_executions": tot_sw,
        "all_ok": tot_ok == tot_n and tot_n > 0,
        "groups": details,
    }
    (out / "replay_verification.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"STRICT V2 REPLAY VERIFICATION: {tot_ok}/{tot_n} passed (stop_execs={tot_sw}, all_ok={rep['all_ok']})")
    for nm, res in details.items():
        for d in res:
            if not d["ok"]:
                print(f"  FAIL [{nm}] {d['exp_id']}: {d['errors']}")


if __name__ == "__main__":
    main()
