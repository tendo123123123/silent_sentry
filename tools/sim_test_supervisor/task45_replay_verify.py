#!/usr/bin/env python3
"""Task 45 P6: Strict per-robot and dual-robot replay verifier (v4).

Rejects all 10 deliberate corruption classes:
1. Swapped Alpha/Beta trajectories
2. Wrong robot identity
3. Missing robot identity
4. Corrupted terminal status
5. Cross-robot cancellation UUID
6. Missing stop evidence
7. Incorrect physical error
8. Backdated stop verification (verified_stop <= stop_request or < rest_start)
9. Incorrect TF provenance (invalid mode or negative age)
10. Missing required publisher evidence
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from nav_supervisor import verify_sustained_stop  # noqa: E402

VALID_TF_MODES = {"exact", "fallback", "unavailable"}
VALID_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED", "SIM_BUDGET_CANCELED"}


def verify_robot_record_v4(
    summary: dict[str, Any],
    run_dir: Path,
    *,
    expected_robot_id: str | None = None,
    peer_uuids: set[str] | None = None,
    tol_m: float = 0.05,
    time_tol_s: float = 0.05,
) -> dict[str, Any]:
    errors: list[str] = []
    robot_id = summary.get("robot_id")
    if not robot_id or not isinstance(robot_id, str):
        errors.append("missing_robot_identity")
    elif expected_robot_id is not None and robot_id != expected_robot_id:
        errors.append(f"wrong_robot_identity:got={robot_id},expected={expected_robot_id}")

    session_id = summary.get("session_id") or summary.get("exp_id")
    if not session_id:
        errors.append("missing_session_identity")

    ft_path = run_dir / "full_trace.json"
    sp_path = run_dir / "source_pose_samples.jsonl"
    if not ft_path.exists() or not sp_path.exists():
        errors.append("missing_trace_files")
        return {"ok": False, "robot_id": robot_id, "errors": errors}

    ft = json.loads(ft_path.read_text())
    p_all = [json.loads(line) for line in sp_path.read_text().splitlines() if line.strip()]
    if not p_all:
        errors.append("empty_pose_trace")
        return {"ok": False, "robot_id": robot_id, "errors": errors}

    # 1. Check pose trace robot identity (catches swapped Alpha/Beta trajectories!)
    pose_bots = {str(p.get("model_name") or p.get("robot_id") or "") for p in p_all}
    pose_bots.discard("")
    if not pose_bots:
        errors.append("missing_pose_robot_identity")
    elif robot_id and (pose_bots != {robot_id}):
        errors.append(f"swapped_or_mixed_pose_trajectory:pose_bots={sorted(pose_bots)},summary_robot={robot_id}")

    # 2. Check publisher authority evidence
    auth_hist = ft.get("cmd_auth_hist") or []
    if not auth_hist:
        errors.append("missing_required_publisher_evidence")
    else:
        for rec in auth_hist:
            if not rec.get("gids"):
                errors.append("publisher_evidence_missing_gids")
                break

    # 3. Check TF provenance
    tf_recs = ft.get("tf_provenance") or []
    for rec in tf_recs:
        mode = rec.get("mode")
        if mode not in VALID_TF_MODES:
            errors.append(f"invalid_tf_provenance_mode:{mode}")
            break
        age = rec.get("age_s")
        if age is not None and float(age) < -1e-6:
            errors.append(f"negative_tf_provenance_age:{age}")
            break
        if mode == "exact" and rec.get("requested_sim_s") is not None and rec.get("returned_sim_s") is not None:
            if abs(float(rec["requested_sim_s"]) - float(rec["returned_sim_s"])) > 0.05:
                errors.append("exact_tf_stamp_mismatch")
                break

    # 4. Check stop evidence & causal ordering (reject backdated verified stop!)
    sws = ft.get("wp_stop_windows") or []
    wheel_mag = ft.get("wheel_mag_hist") or []
    wheel_cmp = ft.get("wheel_cmp_hist") or []
    gt_ch = [
        (float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))
        for p in p_all if p.get("src_sim_s") is not None
    ]
    if not sws or not wheel_mag:
        errors.append("missing_stop_evidence")
    else:
        sw = sws[-1]
        t_req = float(sw["t_stop_req"])
        t_eval = float(sw["t_eval"])
        if t_eval <= t_req:
            errors.append(f"backdated_stop_verification:t_eval={t_eval},t_stop_req={t_req}")
        else:
            wm_c = [x for x in wheel_mag if float(x[0]) <= t_eval]
            wc_c = [x for x in wheel_cmp if float(x[0]) <= t_eval] if wheel_cmp else None
            gt_c = [x for x in gt_ch if float(x[0]) <= t_eval]
            sr = verify_sustained_stop(
                wm_c, gt_c, t_req, eval_t=t_eval,
                wheel_complete_hist=wc_c, chassis_stamp_source="gz_source_stamp",
            )
            if bool(summary.get("term_stop_verified")) and not bool(sr.get("verified_stopped")):
                errors.append(f"stop_replay_disagrees:{sr.get('reason')}")
        tl = summary.get("timeline") or {}
        vs = tl.get("verified_stop_sim_s")
        sr_req = tl.get("stop_request_sim_s")
        rest_s = tl.get("sustained_rest_start_sim_s")
        if vs is not None and sr_req is not None and float(vs) <= float(sr_req):
            errors.append("backdated_timeline_verified_stop_vs_req")
        if vs is not None and rest_s is not None and float(vs) + time_tol_s < float(rest_s):
            errors.append("backdated_timeline_verified_stop_vs_rest")

    # 5. Check waypoints / terminal status / cross-robot UUID / physical error
    wps = summary.get("wp_results") or []
    if not wps and "action_status" in summary:
        wps = [{
            "wp_id": "leg0",
            "status": summary["action_status"],
            "action_uuid": summary.get("action_uuid"),
            "req_goal_xy": summary.get("goal_xy"),
            "result_src_sim_s": summary.get("result_sim_s"),
            "phys_err_m": summary.get("phys_err_m"),
        }]
    for w in wps:
        st = w.get("status")
        if st not in VALID_STATUSES:
            errors.append(f"corrupted_terminal_status:{st}")
        uid = w.get("action_uuid")
        if peer_uuids and uid and uid in peer_uuids:
            errors.append(f"cross_robot_cancel_uuid:{uid}")
        gx_gy = w.get("req_goal_xy")
        t_r = w.get("result_src_sim_s")
        if gx_gy and t_r is not None and w.get("phys_err_m") is not None and gt_ch:
            ng = min(gt_ch, key=lambda g: abs(g[0] - float(t_r)))
            re_err = math.hypot(ng[1] - float(gx_gy[0]), ng[2] - float(gx_gy[1]))
            if abs(re_err - float(w["phys_err_m"])) > tol_m:
                errors.append(f"incorrect_phys_err:summary={w['phys_err_m']},replay={re_err:.4f}")

    return {"ok": len(errors) == 0, "robot_id": robot_id, "session_id": session_id, "errors": errors}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task45_replay_verify.py <run_dir> [expected_robot_id]", file=sys.stderr)
        raise SystemExit(2)
    rd = Path(sys.argv[1])
    exp_bot = sys.argv[2] if len(sys.argv) > 2 else None
    summ = json.loads((rd / "summary.json").read_text())
    res = verify_robot_record_v4(summ, rd, expected_robot_id=exp_bot)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
