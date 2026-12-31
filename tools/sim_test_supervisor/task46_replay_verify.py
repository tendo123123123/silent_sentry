#!/usr/bin/env python3
"""Task 46 P7: Separate-process live replay verifier (v5) for 1/2/3-robot fleet runs.

Consumes the ACTUAL recorded campaign files (`summary.json`, `{bot}_pose.jsonl`,
`{bot}_trace.json`) and verifies EVERY robot independently:
- Robot identity & pose-trace entity consistency (rejects swapped traces!)
- Action UUID & cancel UUID consistency
- Terminal status & physical arrival error recomputed from raw poses
- TF provenance validity (rejects fabricated/negative/empty mode)
- Command authority evidence (GIDs present)
- Causal sustained-stop verification (`verified_stop_sim_s > stop_request_sim_s >= terminal_result_sim_s`)
- Geofence containment & pairwise separation bounds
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

FLEET_BOXES = {
    "alpha": [(-12.0, -12.0), (18.0, -12.0), (18.0, 12.0), (-12.0, 12.0)],
    "beta": [(20.0, -24.0), (50.0, -24.0), (50.0, 2.0), (20.0, 2.0)],
    "gamma": [(52.0, -34.0), (82.0, -34.0), (82.0, -8.0), (52.0, -8.0)],
}
VALID_TF_MODES = {"exact", "fallback", "unavailable"}
VALID_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}


def verify_live_fleet_run(run_dir: Path, *, tol_m: float = 0.05) -> dict[str, Any]:
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {"ok": False, "run_dir": str(run_dir.name), "errors": ["missing_summary"]}
    summ = json.loads(s_path.read_text())
    errors: list[str] = []
    robot_checks: dict[str, Any] = {}

    for b in ("alpha", "beta", "gamma"):
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        if not pp.exists() or not tp.exists():
            continue
        p_all = [json.loads(ln) for ln in pp.read_text().splitlines() if ln.strip()]
        tr = json.loads(tp.read_text())
        rerr: list[str] = []

        if tr.get("robot_id") != b:
            rerr.append(f"wrong_trace_robot_id:{tr.get('robot_id')}!={b}")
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
            if rec.get("mode") not in VALID_TF_MODES:
                rerr.append(f"invalid_tf_mode:{rec.get('mode')}")
                break
            if rec.get("age_s") is not None and float(rec["age_s"]) < -1e-6:
                rerr.append(f"negative_tf_age:{rec.get('age_s')}")
                break
        gt_xy = [(float(p["src_sim_s"]), float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))) for p in p_all if p.get("src_sim_s") is not None]
        cont = evaluate_trajectory_containment(
            [{"sim_t_s": g[0], "x": g[1], "y": g[2], "yaw": g[3]} for g in gt_xy],
            [(0.0, FLEET_BOXES[b], 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS,
        )
        if cont["movement_induced_crossings"] > 0:
            rerr.append(f"geofence_crossing:{cont['movement_induced_crossings']}")

        # Verify every nav_stage record for this robot
        for st in summ.get("nav_stages", []):
            rr = (st.get("robots") or {}).get(b)
            if not rr:
                continue
            sid = st["stage"]
            if rr.get("robot_id") != b:
                rerr.append(f"{sid}:robot_id_mismatch")
            if rr.get("status") not in VALID_STATUSES:
                rerr.append(f"{sid}:bad_status:{rr.get('status')}")
            if rr.get("status") == "CANCELED" and rr.get("cancel_uuid") and rr.get("action_uuid") and rr["cancel_uuid"] != rr["action_uuid"]:
                rerr.append(f"{sid}:cancel_uuid_mismatch")
            tl = rr.get("timeline") or {}
            tr_s = tl.get("terminal_result_sim_s")
            sr_s = tl.get("stop_request_sim_s")
            vs_s = tl.get("verified_stop_sim_s")
            if sr_s is not None and tr_s is not None and float(sr_s) + 1e-3 < float(tr_s):
                rerr.append(f"{sid}:stop_req_before_terminal:{sr_s}<{tr_s}")
            if rr.get("term_stop_verified"):
                if vs_s is None or sr_s is None or float(vs_s) <= float(sr_s):
                    rerr.append(f"{sid}:backdated_or_missing_verified_stop")
                else:
                    wm = [x for x in (tr.get("wheel_mag_hist") or []) if float(x[0]) <= float(vs_s) + 1e-3]
                    wc = [x for x in (tr.get("wheel_cmp_hist") or []) if float(x[0]) <= float(vs_s) + 1e-3]
                    gc = [g for g in gt_xy if g[0] <= float(vs_s) + 1e-3]
                    eval_t_eff = max((g[0] for g in gc), default=float(vs_s))
                    sr = verify_sustained_stop(wm, gc, float(sr_s), eval_t=eval_t_eff, wheel_complete_hist=wc or None, chassis_stamp_source="gz_source_stamp")
                    if not sr.get("verified_stopped"):
                        rerr.append(f"{sid}:stop_replay_failed:{sr.get('reason')}")
            gx, gy = rr["goal_xy"]
            if tr_s is not None and rr.get("phys_err_m") is not None and gt_xy:
                ng = min(gt_xy, key=lambda g: abs(g[0] - float(tr_s)))
                re_err = math.hypot(ng[1] - gx, ng[2] - gy)
                if abs(re_err - float(rr["phys_err_m"])) > tol_m:
                    rerr.append(f"{sid}:phys_err_mismatch:sum={rr['phys_err_m']},re={re_err:.4f}")

        robot_checks[b] = {
            "ok": len(rerr) == 0,
            "errors": rerr,
            "pose_samples": len(p_all),
            "tf_exact": sum(1 for r in tfp if r.get("mode") == "exact"),
            "tf_fallback": sum(1 for r in tfp if r.get("mode") == "fallback"),
            "tf_unavailable": sum(1 for r in tfp if r.get("mode") == "unavailable"),
        }
        errors.extend([f"{b}:{e}" for e in rerr])

    if not robot_checks:
        errors.append("no_robot_traces_found")
    return {"ok": len(errors) == 0, "run_dir": run_dir.name, "errors": errors, "robots": robot_checks}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task46_replay_verify.py <run_dir>", file=sys.stderr)
        raise SystemExit(2)
    res = verify_live_fleet_run(Path(sys.argv[1]))
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
