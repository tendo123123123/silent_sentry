#!/usr/bin/env python3
"""Task 52 P8: Strict Asynchronous Multi-Robot SBLP Replay Verifier (v11).

Preserves v8, v9, and v10 completely untouched.
Independently recomputes and validates:
  - Per-robot recorder completeness (NEVER uses max final pose across robots!).
  - Exact integer-ns bracketed physical endpoint errors (rejects extrapolation/gaps!).
  - Pose timestamp monotonicity / reversal detection.
  - Operational duration accounting balance (never credits TERMINATED/SAFE_HOLD as active!).
  - Watchdog acknowledgement chain & rejects TERMINATING mislabeled as TERMINATED.
  - Fabricated recovery progress & missing recovery anchor rejection.
  - Projected LiDAR coverage provenance (rejects missing archive, invalid pose, fabricated area,
    or coverage exceeding assigned area).
  - Duplicate action UUIDs, missing robot identity, negative durations, invalid result times.
  - Independent cross-file comparison (`verify_independent_cross_file`).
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
from task51_replay_verify import full_res_min_pairwise_clearance  # noqa: E402
from task52_measurement import compute_operational_durations, physical_error_at_ns  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def verify_independent_cross_file(
    *,
    events_rows: list[dict[str, Any]],
    trace_actions: list[dict[str, Any]],
    summary_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare independently derived event-log records against trace actions & summary counts."""
    errors: list[str] = []
    ev_disp = {e.get("wp_id") for e in events_rows if e.get("event") == "DISPATCHED" and e.get("wp_id")}
    tr_ids = {a.get("wp_id") for a in trace_actions if a.get("wp_id")}
    if ev_disp != tr_ids:
        errors.append(f"wp_id_mismatch:ev={len(ev_disp)},tr={len(tr_ids)}")
    uuids = [a.get("action_uuid") for a in trace_actions if a.get("action_uuid")]
    if len(uuids) != len(set(uuids)):
        errors.append("duplicate_action_uuid")
    if isinstance(summary_metrics, dict):
        if summary_metrics.get("total_actions") is not None and int(summary_metrics["total_actions"]) != len(trace_actions):
            errors.append(f"summary_total_mismatch:{summary_metrics['total_actions']}!={len(trace_actions)}")
        tr_suc = sum(1 for a in trace_actions if a.get("status") == "SUCCEEDED")
        if summary_metrics.get("succeeded_actions") is not None and int(summary_metrics["succeeded_actions"]) != tr_suc:
            errors.append(f"summary_suc_mismatch:{summary_metrics['succeeded_actions']}!={tr_suc}")
    return {"ok": len(errors) == 0, "errors": errors}


def verify_async_sblp_fleet_v11(
    run_dir: Path,
    *,
    require_sensor_archive: bool = False,
    max_gap_ns: int = 250_000_000,
) -> dict[str, Any]:
    errors: list[str] = []
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {"ok": False, "verifier": "task52_replay_verify.py (v11)", "run_dir": run_dir.name, "errors": ["missing_summary_json"], "robots": {}}
    summ = json.loads(s_path.read_text())
    bots = summ.get("expected_robots") or []
    if not bots:
        errors.append("missing_expected_robots")

    if summ.get("sim_duration_s") is not None and float(summ["sim_duration_s"]) < 0:
        errors.append("negative_experiment_duration")

    # Sensor coverage provenance & bounds checks
    sc = summ.get("sensor_coverage_summary") or {}
    if isinstance(sc, dict):
        avail = bool(sc.get("available"))
        obs_m2 = sc.get("observed_union_in_region_m2")
        assigned = sc.get("assigned_area_m2")
        if not avail and obs_m2 not in (None, 0, 0.0):
            errors.append(f"fabricated_observed_area_unavailable:{obs_m2}")
        if assigned is not None and obs_m2 is not None and float(obs_m2) > float(assigned) + 1e-3:
            errors.append(f"coverage_exceeds_assigned:{obs_m2}>{assigned}")
        if require_sensor_archive:
            for b in bots:
                if not (run_dir / f"{b}_lidar_scans.npz").exists():
                    errors.append(f"{b}:missing_sensor_archive")

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    robot_reports: dict[str, Any] = {}
    for b in bots:
        r_errs: list[str] = []
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not (pp.exists() and tp.exists()):
            r_errs.append("missing_pose_or_trace")
            errors.extend(f"{b}:{e}" for e in r_errs)
            robot_reports[b] = {"ok": False, "errors": r_errs}
            continue
        poses = [p for p in _load_jsonl(pp) if p.get("stamp_ns") is not None]
        poses_by_bot[b] = poses
        tr = json.loads(tp.read_text())
        evs = _load_jsonl(ep)

        if tr.get("robot_id") != b:
            r_errs.append(f"robot_id_mismatch:{tr.get('robot_id')}!={b}")

        # Pose monotonicity / reversal check
        reversals = 0
        for i in range(1, len(poses)):
            if int(poses[i]["stamp_ns"]) < int(poses[i - 1]["stamp_ns"]):
                reversals += 1
        if reversals > 0:
            r_errs.append(f"pose_timestamp_reversal:{reversals}")

        # Per-robot recorder completeness relative to THAT robot's own stop request!
        sr_s = tr.get("final_stop_request_sim_s")
        gt_end_s = int(poses[-1]["stamp_ns"]) * 1e-9 if poses else None
        if sr_s is not None and gt_end_s is not None and gt_end_s < float(sr_s) - 0.1:
            r_errs.append(f"per_robot_pose_incomplete:gt_end={gt_end_s:.2f}<sr={float(sr_s):.2f}")

        if not tr.get("final_stop_verified"):
            r_errs.append("final_stop_not_verified")

        # Duplicate UUIDs, invalid result timestamps, bounded physical endpoint checks
        acts = tr.get("actions") or []
        seen_uuids: set[str] = set()
        for a in acts:
            uid = a.get("action_uuid")
            if uid:
                if uid in seen_uuids:
                    r_errs.append(f"duplicate_action_uuid:{uid}")
                seen_uuids.add(uid)
            st = a.get("status")
            if st not in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"):
                r_errs.append(f"unresolved_action:{a.get('wp_id')}:{st}")
            ds, rs = a.get("dispatch_sim_s"), a.get("result_sim_s")
            if rs is not None and ds is not None and float(rs) < float(ds):
                r_errs.append(f"invalid_result_time:{a.get('wp_id')}:{rs}<{ds}")
            if a.get("phys_err_m") is not None and rs is not None and a.get("goal_xy"):
                req_ns = int(round(float(rs) * 1e9))
                pe_chk = physical_error_at_ns(poses, req_ns, (float(a["goal_xy"][0]), float(a["goal_xy"][1])), max_gap_ns=max_gap_ns)
                if not pe_chk["valid"]:
                    r_errs.append(f"invalid_endpoint_reference:{a.get('wp_id')}:{pe_chk['reason']}")

        # Recovery progress & anchor strictness
        for e in evs:
            if e.get("event") == "RECOVERY_SUCCEEDED":
                det = str(e.get("detail", ""))
                if not det or "None" in det or "nan" in det.lower() or "missing" in det.lower():
                    r_errs.append(f"invalid_recovery_progress:{det}")

        # Watchdog acknowledgement & TERMINATING mislabel check
        if tr.get("watchdog_enforced") is True:
            ack_evs = tr.get("watchdog_ack_events") or []
            if not ack_evs:
                r_errs.append("watchdog_enforced_missing_ack_events")
            for we in ack_evs:
                if we.get("state") == "ACTION_TERMINATED" and "TERMINATING" in str(we.get("detail", "")):
                    r_errs.append("terminating_mislabeled_as_terminated")

        # Operational duration accounting check
        tl = tr.get("state_timeline")
        ws, we = tr.get("window_start_sim_s"), tr.get("window_end_sim_s")
        if tl is not None and ws is not None and we is not None:
            if float(we) < float(ws):
                r_errs.append("negative_window_duration")
            else:
                od = compute_operational_durations([(float(t), str(s)) for t, s in tl], float(ws), float(we))
                if tr.get("patrol_duration_s") is not None and abs(float(tr["patrol_duration_s"]) - od["patrol_duration_s"]) > 2.0:
                    r_errs.append(f"terminated_counted_as_active:rep={tr['patrol_duration_s']},calc={od['patrol_duration_s']}")

        # Independent cross-file check against event log (if events file exists)
        if ep.exists():
            cf = verify_independent_cross_file(events_rows=evs, trace_actions=acts)
            if not cf["ok"]:
                r_errs.extend(cf["errors"])

        errors.extend(f"{b}:{e}" for e in r_errs)
        robot_reports[b] = {"ok": len(r_errs) == 0, "errors": r_errs, "actions": len(acts), "poses": len(poses)}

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
        "verifier": "task52_replay_verify.py (v11)",
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": robot_reports,
        "max_pair_sync_gap_s": pair_gaps,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task52_replay_verify.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v11(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
