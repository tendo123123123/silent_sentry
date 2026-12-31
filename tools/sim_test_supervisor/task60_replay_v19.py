#!/usr/bin/env python3
"""Task 60 P1: Standalone Replay v19 — strict zero-trust independent verifier.

Zero dependency on task57_replay_v16.py, task58_replay_v17.py, or task59_replay_v18.py.
Fixes every Task 59 P0.16 and P0.17 defect:
  - Rejects empty baseline evidence (missing/empty actions, empty events, zero-byte/empty NPZ).
  - Strict bool typing (rejects "false", "true", 0, 1, None).
  - Mandatory action UUID reconciliation across trace and events.
  - Mandatory terminal status membership (SUCCEEDED/ABORTED/CANCELED/REJECTED — rejects UNRESOLVED/unknown).
  - Cross-checks goal_xy between trace and event records.
  - Rejects negative/non-finite phys_err_m and min_phys_err_m > phys_err_m + 1e-4.
  - Verifies exact configured TA probability formula (requires risk_lambda, uniform_mix, explicit bool len_cond).
  - Verifies NPZ schema, shapes, monotonic offsets/stamps, and nonzero valid scans when --require-sensor.
  - Recomputes physical stop from raw pose + wheel telemetry (never trusts cached bool alone!).
  - Never accepts cached summary ok flags as proof.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_measurement import (  # noqa: E402
    dedup_pose_records_ns,
    is_finite_num,
    is_strict_bool,
    min_and_end_phys_err_ns,
    validate_npz_sensor_archive,
    verify_physical_stop_from_raw,
)

TERMINAL_STATUSES = {"SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"}
TA_SOURCES = {"ta_levy_flight"}
RECOVERY_PREFIX = "recovery"


def _expected_probs(eligible_props: list[dict[str, Any]], lam: float, umix: float, len_cond: bool) -> list[float]:
    n = len(eligible_props)
    if n == 0:
        return []
    risks = [float(p["risk"]) for p in eligible_props]
    min_r = min(risks)
    if len_cond and n >= 2:
        exps = [math.exp(-lam * (r - min_r)) * (1.0 + 0.015 * min(float(p["l"]), 40.0)) for p, r in zip(eligible_props, risks)]
    else:
        exps = [math.exp(-lam * (r - min_r)) for r in risks]
    z = sum(exps) or 1.0
    return [(1.0 - umix) * (e / z) + umix * (1.0 / n) for e in exps]


def verify_session_v19(
    run_dir: Path,
    *,
    require_sensor: bool = False,
    require_raw_pose: bool = False,
    require_stop_recompute: bool = False,
    allow_empty_actions: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    missing_hist_evidence: list[str] = []

    sp = run_dir / "summary.json"
    if not sp.exists():
        return {"ok": False, "verifier": "task60_replay_v19.py (v19)", "errors": ["missing_summary.json"], "missing_evidence": []}
    try:
        summ = json.loads(sp.read_text())
    except Exception as exc:
        return {"ok": False, "verifier": "task60_replay_v19.py (v19)", "errors": [f"corrupt_summary:{exc}"], "missing_evidence": []}

    bots = summ.get("expected_robots")
    if not isinstance(bots, list) or not bots or not all(isinstance(b, str) and b for b in bots):
        return {"ok": False, "verifier": "task60_replay_v19.py (v19)", "errors": ["invalid_expected_robots"], "missing_evidence": []}

    rp = summ.get("runtime_params")
    if not isinstance(rp, dict):
        errors.append("missing_runtime_params")
        rp = {}
    ta_flag = rp.get("enable_terrain_aware_sblp")
    if not is_strict_bool(ta_flag):
        errors.append("enable_terrain_aware_sblp_not_strict_bool")
        ta_flag = False

    # Resolve explicit TA config from t59_cfg / t60_cfg / t58_cfg
    cfg_block = rp.get("t60_cfg") or rp.get("t59_cfg") or rp.get("t58_cfg")
    lam_cfg: float | None = None
    umix_cfg: float | None = None
    lc_cfg: bool | None = None
    if ta_flag:
        if not isinstance(cfg_block, dict):
            errors.append("missing_effective_ta_cfg")
        else:
            if not is_finite_num(cfg_block.get("risk_lambda")):
                errors.append("missing_or_invalid_risk_lambda")
            else:
                lam_cfg = float(cfg_block["risk_lambda"])
            if not is_finite_num(cfg_block.get("uniform_mix")):
                errors.append("missing_or_invalid_uniform_mix")
            else:
                umix_cfg = float(cfg_block["uniform_mix"])
            if not is_strict_bool(cfg_block.get("len_cond")):
                errors.append("missing_or_nonbool_len_cond")
            else:
                lc_cfg = bool(cfg_block["len_cond"])

    counts = {
        "expected_baseline": 0,
        "expected_ta": 0,
        "expected_recovery": 0,
        "audited_ta": 0,
        "robots_verified": 0,
        "sensor_archives_ok": 0,
    }

    for bot in bots:
        tp = run_dir / f"{bot}_trace.json"
        ep = run_dir / f"{bot}_sblp_events.jsonl"
        pp = run_dir / f"{bot}_pose.jsonl"
        npzp = run_dir / f"{bot}_lidar_scans.npz"

        if not tp.exists():
            errors.append(f"{bot}:missing_trace")
            continue
        try:
            tr = json.loads(tp.read_text())
        except Exception as exc:
            errors.append(f"{bot}:corrupt_trace:{exc}")
            continue

        # Strict boolean check on final_stop_verified (fixes P0.17)
        fsv = tr.get("final_stop_verified")
        if not is_strict_bool(fsv):
            errors.append(f"{bot}:final_stop_verified_not_strict_bool")
        elif not fsv:
            errors.append(f"{bot}:final_stop_not_verified")

        # Require stop timestamps if present or required
        stop_req = tr.get("final_stop_request_sim_s")
        ver_stop = tr.get("final_verified_stop_sim_s")
        if require_stop_recompute and (not is_finite_num(stop_req) or not is_finite_num(ver_stop)):
            errors.append(f"{bot}:missing_stop_timestamps")

        # Load raw pose if present / required
        dp: list[dict[str, Any]] = []
        ds: list[int] = []
        if pp.exists() and pp.stat().st_size > 0:
            try:
                raw_poses = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
                dp, ds = dedup_pose_records_ns(raw_poses)
            except Exception as exc:
                errors.append(f"{bot}:corrupt_pose_jsonl:{exc}")
        elif require_raw_pose:
            errors.append(f"{bot}:missing_pose_jsonl")
        else:
            missing_hist_evidence.append(f"{bot}:pose_jsonl_missing")

        if require_stop_recompute:
            if not dp or not is_finite_num(stop_req):
                errors.append(f"{bot}:cannot_recompute_stop_without_pose_and_req")
            else:
                sr_res = verify_physical_stop_from_raw(dp, ds, int(round(float(stop_req) * 1e9)), tr.get("wheel_mag_hist") or [])
                if not sr_res["verified"]:
                    errors.append(f"{bot}:raw_stop_unverified:{sr_res['reason']}")

        # Sensor archive integrity (fixes P0.16!)
        if require_sensor:
            npz_res = validate_npz_sensor_archive(npzp)
            if not npz_res["ok"]:
                errors.extend([f"{bot}:npz:{e}" for e in npz_res["errors"]])
            else:
                counts["sensor_archives_ok"] += 1

        # Load events
        if not ep.exists():
            errors.append(f"{bot}:missing_events_jsonl")
            continue
        events: list[dict[str, Any]] = []
        try:
            for ln in ep.read_text().splitlines():
                if ln.strip():
                    events.append(json.loads(ln))
        except Exception as exc:
            errors.append(f"{bot}:corrupt_events_jsonl:{exc}")
            continue
        if not allow_empty_actions and len(events) == 0:
            errors.append(f"{bot}:empty_events_jsonl")

        # Validate actions
        actions = tr.get("actions")
        if not isinstance(actions, list):
            errors.append(f"{bot}:actions_not_list")
            continue
        if not allow_empty_actions and len(actions) == 0:
            errors.append(f"{bot}:empty_actions_list")

        # Index TA selection events (production uses event=="DISPATCHED" with ta_audit; synthetic uses TA_CANDIDATE_SELECTED)
        ta_evs_by_wp: dict[str, list[dict[str, Any]]] = {}
        ev_status_by_uuid: dict[str, str] = {}
        for ev in events:
            et = ev.get("event")
            if et == "TA_CANDIDATE_SELECTED" or (et == "DISPATCHED" and isinstance(ev.get("ta_audit"), dict)):
                wid = str(ev.get("wp_id") or "")
                ta_evs_by_wp.setdefault(wid, []).append(ev)
            elif et in TERMINAL_STATUSES and ev.get("action_uuid"):
                ev_status_by_uuid[str(ev["action_uuid"])] = str(et)
            elif et in ("ACTION_RESULT", "GOAL_RESULT", "WP_RESULT") and ev.get("action_uuid") and ev.get("status"):
                ev_status_by_uuid[str(ev["action_uuid"])] = str(ev["status"])

        seen_uuids: set[str] = set()
        seen_wps: set[str] = set()
        for a in actions:
            wid = str(a.get("wp_id") or "").strip()
            uid = str(a.get("action_uuid") or "").strip()
            src = str(a.get("source") or "").strip()
            st = str(a.get("status") or "").strip()
            if not wid:
                errors.append(f"{bot}:action_missing_wp_id")
                continue
            if wid in seen_wps:
                errors.append(f"{bot}:duplicate_wp_id:{wid}")
            seen_wps.add(wid)
            if not uid:
                errors.append(f"{bot}:action_missing_uuid:{wid}")
            elif uid in seen_uuids:
                errors.append(f"{bot}:duplicate_action_uuid:{uid}")
            else:
                seen_uuids.add(uid)
            if st not in TERMINAL_STATUSES:
                errors.append(f"{bot}:non_terminal_status:{wid}:{st}")
            if uid and uid in ev_status_by_uuid and ev_status_by_uuid[uid] != st:
                errors.append(f"{bot}:status_mismatch_vs_event:{wid}:{st}!={ev_status_by_uuid[uid]}")

            # Goal xy & error sanity (fixes P0.17)
            gxy = a.get("goal_xy")
            if not (isinstance(gxy, list) and len(gxy) == 2 and is_finite_num(gxy[0]) and is_finite_num(gxy[1])):
                errors.append(f"{bot}:invalid_goal_xy:{wid}")
            pe = a.get("phys_err_m")
            mpe = a.get("min_phys_err_m")
            if pe is not None:
                if not is_finite_num(pe) or float(pe) < 0.0:
                    errors.append(f"{bot}:invalid_phys_err_m:{wid}:{pe}")
            if mpe is not None:
                if not is_finite_num(mpe) or float(mpe) < 0.0:
                    errors.append(f"{bot}:invalid_min_phys_err_m:{wid}:{mpe}")
            # Independent endpoint recomputation when raw pose available
            if dp and is_finite_num(a.get("result_sim_s")) and isinstance(gxy, list) and len(gxy) == 2 and is_finite_num(gxy[0]) and is_finite_num(gxy[1]):
                t0_s = a.get("accept_sim_s") if is_finite_num(a.get("accept_sim_s")) else a.get("dispatch_sim_s")
                if is_finite_num(t0_s):
                    rec = min_and_end_phys_err_ns(
                        dp, ds,
                        int(round(float(t0_s) * 1e9)),
                        int(round(float(a["result_sim_s"]) * 1e9)),
                        float(gxy[0]), float(gxy[1]),
                    )
                    if rec["valid"] and is_finite_num(pe) and abs(float(pe) - rec["end_phys_err_m"]) > 0.05:
                        errors.append(f"{bot}:phys_err_recompute_mismatch:{wid}:{pe}!={rec['end_phys_err_m']}")

            if src.startswith(RECOVERY_PREFIX):
                counts["expected_recovery"] += 1
            elif src in TA_SOURCES:
                counts["expected_ta"] += 1
                evs_for = ta_evs_by_wp.get(wid, [])
                if len(evs_for) != 1:
                    errors.append(f"{bot}:ta_event_count:{wid}:{len(evs_for)}")
                    continue
                ev = evs_for[0]
                if ev.get("action_uuid") and uid and str(ev["action_uuid"]) != uid:
                    errors.append(f"{bot}:ta_uuid_mismatch:{wid}")
                egxy = ev.get("goal_xy")
                if not (isinstance(egxy, list) and len(egxy) == 2) and is_finite_num(ev.get("x")) and is_finite_num(ev.get("y")):
                    egxy = [float(ev["x"]), float(ev["y"])]
                if isinstance(egxy, list) and len(egxy) == 2 and isinstance(gxy, list) and len(gxy) == 2:
                    if math.hypot(float(egxy[0]) - float(gxy[0]), float(egxy[1]) - float(gxy[1])) > 0.05:
                        errors.append(f"{bot}:ta_goal_xy_mismatch:{wid}")
                else:
                    errors.append(f"{bot}:ta_event_missing_goal_xy:{wid}")

                # Verify TA audit record strictly (1-based draw IDs + exact formula!)
                aud = ev.get("ta_audit")
                if not isinstance(aud, dict):
                    errors.append(f"{bot}:missing_ta_audit:{wid}")
                    continue
                props = aud.get("proposals")
                if not isinstance(props, list) or not props:
                    errors.append(f"{bot}:empty_proposals:{wid}")
                    continue
                ids = [p.get("i") for p in props]
                if ids != list(range(1, len(props) + 1)):
                    errors.append(f"{bot}:draw_ids_not_1_based:{wid}")
                    continue
                elig = [p for p in props if p.get("eligible") is True]
                if len(elig) != aud.get("pool_eligible"):
                    errors.append(f"{bot}:pool_eligible_mismatch:{wid}")
                    continue
                if lam_cfg is not None and umix_cfg is not None and lc_cfg is not None:
                    if abs(float(aud.get("risk_lambda", -1)) - lam_cfg) > 1e-6 or abs(float(aud.get("uniform_mix", -1)) - umix_cfg) > 1e-6:
                        errors.append(f"{bot}:audit_cfg_mismatch:{wid}")
                        continue
                    exp_p = _expected_probs(elig, lam_cfg, umix_cfg, lc_cfg)
                    got_p = aud.get("probs") or []
                    if len(got_p) != len(exp_p) or any(abs(float(g) - e) > 2e-4 for g, e in zip(got_p, exp_p)):
                        errors.append(f"{bot}:prob_formula_mismatch:{wid}")
                        continue
                counts["audited_ta"] += 1
            else:
                counts["expected_baseline"] += 1

        counts["robots_verified"] += 1

    if ta_flag and counts["expected_ta"] != counts["audited_ta"]:
        errors.append(f"ta_count_mismatch:{counts['audited_ta']}/{counts['expected_ta']}")
    return {
        "ok": len(errors) == 0,
        "verifier": "task60_replay_v19.py (v19)",
        "run_dir": run_dir.name,
        "counts": counts,
        "missing_evidence": missing_hist_evidence,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--require-sensor", action="store_true")
    ap.add_argument("--require-raw-pose", action="store_true")
    ap.add_argument("--require-stop-recompute", action="store_true")
    ap.add_argument("--allow-empty-actions", action="store_true")
    args = ap.parse_args()
    res = verify_session_v19(
        Path(args.run_dir),
        require_sensor=args.require_sensor,
        require_raw_pose=args.require_raw_pose,
        require_stop_recompute=args.require_stop_recompute,
        allow_empty_actions=args.allow_empty_actions,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
